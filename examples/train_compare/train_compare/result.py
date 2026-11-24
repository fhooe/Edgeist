"""The result file of the PC training (``pc_<backend>.npz``).

All backends write the same arrays:

=====================  =====================================================================
``meta``               a JSON document (string): ``format``, ``version``, ``backend``, the
                       architecture, the recipe, the names of the trained parameters, the
                       ``identity`` of the case (the four checksums a device log names its
                       files by), accuracy and loss before and after, and the versions of
                       the libraries
``step_loss``          float32 ``(steps,)``: mean loss of the samples of every step
``outputs_before``     float32 ``(eval samples, classes)``: model outputs before training
``outputs_after``      the same after training
``eval_labels``        int64 ``(eval samples,)``
``gradient_norm``      float32 ``(steps,)``: global L2 norm of the mean gradient of every
                       step over all trained parameters, before clipping
``state/<name>``       float32: final value of every parameter, by state-dictionary name
                       (the PyTorch ``state_dict`` without ``num_batches_tracked``)
``codes/<name>``       int8 backend only: the final int8 weights of a trained tensor.
                       ``state/<name>`` then holds the real values ``code * weight scale``
=====================  =====================================================================

``meta["data_type"]`` is ``fp32`` or ``int8``: the arithmetic of the training. The int8
backend (``int8_backend.py``, the simulation of the device's quantised training) also
stores the quantisation parameters it used (``quantization``), how close the closest
rounding decision of a loss gradient was to its boundary (``closest_rounding``, in steps of
the gradient grid, and ``closest_rounding_step``), and how many gradients and weights
reached the limits of their grids (``clamped_gradients``, ``saturated_weights``).
"""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from train_compare.case import Case
from train_compare.int8_backend import Int8Run
from train_compare.numpy_backend import Sensitivity, TrainingRun

RESULT_FORMAT = "edgeist-train-compare-result"
RESULT_VERSION = 1
STATE_PREFIX = "state/"
CODES_PREFIX = "codes/"


class ResultError(ValueError):
    """A file that is not a PC result of this workflow."""


@dataclass
class PcResult:
    meta: dict[str, Any]
    step_loss: np.ndarray
    outputs_before: np.ndarray
    outputs_after: np.ndarray
    eval_labels: np.ndarray
    state: dict[str, np.ndarray]
    gradient_norm: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    #: int8 weights of the trained tensors (int8 backend); empty for a float training.
    codes: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def data_type(self) -> str:
        """``fp32`` or ``int8``: the arithmetic this training was computed in."""
        return str(self.meta.get("data_type", "fp32"))


def save(path: str, case: Case, run: TrainingRun, backend: str, versions: dict[str, str], int8: Int8Run | None = None) -> PcResult:
    """Stores a training run of ``case`` and returns what was written. ``int8`` comes with a run of the int8 backend."""
    meta = {
        "format": RESULT_FORMAT,
        "version": RESULT_VERSION,
        "backend": backend,
        "data_type": "int8" if int8 is not None else "fp32",
        "arch": case.config.to_dict(),
        "description": case.manifest["description"],
        "recipe": case.packed.recipe.to_dict(),
        "trained_parameters": run.trained,
        "identity": dict(case.identity),
        "eval_count": int(run.before.outputs.shape[0]),
        "correct_before": run.before.correct,
        "correct_after": run.after.correct,
        "loss_before": run.before.loss,
        "loss_after": run.after.loss,
        "versions": dict(versions, python=platform.python_version(), numpy=np.__version__),
    }
    if int8 is not None:
        meta.update(
            quantization=int8.quantization,
            closest_rounding=int8.closest_rounding,
            closest_rounding_step=int8.closest_rounding_step,
            clamped_gradients=int8.clamped_gradients,
            saturated_weights=int8.saturated_weights,
        )
    result = PcResult(
        meta,
        np.asarray(run.step_loss, dtype=np.float32),
        np.asarray(run.before.outputs, dtype=np.float32),
        np.asarray(run.after.outputs, dtype=np.float32),
        case.data.labels("eval"),
        {name: np.asarray(value, dtype=np.float32) for name, value in run.state.items()},
        np.asarray(run.gradient_norm, dtype=np.float32),
        {name: np.asarray(value, dtype=np.int8) for name, value in int8.codes.items()} if int8 is not None else {},
    )
    arrays = {STATE_PREFIX + name: value for name, value in result.state.items()}
    arrays.update({CODES_PREFIX + name: value for name, value in result.codes.items()})
    with open(path, "wb") as handle:
        np.savez(
            handle,
            meta=np.array(json.dumps(meta)),
            step_loss=result.step_loss,
            outputs_before=result.outputs_before,
            outputs_after=result.outputs_after,
            eval_labels=result.eval_labels,
            gradient_norm=result.gradient_norm,
            **arrays,
        )
    return result


def load(path: str) -> PcResult:
    with np.load(path, allow_pickle=False) as data:
        if "meta" not in data:
            raise ResultError(f"'{path}' is not a PC result file (no 'meta' entry)")
        meta = json.loads(str(data["meta"]))
        if meta.get("format") != RESULT_FORMAT or meta.get("version") != RESULT_VERSION:
            raise ResultError(f"'{path}': not a PC result of version {RESULT_VERSION}")
        required = ("backend", "description", "recipe", "trained_parameters", "identity", "eval_count", "correct_before", "correct_after", "loss_before", "loss_after")  # fmt: skip
        missing = [key for key in required if key not in meta] + [
            key for key in ("step_loss", "outputs_before", "outputs_after", "eval_labels") if key not in data
        ]
        if missing:
            raise ResultError(f"'{path}' is incomplete (no {', '.join(missing)}); run train_pc.py again")
        state = {name[len(STATE_PREFIX) :]: np.array(data[name]) for name in data.files if name.startswith(STATE_PREFIX)}
        return PcResult(
            meta,
            np.array(data["step_loss"]),
            np.array(data["outputs_before"]),
            np.array(data["outputs_after"]),
            np.array(data["eval_labels"]),
            state,
            np.array(data["gradient_norm"]) if "gradient_norm" in data else np.zeros(0, dtype=np.float32),
            {name[len(CODES_PREFIX) :]: np.array(data[name]) for name in data.files if name.startswith(CODES_PREFIX)},
        )


def summary(result: PcResult, path: str) -> str:
    meta = result.meta
    count = meta["eval_count"]
    what = "the device's int8 arithmetic simulated in numpy" if result.data_type == "int8" else meta["backend"]
    lines = [
        f"PC training ({what}): {meta['description']}",
        f"Accuracy before training: {meta['correct_before']} of {count}, loss {meta['loss_before']:.6f}",
        f"Training: {result.step_loss.shape[0]} steps, loss {result.step_loss[0]:.6f} -> {result.step_loss[-1]:.6f}",
        f"Accuracy after training: {meta['correct_after']} of {count}, loss {meta['loss_after']:.6f}",
    ]
    norms = result.gradient_norm
    if norms.size:
        largest = int(np.argmax(norms))
        clip = float(meta["recipe"].get("gradient_clip_norm", 0.0))
        clipped = f"clipped to {clip:g} in {int(np.sum(norms > clip))} of {norms.size} steps" if clip > 0.0 else "not clipped"
        lines.append(f"Gradient norm: largest {norms[largest]:.3f} (step {largest}), {clipped}")
    if result.data_type == "int8":
        codes = np.concatenate([value.reshape(-1) for value in result.codes.values()])
        lines.append(
            f"int8 weights after training: {int(codes.min())} to {int(codes.max())}, {meta['saturated_weights']} at a limit; "
            f"{meta['clamped_gradients']} accumulated gradients were cut off at the limits of the gradient grid"
        )
        if meta.get("closest_rounding") is not None:
            lines.append(
                f"Closest rounding of a loss gradient: {meta['closest_rounding']:.1e} of a grid step from its boundary "
                f"(step {meta['closest_rounding_step']})"
            )
    lines.append(f"Result written to {path}")
    return "\n".join(lines)


def sensitivity_summary(found: Sensitivity) -> str:
    """The lines ``train_pc.py --sensitivity`` prints."""
    return "\n".join(
        [
            f"Sensitivity to rounding: the training repeated {found.trials} times in float32, each time with one element of",
            f"{found.tensor} changed by one unit in the last place. Largest difference to the run above:",
            f"  loss per step {found.loss:.2e} (step {found.loss_step}), outputs after training {found.outputs:.2e}, "
            f"trained parameters {found.parameters:.2e}",
        ]
    )
