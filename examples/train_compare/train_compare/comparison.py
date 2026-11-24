"""Compares the result of the PC training with the log of the device program.

What is compared, and against which tolerance (``Tolerances``; every limit is
``absolute + relative * scale``, where *scale* is the largest absolute PC value of the
compared quantity):

=======================  =================================================================
loss per step            every step: ``|pc - device| <= loss_abs + loss_rel * |pc|``
loss of the evaluation   before and after training, the same limit
outputs                  model outputs of all evaluation samples, before and after:
                         largest ``|pc - device| <= value_abs + value_rel * max|pc|``
trained parameters       every trained tensor, the same limit
predictions              a sample may be classified differently only if its two largest
                         PC outputs are closer than twice the output limit (a tie that
                         rounding can turn either way)
=======================  =================================================================

The two sides must have run the same case: the comparison first checks that the model,
the initial weights, the data set and the recipe named in the log are those of the PC
result, and refuses to compare otherwise.

**int8 cases.** The device trains in int8, and the PC result it is compared with is the
simulation of that arithmetic (``int8_backend.py``), not a float training. The same rows
are compared against the same limits, with one difference: a trained tensor that the device
stores as int8 is compared code by code and must be **identical** (its row shows the
largest difference in codes, tolerance 0). The fp32 training of the same model on the PC
can be given as a *reference*: it is shown beside the device's results, accuracy and loss,
and takes no part in the verdict, because a quantised training is not expected to follow a
float training digit by digit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from train_compare.device_log import DeviceLog
from train_compare.result import PcResult


class CompareError(ValueError):
    """The two inputs cannot be compared (different cases, incomplete log)."""


@dataclass(frozen=True)
class Tolerances:
    """Limits of the verdict. The defaults are explained in README.md."""

    loss_abs: float = 1.0e-5
    loss_rel: float = 1.0e-4
    value_abs: float = 1.0e-5
    value_rel: float = 1.0e-4


@dataclass
class Row:
    """One line of the table of largest differences."""

    name: str
    max_abs: float
    #: ``max_abs`` divided by the largest absolute PC value.
    relative: float
    limit: float
    ok: bool
    #: Where the largest difference is (a step number, a sample, an index) for the report.
    where: str = ""
    #: Parameters only: ``max_abs`` divided by the largest change training made to the tensor on the PC.
    relative_to_update: float | None = None
    #: Loss per step only: the first step whose difference is outside its tolerance, if any.
    first_failed: int | None = None


@dataclass
class Report:
    """The outcome of a comparison; :func:`format_report` turns it into text."""

    description: str
    backend: str
    device_training: str
    device_lines: int
    steps: int
    #: ``(step, pc, device)`` for every step.
    losses: list[tuple[int, float, float]]
    eval_count: int
    #: phase -> (pc correct, device correct, pc loss, device loss, differing predictions, of them ties)
    evaluation: dict[str, tuple[int, int, float, float, int, int]]
    rows: list[Row]
    #: ``(phase, samples, microseconds)`` from the ``time`` lines of the log, if it has any.
    times: list[tuple[str, int, int]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)
    #: ``fp32`` or ``int8``: the arithmetic of the two sides that are compared.
    data_type: str = "fp32"
    #: int8 cases with a reference: the fp32 training on the PC beside the device, see :func:`_reference`.
    reference: dict[str, Any] | None = None

    @property
    def passed(self) -> bool:
        return not self.failures


def _difference(name: str, pc: np.ndarray, device: np.ndarray, absolute: float, relative: float, where: Any = None) -> Row:
    pc64 = np.asarray(pc, dtype=np.float64)
    device64 = np.asarray(device, dtype=np.float64)
    if pc64.shape != device64.shape:
        raise CompareError(f"{name}: the PC has {pc64.shape} values, the device {device64.shape}")
    scale = float(np.max(np.abs(pc64))) if pc64.size else 0.0
    delta = np.abs(pc64 - device64)
    worst = int(np.argmax(delta)) if delta.size else 0
    max_abs = float(delta.flat[worst]) if delta.size else 0.0
    limit = absolute + relative * scale
    finite = bool(np.all(np.isfinite(device64)))
    position = "" if where is None or max_abs == 0.0 else where(np.unravel_index(worst, delta.shape))
    return Row(name, max_abs, max_abs / scale if scale > 0.0 else 0.0, limit, finite and max_abs <= limit, position)


def _check_same_case(pc: PcResult, log: DeviceLog) -> None:
    identity = pc.meta["identity"]
    seen = {
        "model": log.model.get("fingerprint", ""),
        "trainable": log.model.get("trainable_crc", ""),
        "dataset": log.dataset.get("crc", ""),
        "recipe": log.recipe.get("crc", ""),
    }
    names = {"model": "model image", "trainable": "initial weights", "dataset": "data set", "recipe": "recipe"}
    different = [names[key] for key in names if identity[key] != seen[key]]
    if different:
        raise CompareError(
            "the PC result and the device log do not belong to the same case; different on the two sides: "
            + ", ".join(different)
            + " (checksums in the log against those of the case the PC trained). Export once, then run both "
            "sides on that directory."
        )


def _check_data_type(pc: PcResult, log: DeviceLog) -> str:
    """The arithmetic both sides computed in; raises when they did not use the same."""
    device = "int8" if log.recipe.get("training_data_type") == "int8" else "fp32"
    if device != pc.data_type:
        if device == "int8":
            raise CompareError(
                "the device trained in int8, the PC result is an fp32 training: compare the device with the int8 "
                "simulation (train_pc.py --backend int8, pc_int8.npz); the fp32 result can be shown beside it (--fp32)"
            )
        raise CompareError("the device trained in fp32, the PC result is an int8 simulation")
    if device == "int8":
        # What the simulation assumed about the runtime and the model input must be what the device used.
        expected = pc.meta["quantization"]
        for key in ("input_scale", "gradient_scale"):
            if key not in log.quantization or np.float32(expected[key]) != log.quantization[key]:
                raise CompareError(f"the device log names another {key.replace('_', ' ')} than the int8 simulation used")
        if log.quantization.get("input_zero_point") != expected["input_zero_point"]:
            raise CompareError("the device log names another input zero point than the int8 simulation used")
    return device


def _reference(reference: PcResult, pc: PcResult, log: DeviceLog) -> dict[str, Any]:
    """The fp32 training of the same model beside the int8 training on the device."""
    if reference.data_type != "fp32":
        raise CompareError("the reference must be an fp32 training (pc_numpy.npz or pc_torch.npz)")
    theirs, ours = reference.meta["identity"], pc.meta["identity"]
    if any(theirs[key] != ours[key] for key in ("dataset", "recipe")) or reference.meta["arch"] != pc.meta["arch"]:
        raise CompareError("the fp32 reference was trained on another case (other model, data set or recipe)")
    summary: dict[str, Any] = {"backend": reference.meta["backend"], "eval_count": int(reference.meta["eval_count"]), "phases": {}}
    for phase, outputs, correct_key, loss_key in (
        ("before", reference.outputs_before, "correct_before", "loss_before"),
        ("after", reference.outputs_after, "correct_after", "loss_after"),
    ):
        if phase not in log.evaluations:
            continue
        evaluation = log.evaluations[phase]
        different = None
        if evaluation.outputs.size:
            different = int(np.sum(np.argmax(outputs, axis=1) != evaluation.predicted))
        summary["phases"][phase] = (int(reference.meta[correct_key]), evaluation.correct, float(reference.meta[loss_key]), float(evaluation.loss), different)
    if log.step_loss.size and log.step_loss.shape == reference.step_loss.shape:
        last = min(8, int(log.step_loss.size))
        summary["first_step"] = (float(reference.step_loss[0]), float(log.step_loss[0]))
        summary["last_steps"] = (last, float(np.mean(reference.step_loss[-last:], dtype=np.float64)), float(np.mean(log.step_loss[-last:], dtype=np.float64)))
    return summary


def compare(
    manifest: dict[str, Any],
    pc: PcResult,
    log: DeviceLog,
    tolerances: Tolerances = Tolerances(),
    inference_only: bool = False,
    initial_state: dict[str, np.ndarray] | None = None,
    reference: PcResult | None = None,
) -> Report:
    """Compares a PC result with a device log of the same case.

    ``manifest`` is the manifest of the case (for the parameter map). ``inference_only``
    accepts a log of a device program without training support and compares what such a
    program produces: the evaluation before training. With ``initial_state``, the weights
    training started from, the difference of every trained tensor is also given relative to
    the largest change training made to it. ``reference`` is the fp32 training of an int8
    case; it is reported beside the device and not part of the verdict.
    """
    if log.status != "ok":
        raise CompareError(f"the device run failed: {log.error or 'no error line in the log'}")
    _check_same_case(pc, log)
    data_type = _check_data_type(pc, log)
    trained = log.training == "enabled"
    report = Report(
        pc.meta["description"], pc.meta["backend"], log.training, log.lines, int(pc.step_loss.shape[0]), [], int(pc.meta["eval_count"]), {}, []
    )
    report.data_type = data_type
    if data_type == "int8":
        report.notes.append(
            "int8 case: the PC side is the simulation of the device's quantised arithmetic; int8 weights must be identical"
        )
        if pc.meta.get("closest_rounding") is not None:
            report.notes.append(
                f"the closest rounding of a loss gradient in the simulation was {pc.meta['closest_rounding']:.1e} of a grid step from "
                f"its boundary (step {pc.meta['closest_rounding_step']}); a last-bit difference of exp() or log() moves a gradient by a few 1e-6"
            )
    if reference is not None:
        if data_type != "int8":
            raise CompareError("an fp32 reference belongs to an int8 case; this case is compared in fp32 anyway")
        report.reference = _reference(reference, pc, log)
    report.times = [(entry["phase"], int(entry["samples"]), int(entry["micros"])) for entry in log.times]
    if not trained:
        note = "the device program was built without training support: only the evaluation before training is compared"
        report.notes.append(note)
        if not inference_only:
            report.failures.append("the device did not train (pass --inference-only to accept a comparison of the inference alone)")

    # --- loss per step ------------------------------------------------------------------------
    if trained:
        if log.step_loss.shape != pc.step_loss.shape:
            raise CompareError(f"the PC ran {pc.step_loss.shape[0]} steps, the device log holds {log.step_loss.shape[0]}")
        report.losses = [(step, float(pc.step_loss[step]), float(log.step_loss[step])) for step in range(report.steps)]
        delta = np.abs(pc.step_loss.astype(np.float64) - log.step_loss.astype(np.float64))
        limits = tolerances.loss_abs + tolerances.loss_rel * np.abs(pc.step_loss.astype(np.float64))
        worst = int(np.argmax(delta))
        scale = abs(float(pc.step_loss[worst]))
        outside = np.flatnonzero(~((delta <= limits) & np.isfinite(log.step_loss)))
        report.rows.append(
            Row(
                "loss per step",
                float(delta[worst]),
                float(delta[worst]) / scale if scale > 0.0 else 0.0,
                float(limits[worst]),
                outside.size == 0,
                f"step {worst}",
                first_failed=int(outside[0]) if outside.size else None,
            )
        )

    # --- evaluation -----------------------------------------------------------------------------
    labels = pc.eval_labels
    phases = [("before", pc.outputs_before, "correct_before", "loss_before")]
    if trained:
        phases.append(("after", pc.outputs_after, "correct_after", "loss_after"))
    for phase, pc_outputs, correct_key, loss_key in phases:
        if phase not in log.evaluations:
            raise CompareError(f"the device log holds no evaluation {phase} training")
        evaluation = log.evaluations[phase]
        if evaluation.total != report.eval_count:
            raise CompareError(f"the PC evaluated {report.eval_count} samples, the device {evaluation.total}")
        pc_loss, device_loss = float(pc.meta[loss_key]), float(evaluation.loss)
        loss_limit = tolerances.loss_abs + tolerances.loss_rel * abs(pc_loss)
        report.rows.append(
            Row(
                f"evaluation loss {phase} training",
                abs(pc_loss - device_loss),
                abs(pc_loss - device_loss) / abs(pc_loss) if pc_loss != 0.0 else 0.0,
                loss_limit,
                bool(np.isfinite(device_loss) and abs(pc_loss - device_loss) <= loss_limit),
            )
        )
        differing = ties = 0
        if evaluation.outputs.size:
            if not np.array_equal(evaluation.labels, labels):
                raise CompareError("the labels of the evaluation samples in the log are not those of the case")
            row = _difference(
                f"outputs {phase} training",
                pc_outputs,
                evaluation.outputs,
                tolerances.value_abs,
                tolerances.value_rel,
                lambda index: f"sample {index[0]}, output {index[1]}",
            )
            report.rows.append(row)
            pc_predicted = np.argmax(pc_outputs, axis=1)
            top = np.sort(pc_outputs.astype(np.float64), axis=1)
            margin = top[:, -1] - top[:, -2]
            different = pc_predicted != evaluation.predicted
            differing = int(np.sum(different))
            ties = int(np.sum(different & (margin <= 2.0 * row.limit)))
            if differing != ties:
                report.failures.append(
                    f"{differing - ties} evaluation sample(s) are classified differently {phase} training although "
                    "their PC outputs are not a tie"
                )
        else:
            report.notes.append(f"the log holds no model outputs {phase} training (--no-outputs): they are not compared")
            if abs(int(pc.meta[correct_key]) - evaluation.correct) != 0:
                report.failures.append(f"the number of correct samples {phase} training differs and the outputs are not in the log")
        report.evaluation[phase] = (int(pc.meta[correct_key]), evaluation.correct, pc_loss, device_loss, differing, ties)

    # --- trained parameters -------------------------------------------------------------------------
    if trained:
        by_layer = {entry["layer"]: entry for entry in manifest["parameter_map"]}
        seen_names: list[str] = []
        for layer in sorted(log.parameters):
            parameters = log.parameters[layer]
            entry = by_layer.get(layer)
            if entry is None or entry.get("folded"):
                raise CompareError(
                    f"the device trained layer {layer} ({parameters.kind}), whose parameters have no counterpart in the PC model"
                )
            names = list(entry["weights"]) + list(entry["bias"])
            seen_names += names
            if parameters.weight_values is None or parameters.bias_values is None:
                report.notes.append(f"the log holds no parameter values of layer {layer} (--no-parameters): they are not compared")
                continue
            for block, block_names, quantized in (
                (parameters.weight_values, list(entry["weights"]), parameters.encoding == "int8"),
                (parameters.bias_values, list(entry["bias"]), False),
            ):
                offset = 0
                for name in block_names:
                    final = pc.state[name]
                    values = block[offset : offset + final.size]
                    offset += final.size
                    if values.size != final.size:
                        raise CompareError(f"layer {layer} of the device holds fewer values than '{name}' and the tensors before it")
                    where = lambda index: "index " + ",".join(str(int(i)) for i in index)  # noqa: E731
                    if quantized:
                        # int8 weights: the codes themselves, which must be the same on both sides.
                        if name not in pc.codes:
                            raise CompareError(f"the device stores '{name}' as int8, the PC result holds no int8 values of it")
                        row = _difference(f"{name} (int8)", pc.codes[name], values.reshape(final.shape), 0.0, 0.0, where)
                        different = int(np.sum(pc.codes[name].reshape(-1) != values))
                        if different:
                            report.notes.append(f"{different} of {values.size} int8 values of {name} differ")
                    else:
                        row = _difference(name, final, values.reshape(final.shape), tolerances.value_abs, tolerances.value_rel, where)
                        if initial_state is not None and name in initial_state:
                            update = float(np.max(np.abs(final.astype(np.float64) - initial_state[name].astype(np.float64))))
                            row.relative_to_update = row.max_abs / update if update > 0.0 else None
                    report.rows.append(row)
                if offset != block.size:
                    raise CompareError(f"layer {layer} of the device holds more values than the PC tensors {', '.join(names)}")
        if sorted(seen_names) != sorted(pc.meta["trained_parameters"]):
            raise CompareError(
                "the two sides trained different parameters: the PC " + ", ".join(pc.meta["trained_parameters"]) + "; the device " + (", ".join(seen_names) or "none")
            )

    for row in report.rows:
        if not row.ok:
            # The step of the first difference outside its tolerance tells a different computation
            # (from the first steps on) from rounding that a recipe amplifies (late in the run).
            first = "" if row.first_failed is None else f"; the first step outside its tolerance is step {row.first_failed} of {report.steps}"
            report.failures.append(f"{row.name}: difference {row.max_abs:.3e} exceeds the tolerance {row.limit:.3e}{first}")
    return report


# --- text -----------------------------------------------------------------------------------------------


def _loss_rows(report: Report, all_steps: bool) -> list[tuple[int, float, float]]:
    if all_steps or report.steps <= 16:
        return report.losses
    stride = max(1, (report.steps - 8) // 8)
    chosen = sorted(set(list(range(4)) + list(range(4, report.steps - 4, stride)) + list(range(report.steps - 4, report.steps))))
    return [report.losses[step] for step in chosen]


def format_report(report: Report, all_steps: bool = False) -> str:
    """The comparison as a text table."""
    lines = [
        f"Case: {report.description}",
        f"PC: {report.backend} backend. Device: training {report.device_training.replace('_', ' ')}, log of {report.device_lines} lines, checksums correct.",
        "Model, initial weights, data set and recipe are the same on both sides.",
        "",
    ]
    if report.losses:
        shown = _loss_rows(report, all_steps)
        lines.append(f"Loss per step ({len(shown)} of {report.steps} steps shown)" if len(shown) != report.steps else "Loss per step")
        lines.append(f"  {'step':>6}  {'PC':>14}  {'device':>14}  {'difference':>12}")
        previous = -1
        for step, pc_loss, device_loss in shown:
            if step != previous + 1:
                lines.append(f"  {'...':>6}")
            lines.append(f"  {step:>6}  {pc_loss:>14.7f}  {device_loss:>14.7f}  {device_loss - pc_loss:>12.2e}")
            previous = step
        lines.append("")
    lines.append(f"Evaluation split ({report.eval_count} samples)")
    lines.append(f"  {'':<32}  {'PC':>12}  {'device':>12}")
    for phase, (pc_correct, device_correct, pc_loss, device_loss, differing, ties) in report.evaluation.items():
        lines.append(f"  {'correct ' + phase + ' training':<32}  {pc_correct:>12}  {device_correct:>12}")
        lines.append(f"  {'accuracy ' + phase + ' training':<32}  {100.0 * pc_correct / report.eval_count:>11.2f}%  {100.0 * device_correct / report.eval_count:>11.2f}%")
        lines.append(f"  {'loss ' + phase + ' training':<32}  {pc_loss:>12.7f}  {device_loss:>12.7f}")
        tie_text = f" ({ties} of them ties within the tolerance)" if differing else ""
        lines.append(f"  {'different predictions ' + phase:<32}  {differing:>12}{tie_text}")
    lines.append("")
    lines.append("Largest differences")
    lines.append(f"  {'':<32}  {'absolute':>10}  {'relative':>10}  {'of update':>10}  {'tolerance':>10}  {'':<4}  where")
    for row in report.rows:
        update = f"{row.relative_to_update:>10.2e}" if row.relative_to_update is not None else f"{'':>10}"
        lines.append(
            f"  {row.name:<32}  {row.max_abs:>10.2e}  {row.relative:>10.2e}  {update}  {row.limit:>10.2e}  {'ok' if row.ok else 'FAIL':<4}  {row.where}"
        )
    lines.append("  relative: divided by the largest absolute PC value of the row (loss per step: by the PC loss of that step)")
    lines.append("  of update: divided by the largest change training made to that tensor on the PC")
    lines.append("")
    if report.times:
        names = {"eval_before": "inference before training", "train": "training", "eval_after": "inference after training"}
        lines.append("Time on the device (calls of the runtime only)")
        for phase, samples, micros in report.times:
            per_sample = micros / samples / 1000.0 if samples else 0.0
            lines.append(f"  {names.get(phase, phase):<32}  {samples:>6} samples  {micros / 1.0e6:>10.3f} s  {per_sample:>10.3f} ms per sample")
        lines.append("")
    if report.reference is not None:
        reference = report.reference
        count = reference["eval_count"]
        lines.append(f"int8 on the device beside the fp32 training of the same model on the PC ({reference['backend']} backend; not part of the verdict)")
        lines.append(f"  {'':<32}  {'fp32, PC':>12}  {'int8, device':>12}")
        for phase, (pc_correct, device_correct, pc_loss, device_loss, different) in reference["phases"].items():
            lines.append(f"  {'correct ' + phase + ' training':<32}  {pc_correct:>12}  {device_correct:>12}")
            lines.append(f"  {'accuracy ' + phase + ' training':<32}  {100.0 * pc_correct / count:>11.2f}%  {100.0 * device_correct / count:>11.2f}%")
            lines.append(f"  {'loss ' + phase + ' training':<32}  {pc_loss:>12.7f}  {device_loss:>12.7f}")
            if different is not None:
                lines.append(f"  {'different predictions ' + phase:<32}  {different:>12}")
        if "first_step" in reference:
            lines.append(f"  {'loss of the first step':<32}  {reference['first_step'][0]:>12.7f}  {reference['first_step'][1]:>12.7f}")
            last, pc_mean, device_mean = reference["last_steps"]
            lines.append(f"  {f'mean loss of the last {last} steps':<32}  {pc_mean:>12.7f}  {device_mean:>12.7f}")
        lines.append("")
    lines += [f"Note: {note}" for note in report.notes]
    if report.passed:
        lines.append("Verdict: PASS, every difference is within its tolerance")
    else:
        lines.append("Verdict: FAIL")
        lines += [f"  {failure}" for failure in report.failures]
        if report.losses and report.data_type == "int8":
            lines.append(
                "  An int8 training is not continuous: where exp() of numpy and of the runtime differ in the last bit and a loss"
            )
            lines.append(
                "  gradient lies next to a rounding boundary, one weight can come out one step apart, and later steps build on it."
            )
            lines.append("  The note above says how close the simulation came to that (README.md, section 6).")
        elif report.losses:
            lines.append(
                "  Differences that are at rounding level in the first steps and grow later can come from a recipe that amplifies"
            )
            lines.append("  rounding: train_pc.py --sensitivity measures that (README.md, section 10).")
    return "\n".join(line.rstrip() for line in lines)
