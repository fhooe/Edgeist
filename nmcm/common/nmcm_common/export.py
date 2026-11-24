"""The export pipeline: passes with their verification, then the binary writer and the output files.

Everything here works on the framework-neutral representation and needs numpy
only. The parser application (``nmcm_parser``) builds the graph from PyTorch
and calls :func:`export_graph` and :func:`write_outputs`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from nmcm_common.executor.quantized import run_quantized
from nmcm_common.executor.reference import run_graph
from nmcm_common.ir.graph import Graph, GraphError
from nmcm_common.ir.ops import RUNTIME_BATCHNORM_EPS
from nmcm_common.nmcf.config_md import layout_config
from nmcm_common.nmcf.layout import DEFAULT_LAYOUT
from nmcm_common.nmcf.reader import json_objects, read_model, to_graph
from nmcm_common.nmcf.writer import (
    ModelImages,
    WriterOptions,
    check_model_input_readers,
    stored_batchnorm_variance,
    write_model,
)
from nmcm_common.numeric import round_to_float16
from nmcm_common.passes.fold_batchnorm import fold_batchnorm
from nmcm_common.passes.fuse_activations import fuse_activations
from nmcm_common.passes.quantize import (
    U8Input,
    calibrate,
    fold_input_normalization,
    normalize_input,
    verify_quantized,
)
from nmcm_common.passes.split_recurrent import split_stacked_recurrent
from nmcm_common.passes.verify import (
    EXACT_RTOL,
    FOLD_ATOL,
    FOLD_RTOL,
    Verification,
    VerificationError,
    compare_outputs,
    default_verification_inputs,
    verify_equivalent,
)


@dataclass
class ExportOptions:
    """All settings of an export. Nothing that changes the model is on unless it says so here."""

    #: Model format layout: 3 (default) or 2.
    layout: int = DEFAULT_LAYOUT
    #: ``version`` field (``MM.mm.pp``); default ``03.00.00`` / ``02.00.00``.
    version: str | None = None
    #: Fold BatchNorm into the Conv2d/Linear in front of it. Default off: the folded
    #: BatchNorm parameters can no longer be trained on the device.
    fold_batchnorm: bool = False
    #: Fuse activations into Conv2d/Linear/Add (needs layout 3). Default off.
    fuse_activations: bool = False
    #: ``frozen`` (default): fuse HardSwish only into layers that no gradient has to pass; ``never``.
    fuse_hardswish: str = "frozen"
    #: Split stacked LSTM/GRU into single layers. Default on: the format holds single layers only.
    split_stacked_recurrent: bool = True
    #: Treat every parameter as frozen (a model that is not trained on the device). Default off.
    freeze_all: bool = False
    #: Quantise to int8 from calibration inputs (needs layout 3 and calibration data). Default off.
    quantize: bool = False
    #: ``per-channel`` (default) or ``per-layer`` weight scales of Conv2d.
    conv_weight_scales: str = "per-channel"
    #: The ``inference_u8`` input convention (needs ``quantize``). Default off (``None``).
    u8_input: U8Input | None = None
    #: Largest accepted quantisation error of the model output, as a fraction of the output range.
    quantization_tolerance: float = 0.1
    #: Encoding of float parameters: ``float32`` (default) or ``float16``.
    param_encoding: str = "float32"
    #: Where frozen parameters are stored: ``trainable`` (default) or ``model``; see :class:`WriterOptions`.
    frozen_placement: str = "trainable"
    #: Verify every pass and the written files with the reference executor. Default on.
    verify: bool = True
    #: Number of random inputs for the verification when no calibration data is given.
    verify_samples: int = 4


@dataclass
class ExportResult:
    """What :func:`export_graph` produced."""

    graph: Graph
    images: ModelImages
    #: What every step did, in order.
    log: list[str] = field(default_factory=list)
    #: The comparisons that were made (each one passed).
    verifications: list[Verification] = field(default_factory=list)

    def report(self) -> str:
        """The log and the verification results as text."""
        lines = list(self.log)
        if self.verifications:
            lines.append("verification:")
            lines += ["  " + item.line() for item in self.verifications]
        return "\n".join(lines)


def _interior(size: int, kernel: int, stride: int, padding: int, dilation: int) -> slice:
    """Output positions of a convolution whose window does not touch the padding."""
    first = -(-padding // stride)
    last = (size - 1 - dilation * (kernel - 1) + padding) // stride
    return slice(first, last + 1)


def _verify_input_fold(
    before: Graph, after: Graph, original_inputs: np.ndarray, folded_inputs: np.ndarray, exact: bool
) -> list[Verification]:
    reference = run_graph(before, original_inputs, np.float64, return_all=True)
    candidate = run_graph(after, folded_inputs, np.float64, return_all=True)
    samples = int(folded_inputs.shape[0])
    if exact:
        return [
            compare_outputs("input normalisation fold", reference[-1], candidate[-1], FOLD_RTOL, FOLD_ATOL, samples)
        ]
    first = after.consumers(-1)[0]
    node = after.nodes[first]
    weight = node.params["weight"].data
    rows = _interior(
        after.input_shape[1],
        weight.shape[2],
        node.attrs["stride"][0],
        node.attrs["padding"][0],
        node.attrs["dilation"][0],
    )
    cols = _interior(
        after.input_shape[2],
        weight.shape[3],
        node.attrs["stride"][1],
        node.attrs["padding"][1],
        node.attrs["dilation"][1],
    )
    inner = compare_outputs(
        "input normalisation fold, first layer away from the border",
        reference[first][:, :, rows, cols],
        candidate[first][:, :, rows, cols],
        FOLD_RTOL,
        FOLD_ATOL,
        samples,
    )
    deviation = float(np.max(np.abs(reference[-1] - candidate[-1])))
    accepted = Verification(
        "input normalisation fold, model output (border mismatch accepted, not checked)",
        deviation,
        float("inf"),
        samples,
    )
    return [inner, accepted]


def export_graph(graph: Graph, options: ExportOptions | None = None, calibration: Any = None) -> ExportResult:
    """Runs the enabled passes on ``graph``, verifies them and encodes the result.

    ``calibration`` is a batch of inputs, shape ``(samples,) + graph.input_shape``:
    real-valued model inputs, or 8-bit pixel values when ``options.u8_input`` is
    set. It is required for ``quantize`` and otherwise used as verification
    input (random inputs are used when it is missing).

    Raises :class:`~nmcm_common.passes.verify.VerificationError` when a pass or
    the written model does not reproduce the outputs within its tolerance.
    """
    options = options or ExportOptions()
    if options.u8_input is not None and not options.quantize:
        raise GraphError("the inference_u8 convention needs the int8 quantisation (quantize)")
    if options.quantize and calibration is None:
        raise GraphError("quantisation needs calibration inputs")
    if options.quantize and options.layout != 3:
        raise GraphError("quantisation scales need layout 3")
    if options.fuse_activations and options.layout != 3:
        raise GraphError("fused activations need layout 3; layout 2 has no activation field")

    current = graph.copy()
    current.validate()
    # No pass adds or removes a reader of the model input, so this can be said before any work is done.
    check_model_input_readers(current)
    log: list[str] = []
    checks: list[Verification] = []

    # Inputs in the domain of the model as it was given.
    pixels = None
    if calibration is not None:
        data = np.asarray(calibration)
        if tuple(data.shape[1:]) != current.input_shape or data.shape[0] == 0:
            raise GraphError(
                f"calibration inputs must have shape (samples,) + {current.input_shape}, got {tuple(data.shape)}"
            )
        if options.u8_input is not None:
            if np.any(data < 0) or np.any(data > 255) or np.any(data != np.floor(data)):
                raise GraphError("with inference_u8 the calibration inputs must be pixel values 0..255")
            pixels = data.astype(np.float64)
            unit = pixels * float(options.u8_input.scale)
            inputs = normalize_input(unit, options.u8_input.mean, options.u8_input.std)
        else:
            inputs = data.astype(np.float64)
    else:
        inputs = default_verification_inputs(current, options.verify_samples).astype(np.float64)

    def run_pass(name: str, function: Any, rtol: float, atol: float, *args: Any) -> None:
        nonlocal current
        changed, lines = function(current, *args)
        log.extend(lines)
        if lines and options.verify:
            checks.append(verify_equivalent(name, current, changed, inputs, rtol, atol))
        current = changed

    if options.freeze_all:
        count = 0
        for node in current.nodes:
            for param in node.params.values():
                count += int(param.trainable)
                param.trainable = False
        log.append(f"freeze_all: marked {count} trainable parameter tensor(s) as frozen")
    if options.split_stacked_recurrent:
        run_pass("split stacked recurrent layers", split_stacked_recurrent, EXACT_RTOL, 0.0)
    if options.fold_batchnorm:
        run_pass("fold BatchNorm", fold_batchnorm, FOLD_RTOL, FOLD_ATOL)
    if options.fuse_activations:
        run_pass("fuse activations", fuse_activations, EXACT_RTOL, 0.0, options.fuse_hardswish)

    if options.quantize:
        float_inputs = inputs
        if options.u8_input is not None:
            u8 = options.u8_input
            float_inputs = pixels * float(u8.scale)
            if np.any(np.asarray(u8.mean, dtype=np.float64) != 0.0) or np.any(
                np.asarray(u8.std, dtype=np.float64) != 1.0
            ):
                folded, lines = fold_input_normalization(current, u8.mean, u8.std, u8.allow_border_mismatch)
                log.extend(lines)
                if options.verify:
                    exact = not any(line.startswith("WARNING") for line in lines)
                    checks.extend(_verify_input_fold(current, folded, inputs, float_inputs, exact))
                current = folded
        quantized, lines = calibrate(current, float_inputs, options.conv_weight_scales, options.u8_input)
        log.extend(lines)
        if options.verify:
            checks.append(
                verify_quantized(
                    "int8 quantisation against the float model" + (" (inference_u8)" if pixels is not None else ""),
                    current,
                    quantized,
                    float_inputs,
                    options.quantization_tolerance,
                    pixels,
                )
            )
        current = quantized
        inputs = float_inputs

    writer_options = WriterOptions(
        layout=options.layout,
        version=options.version,
        param_encoding=options.param_encoding,
        frozen_placement=options.frozen_placement,
    )
    images = write_model(current, writer_options)
    log.extend(images.notes)
    log.append(
        f"wrote layout {images.layout} (version {images.version}): {len(current.nodes)} layers, "
        f"model image {len(images.model)} bytes, trainable image {len(images.trainable)} bytes"
    )
    if options.verify:
        checks.append(_verify_read_back(current, images, inputs, options.param_encoding))
    return ExportResult(current, images, log, checks)


def _as_written(graph: Graph, encoding: str) -> Graph:
    """The float graph with its parameters as the writer stores them.

    BatchNorm variances carry the eps difference to the runtime's 1e-5, and
    float16 parameters are rounded like the runtime rounds (halves away from zero).
    """
    stored = graph.copy()
    for node in stored.nodes:
        if node.kind in ("BatchNorm1d", "BatchNorm2d"):
            node.params["running_var"].data = stored_batchnorm_variance(node)
            node.attrs["eps"] = RUNTIME_BATCHNORM_EPS
        if encoding == "float16":
            for param in node.params.values():
                param.data = round_to_float16(param.data)
    return stored


def _verify_read_back(graph: Graph, images: ModelImages, inputs: np.ndarray, encoding: str) -> Verification:
    """Decodes the written images and checks that they compute exactly what was meant to be written."""
    decoded = to_graph(read_model(images.model, images.trainable))
    samples = int(inputs.shape[0])
    if graph.is_quantized():
        reference = run_quantized(graph, inputs)
        candidate = run_quantized(decoded, inputs)
        return compare_outputs("written images decoded and simulated in int8", reference, candidate, 0.0, 0.0, samples)
    reference = run_graph(_as_written(graph, encoding), inputs, np.float64)
    candidate = run_graph(decoded, inputs, np.float64)
    what = "written images decoded" + (" (float16 parameters)" if encoding == "float16" else "")
    return compare_outputs(what, reference, candidate, EXACT_RTOL, 0.0, samples)


def write_outputs(
    result: ExportResult,
    hex_out_dir: str,
    header_out_dir: str | None = None,
    write_json: bool = True,
    json_data: bool = True,
) -> list[str]:
    """Writes ``model.hex``, ``model_trainable.hex``, ``model.json`` and the three C++ headers.

    ``header_out_dir=None`` skips the headers, ``write_json=False`` the JSON
    file and ``json_data=False`` the parameter values inside it. Returns the
    paths that were written.
    """
    # Imported here so that the pipeline itself does not depend on the file helpers.
    from nmcm_common.utils.header_writer import HeaderWriter  # pylint: disable=import-outside-toplevel
    from nmcm_common.utils.hex_writer import HexWriter  # pylint: disable=import-outside-toplevel
    from nmcm_common.utils.json_writer import JSONWriter  # pylint: disable=import-outside-toplevel

    os.makedirs(hex_out_dir, exist_ok=True)
    images = result.images
    written = HexWriter(os.path.join(hex_out_dir, "model.hex")).write(images.model, images.trainable)
    if write_json:
        decoded = read_model(images.model, images.trainable)
        path = os.path.join(hex_out_dir, "model.json")
        JSONWriter(path).writeJSON(json_objects(decoded, json_data))
        written.append(path)
    if header_out_dir is not None:
        os.makedirs(header_out_dir, exist_ok=True)
        writer = HeaderWriter(
            os.path.join(header_out_dir, "model_types.h"),
            os.path.join(header_out_dir, "model_structs.h"),
            os.path.join(header_out_dir, "model_enums.h"),
        )
        writer.write(layout_config(images.layout, images.version, len(result.graph.nodes)))
        written += [writer.type_file, writer.struct_file, writer.enum_file]
    return written


__all__ = [
    "EXACT_RTOL",
    "ExportOptions",
    "ExportResult",
    "FOLD_ATOL",
    "FOLD_RTOL",
    "VerificationError",
    "export_graph",
    "write_outputs",
]
