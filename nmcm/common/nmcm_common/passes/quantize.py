"""Quantisation calibration and the ``inference_u8`` input convention (plan section 4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from nmcm_common.executor.quantized import run_quantized, run_quantized_u8
from nmcm_common.executor.reference import run_graph
from nmcm_common.ir.graph import Graph, GraphError, Param, UnsupportedError
from nmcm_common.ir.ops import MODEL_INPUT, RECURRENT_GATES
from nmcm_common.numeric import round_half_away
from nmcm_common.passes.verify import Verification, VerificationError, compare_outputs

#: Layers whose int8 output keeps the scale and zero point of their input: they only move or
#: select values, so sharing the parameters makes them exact in int8.
SCALE_PRESERVING_KINDS = ("Flatten", "Dropout", "MaxPool2d")

#: Accepted values of ``conv_weight_scales``.
CONV_WEIGHT_SCALE_MODES = ("per-channel", "per-layer")

#: ``inputZeroPoint`` of the ``inference_u8`` convention: pixel 0 maps to int8 -128.
U8_INPUT_ZERO_POINT = -128


@dataclass
class U8Input:
    """The ``inference_u8`` convention for 8-bit pixel inputs.

    The original model expects ``(pixel * scale - mean[c]) / std[c]``. The
    exporter folds ``mean`` and ``std`` into the first layer, so the exported
    model expects ``pixel * scale``; the model header gets ``inputScale = scale``
    (pixel units) and ``inputZeroPoint = -128``. ``inference_u8(pixel)`` then
    equals ``inference(pixel * scale)`` exactly.
    """

    scale: float = 1.0 / 255.0
    mean: Sequence[float] = (0.0,)
    std: Sequence[float] = (1.0,)
    #: Accept that a zero-padded first convolution with a non-zero mean differs at the image border.
    allow_border_mismatch: bool = False


def affine_parameters(low: float, high: float) -> tuple[float, int]:
    """Scale and zero point of an asymmetric int8 tensor that covers ``[low, high]`` and 0.

    ``real = (q - zero_point) * scale``; ``min(low, 0)`` maps to -128 and
    ``max(high, 0)`` to 127. A tensor that is 0 everywhere gets scale 1.
    """
    low = min(float(low), 0.0)
    high = max(float(high), 0.0)
    if not np.isfinite(low) or not np.isfinite(high):
        raise GraphError("calibration produced a non-finite tensor range")
    if high == low:
        return 1.0, 0
    scale = float(np.float32((high - low) / 255.0))
    if scale <= 0.0:
        raise GraphError("calibration produced a tensor range too small for a float32 scale")
    zero_point = int(np.clip(round_half_away(np.float64(-128.0 - low / scale)), -128, 127))
    return scale, zero_point


def quantize_weights(weight: np.ndarray, per_channel: bool) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric int8 weights: ``real = q * scale[c]`` with ``scale = max|w| / 127``.

    Returns the int8 tensor and the float32 scales (one per output channel, or
    one for the layer). A channel that is 0 everywhere gets scale 1. Weights are
    rounded to the nearest step, exact halves away from zero, like every other
    rounding to int8 in the exporter and in the runtime.
    """
    values = weight.astype(np.float64)
    if per_channel:
        max_abs = np.max(np.abs(values.reshape(values.shape[0], -1)), axis=1)
    else:
        max_abs = np.array([np.max(np.abs(values))])
    scales = np.where(max_abs > 0.0, max_abs / 127.0, 1.0).astype(np.float32)
    if np.any(scales <= 0.0):
        raise GraphError("weights are too small for a float32 weight scale")
    shaped = scales.astype(np.float64).reshape((-1,) + (1,) * (values.ndim - 1))
    quantized = np.clip(round_half_away(values / shaped), -127, 127).astype(np.int8)
    return quantized, scales


def _first_layer(graph: Graph) -> int:
    readers = graph.consumers(MODEL_INPUT)
    if len(readers) != 1:
        raise UnsupportedError("the model input must feed exactly one layer to fold an input normalisation into it")
    return readers[0]


def _per_channel(values: Sequence[float], channels: int, what: str) -> np.ndarray:
    array = np.atleast_1d(np.asarray(values, dtype=np.float64))
    if array.ndim != 1 or array.size not in (1, channels):
        raise GraphError(f"{what} must have 1 or {channels} values, got {array.size}")
    return np.full(channels, array[0]) if array.size == 1 else array


def fold_input_normalization(
    graph: Graph, mean: Sequence[float], std: Sequence[float], allow_border_mismatch: bool = False
) -> tuple[Graph, list[str]]:
    """Folds ``x = (u - mean[c]) / std[c]`` into the first layer, so that the new graph takes ``u``.

    The first layer must be a ``Conv2d`` (per-channel ``mean``/``std``) or a
    ``Linear`` (one value, or one per input feature) with float weights::

        weight'[o, c, ...] = weight[o, c, ...] / std[c]
        bias'[o]           = bias[o] - sum over c and kernel taps of weight[o, c, ...] * mean[c] / std[c]

    This is exact unless the layer is a zero-padded convolution and some mean is
    not 0: the original model pads the normalised image with 0, which is the
    colour ``mean``, while the new one pads ``u`` with 0. Then the outputs next
    to the border differ; the function refuses unless ``allow_border_mismatch``.
    """
    result = graph.copy()
    index = _first_layer(result)
    node = result.nodes[index]
    what = result.describe(index)
    if node.kind not in ("Conv2d", "Linear"):
        raise UnsupportedError(f"{what}: an input normalisation can only be folded into a Conv2d or Linear layer")
    weight = node.params["weight"]
    if weight.data.dtype == np.int8:
        raise GraphError(f"{what}: fold the input normalisation before the calibration pass")
    channels = result.input_shape[0]
    mean_c = _per_channel(mean, channels, "mean")
    std_c = _per_channel(std, channels, "std")
    if np.any(std_c <= 0.0) or not np.all(np.isfinite(std_c)) or not np.all(np.isfinite(mean_c)):
        raise GraphError("std must be positive and mean and std must be finite")
    gain = 1.0 / std_c
    shift = -mean_c / std_c
    values = weight.data.astype(np.float64)
    log: list[str] = []
    if node.kind == "Linear":
        new_weight = values * gain.reshape(1, -1)
        delta = values @ shift
    else:
        groups = node.attrs["groups"]
        per_group = values.shape[1]
        group_of_output = np.arange(values.shape[0]) // (values.shape[0] // groups)
        channel = group_of_output[:, None] * per_group + np.arange(per_group)[None, :]
        new_weight = values * gain[channel][:, :, None, None]
        delta = np.sum(values * shift[channel][:, :, None, None], axis=(1, 2, 3))
        if tuple(node.attrs["padding"]) != (0, 0) and np.any(shift != 0.0):
            message = (
                f"{what} is zero padded and the mean is not 0: the original model pads with the mean colour, "
                "the exported one with pixel value 0, so outputs next to the image border differ"
            )
            if not allow_border_mismatch:
                raise UnsupportedError(
                    message + "; pass allow_border_mismatch (--u8_allow_border_mismatch) to accept that"
                )
            log.append("WARNING: " + message)
    if "bias" in node.params:
        old_bias = node.params["bias"].data.astype(np.float64)
        bias_trainable = node.params["bias"].trainable
    else:
        old_bias = np.zeros(values.shape[0])
        bias_trainable = weight.trainable
    node.params["weight"] = Param(new_weight.astype(np.float32), weight.trainable)
    node.params["bias"] = Param((old_bias + delta).astype(np.float32), bias_trainable)
    result.infer_shapes()
    log.insert(0, f"folded the input normalisation (mean {mean_c.tolist()}, std {std_c.tolist()}) into {what}")
    return result, log


def normalize_input(inputs: Any, mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    """``(u - mean[c]) / std[c]`` for a batch ``u`` whose axis 1 is the channel (or feature) axis."""
    x = np.asarray(inputs, dtype=np.float64)
    channels = x.shape[1]
    shape = (1, channels) + (1,) * (x.ndim - 2)
    mean_c = _per_channel(mean, channels, "mean").reshape(shape)
    std_c = _per_channel(std, channels, "std").reshape(shape)
    return (x - mean_c) / std_c


def calibrate(
    graph: Graph,
    inputs: Any,
    conv_weight_scales: str = "per-channel",
    u8_input: U8Input | None = None,
) -> tuple[Graph, list[str]]:
    """Returns a quantised copy of ``graph`` with the semantics of plan section 4.

    ``inputs`` is a batch of calibration inputs in the real-valued domain of
    ``graph``. The float forward pass (float32) gives the range of every tensor.

    - Model input and every layer output: asymmetric int8 with one scale and zero
      point per tensor, from the observed minimum and maximum (always including 0).
      ``Flatten``, ``Dropout`` and ``MaxPool2d`` reuse the parameters of their input.
    - ``Conv2d`` weights: symmetric int8 with one scale per output channel
      (``conv_weight_scales="per-channel"``, default) or one per layer
      (``"per-layer"``). ``Linear`` weights: one scale per layer.
    - Bias: unchanged float32.
    - With ``u8_input`` the input parameters are not calibrated but fixed to
      ``inputScale = u8_input.scale`` and ``inputZeroPoint = -128``; ``inputs``
      must then be ``pixel * scale`` values (fold the normalisation first, see
      :func:`fold_input_normalization`).

    BatchNorm layers must have been folded, and recurrent layers cannot be
    quantised in this round (fully integer recurrent layers are a non-goal of the
    plan); both raise :class:`~nmcm_common.ir.graph.UnsupportedError`.
    """
    if conv_weight_scales not in CONV_WEIGHT_SCALE_MODES:
        raise GraphError(f"conv_weight_scales must be one of {CONV_WEIGHT_SCALE_MODES}, got {conv_weight_scales!r}")
    if graph.is_quantized():
        raise GraphError("the graph is already quantised")
    for index, node in enumerate(graph.nodes):
        if node.kind in ("BatchNorm1d", "BatchNorm2d"):
            raise UnsupportedError(
                f"{graph.describe(index)} cannot be quantised: fold it into the layer in front of it "
                "(--fold_batchnorm); a standalone BatchNorm has no int8 form in the model format"
            )
        if node.kind in RECURRENT_GATES:
            raise UnsupportedError(
                f"{graph.describe(index)} cannot be quantised: integer recurrent layers are outside this round"
            )
    x = np.asarray(inputs, dtype=np.float32)
    if tuple(x.shape[1:]) != graph.input_shape or x.shape[0] == 0:
        raise GraphError(f"calibration inputs must have shape (samples,) + {graph.input_shape}, got {tuple(x.shape)}")
    if not np.all(np.isfinite(x)):
        raise GraphError("calibration inputs contain NaN or infinite values")
    outputs = run_graph(graph, x, np.float32, return_all=True)

    result = graph.copy()
    log: list[str] = []
    if u8_input is not None:
        if not u8_input.scale > 0.0:
            raise GraphError("the inference_u8 pixel scale must be positive")
        if float(x.min()) < -1.0e-6 or float(x.max()) > 255.0 * u8_input.scale * (1.0 + 1.0e-6):
            raise GraphError(
                "with inference_u8 the calibration inputs must be pixel * scale values, i.e. lie in "
                f"[0, {255.0 * u8_input.scale:g}]; got [{float(x.min()):g}, {float(x.max()):g}]"
            )
        result.input_scale = float(np.float32(u8_input.scale))
        result.input_zero_point = U8_INPUT_ZERO_POINT
        log.append(f"input: inference_u8 convention, scale {result.input_scale:.9g} per pixel step, zero point -128")
    else:
        result.input_scale, result.input_zero_point = affine_parameters(float(x.min()), float(x.max()))
        log.append(
            f"input: range [{float(x.min()):.6g}, {float(x.max()):.6g}] -> scale {result.input_scale:.9g}, "
            f"zero point {result.input_zero_point}"
        )

    for index, node in enumerate(result.nodes):
        if node.kind in SCALE_PRESERVING_KINDS:
            source = node.inputs[0]
            if source == MODEL_INPUT:
                node.output_scale, node.output_zero_point = result.input_scale, result.input_zero_point
            else:
                node.output_scale = result.nodes[source].output_scale
                node.output_zero_point = result.nodes[source].output_zero_point
        else:
            node.output_scale, node.output_zero_point = affine_parameters(
                float(outputs[index].min()), float(outputs[index].max())
            )
        if node.kind in ("Conv2d", "Linear"):
            per_channel = node.kind == "Conv2d" and conv_weight_scales == "per-channel"
            weight = node.params["weight"]
            quantized, scales = quantize_weights(weight.data, per_channel)
            node.params["weight"] = Param(quantized, weight.trainable)
            node.weight_scales = scales
            log.append(
                f"{result.describe(index)}: int8 weights, {scales.size} weight scale(s), float32 bias, "
                f"output scale {node.output_scale:.9g}, zero point {node.output_zero_point}"
            )
    result.validate()
    return result, log


def verify_quantized(
    what: str,
    float_graph: Graph,
    quantized_graph: Graph,
    inputs: Any,
    tolerance_fraction: float = 0.1,
    u8_pixels: Any = None,
) -> Verification:
    """Compares the simulated int8 model with the float model on ``inputs``.

    The quantised arithmetic is simulated in numpy
    (:func:`~nmcm_common.executor.quantized.run_quantized`, or
    ``run_quantized_u8`` on ``u8_pixels`` if given). The check passes when the
    largest absolute difference of the model outputs is at most
    ``tolerance_fraction`` times the range (maximum minus minimum) of the float
    outputs on these inputs.
    """
    x = np.asarray(inputs, dtype=np.float32)
    reference = np.asarray(run_graph(float_graph, x, np.float32), dtype=np.float64)
    if u8_pixels is not None:
        candidate = run_quantized_u8(quantized_graph, u8_pixels)
    else:
        candidate = run_quantized(quantized_graph, x)
    span = float(reference.max() - reference.min()) if reference.size else 0.0
    samples = int(x.shape[0])
    try:
        return compare_outputs(what, reference, candidate, 0.0, tolerance_fraction * span, samples)
    except VerificationError as error:
        raise VerificationError(
            f"{error} (quantisation error above {tolerance_fraction:g} of the output range {span:.3e}; "
            "use more representative calibration data or raise the tolerance)"
        ) from None
