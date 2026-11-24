"""Simulation of the int8 arithmetic of a quantised graph (plan section 4).

Semantics:

- Every tensor is int8 with ``real = (q - zero_point) * scale``.
- ``Conv2d`` and ``Linear`` with int8 weights accumulate
  ``sum((x_q - zero_point_x) * w_q)`` in integers, then rescale in float32
  (the target has an FPU): ``real = acc * scale_x * weight_scale[c] + bias``
  with a float32 bias, apply the fused activation and quantise to the output
  tensor. Zero padding contributes nothing because a padded position holds the
  input zero point.
- Every other layer reads its inputs as real values, computes in float32 and
  quantises its result to its own output scale and zero point.
- Rounding is to the nearest integer with exact halves away from zero, as
  ``std::round`` in the runtime's ``quantize_int8`` (numpy's ``rint`` would
  round halves to even); results are clamped to [-128, 127].
- ``inference_u8``: the quantised input is ``clamp(pixel + input_zero_point, -128, 127)``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from nmcm_common.executor.reference import apply_activation, conv2d, evaluate_node, prepare_batch
from nmcm_common.ir.graph import Graph, GraphError, Node
from nmcm_common.ir.ops import MODEL_INPUT
from nmcm_common.numeric import round_half_away


def quantize(values: Any, scale: float, zero_point: int) -> np.ndarray:
    """``clamp(round(value / scale) + zero_point, -128, 127)`` as int8, evaluated in float32.

    Like ``quantize_int8`` of the runtime: the division is a float32 division,
    exact halves round away from zero (``std::round``), and a value that is not
    finite becomes real 0 (the zero point), as does every value when the scale
    is not a positive finite number. A finite value whose quotient is beyond
    the float32 range saturates like every other value that is too large: the
    quotient is infinite and the clamp brings it to -128 or 127.
    """
    data = np.asarray(values, dtype=np.float32)
    scale32 = np.float32(scale)
    if not (np.isfinite(scale32) and scale32 > 0):
        return np.full(data.shape, np.clip(zero_point, -128, 127), dtype=np.int8)
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        finite = np.isfinite(data)
        scaled = np.where(finite, data, np.float32(0.0)) / scale32
        rounded = round_half_away(scaled)
    return np.clip(rounded + np.float32(zero_point), -128, 127).astype(np.int8)


def dequantize(values: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """``(q - zero_point) * scale`` as float32."""
    return (values.astype(np.float32) - np.float32(zero_point)) * np.float32(scale)


def _weight_scales(node: Node, dims: int) -> np.ndarray:
    scales = np.asarray(node.weight_scales, dtype=np.float32)
    if scales.size == 1:
        scales = np.full(node.params["weight"].data.shape[0], scales[0], dtype=np.float32)
    return scales.reshape((1, -1) + (1,) * (dims - 2))


def _integer_layer(node: Node, q_in: np.ndarray, in_scale: float, in_zero_point: int) -> np.ndarray:
    """Integer accumulation and float32 rescale of a quantised Conv2d or Linear; returns real values."""
    centred = q_in.astype(np.int64) - int(in_zero_point)
    weight = node.params["weight"].data.astype(np.int64)
    if node.kind == "Linear":
        acc = centred @ weight.T
    else:
        # Padding with 0 after centring equals padding the int8 tensor with its zero point.
        acc = conv2d(centred, weight, node.attrs, pad_value=0)
    if np.any(np.abs(acc) >= 2**31):
        raise GraphError("int32 accumulator overflow in a quantised layer")
    real = acc.astype(np.float32) * np.float32(in_scale) * _weight_scales(node, acc.ndim)
    if "bias" in node.params:
        bias = node.params["bias"].data.astype(np.float32)
        real = real + bias.reshape((1, -1) + (1,) * (acc.ndim - 2))
    return apply_activation(node.activation, real.astype(np.float32))


def require_quantized(graph: Graph) -> None:
    """Raises unless the graph carries input and output scales for every tensor."""
    if graph.input_scale <= 0.0:
        raise GraphError("the graph has no input scale; run the calibration pass first")
    for index, node in enumerate(graph.nodes):
        if node.output_scale <= 0.0:
            raise GraphError(f"{graph.describe(index)} has no output scale; run the calibration pass first")


def _run(graph: Graph, q_input: np.ndarray, return_all: bool) -> Any:
    tensors: list[np.ndarray] = []

    def source_of(index: int) -> tuple[np.ndarray, float, int]:
        if index == MODEL_INPUT:
            return q_input, graph.input_scale, graph.input_zero_point
        node = graph.nodes[index]
        return tensors[index], node.output_scale, node.output_zero_point

    for node in graph.nodes:
        sources = [source_of(index) for index in node.inputs]
        if node.weight_scales is not None:
            real = _integer_layer(node, *sources[0])
        else:
            real_inputs = [dequantize(q, scale, zero_point) for q, scale, zero_point in sources]
            real = evaluate_node(node, real_inputs, np.float32)
        tensors.append(quantize(real, node.output_scale, node.output_zero_point))
    if return_all:
        return tensors
    last = graph.nodes[-1]
    return dequantize(tensors[-1], last.output_scale, last.output_zero_point)


def run_quantized(graph: Graph, inputs: Any, return_all: bool = False) -> Any:
    """Simulates ``ModelRuntime::inference`` with int8 inference on real-valued inputs.

    Returns the dequantised float32 output, or with ``return_all`` the int8
    tensors of all nodes.
    """
    require_quantized(graph)
    x, unbatched = prepare_batch(graph, inputs, np.float32)
    result = _run(graph, quantize(x, graph.input_scale, graph.input_zero_point), return_all)
    if unbatched:
        return [tensor[0] for tensor in result] if return_all else result[0]
    return result


def quantize_u8_input(graph: Graph, pixels: Any) -> np.ndarray:
    """``clamp(pixel + input_zero_point, -128, 127)`` of ``inference_u8``."""
    values = np.asarray(pixels)
    if np.any(values < 0) or np.any(values > 255) or np.any(values != np.floor(values)):
        raise GraphError("inference_u8 inputs must be integers in [0, 255]")
    return np.clip(values.astype(np.int64) + int(graph.input_zero_point), -128, 127).astype(np.int8)


def run_quantized_u8(graph: Graph, pixels: Any, return_all: bool = False) -> Any:
    """Simulates ``ModelRuntime::inference_u8`` on 8-bit pixel values."""
    require_quantized(graph)
    x, unbatched = prepare_batch(graph, pixels, np.float64)
    result = _run(graph, quantize_u8_input(graph, x), return_all)
    if unbatched:
        return [tensor[0] for tensor in result] if return_all else result[0]
    return result
