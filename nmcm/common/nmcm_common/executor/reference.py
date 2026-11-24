"""Numpy reference executor for :class:`~nmcm_common.ir.graph.Graph` (float forward pass).

It is the oracle of the exporter: the passes are verified against it and the
quantisation calibration reads the tensor ranges from it. It follows the
semantics of the C++ runtime and of PyTorch in evaluation mode:

- ``Dropout`` is the identity.
- ``BatchNorm`` uses the running statistics: ``(x - mean) / sqrt(var + eps) * gamma + beta``.
- ``HardSigmoid(x) = ReLU6(x + 3) / 6`` and ``HardSwish(x) = x * ReLU6(x + 3) / 6``.
- A fused ``activation`` behaves like the standalone layer placed directly behind the node.
- Recurrent layers start from a zero state and use the PyTorch equations and
  weight layout of plan section 3.2 (LSTM gates i, f, g, o; GRU gates r, z, n
  with ``n = tanh(W_in x + b_in + r * (W_hn h + b_hn))`` and ``h' = (1 - z) * n + z * h``).
- int8 weights with weight scales are used as ``q * scale`` (per output channel or per layer).

All arrays carry a leading batch dimension. The executor is meant for small
models and calibration sets; it is not optimised for speed.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from nmcm_common.ir.graph import Graph, GraphError, Node
from nmcm_common.ir.ops import MODEL_INPUT


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Logistic function, evaluated without overflow."""
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e)).astype(x.dtype, copy=False)


def apply_activation(kind: str, x: np.ndarray) -> np.ndarray:
    """Applies one of the ``ActivationKind`` functions element-wise."""
    if kind == "None":
        return x
    if kind == "ReLU":
        return np.maximum(x, 0)
    if kind == "ReLU6":
        return np.clip(x, 0, 6)
    if kind == "Sigmoid":
        return sigmoid(x)
    if kind == "Tanh":
        return np.tanh(x)
    if kind == "HardSigmoid":
        return np.clip(x + 3, 0, 6) / 6
    if kind == "HardSwish":
        return x * np.clip(x + 3, 0, 6) / 6
    raise GraphError(f"unknown activation '{kind}'")


def weight_as_float(node: Node, dtype: Any) -> np.ndarray:
    """Weight tensor of a node as real values (int8 weights are multiplied by their scales)."""
    weight = node.params["weight"].data
    if weight.dtype != np.int8:
        return weight.astype(dtype)
    if node.weight_scales is None:
        raise GraphError("int8 weights without weight scales")
    scales = np.asarray(node.weight_scales, dtype=dtype)
    shape = (-1,) + (1,) * (weight.ndim - 1)
    return weight.astype(dtype) * scales.reshape(shape)


def conv_windows(x: np.ndarray, kernel: Sequence[int], stride: Sequence[int], dilation: Sequence[int]) -> np.ndarray:
    """Sliding windows of an already padded ``(B, C, H, W)`` array: ``(B, C, OH, OW, kH, kW)``."""
    span_h = dilation[0] * (kernel[0] - 1) + 1
    span_w = dilation[1] * (kernel[1] - 1) + 1
    windows = sliding_window_view(x, (span_h, span_w), axis=(2, 3))
    return windows[:, :, :: stride[0], :: stride[1], :: dilation[0], :: dilation[1]]


def conv2d(x: np.ndarray, weight: np.ndarray, attrs: dict[str, Any], pad_value: Any = 0) -> np.ndarray:
    """Grouped 2-D cross-correlation without bias; works for float and integer arrays."""
    stride, padding, dilation, groups = attrs["stride"], attrs["padding"], attrs["dilation"], attrs["groups"]
    if padding[0] or padding[1]:
        x = np.pad(
            x,
            ((0, 0), (0, 0), (padding[0], padding[0]), (padding[1], padding[1])),
            mode="constant",
            constant_values=pad_value,
        )
    out_channels, per_group, kernel_h, kernel_w = weight.shape
    windows = conv_windows(x, (kernel_h, kernel_w), stride, dilation)
    batch, _, out_h, out_w = windows.shape[:4]
    if groups == 1:
        return np.einsum("bcyxij,ocij->boyx", windows, weight, optimize=True)
    if per_group == 1 and out_channels == groups:
        # Depthwise: one filter per channel.
        return np.einsum("bcyxij,cij->bcyx", windows, weight[:, 0], optimize=True)
    windows = windows.reshape(batch, groups, per_group, out_h, out_w, kernel_h, kernel_w)
    grouped = weight.reshape(groups, out_channels // groups, per_group, kernel_h, kernel_w)
    out = np.einsum("bgcyxij,gocij->bgoyx", windows, grouped, optimize=True)
    return out.reshape(batch, out_channels, out_h, out_w)


def max_pool2d(x: np.ndarray, attrs: dict[str, Any]) -> np.ndarray:
    kernel, stride, padding, dilation = attrs["kernel_size"], attrs["stride"], attrs["padding"], attrs["dilation"]
    if padding[0] or padding[1]:
        if np.issubdtype(x.dtype, np.integer):
            lowest: Any = np.iinfo(x.dtype).min
        else:
            lowest = -np.inf
        x = np.pad(
            x,
            ((0, 0), (0, 0), (padding[0], padding[0]), (padding[1], padding[1])),
            mode="constant",
            constant_values=lowest,
        )
    return conv_windows(x, kernel, stride, dilation).max(axis=(4, 5))


def _adaptive_ranges(size: int, out: int) -> list[tuple[int, int]]:
    # Same window as PyTorch and the runtime: floor(i * in / out) .. ceil((i + 1) * in / out).
    return [((i * size) // out, -((-(i + 1) * size) // out)) for i in range(out)]


def adaptive_avg_pool2d(x: np.ndarray, output_size: Sequence[int]) -> np.ndarray:
    rows = _adaptive_ranges(x.shape[2], output_size[0])
    cols = _adaptive_ranges(x.shape[3], output_size[1])
    out = np.empty(x.shape[:2] + (len(rows), len(cols)), dtype=x.dtype)
    for i, (y0, y1) in enumerate(rows):
        for j, (x0, x1) in enumerate(cols):
            out[:, :, i, j] = x[:, :, y0:y1, x0:x1].sum(axis=(2, 3)) / ((y1 - y0) * (x1 - x0))
    return out


def adaptive_avg_pool1d(x: np.ndarray, output_size: int) -> np.ndarray:
    cols = _adaptive_ranges(x.shape[2], output_size)
    out = np.empty(x.shape[:2] + (len(cols),), dtype=x.dtype)
    for j, (x0, x1) in enumerate(cols):
        out[:, :, j] = x[:, :, x0:x1].sum(axis=2) / (x1 - x0)
    return out


def batch_norm(x: np.ndarray, node: Node, dtype: Any) -> np.ndarray:
    gamma = node.params["weight"].data.astype(dtype)
    beta = node.params["bias"].data.astype(dtype)
    mean = node.params["running_mean"].data.astype(dtype)
    var = node.params["running_var"].data.astype(dtype)
    inv = 1.0 / np.sqrt(var + np.asarray(node.attrs["eps"], dtype=dtype))
    shape = (1, -1) + (1,) * (x.ndim - 2)
    return (x - mean.reshape(shape)) * inv.reshape(shape) * gamma.reshape(shape) + beta.reshape(shape)


def softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


def recurrent(node: Node, x: np.ndarray, dtype: Any) -> np.ndarray:
    """Runs a (stacked) LSTM or GRU over ``x`` of shape ``(B, T, I)`` from a zero state."""
    hidden = node.attrs["hidden_size"]
    sequence = x
    for layer in range(node.attrs["num_layers"]):
        w_ih = node.params[f"weight_ih_l{layer}"].data.astype(dtype)
        w_hh = node.params[f"weight_hh_l{layer}"].data.astype(dtype)
        b_ih = node.params[f"bias_ih_l{layer}"].data.astype(dtype)
        b_hh = node.params[f"bias_hh_l{layer}"].data.astype(dtype)
        h = np.zeros((x.shape[0], hidden), dtype=dtype)
        c = np.zeros((x.shape[0], hidden), dtype=dtype)
        outputs = []
        for step in range(sequence.shape[1]):
            from_input = sequence[:, step, :] @ w_ih.T + b_ih
            from_state = h @ w_hh.T + b_hh
            if node.kind == "LSTM":
                gates = from_input + from_state
                i = sigmoid(gates[:, 0 * hidden : 1 * hidden])
                f = sigmoid(gates[:, 1 * hidden : 2 * hidden])
                g = np.tanh(gates[:, 2 * hidden : 3 * hidden])
                o = sigmoid(gates[:, 3 * hidden : 4 * hidden])
                c = f * c + i * g
                h = o * np.tanh(c)
            else:
                r = sigmoid(from_input[:, 0 * hidden : 1 * hidden] + from_state[:, 0 * hidden : 1 * hidden])
                z = sigmoid(from_input[:, 1 * hidden : 2 * hidden] + from_state[:, 1 * hidden : 2 * hidden])
                n = np.tanh(from_input[:, 2 * hidden : 3 * hidden] + r * from_state[:, 2 * hidden : 3 * hidden])
                h = (1 - z) * n + z * h
            outputs.append(h)
        sequence = np.stack(outputs, axis=1)
    return sequence if node.attrs["return_sequences"] else sequence[:, -1, :]


def evaluate_node(node: Node, inputs: Sequence[np.ndarray], dtype: Any = np.float64) -> np.ndarray:
    """Evaluates one node on batched float inputs, including its fused activation."""
    x = inputs[0]
    kind = node.kind
    if kind == "Linear":
        out = x @ weight_as_float(node, dtype).T
        if "bias" in node.params:
            out = out + node.params["bias"].data.astype(dtype)
    elif kind == "Conv2d":
        out = conv2d(x, weight_as_float(node, dtype), node.attrs)
        if "bias" in node.params:
            out = out + node.params["bias"].data.astype(dtype).reshape(1, -1, 1, 1)
    elif kind == "MaxPool2d":
        out = max_pool2d(x, node.attrs)
    elif kind == "AdaptiveAvgPool2d":
        out = adaptive_avg_pool2d(x, node.attrs["output_size"])
    elif kind == "AdaptiveAvgPool1d":
        out = adaptive_avg_pool1d(x, node.attrs["output_size"])
    elif kind in ("BatchNorm1d", "BatchNorm2d"):
        out = batch_norm(x, node, dtype)
    elif kind == "Dropout":
        out = x
    elif kind == "Flatten":
        out = x.reshape(x.shape[0], -1)
    elif kind == "Softmax":
        out = softmax(x)
    elif kind == "Add":
        out = x + inputs[1]
    elif kind == "Mul":
        second = inputs[1]
        if second.size == x.size:
            out = x * second.reshape(x.shape)
        else:  # one value per channel (the runtime's channels: graph.tensor_shape) scales the whole channel
            batch = x.shape[0]
            scales = second.reshape(batch, -1)
            out = (x.reshape(batch, scales.shape[1], -1) * scales[:, :, np.newaxis]).reshape(x.shape)
    elif kind in ("LSTM", "GRU"):
        out = recurrent(node, x, dtype)
    else:
        out = apply_activation(kind, x)
    out = apply_activation(node.activation, out)
    return np.ascontiguousarray(out, dtype=dtype)


def prepare_batch(graph: Graph, inputs: Any, dtype: Any) -> tuple[np.ndarray, bool]:
    """Returns ``inputs`` with a batch dimension and whether that dimension was added here."""
    x = np.asarray(inputs, dtype=dtype)
    if tuple(x.shape) == graph.input_shape:
        return x[np.newaxis, ...], True
    if tuple(x.shape[1:]) != graph.input_shape or x.shape[0] == 0:
        raise GraphError(
            f"input has shape {tuple(x.shape)}, expected {graph.input_shape} or (batch,) + {graph.input_shape}"
        )
    return x, False


def run_graph(graph: Graph, inputs: Any, dtype: Any = np.float64, return_all: bool = False) -> Any:
    """Runs the float forward pass.

    ``inputs`` has the graph's input shape, optionally with a leading batch
    dimension. Returns the model output, or with ``return_all`` the list of all
    node outputs in node order. ``dtype`` is the type the arithmetic runs in:
    float64 (default) for verifying passes, float32 to mimic the device.
    """
    if not graph.nodes:
        raise GraphError("the graph has no nodes")
    x, unbatched = prepare_batch(graph, inputs, dtype)
    outputs: list[np.ndarray] = []
    for node in graph.nodes:
        sources = [x if source == MODEL_INPUT else outputs[source] for source in node.inputs]
        outputs.append(evaluate_node(node, sources, dtype))
    if unbatched:
        outputs = [out[0] for out in outputs]
    return outputs if return_all else outputs[-1]
