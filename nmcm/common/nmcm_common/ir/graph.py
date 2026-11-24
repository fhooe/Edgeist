"""Framework-neutral model graph: nodes, parameters, shapes.

A :class:`Graph` is a list of :class:`Node` objects in execution order. Every
node names its predecessors by index (:data:`~nmcm_common.ir.ops.MODEL_INPUT`
for the model input), so skip connections are explicit. The last node produces
the model output.

Shapes never contain the batch dimension:

===================  ==========================  ===============================
Tensor               Shape in the graph          ``TensorShape`` of the runtime
===================  ==========================  ===============================
vector               ``(N,)``                    ``{1, 1, N}``
image / feature map  ``(C, H, W)``               ``{C, H, W}``
1-D feature map      ``(C, L)``                  ``{C, 1, L}``
sequence             ``(T, I)`` (time major)     ``{T, 1, I}``
===================  ==========================  ===============================
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

import numpy as np

from nmcm_common.ir.ops import (
    ACTIVATION_IDS,
    ACTIVATION_KINDS,
    BINARY_KINDS,
    FUSABLE_KINDS,
    MODEL_INPUT,
    RECURRENT_GATES,
    SUPPORTED_KINDS,
)

Shape = tuple[int, ...]


class GraphError(ValueError):
    """The graph is malformed (wrong shapes, wrong parameter sizes, dangling nodes, ...)."""


class UnsupportedError(GraphError):
    """The model asks for something the Edgeist runtime or its model format cannot express."""


def as_pair(value: Any, what: str) -> tuple[int, int]:
    """Returns ``value`` as a pair of non-negative integers (an integer is repeated)."""
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        pair = (int(value), int(value))
    elif isinstance(value, (tuple, list)) and len(value) == 2:
        pair = (int(value[0]), int(value[1]))
    elif isinstance(value, (tuple, list)) and len(value) == 1:
        pair = (int(value[0]), int(value[0]))
    else:
        raise UnsupportedError(f"{what} must be an integer or a pair of integers, got {value!r}")
    if pair[0] < 0 or pair[1] < 0:
        raise GraphError(f"{what} must not be negative, got {value!r}")
    return pair


@dataclass
class Param:
    """One parameter tensor of a node.

    ``data`` is float32, or int8 for the weights of a quantised layer (then the
    node carries ``weight_scales``). ``trainable`` is what PyTorch calls
    ``requires_grad``: the only trainable/frozen information the exporter has.
    """

    data: np.ndarray
    trainable: bool = True

    def __post_init__(self) -> None:
        data = np.asarray(self.data)
        if data.dtype == np.int8:
            self.data = np.ascontiguousarray(data)
        elif np.issubdtype(data.dtype, np.floating) or np.issubdtype(data.dtype, np.integer):
            self.data = np.ascontiguousarray(data, dtype=np.float32)
        else:
            raise GraphError(f"parameter data must be numeric, got dtype {data.dtype}")
        self.trainable = bool(self.trainable)
        if not np.all(np.isfinite(self.data)):
            raise GraphError("parameter data contains NaN or infinite values")


@dataclass
class Node:
    """One operation of the graph."""

    kind: str
    inputs: list[int]
    attrs: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Param] = field(default_factory=dict)
    name: str = ""
    #: Fused activation (only for ``Conv2d``, ``Linear``, ``Add`` and ``Mul``), a key of ``ACTIVATION_IDS``.
    activation: str = "None"
    #: Scale of the int8 output tensor; 0.0 means "not specified".
    output_scale: float = 0.0
    #: Zero point of the int8 output tensor.
    output_zero_point: int = 0
    #: Symmetric weight scales (one per output channel or a single one); ``None`` means "not specified".
    weight_scales: np.ndarray | None = None
    #: Output shape without the batch dimension, filled in by :meth:`Graph.infer_shapes`.
    output_shape: Shape = ()

    def has_trainable_params(self) -> bool:
        return any(param.trainable for param in self.params.values())

    def is_quantized(self) -> bool:
        return self.output_scale != 0.0 or self.weight_scales is not None


def _elements(shape: Shape) -> int:
    count = 1
    for dim in shape:
        count *= int(dim)
    return count


def _conv_out(size: int, kernel: int, stride: int, padding: int, dilation: int, what: str) -> int:
    if kernel < 1 or stride < 1 or dilation < 1:
        raise GraphError(f"{what}: kernel size, stride and dilation must be at least 1")
    span = size + 2 * padding - dilation * (kernel - 1) - 1
    if span < 0:
        raise GraphError(f"{what}: kernel does not fit into the padded input (input {size}, kernel {kernel})")
    return span // stride + 1


def _require_params(node: Node, required: Sequence[str], optional: Sequence[str], what: str) -> None:
    for name in required:
        if name not in node.params:
            raise GraphError(f"{what}: parameter '{name}' is missing")
    for name in node.params:
        if name not in required and name not in optional:
            raise GraphError(f"{what}: unexpected parameter '{name}'")


def _require_shape(param: Param, shape: Shape, what: str, name: str) -> None:
    if tuple(param.data.shape) != tuple(shape):
        raise GraphError(f"{what}: parameter '{name}' has shape {tuple(param.data.shape)}, expected {tuple(shape)}")


def _infer_linear(node: Node, shapes: list[Shape], what: str) -> Shape:
    _require_params(node, ("weight",), ("bias",), what)
    weight = node.params["weight"].data
    if weight.ndim != 2:
        raise GraphError(f"{what}: weight must have shape (out_features, in_features)")
    out_features, in_features = int(weight.shape[0]), int(weight.shape[1])
    if len(shapes[0]) != 1:
        raise UnsupportedError(
            f"{what}: the runtime applies Linear to a vector, but the input has shape {shapes[0]}; "
            "insert a Flatten layer in front of it"
        )
    if shapes[0][0] != in_features:
        raise GraphError(f"{what}: input has {shapes[0][0]} features, weight expects {in_features}")
    if "bias" in node.params:
        _require_shape(node.params["bias"], (out_features,), what, "bias")
    return (out_features,)


def _infer_conv2d(node: Node, shapes: list[Shape], what: str) -> Shape:
    _require_params(node, ("weight",), ("bias",), what)
    if len(shapes[0]) != 3:
        raise GraphError(f"{what}: input must have shape (C, H, W), got {shapes[0]}")
    channels, height, width = shapes[0]
    weight = node.params["weight"].data
    if weight.ndim != 4:
        raise GraphError(f"{what}: weight must have shape (out_channels, in_channels / groups, kH, kW)")
    out_channels, per_group, kernel_h, kernel_w = (int(v) for v in weight.shape)
    groups = int(node.attrs.get("groups", 1))
    if groups < 1 or channels % groups != 0 or out_channels % groups != 0:
        raise GraphError(f"{what}: groups={groups} does not divide the channel counts {channels} and {out_channels}")
    if per_group * groups != channels:
        raise GraphError(
            f"{what}: weight expects {per_group * groups} input channels (groups={groups}), input has {channels}"
        )
    stride = as_pair(node.attrs.get("stride", 1), f"{what}: stride")
    padding = as_pair(node.attrs.get("padding", 0), f"{what}: padding")
    dilation = as_pair(node.attrs.get("dilation", 1), f"{what}: dilation")
    node.attrs.update(stride=stride, padding=padding, dilation=dilation, groups=groups)
    if "bias" in node.params:
        _require_shape(node.params["bias"], (out_channels,), what, "bias")
    out_h = _conv_out(height, kernel_h, stride[0], padding[0], dilation[0], what)
    out_w = _conv_out(width, kernel_w, stride[1], padding[1], dilation[1], what)
    return (out_channels, out_h, out_w)


def _infer_max_pool2d(node: Node, shapes: list[Shape], what: str) -> Shape:
    _require_params(node, (), (), what)
    if len(shapes[0]) != 3:
        raise GraphError(f"{what}: input must have shape (C, H, W), got {shapes[0]}")
    channels, height, width = shapes[0]
    if "kernel_size" not in node.attrs:
        raise GraphError(f"{what}: attribute 'kernel_size' is missing")
    kernel = as_pair(node.attrs["kernel_size"], f"{what}: kernel_size")
    stride_attr = node.attrs.get("stride")
    stride = kernel if stride_attr is None else as_pair(stride_attr, f"{what}: stride")
    padding = as_pair(node.attrs.get("padding", 0), f"{what}: padding")
    dilation = as_pair(node.attrs.get("dilation", 1), f"{what}: dilation")
    if padding[0] * 2 > kernel[0] or padding[1] * 2 > kernel[1]:
        raise GraphError(f"{what}: padding must be at most half of the kernel size")
    node.attrs.update(kernel_size=kernel, stride=stride, padding=padding, dilation=dilation)
    out_h = _conv_out(height, kernel[0], stride[0], padding[0], dilation[0], what)
    out_w = _conv_out(width, kernel[1], stride[1], padding[1], dilation[1], what)
    return (channels, out_h, out_w)


def _infer_adaptive_avg_pool1d(node: Node, shapes: list[Shape], what: str) -> Shape:
    _require_params(node, (), (), what)
    if len(shapes[0]) != 2:
        raise GraphError(f"{what}: input must have shape (C, L), got {shapes[0]}")
    size = node.attrs.get("output_size")
    if isinstance(size, (tuple, list)) and len(size) == 1:
        size = size[0]
    if not isinstance(size, (int, np.integer)) or isinstance(size, bool) or int(size) < 1:
        raise GraphError(f"{what}: output_size must be a positive integer, got {size!r}")
    node.attrs["output_size"] = int(size)
    return (shapes[0][0], int(size))


def _infer_adaptive_avg_pool2d(node: Node, shapes: list[Shape], what: str) -> Shape:
    _require_params(node, (), (), what)
    if len(shapes[0]) != 3:
        raise GraphError(f"{what}: input must have shape (C, H, W), got {shapes[0]}")
    size = node.attrs.get("output_size")
    if isinstance(size, (tuple, list)) and len(size) == 2:
        # PyTorch allows None for "keep the input size" in either position.
        size = (shapes[0][1] if size[0] is None else size[0], shapes[0][2] if size[1] is None else size[1])
    pair = as_pair(size, f"{what}: output_size")
    if pair[0] < 1 or pair[1] < 1:
        raise GraphError(f"{what}: output_size must be positive")
    node.attrs["output_size"] = pair
    return (shapes[0][0], pair[0], pair[1])


def _infer_batch_norm(node: Node, shapes: list[Shape], what: str) -> Shape:
    _require_params(node, ("weight", "bias", "running_mean", "running_var"), (), what)
    shape = shapes[0]
    if node.kind == "BatchNorm2d":
        if len(shape) != 3:
            raise GraphError(f"{what}: input must have shape (C, H, W), got {shape}")
    elif len(shape) != 1:
        raise UnsupportedError(
            f"{what}: the runtime's BatchNorm1d normalises a vector of features, got an input of shape {shape}"
        )
    channels = shape[0]
    for name in ("weight", "bias", "running_mean", "running_var"):
        _require_shape(node.params[name], (channels,), what, name)
    eps = float(node.attrs.get("eps", 1.0e-5))
    if not eps > 0.0:
        raise GraphError(f"{what}: eps must be positive")
    if np.any(node.params["running_var"].data.astype(np.float64) + eps <= 0.0):
        raise GraphError(f"{what}: running_var + eps must be positive")
    node.attrs["eps"] = eps
    return shape


def _infer_dropout(node: Node, shapes: list[Shape], what: str) -> Shape:
    _require_params(node, (), (), what)
    rate = float(node.attrs.get("p", 0.5))
    if not 0.0 <= rate < 1.0:
        raise GraphError(f"{what}: dropout rate must be in [0, 1), got {rate}")
    node.attrs["p"] = rate
    return shapes[0]


def _infer_flatten(node: Node, shapes: list[Shape], what: str) -> Shape:
    _require_params(node, (), (), what)
    return (_elements(shapes[0]),)


def _infer_unary(node: Node, shapes: list[Shape], what: str) -> Shape:
    _require_params(node, (), (), what)
    return shapes[0]


def _infer_softmax(node: Node, shapes: list[Shape], what: str) -> Shape:
    _require_params(node, (), (), what)
    if len(shapes[0]) != 1:
        raise UnsupportedError(
            f"{what}: the runtime normalises over all elements of a vector, got an input of shape {shapes[0]}"
        )
    return shapes[0]


def _infer_add(node: Node, shapes: list[Shape], what: str) -> Shape:
    _require_params(node, (), (), what)
    if shapes[0] != shapes[1]:
        raise UnsupportedError(f"{what}: both inputs must have the same shape, got {shapes[0]} and {shapes[1]}")
    return shapes[0]


def mul_scales_channels(first: Shape, second: Shape) -> bool:
    """True when ``second`` holds one value per channel of ``first`` (the runtime's channels,
    :func:`tensor_shape`), as the scale of a squeeze-and-excitation block: shape ``(C,)``,
    ``(C, 1)`` or ``(C, 1, 1)`` for a first input of ``C`` channels."""
    channels = tensor_shape(first)[0]
    return second != first and _elements(second) == channels and second[0] == channels and all(d == 1 for d in second[1:])


def _infer_mul(node: Node, shapes: list[Shape], what: str) -> Shape:
    """The first input gives the output shape; the second has its shape or one value per channel."""
    _require_params(node, (), (), what)
    if shapes[0] != shapes[1] and not mul_scales_channels(shapes[0], shapes[1]):
        channels = tensor_shape(shapes[0])[0]
        raise UnsupportedError(
            f"{what}: the second input must have the shape of the first ({shapes[0]}) or hold one value per channel "
            f"(({channels},) or ({channels}, 1, 1)), got {shapes[1]}"
        )
    return shapes[0]


def recurrent_param_names(num_layers: int) -> list[str]:
    """Parameter names of a (stacked) recurrent node, PyTorch naming."""
    names = []
    for layer in range(num_layers):
        names += [f"weight_ih_l{layer}", f"weight_hh_l{layer}", f"bias_ih_l{layer}", f"bias_hh_l{layer}"]
    return names


def _infer_recurrent(node: Node, shapes: list[Shape], what: str) -> Shape:
    gates = RECURRENT_GATES[node.kind]
    if len(shapes[0]) != 2:
        raise GraphError(f"{what}: input must be a sequence of shape (T, I), got {shapes[0]}")
    steps, features = shapes[0]
    for key in ("input_size", "hidden_size"):
        if key not in node.attrs:
            raise GraphError(f"{what}: attribute '{key}' is missing")
    input_size = int(node.attrs["input_size"])
    hidden = int(node.attrs["hidden_size"])
    layers = int(node.attrs.get("num_layers", 1))
    if input_size < 1 or hidden < 1 or layers < 1:
        raise GraphError(f"{what}: input_size, hidden_size and num_layers must be positive")
    if node.attrs.get("bidirectional", False):
        raise UnsupportedError(f"{what}: bidirectional recurrent layers are not supported by the runtime")
    if int(node.attrs.get("proj_size", 0)) != 0:
        raise UnsupportedError(f"{what}: proj_size is not supported by the runtime")
    if features != input_size:
        raise GraphError(f"{what}: input has {features} features per step, input_size is {input_size}")
    rate = float(node.attrs.get("dropout", 0.0))
    if not 0.0 <= rate < 1.0:
        raise GraphError(f"{what}: dropout must be in [0, 1), got {rate}")
    _require_params(node, recurrent_param_names(layers), (), what)
    for layer in range(layers):
        layer_in = input_size if layer == 0 else hidden
        _require_shape(node.params[f"weight_ih_l{layer}"], (gates * hidden, layer_in), what, f"weight_ih_l{layer}")
        _require_shape(node.params[f"weight_hh_l{layer}"], (gates * hidden, hidden), what, f"weight_hh_l{layer}")
        _require_shape(node.params[f"bias_ih_l{layer}"], (gates * hidden,), what, f"bias_ih_l{layer}")
        _require_shape(node.params[f"bias_hh_l{layer}"], (gates * hidden,), what, f"bias_hh_l{layer}")
    return_sequences = bool(node.attrs.get("return_sequences", False))
    node.attrs.update(
        input_size=input_size, hidden_size=hidden, num_layers=layers, return_sequences=return_sequences, dropout=rate
    )
    return (steps, hidden) if return_sequences else (hidden,)


_INFER = {
    "Linear": _infer_linear,
    "Flatten": _infer_flatten,
    "Conv2d": _infer_conv2d,
    "Dropout": _infer_dropout,
    "MaxPool2d": _infer_max_pool2d,
    "ReLU": _infer_unary,
    "Softmax": _infer_softmax,
    "AdaptiveAvgPool1d": _infer_adaptive_avg_pool1d,
    "AdaptiveAvgPool2d": _infer_adaptive_avg_pool2d,
    "BatchNorm1d": _infer_batch_norm,
    "BatchNorm2d": _infer_batch_norm,
    "ReLU6": _infer_unary,
    "Sigmoid": _infer_unary,
    "Tanh": _infer_unary,
    "HardSigmoid": _infer_unary,
    "HardSwish": _infer_unary,
    "Add": _infer_add,
    "Mul": _infer_mul,
    "LSTM": _infer_recurrent,
    "GRU": _infer_recurrent,
}


class Graph:
    """A model as a list of nodes in execution order."""

    def __init__(self, input_shape: Iterable[int]) -> None:
        shape = tuple(int(dim) for dim in input_shape)
        if len(shape) not in (1, 2, 3) or any(dim < 1 for dim in shape):
            raise GraphError(
                f"input shape must have one to three positive dimensions (without the batch dimension), got {shape}"
            )
        self.input_shape: Shape = shape
        self.nodes: list[Node] = []
        #: Scale of the int8 model input; 0.0 means "not specified".
        self.input_scale: float = 0.0
        #: Zero point of the int8 model input.
        self.input_zero_point: int = 0

    # ------------------------------------------------------------------ basics

    def __len__(self) -> int:
        return len(self.nodes)

    @property
    def output_index(self) -> int:
        if not self.nodes:
            raise GraphError("the graph has no nodes")
        return len(self.nodes) - 1

    @property
    def output_shape(self) -> Shape:
        return self.nodes[self.output_index].output_shape

    def shape_of(self, index: int) -> Shape:
        """Shape of the tensor produced by node ``index`` (``MODEL_INPUT`` for the model input)."""
        if index == MODEL_INPUT:
            return self.input_shape
        if not 0 <= index < len(self.nodes):
            raise GraphError(f"node index {index} does not exist")
        return self.nodes[index].output_shape

    def describe(self, index: int) -> str:
        if index == MODEL_INPUT:
            return "the model input"
        node = self.nodes[index]
        return f"layer {index} ({node.kind}{' ' + node.name if node.name else ''})"

    def consumers(self, index: int) -> list[int]:
        """Indices of the nodes that read the output of node ``index`` (one entry per use)."""
        return [i for i, node in enumerate(self.nodes) for source in node.inputs if source == index]

    def copy(self) -> "Graph":
        return copy.deepcopy(self)

    def is_quantized(self) -> bool:
        return self.input_scale != 0.0 or any(node.is_quantized() for node in self.nodes)

    def is_chain(self) -> bool:
        """True if every node reads exactly the node before it (node 0: the model input)."""
        return all(node.inputs == [i - 1] for i, node in enumerate(self.nodes))

    # ------------------------------------------------------------ construction

    def _infer_node(self, index: int, node: Node) -> Shape:
        what = f"layer {index} ({node.kind}{' ' + node.name if node.name else ''})"
        if node.kind not in SUPPORTED_KINDS:
            raise UnsupportedError(f"{what}: unknown operation kind '{node.kind}'")
        expected_inputs = 2 if node.kind in BINARY_KINDS else 1
        if len(node.inputs) != expected_inputs:
            raise GraphError(f"{what}: expects {expected_inputs} input(s), got {len(node.inputs)}")
        for source in node.inputs:
            if source != MODEL_INPUT and not 0 <= source < index:
                raise GraphError(f"{what}: input {source} is not an earlier layer (nodes must be in execution order)")
        if node.activation not in ACTIVATION_IDS:
            raise GraphError(f"{what}: unknown fused activation '{node.activation}'")
        if node.activation != "None" and node.kind not in FUSABLE_KINDS:
            raise GraphError(f"{what}: only {', '.join(FUSABLE_KINDS)} can carry a fused activation")
        shapes = [self.shape_of(source) for source in node.inputs]
        return _INFER[node.kind](node, shapes, what)

    def add_node(
        self,
        kind: str,
        inputs: Sequence[int],
        attrs: dict[str, Any] | None = None,
        params: dict[str, Param] | None = None,
        name: str = "",
        activation: str = "None",
    ) -> int:
        """Appends a node and returns its index. Shapes and parameters are checked immediately."""
        node = Node(kind, [int(i) for i in inputs], dict(attrs or {}), dict(params or {}), name, activation)
        node.output_shape = self._infer_node(len(self.nodes), node)
        self.nodes.append(node)
        return len(self.nodes) - 1

    @staticmethod
    def _param(value: Any, trainable: bool) -> Param:
        return value if isinstance(value, Param) else Param(np.asarray(value), trainable)

    def linear(self, source: int, weight: Any, bias: Any = None, trainable: bool = True, name: str = "") -> int:
        params = {"weight": self._param(weight, trainable)}
        if bias is not None:
            params["bias"] = self._param(bias, trainable)
        return self.add_node("Linear", [source], {}, params, name)

    def conv2d(
        self,
        source: int,
        weight: Any,
        bias: Any = None,
        stride: Any = 1,
        padding: Any = 0,
        dilation: Any = 1,
        groups: int = 1,
        trainable: bool = True,
        name: str = "",
    ) -> int:
        params = {"weight": self._param(weight, trainable)}
        if bias is not None:
            params["bias"] = self._param(bias, trainable)
        attrs = {"stride": stride, "padding": padding, "dilation": dilation, "groups": groups}
        return self.add_node("Conv2d", [source], attrs, params, name)

    def batch_norm(
        self,
        source: int,
        weight: Any,
        bias: Any,
        running_mean: Any,
        running_var: Any,
        eps: float = 1.0e-5,
        trainable: bool = True,
        name: str = "",
    ) -> int:
        """Adds a ``BatchNorm2d`` for a (C, H, W) input and a ``BatchNorm1d`` for a vector."""
        kind = "BatchNorm2d" if len(self.shape_of(source)) == 3 else "BatchNorm1d"
        params = {
            "weight": self._param(weight, trainable),
            "bias": self._param(bias, trainable),
            "running_mean": self._param(running_mean, False),
            "running_var": self._param(running_var, False),
        }
        return self.add_node(kind, [source], {"eps": eps}, params, name)

    def max_pool2d(
        self, source: int, kernel_size: Any, stride: Any = None, padding: Any = 0, dilation: Any = 1, name: str = ""
    ) -> int:
        attrs = {"kernel_size": kernel_size, "stride": stride, "padding": padding, "dilation": dilation}
        return self.add_node("MaxPool2d", [source], attrs, {}, name)

    def adaptive_avg_pool2d(self, source: int, output_size: Any = 1, name: str = "") -> int:
        return self.add_node("AdaptiveAvgPool2d", [source], {"output_size": output_size}, {}, name)

    def adaptive_avg_pool1d(self, source: int, output_size: int = 1, name: str = "") -> int:
        return self.add_node("AdaptiveAvgPool1d", [source], {"output_size": output_size}, {}, name)

    def dropout(self, source: int, p: float = 0.5, name: str = "") -> int:
        return self.add_node("Dropout", [source], {"p": p}, {}, name)

    def flatten(self, source: int, name: str = "") -> int:
        return self.add_node("Flatten", [source], {}, {}, name)

    def softmax(self, source: int, name: str = "") -> int:
        return self.add_node("Softmax", [source], {}, {}, name)

    def activation(self, kind: str, source: int, name: str = "") -> int:
        if kind not in ACTIVATION_KINDS:
            raise GraphError(f"'{kind}' is not an activation kind")
        return self.add_node(kind, [source], {}, {}, name)

    def add(self, first: int, second: int, name: str = "") -> int:
        return self.add_node("Add", [first, second], {}, {}, name)

    def mul(self, first: int, second: int, name: str = "") -> int:
        """Element-wise product; ``second`` has the shape of ``first`` or one value per channel."""
        return self.add_node("Mul", [first, second], {}, {}, name)

    def recurrent(
        self,
        kind: str,
        source: int,
        weights: Sequence[Any],
        hidden_size: int,
        return_sequences: bool = False,
        dropout: float = 0.0,
        trainable: bool = True,
        name: str = "",
    ) -> int:
        """Adds an ``LSTM`` or ``GRU``.

        ``weights`` holds ``weight_ih``, ``weight_hh``, ``bias_ih``, ``bias_hh`` for
        every stacked layer, in this order (the PyTorch layout, gate order i, f, g, o
        for LSTM and r, z, n for GRU).
        """
        if kind not in RECURRENT_GATES:
            raise GraphError(f"'{kind}' is not a recurrent kind")
        if len(weights) == 0 or len(weights) % 4 != 0:
            raise GraphError("recurrent weights must be weight_ih, weight_hh, bias_ih, bias_hh per stacked layer")
        layers = len(weights) // 4
        params = {key: self._param(value, trainable) for key, value in zip(recurrent_param_names(layers), weights)}
        attrs = {
            "input_size": int(self.shape_of(source)[-1]),
            "hidden_size": int(hidden_size),
            "num_layers": layers,
            "return_sequences": return_sequences,
            "dropout": dropout,
        }
        return self.add_node(kind, [source], attrs, params, name)

    # -------------------------------------------------------------- validation

    def infer_shapes(self) -> list[Shape]:
        """Recomputes all output shapes and re-checks every node; returns the shapes."""
        for index, node in enumerate(self.nodes):
            node.output_shape = self._infer_node(index, node)
        return [node.output_shape for node in self.nodes]

    def validate(self) -> None:
        """Checks everything :meth:`infer_shapes` checks, plus graph-level rules."""
        if not self.nodes:
            raise GraphError("the graph has no nodes")
        self.infer_shapes()
        if MODEL_INPUT not in [source for node in self.nodes for source in node.inputs]:
            raise GraphError("no layer reads the model input")
        for index in range(len(self.nodes) - 1):
            if not self.consumers(index):
                raise GraphError(
                    f"{self.describe(index)} is never used: the model output is the output of the last layer, "
                    "every other layer needs a consumer"
                )
        for index, node in enumerate(self.nodes):
            what = self.describe(index)
            _check_scale(node.output_scale, node.output_zero_point, f"{what}: output")
            weight = node.params.get("weight")
            if node.weight_scales is not None:
                scales = np.asarray(node.weight_scales, dtype=np.float32)
                if node.kind not in ("Conv2d", "Linear") or weight is None or weight.data.dtype != np.int8:
                    raise GraphError(f"{what}: weight scales need a Conv2d or Linear layer with int8 weights")
                if scales.ndim != 1 or scales.size not in (1, weight.data.shape[0]):
                    raise GraphError(f"{what}: expected one weight scale or one per output channel")
                if not np.all(np.isfinite(scales)) or np.any(scales <= 0.0):
                    raise GraphError(f"{what}: weight scales must be finite and positive")
            for name, param in node.params.items():
                if param.data.dtype == np.int8 and (name != "weight" or node.weight_scales is None):
                    raise GraphError(f"{what}: int8 parameter '{name}' has no weight scales")
        _check_scale(self.input_scale, self.input_zero_point, "model input:")

    # ---------------------------------------------------------------- rewrites

    def remove_nodes(self, replacements: dict[int, int]) -> None:
        """Removes nodes; every reader of a removed node reads ``replacements[node]`` instead.

        A replacement may itself be removed (chains are followed) and may be
        ``MODEL_INPUT``. Indices are renumbered and shapes are inferred again.
        """

        def resolve(index: int) -> int:
            seen = set()
            while index in replacements:
                if index in seen:
                    raise GraphError("cyclic node replacement")
                seen.add(index)
                index = replacements[index]
            return index

        new_index: dict[int, int] = {MODEL_INPUT: MODEL_INPUT}
        kept: list[Node] = []
        for index, node in enumerate(self.nodes):
            if index in replacements:
                continue
            new_index[index] = len(kept)
            kept.append(node)
        for node in kept:
            node.inputs = [new_index[resolve(source)] for source in node.inputs]
        self.nodes = kept
        self.infer_shapes()

    def prune_dead(self) -> list[int]:
        """Removes nodes that do not contribute to the output; returns the removed (old) indices."""
        if not self.nodes:
            return []
        alive = set()
        stack = [self.output_index]
        while stack:
            index = stack.pop()
            if index == MODEL_INPUT or index in alive:
                continue
            alive.add(index)
            stack.extend(self.nodes[index].inputs)
        dead = [index for index in range(len(self.nodes)) if index not in alive]
        if dead:
            self.remove_nodes({index: MODEL_INPUT for index in dead})
        return dead

    def has_trainable_upstream(self) -> list[bool]:
        """For every node: does it, or any node its input depends on, own a trainable parameter?

        If true, a training run on the device has to send gradients through or into the node.
        """
        result: list[bool] = []
        for node in self.nodes:
            flag = node.has_trainable_params()
            for source in node.inputs:
                if source != MODEL_INPUT and result[source]:
                    flag = True
            result.append(flag)
        return result

    # ----------------------------------------------------------------- display

    def summary(self) -> str:
        """Human-readable table of the layers."""
        lines = [f"input  shape={self.input_shape}"]
        for index, node in enumerate(self.nodes):
            sources = ",".join("in" if s == MODEL_INPUT else str(s) for s in node.inputs)
            extras = []
            if node.activation != "None":
                extras.append(f"act={node.activation}")
            count = sum(param.data.size for param in node.params.values())
            if count:
                extras.append(f"params={count}")
            if node.output_scale != 0.0:
                extras.append(f"scale={node.output_scale:.6g} zp={node.output_zero_point}")
            if node.weight_scales is not None:
                extras.append(f"wscales={len(node.weight_scales)}")
            label = f"{node.kind}" + (f" [{node.name}]" if node.name else "")
            lines.append(f"{index:4d}  {label:<34} from={sources:<9} shape={node.output_shape} {' '.join(extras)}")
        return "\n".join(lines)


def shape_elements(shape: Shape) -> int:
    """Number of elements of a shape."""
    return _elements(shape)


def _check_scale(scale: float, zero_point: int, what: str) -> None:
    """Rules of the model format for a scale and its zero point (``doc/file_format.md`` section 5.2).

    The scale is 0.0 (not specified) or a positive finite float32 value; the zero
    point is an int8 value and 0 without a scale. ``what`` ends with the name of
    the tensor ("...: output", "model input:").
    """
    if not np.isfinite(scale) or scale < 0.0:
        raise GraphError(f"{what} scale must be 0 (not specified) or a positive finite number, got {scale!r}")
    with np.errstate(over="ignore"):
        stored = np.float32(scale)
    if scale > 0.0 and (not np.isfinite(stored) or stored <= 0.0):
        raise GraphError(f"{what} scale {scale!r} is not a positive finite float32 value")
    if int(zero_point) != zero_point or not -128 <= int(zero_point) <= 127:
        raise GraphError(f"{what} zero point must be an int8 value, got {zero_point!r}")
    if scale == 0.0 and int(zero_point) != 0:
        raise GraphError(f"{what} zero point must be 0 without a scale, got {int(zero_point)}")


def tensor_shape(shape: Shape) -> tuple[int, int, int]:
    """Maps a graph shape to the runtime's ``TensorShape`` ``(channels, height, width)``."""
    if len(shape) == 1:
        return (1, 1, int(shape[0]))
    if len(shape) == 2:
        return (int(shape[0]), 1, int(shape[1]))
    if len(shape) == 3:
        return (int(shape[0]), int(shape[1]), int(shape[2]))
    raise GraphError(f"shape {shape} cannot be mapped to a TensorShape")
