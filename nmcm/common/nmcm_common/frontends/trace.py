"""Builds a :class:`~nmcm_common.ir.graph.Graph` from a framework-neutral trace of a PyTorch model.

A trace is a list of :class:`TraceNode` objects with the vocabulary of
``torch.fx``: ``placeholder``, ``call_module``, ``call_function``,
``call_method``, ``get_attr`` and ``output``. The PyTorch front ends only
translate their objects into this form; everything that decides how a call
becomes graph nodes lives here and runs without PyTorch.

Tensors in a trace carry a leading batch dimension (dimension 0), as PyTorch
modules expect it; the graph does not. Recurrent layers may be batch first or
time major, as their module says.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from nmcm_common.frontends.modules import ModuleSpec
from nmcm_common.ir.graph import Graph, GraphError, UnsupportedError, as_pair, shape_elements
from nmcm_common.ir.ops import MODEL_INPUT, RECURRENT_GATES


@dataclass(frozen=True)
class Ref:
    """Reference to the value of another trace node."""

    name: str


@dataclass
class TraceNode:
    """One step of a traced forward pass."""

    name: str
    #: ``placeholder``, ``call_module``, ``call_function``, ``call_method``, ``get_attr`` or ``output``.
    op: str
    #: Function name (``torch.flatten``, ``_operator.add``), method name or module path.
    target: str = ""
    #: Arguments: :class:`Ref`, Python constants, and tuples, lists and slices of them.
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)
    #: The called module, for ``call_module``.
    module: ModuleSpec | None = None


# --- values the interpreter tracks -------------------------------------------------------------


@dataclass(frozen=True)
class _Tensor:
    index: int  # node index, or MODEL_INPUT


@dataclass(frozen=True)
class _RecTuple:  # (output, state) returned by nn.LSTM / nn.GRU
    node: int


@dataclass(frozen=True)
class _RecSequence:  # output sequence of a recurrent layer
    node: int


@dataclass(frozen=True)
class _RecState:  # (h_n, c_n) of nn.LSTM
    node: int


@dataclass(frozen=True)
class _RecHidden:  # h_n: final hidden state of every stacked layer
    node: int


@dataclass(frozen=True)
class _ShapeOf:  # tensor.shape / tensor.size()
    pass


@dataclass(frozen=True)
class _BatchSize:  # tensor.size(0)
    pass


@dataclass(frozen=True)
class _Poison:
    """Result of something that cannot be exported. Raising is delayed until the value is used."""

    reason: str


_ACTIVATION_MODULES = {
    "ReLU": "ReLU",
    "ReLU6": "ReLU6",
    "Sigmoid": "Sigmoid",
    "Tanh": "Tanh",
    "Hardsigmoid": "HardSigmoid",
    "Hardswish": "HardSwish",
}

_ACTIVATION_FUNCTIONS = {
    "relu": "ReLU",
    "relu6": "ReLU6",
    "sigmoid": "Sigmoid",
    "tanh": "Tanh",
    "hardsigmoid": "HardSigmoid",
    "hardswish": "HardSwish",
}

_MISSING = object()


def _bind(signature: Sequence[tuple[str, Any]], args: Sequence[Any], kwargs: dict[str, Any], what: str) -> dict:
    """Binds positional and keyword arguments to parameter names (with defaults)."""
    names = [name for name, _ in signature]
    if len(args) > len(names):
        raise UnsupportedError(f"{what}: too many arguments")
    bound = {name: default for name, default in signature}
    for name, value in zip(names, args):
        bound[name] = value
    for name, value in kwargs.items():
        if name not in bound:
            raise UnsupportedError(f"{what}: unexpected argument '{name}'")
        bound[name] = value
    for name, value in bound.items():
        if value is _MISSING:
            raise UnsupportedError(f"{what}: argument '{name}' is missing")
    return bound


class TraceInterpreter:
    """Turns module and function calls into graph nodes."""

    def __init__(self, input_shape: Sequence[int]) -> None:
        self.graph = Graph(input_shape)
        self._recurrent_mode: dict[int, str] = {}
        self._recurrent_spec: dict[int, ModuleSpec] = {}

    # ------------------------------------------------------------- resolution

    def tensor(self, value: Any, what: str) -> int:
        """Node index of a value that is used as a tensor."""
        if isinstance(value, _Tensor):
            return value.index
        if isinstance(value, _RecSequence):
            self._use_recurrent(value.node, "sequence", what)
            return value.node
        if isinstance(value, _Poison):
            raise UnsupportedError(f"{what}: {value.reason}")
        if isinstance(value, _RecTuple):
            raise UnsupportedError(
                f"{what}: uses the (output, state) tuple of a recurrent layer as a tensor; "
                "select the output with [0] first"
            )
        if isinstance(value, (_RecHidden, _RecState)):
            raise UnsupportedError(
                f"{what}: uses the final state of a recurrent layer; only h_n[-1] (the last step) can be exported"
            )
        raise UnsupportedError(f"{what}: expected a tensor, got the constant {value!r}")

    def _use_recurrent(self, node: int, mode: str, what: str) -> None:
        current = self._recurrent_mode.get(node)
        if current is None:
            self._recurrent_mode[node] = mode
            if mode == "last":
                self.graph.nodes[node].attrs["return_sequences"] = False
                self.graph.infer_shapes()
        elif current != mode:
            raise UnsupportedError(
                f"{what}: both the whole output sequence and the last step of {self.graph.describe(node)} are "
                "used; a recurrent layer of the runtime has one output"
            )

    def _last_step(self, node: int, what: str) -> _Tensor:
        self._use_recurrent(node, "last", what)
        return _Tensor(node)

    def _emit(self, kind: str, inputs: Sequence[int], attrs: dict, params: dict, name: str) -> _Tensor:
        return _Tensor(self.graph.add_node(kind, inputs, attrs, params, name))

    def _rank(self, index: int) -> int:
        """Number of dimensions of a tensor in PyTorch, including the batch dimension."""
        return len(self.graph.shape_of(index)) + 1

    # ---------------------------------------------------------------- modules

    def apply_module(self, spec: ModuleSpec, args: Sequence[Any], kwargs: dict[str, Any], what: str) -> Any:
        """Applies a layer module to its arguments and returns the resulting value."""
        kind = spec.kind
        if kwargs or len(args) != 1:
            if kind in RECURRENT_GATES and len(args) == 2 and args[1] is None and not kwargs:
                args = args[:1]
            elif kind in RECURRENT_GATES:
                return _Poison(f"{kind} is called with an initial state; the runtime starts from a zero state")
            else:
                return _Poison(
                    f"module {kind} is called with {len(args)} positional and {len(kwargs)} keyword arguments"
                )
        if kind == "Identity":
            return args[0]
        if isinstance(args[0], _Poison):
            return args[0]
        source = self.tensor(args[0], what)
        attrs, name = spec.attrs, spec.name
        if kind == "Linear":
            return self._emit("Linear", [source], {}, spec.params, name)
        if kind == "Conv2d":
            return self._conv2d(source, spec, what)
        if kind in ("BatchNorm1d", "BatchNorm2d"):
            return self._emit(kind, [source], {"eps": attrs["eps"]}, spec.params, name)
        if kind in _ACTIVATION_MODULES:
            return self._emit(_ACTIVATION_MODULES[kind], [source], {}, {}, name)
        if kind == "Softmax":
            return self._softmax(source, attrs.get("dim"), name, what)
        if kind == "Flatten":
            return self._flatten(source, attrs["start_dim"], attrs["end_dim"], name, what)
        if kind == "Dropout":
            return self._emit("Dropout", [source], {"p": attrs["p"]}, {}, name)
        if kind == "MaxPool2d":
            return self._max_pool2d(source, attrs, name, what)
        if kind == "AvgPool2d":
            return self._avg_pool2d(source, attrs, name, what)
        if kind == "AdaptiveAvgPool2d":
            return self._emit("AdaptiveAvgPool2d", [source], {"output_size": attrs["output_size"]}, {}, name)
        if kind == "AdaptiveAvgPool1d":
            return self._emit("AdaptiveAvgPool1d", [source], {"output_size": attrs["output_size"]}, {}, name)
        if kind in RECURRENT_GATES:
            node_attrs = {
                "input_size": attrs["input_size"],
                "hidden_size": attrs["hidden_size"],
                "num_layers": attrs["num_layers"],
                "dropout": attrs.get("dropout", 0.0),
                "bidirectional": attrs.get("bidirectional", False),
                "proj_size": attrs.get("proj_size", 0),
                # Decided by how the result is used: the whole sequence, or only the last step.
                "return_sequences": True,
            }
            index = self.graph.add_node(kind, [source], node_attrs, spec.params, name)
            self._recurrent_spec[index] = spec
            return _RecTuple(index)
        return _Poison(f"module class '{kind}' is not supported by the exporter")

    def _conv2d(self, source: int, spec: ModuleSpec, what: str) -> _Tensor:
        attrs = spec.attrs
        if attrs.get("padding_mode", "zeros") != "zeros":
            raise UnsupportedError(
                f"{what}: padding_mode '{attrs['padding_mode']}' is not supported, only zero padding"
            )
        padding = attrs["padding"]
        dilation = as_pair(attrs["dilation"], f"{what}: dilation")
        stride = as_pair(attrs["stride"], f"{what}: stride")
        if isinstance(padding, str):
            kernel = spec.params["weight"].data.shape[2:]
            if padding == "valid":
                padding = (0, 0)
            elif padding == "same":
                total = [dilation[i] * (kernel[i] - 1) for i in range(2)]
                if stride != (1, 1) or total[0] % 2 or total[1] % 2:
                    raise UnsupportedError(
                        f"{what}: padding='same' needs asymmetric padding here, which the runtime does not support"
                    )
                padding = (total[0] // 2, total[1] // 2)
            else:
                raise UnsupportedError(f"{what}: unknown padding '{padding}'")
        node_attrs = {"stride": stride, "padding": padding, "dilation": dilation, "groups": attrs["groups"]}
        return self._emit("Conv2d", [source], node_attrs, spec.params, spec.name)

    def _softmax(self, source: int, dim: Any, name: str, what: str) -> _Tensor:
        rank = self._rank(source)
        # dim=None is PyTorch's deprecated implicit choice, which is 1 for a two-dimensional tensor.
        if rank != 2 or dim not in (1, -1, None):
            raise UnsupportedError(
                f"{what}: softmax is supported over the features of a (batch, features) tensor only "
                f"(dim=1 or -1), got dim={dim!r} on a tensor with {rank} dimensions"
            )
        return self._emit("Softmax", [source], {}, {}, name)

    def _flatten(self, source: int, start_dim: Any, end_dim: Any, name: str, what: str) -> _Tensor:
        rank = self._rank(source)
        if start_dim != 1 or end_dim not in (-1, rank - 1):
            raise UnsupportedError(
                f"{what}: only flattening everything behind the batch dimension is supported "
                f"(start_dim=1, end_dim=-1), got start_dim={start_dim!r}, end_dim={end_dim!r}"
            )
        return self._emit("Flatten", [source], {}, {}, name)

    def _max_pool2d(self, source: int, attrs: dict, name: str, what: str) -> _Tensor:
        if attrs.get("ceil_mode", False):
            raise UnsupportedError(f"{what}: ceil_mode=True is not supported by the runtime")
        if attrs.get("return_indices", False):
            raise UnsupportedError(f"{what}: return_indices=True is not supported")
        node_attrs = {
            "kernel_size": attrs["kernel_size"],
            "stride": attrs.get("stride") or attrs["kernel_size"],
            "padding": attrs.get("padding", 0),
            "dilation": attrs.get("dilation", 1),
        }
        return self._emit("MaxPool2d", [source], node_attrs, {}, name)

    def _avg_pool2d(self, source: int, attrs: dict, name: str, what: str) -> _Tensor:
        """AvgPool2d is exported as AdaptiveAvgPool2d where both compute exactly the same."""
        shape = self.graph.shape_of(source)
        if len(shape) != 3:
            raise GraphError(f"{what}: input must have shape (C, H, W), got {shape}")
        kernel = as_pair(attrs["kernel_size"], f"{what}: kernel_size")
        stride = as_pair(attrs.get("stride") or kernel, f"{what}: stride")
        padding = as_pair(attrs.get("padding", 0), f"{what}: padding")
        exact = (
            stride == kernel
            and padding == (0, 0)
            and not attrs.get("ceil_mode", False)
            and attrs.get("divisor_override") is None
            and kernel[0] >= 1
            and kernel[1] >= 1
            and shape[1] % kernel[0] == 0
            and shape[2] % kernel[1] == 0
        )
        if not exact:
            raise UnsupportedError(
                f"{what}: the runtime has no general average pooling; AvgPool2d is exported as AdaptiveAvgPool2d "
                "only when stride equals the kernel size, there is no padding and the kernel divides the input size"
            )
        output_size = (shape[1] // kernel[0], shape[2] // kernel[1])
        return self._emit("AdaptiveAvgPool2d", [source], {"output_size": output_size}, {}, name)

    # -------------------------------------------------------------- functions

    def apply_function(
        self, target: str, args: Sequence[Any], kwargs: dict[str, Any], what: str, name: str = ""
    ) -> Any:
        """Applies a function (``torch.*``, ``torch.nn.functional.*``, ``operator.*``) or a tensor method."""
        function = target.rsplit(".", 1)[-1]
        if function.endswith("_") and not function.startswith("_"):
            function = function[:-1]  # in-place variants: relu_, add_
        for value in list(args) + list(kwargs.values()):
            if isinstance(value, _Poison):
                return value
        handler = getattr(self, f"_fn_{function}", None)
        if handler is None:
            if function in _ACTIVATION_FUNCTIONS:
                bound = _bind((("input", _MISSING), ("inplace", False)), args, kwargs, what)
                source = self.tensor(bound["input"], what)
                return self._emit(_ACTIVATION_FUNCTIONS[function], [source], {}, {}, name)
            return _Poison(f"function or method '{target}' is not supported by the exporter")
        return handler(args, kwargs, what, name)

    def _fn_add(self, args: Sequence[Any], kwargs: dict, what: str, name: str) -> Any:
        bound = _bind((("input", _MISSING), ("other", _MISSING), ("alpha", 1)), args, kwargs, what)
        if bound["alpha"] != 1:
            return _Poison("add with alpha != 1 is not supported")
        for key in ("input", "other"):
            if isinstance(bound[key], (int, float)):
                return _Poison("adding a constant to a tensor is not supported, only the sum of two tensors")
        first = self.tensor(bound["input"], what)
        second = self.tensor(bound["other"], what)
        return self._emit("Add", [first, second], {}, {}, name)

    _fn_iadd = _fn_add
    _fn___add__ = _fn_add

    def _fn_mul(self, args: Sequence[Any], kwargs: dict, what: str, name: str) -> Any:
        bound = _bind((("input", _MISSING), ("other", _MISSING)), args, kwargs, what)
        for key in ("input", "other"):
            if isinstance(bound[key], (int, float)):
                return _Poison("multiplying a tensor with a constant is not supported, only the product of two tensors")
        first = self.tensor(bound["input"], what)
        second = self.tensor(bound["other"], what)
        # The product is symmetric; the runtime's Mul takes the full tensor first and a scale
        # with one value per channel second (torchvision's SqueezeExcitation writes scale * x).
        # Two inputs of the same size come in the order of the layers that made them, so that
        # scale * x and x * scale give the same image on a 1x1 map as well.
        sizes = (shape_elements(self.graph.shape_of(first)), shape_elements(self.graph.shape_of(second)))
        if sizes[0] < sizes[1] or (sizes[0] == sizes[1] and first > second):
            first, second = second, first
        return self._emit("Mul", [first, second], {}, {}, name)

    _fn_imul = _fn_mul
    _fn___mul__ = _fn_mul

    def _fn_flatten(self, args: Sequence[Any], kwargs: dict, what: str, name: str) -> Any:
        bound = _bind((("input", _MISSING), ("start_dim", 0), ("end_dim", -1)), args, kwargs, what)
        return self._flatten(self.tensor(bound["input"], what), bound["start_dim"], bound["end_dim"], name, what)

    def _fn_view(self, args: Sequence[Any], kwargs: dict, what: str, name: str) -> Any:
        if kwargs or not args:
            return _Poison("view/reshape with keyword arguments is not supported")
        shape = args[1:]
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        source = self.tensor(args[0], what)
        elements = shape_elements(self.graph.shape_of(source))
        keeps_batch = len(shape) == 2 and (
            (isinstance(shape[0], _BatchSize) and shape[1] in (-1, elements))
            or (shape[0] == -1 and shape[1] == elements)
        )
        if not keeps_batch:
            raise UnsupportedError(
                f"{what}: view/reshape is supported only as a flatten: (x.size(0), -1) or (-1, {elements})"
            )
        return self._emit("Flatten", [source], {}, {}, name)

    _fn_reshape = _fn_view

    def _fn_size(self, args: Sequence[Any], kwargs: dict, what: str, name: str) -> Any:
        bound = _bind((("input", _MISSING), ("dim", None)), args, kwargs, what)
        if bound["dim"] is None:
            return _ShapeOf()
        if bound["dim"] == 0:
            return _BatchSize()
        return _Poison("only the batch size, size(0), of a tensor can be used")

    def _fn_getattr(self, args: Sequence[Any], kwargs: dict, what: str, name: str) -> Any:
        if len(args) == 2 and args[1] == "shape":
            return _ShapeOf()
        return _Poison(f"attribute access '{args[1] if len(args) == 2 else '?'}' is not supported")

    def _fn_contiguous(self, args: Sequence[Any], kwargs: dict, what: str, name: str) -> Any:
        return args[0] if len(args) == 1 and not kwargs else _Poison("contiguous() with arguments is not supported")

    def _fn_softmax(self, args: Sequence[Any], kwargs: dict, what: str, name: str) -> Any:
        signature = (("input", _MISSING), ("dim", None), ("_stacklevel", 3), ("dtype", None))
        bound = _bind(signature, args, kwargs, what)
        return self._softmax(self.tensor(bound["input"], what), bound["dim"], name, what)

    def _fn_dropout(self, args: Sequence[Any], kwargs: dict, what: str, name: str) -> Any:
        signature = (("input", _MISSING), ("p", 0.5), ("training", True), ("inplace", False))
        bound = _bind(signature, args, kwargs, what)
        if not isinstance(bound["p"], (int, float)):
            return _Poison("dropout with a non-constant rate is not supported")
        return self._emit("Dropout", [self.tensor(bound["input"], what)], {"p": float(bound["p"])}, {}, name)

    def _fn_max_pool2d(self, args: Sequence[Any], kwargs: dict, what: str, name: str) -> Any:
        signature = (
            ("input", _MISSING),
            ("kernel_size", _MISSING),
            ("stride", None),
            ("padding", 0),
            ("dilation", 1),
            ("ceil_mode", False),
            ("return_indices", False),
        )
        bound = _bind(signature, args, kwargs, what)
        return self._max_pool2d(self.tensor(bound["input"], what), bound, name, what)

    def _fn_avg_pool2d(self, args: Sequence[Any], kwargs: dict, what: str, name: str) -> Any:
        signature = (
            ("input", _MISSING),
            ("kernel_size", _MISSING),
            ("stride", None),
            ("padding", 0),
            ("ceil_mode", False),
            ("count_include_pad", True),
            ("divisor_override", None),
        )
        bound = _bind(signature, args, kwargs, what)
        return self._avg_pool2d(self.tensor(bound["input"], what), bound, name, what)

    def _fn_adaptive_avg_pool2d(self, args: Sequence[Any], kwargs: dict, what: str, name: str) -> Any:
        bound = _bind((("input", _MISSING), ("output_size", _MISSING)), args, kwargs, what)
        attrs = {"output_size": bound["output_size"]}
        return self._emit("AdaptiveAvgPool2d", [self.tensor(bound["input"], what)], attrs, {}, name)

    def _fn_adaptive_avg_pool1d(self, args: Sequence[Any], kwargs: dict, what: str, name: str) -> Any:
        bound = _bind((("input", _MISSING), ("output_size", _MISSING)), args, kwargs, what)
        attrs = {"output_size": bound["output_size"]}
        return self._emit("AdaptiveAvgPool1d", [self.tensor(bound["input"], what)], attrs, {}, name)

    def _fn_mean(self, args: Sequence[Any], kwargs: dict, what: str, name: str) -> Any:
        """``x.mean((2, 3))`` of a (B, C, H, W) tensor is global average pooling."""
        bound = _bind((("input", _MISSING), ("dim", None), ("keepdim", False)), args, kwargs, what)
        source = self.tensor(bound["input"], what)
        dims = bound["dim"]
        dims = tuple(dims) if isinstance(dims, (tuple, list)) else (dims,)
        if self._rank(source) != 4 or sorted(d % 4 for d in dims if isinstance(d, int)) != [2, 3] or len(dims) != 2:
            raise UnsupportedError(
                f"{what}: mean is supported only as global average pooling over the two spatial "
                "dimensions of a (batch, C, H, W) tensor"
            )
        pooled = self._emit("AdaptiveAvgPool2d", [source], {"output_size": (1, 1)}, {}, name)
        if bound["keepdim"]:
            return pooled
        return self._emit("Flatten", [pooled.index], {}, {}, f"{name}.flatten" if name else "")

    def _fn_squeeze(self, args: Sequence[Any], kwargs: dict, what: str, name: str) -> Any:
        bound = _bind((("input", _MISSING), ("dim", None)), args, kwargs, what)
        value = bound["input"]
        if isinstance(value, _RecHidden) and bound["dim"] == 0:
            if self._recurrent_spec[value.node].attrs["num_layers"] == 1:
                return self._last_step(value.node, what)
        return _Poison("squeeze is supported only as h_n.squeeze(0) of a single recurrent layer")

    def _fn_getitem(self, args: Sequence[Any], kwargs: dict, what: str, name: str) -> Any:
        if len(args) != 2 or kwargs:
            return _Poison("unsupported indexing")
        value, index = args
        if isinstance(value, (tuple, list)):
            return value[index]
        if isinstance(value, _ShapeOf):
            return _BatchSize() if index == 0 else _Poison("only the batch size, shape[0], of a tensor can be used")
        if isinstance(value, _RecTuple):
            if index == 0:
                return _RecSequence(value.node)
            if index == 1:
                is_lstm = self.graph.nodes[value.node].kind == "LSTM"
                return _RecState(value.node) if is_lstm else _RecHidden(value.node)
            return _Poison("a recurrent layer returns (output, state)")
        if isinstance(value, _RecState):
            if index == 0:
                return _RecHidden(value.node)
            return _Poison("the final cell state c_n of an LSTM is not available in the runtime")
        if isinstance(value, _RecHidden):
            layers = self._recurrent_spec[value.node].attrs["num_layers"]
            if index in (-1, layers - 1):
                return self._last_step(value.node, what)
            return _Poison("only h_n[-1], the final hidden state of the last stacked layer, can be exported")
        if isinstance(value, _RecSequence):
            if self._selects_last_step(value.node, index):
                return self._last_step(value.node, what)
            return _Poison(
                "only the last time step of a recurrent output can be selected "
                "(output[:, -1, :] for batch_first=True, output[-1] otherwise)"
            )
        return _Poison("indexing a tensor is not supported")

    def _selects_last_step(self, node: int, index: Any) -> bool:
        steps = self.graph.shape_of(self.graph.nodes[node].inputs[0])[0]
        items = tuple(index) if isinstance(index, tuple) else (index,)
        everything = slice(None, None, None)
        time_axis = 1 if self._recurrent_spec[node].attrs.get("batch_first", False) else 0
        if len(items) <= time_axis or len(items) > 3:
            return False
        for axis, item in enumerate(items):
            if axis == time_axis:
                if isinstance(item, bool) or item not in (-1, steps - 1):
                    return False
            elif item != everything:
                return False
        return True

    # ----------------------------------------------------------------- finish

    def finish(self, value: Any, what: str = "the model output") -> Graph:
        """Declares ``value`` the model output, drops unused nodes and returns the validated graph."""
        if isinstance(value, (tuple, list)):
            if len(value) != 1:
                raise UnsupportedError(
                    f"{what}: the model returns {len(value)} values; exactly one tensor is supported"
                )
            value = value[0]
        index = self.tensor(value, what)
        if index == MODEL_INPUT:
            raise UnsupportedError("the model returns its input unchanged; there is nothing to export")
        if index != len(self.graph.nodes) - 1:
            self.graph.remove_nodes({later: MODEL_INPUT for later in range(index + 1, len(self.graph.nodes))})
        self.graph.prune_dead()
        self.graph.validate()
        return self.graph


def _resolve(value: Any, env: dict[str, Any], what: str) -> Any:
    if isinstance(value, Ref):
        if value.name not in env:
            raise GraphError(f"{what}: refers to '{value.name}', which is not defined before it")
        return env[value.name]
    if isinstance(value, tuple):
        return tuple(_resolve(item, env, what) for item in value)
    if isinstance(value, list):
        return [_resolve(item, env, what) for item in value]
    if isinstance(value, slice):
        return slice(_resolve(value.start, env, what), _resolve(value.stop, env, what), _resolve(value.step, env, what))
    return value


def build_graph_from_trace(nodes: Sequence[TraceNode], input_shape: Sequence[int]) -> Graph:
    """Builds the graph of a traced model.

    The first ``placeholder`` is the model input (``input_shape`` without the
    batch dimension). Further placeholders must carry a default value in
    ``args`` and are treated as constants. Calls that cannot be exported only
    raise when their result is needed for the model output.
    """
    interpreter = TraceInterpreter(input_shape)
    env: dict[str, Any] = {}
    have_input = False
    for node in nodes:
        what = f"'{node.name}' ({node.op} {node.target})".replace(" )", ")")
        if node.op == "placeholder":
            if not have_input:
                env[node.name] = _Tensor(MODEL_INPUT)
                have_input = True
            elif len(node.args) == 1:
                env[node.name] = node.args[0]
            else:
                env[node.name] = _Poison(f"second model input '{node.name}'; models with one input are supported")
            continue
        if node.op == "get_attr":
            env[node.name] = _Poison(
                f"the model reads its attribute '{node.target}' directly (a parameter or buffer used outside of a module)"
            )
            continue
        args = _resolve(tuple(node.args), env, what)
        kwargs = {key: _resolve(value, env, what) for key, value in node.kwargs.items()}
        if node.op == "call_module":
            if node.module is None:
                raise GraphError(f"{what}: call_module without a module description")
            env[node.name] = interpreter.apply_module(node.module, args, kwargs, what)
        elif node.op in ("call_function", "call_method"):
            env[node.name] = interpreter.apply_function(node.target, args, kwargs, what, node.name)
        elif node.op == "output":
            if not have_input:
                raise GraphError("the trace has no placeholder for the model input")
            return interpreter.finish(args[0] if len(args) == 1 else args)
        else:
            raise GraphError(f"{what}: unknown trace operation '{node.op}'")
    raise GraphError("the trace has no output node")


def build_graph_from_sequence(
    specs: Sequence[ModuleSpec],
    input_shape: Sequence[int],
    observed_shapes: Sequence[tuple[Sequence[int], Sequence[int]]] | None = None,
) -> Graph:
    """Builds the graph of a plain chain of layer modules (the forward-hook front end).

    ``observed_shapes`` optionally gives, per module, the input and output shape
    (without batch dimension) seen during a forward pass. A mismatch with the
    shapes of the chain means that the model does something between its modules
    that hooks cannot see.
    """
    hint = "; the hook front end handles plain chains of layer modules only, use the torch.fx front end (--frontend fx)"
    interpreter = TraceInterpreter(input_shape)
    value: Any = _Tensor(MODEL_INPUT)
    if not specs:
        raise GraphError("the model has no layer modules")
    for position, spec in enumerate(specs):
        what = f"module {position} ({spec.kind}{' ' + spec.name if spec.name else ''})"
        if spec.kind in RECURRENT_GATES:
            raise UnsupportedError(f"{what}: recurrent layers return a tuple{hint}")
        if observed_shapes is not None:
            seen_in = tuple(int(d) for d in observed_shapes[position][0])
            have = interpreter.graph.shape_of(interpreter.tensor(value, what))
            if seen_in != have:
                raise UnsupportedError(
                    f"{what} received a tensor of shape {seen_in}, but the layer before it produced {have}: "
                    f"the model changes tensors outside of its modules{hint}"
                )
        try:
            value = interpreter.apply_module(spec, (value,), {}, what)
            index = interpreter.tensor(value, what)
        except UnsupportedError as error:
            raise UnsupportedError(f"{error}{hint if 'Flatten' in str(error) else ''}") from None
        if observed_shapes is not None:
            seen_out = tuple(int(d) for d in observed_shapes[position][1])
            have = interpreter.graph.shape_of(index)
            if seen_out != have:
                raise UnsupportedError(f"{what} produced a tensor of shape {seen_out}, the exporter expects {have}")
    return interpreter.finish(value)
