"""Describes a PyTorch layer module as plain data, without importing PyTorch.

:func:`describe_module` reads a module by duck typing (class name, attributes,
``tensor.detach().cpu().numpy()``), so it can be tested with stand-in objects
when PyTorch is not installed. The result, a :class:`ModuleSpec`, is turned
into graph nodes by :mod:`nmcm_common.frontends.trace`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from nmcm_common.ir.graph import GraphError, Param, UnsupportedError


@dataclass
class ModuleSpec:
    """A layer module: PyTorch class name, plain attributes and parameters as numpy arrays."""

    kind: str
    attrs: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Param] = field(default_factory=dict)
    name: str = ""


def tensor_to_numpy(tensor: Any) -> np.ndarray:
    """Copies a tensor-like object (``torch.Tensor``, ``torch.nn.Parameter`` or array) into a float32 array."""
    value = tensor
    for method in ("detach", "cpu"):
        if hasattr(value, method):
            value = getattr(value, method)()
    if hasattr(value, "numpy"):
        value = value.numpy()
    array = np.array(value)
    if not (np.issubdtype(array.dtype, np.floating) or np.issubdtype(array.dtype, np.integer)):
        raise GraphError(f"parameter has the non-numeric dtype {array.dtype}")
    return array.astype(np.float32)


def _param(tensor: Any) -> Param:
    return Param(tensor_to_numpy(tensor), bool(getattr(tensor, "requires_grad", False)))


def _plain(value: Any) -> Any:
    """Turns attribute values into ints, floats, strings and tuples of them."""
    if isinstance(value, (list, tuple)):
        return tuple(_plain(item) for item in value)
    if isinstance(value, (bool, str)) or value is None:
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value)
    return value


def _attrs(module: Any, names: tuple[str, ...], defaults: dict[str, Any] | None = None) -> dict[str, Any]:
    result = {}
    for name in names:
        if hasattr(module, name):
            result[name] = _plain(getattr(module, name))
        elif defaults is not None and name in defaults:
            result[name] = defaults[name]
        else:
            raise GraphError(f"{type(module).__name__} module has no attribute '{name}'")
    return result


def _describe_linear(module: Any) -> ModuleSpec:
    params = {"weight": _param(module.weight)}
    if getattr(module, "bias", None) is not None:
        params["bias"] = _param(module.bias)
    return ModuleSpec("Linear", {}, params)


def _describe_conv2d(module: Any) -> ModuleSpec:
    attrs = _attrs(module, ("stride", "padding", "dilation", "groups", "padding_mode"), {"padding_mode": "zeros"})
    params = {"weight": _param(module.weight)}
    if getattr(module, "bias", None) is not None:
        params["bias"] = _param(module.bias)
    return ModuleSpec("Conv2d", attrs, params)


def _describe_batch_norm(module: Any) -> ModuleSpec:
    kind = type(module).__name__
    if getattr(module, "running_mean", None) is None or getattr(module, "running_var", None) is None:
        raise UnsupportedError(
            f"{kind} without running statistics (track_running_stats=False) cannot be exported: "
            "the runtime normalises with stored statistics"
        )
    mean = Param(tensor_to_numpy(module.running_mean), False)
    var = Param(tensor_to_numpy(module.running_var), False)
    channels = mean.data.shape[0]
    if getattr(module, "weight", None) is not None:
        weight, bias = _param(module.weight), _param(module.bias)
    else:
        # affine=False: gamma = 1 and beta = 0, and there is nothing to train.
        weight = Param(np.ones(channels, dtype=np.float32), False)
        bias = Param(np.zeros(channels, dtype=np.float32), False)
    params = {"weight": weight, "bias": bias, "running_mean": mean, "running_var": var}
    return ModuleSpec(kind, _attrs(module, ("eps",)), params)


def _describe_recurrent(module: Any) -> ModuleSpec:
    kind = type(module).__name__
    attrs = _attrs(
        module,
        ("input_size", "hidden_size", "num_layers", "bias", "batch_first", "dropout", "bidirectional", "proj_size"),
        {"proj_size": 0, "bias": True},
    )
    if attrs["bidirectional"]:
        raise UnsupportedError(f"bidirectional {kind} layers are not supported by the runtime")
    if attrs["proj_size"]:
        raise UnsupportedError(f"{kind} with proj_size is not supported by the runtime")
    gates = 4 if kind == "LSTM" else 3
    params = {}
    for layer in range(attrs["num_layers"]):
        params[f"weight_ih_l{layer}"] = _param(getattr(module, f"weight_ih_l{layer}"))
        params[f"weight_hh_l{layer}"] = _param(getattr(module, f"weight_hh_l{layer}"))
        for name in (f"bias_ih_l{layer}", f"bias_hh_l{layer}"):
            if attrs["bias"] and getattr(module, name, None) is not None:
                params[name] = _param(getattr(module, name))
            else:
                # bias=False: the format always stores both bias vectors, zeros keep the result.
                params[name] = Param(np.zeros(gates * attrs["hidden_size"], dtype=np.float32), False)
    return ModuleSpec(kind, attrs, params)


def _describe_plain(*names: str, **defaults: Any) -> Any:
    def describe(module: Any) -> ModuleSpec:
        return ModuleSpec(type(module).__name__, _attrs(module, names, defaults), {})

    return describe


_DESCRIBERS = {
    "Linear": _describe_linear,
    "Conv2d": _describe_conv2d,
    "BatchNorm1d": _describe_batch_norm,
    "BatchNorm2d": _describe_batch_norm,
    "LSTM": _describe_recurrent,
    "GRU": _describe_recurrent,
    "ReLU": _describe_plain(),
    "ReLU6": _describe_plain(),
    "Sigmoid": _describe_plain(),
    "Tanh": _describe_plain(),
    "Hardsigmoid": _describe_plain(),
    "Hardswish": _describe_plain(),
    "Identity": _describe_plain(),
    "Softmax": _describe_plain("dim"),
    "Flatten": _describe_plain("start_dim", "end_dim"),
    "Dropout": _describe_plain("p"),
    "MaxPool2d": _describe_plain(
        "kernel_size", "stride", "padding", "dilation", "ceil_mode", "return_indices", return_indices=False
    ),
    "AvgPool2d": _describe_plain(
        "kernel_size", "stride", "padding", "ceil_mode", "count_include_pad", "divisor_override", divisor_override=None
    ),
    "AdaptiveAvgPool1d": _describe_plain("output_size"),
    "AdaptiveAvgPool2d": _describe_plain("output_size"),
}

#: PyTorch module classes the exporter understands.
SUPPORTED_MODULES = tuple(sorted(_DESCRIBERS))


def describe_module(module: Any, name: str = "") -> ModuleSpec:
    """Returns the :class:`ModuleSpec` of a module.

    The class is recognised by its name. A class the exporter does not know
    yields a spec without attributes; using it raises an error that names it.
    """
    kind = type(module).__name__
    describer = _DESCRIBERS.get(kind)
    spec = ModuleSpec(kind) if describer is None else describer(module)
    spec.name = name
    return spec
