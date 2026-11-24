"""Stand-ins for PyTorch tensors and layer modules, for testing the front-end logic without PyTorch.

The classes carry the names and attributes of their ``torch.nn`` counterparts
(as of PyTorch 2.x), which is all :func:`nmcm_common.frontends.describe_module`
looks at. They compute nothing.
"""

from __future__ import annotations

import numpy as np


class FakeTensor:
    """Behaves like a ``torch.nn.Parameter`` as far as the exporter touches it."""

    def __init__(self, array, requires_grad=True):
        self._array = np.asarray(array, dtype=np.float32)
        self.requires_grad = requires_grad

    @property
    def shape(self):
        return self._array.shape

    def detach(self):
        return FakeTensor(self._array, False)

    def cpu(self):
        return self

    def numpy(self):
        if self.requires_grad:
            # PyTorch raises here as well; the exporter has to call detach() first.
            raise RuntimeError("Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.")
        return self._array


def _tensor(value, requires_grad=True):
    return None if value is None else FakeTensor(value, requires_grad)


class Module:
    """The part of the ``torch.nn.Module`` protocol the hook front end uses on a leaf module."""

    def children(self):
        return iter(())

    def register_forward_hook(self, hook):
        hooks = self.__dict__.setdefault("_forward_hooks", [])
        hooks.append(hook)

        class Handle:
            def remove(self):
                hooks.remove(hook)

        return Handle()

    def __call__(self, x):
        output = self.forward(x)
        for hook in list(self.__dict__.get("_forward_hooks", [])):
            hook(self, (x,), output)
        return output


class Linear(Module):
    def __init__(self, weight, bias=None, requires_grad=True):
        self.weight = _tensor(weight, requires_grad)
        self.bias = _tensor(bias, requires_grad)
        self.out_features, self.in_features = self.weight.shape


class Conv2d(Module):
    def __init__(
        self, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, padding_mode="zeros", requires_grad=True
    ):
        self.weight = _tensor(weight, requires_grad)
        self.bias = _tensor(bias, requires_grad)
        pair = lambda v: v if isinstance(v, (tuple, str)) else (v, v)  # noqa: E731
        self.stride, self.padding, self.dilation = pair(stride), pair(padding), pair(dilation)
        self.groups = groups
        self.padding_mode = padding_mode
        self.kernel_size = tuple(self.weight.shape[2:])


class _BatchNorm(Module):
    def __init__(self, weight, bias, running_mean, running_var, eps=1e-5, requires_grad=True):
        self.weight = _tensor(weight, requires_grad)
        self.bias = _tensor(bias, requires_grad)
        self.running_mean = _tensor(running_mean, False)
        self.running_var = _tensor(running_var, False)
        self.eps = eps


class BatchNorm1d(_BatchNorm):
    pass


class BatchNorm2d(_BatchNorm):
    pass


class ReLU(Module):
    pass


class ReLU6(Module):
    pass


class Sigmoid(Module):
    pass


class Tanh(Module):
    pass


class Hardsigmoid(Module):
    pass


class Hardswish(Module):
    pass


class Identity(Module):
    pass


class Softmax(Module):
    def __init__(self, dim=None):
        self.dim = dim


class Flatten(Module):
    def __init__(self, start_dim=1, end_dim=-1):
        self.start_dim, self.end_dim = start_dim, end_dim


class Dropout(Module):
    def __init__(self, p=0.5):
        self.p = p


class MaxPool2d(Module):
    def __init__(self, kernel_size, stride=None, padding=0, dilation=1, return_indices=False, ceil_mode=False):
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding, self.dilation = padding, dilation
        self.return_indices, self.ceil_mode = return_indices, ceil_mode


class AvgPool2d(Module):
    def __init__(
        self, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None
    ):
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding, self.ceil_mode = padding, ceil_mode
        self.count_include_pad, self.divisor_override = count_include_pad, divisor_override


class AdaptiveAvgPool2d(Module):
    def __init__(self, output_size):
        self.output_size = output_size


class AdaptiveAvgPool1d(Module):
    def __init__(self, output_size):
        self.output_size = output_size


class _Recurrent(Module):
    def __init__(self, weights, input_size, hidden_size, num_layers=1, bias=True, batch_first=False, dropout=0.0,
                 bidirectional=False, requires_grad=True):  # fmt: skip
        self.input_size, self.hidden_size, self.num_layers = input_size, hidden_size, num_layers
        self.bias, self.batch_first, self.dropout, self.bidirectional = bias, batch_first, dropout, bidirectional
        for layer in range(num_layers):
            w_ih, w_hh, b_ih, b_hh = weights[4 * layer : 4 * layer + 4]
            setattr(self, f"weight_ih_l{layer}", _tensor(w_ih, requires_grad))
            setattr(self, f"weight_hh_l{layer}", _tensor(w_hh, requires_grad))
            if bias:
                setattr(self, f"bias_ih_l{layer}", _tensor(b_ih, requires_grad))
                setattr(self, f"bias_hh_l{layer}", _tensor(b_hh, requires_grad))


class LSTM(_Recurrent):
    proj_size = 0


class GRU(_Recurrent):
    pass


class Upsample(Module):
    """A module class the exporter does not know."""

    scale_factor = 2


# --- a stand-in for the parts of the PyTorch API the adapters call --------------------------------
#
# The classes below let ``torch_fx.py``, ``torch_hooks.py`` and ``torch_verify.py`` run without
# PyTorch, so that every line of the adapters is executed at least against this imitation. They
# follow the PyTorch API as documented; they are no proof that the adapters work with PyTorch.


class Model(Module):
    """A model with the mode, iteration and call protocol of ``torch.nn.Module``.

    ``layers`` are called in order; ``forward_function(model, x)`` replaces that when given.
    """

    def __init__(self, layers, forward_function=None, training=True):
        self.layers = list(layers)
        self.forward_function = forward_function
        self.training = training
        self.calls = 0
        self.modes_seen = []

    def children(self):
        return iter(self.layers)

    def named_modules(self):
        yield "", self
        seen = set()
        for index, layer in enumerate(self.layers):
            if id(layer) not in seen:
                seen.add(id(layer))
                yield f"layers.{index}", layer

    def modules(self):
        return (module for _, module in self.named_modules())

    def parameters(self):
        for layer in self.layers:
            for name in ("weight", "bias"):
                if getattr(layer, name, None) is not None:
                    yield getattr(layer, name)

    def eval(self):
        return self.train(False)

    def train(self, mode=True):
        self.training = mode
        return self

    def forward(self, x):
        self.calls += 1
        self.modes_seen.append(self.training)
        if self.forward_function is not None:
            return self.forward_function(self, x)
        for layer in self.layers:
            x = layer(x)
        return x

    def hooks_left(self):
        return sum(len(layer.__dict__.get("_forward_hooks", [])) for layer in self.layers)


class FxNode:
    """What the fx adapter reads from a ``torch.fx.Node``."""

    def __init__(self, name, op, target, args=(), kwargs=None):
        self.name, self.op, self.target, self.args, self.kwargs = name, op, target, args, kwargs or {}


def install(modules):
    """Puts stand-ins for ``torch`` and ``torch.fx`` into ``modules`` (a dict for ``sys.modules``) and returns them."""
    import contextlib
    import types

    torch = types.ModuleType("torch")
    torch.zeros = lambda shape: FakeTensor(np.zeros(shape, dtype=np.float32), requires_grad=False)
    torch.from_numpy = lambda array: FakeTensor(array, requires_grad=False)
    torch.no_grad = contextlib.nullcontext
    fx = types.ModuleType("torch.fx")
    fx.Node = FxNode
    torch.fx = fx
    modules["torch"] = torch
    modules["torch.fx"] = fx
    return torch, fx


def _to(self, device=None, dtype=None):
    return self


FakeTensor.to = _to
FakeTensor.device = "cpu"
FakeTensor.dtype = "float32"
