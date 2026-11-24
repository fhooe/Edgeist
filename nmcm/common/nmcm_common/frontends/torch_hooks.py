"""Forward-hook front end for plain sequential PyTorch models (the path of the previous exporter).

Hooks on the leaf modules record the layers in call order. Operations written
directly in ``forward()`` (``+``, ``torch.flatten``, functional pooling, ...)
are invisible to hooks; use :mod:`nmcm_common.frontends.torch_fx` for such
models. ``torch`` is imported when :func:`trace_hooks` is called.
"""

from __future__ import annotations

from typing import Any, Sequence

from nmcm_common.frontends.modules import describe_module
from nmcm_common.frontends.trace import build_graph_from_sequence
from nmcm_common.ir.graph import Graph


def sample_shape(value: Any) -> tuple[int, ...]:
    """Shape of a hooked tensor without its batch dimension; ``()`` for anything that is not a tensor."""
    shape = getattr(value, "shape", None)
    return tuple(int(dim) for dim in shape)[1:] if shape is not None else ()


def trace_hooks(model: Any, input_shape: Sequence[int]) -> Graph:
    """Builds the graph of a model whose forward pass is a plain chain of layer modules.

    The model runs once on zeros in evaluation mode (so BatchNorm statistics are
    not touched) and is put back into its previous mode afterwards.
    ``input_shape`` is the shape of one sample (no batch dimension).
    """
    import torch  # pylint: disable=import-outside-toplevel

    names = {id(module): name for name, module in model.named_modules()}
    records: list[tuple[Any, Any, Any]] = []

    def hook(module: Any, inputs: Any, output: Any) -> None:
        records.append((module, inputs[0] if inputs else None, output))

    handles = [
        module.register_forward_hook(hook) for module in model.modules() if next(module.children(), None) is None
    ]
    was_training = model.training
    model.eval()
    try:
        parameter = next(model.parameters(), None)
        sample = torch.zeros((2, *input_shape))
        if parameter is not None:
            sample = sample.to(device=parameter.device, dtype=parameter.dtype)
        with torch.no_grad():
            model(sample)
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
    specs = [describe_module(module, names.get(id(module), "")) for module, _, _ in records]
    shapes = [(sample_shape(seen_input), sample_shape(output)) for _, seen_input, output in records]
    return build_graph_from_sequence(specs, input_shape, shapes)
