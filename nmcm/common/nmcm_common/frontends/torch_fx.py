"""``torch.fx`` front end: symbolic trace of a PyTorch model into the neutral trace form.

This module is deliberately thin. It runs ``torch.fx.symbolic_trace`` and copies
every node into a :class:`~nmcm_common.frontends.trace.TraceNode`; what a node
means is decided in :mod:`nmcm_common.frontends.trace`, which is tested without
PyTorch. ``torch`` is imported when :func:`trace_fx` is called.
"""

from __future__ import annotations

import inspect
from typing import Any, Sequence

from nmcm_common.frontends.modules import describe_module
from nmcm_common.frontends.trace import Ref, TraceNode, build_graph_from_trace
from nmcm_common.ir.graph import Graph


def target_name(target: Any) -> str:
    """Name of an fx call target: the string itself, or ``module.function`` of a callable."""
    if isinstance(target, str):
        return target
    module = getattr(target, "__module__", None) or ""
    name = getattr(target, "__name__", None) or repr(target)
    return f"{module}.{name}" if module else str(name)


def default_concrete_args(forward: Any) -> dict[str, Any]:
    """Default values of all parameters of ``forward`` behind the first one.

    ``torch.fx`` turns every parameter into a graph input unless it is given a
    concrete value, and then fails on Python control flow such as
    ``if return_probs:``. The exporter traces the path the defaults select,
    which is the path a plain ``model(x)`` call takes.
    """
    parameters = list(inspect.signature(forward).parameters.values())
    return {
        parameter.name: parameter.default
        for parameter in parameters[1:]
        if parameter.default is not inspect.Parameter.empty
        and parameter.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }


def convert_argument(value: Any, node_type: type) -> Any:
    """Replaces fx nodes inside an argument by :class:`Ref` objects, keeping the structure."""
    if isinstance(value, node_type):
        return Ref(value.name)
    if isinstance(value, tuple):
        return tuple(convert_argument(item, node_type) for item in value)
    if isinstance(value, list):
        return [convert_argument(item, node_type) for item in value]
    if isinstance(value, slice):
        return slice(
            convert_argument(value.start, node_type),
            convert_argument(value.stop, node_type),
            convert_argument(value.step, node_type),
        )
    return value


def trace_nodes(traced: Any, node_type: type) -> list[TraceNode]:
    """Copies the nodes of a ``torch.fx.GraphModule`` into trace nodes."""
    modules = dict(traced.named_modules())
    nodes = []
    for node in traced.graph.nodes:
        spec = describe_module(modules[node.target], str(node.target)) if node.op == "call_module" else None
        nodes.append(
            TraceNode(
                name=node.name,
                op=node.op,
                target=target_name(node.target),
                args=convert_argument(tuple(node.args), node_type),
                kwargs={key: convert_argument(value, node_type) for key, value in node.kwargs.items()},
                module=spec,
            )
        )
    return nodes


def trace_fx(model: Any, input_shape: Sequence[int], concrete_args: dict[str, Any] | None = None) -> Graph:
    """Builds the graph of ``model`` from a symbolic trace.

    ``input_shape`` is the shape of one sample (no batch dimension).
    ``concrete_args`` is passed to ``torch.fx.symbolic_trace``; by default the
    extra parameters of ``forward`` keep their default values.
    """
    import torch.fx  # pylint: disable=import-outside-toplevel

    if concrete_args is None:
        concrete_args = default_concrete_args(model.forward)
    traced = torch.fx.symbolic_trace(model, concrete_args=concrete_args or None)
    return build_graph_from_trace(trace_nodes(traced, torch.fx.Node), input_shape)
