"""Front ends that build the model representation from PyTorch.

``modules`` and ``trace`` hold all the logic and need numpy only. The
``torch_fx``, ``torch_hooks`` and ``torch_verify`` modules are thin adapters
that import ``torch`` when they are called.
"""

from nmcm_common.frontends.modules import SUPPORTED_MODULES, ModuleSpec, describe_module, tensor_to_numpy
from nmcm_common.frontends.trace import (
    Ref,
    TraceInterpreter,
    TraceNode,
    build_graph_from_sequence,
    build_graph_from_trace,
)

__all__ = [
    "ModuleSpec",
    "Ref",
    "SUPPORTED_MODULES",
    "TraceInterpreter",
    "TraceNode",
    "build_graph_from_sequence",
    "build_graph_from_trace",
    "describe_module",
    "tensor_to_numpy",
]
