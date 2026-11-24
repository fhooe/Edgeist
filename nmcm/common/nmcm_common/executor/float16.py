"""Simulation of the runtime's float16 inference.

With ``NumericDataType::Float16`` the runtime stores the parameters and every
tensor (the model input included) as float16 and does the arithmetic of a
layer in float32. Storing a value converts it with ``float32_to_float16_bits``,
which rounds exact halves away from zero;
:func:`nmcm_common.numeric.round_to_float16` reproduces that conversion.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from nmcm_common.executor.reference import evaluate_node, prepare_batch
from nmcm_common.ir.graph import Graph, GraphError
from nmcm_common.ir.ops import MODEL_INPUT
from nmcm_common.numeric import round_to_float16


def run_float16(graph: Graph, inputs: Any, return_all: bool = False) -> Any:
    """Runs ``graph`` as the runtime does with float16 inference.

    Returns the model output as float32 (every value is a float16 value), or
    with ``return_all`` the outputs of all nodes.
    """
    if not graph.nodes:
        raise GraphError("the graph has no nodes")
    if graph.is_quantized():
        raise GraphError("an int8 graph cannot run as float16")
    rounded = graph.copy()
    for node in rounded.nodes:
        for param in node.params.values():
            param.data = round_to_float16(param.data)
    x, unbatched = prepare_batch(graph, inputs, np.float32)
    x = round_to_float16(x)
    outputs: list[np.ndarray] = []
    for node in rounded.nodes:
        sources = [x if source == MODEL_INPUT else outputs[source] for source in node.inputs]
        outputs.append(round_to_float16(evaluate_node(node, sources, np.float32)))
    if unbatched:
        outputs = [out[0] for out in outputs]
    return outputs if return_all else outputs[-1]
