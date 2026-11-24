"""Stores a :class:`~nmcm_common.ir.graph.Graph` in a single ``.npz`` file and loads it again.

The file holds one JSON document (key ``graph``) with the structure and one
array per parameter tensor. It lets any tool that can write numpy arrays feed
the exporter without PyTorch, and it lets the command line tools be tested
without PyTorch.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from nmcm_common.ir.graph import Graph, GraphError, Node, Param

#: Version of the ``.npz`` graph file layout.
GRAPH_FILE_VERSION = 1


def _plain(value: Any) -> Any:
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_graph(graph: Graph, path: str) -> None:
    """Writes ``graph`` to ``path`` (``.npz``)."""
    arrays: dict[str, np.ndarray] = {}
    nodes = []
    for index, node in enumerate(graph.nodes):
        params = {}
        for name, param in node.params.items():
            key = f"n{index}.{name}"
            arrays[key] = param.data
            params[name] = {"array": key, "trainable": param.trainable}
        entry = {
            "kind": node.kind,
            "name": node.name,
            "inputs": list(node.inputs),
            "attrs": {key: _plain(value) for key, value in node.attrs.items()},
            "params": params,
            "activation": node.activation,
            "output_scale": float(node.output_scale),
            "output_zero_point": int(node.output_zero_point),
        }
        if node.weight_scales is not None:
            key = f"n{index}.weight_scales"
            arrays[key] = np.asarray(node.weight_scales, dtype=np.float32)
            entry["weight_scales"] = key
        nodes.append(entry)
    document = {
        "version": GRAPH_FILE_VERSION,
        "input_shape": list(graph.input_shape),
        "input_scale": float(graph.input_scale),
        "input_zero_point": int(graph.input_zero_point),
        "nodes": nodes,
    }
    with open(path, "wb") as handle:
        np.savez(handle, graph=np.array(json.dumps(document)), **arrays)


def load_graph(path: str) -> Graph:
    """Reads a graph written by :func:`save_graph` and validates it."""
    with np.load(path, allow_pickle=False) as data:
        if "graph" not in data:
            raise GraphError(f"'{path}' is not a graph file (no 'graph' entry)")
        document = json.loads(str(data["graph"]))
        if document.get("version") != GRAPH_FILE_VERSION:
            raise GraphError(f"'{path}': unsupported graph file version {document.get('version')!r}")
        graph = Graph(document["input_shape"])
        for entry in document["nodes"]:
            params = {
                name: Param(np.array(data[info["array"]]), bool(info["trainable"]))
                for name, info in entry["params"].items()
            }
            attrs = {key: tuple(value) if isinstance(value, list) else value for key, value in entry["attrs"].items()}
            index = graph.add_node(
                entry["kind"], entry["inputs"], attrs, params, entry.get("name", ""), entry.get("activation", "None")
            )
            node: Node = graph.nodes[index]
            node.output_scale = float(entry.get("output_scale", 0.0))
            node.output_zero_point = int(entry.get("output_zero_point", 0))
            if "weight_scales" in entry:
                node.weight_scales = np.array(data[entry["weight_scales"]], dtype=np.float32)
        graph.input_scale = float(document.get("input_scale", 0.0))
        graph.input_zero_point = int(document.get("input_zero_point", 0))
    graph.validate()
    return graph
