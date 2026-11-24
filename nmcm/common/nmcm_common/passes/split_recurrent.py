"""Splits stacked recurrent layers into consecutive single layers."""

from __future__ import annotations

from nmcm_common.ir.graph import Graph, Node
from nmcm_common.ir.ops import MODEL_INPUT, RECURRENT_GATES


def split_stacked_recurrent(graph: Graph) -> tuple[Graph, list[str]]:
    """Returns a new graph in which every ``LSTM``/``GRU`` node has exactly one layer.

    The runtime knows single recurrent layers only (plan section 3.2): a stack
    becomes consecutive layers, all but the last returning the whole sequence;
    the last one keeps the ``return_sequences`` setting of the stack. Dropout
    between stacked layers (PyTorch applies it to the output of every layer
    except the last) becomes a ``Dropout`` layer, which is the identity at
    inference. Parameters are copied unchanged.

    Bidirectional layers and ``proj_size`` are rejected when the graph is built
    (:class:`~nmcm_common.ir.graph.UnsupportedError`), for single layers as well.

    The second return value lists what was done.
    """
    result = Graph(graph.input_shape)
    result.input_scale = graph.input_scale
    result.input_zero_point = graph.input_zero_point
    log: list[str] = []
    new_index: dict[int, int] = {MODEL_INPUT: MODEL_INPUT}
    for index, node in enumerate(graph.nodes):
        inputs = [new_index[source] for source in node.inputs]
        layers = int(node.attrs.get("num_layers", 1)) if node.kind in RECURRENT_GATES else 1
        if layers == 1:
            new_index[index] = result.add_node(node.kind, inputs, node.attrs, node.params, node.name, node.activation)
            _copy_quantization(node, result.nodes[-1])
            continue
        source = inputs[0]
        hidden = node.attrs["hidden_size"]
        rate = float(node.attrs.get("dropout", 0.0))
        for layer in range(layers):
            last = layer == layers - 1
            attrs = {
                "input_size": node.attrs["input_size"] if layer == 0 else hidden,
                "hidden_size": hidden,
                "num_layers": 1,
                "return_sequences": node.attrs["return_sequences"] if last else True,
                "dropout": 0.0,
            }
            params = {
                "weight_ih_l0": node.params[f"weight_ih_l{layer}"],
                "weight_hh_l0": node.params[f"weight_hh_l{layer}"],
                "bias_ih_l0": node.params[f"bias_ih_l{layer}"],
                "bias_hh_l0": node.params[f"bias_hh_l{layer}"],
            }
            name = f"{node.name}.l{layer}" if node.name else f"l{layer}"
            source = result.add_node(node.kind, [source], attrs, params, name)
            if not last and rate > 0.0:
                source = result.add_node("Dropout", [source], {"p": rate}, {}, f"{name}.dropout")
        _copy_quantization(node, result.nodes[-1])
        new_index[index] = source
        extra = f" with Dropout({rate:g}) between them" if rate > 0.0 else ""
        log.append(f"split {graph.describe(index)} into {layers} single {node.kind} layers{extra}")
    result = result.copy()  # nodes must not share parameter objects with the input graph
    result.infer_shapes()
    return result, log


def _copy_quantization(source: Node, target: Node) -> None:
    target.output_scale = source.output_scale
    target.output_zero_point = source.output_zero_point
    target.weight_scales = None if source.weight_scales is None else source.weight_scales.copy()
