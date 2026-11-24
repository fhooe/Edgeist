"""Fuses standalone activation layers into the ``activation`` field of the layer in front of them."""

from __future__ import annotations

from nmcm_common.ir.graph import Graph, GraphError
from nmcm_common.ir.ops import ACTIVATION_KINDS, FUSABLE_KINDS

#: Accepted values of the ``hardswish`` argument.
HARDSWISH_MODES = ("frozen", "never")


def fuse_activations(graph: Graph, hardswish: str = "frozen") -> tuple[Graph, list[str]]:
    """Returns a new graph with activation layers fused into ``Conv2d``, ``Linear`` and ``Add``.

    An activation (``ReLU``, ``ReLU6``, ``Sigmoid``, ``Tanh``, ``HardSigmoid``,
    ``HardSwish``) is fused when it is the only consumer of a ``Conv2d``,
    ``Linear`` or ``Add`` that has no fused activation yet. The fused layer
    behaves exactly like the two separate layers.

    ``HardSwish`` is special: its derivative needs the layer input, which a fused
    layer does not keep, so the runtime rejects a fused ``HardSwish`` in a layer
    that gradients must pass through (plan section 4). ``hardswish`` selects:

    ``"frozen"`` (default)
        fuse ``HardSwish`` only where neither the layer nor any layer its input
        depends on owns a trainable parameter;
    ``"never"``
        keep every ``HardSwish`` as a standalone layer.

    The second return value lists what was done.
    """
    if hardswish not in HARDSWISH_MODES:
        raise GraphError(f"hardswish must be one of {HARDSWISH_MODES}, got {hardswish!r}")
    result = graph.copy()
    log: list[str] = []
    removed: dict[int, int] = {}
    needs_gradient = result.has_trainable_upstream()
    for index, node in enumerate(result.nodes):
        if node.kind not in ACTIVATION_KINDS:
            continue
        source = node.inputs[0]
        if source < 0 or source in removed:
            continue
        layer = result.nodes[source]
        if layer.kind not in FUSABLE_KINDS or layer.activation != "None":
            continue
        if result.consumers(source) != [index]:
            continue
        if layer.is_quantized() or node.is_quantized():
            # The output scale of the layer describes the tensor in front of the activation.
            continue
        if node.kind == "HardSwish":
            if hardswish == "never":
                log.append(f"kept {result.describe(index)}: HardSwish fusion is switched off")
                continue
            if needs_gradient[source]:
                log.append(
                    f"kept {result.describe(index)}: {result.describe(source)} is trainable or has trainable "
                    "layers in front of it, and a fused HardSwish cannot be back-propagated"
                )
                continue
        layer.activation = node.kind
        removed[index] = source
        log.append(f"fused {result.describe(index)} into {result.describe(source)}")
    if removed:
        result.remove_nodes(removed)
    return result, log
