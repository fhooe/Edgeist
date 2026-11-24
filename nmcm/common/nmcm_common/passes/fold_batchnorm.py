"""Folds a BatchNorm layer into the Conv2d or Linear layer directly in front of it."""

from __future__ import annotations

import numpy as np

from nmcm_common.ir.graph import Graph, Param


def fold_batchnorm(graph: Graph) -> tuple[Graph, list[str]]:
    """Returns a new graph in which every foldable BatchNorm is merged into its predecessor.

    A ``BatchNorm2d`` behind a ``Conv2d`` (or a ``BatchNorm1d`` behind a
    ``Linear``) is folded only where that is exact: the BatchNorm is the only
    consumer of the layer, the layer has no fused activation and float weights.
    With ``s = gamma / sqrt(running_var + eps)`` per output channel::

        weight' = weight * s          bias' = (bias - running_mean) * s + beta

    The new parameters are computed in float64 and stored as float32. The folded
    weight keeps the trainable flag of the layer weight. The folded bias keeps the
    flag of the layer bias if the layer had one, otherwise that of the BatchNorm
    bias. gamma, beta and the running statistics no longer exist afterwards, so
    they cannot be trained on the device.

    The second return value lists what was done, one line per folded layer.
    """
    result = graph.copy()
    log: list[str] = []
    removed: dict[int, int] = {}
    for index, node in enumerate(result.nodes):
        if node.kind not in ("BatchNorm1d", "BatchNorm2d"):
            continue
        source = node.inputs[0]
        if source < 0 or source in removed:
            continue
        layer = result.nodes[source]
        expected = "Conv2d" if node.kind == "BatchNorm2d" else "Linear"
        if layer.kind != expected or layer.activation != "None":
            continue
        if result.consumers(source) != [index]:
            log.append(
                f"kept {result.describe(index)}: {result.describe(source)} has other consumers, folding is not exact"
            )
            continue
        weight = layer.params["weight"]
        if weight.data.dtype == np.int8:
            continue
        gamma = node.params["weight"].data.astype(np.float64)
        beta = node.params["bias"].data.astype(np.float64)
        mean = node.params["running_mean"].data.astype(np.float64)
        var = node.params["running_var"].data.astype(np.float64)
        scale = gamma / np.sqrt(var + float(node.attrs["eps"]))
        folded_weight = weight.data.astype(np.float64) * scale.reshape((-1,) + (1,) * (weight.data.ndim - 1))
        if "bias" in layer.params:
            old_bias = layer.params["bias"].data.astype(np.float64)
            bias_trainable = layer.params["bias"].trainable
        else:
            old_bias = np.zeros_like(mean)
            bias_trainable = node.params["bias"].trainable
        folded_bias = (old_bias - mean) * scale + beta
        layer.params["weight"] = Param(folded_weight.astype(np.float32), weight.trainable)
        layer.params["bias"] = Param(folded_bias.astype(np.float32), bias_trainable)
        removed[index] = source
        log.append(
            f"folded {result.describe(index)} into {result.describe(source)}; "
            "its gamma, beta and running statistics can no longer be trained on the device"
        )
    if removed:
        result.remove_nodes(removed)
    return result, log
