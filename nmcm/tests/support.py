"""Shared helpers of the exporter tests: import paths and small models built directly as graphs.

Importing this module puts the ``nmcm`` packages of this checkout on
``sys.path``, so the tests run from the source tree without installing
anything. Nothing here needs PyTorch.
"""

from __future__ import annotations

import os
import sys

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
NMCM_DIR = os.path.dirname(TESTS_DIR)
REPO_DIR = os.path.dirname(NMCM_DIR)
for _package in ("common", "parser", "checker"):
    _path = os.path.join(NMCM_DIR, _package)
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np  # noqa: E402
from nmcm_common.ir import MODEL_INPUT, Graph  # noqa: E402


def make_rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def weights(rng: np.random.Generator, *shape: int) -> np.ndarray:
    """Random weights with a spread that keeps activations of order one."""
    fan_in = int(np.prod(shape[1:])) if len(shape) > 1 else int(shape[0])
    return (rng.standard_normal(shape) / np.sqrt(max(fan_in, 1))).astype(np.float32)


def bias(rng: np.random.Generator, size: int) -> np.ndarray:
    return (0.1 * rng.standard_normal(size)).astype(np.float32)


def batch_norm_params(rng: np.random.Generator, channels: int) -> tuple:
    """gamma, beta, running mean and running variance of a trained-looking BatchNorm."""
    return (
        rng.uniform(0.6, 1.4, channels).astype(np.float32),
        (0.2 * rng.standard_normal(channels)).astype(np.float32),
        (0.3 * rng.standard_normal(channels)).astype(np.float32),
        rng.uniform(0.4, 1.6, channels).astype(np.float32),
    )


def conv_bn_act(
    graph: Graph,
    source: int,
    rng: np.random.Generator,
    out_channels: int,
    kernel: int,
    stride: int = 1,
    groups: int = 1,
    activation: str | None = "ReLU6",
    eps: float = 1.0e-5,
    name: str = "",
) -> int:
    """Conv2d without bias, BatchNorm2d and an optional activation: the MobileNet building block."""
    in_channels = graph.shape_of(source)[0]
    index = graph.conv2d(
        source,
        weights(rng, out_channels, in_channels // groups, kernel, kernel),
        None,
        stride=stride,
        padding=kernel // 2,
        groups=groups,
        name=f"{name}.conv" if name else "",
    )
    gamma, beta, mean, var = batch_norm_params(rng, out_channels)
    index = graph.batch_norm(index, gamma, beta, mean, var, eps=eps, name=f"{name}.bn" if name else "")
    if activation is not None:
        index = graph.activation(activation, index, name=f"{name}.act" if name else "")
    return index


def mlp(seed: int = 1, features: int = 6, hidden: int = 8, classes: int = 4) -> Graph:
    """Linear, ReLU, Linear, Softmax."""
    rng = make_rng(seed)
    graph = Graph((features,))
    index = graph.linear(MODEL_INPUT, weights(rng, hidden, features), bias(rng, hidden))
    index = graph.activation("ReLU", index)
    index = graph.linear(index, weights(rng, classes, hidden), bias(rng, classes))
    graph.softmax(index)
    graph.validate()
    return graph


def small_cnn(seed: int = 2, classes: int = 5) -> Graph:
    """The shape of ``SimpleNN``: two Conv2d/ReLU/MaxPool2d stages, Flatten, Linear (input 1x12x12)."""
    rng = make_rng(seed)
    graph = Graph((1, 12, 12))
    index = graph.conv2d(MODEL_INPUT, weights(rng, 4, 1, 3, 3), bias(rng, 4), padding=1)
    index = graph.activation("ReLU", index)
    index = graph.max_pool2d(index, 2, 2)
    index = graph.conv2d(index, weights(rng, 6, 4, 3, 3), bias(rng, 6), padding=1)
    index = graph.activation("ReLU", index)
    index = graph.max_pool2d(index, 2, 2)
    index = graph.flatten(index)
    graph.linear(index, weights(rng, classes, 6 * 3 * 3), bias(rng, classes))
    graph.validate()
    return graph


def mobilenet_v1_like(
    seed: int = 3, width: int = 8, classes: int = 5, activation: str = "ReLU6", eps: float = 1.0e-5, size: int = 16
) -> Graph:
    """Stem, two depthwise-separable blocks, global average pooling, Dropout, classifier."""
    rng = make_rng(seed)
    graph = Graph((3, size, size))
    index = conv_bn_act(graph, MODEL_INPUT, rng, width, 3, stride=2, activation=activation, eps=eps, name="stem")
    channels = width
    for block, (stride, out_channels) in enumerate(((1, 2 * width), (2, 4 * width))):
        index = conv_bn_act(
            graph,
            index,
            rng,
            channels,
            3,
            stride=stride,
            groups=channels,
            activation=activation,
            eps=eps,
            name=f"block{block}.dw",
        )
        index = conv_bn_act(graph, index, rng, out_channels, 1, activation=activation, eps=eps, name=f"block{block}.pw")
        channels = out_channels
    index = graph.adaptive_avg_pool2d(index, 1)
    index = graph.flatten(index)
    index = graph.dropout(index, 0.2)
    graph.linear(index, weights(rng, classes, channels), bias(rng, classes), name="classifier")
    graph.validate()
    return graph


def inverted_residual(
    graph: Graph, source: int, rng: np.random.Generator, out_channels: int, stride: int, expand: int, name: str
) -> int:
    """MobileNetV2 block: 1x1 expand, 3x3 depthwise, linear 1x1 projection; residual Add when shapes allow."""
    in_channels = graph.shape_of(source)[0]
    hidden = in_channels * expand
    index = conv_bn_act(graph, source, rng, hidden, 1, name=f"{name}.expand")
    index = conv_bn_act(graph, index, rng, hidden, 3, stride=stride, groups=hidden, name=f"{name}.dw")
    index = conv_bn_act(graph, index, rng, out_channels, 1, activation=None, name=f"{name}.project")
    if stride == 1 and in_channels == out_channels:
        index = graph.add(source, index, name=f"{name}.add")
    return index


def mobilenet_v2_like(seed: int = 4, width: int = 6, classes: int = 5, size: int = 16) -> Graph:
    """Stem, three inverted-residual blocks (two with a residual ``Add``), head, pooling, classifier."""
    rng = make_rng(seed)
    graph = Graph((3, size, size))
    index = conv_bn_act(graph, MODEL_INPUT, rng, width, 3, stride=2, name="stem")
    index = inverted_residual(graph, index, rng, width, 1, 3, "block0")
    index = inverted_residual(graph, index, rng, 2 * width, 2, 3, "block1")
    index = inverted_residual(graph, index, rng, 2 * width, 1, 3, "block2")
    index = conv_bn_act(graph, index, rng, 6 * width, 1, name="head")
    index = graph.adaptive_avg_pool2d(index, 1)
    index = graph.flatten(index)
    graph.linear(index, weights(rng, classes, 6 * width), bias(rng, classes), name="classifier")
    graph.validate()
    return graph


def squeeze_excitation(graph: Graph, source: int, rng: np.random.Generator, squeeze: int, name: str) -> int:
    """MobileNetV3's SE block: pool, 1x1 conv + ReLU, 1x1 conv + HardSigmoid, scale the channels."""
    channels = graph.shape_of(source)[0]
    index = graph.adaptive_avg_pool2d(source, 1, name=f"{name}.pool")
    index = graph.conv2d(index, weights(rng, squeeze, channels, 1, 1), bias(rng, squeeze), name=f"{name}.fc1")
    index = graph.activation("ReLU", index, name=f"{name}.relu")
    index = graph.conv2d(index, weights(rng, channels, squeeze, 1, 1), bias(rng, channels), name=f"{name}.fc2")
    index = graph.activation("HardSigmoid", index, name=f"{name}.gate")
    return graph.mul(source, index, name=f"{name}.scale")


def mobilenet_v3_like(seed: int = 6, width: int = 8, classes: int = 5, size: int = 16) -> Graph:
    """MobileNetV3-Small in miniature: HardSwish stem, a block with SE and stride 2, a residual
    block with SE and HardSwish, a HardSwish head, pooling, classifier."""
    rng = make_rng(seed)
    graph = Graph((3, size, size))
    index = conv_bn_act(graph, MODEL_INPUT, rng, width, 3, stride=2, activation="HardSwish", name="stem")
    # block 0: depthwise 3x3 s2 + ReLU, SE, linear projection
    block = conv_bn_act(graph, index, rng, width, 3, stride=2, groups=width, activation="ReLU", name="block0.dw")
    block = squeeze_excitation(graph, block, rng, max(2, width // 4), "block0.se")
    index = conv_bn_act(graph, block, rng, width, 1, activation=None, name="block0.project")
    # block 1: expand 1x1 + HardSwish, depthwise 3x3 + HardSwish, SE, projection, residual Add
    block = conv_bn_act(graph, index, rng, 3 * width, 1, activation="HardSwish", name="block1.expand")
    block = conv_bn_act(graph, block, rng, 3 * width, 3, groups=3 * width, activation="HardSwish", name="block1.dw")
    block = squeeze_excitation(graph, block, rng, max(2, 3 * width // 4), "block1.se")
    block = conv_bn_act(graph, block, rng, width, 1, activation=None, name="block1.project")
    index = graph.add(index, block, name="block1.add")
    index = conv_bn_act(graph, index, rng, 6 * width, 1, activation="HardSwish", name="head")
    index = graph.adaptive_avg_pool2d(index, 1)
    index = graph.flatten(index)
    graph.linear(index, weights(rng, classes, 6 * width), bias(rng, classes), name="classifier")
    graph.validate()
    return graph


def recurrent_weights(rng: np.random.Generator, kind: str, input_size: int, hidden: int, layers: int = 1) -> list:
    """``weight_ih``, ``weight_hh``, ``bias_ih``, ``bias_hh`` per stacked layer."""
    gates = 4 if kind == "LSTM" else 3
    result = []
    for layer in range(layers):
        layer_in = input_size if layer == 0 else hidden
        result += [
            (0.5 * rng.standard_normal((gates * hidden, layer_in))).astype(np.float32),
            (0.5 * rng.standard_normal((gates * hidden, hidden))).astype(np.float32),
            (0.2 * rng.standard_normal(gates * hidden)).astype(np.float32),
            (0.2 * rng.standard_normal(gates * hidden)).astype(np.float32),
        ]
    return result


def recurrent_classifier(
    kind: str,
    seed: int = 5,
    steps: int = 6,
    features: int = 4,
    hidden: int = 5,
    layers: int = 1,
    classes: int = 3,
    dropout: float = 0.0,
) -> Graph:
    """(Stacked) LSTM or GRU over a sequence, last step into a Linear classifier."""
    rng = make_rng(seed)
    graph = Graph((steps, features))
    index = graph.recurrent(
        kind, MODEL_INPUT, recurrent_weights(rng, kind, features, hidden, layers), hidden, dropout=dropout, name="rnn"
    )
    graph.linear(index, weights(rng, classes, hidden), bias(rng, classes), name="classifier")
    graph.validate()
    return graph


def inputs_for(graph: Graph, samples: int = 4, seed: int = 100) -> np.ndarray:
    """Standard-normal inputs for a graph."""
    return make_rng(seed).standard_normal((samples,) + graph.input_shape).astype(np.float32)
