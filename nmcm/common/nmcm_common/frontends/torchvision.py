"""Model graphs of torchvision's MobileNets from their weight files, without PyTorch.

torchvision's ``mobilenet_v2`` and ``mobilenet_v3_small`` are written out here as the layers of the
model graph (:class:`~nmcm_common.ir.Graph`), block by block as torchvision defines them
(``torchvision/models/mobilenetv2.py`` and ``mobilenetv3.py``), and filled with the tensors of a
``state_dict`` that :func:`~nmcm_common.frontends.torch_pickle.load_state_dict` read. Every tensor of
the file must be used, with the shape the block expects; ``num_batches_tracked`` is the only one
that is not (it does not change the model). So a file of another architecture, or a mistake in a
block here, stops with :class:`~nmcm_common.ir.GraphError`.

The graph is the model in evaluation mode: Conv2d, BatchNorm2d and the activation of each
``Conv2dNormActivation``, the residual ``Add`` of an inverted residual block, the
squeeze-and-excitation of MobileNetV3 as ``AdaptiveAvgPool2d``, two 1x1 ``Conv2d`` and ``Mul``, then
the pooling and the classifier with its ``Dropout`` (inactive in inference). It takes the
normalised image (``(pixel / 255 - mean) / std`` with the ImageNet mean and std below) and gives
the logits of the 1000 classes; the export folds the BatchNorm layers and the normalisation.

``trainable`` says which parameters the device may train: ``"none"``, ``"classifier"`` (the last
``Linear``) or ``"all"``. With ``classes`` the last ``Linear`` is replaced by one with that many
outputs, zero weights and zero bias, to be trained on the device on its own classes (a
``"classifier"`` model then predicts every class with the same probability until it has learnt).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..ir import MODEL_INPUT, Graph, GraphError

#: The normalisation of torchvision's ImageNet models, per channel (R, G, B) of pixel / 255.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

TRAINABLE_CHOICES = ("none", "classifier", "all")


class _Weights:
    """The tensors of a state_dict; remembers which were used."""

    def __init__(self, state: Mapping[str, np.ndarray]) -> None:
        self.state = {name: np.asarray(value) for name, value in state.items()}
        self.used: set[str] = set()

    def take(self, name: str, shape: tuple[int, ...]) -> np.ndarray:
        if name not in self.state:
            raise GraphError(f"the weight file has no tensor {name}: not the architecture asked for")
        value = self.state[name]
        if tuple(value.shape) != tuple(shape):
            raise GraphError(f"{name} has the shape {tuple(value.shape)}, the architecture needs {tuple(shape)}")
        self.used.add(name)
        return value.astype(np.float32)

    def check_all_used(self) -> None:
        left = sorted(name for name in self.state if name not in self.used and not name.endswith("num_batches_tracked"))
        if left:
            raise GraphError(f"the weight file has {len(left)} tensors the architecture does not use, e.g. {left[:3]}")


@dataclass
class _Builder:
    graph: Graph
    weights: _Weights
    trainable: str
    eps: float

    @property
    def backbone_trainable(self) -> bool:
        return self.trainable == "all"

    def conv_bn(
        self,
        source: int,
        prefix: str,
        in_channels: int,
        out_channels: int,
        kernel: int,
        stride: int = 1,
        groups: int = 1,
        activation: str | None = None,
        conv_name: str | None = None,
        bn_name: str | None = None,
    ) -> int:
        """torchvision's Conv2dNormActivation: Conv2d without bias, BatchNorm2d, activation."""
        conv_name = conv_name or f"{prefix}.0"
        bn_name = bn_name or f"{prefix}.1"
        weight = self.weights.take(f"{conv_name}.weight", (out_channels, in_channels // groups, kernel, kernel))
        index = self.graph.conv2d(
            source,
            weight,
            None,
            stride=stride,
            padding=(kernel - 1) // 2,
            groups=groups,
            trainable=self.backbone_trainable,
            name=conv_name,
        )
        index = self.graph.batch_norm(
            index,
            self.weights.take(f"{bn_name}.weight", (out_channels,)),
            self.weights.take(f"{bn_name}.bias", (out_channels,)),
            self.weights.take(f"{bn_name}.running_mean", (out_channels,)),
            self.weights.take(f"{bn_name}.running_var", (out_channels,)),
            eps=self.eps,
            trainable=self.backbone_trainable,
            name=bn_name,
        )
        if activation is not None:
            index = self.graph.activation(activation, index, name=f"{prefix}.act")
        return index

    def conv_bias(self, source: int, prefix: str, in_channels: int, out_channels: int) -> int:
        """A 1x1 Conv2d with bias (the fully connected layers of a squeeze-and-excitation block)."""
        return self.graph.conv2d(
            source,
            self.weights.take(f"{prefix}.weight", (out_channels, in_channels, 1, 1)),
            self.weights.take(f"{prefix}.bias", (out_channels,)),
            trainable=self.backbone_trainable,
            name=prefix,
        )

    def linear(self, source: int, prefix: str, in_features: int, out_features: int, last: bool, classes: int | None) -> int:
        trainable = self.trainable == "all" or (self.trainable == "classifier" and last)
        if last and classes is not None:
            if classes < 2:
                raise GraphError("a classifier needs at least 2 classes")
            self.weights.take(f"{prefix}.weight", (out_features, in_features))  # replaced, but it belongs to the file
            self.weights.take(f"{prefix}.bias", (out_features,))
            weight = np.zeros((classes, in_features), dtype=np.float32)
            bias = np.zeros((classes,), dtype=np.float32)
        else:
            weight = self.weights.take(f"{prefix}.weight", (out_features, in_features))
            bias = self.weights.take(f"{prefix}.bias", (out_features,))
        return self.graph.linear(source, weight, bias, trainable=trainable, name=prefix)


def _make_divisible(value: float, divisor: int = 8) -> int:
    """torchvision's _make_divisible: the channel counts of its MobileNets."""
    new_value = max(divisor, int(value + divisor / 2) // divisor * divisor)
    if new_value < 0.9 * value:
        new_value += divisor
    return new_value


def _check(trainable: str, input_size: tuple[int, int]) -> None:
    if trainable not in TRAINABLE_CHOICES:
        raise GraphError(f"trainable must be one of {TRAINABLE_CHOICES}, not {trainable!r}")
    if len(input_size) != 2 or min(input_size) < 32:
        raise GraphError(f"input size {input_size}: expected (height, width), each at least 32")


def mobilenet_v2_graph(
    state: Mapping[str, np.ndarray],
    input_size: tuple[int, int] = (224, 224),
    trainable: str = "classifier",
    classes: int | None = None,
) -> Graph:
    """torchvision's ``mobilenet_v2`` (width 1.0), 3.5 million parameters, 0.3 GMAC at 224 x 224."""
    _check(trainable, input_size)
    weights = _Weights(state)
    graph = Graph((3, int(input_size[0]), int(input_size[1])))
    build = _Builder(graph, weights, trainable, 1.0e-5)
    settings = [  # expansion t, output channels c, repeats n, first stride s
        (1, 16, 1, 1),
        (6, 24, 2, 2),
        (6, 32, 3, 2),
        (6, 64, 4, 2),
        (6, 96, 3, 1),
        (6, 160, 3, 2),
        (6, 320, 1, 1),
    ]
    index = build.conv_bn(MODEL_INPUT, "features.0", 3, 32, 3, stride=2, activation="ReLU6")
    channels = 32
    feature = 1
    for expansion, out_channels, repeats, first_stride in settings:
        for repeat in range(repeats):
            stride = first_stride if repeat == 0 else 1
            prefix = f"features.{feature}.conv"
            hidden = int(round(channels * expansion))
            block_input = index
            part = 0
            if expansion != 1:
                index = build.conv_bn(index, f"{prefix}.{part}", channels, hidden, 1, activation="ReLU6")
                part += 1
            index = build.conv_bn(index, f"{prefix}.{part}", hidden, hidden, 3, stride=stride, groups=hidden, activation="ReLU6")
            part += 1
            index = build.conv_bn(
                index,
                prefix,
                hidden,
                out_channels,
                1,
                conv_name=f"{prefix}.{part}",
                bn_name=f"{prefix}.{part + 1}",
            )
            if stride == 1 and channels == out_channels:
                index = graph.add(block_input, index, name=f"features.{feature}.add")
            channels = out_channels
            feature += 1
    index = build.conv_bn(index, f"features.{feature}", channels, 1280, 1, activation="ReLU6")
    index = graph.flatten(graph.adaptive_avg_pool2d(index, 1, name="pool"), name="flatten")
    index = graph.dropout(index, 0.2, name="classifier.0")
    build.linear(index, "classifier.1", 1280, 1000, last=True, classes=classes)
    weights.check_all_used()
    graph.validate()
    return graph


def mobilenet_v3_small_graph(
    state: Mapping[str, np.ndarray],
    input_size: tuple[int, int] = (224, 224),
    trainable: str = "classifier",
    classes: int | None = None,
) -> Graph:
    """torchvision's ``mobilenet_v3_small``, 2.5 million parameters, 0.06 GMAC at 224 x 224."""
    _check(trainable, input_size)
    weights = _Weights(state)
    graph = Graph((3, int(input_size[0]), int(input_size[1])))
    build = _Builder(graph, weights, trainable, 1.0e-3)
    settings = [  # input, kernel, expanded, output, squeeze-and-excitation, HardSwish, stride
        (16, 3, 16, 16, True, False, 2),
        (16, 3, 72, 24, False, False, 2),
        (24, 3, 88, 24, False, False, 1),
        (24, 5, 96, 40, True, True, 2),
        (40, 5, 240, 40, True, True, 1),
        (40, 5, 240, 40, True, True, 1),
        (40, 5, 120, 48, True, True, 1),
        (48, 5, 144, 48, True, True, 1),
        (48, 5, 288, 96, True, True, 2),
        (96, 5, 576, 96, True, True, 1),
        (96, 5, 576, 96, True, True, 1),
    ]
    index = build.conv_bn(MODEL_INPUT, "features.0", 3, 16, 3, stride=2, activation="HardSwish")
    for number, (in_channels, kernel, expanded, out_channels, use_se, use_hs, stride) in enumerate(settings, start=1):
        prefix = f"features.{number}.block"
        activation = "HardSwish" if use_hs else "ReLU"
        block_input = index
        part = 0
        if expanded != in_channels:
            index = build.conv_bn(index, f"{prefix}.{part}", in_channels, expanded, 1, activation=activation)
            part += 1
        index = build.conv_bn(index, f"{prefix}.{part}", expanded, expanded, kernel, stride=stride, groups=expanded, activation=activation)
        part += 1
        if use_se:
            squeeze = _make_divisible(expanded // 4, 8)
            scale = graph.adaptive_avg_pool2d(index, 1, name=f"{prefix}.{part}.avgpool")
            scale = build.conv_bias(scale, f"{prefix}.{part}.fc1", expanded, squeeze)
            scale = graph.activation("ReLU", scale, name=f"{prefix}.{part}.relu")
            scale = build.conv_bias(scale, f"{prefix}.{part}.fc2", squeeze, expanded)
            scale = graph.activation("HardSigmoid", scale, name=f"{prefix}.{part}.scale")
            index = graph.mul(index, scale, name=f"{prefix}.{part}.mul")
            part += 1
        index = build.conv_bn(index, f"{prefix}.{part}", expanded, out_channels, 1)
        if stride == 1 and in_channels == out_channels:
            index = graph.add(block_input, index, name=f"features.{number}.add")
    index = build.conv_bn(index, "features.12", 96, 576, 1, activation="HardSwish")
    index = graph.flatten(graph.adaptive_avg_pool2d(index, 1, name="avgpool"), name="flatten")
    index = build.linear(index, "classifier.0", 576, 1024, last=False, classes=None)
    index = graph.activation("HardSwish", index, name="classifier.1")
    index = graph.dropout(index, 0.2, name="classifier.2")
    build.linear(index, "classifier.3", 1024, 1000, last=True, classes=classes)
    weights.check_all_used()
    graph.validate()
    return graph


#: The architectures by torchvision's name.
ARCHITECTURES: dict[str, Any] = {
    "mobilenet_v2": mobilenet_v2_graph,
    "mobilenet_v3_small": mobilenet_v3_small_graph,
}


def torchvision_graph(
    architecture: str,
    state: Mapping[str, np.ndarray],
    input_size: tuple[int, int] = (224, 224),
    trainable: str = "classifier",
    classes: int | None = None,
) -> Graph:
    """The graph of ``architecture`` (a key of :data:`ARCHITECTURES`) with the tensors of ``state``."""
    if architecture not in ARCHITECTURES:
        raise GraphError(f"unknown architecture {architecture!r}; known: {sorted(ARCHITECTURES)}")
    return ARCHITECTURES[architecture](state, input_size=input_size, trainable=trainable, classes=classes)
