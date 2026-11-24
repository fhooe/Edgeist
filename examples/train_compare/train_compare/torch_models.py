"""The three architectures as ``torch.nn`` modules. Importing this module imports PyTorch.

.. note::

   PyTorch was not available where this file was written. Nothing in it has been executed
   with PyTorch; ``tests/test_torch.py`` holds the tests that do so and skips them without
   it. The exporter graphs these modules are meant to produce (the same as ``arch.py``
   builds) are tested without PyTorch, from hand-written traces of the ``forward``
   functions below.

The modules are built from the same plan as the numpy graphs (``arch.mobilenet_plan``), so
the parameter names of ``module.state_dict()`` are the names of the state dictionary in
``weights.npz``::

    MobileNet (v1)       features.<k>.0.weight                 Conv2d (no bias)
                         features.<k>.1.{weight,bias,running_mean,running_var}   BatchNorm2d
    MobileNet (v2)       features.<k>.conv.<j>.0.weight and .1.* inside an inverted residual block
    MobileNet (v3)       features.<k>.block.<j>.0.weight and .1.* inside a bneck block (torchvision's
                         names), features.<k>.block.<j>.fc{1,2}.{weight,bias} of its
                         squeeze-and-excitation, pre_classifier.{weight,bias}
    RecurrentClassifier  rnn.{weight_ih_l0,weight_hh_l0,bias_ih_l0,bias_hh_l0}
    all                  classifier.{weight,bias}
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch import nn

from train_compare.arch import (
    PRE_HEAD,
    ArchConfig,
    Block,
    ConvUnit,
    SqueezeExcitation,
    check_state,
    feature_channels,
    last_conv_channels,
    mobilenet_plan,
    pre_classifier_features,
    trainable_names,
)
from nmcm_common.frontends.torch_fx import trace_fx
from nmcm_common.frontends.torch_verify import verify_against_torch
from nmcm_common.ir import Graph


_ACTIVATIONS = {"ReLU6": nn.ReLU6, "ReLU": nn.ReLU, "HardSwish": nn.Hardswish}


class ConvBNAct(nn.Sequential):
    """Conv2d without bias (index 0), BatchNorm2d (1) and, unless ``activation`` is false, the
    unit's activation (2): ReLU6 in v1 and v2, ReLU or Hardswish in v3."""

    def __init__(self, unit: ConvUnit) -> None:
        layers: list[nn.Module] = [
            nn.Conv2d(
                unit.in_channels,
                unit.out_channels,
                unit.kernel,
                stride=unit.stride,
                padding=unit.kernel // 2,
                groups=unit.groups,
                bias=False,
            ),
            nn.BatchNorm2d(unit.out_channels),
        ]
        if unit.activation:
            layers.append(_ACTIVATIONS[unit.act]())
        super().__init__(*layers)


ConvBNReLU6 = ConvBNAct  # the name of v1 and v2


class InvertedResidual(nn.Module):
    """MobileNetV2 block: 1x1 expansion (if any), 3x3 depthwise, linear 1x1 projection, optional skip."""

    def __init__(self, block: Block) -> None:
        super().__init__()
        self.conv = nn.Sequential(*[ConvBNAct(unit) for unit in block.units])
        self.residual = block.residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv(x) if self.residual else self.conv(x)


class SqueezeExcitationModule(nn.Module):
    """torchvision's ``SqueezeExcitation`` with ``scale_activation=Hardsigmoid``, as in MobileNetV3."""

    def __init__(self, se: SqueezeExcitation) -> None:
        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(se.channels, se.squeeze, 1)
        self.fc2 = nn.Conv2d(se.squeeze, se.channels, 1)
        self.activation = nn.ReLU()
        self.scale_activation = nn.Hardsigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.scale_activation(self.fc2(self.activation(self.fc1(self.avgpool(x)))))
        return scale * x


class Bneck(nn.Module):
    """MobileNetV3 block (torchvision's ``InvertedResidual`` of ``mobilenetv3``): 1x1 expansion (if
    any), depthwise convolution, squeeze-and-excitation (if any), linear 1x1 projection, optional skip."""

    def __init__(self, block: Block) -> None:
        super().__init__()
        modules: list[nn.Module] = []
        for position, unit in enumerate(block.units):
            modules.append(ConvBNAct(unit))
            if block.se is not None and position == block.se_after:
                modules.append(SqueezeExcitationModule(block.se))
        self.block = nn.Sequential(*modules)
        self.residual = block.residual

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x) if self.residual else self.block(x)


class MobileNet(nn.Module):
    """MobileNetV1, V2 or V3-Small for small images: features, global average pooling, (v3:
    Linear + Hardswish,) linear classifier (logits)."""

    def __init__(self, config: ArchConfig) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        for block in mobilenet_plan(config):
            # A block of the plan is either one Conv-BN-activation ("features.<k>") or an inverted residual.
            if block.is_plain:
                blocks.append(ConvBNAct(block.units[0]))
            else:
                blocks.append(Bneck(block) if config.variant == "v3" else InvertedResidual(block))
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.pre_classifier = nn.Linear(last_conv_channels(config), pre_classifier_features(config)) if pre_classifier_features(config) else None
        self.pre_activation = nn.Hardswish() if self.pre_classifier is not None else None
        self.classifier = nn.Linear(feature_channels(config), config.classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        if self.pre_classifier is not None:
            x = self.pre_activation(self.pre_classifier(x))
        return self.classifier(x)


class RecurrentClassifier(nn.Module):
    """``num_layers`` stacked LSTM or GRU layers over ``(batch, time, features)``, ``dense_layers``
    hidden Linear + ReLU layers and a linear classifier on the last step."""

    def __init__(self, config: ArchConfig) -> None:
        super().__init__()
        layer = nn.LSTM if config.arch == "lstm" else nn.GRU
        self.rnn = layer(config.features, config.hidden_size, num_layers=config.num_layers, batch_first=True)
        self.hidden = nn.ModuleList([nn.Linear(config.hidden_size, config.hidden_size) for _ in range(config.dense_layers)])
        self.classifier = nn.Linear(config.hidden_size, config.classes)

    def _head(self, last: torch.Tensor) -> torch.Tensor:
        for dense in self.hidden:
            last = torch.relu(dense(last))
        return self.classifier(last)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.rnn(x)[0]
        return self._head(out[:, -1, :])

    def forward_truncated(self, x: torch.Tensor, window: int) -> torch.Tensor:
        """The same output, with gradients flowing through the last ``window`` time steps only."""
        steps = x.shape[1]
        if window >= steps:
            return self.forward(x)
        with torch.no_grad():
            state = self.rnn(x[:, : steps - window, :])[1]
        out = self.rnn(x[:, steps - window :, :], state)[0]
        return self._head(out[:, -1, :])


def state_of(module: nn.Module) -> dict[str, np.ndarray]:
    """The parameters and BatchNorm statistics of a module as a state dictionary of float32 arrays."""
    return {
        name: tensor.detach().cpu().numpy().astype(np.float32)
        for name, tensor in module.state_dict().items()
        if not name.endswith("num_batches_tracked")
    }


def build_module(
    config: ArchConfig, state: dict[str, np.ndarray] | None = None, trained: Sequence[str] | None = None
) -> nn.Module:
    """The module of an architecture, in evaluation mode, with ``requires_grad`` set as the workflow trains.

    With ``state`` the module gets these weights; names and shapes must match exactly.
    Without it, the module keeps PyTorch's own initialisation. ``trained`` names the
    parameters with ``requires_grad=True`` (default: ``arch.trainable_names``); the export
    keeps all others in the model image.
    """
    module: nn.Module = RecurrentClassifier(config) if config.is_recurrent else MobileNet(config)
    if state is not None:
        tensors = {name: torch.from_numpy(value.copy()) for name, value in check_state(config, state).items()}
        # strict=False only because the state dictionary holds no BatchNorm batch counters.
        result = module.load_state_dict(tensors, strict=False)
        missing = [name for name in result.missing_keys if not name.endswith("num_batches_tracked")]
        if missing or result.unexpected_keys:
            raise ValueError(
                "the parameter names of the torch.nn module and of arch.py differ: "
                + ", ".join(sorted(missing + list(result.unexpected_keys)))
            )
    names = set(trainable_names(config) if trained is None else trained)
    for name, parameter in module.named_parameters():
        parameter.requires_grad_(name in names)
    # Evaluation mode: BatchNorm uses its running statistics, which is what the exported model computes.
    module.eval()
    return module


def torch_initial_state(config: ArchConfig) -> dict[str, np.ndarray]:
    """Initial weights from PyTorch's own initialisation of the module, seeded with ``config.seed``.

    BatchNorm layers come with the running statistics 0 and 1; the export calibrates them
    on the train split like those of the numpy initialisation (``arch.calibrate_batchnorm``).
    """
    torch.manual_seed(config.seed)
    return state_of(build_module(config))


def trace(module: nn.Module, config: ArchConfig) -> tuple[Graph, str]:
    """The exporter graph of the module (``torch.fx`` front end) and the result of its comparison with PyTorch."""
    graph = trace_fx(module, config.input_shape)
    check = verify_against_torch(module, graph)
    return graph, check.line()
