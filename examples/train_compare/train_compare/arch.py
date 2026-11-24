"""The three architectures as plain data, their seeded initial weights and their exporter graphs.

Nothing here needs PyTorch. An architecture is described once, by :func:`mobilenet_plan` (a
list of convolution units and residual blocks) or by the few numbers of a recurrent
classifier. Three things are derived from that description:

- :func:`init_state`: the initial weights as a *state dictionary*, a mapping from the
  parameter names of the PyTorch modules in ``torch_models.py`` to float32 arrays. Stored as
  ``weights.npz`` it is what both backends start from.
- :func:`build_graph`: the model as an exporter graph (``nmcm_common.ir.Graph``), which the
  numpy backend exports and executes.
- ``torch_models.py`` builds the ``torch.nn`` modules from the same plan, with the same
  parameter names.

MobileNet (``variant`` ``v1``, ``v2`` or ``v3``), for an input of ``channels`` x ``input_size`` x
``input_size``::

    v1   stem 3x3 s2 -> [depthwise 3x3, pointwise 1x1] x 5 -> global average pool -> Linear
    v2   stem 3x3 s2 -> inverted residual x 5 (two of them with an Add) -> 1x1 -> pool -> Linear
    v3   MobileNetV3-Small: stem 3x3 s2 (HardSwish) -> the 11 bneck blocks of MobileNetV3-Small
         (expansion 1x1, depthwise 3x3 or 5x5, squeeze-and-excitation in 9 of them, linear
         projection, an Add where the shape stays) -> 1x1 (HardSwish) -> pool ->
         Linear + HardSwish (``pre_classifier``) -> Linear

Every convolution is followed by BatchNorm2d and, except for the linear projections, by an
activation: ReLU6 in v1 and v2, ReLU or HardSwish in v3 as in MobileNetV3-Small. A
squeeze-and-excitation block (v3) pools its input, applies a 1x1 convolution with bias + ReLU
and a 1x1 convolution with bias + HardSigmoid and multiplies its input channel by channel with
the result (a ``Mul`` layer). Every channel count is scaled with ``width``; at width 1.0 the
channels of v3 are those of torchvision's ``mobilenet_v3_small`` (whose classifier has a
Dropout in front of the last Linear, which this plan leaves out). Only the ``classifier`` is
trainable; the export folds the BatchNorm layers and fuses the activations.

LSTM and GRU: ``num_layers`` stacked recurrent layers (one by default) over a sequence of
``seq_len`` steps with ``features`` values each, then ``dense_layers`` hidden ``Linear`` + ReLU
layers (none by default) and a ``classifier`` (Linear) on the hidden state of the last step.
Everything is trainable. A stack is exported as one recurrent layer per level, all but the last
returning the whole sequence, so a deeper model can be split over more nodes of a cluster.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np

import train_compare  # noqa: F401  (puts the exporter on sys.path)
from nmcm_common.executor import evaluate_node
from nmcm_common.ir import MODEL_INPUT, Graph

ARCHS = ("mobilenet", "lstm", "gru")
MOBILENET_VARIANTS = ("v1", "v2", "v3")
RECURRENT_GATES = {"lstm": 4, "gru": 3}

#: Name of the last layer in every architecture.
HEAD = "classifier"
#: Name of the recurrent layer of ``lstm`` and ``gru``.
RNN = "rnn"
#: Name of the hidden Linear layers of ``lstm`` and ``gru`` (``hidden.<j>``).
DENSE = "hidden"
#: Name of the frozen Linear + HardSwish in front of the classifier of MobileNetV3.
PRE_HEAD = "pre_classifier"


class ArchError(ValueError):
    """An architecture description that cannot be built."""


@dataclass(frozen=True)
class ArchConfig:
    """All numbers that define a model. Fields of the other architecture family are ignored."""

    arch: str
    #: Seed of the initial weights.
    seed: int = 0
    #: Number of classes (outputs of the classifier).
    classes: int = 10
    # --- mobilenet ---------------------------------------------------------------------
    variant: str = "v1"
    #: Width multiplier applied to every channel count of the plan.
    width: float = 0.25
    #: Height and width of the input image.
    input_size: int = 32
    #: Channels of the input image.
    channels: int = 3
    # --- lstm, gru -----------------------------------------------------------------------
    hidden_size: int = 16
    #: Time steps of one sample.
    seq_len: int = 16
    #: Values per time step.
    features: int = 4
    #: Stacked recurrent layers.
    num_layers: int = 1
    #: Hidden Linear + ReLU layers between the last recurrent layer and the classifier.
    dense_layers: int = 0

    def __post_init__(self) -> None:
        if self.arch not in ARCHS:
            raise ArchError(f"unknown architecture '{self.arch}', expected one of {', '.join(ARCHS)}")
        if self.classes < 2 or self.classes > 255:
            raise ArchError("classes must be between 2 and 255 (labels are stored in one byte)")
        if self.is_recurrent:
            if min(self.hidden_size, self.seq_len, self.features) < 1:
                raise ArchError("hidden_size, seq_len and features must be positive")
            if max(self.hidden_size, self.features) > 65535:
                raise ArchError("hidden_size and features are 16-bit fields of the model format")
            if not 1 <= self.num_layers <= 8 or not 0 <= self.dense_layers <= 8:
                raise ArchError("num_layers must be 1 to 8 and dense_layers 0 to 8")
        else:
            if self.variant not in MOBILENET_VARIANTS:
                raise ArchError(f"unknown MobileNet variant '{self.variant}', expected one of {', '.join(MOBILENET_VARIANTS)}")
            if not 0.0 < self.width <= 4.0:
                raise ArchError("width must be in (0, 4]")
            if self.input_size < 8 or self.input_size % 8 != 0:
                raise ArchError("input_size must be a multiple of 8 (the network halves the image three times)")
            if self.variant == "v3" and self.input_size < 32:
                raise ArchError("input_size must be at least 32 for v3 (MobileNetV3-Small halves the image five times)")
            if self.channels < 1:
                raise ArchError("channels must be positive")

    @property
    def is_recurrent(self) -> bool:
        return self.arch in RECURRENT_GATES

    @property
    def input_shape(self) -> tuple[int, ...]:
        """Shape of one sample without the batch dimension: (C, H, W) or (T, I)."""
        if self.is_recurrent:
            return (self.seq_len, self.features)
        return (self.channels, self.input_size, self.input_size)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(values: dict[str, Any]) -> "ArchConfig":
        return ArchConfig(**values)


def default_config(arch: str, **overrides: Any) -> ArchConfig:
    """The default model of an architecture, small enough for the NUCLEO-H563ZI."""
    defaults: dict[str, Any] = {"classes": 4} if arch in RECURRENT_GATES else {"classes": 10}
    defaults.update({key: value for key, value in overrides.items() if value is not None})
    return ArchConfig(arch, **defaults)


# --- MobileNet plan ----------------------------------------------------------------------------


@dataclass(frozen=True)
class ConvUnit:
    """Conv2d (no bias) + BatchNorm2d + optional activation (``act``: ReLU6, ReLU or HardSwish).

    ``name`` is the path of the ``torch.nn.Sequential`` that holds the three modules: the
    convolution is ``<name>.0``, the BatchNorm ``<name>.1``.
    """

    name: str
    in_channels: int
    out_channels: int
    kernel: int
    stride: int
    groups: int
    activation: bool
    act: str = "ReLU6"


@dataclass(frozen=True)
class SqueezeExcitation:
    """MobileNetV3's squeeze-and-excitation (torchvision's ``SqueezeExcitation``): average pool,
    ``fc1`` (1x1 Conv2d with bias, ``channels`` -> ``squeeze``) + ReLU, ``fc2`` (1x1 Conv2d with
    bias, back to ``channels``) + HardSigmoid, and the block tensor times that scale. ``name`` is
    the path of the module: ``<name>.fc1`` and ``<name>.fc2``."""

    name: str
    channels: int
    squeeze: int


@dataclass(frozen=True)
class Block:
    """A chain of units; ``residual`` adds the block input to the output of the last unit.

    ``se`` (v3) is a squeeze-and-excitation applied to the output of unit ``se_after`` (the
    depthwise convolution).
    """

    units: tuple[ConvUnit, ...]
    residual: bool = False
    se: SqueezeExcitation | None = None
    se_after: int = -1

    @property
    def is_plain(self) -> bool:
        """True for a single unit that is ``features.<k>`` itself, false for an inverted residual block."""
        return len(self.units) == 1 and ".conv." not in self.units[0].name and ".block." not in self.units[0].name


def scaled_channels(base: int, width: float) -> int:
    """Channel count of the plan for a width multiplier; never fewer than 4."""
    return max(4, int(round(base * width)))


#: v1: (output channels at width 1.0, stride) of every depthwise-separable block; stem: 32 channels.
_V1_BLOCKS = ((64, 1), (128, 2), (128, 1), (256, 2), (256, 1))
#: v2: (expansion, output channels at width 1.0, stride); stem: 32 channels, last 1x1: 256.
_V2_BLOCKS = ((1, 32, 1), (4, 48, 2), (4, 48, 1), (4, 64, 2), (4, 64, 1))


#: v3 = MobileNetV3-Small: (kernel, expanded channels, output channels, squeeze-and-excitation,
#: activation, stride) of every bneck block at width 1.0 (torchvision's ``_mobilenet_v3_conf``);
#: stem 16 channels, last 1x1: 576, pre_classifier: 1024.
_V3_SMALL_BLOCKS = (
    (3, 16, 16, True, "ReLU", 2),
    (3, 72, 24, False, "ReLU", 2),
    (3, 88, 24, False, "ReLU", 1),
    (5, 96, 40, True, "HardSwish", 2),
    (5, 240, 40, True, "HardSwish", 1),
    (5, 240, 40, True, "HardSwish", 1),
    (5, 120, 48, True, "HardSwish", 1),
    (5, 144, 48, True, "HardSwish", 1),
    (5, 288, 96, True, "HardSwish", 2),
    (5, 576, 96, True, "HardSwish", 1),
    (5, 576, 96, True, "HardSwish", 1),
)


def make_divisible(value: float, divisor: int = 8) -> int:
    """torchvision's ``_make_divisible``: the nearest multiple of ``divisor``, at least ``divisor``
    and not more than 10 % below ``value``."""
    rounded = max(divisor, int(value + divisor / 2) // divisor * divisor)
    return rounded + divisor if rounded < 0.9 * value else rounded


def _mobilenet_v3_small(config: ArchConfig) -> list[Block]:
    width = config.width
    stem = scaled_channels(16, width)
    blocks = [Block((ConvUnit("features.0", config.channels, stem, 3, 2, 1, True, "HardSwish"),))]
    channels = stem
    for kernel, expanded_base, out_base, use_se, act, stride in _V3_SMALL_BLOCKS:
        expanded = scaled_channels(expanded_base, width)
        out = scaled_channels(out_base, width)
        prefix = f"features.{len(blocks)}.block"
        units: list[ConvUnit] = []
        if expanded != channels:
            units.append(ConvUnit(f"{prefix}.0", channels, expanded, 1, 1, 1, True, act))
        units.append(ConvUnit(f"{prefix}.{len(units)}", expanded, expanded, kernel, stride, expanded, True, act))
        se = None
        if use_se:
            # torchvision: _make_divisible(expanded // 4, 8) at width 1.0, scaled like every channel count
            se = SqueezeExcitation(f"{prefix}.{len(units)}", expanded, scaled_channels(make_divisible(expanded_base // 4), width))
        position = len(units) + (1 if se else 0)
        se_after = len(units) - 1 if se else -1
        units.append(ConvUnit(f"{prefix}.{position}", expanded, out, 1, 1, 1, False))
        blocks.append(Block(tuple(units), residual=stride == 1 and channels == out, se=se, se_after=se_after))
        channels = out
    last = scaled_channels(576, width)
    blocks.append(Block((ConvUnit(f"features.{len(blocks)}", channels, last, 1, 1, 1, True, "HardSwish"),)))
    return blocks


def pre_classifier_features(config: ArchConfig) -> int:
    """Outputs of the ``pre_classifier`` of v3 (1024 at width 1.0); 0 for the other variants."""
    return scaled_channels(1024, config.width) if not config.is_recurrent and config.variant == "v3" else 0


def mobilenet_plan(config: ArchConfig) -> list[Block]:
    """The feature extractor of a MobileNet as a list of blocks (``features.<k>`` in PyTorch)."""
    if config.variant == "v3":
        return _mobilenet_v3_small(config)
    width = config.width
    stem = scaled_channels(32, width)
    blocks = [Block((ConvUnit("features.0", config.channels, stem, 3, 2, 1, True),))]
    channels = stem
    if config.variant == "v1":
        for base, stride in _V1_BLOCKS:
            out = scaled_channels(base, width)
            index = len(blocks)
            blocks.append(Block((ConvUnit(f"features.{index}", channels, channels, 3, stride, channels, True),)))
            blocks.append(Block((ConvUnit(f"features.{index + 1}", channels, out, 1, 1, 1, True),)))
            channels = out
        return blocks
    for expansion, base, stride in _V2_BLOCKS:
        out = scaled_channels(base, width)
        hidden = channels * expansion
        prefix = f"features.{len(blocks)}.conv"
        units = []
        if expansion != 1:
            units.append(ConvUnit(f"{prefix}.{len(units)}", channels, hidden, 1, 1, 1, True))
        units.append(ConvUnit(f"{prefix}.{len(units)}", hidden, hidden, 3, stride, hidden, True))
        units.append(ConvUnit(f"{prefix}.{len(units)}", hidden, out, 1, 1, 1, False))
        blocks.append(Block(tuple(units), residual=stride == 1 and channels == out))
        channels = out
    last = scaled_channels(256, width)
    blocks.append(Block((ConvUnit(f"features.{len(blocks)}", channels, last, 1, 1, 1, True),)))
    return blocks


def last_conv_channels(config: ArchConfig) -> int:
    """Channels of the last feature map of a MobileNet."""
    return mobilenet_plan(config)[-1].units[-1].out_channels


def feature_channels(config: ArchConfig) -> int:
    """Inputs of the classifier: channels of the last feature map (v3: outputs of the
    ``pre_classifier``), or the hidden size."""
    if config.is_recurrent:
        return config.hidden_size
    return pre_classifier_features(config) or last_conv_channels(config)


# --- parameters -----------------------------------------------------------------------------------


def state_shapes(config: ArchConfig) -> dict[str, tuple[int, ...]]:
    """Names and shapes of all parameters and BatchNorm statistics, in the order of the PyTorch state dict."""
    shapes: dict[str, tuple[int, ...]] = {}
    if config.is_recurrent:
        rows = RECURRENT_GATES[config.arch] * config.hidden_size
        for layer in range(config.num_layers):
            inputs = config.features if layer == 0 else config.hidden_size
            shapes[f"{RNN}.weight_ih_l{layer}"] = (rows, inputs)
            shapes[f"{RNN}.weight_hh_l{layer}"] = (rows, config.hidden_size)
            shapes[f"{RNN}.bias_ih_l{layer}"] = (rows,)
            shapes[f"{RNN}.bias_hh_l{layer}"] = (rows,)
        for index in range(config.dense_layers):
            shapes[f"{DENSE}.{index}.weight"] = (config.hidden_size, config.hidden_size)
            shapes[f"{DENSE}.{index}.bias"] = (config.hidden_size,)
    else:
        for block in mobilenet_plan(config):
            for position, unit in enumerate(block.units):
                shapes[f"{unit.name}.0.weight"] = (
                    unit.out_channels,
                    unit.in_channels // unit.groups,
                    unit.kernel,
                    unit.kernel,
                )
                for name in ("weight", "bias", "running_mean", "running_var"):
                    shapes[f"{unit.name}.1.{name}"] = (unit.out_channels,)
                if block.se is not None and position == block.se_after:
                    se = block.se
                    shapes[f"{se.name}.fc1.weight"] = (se.squeeze, se.channels, 1, 1)
                    shapes[f"{se.name}.fc1.bias"] = (se.squeeze,)
                    shapes[f"{se.name}.fc2.weight"] = (se.channels, se.squeeze, 1, 1)
                    shapes[f"{se.name}.fc2.bias"] = (se.channels,)
        if pre_classifier_features(config):
            shapes[f"{PRE_HEAD}.weight"] = (pre_classifier_features(config), last_conv_channels(config))
            shapes[f"{PRE_HEAD}.bias"] = (pre_classifier_features(config),)
    shapes[f"{HEAD}.weight"] = (config.classes, feature_channels(config))
    shapes[f"{HEAD}.bias"] = (config.classes,)
    return shapes


def trainable_names(config: ArchConfig) -> list[str]:
    """Parameters that are trained (``requires_grad`` in PyTorch): the classifier, plus the recurrent and hidden layers."""
    names = [name for name in state_shapes(config) if name.startswith(HEAD + ".")]
    if config.is_recurrent:
        names = [name for name in state_shapes(config) if name.startswith((RNN + ".", DENSE + "."))] + names
    return names


def init_state(config: ArchConfig) -> dict[str, np.ndarray]:
    """Seeded initial weights (float32), one draw per parameter in the order of :func:`state_shapes`.

    - convolutions: normal, standard deviation ``sqrt(2 / fan_in)``, the 1x1 convolutions of a
      squeeze-and-excitation as well; their biases normal with 0.1;
    - BatchNorm: gamma uniform in [0.8, 1.2], beta and running mean normal with 0.1, running
      variance uniform in [0.5, 1.5], so that folding them into the convolution is not trivial;
    - recurrent layer, pre_classifier and classifier: uniform in ``+-1 / sqrt(hidden_size)`` and
      ``+-1 / sqrt(in_features)``, the ranges PyTorch uses.
    """
    rng = np.random.default_rng(config.seed)
    state: dict[str, np.ndarray] = {}
    for name, shape in state_shapes(config).items():
        if name.startswith((RNN + ".", DENSE + ".")):
            bound = 1.0 / np.sqrt(config.hidden_size)
            values = rng.uniform(-bound, bound, shape)
        elif name.startswith(HEAD + "."):
            bound = 1.0 / np.sqrt(feature_channels(config))
            values = rng.uniform(-bound, bound, shape)
        elif name.startswith(PRE_HEAD + "."):
            bound = 1.0 / np.sqrt(last_conv_channels(config))
            values = rng.uniform(-bound, bound, shape)
        elif name.endswith((".fc1.weight", ".fc2.weight")):
            values = rng.standard_normal(shape) * np.sqrt(2.0 / shape[1])
        elif name.endswith((".fc1.bias", ".fc2.bias")):
            values = 0.1 * rng.standard_normal(shape)
        elif name.endswith(".0.weight"):
            values = rng.standard_normal(shape) * np.sqrt(2.0 / (shape[1] * shape[2] * shape[3]))
        elif name.endswith(".1.weight"):
            values = rng.uniform(0.8, 1.2, shape)
        elif name.endswith(".1.running_var"):
            values = rng.uniform(0.5, 1.5, shape)
        else:  # BatchNorm beta and running mean
            values = 0.1 * rng.standard_normal(shape)
        state[name] = values.astype(np.float32)
    return state


def calibrate_batchnorm(config: ArchConfig, state: dict[str, np.ndarray], inputs: np.ndarray) -> dict[str, np.ndarray]:
    """Sets the running statistics of every BatchNorm to the statistics of its input on ``inputs``.

    This is what the layers would hold after seeing ``inputs`` in PyTorch's training mode
    (with the population variance). A randomly initialised network whose BatchNorm statistics
    fit the data keeps its activations in a useful range from the first to the last layer,
    which makes it a usable frozen feature extractor without any pre-training. ``inputs`` has
    the shape ``(samples,) + config.input_shape``. Returns a new state dictionary; models
    without BatchNorm are returned unchanged.
    """
    calibrated = {name: np.array(value, dtype=np.float32) for name, value in check_state(config, state).items()}
    if config.is_recurrent:
        return calibrated
    graph = build_graph(config, calibrated)
    batch = np.asarray(inputs, dtype=np.float64)
    outputs: list[np.ndarray] = []
    for node in graph.nodes:
        sources = [batch if source == MODEL_INPUT else outputs[source] for source in node.inputs]
        if node.kind == "BatchNorm2d":
            mean = sources[0].mean(axis=(0, 2, 3))
            variance = np.maximum(sources[0].var(axis=(0, 2, 3)), 1.0e-6)
            for key, values in (("running_mean", mean), ("running_var", variance)):
                calibrated[f"{node.name}.{key}"] = values.astype(np.float32)
                node.params[key].data = values.astype(np.float32)
        outputs.append(evaluate_node(node, sources, np.float64))
    return calibrated


def check_state(config: ArchConfig, state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Returns ``state`` as float32 arrays after checking names and shapes against the architecture."""
    shapes = state_shapes(config)
    missing = [name for name in shapes if name not in state]
    unknown = [name for name in state if name not in shapes]
    if missing or unknown:
        raise ArchError(
            "the weights do not belong to this architecture: "
            + "; ".join(
                part
                for part in (
                    "missing " + ", ".join(missing) if missing else "",
                    "unknown " + ", ".join(unknown) if unknown else "",
                )
                if part
            )
        )
    checked = {}
    for name, shape in shapes.items():
        array = np.asarray(state[name])
        if tuple(array.shape) != shape:
            raise ArchError(f"'{name}' has shape {tuple(array.shape)}, the architecture expects {shape}")
        if not np.all(np.isfinite(array)):
            raise ArchError(f"'{name}' contains NaN or infinite values")
        checked[name] = np.ascontiguousarray(array, dtype=np.float32)
    return checked


def save_state(path: str, state: dict[str, np.ndarray]) -> None:
    """Writes a state dictionary as ``.npz`` (one float32 array per name)."""
    with open(path, "wb") as handle:
        np.savez(handle, **{name: np.asarray(value, dtype=np.float32) for name, value in state.items()})


def load_state(path: str) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {name: np.array(data[name], dtype=np.float32) for name in data.files}


# --- exporter graph -------------------------------------------------------------------------------


def build_graph(
    config: ArchConfig, state: dict[str, np.ndarray], with_head: bool = True, trained: Sequence[str] | None = None
) -> Graph:
    """The model as an exporter graph, layer for layer what the PyTorch module computes.

    Node names are the PyTorch module paths (``features.3.0``, ``rnn``, ``classifier``).
    ``with_head=False`` leaves the classifier out: the graph then ends with the features it reads.

    ``trained`` names the parameters that are trained (default: :func:`trainable_names`).
    All others are marked as not trainable, which lets the export keep them in the model
    image: the convolutions of a MobileNet always, the recurrent layer when a recipe
    trains the classifier alone.
    """
    state = check_state(config, state)
    trained = trainable_names(config) if trained is None else list(trained)
    unknown = [name for name in trained if name not in trainable_names(config)]
    if unknown:
        raise ArchError(f"{', '.join(unknown)} cannot be trained: the trainable parameters are {', '.join(trainable_names(config))}")
    graph = Graph(config.input_shape)
    if config.is_recurrent:
        names = [f"{RNN}.{name}_l{layer}" for layer in range(config.num_layers) for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")]
        in_training = [name in trained for name in names]
        if any(in_training) != all(in_training):
            raise ArchError("the tensors of the recurrent layers are trained together or not at all")
        index = graph.recurrent(
            config.arch.upper(), MODEL_INPUT, [state[name] for name in names], config.hidden_size, trainable=all(in_training), name=RNN
        )
        for dense in range(config.dense_layers):
            weight, bias = f"{DENSE}.{dense}.weight", f"{DENSE}.{dense}.bias"
            index = graph.linear(index, state[weight], state[bias], trainable=weight in trained and bias in trained, name=f"{DENSE}.{dense}")
            index = graph.activation("ReLU", index, name=f"{DENSE}.{dense}.relu")
    else:
        index = MODEL_INPUT
        for block in mobilenet_plan(config):
            block_input = index
            for position, unit in enumerate(block.units):
                index = graph.conv2d(
                    index,
                    state[f"{unit.name}.0.weight"],
                    None,
                    stride=unit.stride,
                    padding=unit.kernel // 2,
                    groups=unit.groups,
                    trainable=False,
                    name=f"{unit.name}.0",
                )
                index = graph.batch_norm(
                    index,
                    state[f"{unit.name}.1.weight"],
                    state[f"{unit.name}.1.bias"],
                    state[f"{unit.name}.1.running_mean"],
                    state[f"{unit.name}.1.running_var"],
                    trainable=False,
                    name=f"{unit.name}.1",
                )
                if unit.activation:
                    index = graph.activation(unit.act, index, name=f"{unit.name}.2")
                if block.se is not None and position == block.se_after:
                    index = _squeeze_excitation(graph, index, state, block.se)
            if block.residual:
                index = graph.add(block_input, index)
        index = graph.adaptive_avg_pool2d(index, 1, name="pool")
        index = graph.flatten(index)
        if pre_classifier_features(config):
            index = graph.linear(index, state[f"{PRE_HEAD}.weight"], state[f"{PRE_HEAD}.bias"], trainable=False, name=PRE_HEAD)
            index = graph.activation("HardSwish", index, name=f"{PRE_HEAD}.act")
    if with_head:
        if f"{HEAD}.weight" not in trained or f"{HEAD}.bias" not in trained:
            raise ArchError("the classifier is trained by every recipe")
        graph.linear(index, state[f"{HEAD}.weight"], state[f"{HEAD}.bias"], name=HEAD)
    graph.validate()
    return graph


def _squeeze_excitation(graph: Graph, source: int, state: dict[str, np.ndarray], se: SqueezeExcitation) -> int:
    """torchvision's SqueezeExcitation: ``source * hardsigmoid(fc2(relu(fc1(avgpool(source)))))``."""
    index = graph.adaptive_avg_pool2d(source, 1, name=f"{se.name}.avgpool")
    index = graph.conv2d(index, state[f"{se.name}.fc1.weight"], state[f"{se.name}.fc1.bias"], trainable=False, name=f"{se.name}.fc1")
    index = graph.activation("ReLU", index, name=f"{se.name}.activation")
    index = graph.conv2d(index, state[f"{se.name}.fc2.weight"], state[f"{se.name}.fc2.bias"], trainable=False, name=f"{se.name}.fc2")
    index = graph.activation("HardSigmoid", index, name=f"{se.name}.scale_activation")
    return graph.mul(source, index, name=f"{se.name}.mul")


def describe(config: ArchConfig) -> str:
    """One line for logs and the manifest."""
    if config.is_recurrent:
        stack = f" x{config.num_layers}" if config.num_layers > 1 else ""
        dense = f", {config.dense_layers}x Linear({config.hidden_size} -> {config.hidden_size}) + ReLU" if config.dense_layers else ""
        return (
            f"{config.arch.upper()}({config.features} -> {config.hidden_size}){stack} over {config.seq_len} steps{dense}, "
            f"Linear({config.hidden_size} -> {config.classes}) on the last step"
        )
    name = "MobileNetV3-Small" if config.variant == "v3" else f"MobileNet{config.variant.upper()}"
    head = f"Linear({last_conv_channels(config)} -> {pre_classifier_features(config)}) + HardSwish, " if pre_classifier_features(config) else ""
    return (
        f"{name} width {config.width:g}, input {config.channels}x{config.input_size}x"
        f"{config.input_size}, {head}Linear({feature_channels(config)} -> {config.classes})"
    )


def parameter_count(config: ArchConfig) -> int:
    """Number of learnable values (BatchNorm statistics not counted)."""
    return int(
        sum(
            int(np.prod(shape))
            for name, shape in state_shapes(config).items()
            if not name.endswith(("running_mean", "running_var"))
        )
    )
