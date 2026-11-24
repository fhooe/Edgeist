"""The training recipe: what both sides do, step by step.

A recipe is a small JSON object (``recipe.json``). The export also writes it in a packed form
(``recipe.bin``) that the device program reads without a JSON parser, together with the
explicit order in which the training samples are visited. The PC training reads the same
``recipe.bin``, so both sides use the same float32 values and the same order.

Fields of the JSON object (every field has a default per architecture, see :func:`defaults`):

=========================  ==================================================================
``mode``                   which layers train: ``last_layer`` (the last layer with
                           parameters, ``RuntimeMode::LastLayerTraining``) or ``full`` (every
                           layer, ``RuntimeMode::FullTraining``)
``loss``                   ``softmax_cross_entropy``, ``mse`` or ``sigmoid_bce``; the model
                           output is always the logits of the classifier and the target the
                           one-hot vector of the label
``optimizer``              ``sgd``, ``momentum`` or ``adam``
``learning_rate``          float32
``momentum``               ``momentum`` optimizer only (default 0.9)
``beta1`` ``beta2``        ``adam`` only (defaults 0.9, 0.999, 1e-8)
``epsilon``
``micro_batch_size``       samples per optimizer step; the gradient of a step is the mean of
                           the gradients of its samples
``steps``                  number of optimizer steps
``sample_order``           ``sequential``: sample ``k mod train_count`` for the k-th training
                           sample; ``shuffled``: a new permutation of the train split per
                           pass, from ``shuffle_seed``
``shuffle_seed``           seed of ``shuffled``
``bptt_window``            recurrent models: backpropagation through the last K time steps
                           (K >= sequence length: through the whole sequence); 0 for models
                           without recurrent layers
``gradient_clip_norm``     0: off; otherwise the gradient of a step is scaled so that its
                           global L2 norm does not exceed this value
``recurrent_state_mode``   ``reset_per_call`` (every sample starts from a zero state)
``inference_data_type``    ``fp32``, or ``int8`` for a MobileNet: the model is then quantised
``training_data_type``     with scales of its own, the device evaluates with ``inference_u8``
                           and trains its classifier with ``train_sample_u8`` on the 8-bit
                           samples. Both fields have the same value
=========================  ==================================================================

Loss per sample and its reduction are those of the runtime (``doc/on_device_training.md``):
``softmax_cross_entropy`` sums over the classes, ``mse`` and ``sigmoid_bce`` average over the
outputs; the loss of a step is the mean over its samples. In PyTorch these are
``nn.CrossEntropyLoss()``, ``nn.MSELoss()`` and ``nn.BCEWithLogitsLoss()`` with their default
``reduction='mean'``.

Packed form (``recipe.bin``), little endian::

    offset  size  type   field
         0     4  char   magic "TCRC"
         4     2  u16    version (1)
         6     2  u16    header_bytes (64)
         8     1  u8     mode: 1 = full, 2 = last_layer
         9     1  u8     loss: 1 = softmax_cross_entropy, 2 = mse, 3 = sigmoid_bce
        10     1  u8     optimizer: 0 = sgd, 1 = momentum, 2 = adam
        11     1  u8     inference_data_type: 0 = int8, 1 = fp16, 2 = fp32
        12     1  u8     training_data_type
        13     1  u8     recurrent_state_mode: 0 = reset_per_call, 1 = keep_across_calls
        14     2  u16    reserved (0)
        16     4  u32    micro_batch_size
        20     4  u32    steps
        24     4  u32    bptt_window
        28     4  f32    learning_rate
        32     4  f32    momentum
        36     4  f32    beta1
        40     4  f32    beta2
        44     4  f32    epsilon
        48     4  f32    gradient_clip_norm
        52     4  u32    order_count = steps * micro_batch_size
        56     4  u32    train_count: number of training samples the order refers to
        60     4  u32    crc32 (zlib) of the bytes 0..59 followed by the order
        64     -  u32    order[order_count]: index of the training sample, in the order of use
"""

from __future__ import annotations

import json
import struct
import zlib
from dataclasses import asdict, dataclass, fields
from typing import Any

import numpy as np

from train_compare.arch import ArchConfig

FORMAT = "edgeist-train-compare-recipe"
VERSION = 1
MAGIC = b"TCRC"
HEADER = struct.Struct("<4sHHBBBBBBHIIIffffffIII")

MODES = {"full": 1, "last_layer": 2}
LOSSES = {"softmax_cross_entropy": 1, "mse": 2, "sigmoid_bce": 3}
OPTIMIZERS = {"sgd": 0, "momentum": 1, "adam": 2}
DATA_TYPES = {"int8": 0, "fp16": 1, "fp32": 2}
STATE_MODES = {"reset_per_call": 0, "keep_across_calls": 1}
SAMPLE_ORDERS = ("sequential", "shuffled")


class RecipeError(ValueError):
    """A recipe that is malformed or asks for something this workflow cannot do."""


def _f32(value: float) -> float:
    return float(np.float32(value))


@dataclass(frozen=True)
class Recipe:
    """A validated recipe. Float fields hold the float32 value both sides compute with."""

    mode: str
    loss: str = "softmax_cross_entropy"
    optimizer: str = "sgd"
    learning_rate: float = 0.05
    momentum: float = 0.9
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1.0e-8
    micro_batch_size: int = 8
    steps: int = 40
    sample_order: str = "sequential"
    shuffle_seed: int = 0
    bptt_window: int = 0
    gradient_clip_norm: float = 0.0
    recurrent_state_mode: str = "reset_per_call"
    inference_data_type: str = "fp32"
    training_data_type: str = "fp32"

    def __post_init__(self) -> None:
        for name, table in (
            ("mode", MODES),
            ("loss", LOSSES),
            ("optimizer", OPTIMIZERS),
            ("recurrent_state_mode", STATE_MODES),
            ("inference_data_type", DATA_TYPES),
            ("training_data_type", DATA_TYPES),
        ):
            if getattr(self, name) not in table:
                raise RecipeError(f"{name} must be one of {', '.join(table)}, got {getattr(self, name)!r}")
        if self.sample_order not in SAMPLE_ORDERS:
            raise RecipeError(f"sample_order must be one of {', '.join(SAMPLE_ORDERS)}, got {self.sample_order!r}")
        for name in ("micro_batch_size", "steps", "shuffle_seed", "bptt_window"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 0xFFFFFFFF:
                raise RecipeError(f"{name} must be a non-negative integer, got {value!r}")
        if self.micro_batch_size < 1 or self.steps < 1:
            raise RecipeError("micro_batch_size and steps must be at least 1")
        if self.micro_batch_size * self.steps > 1_000_000:
            raise RecipeError("steps * micro_batch_size is limited to 1000000 training samples")
        for name in ("learning_rate", "momentum", "beta1", "beta2", "epsilon", "gradient_clip_norm"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
                raise RecipeError(f"{name} must be a finite number, got {value!r}")
            object.__setattr__(self, name, _f32(value))
        if self.learning_rate <= 0.0:
            raise RecipeError("learning_rate must be positive")
        if not 0.0 <= self.momentum < 1.0 or not 0.0 <= self.beta1 < 1.0 or not 0.0 <= self.beta2 < 1.0:
            raise RecipeError("momentum, beta1 and beta2 must be in [0, 1)")
        if self.epsilon <= 0.0:
            raise RecipeError("epsilon must be positive")
        if self.gradient_clip_norm < 0.0:
            raise RecipeError("gradient_clip_norm must not be negative")
        if (self.inference_data_type, self.training_data_type) not in (("fp32", "fp32"), ("int8", "int8")):
            raise RecipeError(
                "this workflow runs a case in fp32 or in int8: inference_data_type and training_data_type "
                "must both be fp32 or both be int8"
            )
        if self.recurrent_state_mode != "reset_per_call":
            raise RecipeError(
                "recurrent_state_mode must be reset_per_call: every sample is an independent sequence on both sides"
            )

    @property
    def quantized(self) -> bool:
        """The case runs in int8 on the device (``data_type`` ``int8``)."""
        return self.inference_data_type == "int8"

    def to_dict(self) -> dict[str, Any]:
        """The recipe as a JSON object. Floats are written in the shortest form that gives the same float32."""
        document: dict[str, Any] = {"format": FORMAT, "version": VERSION}
        for key, value in asdict(self).items():
            document[key] = float(str(np.float32(value))) if isinstance(value, float) else value
        return document

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2) + "\n"


def defaults(config: ArchConfig) -> dict[str, Any]:
    """Default recipe of an architecture: plain SGD, because its update rule leaves nothing to interpretation.

    The recurrent default trains through the whole sequence and clips the gradient norm at 0.5.
    Without clipping the LSTM of the default case takes a few very large steps, and a training
    run with such steps amplifies the float rounding of its first steps by orders of magnitude
    (numpy in float32 and in float64 then disagree as much as PC and device do), so the two
    sides can no longer be compared tightly. README.md section 10 shows the measurement.
    """
    if config.is_recurrent:
        return {
            "mode": "full",
            "learning_rate": 0.3,
            "micro_batch_size": 8,
            "steps": 150,
            "bptt_window": config.seq_len,
            "gradient_clip_norm": 0.5,
        }
    # MobileNetV3-Small: its classifier reads the 256 HardSwish outputs of the pre_classifier,
    # which are larger than the pooled ReLU6 features of v1 and v2. With 0.5 the training
    # overshoots (the evaluation loss rises) and amplifies the float rounding until PC and
    # device differ beyond the tolerances; 0.05 trains steadily.
    learning_rate = 0.05 if config.variant == "v3" else 0.5
    return {"mode": "last_layer", "learning_rate": learning_rate, "micro_batch_size": 8, "steps": 64, "bptt_window": 0}


def make(config: ArchConfig, overrides: dict[str, Any] | None = None) -> Recipe:
    """The default recipe of the architecture with ``overrides`` applied, checked against the architecture."""
    values = defaults(config)
    known = {field.name for field in fields(Recipe)}
    for key, value in (overrides or {}).items():
        if key in ("format", "version"):
            continue
        if key not in known:
            raise RecipeError(f"unknown recipe field '{key}'")
        if value is not None:
            values[key] = value
    recipe = Recipe(**values)
    check_for_arch(recipe, config)
    return recipe


def check_for_arch(recipe: Recipe, config: ArchConfig) -> None:
    """Combinations of recipe and architecture that have no defined meaning on both sides."""
    if config.is_recurrent:
        if recipe.mode == "full" and recipe.bptt_window < 1:
            raise RecipeError("a recurrent model is trained with mode full only with bptt_window >= 1")
        if recipe.mode == "full" and config.num_layers > 1 and recipe.bptt_window != config.seq_len:
            raise RecipeError("a stack of recurrent layers is trained through the whole sequence: bptt_window must be seq_len")
        if recipe.quantized:
            raise RecipeError("int8 is available for mobilenet only: the runtime does not quantise LSTM and GRU layers")
    else:
        if recipe.mode != "last_layer":
            raise RecipeError(
                "mobilenet is trained with mode last_layer: the exported convolutions contain the folded "
                "BatchNorm layers, so their training has no counterpart in the PyTorch model"
            )
        if recipe.bptt_window != 0:
            raise RecipeError("bptt_window must be 0 for a model without recurrent layers")


def from_json(text: str, config: ArchConfig) -> Recipe:
    try:
        document = json.loads(text)
    except json.JSONDecodeError as error:
        raise RecipeError(f"the recipe is not valid JSON: {error}") from None
    if not isinstance(document, dict):
        raise RecipeError("the recipe must be a JSON object")
    if document.get("format", FORMAT) != FORMAT or document.get("version", VERSION) != VERSION:
        raise RecipeError(f"the recipe must have format '{FORMAT}' and version {VERSION}")
    return make(config, document)


def trained_names(recipe: Recipe, config: ArchConfig) -> list[str]:
    """State-dictionary names of the parameters this recipe trains."""
    from train_compare.arch import HEAD, trainable_names  # pylint: disable=import-outside-toplevel

    names = trainable_names(config)
    if recipe.mode == "last_layer":
        names = [name for name in names if name.startswith(HEAD + ".")]
    return names


def sample_order(recipe: Recipe, train_count: int) -> np.ndarray:
    """Index of the training sample for each of the ``steps * micro_batch_size`` training samples."""
    if train_count < 1:
        raise RecipeError("the train split is empty")
    count = recipe.steps * recipe.micro_batch_size
    if recipe.sample_order == "sequential":
        return (np.arange(count, dtype=np.int64) % train_count).astype(np.uint32)
    rng = np.random.default_rng([recipe.shuffle_seed, 0x5A3D1E])
    passes = [rng.permutation(train_count) for _ in range(-(-count // train_count))]
    return np.concatenate(passes)[:count].astype(np.uint32)


# --- packed form ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PackedRecipe:
    """Content of ``recipe.bin``: the recipe and the sample order."""

    recipe: Recipe
    train_count: int
    order: np.ndarray


def encode(recipe: Recipe, train_count: int, order: np.ndarray | None = None) -> bytes:
    """The content of ``recipe.bin``. ``order`` defaults to :func:`sample_order`."""
    order = sample_order(recipe, train_count) if order is None else np.asarray(order)
    count = recipe.steps * recipe.micro_batch_size
    if order.shape != (count,) or (count and int(order.max()) >= train_count):
        raise RecipeError("the sample order must name one existing training sample per training step and slot")
    body = np.ascontiguousarray(order, dtype="<u4").tobytes()

    def header(crc: int) -> bytes:
        return HEADER.pack(
            MAGIC,
            VERSION,
            HEADER.size,
            MODES[recipe.mode],
            LOSSES[recipe.loss],
            OPTIMIZERS[recipe.optimizer],
            DATA_TYPES[recipe.inference_data_type],
            DATA_TYPES[recipe.training_data_type],
            STATE_MODES[recipe.recurrent_state_mode],
            0,
            recipe.micro_batch_size,
            recipe.steps,
            recipe.bptt_window,
            recipe.learning_rate,
            recipe.momentum,
            recipe.beta1,
            recipe.beta2,
            recipe.epsilon,
            recipe.gradient_clip_norm,
            count,
            train_count,
            crc,
        )

    crc = zlib.crc32(body, zlib.crc32(header(0)[:-4]))
    return header(crc) + body


def _name(table: dict[str, int], code: int, what: str) -> str:
    for name, value in table.items():
        if value == code:
            return name
    raise RecipeError(f"recipe.bin: unknown {what} code {code}")


def decode(data: bytes) -> PackedRecipe:
    """Reads ``recipe.bin`` with the checks of the device program."""
    if len(data) < HEADER.size:
        raise RecipeError("recipe.bin is shorter than its header")
    (
        magic,
        version,
        header_bytes,
        mode,
        loss,
        optimizer,
        inference_type,
        training_type,
        state_mode,
        reserved,
        micro_batch_size,
        steps,
        bptt_window,
        learning_rate,
        momentum,
        beta1,
        beta2,
        epsilon,
        gradient_clip_norm,
        order_count,
        train_count,
        crc,
    ) = HEADER.unpack_from(data)
    if magic != MAGIC or version != VERSION or header_bytes != HEADER.size or reserved != 0:
        raise RecipeError("not a recipe file of version 1 (magic, version or header size differ)")
    if len(data) != HEADER.size + 4 * order_count or order_count != steps * micro_batch_size:
        raise RecipeError("recipe.bin: the file size does not match steps * micro_batch_size")
    if zlib.crc32(data[HEADER.size :], zlib.crc32(data[: HEADER.size - 4])) != crc:
        raise RecipeError("recipe.bin: the checksum is wrong")
    order = np.frombuffer(data, dtype="<u4", offset=HEADER.size).astype(np.uint32)
    if order.size and int(order.max()) >= train_count:
        raise RecipeError("recipe.bin: the sample order names a training sample that does not exist")
    recipe = Recipe(
        mode=_name(MODES, mode, "mode"),
        loss=_name(LOSSES, loss, "loss"),
        optimizer=_name(OPTIMIZERS, optimizer, "optimizer"),
        learning_rate=learning_rate,
        momentum=momentum,
        beta1=beta1,
        beta2=beta2,
        epsilon=epsilon,
        micro_batch_size=micro_batch_size,
        steps=steps,
        bptt_window=bptt_window,
        gradient_clip_norm=gradient_clip_norm,
        recurrent_state_mode=_name(STATE_MODES, state_mode, "recurrent state mode"),
        inference_data_type=_name(DATA_TYPES, inference_type, "data type"),
        training_data_type=_name(DATA_TYPES, training_type, "data type"),
    )
    return PackedRecipe(recipe, train_count, order)


def load_packed(path: str) -> PackedRecipe:
    with open(path, "rb") as handle:
        return decode(handle.read())
