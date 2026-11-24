"""Reads NMCF images back: field values, parameter blocks, and the model as a graph.

:func:`read_model` applies the rules of ``doc/file_format.md`` and mirrors the
checks of ``ModelView::validate`` in ``runtime/src/model_format.cpp`` for both
layouts, including what layout 2 is lenient about (section 10 of the
document). It is used by the checker, for the JSON description of an exported
model and by the tests (write, read, compare).

:func:`to_graph` rebuilds the exporter's graph from a decoded model. The graph
is narrower than the format: in the graph int8 weights and weight scales
belong together and exist only on ``Conv2d`` and ``Linear`` layers. A valid
image that uses more (a weight scale on a BatchNorm or recurrent layer or on
float weights, int8 parameters without scales that the runtime quantises with
its own configuration) is decoded by :func:`read_model` and refused by
:func:`to_graph` with an :class:`UnrepresentableError`. A ``Mul`` whose second
input holds one value per channel gets that input with the shape it has in
the image; the graph accepts it when it is ``(C,)``, ``(C, 1)`` or
``(C, 1, 1)`` for a first input of ``C`` channels.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from nmcm_common.ir.graph import Graph, GraphError, Param, shape_elements
from nmcm_common.ir.ops import (
    ENCODING_BYTES,
    ID_ACTIVATIONS,
    ID_ENCODINGS,
    ID_KINDS,
    MODEL_INPUT,
    RECURRENT_GATES,
    RUNTIME_BATCHNORM_EPS,
    RUNTIME_ENCODINGS,
)
from nmcm_common.nmcf.layout import (
    BINARY_HEADER_KINDS,
    IN_LAYER_OFFSETS,
    MAGIC,
    MAX_LAYERS,
    MODEL_FLAG_PARTITION_IMAGE,
    MODEL_FLAGS_KNOWN,
    PARTITION_DESCRIPTOR,
    WEIGHT_KINDS,
    FormatError,
    has_field,
    kinds_in_layout,
    layer_header_fields,
    layer_input_count,
    layer_prefix_fields,
    layout_from_version,
    model_header_fields,
    per_channel_scale_count,
    struct_size,
    unpack_fields,
)

_DTYPES = {"float32": "<f4", "float16": "<f2", "int8": "i1"}

#: Kinds whose ``dimensionInputX`` and ``dimensionOutputX`` must be equal.
_SAME_SIZE_KINDS = (
    "Flatten",
    "Softmax",
    "ReLU",
    "ReLU6",
    "Sigmoid",
    "Tanh",
    "HardSigmoid",
    "HardSwish",
    "BatchNorm1d",
    "BatchNorm2d",
    "Dropout",
)


class UnrepresentableError(FormatError):
    """A valid model image uses something the exporter's graph has no representation for."""


@dataclass
class DecodedLayer:
    """One layer blob of a model image."""

    index: int
    kind: str
    offset: int
    size: int
    header_size: int
    #: Header fields in file order.
    fields: "OrderedDict[str, Any]"
    #: The predecessor table as it is stored.
    predecessors: list[int]
    #: The layers this layer reads, one per input: ``MODEL_INPUT`` for layer 0, otherwise the table
    #: entry, or the previous layer where the table is omitted (``LayerInfo::predecessors`` in C++).
    sources: list[int] = field(default_factory=list)
    weights_trainable: np.ndarray | None = None
    weights_frozen: np.ndarray | None = None
    bias_trainable: np.ndarray | None = None
    bias_frozen: np.ndarray | None = None
    weight_scales: np.ndarray | None = None
    #: ``False`` for a layer of a partition image whose parameter blocks the image does not hold
    #: (another node holds them); its header is complete, its blocks are ``None``.
    present: bool = True

    def weights(self) -> np.ndarray | None:
        """The weights block, wherever it is stored."""
        return _single_block(self.weights_trainable, self.weights_frozen, f"layer {self.index}: weights")

    def bias(self) -> np.ndarray | None:
        """The bias block, wherever it is stored."""
        return _single_block(self.bias_trainable, self.bias_frozen, f"layer {self.index}: bias")


@dataclass
class DecodedModel:
    """A parsed model image."""

    layout: int
    version: str
    header: "OrderedDict[str, Any]"
    layer_offsets: list[int]
    layers: list[DecodedLayer] = field(default_factory=list)
    model_bytes: int = 0
    trainable_bytes: int = 0
    #: The partition descriptor of a partition image (``doc/file_format.md`` section 3.3), field by
    #: field; ``None`` for a complete image.
    partition: "OrderedDict[str, Any] | None" = None

    @property
    def complete_trainable_bytes(self) -> int:
        """Size of the complete trainable image (the one given, for a complete image)."""
        return self.partition["completeTrainableBytes"] if self.partition is not None else self.trainable_bytes

    @property
    def trainable_offset(self) -> int:
        """Where the trainable image of this image lies in the complete one: 0 for a complete image."""
        return self.partition["trainableOffset"] if self.partition is not None else 0

    def holds_parameters(self, index: int) -> bool:
        """True when the image holds the parameter blocks of layer ``index`` (always for a complete image)."""
        return self.partition is None or self.partition["firstLayer"] <= index < self.partition["lastLayer"]


def _single_block(trainable: np.ndarray | None, frozen: np.ndarray | None, what: str) -> np.ndarray | None:
    if trainable is not None and frozen is not None:
        raise FormatError(f"{what} are split into a trainable and a frozen part (masks are not supported)")
    return trainable if trainable is not None else frozen


def _block(data: bytes, offset: int, count: int, encoding: str, what: str, minimum: int = 0) -> np.ndarray:
    """``count`` values at ``offset`` of ``data``; ``minimum`` is the first offset the block may start at."""
    size = count * ENCODING_BYTES[encoding]
    if offset < 0 or offset + size > len(data):
        raise FormatError(
            f"{what}: block of {size} bytes at offset {offset} is outside its storage ({len(data)} bytes)"
        )
    if offset < minimum:
        raise FormatError(
            f"{what}: block at offset {offset} overlaps the layer header and predecessor table ({minimum} bytes)"
        )
    return np.frombuffer(data, dtype=_DTYPES[encoding], count=count, offset=offset).copy()


def _expected_counts(kind: str, values: dict[str, Any]) -> tuple[int, int]:
    """Number of weight and bias elements a header implies."""
    if kind == "Linear":
        return values["dimensionInputX"] * values["dimensionOutputX"], values["dimensionOutputX"]
    if kind == "Conv2d":
        groups = max(int(values["groups"]), 1)
        if values["channelsIn"] % groups or values["channelsOut"] % groups:
            raise FormatError("conv groups do not divide the channel counts")
        per_group = values["channelsIn"] // groups
        kernel = values["kernelSize"]
        return values["channelsOut"] * per_group * kernel[0] * kernel[1], values["channelsOut"]
    if kind == "BatchNorm1d":
        return 2 * values["dimensionOutputX"], 2 * values["dimensionOutputX"]
    if kind == "BatchNorm2d":
        return 2 * values["channelsOut"], 2 * values["channelsOut"]
    gates = RECURRENT_GATES[kind]
    hidden, inputs = values["hiddenSize"], values["inputSize"]
    return gates * hidden * (inputs + hidden), 2 * gates * hidden


def _elements(kind: str, values: dict[str, Any], output: bool) -> int:
    """Number of input or output elements of a layer, as the runtime derives them from the header."""
    side = "Output" if output else "Input"
    if kind in ("Conv2d", "MaxPool2d", "AdaptiveAvgPool2d"):
        channels = values["channelsOut" if output else "channelsIn"]
        return channels * values[f"dimension{side}Y"] * values[f"dimension{side}X"]
    if kind == "AdaptiveAvgPool1d":
        return values["channelsOut" if output else "channelsIn"] * values[f"dimension{side}X"]
    if kind in BINARY_HEADER_KINDS:
        return values["dimensionInputX"]
    if kind in RECURRENT_GATES:
        if not output:
            return values["timeSteps"] * values["inputSize"]
        return (values["timeSteps"] if values["flags"] & 1 else 1) * values["hiddenSize"]
    return values[f"dimension{side}X"]


def _check_scale(scale: float, zero_point: int, what: str, name: str) -> None:
    """A scale is 0.0 (not specified) or positive and finite; its zero point is int8 and 0 without a scale."""
    if not np.isfinite(scale) or scale < 0.0:
        raise FormatError(f"{what}: {name}Scale must be 0 (not specified) or a positive finite number")
    if not -128 <= zero_point <= 127:
        raise FormatError(f"{what}: {name}ZeroPoint is not an int8 value")
    if scale == 0.0 and zero_point != 0:
        raise FormatError(f"{what}: {name}ZeroPoint must be 0 without {name}Scale")


def _check_header(kind: str, values: dict[str, Any], what: str) -> None:
    """Rules for the fields of one header that do not depend on other layers."""
    if "reserved" in values and values["reserved"] != 0:
        raise FormatError(f"{what}: reserved field is not zero")
    if "activation" in values and values["activation"] not in ID_ACTIVATIONS:
        raise FormatError(f"{what}: unknown activation {values['activation']}")
    if (
        kind in ("MaxPool2d", "AdaptiveAvgPool1d", "AdaptiveAvgPool2d")
        and values["channelsIn"] != values["channelsOut"]
    ):
        raise FormatError(f"{what}: input and output channels must match")
    if kind in _SAME_SIZE_KINDS and values["dimensionInputX"] != values["dimensionOutputX"]:
        raise FormatError(f"{what}: input and output dimensions must match")
    if kind == "BatchNorm2d":
        channels = values["channelsIn"]
        if channels == 0 or channels != values["channelsOut"] or values["dimensionInputX"] % channels:
            raise FormatError(f"{what}: the element count must be a multiple of the channels, the same on both sides")
    if kind == "Dropout" and not 0.0 <= values["dropoutRate"] < 1.0:  # false for NaN as well
        raise FormatError(f"{what}: dropout rate must be at least 0 and below 1")
    if kind in BINARY_HEADER_KINDS:
        elements, second, channels = values["dimensionInputX"], values["dimensionInput2X"], values["channels"]
        if channels == 0 or elements == 0 or elements % channels:
            raise FormatError(f"{what}: the element count must be a non-zero multiple of the channels")
        if kind == "Add" and second != elements:
            raise FormatError(f"{what}: both inputs need the same element count")
        if kind == "Mul" and second not in (elements, channels):
            raise FormatError(f"{what}: the second input needs the elements of the first one or one value per channel")
    if kind in RECURRENT_GATES:
        if values["flags"] & ~1:
            raise FormatError(f"{what}: unknown flag bits {values['flags']:#x}")
        if values["inputSize"] == 0 or values["hiddenSize"] == 0 or values["timeSteps"] == 0:
            raise FormatError(f"{what}: input size, hidden size and time steps must not be zero")
    if _elements(kind, values, False) == 0 or _elements(kind, values, True) == 0:
        raise FormatError(f"{what}: a tensor dimension is zero")


def _read_predecessors(model: bytes, offset: int, end: int, layer: "DecodedLayer", layout: int, what: str) -> None:
    """Reads the predecessor table and resolves the inputs of the layer (``doc/file_format.md`` section 8).

    Layout 3 is strict: the table is omitted or has one entry per input (binary
    layers: exactly two), the entry of layer 0 is 0, and layer 0 has one input.
    Layout 2 keeps its leniencies: any number of entries (the first one counts),
    and the entries of layer 0 are not looked at.
    """
    index, count = layer.index, layer.fields["predecessorNr"]
    inputs = layer_input_count(layer.kind)
    table = offset + layer.header_size
    if table + 2 * count > end:
        raise FormatError(f"{what}: predecessor table is truncated")
    if layout == 3:
        if inputs == 2 and count != 2:
            raise FormatError(f"{what}: a layer with two inputs needs exactly two predecessors, found {count}")
        if inputs == 1 and count > 1:
            raise FormatError(f"{what}: a layer with one input has at most one predecessor, found {count}")
        if index == 0 and inputs != 1:
            raise FormatError(f"{what}: the first layer reads the model input and cannot have two inputs")
    layer.predecessors = [int.from_bytes(model[table + 2 * k : table + 2 * k + 2], "little") for k in range(count)]
    for value in layer.predecessors:
        if index != 0 and value >= index:
            raise FormatError(f"{what}: predecessor {value} is not an earlier layer")
        if index == 0 and layout == 3 and value != 0:
            raise FormatError(f"{what}: the predecessor entry of the first layer must be 0, found {value}")
    if index == 0:
        layer.sources = [MODEL_INPUT] * inputs
    else:
        layer.sources = [layer.predecessors[k] if k < count else index - 1 for k in range(inputs)]


def _trainable_blocks(layer: DecodedLayer) -> list[tuple[int, int]]:
    """``(offset, bytes)`` of the trainable blocks of a layer, offsets in the complete trainable image."""
    values = layer.fields
    if "dataEncoding" not in values:
        return []
    encoding = ID_ENCODINGS.get(values["dataEncoding"])
    bias_encoding = ID_ENCODINGS.get(values["biasEncoding"]) if "biasEncoding" in values else encoding
    blocks = []
    for amount, offset, block_encoding in (
        ("weightsAmountTrainable", "weightsTrainableOffset", encoding),
        ("biasAmountTrainable", "biasTrainableOffset", bias_encoding),
    ):
        if values[amount]:
            blocks.append((values[offset], values[amount] * ENCODING_BYTES[block_encoding]))
    return blocks


def trainable_window(decoded: DecodedModel, first: int, last: int) -> tuple[int, int]:
    """``(offset, bytes)``: the window of the layers ``[first, last)`` in the complete trainable image.

    The bytes a partition image of these layers holds as its trainable image
    (``doc/file_format.md`` section 3.3; ``trainable_window`` in C++). With
    ``begin(0) = 0``, ``begin(layer count)`` = the size of the complete trainable
    image and ``begin(l)`` otherwise the smallest offset of a trainable block of a
    layer from ``l`` on, the window is ``[begin(first), begin(last))``.
    """
    count = len(decoded.layers)
    if not 0 <= first <= last <= count:
        raise FormatError(f"the layer range [{first}, {last}) lies outside the model")

    def begin(index: int) -> int:
        if index == 0:
            return 0
        offsets = [offset for layer in decoded.layers[index:] for offset, _ in _trainable_blocks(layer)]
        return min([decoded.complete_trainable_bytes] + offsets)

    start, end = begin(first), begin(last)
    if end < start:
        raise FormatError(
            "the trainable image is not stored in the order of the layers: "
            f"the layers [{first}, {last}) have no window of their own in it"
        )
    return start, end - start


def valid_cuts(decoded: DecodedModel) -> list[int]:
    """The boundaries strictly inside the model where it may be divided among two nodes.

    A boundary ``b`` is valid when no layer from ``b`` on reads the output of a layer
    in front of layer ``b - 1`` (``is_valid_partition_cut`` in C++): the output of
    layer ``b - 1`` is all that crosses the cut.
    """
    count = len(decoded.layers)
    cuts = []
    for boundary in range(1, count):
        if all(source >= boundary - 1 for layer in decoded.layers[boundary:] for source in layer.sources):
            cuts.append(boundary)
    return cuts


def _read_descriptor(model: bytes, header: "OrderedDict[str, Any]", fixed: int, count: int) -> "OrderedDict[str, Any]":
    """The partition descriptor behind the offset table, with the checks that need no layer."""
    position = fixed + 4 * count
    size = struct_size(PARTITION_DESCRIPTOR)
    if header["headerSize"] < position + size:
        raise FormatError("headerSize leaves no room for the partition descriptor behind the offset table")
    descriptor = OrderedDict(unpack_fields(PARTITION_DESCRIPTOR, model, position, "partition descriptor"))
    if descriptor["descriptorBytes"] != size:
        raise FormatError(f"the partition descriptor has an unknown size ({descriptor['descriptorBytes']} bytes)")
    if descriptor["reserved"] != 0:
        raise FormatError("partition descriptor: reserved field is not zero")
    if not descriptor["firstLayer"] < descriptor["lastLayer"] <= count:
        raise FormatError(
            f"the partition descriptor names no layer range of the model: [{descriptor['firstLayer']}, {descriptor['lastLayer']})"
        )
    if descriptor["trainableOffset"] + descriptor["trainableBytes"] > descriptor["completeTrainableBytes"]:
        raise FormatError("the trainable window of the partition descriptor lies outside the complete trainable image")
    return descriptor


def read_model(model: bytes, trainable: bytes | None = None) -> DecodedModel:
    """Parses and validates a model image.

    ``trainable`` is the trainable image; without it trainable blocks are not
    read (their offsets cannot be range-checked then). A partition image
    (``doc/file_format.md`` section 3.3) is read with its own trainable image, the
    window of the complete one; :attr:`DecodedModel.partition` holds its
    descriptor, and the layers outside its partition have their headers only
    (:attr:`DecodedLayer.present` is ``False``).
    """
    model = bytes(model)
    prefix_fields = model_header_fields(2)
    if len(model) < struct_size(prefix_fields):
        raise FormatError("model is shorter than the fixed header")
    prefix = unpack_fields(prefix_fields, model, 0, "model header")
    if prefix["magicNumber"] != MAGIC:
        raise FormatError(f"invalid NMCF magic number 0x{prefix['magicNumber']:08x}")
    raw_version = bytes(prefix["version"])
    layout = layout_from_version(raw_version)
    version = raw_version.decode("ascii", errors="replace")
    header_fields = model_header_fields(layout)
    header = OrderedDict(unpack_fields(header_fields, model, 0, "model header"))
    header["version"] = version
    partial = False
    if layout == 3:
        _check_scale(header["inputScale"], header["inputZeroPoint"], "model header", "input")
        if header["flags"] & ~MODEL_FLAGS_KNOWN:
            raise FormatError(f"model header: unknown flag bits {header['flags']:#06x}")
        partial = bool(header["flags"] & MODEL_FLAG_PARTITION_IMAGE)
    count = header["layerNrs"]
    if count == 0 or count > MAX_LAYERS[layout]:
        raise FormatError(f"invalid layer count {count}")
    fixed = struct_size(header_fields)
    if header["headerSize"] < fixed + 4 * count or header["headerSize"] > len(model):
        raise FormatError(f"headerSize {header['headerSize']} is outside the valid range")
    for name in (
        "channelsIn",
        "dimensionInputX",
        "dimensionInputY",
        "channelsOut",
        "dimensionOutputX",
        "dimensionOutputY",
    ):
        if header[name] == 0:
            raise FormatError(f"model header: {name} is zero")
    offsets = [int.from_bytes(model[fixed + 4 * i : fixed + 4 * i + 4], "little") for i in range(count)]
    for i, offset in enumerate(offsets):
        if offset < header["headerSize"] or offset >= len(model):
            raise FormatError(f"layer {i}: offset {offset} is outside the model image")
        if i and offset <= offsets[i - 1]:
            raise FormatError(f"layer {i}: layer offsets must be strictly increasing")
    header["layerOffsetTable"] = list(offsets)

    decoded = DecodedModel(layout, version, header, offsets, [], len(model), 0 if trainable is None else len(trainable))
    if partial:
        decoded.partition = _read_descriptor(model, header, fixed, count)
        if trainable is not None and len(trainable) != decoded.partition["trainableBytes"]:
            raise FormatError(
                f"the trainable image does not belong to this partition image: it has {len(trainable)} bytes, "
                f"the partition descriptor says {decoded.partition['trainableBytes']}"
            )
    window_start = decoded.trainable_offset
    window_end = window_start + (decoded.partition["trainableBytes"] if partial else decoded.trainable_bytes)
    known = kinds_in_layout(layout)
    for i, offset in enumerate(offsets):
        end = offsets[i + 1] if i + 1 < count else len(model)
        what = f"layer {i}"
        layer_id = unpack_fields(layer_prefix_fields(layout), model, offset, what)["id"]
        kind = ID_KINDS.get(layer_id)
        if kind is None or kind not in known:
            raise FormatError(f"{what}: unsupported layer id {layer_id} in a layout-{layout} model")
        what = f"layer {i} ({kind})"
        fields = layer_header_fields(kind, layout)
        header_size = struct_size(fields)
        if header_size > end - offset:
            raise FormatError(f"{what}: header exceeds the byte range of the layer")
        values = OrderedDict(unpack_fields(fields, model, offset, what))
        _check_header(kind, values, what)
        if values["layerNr"] != i:
            raise FormatError(f"{what}: layerNr {values['layerNr']} does not match its position in the offset table")
        layer = DecodedLayer(i, kind, offset, end - offset, header_size, values, [])
        layer.present = decoded.holds_parameters(i)
        _read_predecessors(model, offset, end, layer, layout, what)
        blob = model[offset:end]
        # Blocks in the layer blob lie behind the header and the predecessor table (layout 2: anywhere inside).
        first_block = header_size + 2 * values["predecessorNr"] if layout == 3 else 0

        if has_field(fields, "dataEncoding"):
            encoding = ID_ENCODINGS.get(values["dataEncoding"])
            bias_encoding = ID_ENCODINGS.get(values["biasEncoding"]) if "biasEncoding" in values else encoding
            if encoding not in RUNTIME_ENCODINGS or bias_encoding not in RUNTIME_ENCODINGS:
                raise FormatError(f"{what}: parameter encoding must be int8, float16 or float32")
            try:
                weights, bias = _expected_counts(kind, values)
            except FormatError as error:
                raise FormatError(f"{what}: {error}") from None
            if values["weightsAmountFrozen"] + values["weightsAmountTrainable"] != weights:
                raise FormatError(f"{what}: weight count does not match the layer dimensions")
            if values["biasAmountFrozen"] + values["biasAmountTrainable"] != bias:
                raise FormatError(f"{what}: bias count does not match the layer dimensions")
        if not layer.present:
            # A layer outside the partition of a partition image: header and predecessor table only.
            stored = [name for name in IN_LAYER_OFFSETS if values.get(name, 0) != 0]
            if stored:
                raise FormatError(
                    f"{what}: a layer outside the partition of a partition image holds no blocks of its own; "
                    f"{', '.join(stored)} must be 0"
                )
            for start, size in _trainable_blocks(layer):
                if start + size > decoded.complete_trainable_bytes:
                    raise FormatError(f"{what}: trainable block of a layer outside the partition lies outside the complete trainable image")
                if window_end > window_start and start < window_end and start + size > window_start:
                    raise FormatError(f"{what}: a trainable block of a layer outside the partition lies in the trainable window of the partition image")
        elif "dataEncoding" in values:
            if values["weightsAmountFrozen"]:
                layer.weights_frozen = _block(
                    blob,
                    values["weightsFrozenOffset"],
                    values["weightsAmountFrozen"],
                    encoding,
                    f"{what}: frozen weights",
                    first_block,
                )
            if values["biasAmountFrozen"]:
                layer.bias_frozen = _block(
                    blob,
                    values["biasFrozenOffset"],
                    values["biasAmountFrozen"],
                    bias_encoding,
                    f"{what}: frozen bias",
                    first_block,
                )
            if trainable is not None:
                # Offsets in the complete trainable image; the trainable image given starts at window_start.
                if values["weightsAmountTrainable"]:
                    layer.weights_trainable = _block(
                        trainable,
                        values["weightsTrainableOffset"] - window_start,
                        values["weightsAmountTrainable"],
                        encoding,
                        f"{what}: trainable weights",
                    )
                if values["biasAmountTrainable"]:
                    layer.bias_trainable = _block(
                        trainable,
                        values["biasTrainableOffset"] - window_start,
                        values["biasAmountTrainable"],
                        bias_encoding,
                        f"{what}: trainable bias",
                    )
            for name in ("pruningMaskOffset", "weightsMaskOffset", "biasMaskOffset"):
                if values[name] != 0 and values[name] >= end - offset:
                    raise FormatError(f"{what}: {name} is outside the layer blob")
        if layout == 3:
            _check_scale(values["outputScale"], values["outputZeroPoint"], what, "output")
            scale_count = values["weightScaleCount"]
            if scale_count:
                if kind not in WEIGHT_KINDS:
                    raise FormatError(f"{what}: a layer without weights cannot have weight scales")
                if scale_count != 1 and scale_count != per_channel_scale_count(kind, values):
                    raise FormatError(f"{what}: weightScaleCount must be 0, 1 or the number of output channels")
            if scale_count and layer.present:
                layer.weight_scales = _block(
                    blob, values["weightScalesOffset"], scale_count, "float32", f"{what}: weight scales", first_block
                )
                if not np.all(np.isfinite(layer.weight_scales)) or np.any(layer.weight_scales <= 0.0):
                    raise FormatError(f"{what}: weight scales must be finite and positive")
        decoded.layers.append(layer)

    # Tensor sizes along the predecessor table: every input of a layer has the element count of the
    # output it reads. Layout 2 does not compare the model header with the layers, layout 3 does.
    first, last = decoded.layers[0], decoded.layers[-1]
    model_in = header["channelsIn"] * header["dimensionInputY"] * header["dimensionInputX"]
    model_out = header["channelsOut"] * header["dimensionOutputY"] * header["dimensionOutputX"]
    for layer in decoded.layers:
        for position, source in enumerate(layer.sources):
            if position == 1:
                need = layer.fields["dimensionInput2X"]
            else:
                need = _elements(layer.kind, layer.fields, False)
            if source == MODEL_INPUT:
                if layout == 3 and need != model_in:
                    raise FormatError("model header: input size does not match the input of layer 0")
                continue
            have = _elements(decoded.layers[source].kind, decoded.layers[source].fields, True)
            if have != need:
                raise FormatError(
                    f"layer {layer.index} ({layer.kind}) expects {need} input elements, "
                    f"layer {source} ({decoded.layers[source].kind}) produces {have}"
                )
    if layout == 3 and _elements(last.kind, last.fields, True) != model_out:
        raise FormatError("model header: output size does not match the output of the last layer")
    if decoded.partition is not None:
        # The trainable image of the partition is its window of the complete one.
        descriptor = decoded.partition
        for layer in decoded.layers:
            if layer.present:
                for start, size in _trainable_blocks(layer):
                    if start < window_start or start + size > window_end:
                        raise FormatError(f"layer {layer.index} ({layer.kind}): trainable block outside the trainable window of the partition image")
        window = trainable_window(decoded, descriptor["firstLayer"], descriptor["lastLayer"])
        if window != (descriptor["trainableOffset"], descriptor["trainableBytes"]):
            raise FormatError("the trainable window of the partition descriptor is not the window of its layers")
    return decoded


def json_objects(decoded: DecodedModel, include_data: bool = True) -> list[dict[str, Any]]:
    """The model as a list of JSON-serialisable dictionaries: the header first, then one per layer."""
    objects: list[dict[str, Any]] = [
        OrderedDict([("name", "Header"), ("layout", decoded.layout)] + list(decoded.header.items()))
    ]
    if decoded.partition is not None:
        objects[0]["partition"] = OrderedDict(decoded.partition)
    for layer in decoded.layers:
        entry: "OrderedDict[str, Any]" = OrderedDict([("name", layer.kind)])
        entry.update(layer.fields)
        entry["predecessors"] = list(layer.predecessors)
        if include_data:
            for name, block in (
                ("weightsTrainable", layer.weights_trainable),
                ("weightsFrozen", layer.weights_frozen),
                ("biasTrainable", layer.bias_trainable),
                ("biasFrozen", layer.bias_frozen),
                ("weightScales", layer.weight_scales),
            ):
                if block is not None:
                    entry[name] = block.tolist() if block.dtype == np.int8 else [float(v) for v in block]
        objects.append(entry)
    return objects


def _input_shape(decoded: DecodedModel) -> tuple[int, ...]:
    first = decoded.layers[0]
    channels, height, width = (
        decoded.header["channelsIn"],
        decoded.header["dimensionInputY"],
        decoded.header["dimensionInputX"],
    )
    if first.kind in ("Conv2d", "MaxPool2d", "AdaptiveAvgPool2d", "BatchNorm2d"):
        return (channels, height, width)
    if first.kind in RECURRENT_GATES or first.kind == "AdaptiveAvgPool1d":
        return (channels, width)
    if channels == 1 and height == 1:
        return (width,)
    if height == 1:
        return (channels, width)
    return (channels, height, width)


def to_graph(decoded: DecodedModel) -> Graph:
    """Rebuilds the graph a model image describes (needs the trainable image for trainable blocks)."""
    if decoded.partition is not None:
        raise UnrepresentableError(
            f"a partition image holds the parameters of the layers [{decoded.partition['firstLayer']}, "
            f"{decoded.partition['lastLayer']}) only; join the partition images of all nodes first (join_partitions)"
        )
    graph = Graph(_input_shape(decoded))
    if decoded.layout == 3:
        graph.input_scale = float(decoded.header["inputScale"])
        graph.input_zero_point = int(decoded.header["inputZeroPoint"])
    for layer in decoded.layers:
        values = layer.fields
        what = f"layer {layer.index} ({layer.kind})"
        inputs = list(layer.sources)
        attrs: dict[str, Any] = {}
        params: dict[str, Param] = {}
        weights, bias = layer.weights(), layer.bias()
        if "dataEncoding" in values and (weights is None or bias is None):
            raise FormatError(f"{what}: parameter blocks are missing (was the trainable image given?)")
        weights_trainable = layer.weights_trainable is not None
        bias_trainable = layer.bias_trainable is not None
        kind = layer.kind
        if weights is not None:
            quantised = kind in ("Conv2d", "Linear") and weights.dtype == np.int8 and bias.dtype != np.int8
            if layer.weight_scales is not None and not quantised:
                raise UnrepresentableError(
                    f"{what}: the image is valid, but the exporter holds weight scales only for Conv2d and Linear "
                    "layers with int8 weights and a float bias"
                )
            if layer.weight_scales is None and np.int8 in (weights.dtype, bias.dtype):
                raise UnrepresentableError(
                    f"{what}: the image is valid, but the exporter holds int8 parameters only together with "
                    "weight scales (without them the runtime uses the scales of its own configuration)"
                )
        if kind == "Linear":
            shape = (values["dimensionOutputX"], values["dimensionInputX"])
            params = {"weight": Param(weights.reshape(shape), weights_trainable), "bias": Param(bias, bias_trainable)}
        elif kind == "Conv2d":
            groups = max(int(values["groups"]), 1)
            kernel = values["kernelSize"]
            shape = (values["channelsOut"], values["channelsIn"] // groups, kernel[0], kernel[1])
            params = {"weight": Param(weights.reshape(shape), weights_trainable), "bias": Param(bias, bias_trainable)}
            attrs = {
                "stride": tuple(values["stride"]),
                "padding": tuple(values["padding"]),
                "dilation": tuple(values["dilation"]),
                "groups": groups,
            }
        elif kind == "MaxPool2d":
            attrs = {
                "kernel_size": values["kernelSize"],
                "stride": max(values["stride"], 1),
                "padding": values["padding"],
                "dilation": max(values["dilation"], 1),
            }
        elif kind == "AdaptiveAvgPool1d":
            attrs = {"output_size": values["dimensionOutputX"]}
        elif kind == "AdaptiveAvgPool2d":
            attrs = {"output_size": (values["dimensionOutputY"], values["dimensionOutputX"])}
        elif kind in ("BatchNorm1d", "BatchNorm2d"):
            channels = weights.size // 2
            params = {
                "weight": Param(weights[:channels], weights_trainable),
                "running_mean": Param(weights[channels:], False),
                "bias": Param(bias[:channels], bias_trainable),
                "running_var": Param(bias[channels:], False),
            }
            attrs = {"eps": RUNTIME_BATCHNORM_EPS}
        elif kind == "Dropout":
            attrs = {"p": values["dropoutRate"]}
        elif kind in RECURRENT_GATES:
            gates = RECURRENT_GATES[kind]
            hidden, features = values["hiddenSize"], values["inputSize"]
            split = gates * hidden * features
            params = {
                "weight_ih_l0": Param(weights[:split].reshape(gates * hidden, features), weights_trainable),
                "weight_hh_l0": Param(weights[split:].reshape(gates * hidden, hidden), weights_trainable),
                "bias_ih_l0": Param(bias[: gates * hidden], bias_trainable),
                "bias_hh_l0": Param(bias[gates * hidden :], bias_trainable),
            }
            attrs = {
                "input_size": features,
                "hidden_size": hidden,
                "num_layers": 1,
                "return_sequences": bool(values["flags"] & 1),
            }
        activation = ID_ACTIVATIONS[values["activation"]] if "activation" in values else "None"
        try:
            index = graph.add_node(kind, inputs, attrs, params, "", activation)
        except GraphError as error:
            raise FormatError(
                f"the model image does not describe a model the exporter can represent: {error}"
            ) from None
        node = graph.nodes[index]
        if shape_elements(node.output_shape) != _elements(kind, values, True):
            raise FormatError(f"{what}: header output size does not match the layer parameters")
        if decoded.layout == 3:
            node.output_scale = float(values["outputScale"])
            node.output_zero_point = int(values["outputZeroPoint"])
            if layer.weight_scales is not None:
                node.weight_scales = layer.weight_scales.astype(np.float32)
    try:
        graph.validate()
    except GraphError as error:
        raise FormatError(f"the model image does not describe a model the exporter can represent: {error}") from None
    return graph
