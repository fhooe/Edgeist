"""Field tables of the NMCF model format, layout 2 and layout 3.

This module is the exporter's single description of the binary layout. All
structures are packed (``#pragma pack(1)``) and little endian. The binding
description of the format is ``doc/file_format.md``; the C++ reader is
``runtime/src/model_format.cpp`` and ``tools/validate_model.py`` is a second
reader. The tests compare these tables with both readers.

- Layout 2 is the format of every model written before layout 3 existed.
- Layout 3 adds a 16-bit ``layerNr``, a ``TensorQuant`` trailer at the end of
  every layer header, input quantisation in the model header, ``groups`` as
  16 bit and ``biasEncoding``/``activation`` in ``Conv2d`` and ``Linear``, and
  the layers ``Add`` and ``Mul`` (binary header), ``LSTM`` and ``GRU``
  (recurrent header).

The layout follows from the major number of the 8-byte ``version`` field
(``MM.mm.pp``): ``00`` to ``02`` (or anything that is not two digits) is layout
2, ``03`` is layout 3.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Any, Sequence

from nmcm_common.ir.ops import KIND_IDS

#: Magic number of the model header, ASCII ``NMCF`` read as little-endian u32.
MAGIC = 0x46434D4E

#: Layouts this module describes.
LAYOUTS = (2, 3)

#: Layout written when nothing else is asked for.
DEFAULT_LAYOUT = 3

#: Default content of the ``version`` field per layout.
DEFAULT_VERSION = {2: "02.00.00", 3: "03.00.00"}

#: ``kMaxLayerCount`` per layout.
MAX_LAYERS = {2: 256, 3: 4096}

#: Alignment of every parameter block (in the layer blob and in the trainable image) and of every layer blob.
BLOCK_ALIGNMENT = 4

#: Bit 0 of the ``flags`` field of the layout-3 model header: a partition image, the image of one node
#: of a cluster, followed behind the offset table by :data:`PARTITION_DESCRIPTOR` (``doc/file_format.md``
#: section 3.3). Every other bit is 0.
MODEL_FLAG_PARTITION_IMAGE = 0x0001
MODEL_FLAGS_KNOWN = MODEL_FLAG_PARTITION_IMAGE

_STRUCT_CODES = {
    "uint8_t": "B",
    "uint16_t": "H",
    "uint32_t": "I",
    "int16_t": "h",
    "float32_t": "f",
}

_RANGES = {
    "uint8_t": (0, 0xFF),
    "uint16_t": (0, 0xFFFF),
    "uint32_t": (0, 0xFFFFFFFF),
    "int16_t": (-0x8000, 0x7FFF),
}


class FormatError(ValueError):
    """A value does not fit the model format, or a model image is malformed."""


@dataclass(frozen=True)
class Field:
    """One member of a packed header structure."""

    name: str
    ctype: str
    count: int = 1

    @property
    def size(self) -> int:
        return struct.calcsize("<" + _STRUCT_CODES[self.ctype]) * self.count


def _u8(name: str, count: int = 1) -> Field:
    return Field(name, "uint8_t", count)


def _u16(name: str) -> Field:
    return Field(name, "uint16_t")


def _u32(name: str) -> Field:
    return Field(name, "uint32_t")


#: ``ParamOffsets`` of the runtime. Trainable offsets address the trainable image
#: (absolute), all others the layer blob (relative to the first byte of the layer header).
PARAM_OFFSETS: tuple[Field, ...] = (
    _u32("pruningMaskOffset"),
    _u32("weightsMaskOffset"),
    _u32("weightsTrainableOffset"),
    _u32("weightsFrozenOffset"),
    _u32("biasMaskOffset"),
    _u32("biasTrainableOffset"),
    _u32("biasFrozenOffset"),
)

#: ``TensorQuant`` trailer of every layout-3 layer header (12 bytes).
TENSOR_QUANT: tuple[Field, ...] = (
    Field("outputScale", "float32_t"),
    Field("outputZeroPoint", "int16_t"),
    _u16("weightScaleCount"),
    _u32("weightScalesOffset"),
)

#: Parameter counts shared by Linear, Conv2d and BatchNorm (``biasAmountFrozen`` is 16 bit there).
_PARAM_AMOUNTS: tuple[Field, ...] = (
    _u32("weightsAmountFrozen"),
    _u32("weightsAmountTrainable"),
    _u16("biasAmountFrozen"),
    _u32("biasAmountTrainable"),
)

_UNARY_KINDS = ("Flatten", "ReLU", "Softmax", "ReLU6", "Sigmoid", "Tanh", "HardSigmoid", "HardSwish")

#: Kinds with the binary header (two inputs).
BINARY_HEADER_KINDS = ("Add", "Mul")

#: Kinds with the recurrent header.
RECURRENT_HEADER_KINDS = ("LSTM", "GRU")

#: Kinds that only exist in layout 3.
LAYOUT3_ONLY_KINDS = BINARY_HEADER_KINDS + RECURRENT_HEADER_KINDS

#: Kinds whose header has parameter blocks ("a layer with weights" in ``doc/file_format.md``).
WEIGHT_KINDS = ("Linear", "Conv2d", "BatchNorm1d", "BatchNorm2d") + RECURRENT_HEADER_KINDS


def layout_from_version(version: str | bytes) -> int:
    """Layout a reader derives from the ``version`` field (``doc/file_format.md`` section 2)."""
    text = version.decode("ascii", errors="replace") if isinstance(version, (bytes, bytearray)) else str(version)
    major = text[:2]
    if len(major) != 2 or not major.isascii() or not major.isdigit():
        return 2
    number = int(major)
    if number <= 2:
        return 2
    if number == 3:
        return 3
    raise FormatError(f"model format version '{text}' is newer than this tool (layout 3)")


def check_version(version: str, layout: int) -> str:
    """Checks that ``version`` is ``MM.mm.pp`` and selects ``layout``; returns it."""
    parts = version.split(".")
    if len(version) != 8 or len(parts) != 3 or any(len(p) != 2 or not p.isascii() or not p.isdigit() for p in parts):
        raise FormatError(f"version must look like 'MM.mm.pp' (8 ASCII characters), got '{version}'")
    if layout_from_version(version) != layout:
        raise FormatError(f"version '{version}' does not select layout {layout}")
    return version


def check_layout(layout: int) -> int:
    if layout not in LAYOUTS:
        raise FormatError(f"unknown layout {layout!r}; this tool writes layouts {LAYOUTS}")
    return layout


def model_header_fields(layout: int) -> tuple[Field, ...]:
    """Fixed part of the model header; the layer offset table (u32 per layer) follows it."""
    check_layout(layout)
    fields = [
        _u16("headerSize"),
        _u32("magicNumber"),
        _u8("version", 8),
        _u16("layerNrs"),
        _u16("channelsIn"),
        _u32("dimensionInputX"),
        _u32("dimensionInputY"),
        _u16("channelsOut"),
        _u32("dimensionOutputX"),
        _u32("dimensionOutputY"),
    ]
    if layout == 3:
        fields += [Field("inputScale", "float32_t"), Field("inputZeroPoint", "int16_t"), _u16("flags")]
    return tuple(fields)


#: ``PartitionDescriptorV3``: directly behind the offset table of a partition image (32 bytes,
#: ``doc/file_format.md`` section 3.3). The image holds the parameter blocks of the layers
#: ``[firstLayer, lastLayer)``; its trainable image is the bytes ``[trainableOffset, trainableOffset +
#: trainableBytes)`` of the complete trainable image.
PARTITION_DESCRIPTOR: tuple[Field, ...] = (
    _u16("descriptorBytes"),
    _u16("firstLayer"),
    _u16("lastLayer"),
    _u16("reserved"),
    _u32("completeModelBytes"),
    _u32("completeModelCrc"),
    _u32("completeTrainableBytes"),
    _u32("completeTrainableCrc"),
    _u32("trainableOffset"),
    _u32("trainableBytes"),
)

#: Header fields that hold an offset into the bytes of the layer itself. In a partition image they are
#: 0 for every layer outside the partition: those bytes are not stored.
IN_LAYER_OFFSETS = (
    "pruningMaskOffset",
    "weightsMaskOffset",
    "weightsFrozenOffset",
    "biasMaskOffset",
    "biasFrozenOffset",
    "weightScalesOffset",
)


def layer_prefix_fields(layout: int) -> tuple[Field, ...]:
    """``id``, ``layerNr`` and ``predecessorNr`` in front of every layer header."""
    check_layout(layout)
    return (_u8("id"), _u8("layerNr") if layout == 2 else _u16("layerNr"), _u8("predecessorNr"))


def _body_fields(kind: str, layout: int) -> tuple[Field, ...]:
    three = layout == 3
    if kind == "Linear":
        fields = [_u32("dimensionInputX"), _u32("dimensionOutputX"), _u8("dataEncoding")]
        if three:
            fields += [_u8("biasEncoding"), _u8("activation")]
        return tuple(fields) + _PARAM_AMOUNTS + PARAM_OFFSETS
    if kind == "Conv2d":
        fields = [
            _u32("dimensionInputX"),
            _u32("dimensionInputY"),
            _u32("dimensionOutputX"),
            _u32("dimensionOutputY"),
            _u16("channelsIn"),
            _u16("channelsOut"),
            _u8("kernelSize", 2),
            _u8("padding", 2),
            _u8("stride", 2),
            _u8("dilation", 2),
            _u16("groups") if three else _u8("groups"),
            _u8("dataEncoding"),
        ]
        if three:
            fields += [_u8("biasEncoding"), _u8("activation")]
        return tuple(fields) + _PARAM_AMOUNTS + PARAM_OFFSETS
    if kind == "MaxPool2d":
        return (
            _u32("dimensionInputX"),
            _u32("dimensionInputY"),
            _u32("dimensionOutputX"),
            _u32("dimensionOutputY"),
            _u16("channelsIn"),
            _u16("channelsOut"),
            _u8("kernelSize"),
            _u8("padding"),
            _u8("stride"),
            _u8("dilation"),
        )
    if kind in _UNARY_KINDS:
        return (_u32("dimensionInputX"), _u32("dimensionOutputX"))
    if kind == "BatchNorm1d":
        return (_u32("dimensionInputX"), _u32("dimensionOutputX"), _u8("dataEncoding")) + _PARAM_AMOUNTS + PARAM_OFFSETS
    if kind == "BatchNorm2d":
        return (
            (
                _u32("dimensionInputX"),
                _u32("dimensionOutputX"),
                _u16("channelsIn"),
                _u16("channelsOut"),
                _u8("dataEncoding"),
            )
            + _PARAM_AMOUNTS
            + PARAM_OFFSETS
        )
    if kind == "AdaptiveAvgPool1d":
        return (_u32("dimensionInputX"), _u32("dimensionOutputX"), _u16("channelsIn"), _u16("channelsOut"))
    if kind == "AdaptiveAvgPool2d":
        return (
            _u32("dimensionInputX"),
            _u32("dimensionInputY"),
            _u32("dimensionOutputX"),
            _u32("dimensionOutputY"),
            _u16("channelsIn"),
            _u16("channelsOut"),
        )
    if kind == "Dropout":
        return (_u32("dimensionInputX"), _u32("dimensionOutputX"), Field("dropoutRate", "float32_t"))
    if kind in BINARY_HEADER_KINDS:
        return (_u32("dimensionInputX"), _u32("dimensionInput2X"), _u16("channels"), _u8("activation"), _u8("reserved"))
    if kind in RECURRENT_HEADER_KINDS:
        # All four parameter counts are 32 bit here.
        return (
            _u16("inputSize"),
            _u16("hiddenSize"),
            _u32("timeSteps"),
            _u8("flags"),
            _u8("dataEncoding"),
            _u8("biasEncoding"),
            _u8("reserved"),
            _u32("weightsAmountFrozen"),
            _u32("weightsAmountTrainable"),
            _u32("biasAmountFrozen"),
            _u32("biasAmountTrainable"),
        ) + PARAM_OFFSETS
    raise FormatError(f"layer kind '{kind}' has no header in the model format")


def kinds_in_layout(layout: int) -> tuple[str, ...]:
    """Layer kinds a layout can hold, ordered by layer id."""
    check_layout(layout)
    return tuple(kind for kind in KIND_IDS if layout == 3 or kind not in LAYOUT3_ONLY_KINDS)


def layer_input_count(kind: str) -> int:
    """Number of tensors a layer reads: 2 for the binary layers, 1 for all others."""
    return 2 if kind in BINARY_HEADER_KINDS else 1


def per_channel_scale_count(kind: str, values: dict[str, Any]) -> int:
    """``weightScaleCount`` that means "one scale per output channel"; 0 for a layer that cannot have that."""
    if kind == "Linear":
        return int(values["dimensionOutputX"])
    return int(values["channelsOut"]) if kind == "Conv2d" else 0


def layer_header_fields(kind: str, layout: int) -> tuple[Field, ...]:
    """Complete header of a layer: prefix, kind-specific fields and (layout 3) the ``TensorQuant`` trailer."""
    if kind not in kinds_in_layout(layout):
        if kind in LAYOUT3_ONLY_KINDS:
            raise FormatError(f"{kind} layers need layout 3; layout {layout} cannot hold them")
        raise FormatError(f"layer kind '{kind}' has no header in the model format")
    fields = layer_prefix_fields(layout) + _body_fields(kind, layout)
    if layout == 3:
        fields += TENSOR_QUANT
    return fields


def struct_format(fields: Sequence[Field]) -> str:
    """``struct`` format string of a header (little endian, no padding)."""
    return "<" + "".join((str(f.count) if f.count != 1 else "") + _STRUCT_CODES[f.ctype] for f in fields)


def struct_size(fields: Sequence[Field]) -> int:
    return struct.calcsize(struct_format(fields))


def field_offsets(fields: Sequence[Field]) -> dict[str, int]:
    """Byte offset of every field inside its structure."""
    offsets = {}
    position = 0
    for item in fields:
        offsets[item.name] = position
        position += item.size
    return offsets


def has_field(fields: Sequence[Field], name: str) -> bool:
    return any(item.name == name for item in fields)


def pack_fields(fields: Sequence[Field], values: dict[str, Any], what: str) -> bytes:
    """Packs ``values`` (one entry per field) and checks every value against its type."""
    unknown = set(values) - {item.name for item in fields}
    if unknown:
        raise FormatError(f"{what}: no such header field(s): {sorted(unknown)}")
    flat: list[Any] = []
    for item in fields:
        if item.name not in values:
            raise FormatError(f"{what}: header field '{item.name}' has no value")
        value = values[item.name]
        items = list(value) if item.count != 1 else [value]
        if len(items) != item.count:
            raise FormatError(f"{what}: field '{item.name}' needs {item.count} value(s), got {len(items)}")
        for entry in items:
            if item.ctype == "float32_t":
                flat.append(float(entry))
                continue
            if isinstance(entry, bool) or int(entry) != entry:
                raise FormatError(f"{what}: field '{item.name}' needs an integer, got {entry!r}")
            low, high = _RANGES[item.ctype]
            if not low <= int(entry) <= high:
                raise FormatError(
                    f"{what}: {item.name} = {int(entry)} does not fit the {item.ctype} field of the model format"
                )
            flat.append(int(entry))
    return struct.pack(struct_format(fields), *flat)


def unpack_fields(fields: Sequence[Field], data: bytes, offset: int, what: str) -> dict[str, Any]:
    """Reads a header at ``offset``; array fields become lists."""
    size = struct_size(fields)
    if offset < 0 or offset + size > len(data):
        raise FormatError(f"{what}: the image is truncated ({size} bytes needed at offset {offset})")
    flat = struct.unpack_from(struct_format(fields), data, offset)
    values: dict[str, Any] = {}
    position = 0
    for item in fields:
        if item.count == 1:
            values[item.name] = flat[position]
        else:
            values[item.name] = list(flat[position : position + item.count])
        position += item.count
    return values


def align_up(value: int, alignment: int = BLOCK_ALIGNMENT) -> int:
    return (value + alignment - 1) // alignment * alignment
