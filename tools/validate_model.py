#!/usr/bin/env python3
"""Host-side validator for NMCF model images, layouts 2 and 3.

The authoritative validator is the C++ runtime (ModelView::validate). This
script reads the same format independently, from the description in
doc/file_format.md, so that Python pipelines (the exporter, CI) can check a
model without building the runtime. It checks the model header, the offset
table and every layer: header size, layer number, predecessor table,
parameter amounts and block ranges, the quantisation trailer of layout 3,
and the tensor sizes along the predecessor table.

    tools/validate_model.py --model model.bin --trainable trainable.bin
    tools/validate_model.py --model model.bin --dump     # one line per layer

Exit status 0: the image is valid. 1: it is not; every problem found is
printed to stderr as "ERROR: ...". Without --trainable, the ranges of the
trainable parameter blocks are not checked.

A partition image (doc/file_format.md, section 3.3: the image of one node of a
cluster, flag bit 0 of the model header) is checked with its own trainable
image, the window of the complete one; the summary line names its layer range.
With --complete-model and --complete-trainable the partition image is also
compared with the complete images it says it was cut from (sizes and CRC-32).

Being valid as a format does not mean the runtime executes the model: see
runtime/include/edgeist/runtime/pending_features.hpp.

Only the standard library is used.
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
import zlib
from pathlib import Path

MAGIC = 0x46434D4E
MAX_LAYERS = {2: 256, 3: 4096}

# Model header. Layout 3 appends three fields to the layout-2 header.
MODEL_HEADER = [("headerSize", "H"), ("magicNumber", "I"), ("version", "8s"), ("layerNrs", "H"), ("channelsIn", "H"),
                ("dimensionInputX", "I"), ("dimensionInputY", "I"), ("channelsOut", "H"), ("dimensionOutputX", "I"),
                ("dimensionOutputY", "I")]
MODEL_HEADER_V3 = MODEL_HEADER + [("inputScale", "f"), ("inputZeroPoint", "h"), ("flags", "H")]
FLAG_PARTITION_IMAGE = 0x0001  # bit 0 of flags: a partition descriptor follows the offset table
# Partition descriptor of a partition image (doc/file_format.md, section 3.3).
PARTITION_DESCRIPTOR = [("descriptorBytes", "H"), ("firstLayer", "H"), ("lastLayer", "H"), ("reserved", "H"), ("completeModelBytes", "I"),
                        ("completeModelCrc", "I"), ("completeTrainableBytes", "I"), ("completeTrainableCrc", "I"), ("trainableOffset", "I"),
                        ("trainableBytes", "I")]

# Layer prefix: the first fields of every layer header.
PREFIX = {2: [("id", "B"), ("layerNr", "B"), ("predecessorNr", "B")],
          3: [("id", "B"), ("layerNr", "H"), ("predecessorNr", "B")]}

PARAM_OFFSETS = [(name, "I") for name in ("pruningMaskOffset", "weightsMaskOffset", "weightsTrainableOffset", "weightsFrozenOffset",
                                           "biasMaskOffset", "biasTrainableOffset", "biasFrozenOffset")]
# Quantisation trailer: the last fields of every layout-3 layer header.
TENSOR_QUANT = [("outputScale", "f"), ("outputZeroPoint", "h"), ("weightScaleCount", "H"), ("weightScalesOffset", "I")]


def amounts(bias_frozen: str) -> list[tuple[str, str]]:
    return [("weightsAmountFrozen", "I"), ("weightsAmountTrainable", "I"), ("biasAmountFrozen", bias_frozen), ("biasAmountTrainable", "I")]


def dims(*names: str) -> list[tuple[str, str]]:
    return [(name, "I") for name in names]


CONV_GEOMETRY = [("channelsIn", "H"), ("channelsOut", "H"), ("kernelH", "B"), ("kernelW", "B"), ("padH", "B"), ("padW", "B"),
                 ("strideH", "B"), ("strideW", "B"), ("dilationH", "B"), ("dilationW", "B")]

# Fields between the prefix and (in layout 3) the trailer, per header type and layout.
BODY = {
    "linear": {
        2: dims("dimensionInputX", "dimensionOutputX") + [("dataEncoding", "B")] + amounts("H") + PARAM_OFFSETS,
        3: dims("dimensionInputX", "dimensionOutputX") + [("dataEncoding", "B"), ("biasEncoding", "B"), ("activation", "B")]
        + amounts("H") + PARAM_OFFSETS,
    },
    "conv2d": {
        2: dims("dimensionInputX", "dimensionInputY", "dimensionOutputX", "dimensionOutputY") + CONV_GEOMETRY
        + [("groups", "B"), ("dataEncoding", "B")] + amounts("H") + PARAM_OFFSETS,
        3: dims("dimensionInputX", "dimensionInputY", "dimensionOutputX", "dimensionOutputY") + CONV_GEOMETRY
        + [("groups", "H"), ("dataEncoding", "B"), ("biasEncoding", "B"), ("activation", "B")] + amounts("H") + PARAM_OFFSETS,
    },
    "maxpool2d": dict.fromkeys((2, 3), dims("dimensionInputX", "dimensionInputY", "dimensionOutputX", "dimensionOutputY")
                               + [("channelsIn", "H"), ("channelsOut", "H"), ("kernelSize", "B"), ("padding", "B"),
                                  ("stride", "B"), ("dilation", "B")]),
    "unary": dict.fromkeys((2, 3), dims("dimensionInputX", "dimensionOutputX")),
    "batchnorm1d": dict.fromkeys((2, 3), dims("dimensionInputX", "dimensionOutputX") + [("dataEncoding", "B")] + amounts("H") + PARAM_OFFSETS),
    "batchnorm2d": dict.fromkeys((2, 3), dims("dimensionInputX", "dimensionOutputX") + [("channelsIn", "H"), ("channelsOut", "H"),
                                                                                         ("dataEncoding", "B")] + amounts("H") + PARAM_OFFSETS),
    "adaptiveavgpool1d": dict.fromkeys((2, 3), dims("dimensionInputX", "dimensionOutputX") + [("channelsIn", "H"), ("channelsOut", "H")]),
    "adaptiveavgpool2d": dict.fromkeys((2, 3), dims("dimensionInputX", "dimensionInputY", "dimensionOutputX", "dimensionOutputY")
                                       + [("channelsIn", "H"), ("channelsOut", "H")]),
    "dropout": dict.fromkeys((2, 3), dims("dimensionInputX", "dimensionOutputX") + [("dropoutRate", "f")]),
    "binary": {3: dims("dimensionInputX", "dimensionInput2X") + [("channels", "H"), ("activation", "B"), ("reserved", "B")]},
    "recurrent": {3: [("inputSize", "H"), ("hiddenSize", "H"), ("timeSteps", "I"), ("flags", "B"), ("dataEncoding", "B"),
                      ("biasEncoding", "B"), ("reserved", "B")] + amounts("I") + PARAM_OFFSETS},
}

# Layer id -> (name, header type).
LAYERS = {
    1: ("Linear", "linear"), 2: ("Flatten", "unary"), 3: ("Conv2D", "conv2d"), 4: ("Dropout", "dropout"),
    5: ("MaxPool2D", "maxpool2d"), 6: ("ReLU", "unary"), 7: ("Softmax", "unary"), 8: ("AdaptiveAvgPool1D", "adaptiveavgpool1d"),
    9: ("AdaptiveAvgPool2D", "adaptiveavgpool2d"), 10: ("BatchNorm1D", "batchnorm1d"), 11: ("BatchNorm2D", "batchnorm2d"),
    12: ("ReLU6", "unary"), 13: ("Sigmoid", "unary"), 14: ("Tanh", "unary"), 15: ("HardSigmoid", "unary"), 16: ("HardSwish", "unary"),
    17: ("Add", "binary"), 18: ("Mul", "binary"), 19: ("LSTM", "recurrent"), 20: ("GRU", "recurrent"),
}
GATES = {19: 4, 20: 3}
ENCODING_BYTES = {0: 4, 1: 2, 5: 1}  # float32, float16, int8: the encodings the runtime executes
MAX_ACTIVATION = 6  # ActivationKind: None, ReLU, ReLU6, Sigmoid, Tanh, HardSigmoid, HardSwish

# Byte sizes that doc/file_format.md states; a change here is a format change.
EXPECTED_HEADER_BYTES = {
    2: {"linear": 54, "conv2d": 75, "maxpool2d": 27, "unary": 11, "batchnorm1d": 54, "batchnorm2d": 58, "adaptiveavgpool1d": 15,
        "adaptiveavgpool2d": 23, "dropout": 15},
    3: {"linear": 69, "conv2d": 91, "maxpool2d": 40, "unary": 24, "batchnorm1d": 67, "batchnorm2d": 71, "adaptiveavgpool1d": 28,
        "adaptiveavgpool2d": 36, "dropout": 28, "binary": 28, "recurrent": 72},
}


def layout_of_version(version: bytes) -> int:
    """2 or 3; 0 for a major number above 03 (newer than this reader)."""
    major = version[:2]
    if len(major) != 2 or not all(48 <= c <= 57 for c in major):
        return 2
    number = (major[0] - 48) * 10 + (major[1] - 48)
    if number <= 2:
        return 2
    return 3 if number == 3 else 0


def fields_of(kind: str, layout: int) -> list[tuple[str, str]]:
    return PREFIX[layout] + BODY[kind][layout] + (TENSOR_QUANT if layout == 3 else [])


def struct_format(fields: list[tuple[str, str]]) -> str:
    return "<" + "".join(fmt for _, fmt in fields)


def unpack(fields: list[tuple[str, str]], data: bytes, offset: int) -> dict:
    return dict(zip((name for name, _ in fields), struct.unpack_from(struct_format(fields), data, offset)))


for _layout, _sizes in EXPECTED_HEADER_BYTES.items():
    for _kind, _size in _sizes.items():
        assert struct.calcsize(struct_format(fields_of(_kind, _layout))) == _size, (_layout, _kind)
assert struct.calcsize(struct_format(MODEL_HEADER)) == 36 and struct.calcsize(struct_format(MODEL_HEADER_V3)) == 44
assert struct.calcsize(struct_format(PARTITION_DESCRIPTOR)) == 32
# Fields that point into the bytes of the layer itself: 0 in a layer outside the partition of a partition image.
IN_LAYER_OFFSETS = ("pruningMaskOffset", "weightsMaskOffset", "weightsFrozenOffset", "biasMaskOffset", "biasFrozenOffset", "weightScalesOffset")


class Invalid(Exception):
    """The image cannot be read any further."""


def check_scale(errors: list[str], what: str, scale: float, zero_point: int) -> None:
    if not math.isfinite(scale) or scale < 0.0:
        errors.append(f"{what}: scale must be 0 (not specified) or a positive finite number, not {scale!r}")
    elif not -128 <= zero_point <= 127 or (scale == 0.0 and zero_point != 0):
        errors.append(f"{what}: zero point {zero_point} must be an int8 value and 0 without a scale")


class Partition:
    """What the partition descriptor of a partition image says; the whole model for a complete image."""

    def __init__(self, descriptor: dict | None, trainable_size: int | None):
        self.descriptor = descriptor
        self.window = (descriptor["trainableOffset"], descriptor["trainableBytes"]) if descriptor else (0, trainable_size)
        self.complete_trainable = descriptor["completeTrainableBytes"] if descriptor else trainable_size

    def holds(self, index: int) -> bool:
        return self.descriptor is None or self.descriptor["firstLayer"] <= index < self.descriptor["lastLayer"]


def parse_layer(data: bytes, trainable_size: int | None, layout: int, index: int, start: int, end: int, errors: list[str],
                partition: Partition | None = None) -> dict:
    """Read one layer; returns its description. Appends problems to errors; raises Invalid when the header cannot be read."""
    partition = partition or Partition(None, trainable_size)
    held = partition.holds(index)
    where = f"layer {index}"
    layer_id = data[start]
    if layer_id not in LAYERS or layout not in BODY[LAYERS[layer_id][1]]:
        raise Invalid(f"{where}: unsupported layer id {layer_id} for layout {layout}")
    name, kind = LAYERS[layer_id]
    where = f"layer {index} ({name})"
    fields = fields_of(kind, layout)
    header_bytes = struct.calcsize(struct_format(fields))
    if start + header_bytes > end:
        raise Invalid(f"{where}: header of {header_bytes} bytes exceeds the {end - start} bytes of the layer")
    h = unpack(fields, data, start)
    layer: dict = {"index": index, "id": layer_id, "name": name, "kind": kind, "header_bytes": header_bytes, "second_in": 0,
                   "activation": h.get("activation", 0), "groups": 1, "trainable_blocks": [], "held": held}
    if not held:
        stored = [field for field in IN_LAYER_OFFSETS if h.get(field, 0) != 0]
        if stored:
            errors.append(f"{where}: a layer outside the partition of a partition image holds no blocks of its own; {', '.join(stored)} must be 0")
    if h["layerNr"] != index:
        errors.append(f"{where}: layerNr {h['layerNr']} does not match its position in the offset table")
    if layer["activation"] > MAX_ACTIVATION:
        errors.append(f"{where}: unknown fused activation {layer['activation']}")

    # --- predecessor table ---------------------------------------------------------------
    count = h["predecessorNr"]
    inputs = 2 if kind == "binary" else 1
    table_end = start + header_bytes + 2 * count
    if table_end > end:
        raise Invalid(f"{where}: predecessor table of {count} entries exceeds the layer")
    table = list(struct.unpack_from(f"<{count}H", data, start + header_bytes))
    if layout == 3:
        if inputs == 2 and count != 2:
            errors.append(f"{where}: a binary layer needs exactly two predecessors, not {count}")
        if inputs == 1 and count > 1:
            errors.append(f"{where}: a layer with one input has at most one predecessor, not {count}")
        if index == 0 and inputs != 1:
            errors.append(f"{where}: the first layer reads the model input and cannot be a binary layer")
        if index == 0 and any(entry != 0 for entry in table):
            errors.append(f"{where}: the predecessor entry of the first layer must be 0 (the model input)")
    if index != 0 and any(entry >= index for entry in table):
        errors.append(f"{where}: predecessor {table} points to the current or a later layer")
    # Resolved inputs: "input" for the model input, else a layer number.
    layer["predecessors"] = ["input" if index == 0 else (table[k] if k < count else index - 1) for k in range(inputs)]

    # --- shapes ------------------------------------------------------------------------------
    if kind in ("linear", "unary", "batchnorm1d", "dropout"):
        layer["in"], layer["out"] = h["dimensionInputX"], h["dimensionOutputX"]
        if kind != "linear" and layer["in"] != layer["out"]:
            errors.append(f"{where}: input and output size must match")
    elif kind in ("conv2d", "maxpool2d", "adaptiveavgpool2d"):
        layer["in"] = h["channelsIn"] * h["dimensionInputY"] * h["dimensionInputX"]
        layer["out"] = h["channelsOut"] * h["dimensionOutputY"] * h["dimensionOutputX"]
        if kind != "conv2d" and h["channelsIn"] != h["channelsOut"]:
            errors.append(f"{where}: input and output channels must match")
    elif kind == "adaptiveavgpool1d":
        layer["in"], layer["out"] = h["channelsIn"] * h["dimensionInputX"], h["channelsOut"] * h["dimensionOutputX"]
        if h["channelsIn"] != h["channelsOut"]:
            errors.append(f"{where}: input and output channels must match")
    elif kind == "batchnorm2d":
        layer["in"], layer["out"] = h["dimensionInputX"], h["dimensionOutputX"]
        if (h["channelsIn"] == 0 or h["channelsIn"] != h["channelsOut"] or layer["in"] != layer["out"]
                or layer["in"] % h["channelsIn"] != 0):
            errors.append(f"{where}: shapes must match and be divisible by the channels")
    elif kind == "binary":
        layer["in"] = layer["out"] = h["dimensionInputX"]
        layer["second_in"] = h["dimensionInput2X"]
        if h["channels"] == 0 or layer["in"] == 0 or layer["in"] % h["channels"] != 0:
            errors.append(f"{where}: elements must be a non-zero multiple of the channels")
        if layer_id == 17 and layer["second_in"] != layer["in"]:
            errors.append(f"{where}: add needs two inputs with the same element count")
        if layer_id == 18 and layer["second_in"] not in (layer["in"], h["channels"]):
            errors.append(f"{where}: mul second input must have the elements of the first input or one value per channel")
        if h["reserved"] != 0:
            errors.append(f"{where}: reserved field must be zero")
    elif kind == "recurrent":
        sequences = bool(h["flags"] & 1)
        layer["in"] = h["timeSteps"] * h["inputSize"]
        layer["out"] = (h["timeSteps"] if sequences else 1) * h["hiddenSize"]
        layer["recurrent"] = (h["inputSize"], h["hiddenSize"], h["timeSteps"], int(sequences))
        if h["flags"] & ~1 or h["reserved"] != 0:
            errors.append(f"{where}: reserved field and unused flag bits must be zero")
    if layer["in"] == 0 or layer["out"] == 0 or (kind == "binary" and layer["second_in"] == 0):
        errors.append(f"{where}: tensor sizes must be non-zero")
    if kind == "dropout" and not 0.0 <= h["dropoutRate"] < 1.0:
        errors.append(f"{where}: dropout rate {h['dropoutRate']!r} must be in [0, 1)")

    # --- parameters ----------------------------------------------------------------------------
    layer["params"] = None
    if "weightsAmountTrainable" in h:
        encoding = h["dataEncoding"]
        bias_encoding = h.get("biasEncoding", encoding)
        weights = h["weightsAmountFrozen"] + h["weightsAmountTrainable"]
        bias = h["biasAmountFrozen"] + h["biasAmountTrainable"]
        layer["params"] = (encoding, bias_encoding, h["weightsAmountFrozen"], h["weightsAmountTrainable"], h["biasAmountFrozen"],
                           h["biasAmountTrainable"])
        if kind == "linear":
            expected = (h["dimensionInputX"] * h["dimensionOutputX"], h["dimensionOutputX"])
        elif kind == "conv2d":
            groups = h["groups"] or 1
            layer["groups"] = groups
            if h["channelsIn"] % groups or h["channelsOut"] % groups:
                errors.append(f"{where}: {groups} groups do not divide the channel counts")
            expected = (h["channelsOut"] * (h["channelsIn"] // groups) * h["kernelH"] * h["kernelW"], h["channelsOut"])
        elif kind == "batchnorm1d":
            expected = (2 * h["dimensionOutputX"], 2 * h["dimensionOutputX"])
        elif kind == "batchnorm2d":
            expected = (2 * h["channelsOut"], 2 * h["channelsOut"])
        else:  # recurrent
            rows = GATES[layer_id] * h["hiddenSize"]
            expected = (rows * (h["inputSize"] + h["hiddenSize"]), 2 * rows)
        if (weights, bias) != expected:
            errors.append(f"{where}: {weights} weights and {bias} bias values, expected {expected[0]} and {expected[1]}")
        if encoding not in ENCODING_BYTES or bias_encoding not in ENCODING_BYTES:
            errors.append(f"{where}: parameter encodings {encoding}/{bias_encoding} must be float32 (0), float16 (1) or int8 (5)")
        else:
            blocks = (("weights", encoding, h["weightsAmountTrainable"], h["weightsTrainableOffset"], h["weightsAmountFrozen"], h["weightsFrozenOffset"]),
                      ("bias", bias_encoding, h["biasAmountTrainable"], h["biasTrainableOffset"], h["biasAmountFrozen"], h["biasFrozenOffset"]))
            window_start, window_bytes = partition.window
            for block, enc, n_trainable, trainable_offset, n_frozen, frozen_offset in blocks:
                size = ENCODING_BYTES[enc]
                if n_trainable:
                    layer["trainable_blocks"].append((trainable_offset, n_trainable * size))
                if not held:
                    # Another node holds the blocks: they lie in the complete trainable image, outside this window.
                    end_offset = trainable_offset + n_trainable * size
                    if n_trainable and end_offset > partition.complete_trainable:
                        errors.append(f"{where}: trainable {block} block of a layer outside the partition lies outside the complete trainable image")
                    elif n_trainable and window_bytes and trainable_offset < window_start + window_bytes and end_offset > window_start:
                        errors.append(f"{where}: trainable {block} block of a layer outside the partition lies in the trainable window")
                    continue
                if trainable_size is not None and n_trainable and (trainable_offset < window_start
                                                                   or trainable_offset - window_start + n_trainable * size > trainable_size):
                    errors.append(f"{where}: trainable {block} block outside the trainable image")
                if n_frozen and frozen_offset + n_frozen * size > end - start:
                    errors.append(f"{where}: frozen {block} block outside the layer")
                if n_frozen and layout == 3 and frozen_offset < header_bytes + 2 * count:
                    errors.append(f"{where}: frozen {block} block overlaps the layer header or its predecessor table")
        for mask in ("pruningMaskOffset", "weightsMaskOffset", "biasMaskOffset"):
            if h[mask] != 0 and h[mask] >= end - start:
                errors.append(f"{where}: {mask} outside the layer")

    # --- quantisation trailer (layout 3) ------------------------------------------------------------
    layer["quant"] = (0.0, 0, 0)
    if layout == 3:
        scale_count = h["weightScaleCount"]
        layer["quant"] = (h["outputScale"], h["outputZeroPoint"], scale_count)
        check_scale(errors, f"{where}: output", h["outputScale"], h["outputZeroPoint"])
        if scale_count:
            per_channel = {"linear": h.get("dimensionOutputX"), "conv2d": h.get("channelsOut")}.get(kind, 0)
            if layer["params"] is None:
                errors.append(f"{where}: a layer without weights cannot have weight scales")
            elif scale_count != 1 and scale_count != per_channel:
                errors.append(f"{where}: weight scale count {scale_count} must be 0, 1 or the number of output channels")
            elif not held:
                pass  # the scales are stored by the node that holds the layer
            elif h["weightScalesOffset"] + 4 * scale_count > end - start:
                errors.append(f"{where}: weight scales outside the layer")
            elif h["weightScalesOffset"] < header_bytes + 2 * count:
                errors.append(f"{where}: weight scales overlap the layer header or its predecessor table")
            else:
                scales = struct.unpack_from(f"<{scale_count}f", data, start + h["weightScalesOffset"])
                if not all(math.isfinite(s) and s > 0.0 for s in scales):
                    errors.append(f"{where}: weight scales must be positive finite numbers")
    return layer


def parse(data: bytes, trainable_size: int | None) -> tuple[dict, list[dict], list[str]]:
    """Returns the model description, the layers read so far and the list of problems."""
    errors: list[str] = []
    model: dict = {"layout": 0}
    layers: list[dict] = []
    try:
        if len(data) < struct.calcsize(struct_format(MODEL_HEADER)):
            raise Invalid("model is shorter than the fixed header")
        header = unpack(MODEL_HEADER, data, 0)
        if header["magicNumber"] != MAGIC:
            raise Invalid(f"invalid magic: 0x{header['magicNumber']:08x}")
        layout = layout_of_version(header["version"])
        if layout == 0:
            raise Invalid(f"version {header['version']!r} is newer than this reader (layout 3, version 03.xx.xx)")
        fields = MODEL_HEADER_V3 if layout == 3 else MODEL_HEADER
        fixed = struct.calcsize(struct_format(fields))
        if len(data) < fixed:
            raise Invalid("model is shorter than the fixed header")
        header = unpack(fields, data, 0)
        model = {"layout": layout, "version": header["version"], "layers": header["layerNrs"],
                 "in": header["channelsIn"] * header["dimensionInputY"] * header["dimensionInputX"],
                 "out": header["channelsOut"] * header["dimensionOutputY"] * header["dimensionOutputX"],
                 "input_scale": header.get("inputScale", 0.0), "input_zero_point": header.get("inputZeroPoint", 0)}
        descriptor = None
        if layout == 3:
            check_scale(errors, "model input", header["inputScale"], header["inputZeroPoint"])
            if header["flags"] & ~FLAG_PARTITION_IMAGE:
                errors.append(f"unknown flag bits 0x{header['flags']:04x} in the model header")
        layer_count = header["layerNrs"]
        if layer_count == 0 or layer_count > MAX_LAYERS[layout]:
            raise Invalid(f"invalid layer count: {layer_count} (layout {layout} allows 1 to {MAX_LAYERS[layout]})")
        min_header = fixed + layer_count * 4
        if header["headerSize"] < min_header or header["headerSize"] > len(data):
            raise Invalid(f"invalid headerSize: {header['headerSize']}; expected [{min_header}, {len(data)}]")
        if model["in"] == 0 or model["out"] == 0:
            raise Invalid("zero tensor dimension in model header")
        if layout == 3 and header["flags"] & FLAG_PARTITION_IMAGE:
            # A partition image: the descriptor behind the offset table.
            if header["headerSize"] < min_header + 32:
                raise Invalid("headerSize leaves no room for the partition descriptor behind the offset table")
            descriptor = unpack(PARTITION_DESCRIPTOR, data, min_header)
            if descriptor["descriptorBytes"] != 32:
                raise Invalid(f"partition descriptor of unknown size {descriptor['descriptorBytes']}")
            if descriptor["reserved"] != 0:
                errors.append("reserved field of the partition descriptor must be zero")
            if not descriptor["firstLayer"] < descriptor["lastLayer"] <= layer_count:
                raise Invalid(f"the partition descriptor names no layer range of the model: [{descriptor['firstLayer']}, {descriptor['lastLayer']})")
            if descriptor["trainableOffset"] + descriptor["trainableBytes"] > descriptor["completeTrainableBytes"]:
                raise Invalid("the trainable window of the partition descriptor lies outside the complete trainable image")
            if trainable_size is not None and trainable_size != descriptor["trainableBytes"]:
                raise Invalid(f"the trainable image ({trainable_size} bytes) does not belong to this partition image "
                              f"({descriptor['trainableBytes']} bytes in the partition descriptor)")
            model["partition"] = descriptor
        partition = Partition(descriptor, trainable_size)
        offsets = list(struct.unpack_from(f"<{layer_count}I", data, fixed))
        for i, offset in enumerate(offsets):
            if offset < header["headerSize"] or offset >= len(data):
                raise Invalid(f"layer {i} offset {offset} outside model image")
            if i and offset <= offsets[i - 1]:
                raise Invalid(f"layer {i} offset is not strictly increasing")
        for i, offset in enumerate(offsets):
            layers.append(parse_layer(data, trainable_size, layout, i, offset, offsets[i + 1] if i + 1 < layer_count else len(data), errors, partition))
        if errors:
            return model, layers, errors
        if descriptor is not None:
            # The window of the partition: from the first trainable block of its layers to the first one
            # behind them (doc/file_format.md, section 3.3).
            def begin(index: int) -> int:
                if index == 0:
                    return 0
                return min([descriptor["completeTrainableBytes"]] + [offset for layer in layers[index:] for offset, _ in layer["trainable_blocks"]])

            first, last = descriptor["firstLayer"], descriptor["lastLayer"]
            window = (begin(first), begin(last) - begin(first))
            if window[1] < 0:
                errors.append("the trainable image is not stored in the order of the layers")
            elif window != (descriptor["trainableOffset"], descriptor["trainableBytes"]):
                errors.append(f"the trainable window of the partition descriptor {descriptor['trainableOffset']}+{descriptor['trainableBytes']} "
                              f"is not the window of its layers {window[0]}+{window[1]}")
            for layer in layers[first:last]:
                for offset, size in layer["trainable_blocks"]:
                    if offset < descriptor["trainableOffset"] or offset + size > descriptor["trainableOffset"] + descriptor["trainableBytes"]:
                        errors.append(f"layer {layer['index']}: trainable block outside the trainable window of the partition image")

        # Tensor sizes along the predecessor table. Layout 2 never compared the model header with the layers.
        for layer in layers:
            for k, pred in enumerate(layer["predecessors"]):
                expected = layer["second_in"] if k == 1 else layer["in"]
                if pred == "input":
                    if layout == 3 and model["in"] != expected:
                        errors.append(f"layer {layer['index']}: input size {expected} does not match the model input {model['in']}")
                elif layers[pred]["out"] != expected:
                    errors.append(f"layer {layer['index']}: input size {expected} does not match the output {layers[pred]['out']} of layer {pred}")
        if layout == 3 and layers[-1]["out"] != model["out"]:
            errors.append(f"output size {layers[-1]['out']} of the last layer does not match the model output {model['out']}")
    except Invalid as error:
        errors.append(str(error))
    return model, layers, errors


def dump_line(layer: dict) -> str:
    """One line per layer; tests/test_model_format.cpp prints the same from the runtime's LayerInfo."""
    preds = ",".join(str(p) for p in layer["predecessors"])
    params = "-" if layer["params"] is None else ",".join(str(v) for v in layer["params"])
    scale, zero_point, scale_count = layer["quant"]
    line = (f"layer {layer['index']}: id={layer['id']} header={layer['header_bytes']} preds={preds} in={layer['in']} out={layer['out']} "
            f"in2={layer['second_in']} act={layer['activation']} groups={layer['groups']} params={params} "
            f"quant={scale:.9g},{zero_point},{scale_count}")
    if "recurrent" in layer:
        line += " rnn=" + ",".join(str(v) for v in layer["recurrent"])
    return line


def check_complete(model: dict, complete_model: Path | None, complete_trainable: Path | None) -> list[str]:
    """A partition image against the complete images it names: sizes and CRC-32."""
    descriptor = model.get("partition")
    if complete_model is None and complete_trainable is None:
        return []
    if descriptor is None:
        return ["--complete-model and --complete-trainable belong to a partition image; this is a complete image"]
    errors = []
    for path, size_field, crc_field, what in ((complete_model, "completeModelBytes", "completeModelCrc", "model"),
                                               (complete_trainable, "completeTrainableBytes", "completeTrainableCrc", "trainable")):
        if path is None:
            continue
        content = path.read_bytes()
        if (len(content), zlib.crc32(content)) != (descriptor[size_field], descriptor[crc_field]):
            errors.append(f"the partition image was not cut from this complete {what} image ({len(content)} bytes, crc32 {zlib.crc32(content):08x}; "
                          f"the descriptor names {descriptor[size_field]} bytes, crc32 {descriptor[crc_field]:08x})")
    return errors


def validate(model_path: Path, trainable_path: Path | None, dump: bool = False, complete_model: Path | None = None,
             complete_trainable: Path | None = None) -> list[str]:
    data = model_path.read_bytes()
    trainable_size = trainable_path.stat().st_size if trainable_path is not None else None
    model, layers, errors = parse(data, trainable_size)
    partition = model.get("partition")
    image = (f" partition={partition['firstLayer']}..{partition['lastLayer']} complete_model_bytes={partition['completeModelBytes']} "
             f"complete_trainable_bytes={partition['completeTrainableBytes']} trainable_offset={partition['trainableOffset']}") if partition else ""
    print(f"version={model.get('version', b'')!r} layout={model['layout']} layers={model.get('layers', 0)} model_bytes={len(data)} "
          f"trainable_bytes={trainable_size or 0}{image}")
    if not errors:
        errors = check_complete(model, complete_model, complete_trainable)
    if dump and not errors:
        print(f"model: in={model['in']} out={model['out']} input_quant={model['input_scale']:.9g},{model['input_zero_point']}")
        for layer in layers:
            print(dump_line(layer))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--trainable", type=Path)
    parser.add_argument("--dump", action="store_true", help="print one line per layer of a valid model")
    parser.add_argument("--complete-model", type=Path, help="partition image: the complete model image it was cut from")
    parser.add_argument("--complete-trainable", type=Path, help="partition image: the complete trainable image it was cut from")
    args = parser.parse_args()
    errors = validate(args.model, args.trainable, args.dump, args.complete_model, args.complete_trainable)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print("Python validation passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
