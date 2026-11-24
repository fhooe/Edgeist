"""Small model images that probe the rules of ``doc/file_format.md`` one at a time.

Every case is a model image (plus trainable image) that is either valid or
breaks exactly one rule. Three readers have to agree on each of them:

- the exporter's reader (``test_format_rules.py``),
- ``tools/validate_model.py`` (``test_validate_model_tool.py``),
- the C++ reader (``make_crosscheck_cases.py`` writes the cases next to the
  cross-check models and ``tests/test_exporter_crosscheck.cpp`` validates them).

Images without parameters are put together field by field with
:func:`layer`/:func:`image`; images with parameter blocks are written by the
exporter and then changed with :class:`Patch`.
"""

from __future__ import annotations

import os
import struct
import sys
from dataclasses import dataclass
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import support  # noqa: E402
from nmcm_common.ir import ID_KINDS, KIND_IDS, MODEL_INPUT, Graph  # noqa: E402
from nmcm_common.nmcf import (  # noqa: E402
    DEFAULT_VERSION,
    MAGIC,
    PARTITION_DESCRIPTOR,
    WriterOptions,
    field_offsets,
    layer_header_fields,
    model_header_fields,
    struct_format,
    struct_size,
    write_model,
    write_partition,
)
from nmcm_common.nmcf.layout import pack_fields  # noqa: E402


@dataclass
class FormatCase:
    name: str
    layout: int
    valid: bool
    model: bytes
    trainable: bytes = b""
    #: For an invalid image: regular expression that the message of the exporter's reader matches.
    message: str = ""


def layer(
    layout: int, kind: str, index: int, table: list[int] | None = None, extra: bytes = b"", **values: Any
) -> bytes:
    """Bytes of one layer: header (fields not given are 0), predecessor table and ``extra`` bytes.

    Without ``table`` the layer gets what a writer writes for a chain: ``[0]``
    for layer 0 and ``[index - 1]`` otherwise.
    """
    fields = layer_header_fields(kind, layout)
    table = ([0] if index == 0 else [index - 1]) if table is None else table
    full: dict[str, Any] = {item.name: ([0] * item.count if item.count != 1 else 0) for item in fields}
    full.update(id=KIND_IDS[kind], layerNr=index, predecessorNr=len(table))
    full.update(values)
    return pack_fields(fields, full, kind) + b"".join(int(entry).to_bytes(2, "little") for entry in table) + extra


def image(layout: int, layers: list[bytes], inputs: int, outputs: int, **header: Any) -> bytes:
    """A model image of ``layers`` whose model header describes vectors of ``inputs`` and ``outputs`` values."""
    fields = model_header_fields(layout)
    size = struct_size(fields) + 4 * len(layers)
    values: dict[str, Any] = {item.name: 0 for item in fields}
    values.update(
        headerSize=size,
        magicNumber=MAGIC,
        version=list(DEFAULT_VERSION[layout].encode("ascii")),
        layerNrs=len(layers),
        channelsIn=1,
        dimensionInputX=inputs,
        dimensionInputY=1,
        channelsOut=1,
        dimensionOutputX=outputs,
        dimensionOutputY=1,
    )
    values.update(header)
    data = bytearray(pack_fields(fields, values, "model header"))
    offset = size
    for blob in layers:
        data += offset.to_bytes(4, "little")
        offset += len(blob)
    return bytes(data + b"".join(layers))


def unary(layout: int, kind: str, index: int, elements: int, table: list[int] | None = None, **values: Any) -> bytes:
    return layer(layout, kind, index, table, dimensionInputX=elements, dimensionOutputX=elements, **values)


def binary(
    layout: int, kind: str, index: int, table: list[int], elements: int, second: int, channels: int, **values: Any
) -> bytes:
    return layer(
        layout, kind, index, table, dimensionInputX=elements, dimensionInput2X=second, channels=channels, **values
    )


class Patch:
    """A model image written by the exporter whose header fields can be overwritten by name."""

    def __init__(self, graph: Graph | None, layout: int = 3, **options: Any):
        if graph is not None:
            images = write_model(graph, WriterOptions(layout=layout, **options))
            self._load(images.model, images.trainable, layout)

    def _load(self, model: bytes, trainable: bytes, layout: int) -> None:
        self.layout = layout
        self.model = bytearray(model)
        self.trainable = trainable
        fixed = struct_size(model_header_fields(layout))
        count = struct.unpack_from("<H", self.model, 14)[0]
        self.offsets = list(struct.unpack_from(f"<{count}I", self.model, fixed))

    @classmethod
    def of_images(cls, model: bytes, trainable: bytes, layout: int = 3) -> "Patch":
        patch = cls(None, layout)
        patch._load(model, trainable, layout)
        return patch

    def set_descriptor(self, **values: Any) -> "Patch":
        """Overwrites fields of the partition descriptor of a partition image."""
        position = struct_size(model_header_fields(self.layout)) + 4 * len(self.offsets)
        positions = field_offsets(PARTITION_DESCRIPTOR)
        for name, value in values.items():
            item = next(item for item in PARTITION_DESCRIPTOR if item.name == name)
            struct.pack_into(struct_format([item]), self.model, position + positions[name], value)
        return self

    def get_descriptor(self, name: str) -> Any:
        position = struct_size(model_header_fields(self.layout)) + 4 * len(self.offsets)
        item = next(item for item in PARTITION_DESCRIPTOR if item.name == name)
        return struct.unpack_from(struct_format([item]), self.model, position + field_offsets(PARTITION_DESCRIPTOR)[name])[0]

    def _field(self, index: int, name: str) -> tuple[int, str]:
        fields = layer_header_fields(ID_KINDS[self.model[self.offsets[index]]], self.layout)
        item = next(item for item in fields if item.name == name)
        return self.offsets[index] + field_offsets(fields)[name], struct_format([item])

    def get(self, index: int, name: str) -> Any:
        offset, fmt = self._field(index, name)
        return struct.unpack_from(fmt, self.model, offset)[0]

    def set(self, index: int, **values: Any) -> "Patch":
        for name, value in values.items():
            offset, fmt = self._field(index, name)
            struct.pack_into(fmt, self.model, offset, value)
        return self

    def set_header(self, **values: Any) -> "Patch":
        fields = model_header_fields(self.layout)
        for name, value in values.items():
            item = next(item for item in fields if item.name == name)
            struct.pack_into(struct_format([item]), self.model, field_offsets(fields)[name], value)
        return self

    def get_header(self, name: str) -> Any:
        fields = model_header_fields(self.layout)
        item = next(item for item in fields if item.name == name)
        return struct.unpack_from(struct_format([item]), self.model, field_offsets(fields)[name])[0]

    def header_bytes(self, index: int) -> int:
        return struct_size(layer_header_fields(ID_KINDS[self.model[self.offsets[index]]], self.layout))

    def case(self, name: str, valid: bool, message: str = "") -> FormatCase:
        return FormatCase(name, self.layout, valid, bytes(self.model), self.trainable, message)


def _frozen(graph: Graph) -> Graph:
    for node in graph.nodes:
        for param in node.params.values():
            param.trainable = False
    return graph


def _linear(layout: int = 3) -> Patch:
    """One Linear layer (4 -> 3) whose blocks are frozen, i.e. stored in the layer."""
    rng = support.make_rng(700)
    graph = Graph((4,))
    graph.linear(MODEL_INPUT, 0.5 + np.abs(support.weights(rng, 3, 4)), 0.5 + np.abs(support.bias(rng, 3)))
    return Patch(_frozen(graph), layout, frozen_placement="model")


def _batchnorm() -> Patch:
    """One BatchNorm1d layer with frozen blocks; the second half of its bias block is the (positive) variance."""
    rng = support.make_rng(701)
    graph = Graph((3,))
    graph.batch_norm(MODEL_INPUT, *support.batch_norm_params(rng, 3))
    return Patch(_frozen(graph), 3, frozen_placement="model")


def _recurrent(kind: str) -> Patch:
    """One recurrent layer with frozen blocks and a bias of 0.5 everywhere."""
    rng = support.make_rng(702)
    gates = {"LSTM": 4, "GRU": 3}[kind]
    graph = Graph((5, 2))
    half = np.full(gates * 3, 0.5, dtype=np.float32)
    blocks = [support.weights(rng, gates * 3, 2), support.weights(rng, gates * 3, 3), half, half.copy()]
    graph.recurrent(kind, MODEL_INPUT, blocks, hidden_size=3, trainable=False)
    return Patch(graph, 3, frozen_placement="model")


def _partitioned() -> tuple[bytes, bytes]:
    """The complete images of a model with a skip, frozen layers, one with a weight scale, and a trainable head.

    Layers: 0 Linear (frozen, one weight scale), 1 ReLU, 2 Linear (trainable), 3 ReLU, 4 Add (1 + 3),
    5 Linear (trainable), 6 Linear (frozen). Valid cuts: 1, 2, 5, 6.
    """
    rng = support.make_rng(703)
    graph = Graph((4,))
    first = graph.linear(MODEL_INPUT, 0.5 + np.abs(support.weights(rng, 6, 4)), 0.5 + np.abs(support.bias(rng, 6)))
    relu = graph.activation("ReLU", first)
    inner = graph.activation("ReLU", graph.linear(relu, support.weights(rng, 6, 6), support.bias(rng, 6)))
    joined = graph.add(relu, inner)
    head = graph.linear(joined, support.weights(rng, 5, 6), support.bias(rng, 5))
    graph.linear(head, support.weights(rng, 3, 5), support.bias(rng, 3))
    for index in (0, 6):
        for param in graph.nodes[index].params.values():
            param.trainable = False
    patch = Patch(graph, 3, frozen_placement="model")
    # One weight scale for layer 0: its frozen bias values are positive.
    patch.set(0, weightScaleCount=1, weightScalesOffset=patch.get(0, "biasFrozenOffset"))
    return bytes(patch.model), patch.trainable


def partition_cases() -> list[FormatCase]:
    """Partition images (``doc/file_format.md`` section 3.3), valid ones and ones that break one rule."""
    model, trainable = _partitioned()
    cases = [FormatCase("partition_complete_source", 3, True, model, trainable)]
    for first, last in ((0, 1), (0, 2), (1, 2), (2, 5), (5, 6), (6, 7), (2, 7), (0, 7)):
        images = write_partition(model, trainable, first, last)
        cases.append(FormatCase(f"partition_{first}_{last}", 3, True, images.model, images.trainable))

    def part(first: int, last: int) -> Patch:
        images = write_partition(model, trainable, first, last)
        return Patch.of_images(images.model, images.trainable)

    def bad(name: str, patch: Patch, message: str, trainable_image: bytes | None = None) -> None:
        image = patch.trainable if trainable_image is None else trainable_image
        cases.append(FormatCase(f"partition_{name}", 3, False, bytes(patch.model), image, message))

    bad("unknown_flag", part(2, 5).set_header(flags=3), "unknown flag bits")
    bad("descriptor_size", part(2, 5).set_descriptor(descriptorBytes=36), "unknown size")
    bad("descriptor_reserved", part(2, 5).set_descriptor(reserved=1), "reserved field is not zero")
    bad("empty_range", part(2, 5).set_descriptor(lastLayer=2), "names no layer range")
    bad("range_behind_the_model", part(2, 5).set_descriptor(lastLayer=8), "names no layer range")
    window = part(2, 5)
    bad("window_outside", window.set_descriptor(trainableOffset=window.get_descriptor("completeTrainableBytes")), "outside the complete trainable image")
    bad("trainable_of_another_size", part(2, 5), "does not belong to this partition image", trainable)
    no_room = part(2, 5)
    bad("no_room_for_the_descriptor", no_room.set_header(headerSize=no_room.get_header("headerSize") - 4), "no room for the partition descriptor")
    # Layers outside the partition hold no blocks of their own (layer 0: frozen blocks and a weight scale).
    bad("frozen_offset_outside", part(2, 5).set(0, weightsFrozenOffset=4), "holds no blocks of its own")
    bad("mask_offset_outside", part(2, 5).set(0, pruningMaskOffset=4), "holds no blocks of its own")
    bad("scale_offset_outside", part(2, 5).set(0, weightScalesOffset=4), "holds no blocks of its own")
    # ... and their trainable blocks lie in the complete image, outside the window (layer 5 behind [2, 5)).
    bad("block_of_another_node_in_the_window", part(2, 5).set(5, weightsTrainableOffset=0), "lies in the trainable window")
    bad("block_outside_the_complete_image", part(2, 5).set(5, biasTrainableOffset=100000), "outside the complete trainable image")
    # A layer of the partition keeps its trainable blocks in the window.
    shifted = part(5, 6)
    bad("own_block_in_front_of_the_window", shifted.set(5, weightsTrainableOffset=0), "outside")
    longer = part(5, 7)
    longer.set_descriptor(
        trainableBytes=longer.get_descriptor("trainableBytes") + 4, completeTrainableBytes=longer.get_descriptor("completeTrainableBytes") + 8
    )
    bad("window_that_is_not_the_window_of_its_layers", longer, "not the window of its layers", longer.trainable + bytes(4))
    return cases


def format_cases() -> list[FormatCase]:
    cases: list[FormatCase] = []

    def valid(name: str, layout: int, model: bytes) -> None:
        cases.append(FormatCase(name, layout, True, model))

    def invalid(name: str, layout: int, model: bytes, message: str) -> None:
        cases.append(FormatCase(name, layout, False, model, b"", message))

    one = struct.pack("<f", 1.0)

    # --- predecessor table (section 8) -----------------------------------------------------
    valid("tables_written", 3, image(3, [unary(3, "ReLU", 0, 6), unary(3, "Tanh", 1, 6)], 6, 6))
    valid("tables_omitted", 3, image(3, [unary(3, "ReLU", 0, 6, []), unary(3, "Tanh", 1, 6, [])], 6, 6))
    invalid(
        "first_layer_entry_not_zero",
        3,
        image(3, [unary(3, "ReLU", 0, 6, [1]), unary(3, "Tanh", 1, 6)], 6, 6),
        "entry of the first layer must be 0",
    )
    invalid(
        "one_input_two_entries",
        3,
        image(3, [unary(3, "ReLU", 0, 6), unary(3, "Tanh", 1, 6, [0, 0])], 6, 6),
        "at most one predecessor",
    )
    invalid(
        "entry_not_an_earlier_layer",
        3,
        image(3, [unary(3, "ReLU", 0, 6), unary(3, "Tanh", 1, 6, [1])], 6, 6),
        "not an earlier layer",
    )
    invalid(
        "table_truncated",
        3,
        image(
            3,
            [unary(3, "ReLU", 0, 6), layer(3, "Tanh", 1, [], dimensionInputX=6, dimensionOutputX=6, predecessorNr=1)],
            6,
            6,
        ),
        "predecessor table is truncated",
    )
    # layout 2: the entries of layer 0 are not looked at, and the first entry counts when there are more
    valid("l2_first_layer_entries_ignored", 2, image(2, [unary(2, "ReLU", 0, 6, [7, 9]), unary(2, "Tanh", 1, 6)], 6, 6))
    pool2 = layer(2, "AdaptiveAvgPool1d", 1, dimensionInputX=3, dimensionOutputX=1, channelsIn=2, channelsOut=2)
    valid(
        "l2_first_of_two_entries_counts",
        2,
        image(2, [unary(2, "ReLU", 0, 6), pool2, unary(2, "Tanh", 2, 2, [1, 0])], 6, 2),
    )
    invalid(
        "l2_size_along_the_first_entry",
        2,
        image(2, [unary(2, "ReLU", 0, 6), pool2, unary(2, "Tanh", 2, 2, [0, 1])], 6, 2),
        "expects 2 input elements, layer 0",
    )
    invalid(
        "l2_entry_not_an_earlier_layer",
        2,
        image(2, [unary(2, "ReLU", 0, 6), unary(2, "Tanh", 1, 6, [0, 1])], 6, 6),
        "not an earlier layer",
    )

    # --- binary layers (section 6.10) --------------------------------------------------------
    def residual(
        kind: str = "Add", table: list[int] | None = None, second: int = 6, channels: int = 2, **values: Any
    ) -> bytes:
        last = binary(3, kind, 2, [0, 1] if table is None else table, 6, second, channels, **values)
        return image(3, [unary(3, "ReLU", 0, 6), unary(3, "Tanh", 1, 6), last], 6, 6)

    valid("add", 3, residual())
    valid("add_same_source_twice", 3, residual(table=[1, 1]))
    valid("mul_same_size", 3, residual("Mul"))
    pool = layer(3, "AdaptiveAvgPool1d", 1, dimensionInputX=3, dimensionOutputX=1, channelsIn=2, channelsOut=2)
    gate = [unary(3, "ReLU", 0, 6), pool]
    valid("mul_one_value_per_channel", 3, image(3, gate + [binary(3, "Mul", 2, [0, 1], 6, 2, 2)], 6, 6))
    invalid(
        "add_one_value_per_channel",
        3,
        image(3, gate + [binary(3, "Add", 2, [0, 1], 6, 2, 2)], 6, 6),
        "same element count",
    )
    invalid("mul_second_input_size", 3, residual("Mul", second=3), "second input")
    invalid("binary_one_entry", 3, residual(table=[1]), "exactly two predecessors")
    invalid("binary_three_entries", 3, residual(table=[0, 1, 1]), "exactly two predecessors")
    invalid("binary_first_layer", 3, image(3, [binary(3, "Add", 0, [0, 0], 6, 6, 2)], 6, 6), "first layer")
    invalid("binary_channels_do_not_divide", 3, residual(channels=4), "multiple of the channels")
    invalid("binary_channels_zero", 3, residual(channels=0), "multiple of the channels")
    invalid("binary_reserved", 3, residual(reserved=1), "reserved")
    invalid("binary_unknown_activation", 3, residual(activation=7), "unknown activation")
    valid("binary_fused_activation", 3, residual(activation=6))
    invalid(
        "binary_second_source_size", 3, image(3, gate + [binary(3, "Add", 2, [0, 1], 6, 6, 2)], 6, 6), "input elements"
    )
    invalid(
        "l2_binary_id", 2, image(2, [unary(2, "ReLU", 0, 6), layer(2, "ReLU", 1, id=17)], 6, 6), "unsupported layer id"
    )

    # --- scales and zero points (sections 3.1 and 5.2) -----------------------------------------
    def chain(header: dict[str, Any] | None = None, **trailer: Any) -> bytes:
        return image(3, [unary(3, "ReLU", 0, 6, **trailer), unary(3, "Tanh", 1, 6)], 6, 6, **(header or {}))

    valid("output_scale_and_zero_point", 3, chain(outputScale=0.5, outputZeroPoint=-128))
    valid("input_scale_and_zero_point", 3, chain({"inputScale": 1.0, "inputZeroPoint": -128}))
    invalid("output_zero_point_without_scale", 3, chain(outputZeroPoint=5), "outputZeroPoint must be 0 without")
    invalid("output_zero_point_range", 3, chain(outputScale=0.5, outputZeroPoint=128), "not an int8 value")
    invalid("output_scale_negative", 3, chain(outputScale=-0.5), "outputScale must be 0")
    invalid("output_scale_infinite", 3, chain(outputScale=float("inf")), "outputScale must be 0")
    invalid("output_scale_nan", 3, chain(outputScale=float("nan")), "outputScale must be 0")
    invalid("input_zero_point_without_scale", 3, chain({"inputZeroPoint": -128}), "inputZeroPoint must be 0 without")
    invalid("input_zero_point_range", 3, chain({"inputScale": 1.0, "inputZeroPoint": -129}), "not an int8 value")
    invalid("input_scale_negative", 3, chain({"inputScale": -1.0}), "inputScale must be 0")
    invalid("model_header_unknown_flag", 3, chain({"flags": 2}), "unknown flag bits")
    invalid("model_header_partition_flag_without_descriptor", 3, chain({"flags": 1}), "no room for the partition descriptor")

    # --- weight scales (section 5.2) -----------------------------------------------------------
    scaled = unary(3, "ReLU", 0, 6, extra=b"\0\0" + one, weightScaleCount=1, weightScalesOffset=28)
    invalid(
        "weight_scales_without_weights",
        3,
        image(3, [scaled, unary(3, "Tanh", 1, 6)], 6, 6),
        "layer without weights",
    )
    linear = _linear()
    weights_offset, bias_offset = linear.get(0, "weightsFrozenOffset"), linear.get(0, "biasFrozenOffset")
    table_end = linear.header_bytes(0) + 2
    cases.append(linear.case("frozen_blocks", True))
    # The blocks hold positive values, so any of them can stand in for weight scales.
    cases.append(_linear().set(0, weightScaleCount=1, weightScalesOffset=bias_offset).case("linear_one_scale", True))
    cases.append(
        _linear().set(0, weightScaleCount=3, weightScalesOffset=bias_offset).case("linear_scale_per_row", True)
    )
    cases.append(
        _linear()
        .set(0, weightScaleCount=2, weightScalesOffset=bias_offset)
        .case(
            "linear_two_scales_for_three_rows", False, "weightScaleCount must be 0, 1 or the number of output channels"
        )
    )
    cases.append(
        _linear()
        .set(0, weightScaleCount=4, weightScalesOffset=weights_offset)
        .case("linear_scale_per_input", False, "weightScaleCount must be 0, 1 or the number of output channels")
    )
    cases.append(
        _linear()
        .set(0, weightScaleCount=1, weightScalesOffset=table_end - 2)
        .case("weight_scales_overlap_the_table", False, "overlaps the layer header")
    )
    cases.append(
        _linear()
        .set(0, weightScaleCount=3, weightScalesOffset=bias_offset + 4)
        .case("weight_scales_outside_the_layer", False, "outside its storage")
    )
    negative = _linear().set(0, weightScaleCount=3, weightScalesOffset=bias_offset)
    struct.pack_into("<f", negative.model, negative.offsets[0] + bias_offset + 4, -0.25)
    cases.append(negative.case("weight_scale_negative", False, "finite and positive"))
    zero = _linear().set(0, weightScaleCount=1, weightScalesOffset=bias_offset)
    struct.pack_into("<f", zero.model, zero.offsets[0] + bias_offset, 0.0)
    cases.append(zero.case("weight_scale_zero", False, "finite and positive"))
    # One scale for the whole layer is allowed for every layer with weights, a scale per channel only for
    # Linear and Conv2d.
    batchnorm = _batchnorm()
    variance = batchnorm.get(0, "biasFrozenOffset") + 4 * 3
    cases.append(batchnorm.set(0, weightScaleCount=1, weightScalesOffset=variance).case("batchnorm_one_scale", True))
    cases.append(
        _batchnorm()
        .set(0, weightScaleCount=3, weightScalesOffset=variance)
        .case("batchnorm_scale_per_channel", False, "weightScaleCount must be 0, 1 or the number of output channels")
    )
    for kind in ("LSTM", "GRU"):
        recurrent = _recurrent(kind)
        bias = recurrent.get(0, "biasFrozenOffset")
        cases.append(
            recurrent.set(0, weightScaleCount=1, weightScalesOffset=bias).case(f"{kind.lower()}_one_scale", True)
        )
        cases.append(
            _recurrent(kind)
            .set(0, weightScaleCount=3, weightScalesOffset=bias)
            .case(
                f"{kind.lower()}_scale_per_unit",
                False,
                "weightScaleCount must be 0, 1 or the number of output channels",
            )
        )

    # --- frozen blocks (section 5.3) -----------------------------------------------------------
    cases.append(
        _linear().set(0, weightsFrozenOffset=table_end - 1).case("frozen_block_overlaps_the_table", False, "overlaps")
    )
    cases.append(_linear().set(0, biasFrozenOffset=0).case("frozen_block_at_the_layer_start", False, "overlaps"))
    cases.append(
        _linear().set(0, biasFrozenOffset=bias_offset + 4).case("frozen_block_outside_the_layer", False, "outside")
    )
    # layout 2: a frozen block only has to end inside its layer
    cases.append(_linear(2).set(0, biasFrozenOffset=0).case("l2_frozen_block_at_the_layer_start", True))
    cases.append(
        _linear(2)
        .set(0, biasFrozenOffset=_linear(2).get(0, "biasFrozenOffset") + 4)
        .case("l2_frozen_block_outside_the_layer", False, "outside")
    )

    # --- model header against the layers (section 3.1) -------------------------------------------
    two = [unary(3, "ReLU", 0, 6), unary(3, "Tanh", 1, 6)]
    invalid("model_input_size", 3, image(3, two, 7, 6), "input size does not match")
    invalid("model_output_size", 3, image(3, two, 6, 7), "output size does not match")
    two = [unary(2, "ReLU", 0, 6), unary(2, "Tanh", 1, 6)]
    valid("l2_model_sizes_not_compared", 2, image(2, two, 7, 5))
    invalid("l2_model_size_zero", 2, image(2, two, 0, 6), "is zero")

    # --- single headers ----------------------------------------------------------------------
    for kind in ("LSTM", "GRU"):
        name = kind.lower()
        cases.append(_recurrent(kind).case(name, True))
        cases.append(_recurrent(kind).set(0, flags=3).case(f"{name}_unknown_flag", False, "unknown flag bits"))
        cases.append(_recurrent(kind).set(0, reserved=1).case(f"{name}_reserved", False, "reserved"))
    cases.append(_recurrent("LSTM").set(0, timeSteps=0).case("lstm_no_time_steps", False, "must not be zero"))
    # The header of a GRU with the id of an LSTM: the parameter counts are those of three gates.
    cases.append(_recurrent("GRU").set(0, id=19).case("gru_blocks_with_the_lstm_id", False, "weight count"))

    def dropout(rate: float) -> bytes:
        first = layer(3, "Dropout", 0, dimensionInputX=6, dimensionOutputX=6, dropoutRate=rate)
        return image(3, [first, unary(3, "Tanh", 1, 6)], 6, 6)

    valid("dropout_rate_zero", 3, dropout(0.0))
    invalid("dropout_rate_one", 3, dropout(1.0), "dropout rate")
    invalid("dropout_rate_nan", 3, dropout(float("nan")), "dropout rate")
    invalid(
        "unary_changes_the_size",
        3,
        image(3, [layer(3, "ReLU", 0, dimensionInputX=6, dimensionOutputX=5), unary(3, "Tanh", 1, 5)], 6, 5),
        "input and output dimensions must match",
    )
    invalid(
        "pool_changes_the_channels",
        3,
        image(
            3,
            [
                unary(3, "ReLU", 0, 6),
                layer(3, "AdaptiveAvgPool1d", 1, dimensionInputX=3, dimensionOutputX=2, channelsIn=2, channelsOut=3),
            ],
            6,
            6,
        ),
        "channels must match",
    )

    # --- versions (section 2) ------------------------------------------------------------------
    def version(text: bytes, layout: int = 3) -> bytes:
        two = [unary(layout, "ReLU", 0, 6), unary(layout, "Tanh", 1, 6)]
        return image(layout, two, 6, 6, version=list(text))

    valid("version_03_minor_and_patch", 3, version(b"03.07.11"))
    valid("l2_version_placeholder", 2, version(b"00.00.00", 2))
    valid("l2_version_not_digits", 2, version(b"vers. 1\0", 2))
    invalid("version_04", 3, version(b"04.00.00"), "newer")
    invalid("version_99", 3, version(b"99.00.00"), "newer")
    invalid("layout_3_bytes_with_version_02", 3, version(b"02.00.00"), ".")

    cases += partition_cases()

    names = [case.name for case in cases]
    assert len(names) == len(set(names)), "case names must be unique"
    return cases
