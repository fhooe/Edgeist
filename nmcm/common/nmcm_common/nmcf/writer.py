"""Writes a :class:`~nmcm_common.ir.graph.Graph` as NMCF model image plus trainable image.

The format is described in ``doc/file_format.md``. Structure of the model image
(both layouts)::

    model header        fixed fields (layout 2: 36 bytes, layout 3: 44 bytes)
    layer offset table  u32 per layer: file offset of the layer blob
    layer blob 0        layer header | predecessor table (u16 each) | frozen blocks | weight scales
    layer blob 1        ...

Offsets in ``ParamOffsets``:

- ``weightsTrainableOffset``/``biasTrainableOffset`` are byte offsets into the
  trainable image, a separate file that holds nothing but parameter blocks.
- ``weightsFrozenOffset``/``biasFrozenOffset`` and (layout 3)
  ``weightScalesOffset`` are byte offsets from the first byte of the layer
  header, inside the layer blob and behind header and predecessor table.
- An offset of a block that does not exist is 0. The exporter writes no pruning
  or trainable masks, their three offsets are always 0.

Every block starts on a 4-byte boundary and every layer blob is padded to a
multiple of 4 bytes, so blocks are 4-byte aligned in the file as well.

Predecessor table: the writer always writes it. An entry is the ``layerNr`` of
the layer whose output is read. Layer 0 reads the model input and its single
entry is 0; no other layer can read the model input, and a layer with two
inputs cannot be layer 0 (:func:`check_model_input_readers`).

Partition images (``doc/file_format.md`` section 3.3) are the images of one node
of a cluster: :func:`write_partition` cuts the image of a layer range out of the
complete images, :func:`split_model` the images of a whole partition table, and
:func:`join_partitions` puts the complete images together again. The cutting is
byte for byte the one of ``write_partition_image`` in the C++ runtime.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from nmcm_common.ir.graph import Graph, Node, shape_elements, tensor_shape
from nmcm_common.ir.ops import (
    ACTIVATION_IDS,
    ENCODING_IDS,
    KIND_IDS,
    MODEL_INPUT,
    RECURRENT_GATES,
    RUNTIME_BATCHNORM_EPS,
)
from nmcm_common.nmcf.layout import (
    BLOCK_ALIGNMENT,
    DEFAULT_LAYOUT,
    DEFAULT_VERSION,
    IN_LAYER_OFFSETS,
    MAGIC,
    MAX_LAYERS,
    MODEL_FLAG_PARTITION_IMAGE,
    PARAM_OFFSETS,
    PARTITION_DESCRIPTOR,
    FormatError,
    align_up,
    check_layout,
    check_version,
    field_offsets,
    has_field,
    layer_header_fields,
    model_header_fields,
    pack_fields,
    struct_size,
    unpack_fields,
)
from nmcm_common.numeric import float32_to_float16_bits

#: Accepted values of :attr:`WriterOptions.param_encoding`.
PARAM_ENCODINGS = ("float32", "float16")

#: Accepted values of :attr:`WriterOptions.frozen_placement`.
FROZEN_PLACEMENTS = ("trainable", "model")

#: Predecessor entry of layer 0, which reads the model input (``doc/file_format.md`` section 8).
FIRST_LAYER_PREDECESSOR = 0


@dataclass
class WriterOptions:
    """Settings of :func:`write_model`."""

    #: 3 (default) or 2.
    layout: int = DEFAULT_LAYOUT
    #: Content of the ``version`` field (``MM.mm.pp``); ``None`` selects ``03.00.00`` or ``02.00.00``.
    version: str | None = None
    #: Encoding of float parameter blocks: ``float32`` (default) or ``float16`` (rounded like the
    #: runtime does it, exact halves away from zero). int8 weights of a quantised layer are always
    #: stored as int8 and their bias as float32.
    param_encoding: str = "float32"
    #: Where parameter tensors that are not trainable go. ``trainable`` (default): into the
    #: trainable image like all others; which layers are trained on the device is then chosen
    #: with the runtime's ``TrainingConfig`` alone. ``model``: into the layer blob (frozen
    #: blocks). The runtime reads such a block in place from the model image, gives it no
    #: gradient and no optimizer state, and keeps it out of the trainable image, the SRAM copy
    #: and the checkpoints (``doc/quantisation.md``, section 5).
    frozen_placement: str = "trainable"


@dataclass
class ModelImages:
    """Result of :func:`write_model` and :func:`write_partition`."""

    model: bytes
    trainable: bytes
    layout: int
    version: str
    #: Things the writer had to decide or adjust, one line each.
    notes: list[str] = field(default_factory=list)
    #: ``(first, last)`` of a partition image: it holds the parameters of the layers ``[first, last)``.
    #: ``None`` for the complete images.
    partition: tuple[int, int] | None = None


@dataclass
class _Block:
    values: np.ndarray
    encoding: str
    trainable: bool


def _encode(values: np.ndarray, encoding: str, what: str) -> bytes:
    flat = np.asarray(values).reshape(-1)
    if encoding == "int8":
        if flat.dtype != np.int8:
            raise FormatError(f"{what}: int8 block needs int8 data")
        return flat.tobytes()
    if flat.dtype == np.int8:
        raise FormatError(f"{what}: int8 data cannot be stored as {encoding}")
    if encoding == "float32":
        return flat.astype("<f4").tobytes()
    if encoding == "float16":
        # Rounded like the runtime's float32_to_float16_bits: exact halves away from zero.
        bits = float32_to_float16_bits(flat.astype(np.float32))
        if np.any(((bits & 0x7FFF) == 0x7C00) & np.isfinite(flat)):
            raise FormatError(f"{what}: values exceed the float16 range")
        return bits.astype("<u2").tobytes()
    raise FormatError(f"{what}: parameter encoding '{encoding}' cannot be written")


def stored_batchnorm_variance(node: Node) -> np.ndarray:
    """Running variance of a BatchNorm node as it is stored (float32).

    The runtime computes ``1 / sqrt(variance + 1e-5)`` and the format has no
    field for eps, so for another eps the variance is shifted by the difference.
    """
    variance = node.params["running_var"].data.astype(np.float64)
    eps = float(node.attrs["eps"])
    if eps != RUNTIME_BATCHNORM_EPS:
        variance = variance + (eps - RUNTIME_BATCHNORM_EPS)
    return variance.astype(np.float32)


def _square(value: Any, what: str, name: str) -> int:
    if value[0] != value[1]:
        raise FormatError(f"{what}: {name} must be the same in both directions (the header has one field), got {value}")
    return int(value[0])


def _blocks(node: Node, options: WriterOptions, what: str, notes: list[str]) -> tuple[_Block | None, _Block | None]:
    """Weights block and bias block of a node as the runtime expects them."""
    encoding = options.param_encoding
    if node.kind in ("Linear", "Conv2d"):
        weight = node.params["weight"]
        quantized = weight.data.dtype == np.int8
        outputs = weight.data.shape[0]
        if "bias" in node.params:
            bias_values, bias_trainable = node.params["bias"].data, node.params["bias"].trainable
        else:
            bias_values, bias_trainable = np.zeros(outputs, dtype=np.float32), False
            notes.append(f"{what}: the model has no bias here; a zero bias was written because the format needs one")
        return (
            _Block(weight.data, "int8" if quantized else encoding, weight.trainable),
            _Block(bias_values, "float32" if quantized else encoding, bias_trainable),
        )
    if node.kind in ("BatchNorm1d", "BatchNorm2d"):
        gamma, beta = node.params["weight"], node.params["bias"]
        variance = stored_batchnorm_variance(node)
        eps = float(node.attrs["eps"])
        if eps != RUNTIME_BATCHNORM_EPS:
            notes.append(
                f"{what}: eps is {eps:g} but the runtime always uses {RUNTIME_BATCHNORM_EPS:g}; "
                f"the stored running variance was shifted by {eps - RUNTIME_BATCHNORM_EPS:g} so the result is the same"
            )
        weights = np.concatenate([gamma.data, node.params["running_mean"].data]).astype(np.float32)
        bias = np.concatenate([beta.data, variance]).astype(np.float32)
        return _Block(weights, encoding, gamma.trainable), _Block(bias, encoding, beta.trainable)
    if node.kind in RECURRENT_GATES:
        w_ih, w_hh = node.params["weight_ih_l0"], node.params["weight_hh_l0"]
        b_ih, b_hh = node.params["bias_ih_l0"], node.params["bias_hh_l0"]
        if options.frozen_placement == "model":
            if w_ih.trainable != w_hh.trainable or b_ih.trainable != b_hh.trainable:
                raise FormatError(
                    f"{what}: weight_ih/weight_hh (and bias_ih/bias_hh) share one block and must both be "
                    "trainable or both be frozen"
                )
        weights = np.concatenate([w_ih.data.reshape(-1), w_hh.data.reshape(-1)])
        bias = np.concatenate([b_ih.data.reshape(-1), b_hh.data.reshape(-1)])
        return (
            _Block(weights, encoding, w_ih.trainable or w_hh.trainable),
            _Block(bias, encoding, b_ih.trainable or b_hh.trainable),
        )
    return None, None


def _header_values(graph: Graph, index: int, node: Node, layout: int, what: str) -> dict[str, Any]:
    """Kind-specific header fields (without prefix, parameter counts, offsets and trailer)."""
    in_shape = graph.shape_of(node.inputs[0])
    out_shape = node.output_shape
    kind = node.kind
    if kind == "Linear":
        return {"dimensionInputX": in_shape[0], "dimensionOutputX": out_shape[0]}
    if kind == "Conv2d":
        weight = node.params["weight"].data
        return {
            "dimensionInputX": in_shape[2],
            "dimensionInputY": in_shape[1],
            "dimensionOutputX": out_shape[2],
            "dimensionOutputY": out_shape[1],
            "channelsIn": in_shape[0],
            "channelsOut": out_shape[0],
            "kernelSize": [weight.shape[2], weight.shape[3]],
            "padding": list(node.attrs["padding"]),
            "stride": list(node.attrs["stride"]),
            "dilation": list(node.attrs["dilation"]),
            "groups": node.attrs["groups"],
        }
    if kind == "MaxPool2d":
        return {
            "dimensionInputX": in_shape[2],
            "dimensionInputY": in_shape[1],
            "dimensionOutputX": out_shape[2],
            "dimensionOutputY": out_shape[1],
            "channelsIn": in_shape[0],
            "channelsOut": out_shape[0],
            "kernelSize": _square(node.attrs["kernel_size"], what, "kernel_size"),
            "padding": _square(node.attrs["padding"], what, "padding"),
            "stride": _square(node.attrs["stride"], what, "stride"),
            "dilation": _square(node.attrs["dilation"], what, "dilation"),
        }
    if kind == "AdaptiveAvgPool1d":
        return {
            "dimensionInputX": in_shape[1],
            "dimensionOutputX": out_shape[1],
            "channelsIn": in_shape[0],
            "channelsOut": out_shape[0],
        }
    if kind == "AdaptiveAvgPool2d":
        return {
            "dimensionInputX": in_shape[2],
            "dimensionInputY": in_shape[1],
            "dimensionOutputX": out_shape[2],
            "dimensionOutputY": out_shape[1],
            "channelsIn": in_shape[0],
            "channelsOut": out_shape[0],
        }
    if kind == "BatchNorm1d":
        return {"dimensionInputX": in_shape[0], "dimensionOutputX": out_shape[0]}
    if kind == "BatchNorm2d":
        elements = shape_elements(in_shape)
        return {
            "dimensionInputX": elements,
            "dimensionOutputX": elements,
            "channelsIn": in_shape[0],
            "channelsOut": out_shape[0],
        }
    if kind == "Dropout":
        elements = shape_elements(in_shape)
        return {"dimensionInputX": elements, "dimensionOutputX": elements, "dropoutRate": node.attrs["p"]}
    if kind in ("Add", "Mul"):
        return {
            "dimensionInputX": shape_elements(in_shape),
            "dimensionInput2X": shape_elements(graph.shape_of(node.inputs[1])),
            "channels": tensor_shape(out_shape)[0],
            "reserved": 0,
        }
    if kind in RECURRENT_GATES:
        if node.attrs["num_layers"] != 1:
            raise FormatError(
                f"{what}: the format holds single recurrent layers; run the split pass "
                "(split_stacked_recurrent) on stacked layers first"
            )
        return {
            "inputSize": node.attrs["input_size"],
            "hiddenSize": node.attrs["hidden_size"],
            "timeSteps": in_shape[0],
            "flags": 1 if node.attrs["return_sequences"] else 0,
            "reserved": 0,
        }
    # Flatten, Softmax and the standalone activations share the unary header.
    elements = shape_elements(in_shape)
    return {"dimensionInputX": elements, "dimensionOutputX": elements}


def check_model_input_readers(graph: Graph) -> None:
    """Raises :class:`FormatError` unless layer 0, and only layer 0, reads the model input once.

    A predecessor entry of the model format is the number of an earlier layer;
    there is no value for "the model input". Layer 0 reads it by definition, so
    a model in which a later layer needs the input as well (a skip connection
    that starts at the model input) or whose first layer has two inputs cannot
    be written.
    """
    for index, node in enumerate(graph.nodes):
        what = graph.describe(index)
        if index == 0 and len(node.inputs) != 1:
            raise FormatError(
                f"{what} is the first layer and has {len(node.inputs)} inputs: the first layer of a model reads "
                "the model input and cannot be a layer with two inputs (doc/file_format.md, section 8)"
            )
        if index != 0 and MODEL_INPUT in node.inputs:
            raise FormatError(
                f"{what} reads the model input, but in the model format only layer 0 can: a predecessor entry "
                "is the number of an earlier layer and there is no value for the model input "
                "(doc/file_format.md, section 8). A branch that starts at the model input cannot be exported; "
                "the model needs one first layer that every branch starts from"
            )


def _predecessors(index: int, node: Node, what: str) -> list[int]:
    """The predecessor table of a layer; :func:`check_model_input_readers` has passed."""
    table = [FIRST_LAYER_PREDECESSOR if source == MODEL_INPUT else source for source in node.inputs]
    for value in table:
        if not (0 <= value <= 0xFFFF and (index == 0 or value < index)):
            raise FormatError(f"{what}: predecessor {value} is not the number of an earlier layer")
    return table


def _check_layout2(graph: Graph, index: int, node: Node, what: str) -> None:
    hint = "; use layout 3"
    if node.activation != "None":
        raise FormatError(f"{what}: layout 2 has no fused activation{hint} or keep the activation as its own layer")
    if node.is_quantized():
        raise FormatError(f"{what}: layout 2 cannot carry quantisation scales{hint}")
    if node.kind == "Conv2d" and node.attrs["groups"] > 0xFF:
        raise FormatError(f"{what}: groups = {node.attrs['groups']} needs the 16-bit field of layout 3")
    if node.inputs != [index - 1]:
        raise FormatError(f"{what}: layout 2 holds plain chains of layers only{hint}")


def write_model(graph: Graph, options: WriterOptions | None = None) -> ModelImages:
    """Encodes ``graph`` and returns the model image and the trainable image."""
    options = options or WriterOptions()
    layout = check_layout(options.layout)
    version = check_version(options.version or DEFAULT_VERSION[layout], layout)
    if options.param_encoding not in PARAM_ENCODINGS:
        raise FormatError(f"param_encoding must be one of {PARAM_ENCODINGS}, got {options.param_encoding!r}")
    if options.frozen_placement not in FROZEN_PLACEMENTS:
        raise FormatError(f"frozen_placement must be one of {FROZEN_PLACEMENTS}, got {options.frozen_placement!r}")
    graph.validate()
    check_model_input_readers(graph)
    count = len(graph.nodes)
    if count > MAX_LAYERS[layout]:
        raise FormatError(f"the model has {count} layers, layout {layout} allows {MAX_LAYERS[layout]}")
    if layout == 2 and graph.input_scale != 0.0:
        raise FormatError("layout 2 cannot carry an input scale; use layout 3")

    notes: list[str] = []
    trainable = bytearray()
    blobs: list[bytes] = []
    frozen_in_trainable = 0
    for index, node in enumerate(graph.nodes):
        what = graph.describe(index)
        fields = layer_header_fields(node.kind, layout)
        if layout == 2:
            _check_layout2(graph, index, node, what)
        values: dict[str, Any] = {"id": KIND_IDS[node.kind], "layerNr": index, "predecessorNr": len(node.inputs)}
        values.update(_header_values(graph, index, node, layout, what))
        predecessors = _predecessors(index, node, what)
        header_size = struct_size(fields)
        blob = bytearray(header_size)
        for value in predecessors:
            blob += int(value).to_bytes(2, "little")

        weights, bias = _blocks(node, options, what, notes)
        if weights is not None and bias is not None:
            for offset_field in PARAM_OFFSETS:
                values[offset_field.name] = 0
            values["dataEncoding"] = ENCODING_IDS[weights.encoding]
            if has_field(fields, "biasEncoding"):
                values["biasEncoding"] = ENCODING_IDS[bias.encoding]
            elif bias.encoding != weights.encoding:
                raise FormatError(f"{what}: this header has no biasEncoding, weights and bias must share an encoding")
            for block, prefix in ((weights, "weights"), (bias, "bias")):
                data = _encode(block.values, block.encoding, what)
                elements = int(np.asarray(block.values).size)
                in_trainable = block.trainable or options.frozen_placement == "trainable"
                if in_trainable:
                    trainable += b"\x00" * (align_up(len(trainable)) - len(trainable))
                    values[f"{prefix}TrainableOffset"] = len(trainable)
                    trainable += data
                    frozen_in_trainable += 0 if block.trainable else 1
                else:
                    blob += b"\x00" * (align_up(len(blob)) - len(blob))
                    values[f"{prefix}FrozenOffset"] = len(blob)
                    blob += data
                values[f"{prefix}AmountTrainable"] = elements if in_trainable else 0
                values[f"{prefix}AmountFrozen"] = 0 if in_trainable else elements

        if has_field(fields, "activation"):
            values["activation"] = ACTIVATION_IDS[node.activation]
        if layout == 3:
            values["outputScale"] = float(np.float32(node.output_scale))
            values["outputZeroPoint"] = int(node.output_zero_point)
            values["weightScaleCount"] = 0
            values["weightScalesOffset"] = 0
            if node.weight_scales is not None:
                # In the layer blob, behind header, predecessor table and frozen blocks.
                scales = np.asarray(node.weight_scales, dtype=np.float32)
                values["weightScaleCount"] = int(scales.size)
                blob += b"\x00" * (align_up(len(blob)) - len(blob))
                values["weightScalesOffset"] = len(blob)
                blob += scales.astype("<f4").tobytes()

        blob[0:header_size] = pack_fields(fields, values, what)
        blob += b"\x00" * (align_up(len(blob)) - len(blob))
        blobs.append(bytes(blob))

    header_fields = model_header_fields(layout)
    header_size = struct_size(header_fields) + 4 * count
    in_c, in_h, in_w = tensor_shape(graph.input_shape)
    out_c, out_h, out_w = tensor_shape(graph.output_shape)
    header: dict[str, Any] = {
        "headerSize": header_size,
        "magicNumber": MAGIC,
        "version": list(version.encode("ascii")),
        "layerNrs": count,
        "channelsIn": in_c,
        "dimensionInputX": in_w,
        "dimensionInputY": in_h,
        "channelsOut": out_c,
        "dimensionOutputX": out_w,
        "dimensionOutputY": out_h,
    }
    if layout == 3:
        header["inputScale"] = float(np.float32(graph.input_scale))
        header["inputZeroPoint"] = int(graph.input_zero_point)
        header["flags"] = 0
    model = bytearray(pack_fields(header_fields, header, "model header"))
    offset = header_size
    for blob in blobs:
        if offset > 0xFFFFFFFF:
            raise FormatError("the model image is larger than 4 GiB")
        model += offset.to_bytes(4, "little")
        offset += len(blob)
    for blob in blobs:
        model += blob
    if len(trainable) > 0xFFFFFFFF:
        raise FormatError("the trainable image is larger than 4 GiB")
    assert header_size % BLOCK_ALIGNMENT == 0 and len(model) == offset
    if frozen_in_trainable:
        notes.append(
            f"{frozen_in_trainable} parameter block(s) that are not trainable in the source model were stored in "
            "the trainable image (frozen_placement = trainable); which layers are trained on the device is "
            "selected by the runtime's TrainingConfig"
        )
    return ModelImages(bytes(model), bytes(trainable), layout, version, notes)


# --- Partition images (doc/file_format.md, section 3.3) -------------------------------------------


def _decoded(model: bytes, trainable: bytes):
    # The reader imports nothing from this module; imported here to keep the module order of the package.
    from nmcm_common.nmcf.reader import read_model  # pylint: disable=import-outside-toplevel

    return read_model(model, trainable)


def write_partition(model: bytes, trainable: bytes, first: int, last: int | None = None) -> ModelImages:
    """Cuts the partition image of the layers ``[first, last)`` out of complete layout-3 images.

    ``last`` ``None`` means through the last layer. The result holds

    - the model header with flag bit 0 and the ``headerSize`` of header, offset table and
      partition descriptor; the descriptor (:data:`PARTITION_DESCRIPTOR`) behind the offset table;
    - every layer of the partition as it is in the complete image, padded with zeros to a
      multiple of 4 bytes;
    - every other layer as its header and its predecessor table, padded with zeros to a
      multiple of 4 bytes, with the offsets into the bytes of the layer
      (:data:`IN_LAYER_OFFSETS`) set to 0;
    - as trainable image the window of the partition in the complete trainable image
      (:func:`nmcm_common.nmcf.reader.trainable_window`).

    Raises :class:`FormatError` for a layout-2 image, a partition image, a range that is
    empty, lies outside the model or begins or ends inside a skip connection, and for a
    trainable image whose blocks are not stored in the order of their layers.
    """
    from nmcm_common.nmcf.reader import _trainable_blocks, trainable_window, valid_cuts  # pylint: disable=import-outside-toplevel

    model, trainable = bytes(model), bytes(trainable)
    decoded = _decoded(model, trainable)
    if decoded.layout != 3:
        raise FormatError("a partition image needs layout 3: its model header has the flags field")
    if decoded.partition is not None:
        raise FormatError("the model image is a partition image already: partition images are cut out of the complete image")
    count = len(decoded.layers)
    last = count if last is None else last
    if not 0 <= first < last <= count:
        raise FormatError(f"a partition is a non-empty layer range inside the model, not [{first}, {last}) of {count} layers")
    cuts = {0, count, *valid_cuts(decoded)}
    if first not in cuts or last not in cuts:
        raise FormatError(f"a partition image cannot begin or end inside a skip connection: [{first}, {last})")
    try:
        window, window_bytes = trainable_window(decoded, first, last)
    except FormatError:
        window, window_bytes = 0, -1
    for layer in decoded.layers:
        own = first <= layer.index < last
        for start, size in _trainable_blocks(layer):
            inside = window <= start and start + size <= window + window_bytes
            outside = start + size <= window or start >= window + window_bytes
            if (own and not inside) or (not own and not outside):
                raise FormatError(
                    "the trainable image is not stored in the order of the layers: "
                    f"the blocks of the layers [{first}, {last}) are not one range of it"
                )

    header_fields = model_header_fields(3)
    table_end = struct_size(header_fields) + 4 * count
    header_size = table_end + struct_size(PARTITION_DESCRIPTOR)
    offsets: list[int] = []
    body = bytearray()
    for layer in decoded.layers:
        offsets.append(header_size + len(body))
        blob = model[layer.offset : layer.offset + layer.size]
        if first <= layer.index < last:
            body += blob
        else:
            kept = bytearray(blob[: layer.header_size + 2 * layer.fields["predecessorNr"]])
            positions = field_offsets(layer_header_fields(layer.kind, 3))
            for name in IN_LAYER_OFFSETS:
                if name in positions:
                    kept[positions[name] : positions[name] + 4] = bytes(4)
            body += kept
        body += bytes(align_up(len(body)) - len(body))
    if header_size + len(body) > 0xFFFFFFFF:
        raise FormatError("the partition image would be larger than 4 GiB")

    header = unpack_fields(header_fields, model, 0, "model header")
    header["headerSize"] = header_size
    header["flags"] |= MODEL_FLAG_PARTITION_IMAGE
    descriptor = {
        "descriptorBytes": struct_size(PARTITION_DESCRIPTOR),
        "firstLayer": first,
        "lastLayer": last,
        "reserved": 0,
        "completeModelBytes": len(model),
        "completeModelCrc": zlib.crc32(model),
        "completeTrainableBytes": len(trainable),
        "completeTrainableCrc": zlib.crc32(trainable),
        "trainableOffset": window,
        "trainableBytes": window_bytes,
    }
    image = (
        pack_fields(header_fields, header, "model header")
        + b"".join(offset.to_bytes(4, "little") for offset in offsets)
        + pack_fields(PARTITION_DESCRIPTOR, descriptor, "partition descriptor")
        + bytes(body)
    )
    window_image = trainable[window : window + window_bytes]
    written = _decoded(image, window_image)
    if written.partition is None or (written.partition["firstLayer"], written.partition["lastLayer"]) != (first, last):
        raise FormatError("the partition image that was cut does not read back")
    note = (
        f"partition image of the layers [{first}, {last}) of {count}: model image {len(image)} bytes, "
        f"trainable image {len(window_image)} bytes (bytes {window} to {window + window_bytes} of the complete one)"
    )
    return ModelImages(image, window_image, 3, decoded.version, [note], (first, last))


def split_model(model: bytes, trainable: bytes, starts: list[int]) -> list[ModelImages]:
    """The partition images of a partition table: node ``k`` holds the layers ``[starts[k], starts[k + 1])``.

    ``starts`` begins with 0 and lists the first layer of every node; the last node holds the
    layers through the last one. The trainable images of the nodes, one behind the other, are
    the complete trainable image.
    """
    if not starts or starts[0] != 0 or any(b <= a for a, b in zip(starts, starts[1:])):
        raise FormatError(f"a partition table starts at layer 0 and lists increasing first layers, not {starts}")
    ends = list(starts[1:]) + [None]
    return [write_partition(model, trainable, first, last) for first, last in zip(starts, ends)]


def join_partitions(parts: list[ModelImages] | list[tuple[bytes, bytes]]) -> ModelImages:
    """The complete images again, from the partition images of a whole partition table.

    The layers come from the images that hold their parameters, the trainable image is the
    trainable images of the nodes one behind the other. Raises :class:`FormatError` when the
    images do not form one table of one model, or when the result is not the complete images
    the partition descriptors name (sizes and CRC-32): cutting and joining is lossless for
    images that :func:`write_model` wrote.
    """
    pairs = [(part.model, part.trainable) if isinstance(part, ModelImages) else (bytes(part[0]), bytes(part[1])) for part in parts]
    if not pairs:
        raise FormatError("no partition images to join")
    decoded = [_decoded(model, trainable) for model, trainable in pairs]
    if any(item.partition is None for item in decoded):
        raise FormatError("only partition images can be joined")
    order = sorted(range(len(decoded)), key=lambda index: decoded[index].partition["firstLayer"])
    count = len(decoded[0].layers)
    reference = decoded[0].partition
    identity = ("completeModelBytes", "completeModelCrc", "completeTrainableBytes", "completeTrainableCrc")
    expected_first = 0
    for index in order:
        descriptor = decoded[index].partition
        if len(decoded[index].layers) != count or any(descriptor[key] != reference[key] for key in identity):
            raise FormatError("the partition images belong to different models")
        if descriptor["firstLayer"] != expected_first:
            raise FormatError("the partition images do not cover the model without gaps or overlaps")
        expected_first = descriptor["lastLayer"]
    if expected_first != count:
        raise FormatError("the partition images do not cover the model up to its last layer")

    header_fields = model_header_fields(3)
    header_size = struct_size(header_fields) + 4 * count
    owner = {}
    for index in order:
        for layer in range(decoded[index].partition["firstLayer"], decoded[index].partition["lastLayer"]):
            owner[layer] = index
    offsets: list[int] = []
    body = bytearray()
    for layer in range(count):
        source = decoded[owner[layer]].layers[layer]
        offsets.append(header_size + len(body))
        body += pairs[owner[layer]][0][source.offset : source.offset + source.size]
    header = unpack_fields(header_fields, pairs[0][0], 0, "model header")
    header["headerSize"] = header_size
    header["flags"] &= ~MODEL_FLAG_PARTITION_IMAGE
    model = pack_fields(header_fields, header, "model header") + b"".join(offset.to_bytes(4, "little") for offset in offsets) + bytes(body)
    trainable = b"".join(pairs[index][1] for index in order)
    if (len(model), zlib.crc32(model)) != (reference["completeModelBytes"], reference["completeModelCrc"]):
        raise FormatError("the joined model image is not the complete model image the partition descriptors name")
    if (len(trainable), zlib.crc32(trainable)) != (reference["completeTrainableBytes"], reference["completeTrainableCrc"]):
        raise FormatError("the joined trainable image is not the complete trainable image the partition descriptors name")
    return ModelImages(model, trainable, 3, decoded[0].version, [f"joined from {len(pairs)} partition images"])
