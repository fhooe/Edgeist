"""Binary writer: every header is decoded with struct formats written out here from ``doc/file_format.md``.

The formats below do not use ``nmcm_common.nmcf.layout``; they are a second
description of the same layout, written from the tables of
``doc/file_format.md`` (sections 3.1, 5 and 6; layout 2: section 10 and
``runtime/include/edgeist/runtime/model_format.hpp``), so a mistake in the
exporter's tables shows up as a mismatch.
"""

import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import support  # noqa: E402
from nmcm_common.export import ExportOptions, export_graph  # noqa: E402
from nmcm_common.ir import KIND_IDS, MODEL_INPUT, Graph, GraphError, Param  # noqa: E402
from nmcm_common.nmcf import (  # noqa: E402
    FormatError,
    WriterOptions,
    check_version,
    field_offsets,
    kinds_in_layout,
    layer_header_fields,
    layout_from_version,
    model_header_fields,
    struct_size,
    write_model,
)
from nmcm_common.numeric import float32_to_float16  # noqa: E402
from nmcm_common.passes import calibrate, fuse_activations  # noqa: E402

OFFSETS = "7I"  # pruningMask, weightsMask, weightsTrainable, weightsFrozen, biasMask, biasTrainable, biasFrozen
QUANT = "fhHI"  # outputScale, outputZeroPoint, weightScaleCount, weightScalesOffset

MODEL_HEADER = {
    2: "<HI8sHHIIHII",
    3: "<HI8sHHIIHII" + "fhH",  # + inputScale, inputZeroPoint, flags
}
PREFIX = {2: "<BBB", 3: "<BHB"}  # id, layerNr, predecessorNr

# Fields behind the prefix, per layout.
BODY = {
    2: {
        "Linear": "IIB" + "IIHI" + OFFSETS,
        "Conv2d": "IIIIHH" + "2B2B2B2B" + "BB" + "IIHI" + OFFSETS,
        "MaxPool2d": "IIIIHH" + "BBBB",
        "Unary": "II",
        "BatchNorm1d": "IIB" + "IIHI" + OFFSETS,
        "BatchNorm2d": "IIHHB" + "IIHI" + OFFSETS,
        "AdaptiveAvgPool1d": "IIHH",
        "AdaptiveAvgPool2d": "IIIIHH",
        "Dropout": "IIf",
    },
    3: {
        "Linear": "IIB" + "BB" + "IIHI" + OFFSETS + QUANT,
        "Conv2d": "IIIIHH" + "2B2B2B2B" + "HB" + "BB" + "IIHI" + OFFSETS + QUANT,
        "MaxPool2d": "IIIIHH" + "BBBB" + QUANT,
        "Unary": "II" + QUANT,
        "BatchNorm1d": "IIB" + "IIHI" + OFFSETS + QUANT,
        "BatchNorm2d": "IIHHB" + "IIHI" + OFFSETS + QUANT,
        "AdaptiveAvgPool1d": "IIHH" + QUANT,
        "AdaptiveAvgPool2d": "IIIIHH" + QUANT,
        "Dropout": "IIf" + QUANT,
        "Binary": "IIHBB" + QUANT,
        "Recurrent": "HHIBBBB" + "IIII" + OFFSETS + QUANT,
    },
}

# Header sizes in bytes (doc/file_format.md, section 7).
SIZES = {
    2: {"Linear": 54, "Conv2d": 75, "MaxPool2d": 27, "Unary": 11, "BatchNorm1d": 54, "BatchNorm2d": 58,
        "AdaptiveAvgPool1d": 15, "AdaptiveAvgPool2d": 23, "Dropout": 15},
    3: {"Linear": 69, "Conv2d": 91, "MaxPool2d": 40, "Unary": 24, "BatchNorm1d": 67, "BatchNorm2d": 71,
        "AdaptiveAvgPool1d": 28, "AdaptiveAvgPool2d": 36, "Dropout": 28, "Binary": 28, "Recurrent": 72},
}  # fmt: skip

HEADER_OF_ID = {
    1: "Linear", 2: "Unary", 3: "Conv2d", 4: "Dropout", 5: "MaxPool2d", 6: "Unary", 7: "Unary",
    8: "AdaptiveAvgPool1d", 9: "AdaptiveAvgPool2d", 10: "BatchNorm1d", 11: "BatchNorm2d", 12: "Unary",
    13: "Unary", 14: "Unary", 15: "Unary", 16: "Unary", 17: "Binary", 18: "Binary", 19: "Recurrent", 20: "Recurrent",
}  # fmt: skip


class Parsed:
    """A model image split with the formats above."""

    def __init__(self, data: bytes, layout: int):
        self.data = data
        self.layout = layout
        self.header = struct.unpack_from(MODEL_HEADER[layout], data, 0)
        fixed = struct.calcsize(MODEL_HEADER[layout])
        count = self.header[3]
        self.offsets = list(struct.unpack_from(f"<{count}I", data, fixed))
        self.table_end = fixed + 4 * count
        self.layers = []
        for index, offset in enumerate(self.offsets):
            end = self.offsets[index + 1] if index + 1 < count else len(data)
            layer_id = data[offset]
            fmt = PREFIX[layout] + BODY[layout][HEADER_OF_ID[layer_id]]
            values = struct.unpack_from(fmt, data, offset)
            size = struct.calcsize(fmt)
            predecessors = list(struct.unpack_from(f"<{values[2]}H", data, offset + size))
            self.layers.append(
                {"values": values, "size": size, "offset": offset, "end": end, "predecessors": predecessors}
            )

    def blob(self, index: int) -> bytes:
        layer = self.layers[index]
        return self.data[layer["offset"] : layer["end"]]


def write(graph, layout=3, **options):
    return write_model(graph, WriterOptions(layout=layout, **options))


def floats(data: bytes, offset: int, count: int, dtype="<f4") -> np.ndarray:
    return np.frombuffer(data, dtype=dtype, count=count, offset=offset)


class LayoutTableTest(unittest.TestCase):
    def test_header_sizes(self):
        for layout in (2, 3):
            self.assertEqual(struct.calcsize(MODEL_HEADER[layout]), {2: 36, 3: 44}[layout])
            self.assertEqual(struct_size(model_header_fields(layout)), {2: 36, 3: 44}[layout])
            for kind in kinds_in_layout(layout):
                header = HEADER_OF_ID[KIND_IDS[kind]]
                expected = SIZES[layout][header]
                self.assertEqual(struct.calcsize(PREFIX[layout] + BODY[layout][header]), expected, (layout, kind))
                self.assertEqual(struct_size(layer_header_fields(kind, layout)), expected, (layout, kind))

    def test_layout_3_adds_exactly_what_the_format_lists(self):
        # prefix: layerNr grows from u8 to u16; every header gains the 12-byte TensorQuant trailer
        for kind in kinds_in_layout(2):
            extra = {"Linear": 2, "Conv2d": 3}.get(kind, 0)  # biasEncoding + activation (+ 16-bit groups)
            self.assertEqual(
                struct_size(layer_header_fields(kind, 3)) - struct_size(layer_header_fields(kind, 2)), 1 + 12 + extra
            )
        self.assertEqual(sorted(set(kinds_in_layout(3)) - set(kinds_in_layout(2))), ["Add", "GRU", "LSTM", "Mul"])
        # Mul (id 18) has the binary header of Add.
        self.assertEqual(layer_header_fields("Mul", 3), layer_header_fields("Add", 3))
        self.assertEqual(KIND_IDS["Mul"], 18)
        with self.assertRaisesRegex(FormatError, "layout 3"):
            layer_header_fields("Mul", 2)

    def test_field_order_of_the_new_headers(self):
        names = [f.name for f in layer_header_fields("Add", 3)]
        self.assertEqual(
            names,
            ["id", "layerNr", "predecessorNr", "dimensionInputX", "dimensionInput2X", "channels", "activation",
             "reserved", "outputScale", "outputZeroPoint", "weightScaleCount", "weightScalesOffset"],
        )  # fmt: skip
        names = [f.name for f in layer_header_fields("LSTM", 3)]
        self.assertEqual(
            names[:15],
            ["id", "layerNr", "predecessorNr", "inputSize", "hiddenSize", "timeSteps", "flags", "dataEncoding",
             "biasEncoding", "reserved", "weightsAmountFrozen", "weightsAmountTrainable", "biasAmountFrozen",
             "biasAmountTrainable", "pruningMaskOffset"],
        )  # fmt: skip
        self.assertEqual(layer_header_fields("GRU", 3), layer_header_fields("LSTM", 3))
        conv = field_offsets(layer_header_fields("Conv2d", 3))
        self.assertEqual(
            (conv["groups"], conv["dataEncoding"], conv["biasEncoding"], conv["activation"]), (32, 34, 35, 36)
        )
        linear = field_offsets(layer_header_fields("Linear", 3))
        self.assertEqual((linear["dataEncoding"], linear["biasEncoding"], linear["activation"]), (12, 13, 14))
        header = [f.name for f in model_header_fields(3)]
        self.assertEqual(header[-3:], ["inputScale", "inputZeroPoint", "flags"])

    def test_layout_follows_the_version_major(self):
        for version, layout in (("00.00.00", 2), ("01.00.00", 2), ("02.00.00", 2), ("02.99.99", 2), ("03.00.00", 3),
                                ("03.01.07", 3), ("xx.00.00", 2), ("", 2), (b"03.00.00", 3), (b"\xff\xfe.00.00", 2)):  # fmt: skip
            self.assertEqual(layout_from_version(version), layout, version)
        with self.assertRaises(FormatError):
            layout_from_version("04.00.00")
        self.assertEqual(check_version("03.02.01", 3), "03.02.01")
        for bad, layout in (("3.0.0", 3), ("03.00.00", 2), ("02.00.00", 3), ("03.00.0a", 3), ("03-00-00", 3)):
            with self.assertRaises(FormatError):
                check_version(bad, layout)


class ModelHeaderTest(unittest.TestCase):
    def test_layout_2(self):
        graph = support.small_cnn()
        images = write(graph, 2)
        parsed = Parsed(images.model, 2)
        header_size, magic, version, layers, c_in, x_in, y_in, c_out, x_out, y_out = parsed.header
        self.assertEqual(magic, 0x46434D4E)
        self.assertEqual(images.model[2:6], b"NMCF")
        self.assertEqual(version, b"02.00.00")
        self.assertEqual(layers, 8)
        self.assertEqual(header_size, 36 + 4 * 8)
        self.assertEqual((c_in, y_in, x_in), (1, 12, 12))
        self.assertEqual((c_out, y_out, x_out), (1, 1, 5))
        self.assertEqual(parsed.offsets[0], header_size)

    def test_layout_3(self):
        graph = support.small_cnn()
        images = write(graph, 3)
        parsed = Parsed(images.model, 3)
        self.assertEqual(parsed.header[2], b"03.00.00")
        self.assertEqual(parsed.header[0], 44 + 4 * 8)
        self.assertEqual(parsed.header[10:], (0.0, 0, 0))  # inputScale, inputZeroPoint, flags (a complete image)
        self.assertEqual(images.layout, 3)
        self.assertEqual(write(graph).layout, 3)  # the default

    def test_non_square_input_and_sequence_input(self):
        graph = Graph((3, 5, 9))  # C, H, W
        graph.flatten(MODEL_INPUT)
        header = Parsed(write(graph, 2).model, 2).header
        self.assertEqual((header[4], header[5], header[6]), (3, 9, 5))  # channelsIn, X = width, Y = height
        self.assertEqual((header[7], header[8], header[9]), (1, 135, 1))
        sequence = support.recurrent_classifier("GRU", steps=6, features=4)
        header = Parsed(write(sequence, 3).model, 3).header
        self.assertEqual((header[4], header[5], header[6]), (6, 4, 1))  # channelsIn = T, X = I, Y = 1

    def test_version_option(self):
        graph = support.mlp()
        self.assertEqual(Parsed(write(graph, 3, version="03.01.02").model, 3).header[2], b"03.01.02")
        self.assertEqual(Parsed(write(graph, 2, version="01.00.00").model, 2).header[2], b"01.00.00")
        with self.assertRaises(FormatError):
            write(graph, 2, version="03.00.00")
        with self.assertRaises(FormatError):
            write(graph, 4)

    def test_offset_table_alignment_and_layer_numbers(self):
        for layout in (2, 3):
            graph = support.mobilenet_v1_like()
            parsed = Parsed(write(graph, layout).model, layout)
            self.assertEqual(parsed.offsets[0], parsed.table_end)
            self.assertEqual(parsed.offsets, sorted(set(parsed.offsets)))
            for index, layer in enumerate(parsed.layers):
                self.assertEqual(layer["offset"] % 4, 0)
                self.assertEqual((layer["end"] - layer["offset"]) % 4, 0)
                self.assertEqual(layer["values"][1], index)  # layerNr
                self.assertEqual(layer["values"][2], 1)  # predecessorNr
                self.assertEqual(layer["predecessors"], [max(index - 1, 0)])
            self.assertEqual(len(parsed.data) % 4, 0)


class LayerHeaderTest(unittest.TestCase):
    """One test per header kind, in both layouts where the kind exists."""

    def setUp(self):
        self.rng = support.make_rng(81)

    def test_linear(self):
        weight, bias = support.weights(self.rng, 3, 5), support.bias(self.rng, 3)
        graph = Graph((5,))
        graph.linear(MODEL_INPUT, weight, bias)
        for layout in (2, 3):
            images = write(graph, layout)
            layer = Parsed(images.model, layout).layers[0]
            values = layer["values"]
            self.assertEqual(values[:5], (1, 0, 1, 5, 3))  # id, layerNr, predecessorNr, in, out
            self.assertEqual(layer["predecessors"], [0])
            if layout == 2:
                encoding, amounts, offsets = values[5], values[6:10], values[10:17]
            else:
                encoding, bias_encoding, activation = values[5:8]
                amounts, offsets, quant = values[8:12], values[12:19], values[19:]
                self.assertEqual((bias_encoding, activation), (0, 0))
                self.assertEqual(quant, (0.0, 0, 0, 0))
            self.assertEqual(encoding, 0)  # Float32
            self.assertEqual(amounts, (0, 15, 0, 3))  # weights frozen/trainable, bias frozen/trainable
            self.assertEqual(offsets, (0, 0, 0, 0, 0, 60, 0))  # weights at 0, bias behind them
            self.assertEqual(len(images.trainable), 72)
            np.testing.assert_array_equal(floats(images.trainable, 0, 15), weight.reshape(-1))  # row major: out x in
            np.testing.assert_array_equal(floats(images.trainable, 60, 3), bias)

    def test_conv2d(self):
        weight, bias = support.weights(self.rng, 6, 2, 3, 2), support.bias(self.rng, 6)
        graph = Graph((4, 9, 7))  # C, H, W
        graph.conv2d(MODEL_INPUT, weight, bias, stride=(2, 1), padding=(1, 0), dilation=(1, 2), groups=2)
        self.assertEqual(graph.output_shape, (6, 5, 5))
        for layout in (2, 3):
            images = write(graph, layout)
            values = Parsed(images.model, layout).layers[0]["values"]
            self.assertEqual(values[:3], (3, 0, 1))
            # dimensionInputX = width, dimensionInputY = height, then the same for the output
            self.assertEqual(values[3:7], (7, 9, 5, 5))
            self.assertEqual(values[7:9], (4, 6))  # channelsIn, channelsOut
            self.assertEqual(values[9:17], (3, 2, 1, 0, 2, 1, 1, 2))  # kernel hw, padding hw, stride hw, dilation hw
            self.assertEqual(values[17], 2)  # groups
            self.assertEqual(values[18], 0)  # dataEncoding
            rest = values[19:] if layout == 2 else values[21:]
            if layout == 3:
                self.assertEqual(values[19:21], (0, 0))  # biasEncoding, activation
                self.assertEqual(rest[11:], (0.0, 0, 0, 0))
            self.assertEqual(rest[:4], (0, 72, 0, 6))
            self.assertEqual(rest[4:11], (0, 0, 0, 0, 0, 288, 0))
            np.testing.assert_array_equal(floats(images.trainable, 0, 72), weight.reshape(-1))
            np.testing.assert_array_equal(floats(images.trainable, 288, 6), bias)

    def test_max_pool2d(self):
        graph = Graph((3, 9, 7))
        graph.max_pool2d(MODEL_INPUT, 3, 2, 1, 1)
        for layout in (2, 3):
            values = Parsed(write(graph, layout).model, layout).layers[0]["values"]
            self.assertEqual(values[:3], (5, 0, 1))
            self.assertEqual(values[3:9], (7, 9, 4, 5, 3, 3))  # in X, in Y, out X, out Y, channels in/out
            self.assertEqual(values[9:13], (3, 1, 2, 1))  # kernel, padding, stride, dilation
            if layout == 3:
                self.assertEqual(values[13:], (0.0, 0, 0, 0))

    def test_unary_kinds(self):
        ids = {
            "Flatten": 2,
            "ReLU": 6,
            "Softmax": 7,
            "ReLU6": 12,
            "Sigmoid": 13,
            "Tanh": 14,
            "HardSigmoid": 15,
            "HardSwish": 16,
        }
        for kind, layer_id in ids.items():
            for layout in (2, 3):
                with self.subTest(kind=kind, layout=layout):
                    graph = Graph((12,)) if kind == "Softmax" else Graph((2, 2, 3))
                    graph.add_node(kind, [MODEL_INPUT])
                    layer = Parsed(write(graph, layout).model, layout).layers[0]
                    self.assertEqual(layer["values"][:5], (layer_id, 0, 1, 12, 12))
                    self.assertEqual(layer["size"], 11 if layout == 2 else 24)

    def test_batch_norm_1d(self):
        gamma, beta, mean, var = support.batch_norm_params(self.rng, 4)
        graph = Graph((4,))
        graph.batch_norm(MODEL_INPUT, gamma, beta, mean, var)
        for layout in (2, 3):
            images = write(graph, layout)
            values = Parsed(images.model, layout).layers[0]["values"]
            self.assertEqual(values[:6], (10, 0, 1, 4, 4, 0))
            self.assertEqual(values[6:10], (0, 8, 0, 8))  # gamma + running mean, beta + running variance
            self.assertEqual(values[10:17], (0, 0, 0, 0, 0, 32, 0))
            np.testing.assert_array_equal(floats(images.trainable, 0, 8), np.concatenate([gamma, mean]))
            np.testing.assert_array_equal(floats(images.trainable, 32, 8), np.concatenate([beta, var]))

    def test_batch_norm_2d_and_eps(self):
        gamma, beta, mean, var = support.batch_norm_params(self.rng, 3)
        graph = Graph((3, 4, 5))
        graph.batch_norm(MODEL_INPUT, gamma, beta, mean, var, eps=1e-3)
        for layout in (2, 3):
            images = write(graph, layout)
            values = Parsed(images.model, layout).layers[0]["values"]
            self.assertEqual(values[:8], (11, 0, 1, 60, 60, 3, 3, 0))  # flattened sizes, channels, encoding
            self.assertEqual(values[8:12], (0, 6, 0, 6))
            np.testing.assert_array_equal(floats(images.trainable, 0, 6), np.concatenate([gamma, mean]))
            stored = floats(images.trainable, 24, 6)
            np.testing.assert_array_equal(stored[:3], beta)
            # the runtime adds 1e-5: variance + eps is preserved
            np.testing.assert_allclose(stored[3:].astype(np.float64) + 1e-5, var.astype(np.float64) + 1e-3, rtol=1e-6)
            self.assertTrue(any("eps" in note for note in images.notes))

    def test_adaptive_avg_pools(self):
        graph = Graph((3, 9, 7))
        graph.adaptive_avg_pool2d(MODEL_INPUT, (2, 4))
        graph1d = Graph((3, 10))
        graph1d.adaptive_avg_pool1d(MODEL_INPUT, 4)
        for layout in (2, 3):
            values = Parsed(write(graph, layout).model, layout).layers[0]["values"]
            self.assertEqual(values[:9], (9, 0, 1, 7, 9, 4, 2, 3, 3))
            values = Parsed(write(graph1d, layout).model, layout).layers[0]["values"]
            self.assertEqual(values[:7], (8, 0, 1, 10, 4, 3, 3))

    def test_dropout(self):
        graph = Graph((2, 3, 4))
        graph.dropout(MODEL_INPUT, 0.25)
        for layout in (2, 3):
            values = Parsed(write(graph, layout).model, layout).layers[0]["values"]
            self.assertEqual(values[:6], (4, 0, 1, 24, 24, 0.25))

    def test_add(self):
        graph = Graph((3, 4, 5))
        first = graph.activation("ReLU", MODEL_INPUT)
        second = graph.activation("Tanh", first)
        graph.add(first, second)
        graph.nodes[2].activation = "ReLU6"
        layer = Parsed(write(graph, 3).model, 3).layers[2]
        # id, layerNr, predecessorNr, dimensionInputX, dimensionInput2X, channels, activation, reserved, trailer
        self.assertEqual(layer["values"], (17, 2, 2, 60, 60, 3, 2, 0, 0.0, 0, 0, 0))
        self.assertEqual(layer["predecessors"], [0, 1])
        self.assertEqual(layer["size"], 28)
        vector = Graph((7,))
        first = vector.activation("ReLU", MODEL_INPUT)
        vector.add(first, first)
        layer = Parsed(write(vector, 3).model, 3).layers[1]
        self.assertEqual(layer["values"][3:6], (7, 7, 1))
        self.assertEqual(layer["predecessors"], [0, 0])

    def test_recurrent(self):
        for kind, layer_id, gates in (("LSTM", 19, 4), ("GRU", 20, 3)):
            for return_sequences in (False, True):
                with self.subTest(kind=kind, return_sequences=return_sequences):
                    params = support.recurrent_weights(self.rng, kind, 3, 5)
                    graph = Graph((7, 3))
                    graph.recurrent(kind, MODEL_INPUT, params, 5, return_sequences)
                    images = write(graph, 3)
                    values = Parsed(images.model, 3).layers[0]["values"]
                    self.assertEqual(values[:3], (layer_id, 0, 1))
                    self.assertEqual(values[3:6], (3, 5, 7))  # inputSize, hiddenSize, timeSteps
                    self.assertEqual(
                        values[6:10], (1 if return_sequences else 0, 0, 0, 0)
                    )  # flags, encodings, reserved
                    weights = gates * 5 * (3 + 5)
                    self.assertEqual(values[10:14], (0, weights, 0, 2 * gates * 5))
                    self.assertEqual(values[14:21], (0, 0, 0, 0, 0, 4 * weights, 0))
                    self.assertEqual(values[21:], (0.0, 0, 0, 0))
                    # W_ih (G*H x I) then W_hh (G*H x H), row major; b_ih then b_hh: the PyTorch tensors unchanged
                    stored = floats(images.trainable, 0, weights)
                    np.testing.assert_array_equal(stored[: gates * 5 * 3], params[0].reshape(-1))
                    np.testing.assert_array_equal(stored[gates * 5 * 3 :], params[1].reshape(-1))
                    stored = floats(images.trainable, 4 * weights, 2 * gates * 5)
                    np.testing.assert_array_equal(stored, np.concatenate([params[2], params[3]]))
                    header = Parsed(images.model, 3).header
                    self.assertEqual((header[7], header[8], header[9]), (7, 5, 1) if return_sequences else (1, 5, 1))


class BlockPlacementTest(unittest.TestCase):
    def setUp(self):
        self.rng = support.make_rng(91)

    def test_trainable_image_holds_all_blocks_in_layer_order(self):
        graph = support.small_cnn()
        images = write(graph, 2)
        parsed = Parsed(images.model, 2)
        position = 0
        for index, node in enumerate(graph.nodes):
            if not node.params:
                self.assertEqual(parsed.blob(index)[parsed.layers[index]["size"] + 2 :].strip(b"\x00"), b"")
                continue
            values = parsed.layers[index]["values"]
            offsets = values[-7:]
            weight, bias = node.params["weight"].data, node.params["bias"].data
            self.assertEqual(offsets[2], position)
            np.testing.assert_array_equal(floats(images.trainable, offsets[2], weight.size), weight.reshape(-1))
            position += 4 * weight.size
            self.assertEqual(offsets[5], position)
            np.testing.assert_array_equal(floats(images.trainable, offsets[5], bias.size), bias)
            position += 4 * bias.size
        self.assertEqual(len(images.trainable), position)

    def test_missing_bias_is_written_as_zeros(self):
        graph = Graph((4,))
        graph.linear(MODEL_INPUT, support.weights(self.rng, 2, 4))
        images = write(graph, 2)
        np.testing.assert_array_equal(floats(images.trainable, 32, 2), [0.0, 0.0])
        self.assertTrue(any("zero bias" in note for note in images.notes))

    def test_frozen_parameters_default_to_the_trainable_image(self):
        graph = Graph((4,))
        graph.linear(MODEL_INPUT, support.weights(self.rng, 2, 4), support.bias(self.rng, 2), trainable=False)
        images = write(graph, 3)
        values = Parsed(images.model, 3).layers[0]["values"]
        self.assertEqual(values[8:12], (0, 8, 0, 2))
        self.assertEqual(len(images.trainable), 40)
        self.assertTrue(any("frozen_placement" in note for note in images.notes))

    def test_frozen_placement_model_stores_blocks_in_the_layer_blob(self):
        weight, bias = support.weights(self.rng, 2, 3), support.bias(self.rng, 2)
        conv_w, conv_b = support.weights(self.rng, 3, 3, 1, 1), support.bias(self.rng, 3)
        graph = Graph((3, 1, 1))
        conv = graph.conv2d(MODEL_INPUT, Param(conv_w, False), Param(conv_b, True))
        flat = graph.flatten(conv)
        graph.linear(flat, Param(weight, False), Param(bias, False))
        for layout in (2, 3):
            images = write(graph, layout, frozen_placement="model")
            parsed = Parsed(images.model, layout)
            # Conv2d: frozen weights in the blob, trainable bias in the trainable image
            conv_layer = parsed.layers[0]
            rest = conv_layer["values"][19:] if layout == 2 else conv_layer["values"][21:]
            self.assertEqual(rest[:4], (9, 0, 0, 3))
            frozen_offset = rest[4 + 3]
            self.assertEqual(frozen_offset, (conv_layer["size"] + 2 + 3) // 4 * 4)  # behind the predecessor table
            self.assertEqual(frozen_offset % 4, 0)
            np.testing.assert_array_equal(floats(parsed.blob(0), frozen_offset, 9), conv_w.reshape(-1))
            self.assertEqual(rest[4 + 5], 0)  # biasTrainableOffset: first block of the trainable image
            np.testing.assert_array_equal(floats(images.trainable, 0, 3), conv_b)
            self.assertEqual(len(images.trainable), 12)
            # Linear: both blocks frozen, bias behind the weights, both relative to the layer start
            linear_layer = parsed.layers[2]
            values = linear_layer["values"]
            amounts, offsets = (values[6:10], values[10:17]) if layout == 2 else (values[8:12], values[12:19])
            self.assertEqual(amounts, (6, 0, 2, 0))
            self.assertEqual(offsets[2], 0)
            self.assertEqual(offsets[5], 0)
            self.assertEqual(offsets[6], offsets[3] + 24)
            np.testing.assert_array_equal(floats(parsed.blob(2), offsets[3], 6), weight.reshape(-1))
            np.testing.assert_array_equal(floats(parsed.blob(2), offsets[6], 2), bias)

    def test_float16_encoding(self):
        weight, bias = support.weights(self.rng, 3, 5), support.bias(self.rng, 3)
        graph = Graph((5,))
        graph.linear(MODEL_INPUT, weight, bias)
        for layout in (2, 3):
            images = write(graph, layout, param_encoding="float16")
            values = Parsed(images.model, layout).layers[0]["values"]
            self.assertEqual(values[5], 1)  # Float16
            if layout == 3:
                self.assertEqual(values[6], 1)  # biasEncoding
            offsets = values[10:17] if layout == 2 else values[12:19]
            self.assertEqual((offsets[2], offsets[5]), (0, 32))  # 15 halves = 30 bytes, bias aligned to 4
            np.testing.assert_array_equal(
                floats(images.trainable, 0, 15, "<f2"), float32_to_float16(weight.reshape(-1))
            )
            np.testing.assert_array_equal(floats(images.trainable, 32, 3, "<f2"), float32_to_float16(bias))
        huge = Graph((1,))
        huge.linear(MODEL_INPUT, [[1.0e6]])
        with self.assertRaisesRegex(FormatError, "float16"):
            write(huge, 3, param_encoding="float16")

    def test_float16_halves_are_rounded_like_the_runtime(self):
        # 1 + 2**-11 lies exactly between the float16 values 1 (0x3C00) and 1 + 2**-10 (0x3C01); the same
        # for 2049 * 2**-11 ... The runtime's float32_to_float16_bits rounds such halves away from zero,
        # IEEE conversion (numpy) to the even neighbour.
        weight = np.array([[1.0 + 2.0**-11, -(1.0 + 2.0**-11), 1.0 + 3 * 2.0**-11, 2.0**-25, 0.1]], dtype=np.float32)
        graph = Graph((5,))
        graph.linear(MODEL_INPUT, weight, [0.5 + 2.0**-12])
        images = write(graph, 3, param_encoding="float16")
        stored = np.frombuffer(images.trainable, dtype="<u2", count=5)
        np.testing.assert_array_equal(stored, [0x3C01, 0xBC01, 0x3C02, 0x0001, 0x2E66])
        with np.errstate(under="ignore"):
            ieee = weight.reshape(-1).astype(np.float16).view(np.uint16)
        np.testing.assert_array_equal(ieee, [0x3C00, 0xBC00, 0x3C02, 0x0000, 0x2E66])  # what numpy would store
        self.assertEqual(int(np.frombuffer(images.trainable, dtype="<u2", count=1, offset=12)[0]), 0x3801)

    def test_quantised_layers(self):
        graph = Graph((3, 6, 6))
        conv = graph.conv2d(MODEL_INPUT, support.weights(self.rng, 5, 3, 3, 3), support.bias(self.rng, 5), padding=1)
        act = graph.activation("ReLU6", conv)
        flat = graph.flatten(graph.adaptive_avg_pool2d(act, 1))
        graph.linear(flat, support.weights(self.rng, 4, 5), support.bias(self.rng, 4))
        fused, _ = fuse_activations(graph)
        quantized, _ = calibrate(fused, support.inputs_for(fused, 8))
        images = write(quantized, 3)
        parsed = Parsed(images.model, 3)
        self.assertAlmostEqual(parsed.header[10], quantized.input_scale, places=9)
        self.assertEqual(parsed.header[11:], (quantized.input_zero_point, 0))
        for index, node in enumerate(quantized.nodes):
            values = parsed.layers[index]["values"]
            scale, zero_point, scale_count, scales_offset = values[-4:]
            self.assertEqual(scale, float(np.float32(node.output_scale)))
            self.assertEqual(zero_point, node.output_zero_point)
            if node.kind not in ("Conv2d", "Linear"):
                self.assertEqual((scale_count, scales_offset), (0, 0))
                continue
            self.assertEqual(scale_count, 5 if node.kind == "Conv2d" else 1)
            # weight scales: float32 in the layer blob, 4-byte aligned, behind the predecessor table
            self.assertEqual(scales_offset, (parsed.layers[index]["size"] + 2 + 3) // 4 * 4)
            np.testing.assert_array_equal(floats(parsed.blob(index), scales_offset, scale_count), node.weight_scales)
            encodings = values[18:21] if node.kind == "Conv2d" else values[5:8]
            expected_activation = 2 if node.kind == "Conv2d" else 0
            self.assertEqual(encodings, (5, 0, expected_activation))  # Int8 weights, Float32 bias, ReLU6 / None
            offsets = values[-11:-4]
            weight = node.params["weight"].data
            stored = np.frombuffer(images.trainable, dtype=np.int8, count=weight.size, offset=offsets[2])
            np.testing.assert_array_equal(stored, weight.reshape(-1))
            self.assertEqual(offsets[5] % 4, 0)
            np.testing.assert_array_equal(
                floats(images.trainable, offsets[5], node.params["bias"].data.size), node.params["bias"].data
            )


class FormatConventionTest(unittest.TestCase):
    """What ``doc/file_format.md`` asks of a writer beyond the field tables."""

    def setUp(self):
        self.rng = support.make_rng(93)

    def quantised(self):
        graph = Graph((3, 4, 4))
        conv = graph.conv2d(MODEL_INPUT, support.weights(self.rng, 5, 3, 3, 3), support.bias(self.rng, 5), padding=1)
        graph.linear(graph.flatten(conv), support.weights(self.rng, 2, 80), support.bias(self.rng, 2))
        for node in graph.nodes:
            for param in node.params.values():
                param.trainable = False
        return calibrate(graph, support.inputs_for(graph, 6))[0]

    def test_predecessor_table_is_always_written(self):
        # Layer 0: the single entry 0. Layer i of a chain: {i - 1}. Add: its two sources.
        for model in (
            support.mlp(),
            support.small_cnn(),
            support.mobilenet_v2_like(),
            support.recurrent_classifier("GRU"),
        ):
            for layout in (2, 3) if model.is_chain() and "GRU" not in [n.kind for n in model.nodes] else (3,):
                parsed = Parsed(write(model, layout).model, layout)
                for index, (node, layer) in enumerate(zip(model.nodes, parsed.layers)):
                    expected = [0] if index == 0 else list(node.inputs)
                    self.assertEqual(layer["predecessors"], expected, (layout, index))
                    self.assertEqual(layer["values"][2], len(node.inputs))
                    self.assertTrue(index == 0 or all(entry < index for entry in layer["predecessors"]))

    def test_blocks_in_the_layer_lie_behind_header_and_table(self):
        # Frozen blocks and weight scales: offsets from the start of the layer, behind the predecessor table.
        graph = self.quantised()
        images = write(graph, 3, frozen_placement="model")
        parsed = Parsed(images.model, 3)
        self.assertEqual(images.trainable, b"")
        seen = 0
        for index, node in enumerate(graph.nodes):
            layer, values = parsed.layers[index], parsed.layers[index]["values"]
            first = layer["size"] + 2 * values[2]
            if node.weight_scales is None:
                self.assertEqual(values[-2:], (0, 0))
                continue
            seen += 1
            weights, bias = node.params["weight"].data, node.params["bias"].data
            weights_offset, bias_offset = values[-8], values[-5]
            scale_count, scales_offset = values[-2:]
            blocks = [(weights_offset, weights.size), (bias_offset, 4 * bias.size), (scales_offset, 4 * scale_count)]
            self.assertEqual(blocks[0][0], (first + 3) // 4 * 4)
            for (offset, size), (following, _) in zip(blocks, blocks[1:] + [(layer["end"] - layer["offset"], 0)]):
                self.assertGreaterEqual(offset, first)
                self.assertEqual(offset % 4, 0)
                self.assertLessEqual(offset + size, following)  # in this order, without overlap
            blob = parsed.blob(index)
            np.testing.assert_array_equal(
                np.frombuffer(blob, np.int8, weights.size, weights_offset), weights.reshape(-1)
            )
            np.testing.assert_array_equal(floats(blob, bias_offset, bias.size), bias)
            np.testing.assert_array_equal(floats(blob, scales_offset, scale_count), node.weight_scales)
        self.assertEqual(seen, 2)

    def test_weight_scales_stay_in_the_model_image(self):
        # ... also when the parameter blocks are in the trainable image (the default placement).
        graph = self.quantised()
        images = write(graph, 3)
        sizes = sum(node.params["weight"].data.size + 4 * node.params["bias"].data.size for node in graph.nodes[::2])
        self.assertEqual(len(images.trainable), sizes + 1)  # 135 int8 weights are padded to 136 bytes
        parsed = Parsed(images.model, 3)
        for index in (0, 2):
            count, offset = parsed.layers[index]["values"][-2:]
            self.assertEqual(offset, (parsed.layers[index]["size"] + 2 + 3) // 4 * 4)
            np.testing.assert_array_equal(floats(parsed.blob(index), offset, count), graph.nodes[index].weight_scales)

    def test_only_layer_0_can_read_the_model_input(self):
        graph = Graph((4,))
        first = graph.activation("ReLU", MODEL_INPUT)
        graph.add(MODEL_INPUT, first)
        with self.assertRaisesRegex(FormatError, r"layer 1 \(Add\) reads the model input, but .* only layer 0 can"):
            write(graph, 3)
        with self.assertRaisesRegex(FormatError, "only layer 0 can"):
            export_graph(graph)
        # the same model with one first layer that both branches start from
        graph = Graph((4,))
        stem = graph.dropout(MODEL_INPUT, 0.0)
        graph.add(stem, graph.activation("ReLU", stem))
        self.assertEqual(
            [layer["predecessors"] for layer in Parsed(write(graph, 3).model, 3).layers], [[0], [0], [0, 1]]
        )

    def test_first_layer_cannot_have_two_inputs(self):
        graph = Graph((4,))
        graph.add(MODEL_INPUT, MODEL_INPUT)
        with self.assertRaisesRegex(FormatError, "first layer .* cannot be a layer with two inputs"):
            write(graph, 3)
        with self.assertRaisesRegex(FormatError, "first layer"):
            export_graph(graph)

    def test_scales_and_zero_points_follow_the_trailer_rules(self):
        def model():
            graph = Graph((4,))
            graph.linear(MODEL_INPUT, support.weights(self.rng, 3, 4))
            return graph

        for scale, message in (
            (-0.5, "positive finite"),
            (float("nan"), "positive finite"),
            (float("inf"), "positive finite"),
            (1.0e-50, "not a positive finite float32"),  # becomes 0.0 as float32
            (1.0e39, "not a positive finite float32"),  # becomes inf as float32
        ):
            graph = model()
            graph.nodes[0].output_scale = scale
            with self.assertRaisesRegex(GraphError, r"layer 0 \(Linear\): output scale .*" + message):
                write(graph, 3)
            graph = model()
            graph.input_scale = scale
            with self.assertRaisesRegex(GraphError, "model input: scale .*" + message):
                write(graph, 3)
        for zero_point, scale, message in (
            (3, 0.0, "must be 0 without a scale"),
            (128, 0.5, "int8"),
            (-129, 0.5, "int8"),
        ):
            graph = model()
            graph.nodes[0].output_scale, graph.nodes[0].output_zero_point = scale, zero_point
            with self.assertRaisesRegex(GraphError, "output zero point .*" + message):
                write(graph, 3)
            graph = model()
            graph.input_scale, graph.input_zero_point = scale, zero_point
            with self.assertRaisesRegex(GraphError, "model input: zero point .*" + message):
                write(graph, 3)
        graph = model()
        graph.input_scale, graph.input_zero_point = 1.0, -128
        graph.nodes[0].output_scale, graph.nodes[0].output_zero_point = 0.25, 127
        parsed = Parsed(write(graph, 3).model, 3)
        self.assertEqual(parsed.header[-3:], (1.0, -128, 0))
        self.assertEqual(parsed.layers[0]["values"][-4:], (0.25, 127, 0, 0))

    def test_weight_scale_counts(self):
        # 0, one per layer, or one per output channel (Conv2d: channelsOut, Linear: dimensionOutputX)
        graph = self.quantised()
        conv, linear = graph.nodes[0], graph.nodes[2]
        self.assertEqual((conv.weight_scales.size, linear.weight_scales.size), (5, 1))
        linear.weight_scales = np.full(2, linear.weight_scales[0], dtype=np.float32)
        self.assertEqual(Parsed(write(graph, 3).model, 3).layers[2]["values"][-2], 2)
        for scales, message in (
            (np.ones(3, dtype=np.float32), "one weight scale or one per output channel"),
            (np.array([1.0, 0.0], dtype=np.float32), "finite and positive"),
            (np.array([1.0, np.inf], dtype=np.float32), "finite and positive"),
        ):
            linear.weight_scales = scales
            with self.assertRaisesRegex(GraphError, message):
                write(graph, 3)


class RejectionTest(unittest.TestCase):
    def setUp(self):
        self.rng = support.make_rng(95)

    def test_layout_2_cannot_hold_layout_3_features(self):
        add = Graph((4,))
        first = add.activation("ReLU", MODEL_INPUT)
        add.add(first, first)
        with self.assertRaisesRegex(FormatError, "layout 3"):
            write(add, 2)
        with self.assertRaisesRegex(FormatError, "layout 3"):
            write(support.recurrent_classifier("LSTM"), 2)
        fused, _ = fuse_activations(support.mlp())
        with self.assertRaisesRegex(FormatError, "fused activation"):
            write(fused, 2)
        quantized, _ = calibrate(fused, support.inputs_for(fused, 4))
        with self.assertRaisesRegex(FormatError, "layout 3"):
            write(quantized, 2)

    def test_groups_above_255_need_layout_3(self):
        graph = Graph((300, 2, 2))
        graph.conv2d(MODEL_INPUT, support.weights(self.rng, 300, 1, 1, 1), groups=300)
        with self.assertRaisesRegex(FormatError, "16-bit field of layout 3"):
            write(graph, 2)
        values = Parsed(write(graph, 3).model, 3).layers[0]["values"]
        self.assertEqual(values[17], 300)
        self.assertEqual(values[7:9], (300, 300))

    def test_layer_count_limits(self):
        graph = Graph((2,))
        index = MODEL_INPUT
        for _ in range(300):
            index = graph.activation("ReLU", index)
        with self.assertRaisesRegex(FormatError, "allows 256"):
            write(graph, 2)
        parsed = Parsed(write(graph, 3).model, 3)
        self.assertEqual(parsed.header[3], 300)
        self.assertEqual(parsed.layers[299]["values"][1], 299)  # 16-bit layerNr
        self.assertEqual(parsed.layers[299]["predecessors"], [298])

    def test_values_that_do_not_fit_their_field(self):
        graph = Graph((1, 300, 300))
        graph.conv2d(MODEL_INPUT, np.zeros((1, 1, 1, 1)), stride=256)
        with self.assertRaisesRegex(FormatError, "stride"):
            write(graph, 3)
        pool = Graph((1, 8, 8))
        pool.max_pool2d(MODEL_INPUT, (2, 3))
        with self.assertRaisesRegex(FormatError, "same in both directions"):
            write(pool, 3)

    def test_stacked_recurrent_layers_must_be_split(self):
        graph = support.recurrent_classifier("GRU", layers=2)
        with self.assertRaisesRegex(FormatError, "split"):
            write(graph, 3)

    def test_mixed_recurrent_flags_with_frozen_blocks(self):
        graph = support.recurrent_classifier("LSTM")
        graph.nodes[0].params["weight_hh_l0"].trainable = False
        write(graph, 3)  # fine while everything goes to the trainable image
        with self.assertRaisesRegex(FormatError, "share one block"):
            write(graph, 3, frozen_placement="model")

    def test_bad_options(self):
        with self.assertRaises(FormatError):
            write(support.mlp(), 3, param_encoding="int8")
        with self.assertRaises(FormatError):
            write(support.mlp(), 3, frozen_placement="flash")


if __name__ == "__main__":
    unittest.main()
