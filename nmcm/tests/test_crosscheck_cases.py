"""The generator of the C++ cross-check: every case it can write, in both layouts, is consistent."""

import os
import shutil
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import format_cases  # noqa: E402
import make_crosscheck_cases as generator  # noqa: E402
import numpy as np  # noqa: E402
import support  # noqa: E402,F401
from nmcm_common.executor import run_float16, run_graph, run_quantized, run_quantized_u8  # noqa: E402
from nmcm_common.nmcf import FormatError, read_model, to_graph  # noqa: E402
from nmcm_common.numeric import float32_to_float16_bits, round_to_float16  # noqa: E402

ALL_FEATURES = {name: "validate" if name in ("add", "recurrent") else "run" for name in generator.FEATURES}

# Positions in a "layer" line of the manifest (written.LayerRecord.manifest_fields).
ID, HEADER_BYTES, PREDECESSOR_COUNT, SOURCE0, SOURCE1 = 0, 1, 2, 3, 4
OUTPUT = slice(8, 11)
SECOND_INPUT, DATA_ENCODING, BIAS_ENCODING = 11, 12, 13
AMOUNTS = slice(14, 18)  # weights frozen, weights trainable, bias frozen, bias trainable
GROUPS, ACTIVATION, OUTPUT_SCALE, OUTPUT_ZERO_POINT, SCALE_COUNT = 26, 28, 29, 30, 31
RECURRENT = slice(32, 36)
LAYER_FIELDS = 36


class CrossCheckCasesTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp(prefix="nmcm_crosscheck_")
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)

    def load(self, name, suffix, dtype="<f4"):
        return np.fromfile(os.path.join(self.directory, name + suffix), dtype=dtype)

    def read(self, name):
        with open(os.path.join(self.directory, name), "rb") as handle:
            return handle.read()

    def check_layer(self, written_fields, layer, layout):
        """A manifest record (from the graph) against what the exporter's reader decodes from the image."""
        values = layer.fields
        self.assertEqual(len(written_fields), LAYER_FIELDS + 1)
        record = [int(value) for value in written_fields[:LAYER_FIELDS]]
        self.assertEqual(record[ID], values["id"])
        self.assertEqual(record[HEADER_BYTES], layer.header_size)
        self.assertEqual(record[PREDECESSOR_COUNT], values["predecessorNr"])
        sources = [0xFFFF if source == -1 else source for source in layer.sources] + [0xFFFE]
        self.assertEqual(record[SOURCE0 : SOURCE1 + 1], sources[:2])
        self.assertEqual(record[SECOND_INPUT], values.get("dimensionInput2X", 0))
        if "dataEncoding" in values:
            self.assertEqual(record[DATA_ENCODING], values["dataEncoding"])
            self.assertEqual(record[BIAS_ENCODING], values.get("biasEncoding", values["dataEncoding"]))
            names = ("weightsAmountFrozen", "weightsAmountTrainable", "biasAmountFrozen", "biasAmountTrainable")
            self.assertEqual(record[AMOUNTS], [values[name] for name in names])
        else:
            self.assertEqual(record[DATA_ENCODING:18], [0] * 6)
        self.assertEqual(record[GROUPS], max(values.get("groups", 1), 1))
        self.assertEqual(record[ACTIVATION], values.get("activation", 0))
        scale = struct.unpack("<I", struct.pack("<f", values.get("outputScale", 0.0)))[0]
        self.assertEqual(record[OUTPUT_SCALE], scale)
        self.assertEqual(record[OUTPUT_ZERO_POINT], values.get("outputZeroPoint", 0))
        self.assertEqual(record[SCALE_COUNT], values.get("weightScaleCount", 0))
        if "timeSteps" in values:
            expected = [values["inputSize"], values["hiddenSize"], values["timeSteps"], values["flags"] & 1]
            self.assertEqual(record[RECURRENT], expected)
        else:
            self.assertEqual(record[RECURRENT], [0, 0, 0, 0])
        self.assertGreater(float(written_fields[LAYER_FIELDS]), 0.0)
        return int(np.prod(record[OUTPUT]))

    def check_directory(self, layout, features):
        lines = generator.generate(self.directory, layout, features)
        with open(os.path.join(self.directory, "manifest.txt")) as handle:
            self.assertEqual(handle.read().splitlines(), lines)
        self.assertEqual(lines[0], "edgeist-exporter-crosscheck 2")
        self.assertEqual(lines[1], f"layout {layout}")
        self.assertEqual(lines[-1], "end")
        cases = {}
        current = None
        for line in lines:
            fields = line.split()
            if fields[0] == "case":
                current = {"fields": fields[1:], "layers": []}
                cases[fields[1]] = current
            elif fields[0] == "layer":
                current["layers"].append(fields[1:])
        for name, case in cases.items():
            with self.subTest(case=name, layout=layout):
                _, mode, dtype, layer_count = case["fields"][:4]
                input_shape = [int(value) for value in case["fields"][4:7]]
                output_elements = int(np.prod([int(value) for value in case["fields"][7:10]]))
                input_scale, input_zero_point, samples = (int(value) for value in case["fields"][10:13])
                tolerance = float(case["fields"][13])
                self.assertIn(mode, ("run", "validate"))
                self.assertEqual(len(case["layers"]), int(layer_count))
                self.assertGreater(tolerance, 0.0)
                decoded = read_model(self.read(name + ".model"), self.read(name + ".trainable"))
                self.assertEqual(decoded.layout, layout)
                graph = to_graph(decoded)
                header = decoded.header
                self.assertEqual(
                    input_shape, [header["channelsIn"], header["dimensionInputY"], header["dimensionInputX"]]
                )
                self.assertEqual(struct.pack("<I", input_scale), struct.pack("<f", header.get("inputScale", 0.0)))
                self.assertEqual(input_zero_point, header.get("inputZeroPoint", 0))
                trace = 0
                for written_fields, layer in zip(case["layers"], decoded.layers):
                    trace += self.check_layer(written_fields, layer, layout)
                # weight scales and parameter blocks, layer by layer
                scales = [layer.weight_scales for layer in decoded.layers if layer.weight_scales is not None]
                expected_scales = np.concatenate(scales) if scales else np.zeros(0, dtype=np.float32)
                np.testing.assert_array_equal(self.load(name, ".scales"), expected_scales)
                blocks = [block for layer in decoded.layers for block in (layer.weights(), layer.bias())]
                stored = b"".join(block.tobytes() for block in blocks if block is not None)
                self.assertEqual(self.read(name + ".blocks"), stored)

                inputs = self.load(name, ".inputs").reshape((samples,) + graph.input_shape)
                self.assertEqual(inputs.size, samples * int(np.prod(input_shape)))
                expected = self.load(name, ".expected").reshape(samples, trace)
                reference = self.load(name, ".reference").reshape(samples, output_elements)
                # The stored expectation is what the decoded images compute.
                if dtype in ("int8", "u8"):
                    output = (run_quantized_u8 if dtype == "u8" else run_quantized)(graph, inputs)
                    np.testing.assert_array_equal(output.reshape(samples, -1), expected[:, -output_elements:])
                elif dtype == "fp32":
                    output = run_graph(graph, inputs, np.float32)
                    np.testing.assert_allclose(
                        output.reshape(samples, -1), expected[:, -output_elements:], rtol=1e-5, atol=1e-6
                    )
                if dtype == "u8":
                    pixels = self.load(name, ".inputs_u8", np.uint8)
                    np.testing.assert_array_equal(pixels, inputs.reshape(-1))
                    self.assertGreater(int(pixels.max()) - int(pixels.min()), 200)
                else:
                    self.assertFalse(os.path.exists(os.path.join(self.directory, name + ".inputs_u8")))
                self.assertLessEqual(np.abs(expected[:, -output_elements:] - reference).max(), tolerance * 1.0000001)
        return cases, lines

    def test_layout_2_base_cases(self):
        cases, lines = self.check_directory(2, {})
        self.assertEqual(
            sorted(cases),
            sorted(["mlp", "cnn", "mobilenet_v1_batchnorm", "mobilenet_v1_folded", "batchnorm1d", "nonsquare",
                    "max_pool_padding_dilation", "adaptive_avg_pool1d", "cnn_float16", "mlp_frozen_blocks"]),
        )  # fmt: skip
        self.assertEqual(cases["mlp_frozen_blocks"]["fields"][1], "run")  # the runtime executes frozen blocks
        self.assertEqual(
            [layer[AMOUNTS] for layer in cases["mlp_frozen_blocks"]["layers"]][::2],
            [["48", "0", "8", "0"], ["32", "0", "4", "0"]],
        )
        self.assertEqual(cases["cnn_float16"]["fields"][2], "fp16")
        self.assertEqual({layer[DATA_ENCODING] for layer in cases["cnn_float16"]["layers"]}, {"0", "1"})
        # only layers 1 to 11, the model header and the layers carry no scales
        for case in cases.values():
            self.assertTrue(all(1 <= int(layer[ID]) <= 11 for layer in case["layers"]))
            self.assertEqual(case["fields"][10:12], ["0", "0"])
        self.assertIn("feature activations off", lines)
        self.assertIn("feature add needs-layout-3", lines)

    def test_layout_3_with_every_feature(self):
        cases, lines = self.check_directory(3, ALL_FEATURES)
        self.assertEqual(len(cases), 25)
        ids = {int(layer[ID]) for case in cases.values() for layer in case["layers"]}
        self.assertEqual(ids, set(range(1, 21)) - {18})
        modes = {name: case["fields"][1] for name, case in cases.items()}
        self.assertEqual({name for name, mode in modes.items() if mode == "validate"}, {
            "mobilenet_v2", "mobilenet_v2_fused", "add_fused_activation",
            "lstm_classifier", "lstm_stacked", "gru_classifier", "gru_stacked",
        })  # fmt: skip
        self.assertEqual(cases["mobilenet_v1_int8_per_channel"]["fields"][2], "int8")
        self.assertEqual(len(cases["lstm_stacked"]["layers"]), 4)  # LSTM, Dropout, LSTM, Linear
        self.assertEqual(
            [layer[RECURRENT] for layer in cases["lstm_stacked"]["layers"]][::2],
            [["4", "5", "6", "1"], ["5", "5", "6", "0"]],
        )
        # every fused activation kind appears, HardSwish included
        activations = {int(layer[ACTIVATION]) for case in cases.values() for layer in case["layers"]}
        self.assertEqual(activations, {0, 1, 2, 3, 4, 5, 6})
        self.assertIn("6", [layer[ACTIVATION] for layer in cases["hardswish_fused"]["layers"]])
        self.assertEqual(
            [layer[ACTIVATION] for layer in cases["add_fused_activation"]["layers"] if layer[ID] == "17"], ["2", "4"]
        )
        self.assertEqual(
            [layer[SOURCE0 : SOURCE1 + 1] for layer in cases["add_fused_activation"]["layers"]][2:4],
            [["0", "1"], ["2", "2"]],
        )
        self.assertEqual(cases["depthwise_300_groups"]["layers"][2][GROUPS], "300")
        # int8: scales per channel and per layer, int8 weights with a float32 bias
        per_channel = cases["mobilenet_v1_int8_per_channel"]["layers"]
        per_layer = cases["mobilenet_v1_int8_per_layer"]["layers"]
        self.assertEqual(
            [layer[SCALE_COUNT] for layer in per_channel if layer[ID] == "3"], ["8", "8", "16", "16", "32"]
        )
        self.assertEqual({layer[SCALE_COUNT] for layer in per_layer if layer[ID] == "3"}, {"1"})
        self.assertEqual(
            {(layer[DATA_ENCODING], layer[BIAS_ENCODING]) for layer in per_channel if layer[ID] in "13"}, {("5", "0")}
        )
        self.assertTrue(all(int(layer[OUTPUT_SCALE]) != 0 for layer in per_channel))
        # inference_u8: input scale 1/255 (pixel units) and zero point -128
        u8 = cases["cnn_inference_u8"]["fields"]
        self.assertEqual(
            (u8[2], struct.pack("<I", int(u8[10])), u8[11]), ("u8", struct.pack("<f", 1.0 / 255.0), "-128")
        )
        for name in generator.FEATURES:
            self.assertIn(f"feature {name} {ALL_FEATURES[name]}", lines)

    def test_format_cases_are_written(self):
        lines = generator.generate(self.directory, 3, {})
        verdicts = dict(line.split()[1:] for line in lines if line.startswith("format "))
        self.assertEqual(len(verdicts), len(format_cases.format_cases()))
        self.assertGreater(sum(name.startswith("partition_") for name in verdicts), 20)
        self.assertGreater(list(verdicts.values()).count("valid"), 20)
        for name, verdict in verdicts.items():
            model, trainable = self.read(f"format_{name}.model"), self.read(f"format_{name}.trainable")
            try:
                read_model(model, trainable)
                accepted = True
            except FormatError:
                accepted = False
            self.assertEqual(accepted, verdict == "valid", name)

    def test_struct_sizes(self):
        lines = generator.generate(self.directory, 3, {})
        sizes = {line.split()[1]: int(line.split()[2]) for line in lines if line.startswith("size ")}
        self.assertEqual(len(sizes), 5 + 9 + 11)
        self.assertEqual((sizes["ModelHeaderPrefix"], sizes["ModelHeaderV3"], sizes["TensorQuant"]), (36, 44, 12))
        self.assertEqual((sizes["Conv2dHeader"], sizes["Conv2dHeaderV3"], sizes["RecurrentHeaderV3"]), (75, 91, 72))

    def test_feature_selection(self):
        parse = generator.parse_features
        self.assertEqual(parse("add; int8,", 3), {"add": "run", "int8": "run"})
        self.assertEqual(parse("add=validate, int8=run,fused=off", 3), {"add": "validate", "int8": "run"})
        self.assertEqual(parse("", 2), {})
        # with layout 2 the features that need layout 3 are left out
        self.assertEqual(parse("activations=run,add=validate,inference_u8=run", 2), {"activations": "run"})
        with self.assertRaises(SystemExit):
            parse("warp", 3)
        with self.assertRaises(SystemExit):
            parse("add=maybe", 3)
        # a feature in validate mode only changes the mode of its cases
        lines = generator.generate(self.directory, 3, {"activations": "validate"})
        cases = [line.split() for line in lines if line.startswith("case ")]
        self.assertEqual([fields[2] for fields in cases if fields[1] == "standalone_activations"], ["validate"])

    def test_float16_expectation_is_the_float16_simulation(self):
        lines = generator.generate(self.directory, 2, {})
        case = next(line.split() for line in lines if line.startswith("case cnn_float16 "))
        self.assertEqual(case[3], "fp16")
        samples = int(case[13])
        graph = support.small_cnn()
        inputs = self.load("cnn_float16", ".inputs").reshape((samples,) + graph.input_shape)
        outputs = run_float16(graph, inputs, return_all=True)
        expected = np.concatenate([out.reshape(samples, -1) for out in outputs], axis=1)
        np.testing.assert_array_equal(self.load("cnn_float16", ".expected").reshape(samples, -1), expected)
        np.testing.assert_array_equal(expected, round_to_float16(expected))  # every tensor holds float16 values

    def test_rounding_tables(self):
        lines = generator.generate(self.directory, 2, {})
        counts = {line.split()[1]: int(line.split()[2]) for line in lines if line.startswith("rounding ")}
        probes = self.load("rounding_fp16", ".values")
        bits = self.load("rounding_fp16", ".bits", "<u2")
        self.assertEqual((probes.size, bits.size), (counts["fp16"], counts["fp16"]))
        np.testing.assert_array_equal(bits, float32_to_float16_bits(probes))
        with np.errstate(over="ignore", under="ignore"):
            ieee = probes.astype(np.float16).view(np.uint16)
        differs = (bits != ieee) & np.isfinite(probes)
        # the table really contains halves that numpy rounds the other way
        self.assertGreater(int(np.count_nonzero(differs)), 2000)
        # ... and wherever the two differ, the exporter's value is the one further from zero
        away = bits.view(np.float16).astype(np.float64)[differs]
        even = ieee.view(np.float16).astype(np.float64)[differs]
        self.assertTrue(np.all(np.abs(away) > np.abs(even)))
        values = self.load("rounding_int8", ".values")
        scales = self.load("rounding_int8", ".scales")
        quantized = self.load("rounding_int8", ".q", np.int8)
        self.assertEqual((values.size, scales.size, quantized.size), (counts["int8"],) * 3)
        index = int(np.flatnonzero((scales == np.float32(0.5)) & (values == np.float32(1.25)))[0])
        self.assertEqual(int(quantized[index]), 3)  # 2.5 steps: away from zero, numpy's rint gives 2
        index = int(np.flatnonzero((scales == np.float32(0.5)) & (values == np.float32(-1.25)))[0])
        self.assertEqual(int(quantized[index]), -3)
        self.assertEqual(int(quantized[np.flatnonzero(np.isnan(values))[0]]), 0)
        self.assertEqual({int(q) for q in quantized[np.isinf(values)]}, {0})
        self.assertEqual((int(quantized.min()), int(quantized.max())), (-128, 127))


if __name__ == "__main__":
    unittest.main()
