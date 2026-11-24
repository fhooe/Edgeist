"""Whole models through the export pipeline: MobileNetV1-like, MobileNetV2-like, LSTM and GRU classifiers."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import support  # noqa: E402
from nmcm_common.executor import run_graph, run_quantized, run_quantized_u8  # noqa: E402
from nmcm_common.export import ExportOptions, export_graph, write_outputs  # noqa: E402
from nmcm_common.ir import MODEL_INPUT, Graph, GraphError  # noqa: E402
from nmcm_common.nmcf import FormatError, read_model, to_graph  # noqa: E402
from nmcm_common.numeric import round_to_float16  # noqa: E402
from nmcm_common.passes import U8Input, VerificationError  # noqa: E402


def kinds(graph):
    return [node.kind for node in graph.nodes]


def decoded_graph(result):
    return to_graph(read_model(result.images.model, result.images.trainable))


class MobileNetV1Test(unittest.TestCase):
    def setUp(self):
        self.model = support.mobilenet_v1_like()
        self.inputs = support.inputs_for(self.model, 8)

    def test_default_export_keeps_every_layer(self):
        result = export_graph(self.model)
        self.assertEqual(kinds(result.graph), kinds(self.model))
        self.assertEqual(result.images.layout, 3)
        self.assertEqual(result.images.version, "03.00.00")
        self.assertEqual([check.what for check in result.verifications], ["written images decoded"])
        np.testing.assert_allclose(
            run_graph(decoded_graph(result), self.inputs), run_graph(self.model, self.inputs), rtol=1e-5, atol=1e-6
        )

    def test_read_back_is_exact_also_for_float16_and_another_eps(self):
        model = support.mobilenet_v1_like(eps=1e-3)
        for encoding in ("float32", "float16"):
            result = export_graph(model, ExportOptions(param_encoding=encoding), self.inputs)
            check = result.verifications[-1]
            self.assertTrue(check.what.startswith("written images decoded"))
            self.assertEqual(check.max_abs_error, 0.0)
        decoded = decoded_graph(result)
        for original, stored in zip(model.nodes, decoded.nodes):
            if original.kind == "Conv2d":  # float16 parameters, rounded like the runtime rounds
                np.testing.assert_array_equal(
                    stored.params["weight"].data, round_to_float16(original.params["weight"].data)
                )

    def test_layout_2_export(self):
        model = support.mobilenet_v1_like(activation="ReLU")  # ReLU6 is id 12, still valid in layout 2
        for candidate in (model, self.model):
            result = export_graph(candidate, ExportOptions(layout=2, fold_batchnorm=True))
            self.assertEqual(result.images.version, "02.00.00")
            self.assertNotIn("BatchNorm2d", kinds(result.graph))
            np.testing.assert_allclose(
                run_graph(decoded_graph(result), self.inputs), run_graph(candidate, self.inputs), rtol=1e-5, atol=1e-6
            )
        with self.assertRaisesRegex(GraphError, "layout 3"):
            export_graph(model, ExportOptions(layout=2, fuse_activations=True))

    def test_fold_and_fuse(self):
        result = export_graph(self.model, ExportOptions(fold_batchnorm=True, fuse_activations=True), self.inputs)
        self.assertEqual(
            kinds(result.graph),
            ["Conv2d"] * 5 + ["AdaptiveAvgPool2d", "Flatten", "Dropout", "Linear"],
        )
        self.assertEqual([node.activation for node in result.graph.nodes[:5]], ["ReLU6"] * 5)
        self.assertEqual(
            [check.what for check in result.verifications],
            ["fold BatchNorm", "fuse activations", "written images decoded"],
        )
        self.assertEqual(result.verifications[1].max_abs_error, 0.0)
        for check in result.verifications:
            self.assertLessEqual(check.max_abs_error, check.tolerance)
            self.assertEqual(check.samples, 8)
        np.testing.assert_allclose(
            run_graph(decoded_graph(result), self.inputs), run_graph(self.model, self.inputs), rtol=1e-5, atol=1e-6
        )
        self.assertIn("can no longer be trained", result.report())

    def test_int8_export_per_channel_and_per_layer(self):
        for mode in ("per-channel", "per-layer"):
            options = ExportOptions(
                fold_batchnorm=True, fuse_activations=True, quantize=True, conv_weight_scales=mode,
                quantization_tolerance=0.05,
            )  # fmt: skip
            result = export_graph(self.model, options, self.inputs)
            self.assertTrue(result.graph.is_quantized())
            counts = [len(node.weight_scales) for node in result.graph.nodes if node.kind == "Conv2d"]
            self.assertEqual(counts, [8, 8, 16, 16, 32] if mode == "per-channel" else [1] * 5)
            names = [check.what for check in result.verifications]
            self.assertIn("int8 quantisation against the float model", names)
            self.assertEqual(names[-1], "written images decoded and simulated in int8")
            self.assertEqual(result.verifications[-1].max_abs_error, 0.0)
            reference = run_graph(self.model, self.inputs, np.float32)
            simulated = run_quantized(decoded_graph(result), self.inputs)
            self.assertLess(np.abs(simulated - reference).max(), 0.05 * (reference.max() - reference.min()))

    def test_quantisation_needs_folded_batch_norm(self):
        with self.assertRaisesRegex(GraphError, "fold"):
            export_graph(self.model, ExportOptions(quantize=True), self.inputs)

    def test_inference_u8_export(self):
        rng = support.make_rng(7)
        pixels = rng.integers(0, 256, size=(12,) + self.model.input_shape)
        mean, std = (0.5, 0.4, 0.3), (0.25, 0.2, 0.3)
        base = dict(fold_batchnorm=True, fuse_activations=True, quantize=True, quantization_tolerance=0.05)
        # The stem is zero padded: a mean cannot be folded exactly.
        with self.assertRaisesRegex(GraphError, "border"):
            export_graph(self.model, ExportOptions(u8_input=U8Input(mean=mean, std=std), **base), pixels)
        # std only: exact
        result = export_graph(self.model, ExportOptions(u8_input=U8Input(std=std), **base), pixels)
        self.assertEqual((result.graph.input_zero_point, result.graph.input_scale), (-128, float(np.float32(1 / 255))))
        names = [check.what for check in result.verifications]
        self.assertIn("input normalisation fold", names)
        self.assertIn("int8 quantisation against the float model (inference_u8)", names)
        normalised = (pixels / 255.0) / np.array(std).reshape(1, 3, 1, 1)
        reference = run_graph(self.model, normalised, np.float32)
        simulated = run_quantized_u8(decoded_graph(result), pixels)
        self.assertLess(np.abs(simulated - reference).max(), 0.05 * (reference.max() - reference.min()))
        # mean accepted explicitly: reported, interior checked
        options = ExportOptions(u8_input=U8Input(mean=mean, std=std, allow_border_mismatch=True), **base)
        result = export_graph(self.model, options, pixels)
        names = [check.what for check in result.verifications]
        self.assertIn("input normalisation fold, first layer away from the border", names)
        self.assertTrue(any("border mismatch accepted" in name for name in names))
        self.assertIn("WARNING", result.report())

    def test_option_combinations_that_make_no_sense(self):
        with self.assertRaisesRegex(GraphError, "calibration"):
            export_graph(self.model, ExportOptions(fold_batchnorm=True, quantize=True))
        with self.assertRaisesRegex(GraphError, "quantize"):
            export_graph(self.model, ExportOptions(u8_input=U8Input()), self.inputs)
        with self.assertRaisesRegex(GraphError, "layout 3"):
            export_graph(self.model, ExportOptions(layout=2, fold_batchnorm=True, quantize=True), self.inputs)
        with self.assertRaisesRegex(GraphError, "shape"):
            export_graph(self.model, ExportOptions(), self.inputs[:, :, :8])
        with self.assertRaisesRegex(GraphError, "pixel values"):
            options = ExportOptions(fold_batchnorm=True, quantize=True, u8_input=U8Input())
            export_graph(self.model, options, self.inputs)

    def test_too_tight_a_tolerance_fails_the_export(self):
        options = ExportOptions(fold_batchnorm=True, quantize=True, quantization_tolerance=1e-6)
        with self.assertRaises(VerificationError):
            export_graph(self.model, options, self.inputs)
        options.verify = False
        self.assertEqual(export_graph(self.model, options, self.inputs).verifications, [])

    def test_more_than_255_depthwise_groups(self):
        rng = support.make_rng(8)
        graph = Graph((3, 4, 4))
        index = support.conv_bn_act(graph, MODEL_INPUT, rng, 320, 1)
        index = support.conv_bn_act(graph, index, rng, 320, 3, groups=320)
        index = graph.flatten(graph.adaptive_avg_pool2d(index, 1))
        graph.linear(index, support.weights(rng, 3, 320))
        result = export_graph(graph, ExportOptions(fold_batchnorm=True, fuse_activations=True))
        decoded = read_model(result.images.model, result.images.trainable)
        self.assertEqual(decoded.layers[1].fields["groups"], 320)
        with self.assertRaisesRegex(FormatError, "16-bit"):
            export_graph(graph, ExportOptions(layout=2))


class MobileNetV2Test(unittest.TestCase):
    def setUp(self):
        self.model = support.mobilenet_v2_like()
        self.inputs = support.inputs_for(self.model, 8)

    def test_export_with_residual_adds(self):
        result = export_graph(self.model, ExportOptions(fold_batchnorm=True, fuse_activations=True), self.inputs)
        graph = result.graph
        self.assertEqual(kinds(graph).count("Add"), 2)
        self.assertEqual(kinds(graph).count("Conv2d"), 11)
        self.assertFalse(graph.is_chain())
        decoded = read_model(result.images.model, result.images.trainable)
        adds = [layer for layer in decoded.layers if layer.kind == "Add"]
        # stem 0, block0 1..3 + Add 4, block1 5..7, block2 8..10 + Add 11
        self.assertEqual([layer.index for layer in adds], [4, 11])
        self.assertEqual([layer.predecessors for layer in adds], [[0, 3], [7, 10]])
        self.assertEqual([layer.fields["predecessorNr"] for layer in adds], [2, 2])
        self.assertEqual([layer.fields["channels"] for layer in adds], [6, 12])
        np.testing.assert_allclose(
            run_graph(to_graph(decoded), self.inputs), run_graph(self.model, self.inputs), rtol=1e-5, atol=1e-6
        )

    def test_layout_2_cannot_hold_the_model(self):
        with self.assertRaisesRegex(FormatError, "layout 3"):
            export_graph(self.model, ExportOptions(layout=2))

    def test_int8_export(self):
        options = ExportOptions(fold_batchnorm=True, fuse_activations=True, quantize=True, quantization_tolerance=0.05)
        result = export_graph(self.model, options, self.inputs)
        for node in result.graph.nodes:
            self.assertGreater(node.output_scale, 0.0)
        reference = run_graph(self.model, self.inputs, np.float32)
        simulated = run_quantized(decoded_graph(result), self.inputs)
        np.testing.assert_array_equal(simulated.argmax(axis=1), reference.argmax(axis=1))

    def test_hardswish_variant_and_freeze_all(self):
        rng = support.make_rng(9)
        graph = Graph((3, 8, 8))
        index = support.conv_bn_act(graph, MODEL_INPUT, rng, 6, 3, stride=2, activation="HardSwish")
        index = graph.flatten(graph.adaptive_avg_pool2d(index, 1))
        graph.linear(index, support.weights(rng, 3, 6))
        options = ExportOptions(fold_batchnorm=True, fuse_activations=True)
        self.assertEqual(kinds(export_graph(graph, options).graph)[:2], ["Conv2d", "HardSwish"])  # trainable: kept
        options.freeze_all = True
        result = export_graph(graph, options)
        self.assertEqual(kinds(result.graph)[:2], ["Conv2d", "AdaptiveAvgPool2d"])
        self.assertEqual(result.graph.nodes[0].activation, "HardSwish")
        self.assertIn("freeze_all", result.report())
        options.fuse_hardswish = "never"
        self.assertEqual(kinds(export_graph(graph, options).graph)[:2], ["Conv2d", "HardSwish"])


class RecurrentModelTest(unittest.TestCase):
    def test_lstm_and_gru_classifiers(self):
        for kind in ("LSTM", "GRU"):
            for layers in (1, 2):
                with self.subTest(kind=kind, layers=layers):
                    model = support.recurrent_classifier(kind, layers=layers)
                    inputs = support.inputs_for(model, 5)
                    result = export_graph(model, ExportOptions(), inputs)
                    self.assertEqual(kinds(result.graph), [kind] * layers + ["Linear"])
                    if layers > 1:
                        self.assertEqual(result.verifications[0].what, "split stacked recurrent layers")
                        self.assertEqual(result.verifications[0].max_abs_error, 0.0)
                    decoded = read_model(result.images.model, result.images.trainable)
                    self.assertEqual(decoded.header["channelsIn"], 6)  # T
                    self.assertEqual(decoded.header["dimensionInputX"], 4)  # I
                    self.assertEqual(decoded.header["dimensionInputY"], 1)
                    flags = [layer.fields["flags"] for layer in decoded.layers if layer.kind == kind]
                    self.assertEqual(flags, [1] * (layers - 1) + [0])
                    np.testing.assert_allclose(
                        run_graph(to_graph(decoded), inputs), run_graph(model, inputs), rtol=1e-6, atol=1e-7
                    )

    def test_split_can_be_switched_off_but_then_nothing_is_written(self):
        model = support.recurrent_classifier("GRU", layers=2)
        with self.assertRaisesRegex(FormatError, "split"):
            export_graph(model, ExportOptions(split_stacked_recurrent=False))

    def test_recurrent_models_need_layout_3_and_stay_float(self):
        model = support.recurrent_classifier("LSTM")
        with self.assertRaisesRegex(FormatError, "layout 3"):
            export_graph(model, ExportOptions(layout=2))
        with self.assertRaisesRegex(GraphError, "recurrent"):
            export_graph(model, ExportOptions(quantize=True), support.inputs_for(model, 4))


class OutputFilesTest(unittest.TestCase):
    def test_all_files_are_written(self):
        result = export_graph(support.small_cnn(), ExportOptions(fuse_activations=True))
        with tempfile.TemporaryDirectory() as directory:
            headers = os.path.join(directory, "generated")
            written = write_outputs(result, directory, headers)
            names = sorted(os.path.relpath(path, directory) for path in written)
            self.assertEqual(
                names,
                sorted(["model.hex", "model_trainable.hex", "model.json", "generated/model_types.h",
                        "generated/model_structs.h", "generated/model_enums.h"]),
            )  # fmt: skip
            with open(os.path.join(directory, "model.hex"), "rb") as handle:
                self.assertEqual(handle.read(), result.images.model)
            with open(os.path.join(directory, "model_trainable.hex"), "rb") as handle:
                self.assertEqual(handle.read(), result.images.trainable)
            with open(os.path.join(headers, "model_types.h")) as handle:
                self.assertIn('VERSION_STR = "03.00.00"', handle.read())
            only_hex = write_outputs(result, os.path.join(directory, "second"), None, write_json=False)
            self.assertEqual(len(only_hex), 2)


if __name__ == "__main__":
    unittest.main()
