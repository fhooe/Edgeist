"""Quantisation calibration, the int8 simulation and the ``inference_u8`` convention (plan section 4)."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import support  # noqa: E402
from nmcm_common.executor import (  # noqa: E402
    dequantize,
    evaluate_node,
    quantize,
    round_half_away,
    run_graph,
    run_quantized,
    run_quantized_u8,
)
from nmcm_common.ir import MODEL_INPUT, Graph, GraphError, UnsupportedError  # noqa: E402
from nmcm_common.passes import (  # noqa: E402
    U8Input,
    VerificationError,
    affine_parameters,
    calibrate,
    fold_batchnorm,
    fold_input_normalization,
    fuse_activations,
    normalize_input,
    quantize_weights,
    verify_equivalent,
    verify_quantized,
)


def prepared(model):
    """Folds BatchNorm and fuses activations with all parameters frozen, as an int8 export would."""
    graph = model.copy()
    for node in graph.nodes:
        for param in node.params.values():
            param.trainable = False
    graph, _ = fold_batchnorm(graph)
    graph, _ = fuse_activations(graph)
    return graph


class PrimitivesTest(unittest.TestCase):
    def test_rounding_is_half_away_from_zero(self):
        np.testing.assert_array_equal(
            round_half_away(np.array([-2.5, -1.5, -0.5, -0.4, 0.4, 0.5, 1.5, 2.5])), [-3, -2, -1, 0, 0, 1, 2, 3]
        )

    def test_quantize_and_dequantize(self):
        q = quantize(np.array([-100.0, -0.26, 0.0, 0.24, 0.25, 100.0]), 0.5, 10)
        np.testing.assert_array_equal(q, [-128, 9, 10, 10, 11, 127])
        self.assertEqual(q.dtype, np.int8)
        np.testing.assert_allclose(dequantize(q, 0.5, 10), [-69.0, -0.5, 0.0, 0.0, 0.5, 58.5])

    def test_quantize_rounds_halves_away_from_zero_and_maps_non_finite_values_to_zero(self):
        scale = 1.0 / 64.0  # exact in float32, so k + 0.5 steps are exact halves
        steps = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 126.5, 127.5, -128.5, -129.5])
        np.testing.assert_array_equal(quantize(steps * scale, scale, 0), [-3, -2, -1, 1, 2, 3, 127, 127, -128, -128])
        np.testing.assert_array_equal(quantize(steps[:6] * scale, scale, 10), [7, 8, 9, 11, 12, 13])
        with np.errstate(invalid="ignore"):
            np.testing.assert_array_equal(quantize(np.array([np.nan, np.inf, -np.inf]), scale, 0), [0, 0, 0])
            np.testing.assert_array_equal(quantize(np.array([np.nan, np.inf]), scale, -7), [-7, -7])

    def test_quantize_equals_the_runtime_statement_by_statement(self):
        # quantize_int8() of runtime/src/numeric.cpp on float32 scalars: a value or scale that is
        # not usable gives the zero point; else round(value / scale) + zero point, clamped. The
        # rounding of the reference is exact (a float32 is a float64).
        def runtime(value: np.float32, scale: np.float32, zero_point: int) -> int:
            zero = np.float32(zero_point)
            if not np.isfinite(value) or not np.isfinite(scale) or not scale > 0:
                return int(min(max(zero, np.float32(-128)), np.float32(127)))
            with np.errstate(over="ignore", divide="ignore"):
                quotient = float(np.float32(value) / np.float32(scale))
            rounded = quotient if math.isinf(quotient) else math.copysign(math.floor(abs(quotient) + 0.5), quotient)
            with np.errstate(over="ignore"):
                quantized = np.float32(rounded) + zero
            return int(min(max(quantized, np.float32(-128)), np.float32(127)))

        rng = support.make_rng(207)
        below = np.nextafter(np.float32(0.5), np.float32(0))
        values = np.concatenate([
            np.float32([0.0, below, -below, 0.5, -0.5, 1.5, -2.5, 126.5, 127.5, -128.5, 1e30, -1e30, 3.0e38, -3.0e38, 1e-30]),
            (rng.standard_normal(400) * 3).astype(np.float32),
            (np.arange(-140, 140) + 0.5).astype(np.float32),
        ])  # fmt: skip
        values = np.concatenate([values, np.nextafter(values, np.float32(np.inf)), np.nextafter(values, np.float32(-np.inf))])
        for scale in (1.0, 1.0 / 64.0, 0.02, 1.0 / 255.0, 1e-9, 3.0e-39, 7.5):
            for zero_point in (0, -128, 127, 20, -7):
                expected = [runtime(v, np.float32(scale), zero_point) for v in values]
                np.testing.assert_array_equal(quantize(values, scale, zero_point), expected, err_msg=f"scale {scale}, zero point {zero_point}")

    def test_a_quotient_beyond_float32_saturates(self):
        # The value is finite, value / scale is not: the runtime rounds infinity to infinity and the
        # clamp brings it to the end of the range. Only a value that is itself not finite becomes
        # the zero point.
        big = np.float32(3.0e38)
        for zero_point in (0, -128, 20):
            np.testing.assert_array_equal(
                quantize(np.array([big, -big, 1.0e30, -1.0e30], dtype=np.float32), 1.0e-9, zero_point), [127, -128, 127, -128]
            )
            np.testing.assert_array_equal(quantize(np.array([np.nan, np.inf, -np.inf]), 1.0e-9, zero_point), [zero_point] * 3)

    def test_the_largest_value_below_one_half_rounds_to_zero(self):
        below = np.nextafter(np.float32(0.5), np.float32(0))
        np.testing.assert_array_equal(quantize(np.array([below, -below, 0.5, -0.5], dtype=np.float32), 1.0, 0), [0, 0, 1, -1])
        np.testing.assert_array_equal(quantize(np.array([below, -below], dtype=np.float32), 1.0, 3), [3, 3])

    def test_a_scale_that_is_not_a_positive_number_gives_the_zero_point(self):
        for scale in (0.0, -0.5, float("nan"), float("inf")):
            np.testing.assert_array_equal(quantize(np.array([-3.0, 0.0, 1e30]), scale, 9), [9, 9, 9])

    def test_weight_halves_go_away_from_zero(self):
        # max |w| = 127 makes the scale exactly 1, so 2.5 and -3.5 are exact halves
        weight = np.array([[127.0, 2.5, -3.5, 0.5, -0.5, 1.49]], dtype=np.float32)
        quantized, scales = quantize_weights(weight, per_channel=True)
        self.assertEqual(float(scales[0]), 1.0)
        np.testing.assert_array_equal(quantized, [[127, 3, -4, 1, -1, 1]])

    def test_affine_parameters_cover_the_range_and_zero(self):
        for low, high in ((-1.0, 3.0), (0.5, 2.0), (-4.0, -1.0), (0.0, 6.0), (-0.3, 0.1)):
            scale, zero_point = affine_parameters(low, high)
            self.assertTrue(-128 <= zero_point <= 127)
            self.assertEqual(scale, float(np.float32(scale)))
            real_low = (-128 - zero_point) * scale
            real_high = (127 - zero_point) * scale
            self.assertLessEqual(real_low, min(low, 0.0) + scale)
            self.assertGreaterEqual(real_high, max(high, 0.0) - scale)
            # 0 is represented exactly
            self.assertEqual(float(dequantize(quantize(np.array([0.0]), scale, zero_point), scale, zero_point)[0]), 0.0)
        self.assertEqual(affine_parameters(0.0, 6.0)[1], -128)  # a ReLU6 output uses the whole int8 range
        self.assertEqual(affine_parameters(0.0, 0.0), (1.0, 0))

    def test_weight_quantisation_error_is_half_a_step(self):
        rng = support.make_rng(61)
        weight = support.weights(rng, 6, 3, 3, 3) * np.array([0.01, 0.1, 1, 5, 20, 0]).reshape(-1, 1, 1, 1)
        quantized, scales = quantize_weights(weight, per_channel=True)
        self.assertEqual(quantized.dtype, np.int8)
        self.assertEqual(scales.shape, (6,))
        self.assertEqual(scales.dtype, np.float32)
        self.assertTrue(np.all(np.abs(quantized.astype(int)) <= 127))
        error = np.abs(quantized * scales.reshape(-1, 1, 1, 1).astype(np.float64) - weight)
        self.assertTrue(np.all(error <= 0.5 * scales.reshape(-1, 1, 1, 1) * (1 + 1e-6)))
        # every non-zero channel uses the full range; the all-zero channel gets scale 1
        self.assertTrue(np.all(np.abs(quantized[:5]).reshape(5, -1).max(axis=1) == 127))
        self.assertEqual(scales[5], 1.0)
        np.testing.assert_array_equal(quantized[5], 0)
        per_layer, scale = quantize_weights(weight, per_channel=False)
        self.assertEqual(scale.shape, (1,))
        self.assertAlmostEqual(float(scale[0]), float(np.abs(weight).max() / 127), places=6)


class CalibrationTest(unittest.TestCase):
    def setUp(self):
        self.float_graph = prepared(support.mobilenet_v2_like())
        self.inputs = support.inputs_for(self.float_graph, 12)
        self.quantized, self.log = calibrate(self.float_graph, self.inputs)

    def test_every_tensor_has_scale_and_zero_point(self):
        self.assertGreater(self.quantized.input_scale, 0.0)
        for node in self.quantized.nodes:
            self.assertGreater(node.output_scale, 0.0)
            self.assertTrue(-128 <= node.output_zero_point <= 127)
        self.assertTrue(self.quantized.is_quantized())
        self.assertFalse(self.float_graph.is_quantized())  # the input graph is untouched

    def test_input_parameters_come_from_the_calibration_range(self):
        expected = affine_parameters(float(self.inputs.min()), float(self.inputs.max()))
        self.assertEqual((self.quantized.input_scale, self.quantized.input_zero_point), expected)

    def test_weights_bias_and_scales(self):
        for original, node in zip(self.float_graph.nodes, self.quantized.nodes):
            if node.kind == "Conv2d":
                self.assertEqual(node.params["weight"].data.dtype, np.int8)
                self.assertEqual(node.weight_scales.shape, (node.params["weight"].data.shape[0],))  # per channel
                self.assertEqual(node.params["bias"].data.dtype, np.float32)
                np.testing.assert_array_equal(node.params["bias"].data, original.params["bias"].data)
            elif node.kind == "Linear":
                self.assertEqual(node.weight_scales.shape, (1,))  # per layer
            else:
                self.assertIsNone(node.weight_scales)

    def test_output_parameters_follow_the_observed_ranges(self):
        outputs = run_graph(self.float_graph, self.inputs, np.float32, return_all=True)
        for index, node in enumerate(self.quantized.nodes):
            if node.kind in ("Flatten", "Dropout", "MaxPool2d"):
                source = self.quantized.nodes[node.inputs[0]]
                self.assertEqual(
                    (node.output_scale, node.output_zero_point), (source.output_scale, source.output_zero_point)
                )
            else:
                expected = affine_parameters(float(outputs[index].min()), float(outputs[index].max()))
                self.assertEqual((node.output_scale, node.output_zero_point), expected)
            if node.activation == "ReLU6" or node.kind == "ReLU6":
                self.assertEqual(node.output_zero_point, -128)

    def test_per_layer_conv_scales(self):
        quantized, _ = calibrate(self.float_graph, self.inputs, conv_weight_scales="per-layer")
        for node in quantized.nodes:
            if node.kind == "Conv2d":
                self.assertEqual(node.weight_scales.shape, (1,))
        verify_quantized("per layer", self.float_graph, quantized, self.inputs, 0.25)

    def test_quantised_output_is_close_to_the_float_output(self):
        result = verify_quantized("int8", self.float_graph, self.quantized, self.inputs, 0.05)
        self.assertGreater(result.max_abs_error, 0.0)
        self.assertLessEqual(result.max_abs_error, result.tolerance)
        reference = run_graph(self.float_graph, self.inputs, np.float32)
        simulated = run_quantized(self.quantized, self.inputs)
        np.testing.assert_array_equal(simulated.argmax(axis=1), reference.argmax(axis=1))

    def test_verification_fails_on_a_wrong_scale(self):
        broken = self.quantized.copy()
        broken.nodes[0].weight_scales = broken.nodes[0].weight_scales * 3.0
        with self.assertRaisesRegex(VerificationError, "quantisation error"):
            verify_quantized("int8", self.float_graph, broken, self.inputs, 0.05)

    def test_integer_accumulation_matches_a_float_evaluation_layer_by_layer(self):
        """Second implementation: each layer computed in float64 from the dequantised int8 inputs."""
        graph = self.quantized
        tensors = run_quantized(graph, self.inputs, return_all=True)
        input_q = quantize(self.inputs, graph.input_scale, graph.input_zero_point)
        total = 0
        different = 0
        for index, node in enumerate(graph.nodes):
            real_inputs = []
            for source in node.inputs:
                if source == MODEL_INPUT:
                    q, scale, zero_point = input_q, graph.input_scale, graph.input_zero_point
                else:
                    q = tensors[source]
                    scale, zero_point = graph.nodes[source].output_scale, graph.nodes[source].output_zero_point
                real_inputs.append((q.astype(np.float64) - zero_point) * scale)
            real = evaluate_node(node, real_inputs, np.float64)  # int8 weights enter as q * weight scale
            expected = np.clip(round_half_away(real / node.output_scale) + node.output_zero_point, -128, 127)
            difference = np.abs(expected - tensors[index].astype(np.float64))
            self.assertLessEqual(difference.max(), 1.0, f"layer {index} ({node.kind})")
            total += difference.size
            different += int(np.count_nonzero(difference))
        self.assertLess(different / total, 0.01)  # only rounding ties may differ

    def test_scale_preserving_layers_are_exact(self):
        graph = Graph((2, 6, 6))
        conv = graph.conv2d(MODEL_INPUT, support.weights(support.make_rng(62), 3, 2, 3, 3), padding=1)
        pooled = graph.max_pool2d(conv, 2)
        dropped = graph.dropout(pooled, 0.3)
        graph.flatten(dropped)
        x = support.inputs_for(graph, 5)
        quantized, _ = calibrate(graph, x)
        tensors = run_quantized(quantized, x, return_all=True)
        # MaxPool2d on int8 values equals int8 max pooling, Dropout and Flatten copy
        expected = tensors[0].reshape(5, 3, 3, 2, 3, 2).max(axis=(3, 5))
        np.testing.assert_array_equal(tensors[1], expected)
        np.testing.assert_array_equal(tensors[2], tensors[1])
        np.testing.assert_array_equal(tensors[3], tensors[1].reshape(5, -1))

    def test_unbatched_inputs_and_already_quantised_layers(self):
        single = run_quantized(self.quantized, self.inputs[0])
        np.testing.assert_array_equal(single, run_quantized(self.quantized, self.inputs[:1])[0])
        tensors = run_quantized(self.quantized, self.inputs[0], return_all=True)
        self.assertEqual(tensors[0].shape, self.quantized.nodes[0].output_shape)
        # passes leave quantised layers alone
        self.assertEqual(len(fold_batchnorm(self.quantized)[0].nodes), len(self.quantized.nodes))
        self.assertEqual(len(fuse_activations(self.quantized)[0].nodes), len(self.quantized.nodes))

    def test_whole_models(self):
        for model, tolerance in (
            (support.mobilenet_v1_like(), 0.05),
            (support.small_cnn(), 0.05),
            (support.mlp(), 0.05),
        ):
            graph = prepared(model)
            x = support.inputs_for(graph, 16)
            quantized, _ = calibrate(graph, x)
            verify_quantized("int8", graph, quantized, x, tolerance)

    def test_rejections(self):
        with self.assertRaisesRegex(UnsupportedError, "fold"):
            calibrate(support.mobilenet_v1_like(), support.inputs_for(support.mobilenet_v1_like()))
        recurrent = support.recurrent_classifier("LSTM")
        with self.assertRaisesRegex(UnsupportedError, "recurrent"):
            calibrate(recurrent, support.inputs_for(recurrent))
        with self.assertRaisesRegex(GraphError, "already quantised"):
            calibrate(self.quantized, self.inputs)
        with self.assertRaisesRegex(GraphError, "shape"):
            calibrate(self.float_graph, self.inputs[0])
        with self.assertRaises(GraphError):
            calibrate(self.float_graph, self.inputs, conv_weight_scales="per-kernel")
        with self.assertRaisesRegex(GraphError, "calibration pass"):
            run_quantized(self.float_graph, self.inputs)


class U8InputTest(unittest.TestCase):
    def setUp(self):
        self.rng = support.make_rng(71)
        self.mean = (0.485, 0.456, 0.406)
        self.std = (0.229, 0.224, 0.225)
        self.pixels = self.rng.integers(0, 256, size=(10, 3, 12, 12))

    def unpadded_model(self):
        graph = Graph((3, 12, 12))
        conv = graph.conv2d(
            MODEL_INPUT, support.weights(self.rng, 6, 3, 3, 3), support.bias(self.rng, 6), stride=2, trainable=False
        )
        act = graph.activation("ReLU6", conv)
        pooled = graph.adaptive_avg_pool2d(act, 1)
        flat = graph.flatten(pooled)
        graph.linear(flat, support.weights(self.rng, 4, 6), support.bias(self.rng, 4), trainable=False)
        return graph

    def test_fold_is_exact_without_padding(self):
        graph = self.unpadded_model()
        folded, log = fold_input_normalization(graph, self.mean, self.std)
        self.assertEqual(len(log), 1)
        unit = self.pixels / 255.0
        original = run_graph(graph, normalize_input(unit, self.mean, self.std))
        np.testing.assert_allclose(run_graph(folded, unit), original, rtol=1e-5, atol=1e-6)

    def test_fold_into_grouped_conv_and_linear(self):
        grouped = Graph((4, 5, 5))
        grouped.conv2d(MODEL_INPUT, support.weights(self.rng, 6, 2, 3, 3), groups=2)
        mean, std = (0.1, 0.2, 0.3, 0.4), (0.5, 1.0, 2.0, 4.0)
        x = self.rng.uniform(0, 1, size=(3, 4, 5, 5))
        folded, _ = fold_input_normalization(grouped, mean, std)
        np.testing.assert_allclose(
            run_graph(folded, x), run_graph(grouped, normalize_input(x, mean, std)), rtol=1e-5, atol=1e-6
        )
        linear = Graph((5,))
        linear.linear(MODEL_INPUT, support.weights(self.rng, 3, 5), support.bias(self.rng, 3))
        x = self.rng.uniform(0, 1, size=(4, 5))
        folded, _ = fold_input_normalization(linear, (0.5,), (0.25,))
        np.testing.assert_allclose(
            run_graph(folded, x), run_graph(linear, normalize_input(x, (0.5,), (0.25,))), rtol=1e-5, atol=1e-6
        )

    def test_padded_first_conv_with_a_mean_is_refused(self):
        graph = prepared(support.mobilenet_v1_like(size=12))
        with self.assertRaisesRegex(UnsupportedError, "border"):
            fold_input_normalization(graph, self.mean, self.std)
        # without a mean the fold is exact even with padding
        folded, log = fold_input_normalization(graph, (0.0,), self.std)
        unit = self.pixels / 255.0
        np.testing.assert_allclose(
            run_graph(folded, unit), run_graph(graph, normalize_input(unit, (0.0,), self.std)), rtol=1e-5, atol=1e-6
        )
        self.assertFalse(any(line.startswith("WARNING") for line in log))

    def test_accepted_border_mismatch_is_exact_away_from_the_border(self):
        graph = prepared(support.mobilenet_v1_like(size=12))
        folded, log = fold_input_normalization(graph, self.mean, self.std, allow_border_mismatch=True)
        self.assertTrue(any(line.startswith("WARNING") for line in log))
        unit = self.pixels / 255.0
        original = run_graph(graph, normalize_input(unit, self.mean, self.std), return_all=True)[0]
        changed = run_graph(folded, unit, return_all=True)[0]
        # stride 2, padding 1, kernel 3 on 12 pixels: output row/column 0 touches the padding, 1..5 do not
        np.testing.assert_allclose(changed[:, :, 1:, 1:], original[:, :, 1:, 1:], rtol=1e-5, atol=1e-6)
        self.assertGreater(np.abs(changed[:, :, 0, :] - original[:, :, 0, :]).max(), 1e-3)

    def test_fold_needs_a_single_conv_or_linear_first_layer(self):
        graph = Graph((3, 4, 4))
        graph.activation("ReLU", MODEL_INPUT)
        with self.assertRaises(UnsupportedError):
            fold_input_normalization(graph, self.mean, self.std)
        with self.assertRaises(GraphError):
            fold_input_normalization(self.unpadded_model(), (0.1, 0.2), self.std)
        with self.assertRaises(GraphError):
            fold_input_normalization(self.unpadded_model(), self.mean, (1.0, 0.0, 1.0))

    def test_u8_convention(self):
        folded, _ = fold_input_normalization(self.unpadded_model(), self.mean, self.std)
        folded, _ = fuse_activations(folded)
        u8 = U8Input(mean=self.mean, std=self.std)
        unit = (self.pixels * u8.scale).astype(np.float32)
        quantized, log = calibrate(folded, unit, u8_input=u8)
        self.assertEqual(quantized.input_zero_point, -128)
        self.assertEqual(quantized.input_scale, float(np.float32(1.0 / 255.0)))
        self.assertIn("inference_u8", log[0])
        # inference_u8(pixel) is inference(pixel * scale): the int8 tensors are identical
        from_pixels = run_quantized_u8(quantized, self.pixels, return_all=True)
        from_floats = run_quantized(quantized, unit, return_all=True)
        for a, b in zip(from_pixels, from_floats):
            np.testing.assert_array_equal(a, b)
        # the quantised input is pixel - 128, covering the whole int8 range
        every = np.arange(256).reshape(1, 1, 16, 16).repeat(3, axis=1)
        wide = Graph((3, 16, 16))
        wide.flatten(MODEL_INPUT)
        wide_q, _ = calibrate(wide, (every * u8.scale).astype(np.float32), u8_input=u8)
        np.testing.assert_array_equal(
            run_quantized_u8(wide_q, every, return_all=True)[0][0, :256], np.arange(256) - 128
        )
        verify_quantized("u8", folded, quantized, unit, 0.05, u8_pixels=self.pixels)

    def test_u8_calibration_inputs_must_be_scaled_pixels(self):
        folded = self.unpadded_model()
        with self.assertRaisesRegex(GraphError, "pixel \\* scale"):
            calibrate(folded, self.pixels.astype(np.float32), u8_input=U8Input())
        quantized, _ = calibrate(folded, (self.pixels / 255.0).astype(np.float32), u8_input=U8Input())
        with self.assertRaisesRegex(GraphError, "integers in"):
            run_quantized_u8(quantized, self.pixels + 0.5)

    def test_fold_keeps_equivalence_in_the_pass_verifier(self):
        graph = self.unpadded_model()
        folded, _ = fold_input_normalization(graph, (0.0,), (1.0,))  # identity normalisation
        result = verify_equivalent("identity", graph, folded, support.inputs_for(graph, 3))
        self.assertLessEqual(result.max_abs_error, result.tolerance)


if __name__ == "__main__":
    unittest.main()
