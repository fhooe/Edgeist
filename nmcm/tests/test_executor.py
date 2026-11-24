"""Numpy reference executor, checked against plain-loop implementations written out in this file."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import support  # noqa: E402
from nmcm_common.executor import apply_activation, run_float16, run_graph  # noqa: E402
from nmcm_common.ir import MODEL_INPUT, Graph, GraphError  # noqa: E402
from nmcm_common.numeric import round_to_float16  # noqa: E402


def naive_conv2d(x, weight, bias, stride, padding, dilation, groups):
    """The loop nest of ``Conv2DLayer::forward`` in the runtime (one sample, float64)."""
    channels, height, width = x.shape
    out_channels, per_group, kernel_h, kernel_w = weight.shape
    out_h = (height + 2 * padding[0] - dilation[0] * (kernel_h - 1) - 1) // stride[0] + 1
    out_w = (width + 2 * padding[1] - dilation[1] * (kernel_w - 1) - 1) // stride[1] + 1
    out = np.zeros((out_channels, out_h, out_w))
    out_per_group = out_channels // groups
    for g in range(groups):
        for ocg in range(out_per_group):
            oc = g * out_per_group + ocg
            for oy in range(out_h):
                for ox in range(out_w):
                    acc = 0.0 if bias is None else float(bias[oc])
                    for icg in range(per_group):
                        ic = g * per_group + icg
                        for ky in range(kernel_h):
                            for kx in range(kernel_w):
                                in_y = oy * stride[0] + ky * dilation[0] - padding[0]
                                in_x = ox * stride[1] + kx * dilation[1] - padding[1]
                                if 0 <= in_y < height and 0 <= in_x < width:
                                    acc += float(x[ic, in_y, in_x]) * float(weight[oc, icg, ky, kx])
                    out[oc, oy, ox] = acc
    return out


def naive_max_pool2d(x, kernel, stride, padding, dilation):
    channels, height, width = x.shape
    out_h = (height + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1
    out_w = (width + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1
    out = np.zeros((channels, out_h, out_w))
    for c in range(channels):
        for oy in range(out_h):
            for ox in range(out_w):
                best = -math.inf
                for ky in range(kernel):
                    for kx in range(kernel):
                        in_y = oy * stride + ky * dilation - padding
                        in_x = ox * stride + kx * dilation - padding
                        if 0 <= in_y < height and 0 <= in_x < width:
                            best = max(best, float(x[c, in_y, in_x]))
                out[c, oy, ox] = best
    return out


def naive_adaptive_avg_pool2d(x, out_h, out_w):
    """Window bounds as in ``AdaptiveAvgPool2DLayer`` of the runtime."""
    channels, height, width = x.shape
    out = np.zeros((channels, out_h, out_w))
    for c in range(channels):
        for oy in range(out_h):
            y0, y1 = (oy * height) // out_h, ((oy + 1) * height + out_h - 1) // out_h
            for ox in range(out_w):
                x0, x1 = (ox * width) // out_w, ((ox + 1) * width + out_w - 1) // out_w
                out[c, oy, ox] = sum(float(x[c, iy, ix]) for iy in range(y0, y1) for ix in range(x0, x1)) / (
                    (y1 - y0) * (x1 - x0)
                )
    return out


def _sigmoid(value):
    return 1.0 / (1.0 + math.exp(-value))


def naive_lstm(x, w_ih, w_hh, b_ih, b_hh, hidden):
    """One LSTM layer, scalar arithmetic, gate order i, f, g, o (plan section 3.2)."""
    h = [0.0] * hidden
    c = [0.0] * hidden
    outputs = []
    for step in range(x.shape[0]):
        gates = []
        for row in range(4 * hidden):
            value = float(b_ih[row]) + float(b_hh[row])
            value += sum(float(w_ih[row, k]) * float(x[step, k]) for k in range(x.shape[1]))
            value += sum(float(w_hh[row, k]) * h[k] for k in range(hidden))
            gates.append(value)
        new_h, new_c = [], []
        for j in range(hidden):
            i = _sigmoid(gates[j])
            f = _sigmoid(gates[hidden + j])
            g = math.tanh(gates[2 * hidden + j])
            o = _sigmoid(gates[3 * hidden + j])
            cell = f * c[j] + i * g
            new_c.append(cell)
            new_h.append(o * math.tanh(cell))
        h, c = new_h, new_c
        outputs.append(list(h))
    return np.array(outputs)


def naive_gru(x, w_ih, w_hh, b_ih, b_hh, hidden):
    """One GRU layer, gate order r, z, n; n = tanh(W_in x + b_in + r * (W_hn h + b_hn)); h' = (1 - z) n + z h."""
    h = [0.0] * hidden
    outputs = []
    for step in range(x.shape[0]):
        from_input = [
            float(b_ih[row]) + sum(float(w_ih[row, k]) * float(x[step, k]) for k in range(x.shape[1]))
            for row in range(3 * hidden)
        ]
        from_state = [
            float(b_hh[row]) + sum(float(w_hh[row, k]) * h[k] for k in range(hidden)) for row in range(3 * hidden)
        ]
        new_h = []
        for j in range(hidden):
            r = _sigmoid(from_input[j] + from_state[j])
            z = _sigmoid(from_input[hidden + j] + from_state[hidden + j])
            n = math.tanh(from_input[2 * hidden + j] + r * from_state[2 * hidden + j])
            new_h.append((1.0 - z) * n + z * h[j])
        h = new_h
        outputs.append(list(h))
    return np.array(outputs)


class LayerTest(unittest.TestCase):
    def setUp(self):
        self.rng = support.make_rng(11)

    def test_linear(self):
        graph = Graph((3,))
        graph.linear(MODEL_INPUT, [[1.0, 2.0, 3.0], [-1.0, 0.5, 0.0]], [0.5, -0.25])
        np.testing.assert_allclose(run_graph(graph, [1.0, -1.0, 2.0]), [1.0 - 2.0 + 6.0 + 0.5, -1.0 - 0.5 - 0.25])

    def test_linear_without_bias(self):
        graph = Graph((2,))
        graph.linear(MODEL_INPUT, [[2.0, 3.0]])
        np.testing.assert_allclose(run_graph(graph, [[1.0, 1.0], [0.5, -1.0]]), [[5.0], [-2.0]])

    def test_conv2d_against_the_runtime_loop_nest(self):
        cases = [
            # channels, out, kernel, stride, padding, dilation, groups, input size
            (3, 4, (3, 3), (1, 1), (1, 1), (1, 1), 1, (7, 6)),
            (2, 3, (3, 2), (2, 1), (0, 1), (1, 1), 1, (9, 5)),
            (4, 4, (3, 3), (2, 2), (1, 1), (1, 1), 4, (8, 8)),  # depthwise
            (4, 6, (1, 1), (1, 1), (0, 0), (1, 1), 2, (5, 4)),  # grouped pointwise
            (2, 2, (3, 3), (1, 2), (2, 2), (2, 2), 1, (9, 10)),  # dilation
            (6, 12, (3, 3), (1, 1), (1, 0), (1, 1), 3, (6, 7)),  # two outputs per group
        ]
        for channels, out, kernel, stride, padding, dilation, groups, size in cases:
            with self.subTest(channels=channels, out=out, kernel=kernel, groups=groups):
                weight = support.weights(self.rng, out, channels // groups, *kernel)
                bias = support.bias(self.rng, out)
                graph = Graph((channels,) + size)
                graph.conv2d(
                    MODEL_INPUT, weight, bias, stride=stride, padding=padding, dilation=dilation, groups=groups
                )
                x = self.rng.standard_normal((2, channels) + size).astype(np.float32)
                got = run_graph(graph, x)
                for sample in range(2):
                    expected = naive_conv2d(x[sample], weight, bias, stride, padding, dilation, groups)
                    np.testing.assert_allclose(got[sample], expected, rtol=1e-12, atol=1e-12)

    def test_max_pool2d_against_the_runtime_loop_nest(self):
        for kernel, stride, padding, dilation, size in (
            (2, 2, 0, 1, (6, 8)),
            (3, 2, 1, 1, (7, 7)),
            (3, 1, 1, 2, (9, 6)),
        ):
            with self.subTest(kernel=kernel, stride=stride, padding=padding, dilation=dilation):
                graph = Graph((3,) + size)
                graph.max_pool2d(MODEL_INPUT, kernel, stride, padding, dilation)
                x = self.rng.standard_normal((3,) + size).astype(np.float32)
                np.testing.assert_array_equal(
                    run_graph(graph, x), naive_max_pool2d(x, kernel, stride, padding, dilation)
                )

    def test_adaptive_avg_pool2d_against_the_runtime_window_formula(self):
        for size, out in (((7, 9), (2, 3)), ((8, 8), (1, 1)), ((5, 6), (5, 6)), ((4, 10), (3, 4))):
            with self.subTest(size=size, out=out):
                graph = Graph((2,) + size)
                graph.adaptive_avg_pool2d(MODEL_INPUT, out)
                x = self.rng.standard_normal((2,) + size).astype(np.float32)
                np.testing.assert_allclose(run_graph(graph, x), naive_adaptive_avg_pool2d(x, *out), rtol=1e-12)

    def test_adaptive_avg_pool1d(self):
        graph = Graph((2, 7))
        graph.adaptive_avg_pool1d(MODEL_INPUT, 3)
        x = np.arange(14, dtype=np.float32).reshape(2, 7)
        # windows: [0, 3), [2, 5), [4, 7)
        expected = np.stack([x[:, 0:3].mean(axis=1), x[:, 2:5].mean(axis=1), x[:, 4:7].mean(axis=1)], axis=1)
        np.testing.assert_allclose(run_graph(graph, x), expected, rtol=1e-12)

    def test_batch_norm(self):
        graph = Graph((2, 1, 2))
        graph.batch_norm(MODEL_INPUT, [2.0, 3.0], [0.5, -0.5], [1.5, 3.5], [0.25, 0.25], eps=1e-5)
        x = np.array([[[1.0, 2.0]], [[3.0, 4.0]]])
        inv = 1.0 / math.sqrt(0.25 + 1e-5)
        expected = np.array(
            [[[(1.0 - 1.5) * inv * 2 + 0.5, (2.0 - 1.5) * inv * 2 + 0.5]],
             [[(3.0 - 3.5) * inv * 3 - 0.5, (4.0 - 3.5) * inv * 3 - 0.5]]]
        )  # fmt: skip
        np.testing.assert_allclose(run_graph(graph, x), expected, rtol=1e-12)
        vector = Graph((2,))
        vector.batch_norm(MODEL_INPUT, [2.0, 3.0], [0.5, -0.5], [1.5, 3.5], [0.25, 0.25])
        np.testing.assert_allclose(run_graph(vector, [1.0, 3.0]), [expected[0, 0, 0], expected[1, 0, 0]], rtol=1e-12)

    def test_flatten_is_channel_major_and_dropout_is_identity(self):
        graph = Graph((2, 2, 3))
        index = graph.dropout(MODEL_INPUT, 0.5)
        graph.flatten(index)
        x = np.arange(12, dtype=np.float32).reshape(2, 2, 3)
        np.testing.assert_array_equal(run_graph(graph, x), np.arange(12))

    def test_activation_values(self):
        x = np.array([-7.0, -3.0, -1.0, 0.0, 1.0, 3.0, 7.0])
        np.testing.assert_allclose(apply_activation("ReLU", x), [0, 0, 0, 0, 1, 3, 7])
        np.testing.assert_allclose(apply_activation("ReLU6", x), [0, 0, 0, 0, 1, 3, 6])
        np.testing.assert_allclose(apply_activation("HardSigmoid", x), [0, 0, 2 / 6, 0.5, 4 / 6, 1, 1])
        np.testing.assert_allclose(apply_activation("HardSwish", x), [0, 0, -2 / 6, 0, 4 / 6, 3, 7])
        np.testing.assert_allclose(apply_activation("Sigmoid", x), [1 / (1 + math.exp(-v)) for v in x], rtol=1e-12)
        np.testing.assert_allclose(apply_activation("Tanh", x), [math.tanh(v) for v in x], rtol=1e-12)
        np.testing.assert_array_equal(apply_activation("None", x), x)
        with self.assertRaises(GraphError):
            apply_activation("Swish", x)

    def test_sigmoid_does_not_overflow(self):
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            values = apply_activation("Sigmoid", np.array([-800.0, 800.0]))
        np.testing.assert_allclose(values, [0.0, 1.0], atol=1e-300)

    def test_softmax(self):
        graph = Graph((3,))
        graph.softmax(MODEL_INPUT)
        out = run_graph(graph, [[1.0, 2.0, 3.0], [1000.0, 1000.0, 1000.0]])
        e = [math.exp(1.0), math.exp(2.0), math.exp(3.0)]
        np.testing.assert_allclose(out[0], [v / sum(e) for v in e], rtol=1e-12)
        np.testing.assert_allclose(out[1], [1 / 3] * 3, rtol=1e-12)

    def test_add_and_standalone_activations_in_a_graph(self):
        graph = Graph((4,))
        left = graph.activation("ReLU", MODEL_INPUT)
        right = graph.activation("Tanh", MODEL_INPUT)
        graph.add(left, right)
        x = np.array([-1.0, 0.5, 2.0, -3.0])
        np.testing.assert_allclose(run_graph(graph, x), np.maximum(x, 0) + np.tanh(x), rtol=1e-12)

    def test_fused_activation_equals_the_standalone_layer(self):
        x = self.rng.standard_normal((3, 2, 6, 6)).astype(np.float32)
        weight = support.weights(self.rng, 4, 2, 3, 3)
        for kind in ("ReLU", "ReLU6", "Sigmoid", "Tanh", "HardSigmoid", "HardSwish"):
            separate = Graph((2, 6, 6))
            separate.activation(kind, separate.conv2d(MODEL_INPUT, 4 * weight, padding=1))
            fused = Graph((2, 6, 6))
            fused.conv2d(MODEL_INPUT, 4 * weight, padding=1)
            fused.nodes[0].activation = kind
            np.testing.assert_array_equal(run_graph(fused, x), run_graph(separate, x))

    def test_int8_weights_are_scaled_per_channel(self):
        graph = Graph((2,))
        graph.linear(MODEL_INPUT, np.array([[4, -8], [2, 6]], dtype=np.int8), [0.0, 1.0])
        graph.nodes[0].weight_scales = np.array([0.5, 0.25], dtype=np.float32)
        np.testing.assert_allclose(run_graph(graph, [1.0, 1.0]), [(4 - 8) * 0.5, (2 + 6) * 0.25 + 1.0])


class RecurrentTest(unittest.TestCase):
    def setUp(self):
        self.rng = support.make_rng(21)

    def test_lstm_against_scalar_loops(self):
        params = support.recurrent_weights(self.rng, "LSTM", 3, 4)
        x = self.rng.standard_normal((2, 5, 3)).astype(np.float32)
        for return_sequences in (True, False):
            graph = Graph((5, 3))
            graph.recurrent("LSTM", MODEL_INPUT, params, 4, return_sequences)
            got = run_graph(graph, x)
            for sample in range(2):
                expected = naive_lstm(x[sample], *params, 4)
                np.testing.assert_allclose(got[sample], expected if return_sequences else expected[-1], rtol=1e-11)

    def test_gru_against_scalar_loops(self):
        params = support.recurrent_weights(self.rng, "GRU", 3, 4)
        x = self.rng.standard_normal((2, 5, 3)).astype(np.float32)
        for return_sequences in (True, False):
            graph = Graph((5, 3))
            graph.recurrent("GRU", MODEL_INPUT, params, 4, return_sequences)
            got = run_graph(graph, x)
            for sample in range(2):
                expected = naive_gru(x[sample], *params, 4)
                np.testing.assert_allclose(got[sample], expected if return_sequences else expected[-1], rtol=1e-11)

    def test_single_step_gru_by_hand(self):
        # One unit, one step, zero state: r and z only matter through z, n = tanh(w_in x + b_in + r * b_hn).
        w_ih = np.array([[0.5], [-1.0], [2.0]])
        w_hh = np.array([[0.3], [0.2], [0.1]])
        b_ih = np.array([0.1, 0.2, 0.3])
        b_hh = np.array([-0.1, 0.4, 0.5])
        graph = Graph((1, 1))
        graph.recurrent("GRU", MODEL_INPUT, [w_ih, w_hh, b_ih, b_hh], 1)
        x = 0.7
        r = _sigmoid(0.5 * x + 0.1 - 0.1)
        z = _sigmoid(-1.0 * x + 0.2 + 0.4)
        n = math.tanh(2.0 * x + 0.3 + r * 0.5)
        np.testing.assert_allclose(run_graph(graph, [[x]]), [(1 - z) * n], rtol=1e-6)

    def test_stacked_layers_feed_each_other(self):
        for kind, naive in (("LSTM", naive_lstm), ("GRU", naive_gru)):
            params = support.recurrent_weights(self.rng, kind, 3, 4, layers=2)
            x = self.rng.standard_normal((5, 3)).astype(np.float32)
            graph = Graph((5, 3))
            graph.recurrent(kind, MODEL_INPUT, params, 4, True)
            first = naive(x, *params[:4], 4)
            second = naive(first, *params[4:], 4)
            np.testing.assert_allclose(run_graph(graph, x), second, rtol=1e-11)


class Float16InferenceTest(unittest.TestCase):
    def test_every_tensor_is_a_float16_value(self):
        graph = support.small_cnn()
        x = support.inputs_for(graph, 3)
        outputs = run_float16(graph, x, return_all=True)
        self.assertEqual(len(outputs), len(graph.nodes))
        for out in outputs:
            self.assertEqual(out.dtype, np.float32)
            np.testing.assert_array_equal(out, round_to_float16(out))
        np.testing.assert_allclose(outputs[-1], run_graph(graph, x, np.float32), rtol=2e-2, atol=2e-3)
        np.testing.assert_array_equal(run_float16(graph, x[0]), outputs[-1][0])

    def test_rounding_of_halves_follows_the_runtime(self):
        # Flatten copies its input, so the output shows how the input was stored: 1 + 2**-11 is exactly
        # halfway between two float16 values and goes away from zero (numpy would give 1.0).
        graph = Graph((3,))
        graph.flatten(MODEL_INPUT)
        tie = np.float32(1.0 + 2.0**-11)
        np.testing.assert_array_equal(run_float16(graph, [tie, -tie, 0.3]), round_to_float16([tie, -tie, 0.3]))
        self.assertEqual(float(run_float16(graph, [tie, -tie, 0.3])[0]), 1.0 + 2.0**-10)
        # ... and a layer result that is such a half: 0.5 * (2 + 2**-10) = 1 + 2**-11
        scale = Graph((1,))
        scale.linear(MODEL_INPUT, [[0.5]])
        self.assertEqual(float(run_float16(scale, [2.0 + 2.0**-10])[0]), 1.0 + 2.0**-10)

    def test_parameters_are_rounded_too(self):
        graph = Graph((1,))
        graph.linear(MODEL_INPUT, [[1.0 + 2.0**-11]], [0.0])
        self.assertEqual(float(run_float16(graph, [1.0])[0]), 1.0 + 2.0**-10)
        self.assertEqual(
            float(graph.nodes[0].params["weight"].data[0, 0]), float(np.float32(1.0 + 2.0**-11))
        )  # untouched


class RunGraphTest(unittest.TestCase):
    def test_batched_and_unbatched_inputs(self):
        graph = support.small_cnn()
        x = support.inputs_for(graph, 3)
        batched = run_graph(graph, x)
        self.assertEqual(batched.shape, (3, 5))
        for sample in range(3):
            np.testing.assert_allclose(run_graph(graph, x[sample]), batched[sample], rtol=1e-12)

    def test_return_all_gives_every_layer(self):
        graph = support.small_cnn()
        outputs = run_graph(graph, support.inputs_for(graph, 2), return_all=True)
        self.assertEqual(len(outputs), len(graph.nodes))
        for node, out in zip(graph.nodes, outputs):
            self.assertEqual(out.shape, (2,) + node.output_shape)

    def test_float32_mode_is_close_to_float64(self):
        graph = support.mobilenet_v2_like()
        x = support.inputs_for(graph, 2)
        low = run_graph(graph, x, np.float32)
        self.assertEqual(low.dtype, np.float32)
        np.testing.assert_allclose(low, run_graph(graph, x), rtol=1e-4, atol=1e-5)

    def test_wrong_input_shape(self):
        graph = support.mlp()
        with self.assertRaises(GraphError):
            run_graph(graph, np.zeros((2, 7)))


if __name__ == "__main__":
    unittest.main()
