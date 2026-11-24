"""Graph representation: construction, shape inference, validation, rewrites, graph files."""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import support  # noqa: E402
from nmcm_common.ir import (  # noqa: E402
    ACTIVATION_IDS,
    KIND_IDS,
    MODEL_INPUT,
    Graph,
    GraphError,
    Param,
    UnsupportedError,
    load_graph,
    save_graph,
    tensor_shape,
)


class IdsTest(unittest.TestCase):
    def test_layer_ids_match_the_plan(self):
        expected = {
            "Linear": 1, "Flatten": 2, "Conv2d": 3, "Dropout": 4, "MaxPool2d": 5, "ReLU": 6, "Softmax": 7,
            "AdaptiveAvgPool1d": 8, "AdaptiveAvgPool2d": 9, "BatchNorm1d": 10, "BatchNorm2d": 11, "ReLU6": 12,
            "Sigmoid": 13, "Tanh": 14, "HardSigmoid": 15, "HardSwish": 16, "Add": 17, "Mul": 18, "LSTM": 19, "GRU": 20,
        }  # fmt: skip
        self.assertEqual(KIND_IDS, expected)

    def test_activation_ids_match_the_plan(self):
        expected = {"None": 0, "ReLU": 1, "ReLU6": 2, "Sigmoid": 3, "Tanh": 4, "HardSigmoid": 5, "HardSwish": 6}
        self.assertEqual(ACTIVATION_IDS, expected)


class ShapeInferenceTest(unittest.TestCase):
    def test_conv_shapes(self):
        graph = Graph((3, 17, 12))
        rng = support.make_rng()
        index = graph.conv2d(
            MODEL_INPUT, support.weights(rng, 8, 3, 3, 5), stride=(2, 1), padding=(1, 2), dilation=(2, 1)
        )
        # H: (17 + 2 - 2*2 - 1) // 2 + 1 = 8, W: (12 + 4 - 4 - 1) // 1 + 1 = 12
        self.assertEqual(graph.nodes[index].output_shape, (8, 8, 12))
        self.assertEqual(graph.nodes[index].attrs["stride"], (2, 1))

    def test_depthwise_and_grouped_conv(self):
        graph = Graph((6, 8, 8))
        rng = support.make_rng()
        depthwise = graph.conv2d(MODEL_INPUT, support.weights(rng, 6, 1, 3, 3), padding=1, groups=6)
        self.assertEqual(graph.nodes[depthwise].output_shape, (6, 8, 8))
        grouped = graph.conv2d(depthwise, support.weights(rng, 4, 3, 1, 1), groups=2)
        self.assertEqual(graph.nodes[grouped].output_shape, (4, 8, 8))
        with self.assertRaises(GraphError):
            graph.conv2d(grouped, support.weights(rng, 4, 2, 1, 1), groups=3)

    def test_pooling_flatten_linear_chain(self):
        graph = support.small_cnn()
        shapes = [node.output_shape for node in graph.nodes]
        self.assertEqual(shapes, [(4, 12, 12), (4, 12, 12), (4, 6, 6), (6, 6, 6), (6, 6, 6), (6, 3, 3), (54,), (5,)])
        self.assertTrue(graph.is_chain())

    def test_max_pool_default_stride_is_the_kernel(self):
        graph = Graph((2, 9, 9))
        index = graph.max_pool2d(MODEL_INPUT, 3)
        self.assertEqual(graph.nodes[index].attrs["stride"], (3, 3))
        self.assertEqual(graph.nodes[index].output_shape, (2, 3, 3))

    def test_adaptive_pools(self):
        graph = Graph((4, 7, 9))
        index = graph.adaptive_avg_pool2d(MODEL_INPUT, (2, 3))
        self.assertEqual(graph.nodes[index].output_shape, (4, 2, 3))
        graph1d = Graph((4, 10))
        index = graph1d.adaptive_avg_pool1d(MODEL_INPUT, 3)
        self.assertEqual(graph1d.nodes[index].output_shape, (4, 3))

    def test_recurrent_shapes(self):
        rng = support.make_rng()
        graph = Graph((7, 4))
        sequence = graph.recurrent("GRU", MODEL_INPUT, support.recurrent_weights(rng, "GRU", 4, 5), 5, True)
        self.assertEqual(graph.nodes[sequence].output_shape, (7, 5))
        last = graph.recurrent("LSTM", sequence, support.recurrent_weights(rng, "LSTM", 5, 3, layers=2), 3)
        self.assertEqual(graph.nodes[last].output_shape, (3,))
        self.assertEqual(graph.nodes[last].attrs["num_layers"], 2)

    def test_add_needs_equal_shapes(self):
        graph = Graph((2, 4, 4))
        first = graph.activation("ReLU", MODEL_INPUT)
        pooled = graph.max_pool2d(first, 2)
        with self.assertRaises(UnsupportedError):
            graph.add(first, pooled)
        self.assertEqual(graph.nodes[graph.add(first, first)].output_shape, (2, 4, 4))

    def test_tensor_shape_mapping(self):
        self.assertEqual(tensor_shape((10,)), (1, 1, 10))
        self.assertEqual(tensor_shape((3, 8, 9)), (3, 8, 9))
        self.assertEqual(tensor_shape((6, 4)), (6, 1, 4))  # sequence: {T, 1, I}


class RejectionTest(unittest.TestCase):
    def setUp(self):
        self.rng = support.make_rng()

    def test_linear_needs_a_vector(self):
        graph = Graph((2, 3, 3))
        with self.assertRaisesRegex(UnsupportedError, "Flatten"):
            graph.linear(MODEL_INPUT, support.weights(self.rng, 4, 18))

    def test_softmax_needs_a_vector(self):
        graph = Graph((2, 3, 3))
        with self.assertRaises(UnsupportedError):
            graph.softmax(MODEL_INPUT)

    def test_batch_norm_1d_needs_a_vector(self):
        graph = Graph((4, 10))
        gamma, beta, mean, var = support.batch_norm_params(self.rng, 4)
        with self.assertRaises(UnsupportedError):
            graph.add_node(
                "BatchNorm1d",
                [MODEL_INPUT],
                {},
                {"weight": Param(gamma), "bias": Param(beta), "running_mean": Param(mean), "running_var": Param(var)},
            )

    def test_bidirectional_and_projection_are_rejected(self):
        for extra in ({"bidirectional": True}, {"proj_size": 2}):
            graph = Graph((5, 4))
            names = ["weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"]
            params = {n: Param(w) for n, w in zip(names, support.recurrent_weights(self.rng, "LSTM", 4, 3))}
            attrs = {"input_size": 4, "hidden_size": 3, **extra}
            with self.assertRaisesRegex(UnsupportedError, "not supported by the runtime"):
                graph.add_node("LSTM", [MODEL_INPUT], attrs, params)

    def test_mul_and_unknown_kinds(self):
        graph = Graph((4,))
        square = graph.add_node("Mul", [MODEL_INPUT, MODEL_INPUT])
        self.assertEqual(graph.shape_of(square), (4,))
        with self.assertRaisesRegex(UnsupportedError, "unknown operation kind"):
            graph.add_node("Conv3d", [MODEL_INPUT])
        # The second input of a Mul has the shape of the first or one value per channel.
        maps = Graph((3, 4, 4))
        pooled = maps.adaptive_avg_pool2d(MODEL_INPUT, 1)
        self.assertEqual(maps.shape_of(maps.mul(MODEL_INPUT, pooled)), (3, 4, 4))
        flat = maps.flatten(pooled)
        self.assertEqual(maps.shape_of(maps.mul(MODEL_INPUT, flat)), (3, 4, 4))
        with self.assertRaisesRegex(UnsupportedError, "one value per channel"):
            maps.mul(pooled, MODEL_INPUT)
        with self.assertRaisesRegex(UnsupportedError, "one value per channel"):
            maps.mul(MODEL_INPUT, maps.adaptive_avg_pool2d(MODEL_INPUT, 2))
        with self.assertRaisesRegex(GraphError, "expects 2 input"):
            maps.add_node("Mul", [MODEL_INPUT])

    def test_inputs_must_be_earlier_nodes(self):
        graph = Graph((4,))
        with self.assertRaises(GraphError):
            graph.add_node("ReLU", [0])
        with self.assertRaises(GraphError):
            graph.add_node("ReLU", [MODEL_INPUT, MODEL_INPUT])

    def test_wrong_parameter_shapes(self):
        graph = Graph((4,))
        with self.assertRaises(GraphError):
            graph.linear(MODEL_INPUT, support.weights(self.rng, 3, 5))
        with self.assertRaises(GraphError):
            graph.linear(MODEL_INPUT, support.weights(self.rng, 3, 4), np.zeros(2))
        with self.assertRaises(GraphError):
            graph.add_node("ReLU", [MODEL_INPUT], {}, {"weight": Param(np.zeros(4))})

    def test_fused_activation_only_on_fusable_kinds(self):
        graph = Graph((4,))
        with self.assertRaises(GraphError):
            graph.add_node("Flatten", [MODEL_INPUT], activation="ReLU")
        with self.assertRaises(GraphError):
            graph.add_node("Linear", [MODEL_INPUT], {}, {"weight": Param(np.zeros((2, 4)))}, activation="Swish")

    def test_non_finite_parameters(self):
        with self.assertRaises(GraphError):
            Param(np.array([1.0, np.nan]))

    def test_validate_finds_unused_layers(self):
        graph = Graph((4,))
        graph.activation("ReLU", MODEL_INPUT)
        graph.activation("Tanh", MODEL_INPUT)
        with self.assertRaisesRegex(GraphError, "never used"):
            graph.validate()

    def test_int8_weights_need_scales(self):
        graph = Graph((4,))
        graph.linear(MODEL_INPUT, Param(np.ones((2, 4), dtype=np.int8)), np.zeros(2))
        with self.assertRaisesRegex(GraphError, "weight scales"):
            graph.validate()
        graph.nodes[0].weight_scales = np.array([0.5], dtype=np.float32)
        graph.validate()


class RewriteTest(unittest.TestCase):
    def test_remove_nodes_renumbers_and_rewires(self):
        graph = Graph((4,))
        first = graph.activation("ReLU", MODEL_INPUT)
        middle = graph.activation("Tanh", first)
        graph.add(first, middle)
        graph.remove_nodes({middle: first})
        self.assertEqual([node.kind for node in graph.nodes], ["ReLU", "Add"])
        self.assertEqual(graph.nodes[1].inputs, [0, 0])
        graph.remove_nodes({0: MODEL_INPUT})
        self.assertEqual(graph.nodes[0].inputs, [MODEL_INPUT, MODEL_INPUT])

    def test_prune_dead(self):
        graph = Graph((4,))
        used = graph.activation("ReLU", MODEL_INPUT)
        graph.activation("Tanh", MODEL_INPUT)
        graph.activation("Sigmoid", used)
        self.assertEqual(graph.prune_dead(), [1])
        self.assertEqual([node.kind for node in graph.nodes], ["ReLU", "Sigmoid"])
        graph.validate()

    def test_trainable_upstream(self):
        rng = support.make_rng()
        graph = Graph((4,))
        frozen = graph.linear(MODEL_INPUT, support.weights(rng, 4, 4), trainable=False)
        act = graph.activation("ReLU", frozen)
        trained = graph.linear(act, support.weights(rng, 4, 4))
        graph.add(act, trained)
        self.assertEqual(graph.has_trainable_upstream(), [False, False, True, True])

    def test_copy_is_deep(self):
        graph = support.mlp()
        clone = graph.copy()
        clone.nodes[0].params["weight"].data[0, 0] = 99.0
        self.assertNotEqual(graph.nodes[0].params["weight"].data[0, 0], 99.0)


class GraphFileTest(unittest.TestCase):
    def test_round_trip(self):
        graph = support.mobilenet_v2_like()
        graph.nodes[0].params["weight"].trainable = False
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.npz")
            save_graph(graph, path)
            loaded = load_graph(path)
        self.assertEqual(loaded.input_shape, graph.input_shape)
        self.assertEqual(len(loaded.nodes), len(graph.nodes))
        for original, copy in zip(graph.nodes, loaded.nodes):
            self.assertEqual(original.kind, copy.kind)
            self.assertEqual(original.inputs, copy.inputs)
            self.assertEqual(original.attrs, copy.attrs)
            self.assertEqual(original.output_shape, copy.output_shape)
            self.assertEqual(sorted(original.params), sorted(copy.params))
            for name, param in original.params.items():
                np.testing.assert_array_equal(param.data, copy.params[name].data)
                self.assertEqual(param.trainable, copy.params[name].trainable)

    def test_round_trip_keeps_quantisation(self):
        graph = Graph((4,))
        graph.linear(MODEL_INPUT, Param(np.array([[1, -2, 3, 4], [5, 6, -7, 8]], dtype=np.int8)), np.zeros(2))
        graph.nodes[0].weight_scales = np.array([0.25], dtype=np.float32)
        graph.nodes[0].output_scale = 0.5
        graph.nodes[0].output_zero_point = -3
        graph.nodes[0].activation = "ReLU"
        graph.input_scale, graph.input_zero_point = 0.125, 7
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "model.npz")
            save_graph(graph, path)
            loaded = load_graph(path)
        node = loaded.nodes[0]
        self.assertEqual(node.params["weight"].data.dtype, np.int8)
        np.testing.assert_array_equal(node.weight_scales, [0.25])
        self.assertEqual((node.output_scale, node.output_zero_point, node.activation), (0.5, -3, "ReLU"))
        self.assertEqual((loaded.input_scale, loaded.input_zero_point), (0.125, 7))


if __name__ == "__main__":
    unittest.main()
