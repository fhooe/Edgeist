"""Passes: BatchNorm folding, activation fusion, recurrent splitting, each verified with the reference executor."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import support  # noqa: E402
from nmcm_common.executor import run_graph  # noqa: E402
from nmcm_common.ir import MODEL_INPUT, Graph, GraphError, Param  # noqa: E402
from nmcm_common.passes import (  # noqa: E402
    EXACT_RTOL,
    FOLD_ATOL,
    FOLD_RTOL,
    VerificationError,
    default_verification_inputs,
    fold_batchnorm,
    fuse_activations,
    split_stacked_recurrent,
    verify_equivalent,
)


def kinds(graph):
    return [node.kind for node in graph.nodes]


class FoldBatchNormTest(unittest.TestCase):
    def setUp(self):
        self.rng = support.make_rng(31)

    def check(self, graph, expected_kinds):
        folded, log = fold_batchnorm(graph)
        self.assertEqual(kinds(folded), expected_kinds)
        folded.validate()
        result = verify_equivalent("fold", graph, folded, support.inputs_for(graph, 6), FOLD_RTOL, FOLD_ATOL)
        self.assertLessEqual(result.max_abs_error, result.tolerance)
        return folded, log

    def test_conv_without_bias(self):
        graph = Graph((3, 8, 8))
        support.conv_bn_act(graph, MODEL_INPUT, self.rng, 6, 3, stride=2, activation="ReLU")
        before = graph.copy()
        folded, log = self.check(graph, ["Conv2d", "ReLU"])
        self.assertEqual(kinds(graph), kinds(before))  # the input graph is untouched
        self.assertIn("bias", folded.nodes[0].params)
        self.assertEqual(len(log), 1)
        self.assertIn("can no longer be trained", log[0])

    def test_conv_with_bias_and_other_eps(self):
        graph = Graph((2, 6, 6))
        conv = graph.conv2d(MODEL_INPUT, support.weights(self.rng, 4, 2, 3, 3), support.bias(self.rng, 4), padding=1)
        graph.batch_norm(conv, *support.batch_norm_params(self.rng, 4), eps=1e-3)
        self.check(graph, ["Conv2d"])

    def test_depthwise_conv(self):
        graph = Graph((4, 6, 6))
        support.conv_bn_act(graph, MODEL_INPUT, self.rng, 4, 3, groups=4, activation=None)
        self.check(graph, ["Conv2d"])

    def test_linear_and_batch_norm_1d(self):
        graph = Graph((5,))
        linear = graph.linear(MODEL_INPUT, support.weights(self.rng, 7, 5), support.bias(self.rng, 7))
        norm = graph.batch_norm(linear, *support.batch_norm_params(self.rng, 7))
        self.assertEqual(graph.nodes[norm].kind, "BatchNorm1d")
        graph.activation("Tanh", norm)
        self.check(graph, ["Linear", "Tanh"])

    def test_folded_parameters_follow_the_formula(self):
        graph = Graph((1, 1, 1))
        conv = graph.conv2d(MODEL_INPUT, [[[[2.0]]]], [1.0])
        graph.batch_norm(conv, [3.0], [0.5], [4.0], [0.25 - 1e-5], eps=1e-5)
        folded, _ = fold_batchnorm(graph)
        # s = 3 / sqrt(0.25) = 6;  weight' = 12;  bias' = (1 - 4) * 6 + 0.5 = -17.5
        np.testing.assert_allclose(folded.nodes[0].params["weight"].data, [[[[12.0]]]], rtol=1e-6)
        np.testing.assert_allclose(folded.nodes[0].params["bias"].data, [-17.5], rtol=1e-6)

    def test_not_folded_when_the_conv_has_another_consumer(self):
        graph = Graph((2, 6, 6))
        conv = graph.conv2d(MODEL_INPUT, support.weights(self.rng, 2, 2, 3, 3), padding=1)
        norm = graph.batch_norm(conv, *support.batch_norm_params(self.rng, 2))
        graph.add(conv, norm)
        folded, log = fold_batchnorm(graph)
        self.assertEqual(kinds(folded), ["Conv2d", "BatchNorm2d", "Add"])
        self.assertTrue(any("other consumers" in line for line in log))

    def test_not_folded_behind_other_layers_or_a_fused_activation(self):
        graph = Graph((2, 6, 6))
        pooled = graph.max_pool2d(MODEL_INPUT, 2)
        graph.batch_norm(pooled, *support.batch_norm_params(self.rng, 2))
        self.assertEqual(kinds(fold_batchnorm(graph)[0]), ["MaxPool2d", "BatchNorm2d"])

        fused = Graph((2, 6, 6))
        conv = fused.conv2d(MODEL_INPUT, support.weights(self.rng, 2, 2, 3, 3), padding=1)
        fused.nodes[conv].activation = "ReLU"
        fused.batch_norm(conv, *support.batch_norm_params(self.rng, 2))
        self.assertEqual(kinds(fold_batchnorm(fused)[0]), ["Conv2d", "BatchNorm2d"])

    def test_batch_norm_on_the_model_input_stays(self):
        graph = Graph((2, 4, 4))
        norm = graph.batch_norm(MODEL_INPUT, *support.batch_norm_params(self.rng, 2))
        graph.conv2d(norm, support.weights(self.rng, 2, 2, 1, 1))
        folded, log = fold_batchnorm(graph)
        self.assertEqual(kinds(folded), ["BatchNorm2d", "Conv2d"])
        self.assertEqual(log, [])

    def test_trainable_flags(self):
        graph = Graph((2, 4, 4))
        conv = graph.conv2d(MODEL_INPUT, Param(support.weights(self.rng, 2, 2, 1, 1), trainable=False))
        graph.batch_norm(conv, *support.batch_norm_params(self.rng, 2), trainable=True)
        folded, _ = fold_batchnorm(graph)
        self.assertFalse(folded.nodes[0].params["weight"].trainable)  # from the conv weight
        self.assertTrue(folded.nodes[0].params["bias"].trainable)  # no conv bias: from the BatchNorm bias

    def test_whole_models(self):
        v1 = support.mobilenet_v1_like(eps=1e-3)
        folded, _ = self.check(v1, [k for k in kinds(v1) if k != "BatchNorm2d"])
        self.assertEqual(len(v1.nodes) - len(folded.nodes), 5)
        v2 = support.mobilenet_v2_like()
        self.check(v2, [k for k in kinds(v2) if k != "BatchNorm2d"])


class FuseActivationsTest(unittest.TestCase):
    def setUp(self):
        self.rng = support.make_rng(41)

    def check_exact(self, before, after):
        result = verify_equivalent("fuse", before, after, support.inputs_for(before, 5), EXACT_RTOL, 0.0)
        self.assertEqual(result.max_abs_error, 0.0)

    def test_every_activation_into_conv_linear_and_add(self):
        for kind in ("ReLU", "ReLU6", "Sigmoid", "Tanh", "HardSigmoid", "HardSwish"):
            with self.subTest(kind=kind):
                graph = Graph((2, 5, 5))
                conv = graph.conv2d(MODEL_INPUT, Param(support.weights(self.rng, 2, 2, 3, 3), False), padding=1)
                act = graph.activation(kind, conv)
                total = graph.add(act, act)
                act2 = graph.activation(kind, total)
                flat = graph.flatten(act2)
                linear = graph.linear(flat, Param(support.weights(self.rng, 3, 50), False))
                graph.activation(kind, linear)
                fused, log = fuse_activations(graph)
                self.assertEqual(kinds(fused), ["Conv2d", "Add", "Flatten", "Linear"])
                self.assertEqual([node.activation for node in fused.nodes], [kind, kind, "None", kind])
                self.assertEqual(len(log), 3)
                self.check_exact(graph, fused)

    def test_not_fused_when_the_layer_has_another_consumer(self):
        graph = Graph((2, 5, 5))
        conv = graph.conv2d(MODEL_INPUT, support.weights(self.rng, 2, 2, 3, 3), padding=1)
        act = graph.activation("ReLU", conv)
        graph.add(conv, act)
        fused, _ = fuse_activations(graph)
        self.assertEqual(kinds(fused), ["Conv2d", "ReLU", "Add"])

    def test_only_one_activation_is_fused(self):
        graph = Graph((4,))
        linear = graph.linear(MODEL_INPUT, support.weights(self.rng, 4, 4))
        graph.activation("Tanh", graph.activation("ReLU", linear))
        fused, _ = fuse_activations(graph)
        self.assertEqual(kinds(fused), ["Linear", "Tanh"])
        self.assertEqual(fused.nodes[0].activation, "ReLU")
        self.check_exact(graph, fused)

    def test_activation_behind_other_layers_stays(self):
        graph = Graph((2, 4, 4))
        graph.activation("ReLU", graph.max_pool2d(MODEL_INPUT, 2))
        self.assertEqual(kinds(fuse_activations(graph)[0]), ["MaxPool2d", "ReLU"])
        on_input = Graph((4,))
        on_input.linear(on_input.activation("ReLU", MODEL_INPUT), support.weights(self.rng, 2, 4))
        self.assertEqual(kinds(fuse_activations(on_input)[0]), ["ReLU", "Linear"])

    def test_hardswish_is_not_fused_into_a_trainable_layer(self):
        graph = Graph((4,))
        graph.activation("HardSwish", graph.linear(MODEL_INPUT, support.weights(self.rng, 4, 4), trainable=True))
        fused, log = fuse_activations(graph)
        self.assertEqual(kinds(fused), ["Linear", "HardSwish"])
        self.assertTrue(any("cannot be back-propagated" in line for line in log))

    def test_hardswish_is_not_fused_behind_a_trainable_layer(self):
        graph = Graph((4,))
        trained = graph.linear(MODEL_INPUT, support.weights(self.rng, 4, 4), trainable=True)
        frozen = graph.linear(trained, support.weights(self.rng, 4, 4), trainable=False)
        graph.activation("HardSwish", frozen)
        self.assertEqual(kinds(fuse_activations(graph)[0]), ["Linear", "Linear", "HardSwish"])
        # ... and not into an Add that has a trainable layer on one of its inputs
        add_graph = Graph((4,))
        trained = add_graph.linear(MODEL_INPUT, support.weights(self.rng, 4, 4), trainable=True)
        add_graph.activation("HardSwish", add_graph.add(MODEL_INPUT, trained))
        self.assertEqual(kinds(fuse_activations(add_graph)[0]), ["Linear", "Add", "HardSwish"])

    def test_hardswish_is_fused_in_a_frozen_prefix_only(self):
        graph = Graph((4,))
        frozen = graph.linear(MODEL_INPUT, support.weights(self.rng, 4, 4), trainable=False)
        act = graph.activation("HardSwish", frozen)
        trained = graph.linear(act, support.weights(self.rng, 4, 4), trainable=True)
        graph.activation("HardSwish", trained)
        fused, _ = fuse_activations(graph)
        self.assertEqual(kinds(fused), ["Linear", "Linear", "HardSwish"])
        self.assertEqual(fused.nodes[0].activation, "HardSwish")
        self.check_exact(graph, fused)
        self.assertEqual(kinds(fuse_activations(graph, hardswish="never")[0]), kinds(graph))
        with self.assertRaises(GraphError):
            fuse_activations(graph, hardswish="always")

    def test_relu6_is_fused_into_trainable_layers(self):
        graph = Graph((4,))
        graph.activation("ReLU6", graph.linear(MODEL_INPUT, support.weights(self.rng, 4, 4), trainable=True))
        self.assertEqual(kinds(fuse_activations(graph)[0]), ["Linear"])

    def test_fold_then_fuse_on_whole_models(self):
        for model in (support.mobilenet_v1_like(), support.mobilenet_v2_like()):
            folded, _ = fold_batchnorm(model)
            fused, _ = fuse_activations(folded)
            self.assertNotIn("ReLU6", kinds(fused))
            self.check_exact(folded, fused)
            result = verify_equivalent("both", model, fused, support.inputs_for(model, 4), FOLD_RTOL, FOLD_ATOL)
            self.assertLessEqual(result.max_abs_error, result.tolerance)
        # MobileNetV2-like: the linear projection in front of an Add keeps no activation, the Add neither.
        add_nodes = [node for node in fused.nodes if node.kind == "Add"]
        self.assertEqual(len(add_nodes), 2)
        for node in add_nodes:
            self.assertEqual(node.activation, "None")
            self.assertEqual(fused.nodes[node.inputs[1]].activation, "None")


class SplitRecurrentTest(unittest.TestCase):
    def test_split_is_exact(self):
        for kind in ("LSTM", "GRU"):
            for layers in (2, 3):
                for return_sequences in (False, True):
                    with self.subTest(kind=kind, layers=layers, return_sequences=return_sequences):
                        rng = support.make_rng(51)
                        graph = Graph((6, 4))
                        params = support.recurrent_weights(rng, kind, 4, 5, layers)
                        graph.recurrent(kind, MODEL_INPUT, params, 5, return_sequences, name="rnn")
                        split, log = split_stacked_recurrent(graph)
                        self.assertEqual(kinds(split), [kind] * layers)
                        flags = [node.attrs["return_sequences"] for node in split.nodes]
                        self.assertEqual(flags, [True] * (layers - 1) + [return_sequences])
                        self.assertTrue(all(node.attrs["num_layers"] == 1 for node in split.nodes))
                        self.assertEqual([node.attrs["input_size"] for node in split.nodes], [4] + [5] * (layers - 1))
                        self.assertEqual(len(log), 1)
                        result = verify_equivalent("split", graph, split, support.inputs_for(graph, 3), EXACT_RTOL, 0.0)
                        self.assertEqual(result.max_abs_error, 0.0)
                        # parameters are copied unchanged
                        np.testing.assert_array_equal(split.nodes[1].params["weight_ih_l0"].data, params[4])
                        np.testing.assert_array_equal(split.nodes[1].params["bias_hh_l0"].data, params[7])

    def test_dropout_between_layers_becomes_a_layer(self):
        graph = support.recurrent_classifier("LSTM", layers=3, dropout=0.25)
        split, _ = split_stacked_recurrent(graph)
        self.assertEqual(kinds(split), ["LSTM", "Dropout", "LSTM", "Dropout", "LSTM", "Linear"])
        self.assertEqual(split.nodes[1].attrs["p"], 0.25)
        self.assertEqual(split.nodes[1].output_shape, (6, 5))
        verify_equivalent("split", graph, split, support.inputs_for(graph, 3), EXACT_RTOL, 0.0)

    def test_single_layers_and_other_nodes_are_untouched(self):
        graph = support.recurrent_classifier("GRU", layers=1)
        split, log = split_stacked_recurrent(graph)
        self.assertEqual(log, [])
        self.assertEqual(kinds(split), kinds(graph))
        np.testing.assert_array_equal(
            run_graph(split, support.inputs_for(graph)), run_graph(graph, support.inputs_for(graph))
        )
        split.nodes[0].params["weight_ih_l0"].data[0, 0] = 5.0  # no sharing with the input graph
        self.assertNotEqual(graph.nodes[0].params["weight_ih_l0"].data[0, 0], 5.0)

    def test_consumers_follow_the_last_layer(self):
        graph = support.recurrent_classifier("GRU", layers=2)
        split, _ = split_stacked_recurrent(graph)
        self.assertEqual(split.nodes[2].kind, "Linear")
        self.assertEqual(split.nodes[2].inputs, [1])


class VerifyTest(unittest.TestCase):
    def test_a_wrong_rewrite_is_detected(self):
        graph = support.mobilenet_v1_like()
        broken, _ = fold_batchnorm(graph)
        broken.nodes[0].params["bias"].data[0] += 0.01
        with self.assertRaisesRegex(VerificationError, "changed the model output"):
            verify_equivalent("fold", graph, broken, support.inputs_for(graph, 4), FOLD_RTOL, FOLD_ATOL)

    def test_a_changed_output_shape_is_detected(self):
        graph = support.recurrent_classifier("GRU")
        other = support.recurrent_classifier("GRU", classes=4)
        with self.assertRaisesRegex(VerificationError, "shape"):
            verify_equivalent("x", graph, other, support.inputs_for(graph, 2))

    def test_default_inputs_are_deterministic(self):
        graph = support.small_cnn()
        first = default_verification_inputs(graph, 3)
        self.assertEqual(first.shape, (3, 1, 12, 12))
        np.testing.assert_array_equal(first, default_verification_inputs(graph, 3))


if __name__ == "__main__":
    unittest.main()
