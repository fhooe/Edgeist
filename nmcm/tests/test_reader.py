"""Reader: images written by the writer decode to the same model; malformed images are rejected."""

import json
import os
import struct
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import support  # noqa: E402
from nmcm_common.executor import run_graph, run_quantized  # noqa: E402
from nmcm_common.ir import MODEL_INPUT, Graph, Param  # noqa: E402
from nmcm_common.nmcf import FormatError, WriterOptions, json_objects, read_model, to_graph, write_model  # noqa: E402
from nmcm_common.numeric import round_to_float16  # noqa: E402
from nmcm_common.passes import calibrate, fold_batchnorm, fuse_activations, split_stacked_recurrent  # noqa: E402


def round_trip(graph, layout=3, **options):
    images = write_model(graph, WriterOptions(layout=layout, **options))
    decoded = read_model(images.model, images.trainable)
    return images, decoded, to_graph(decoded)


class RoundTripTest(unittest.TestCase):
    def assert_same_function(self, graph, rebuilt, rtol=1e-6):
        x = support.inputs_for(graph, 3)
        np.testing.assert_allclose(run_graph(rebuilt, x), run_graph(graph, x), rtol=rtol, atol=1e-7)

    def test_chain_models_in_both_layouts(self):
        for model in (support.mlp(), support.small_cnn(), support.mobilenet_v1_like(activation="ReLU")):
            for layout in (2, 3):
                with self.subTest(layers=len(model.nodes), layout=layout):
                    _, decoded, rebuilt = round_trip(model, layout)
                    self.assertEqual(decoded.layout, layout)
                    self.assertEqual([n.kind for n in rebuilt.nodes], [n.kind for n in model.nodes])
                    self.assertEqual([n.output_shape for n in rebuilt.nodes], [n.output_shape for n in model.nodes])
                    self.assertEqual(rebuilt.input_shape, model.input_shape)
                    self.assert_same_function(model, rebuilt)

    def test_parameters_survive_bit_exact(self):
        model = support.small_cnn()
        _, _, rebuilt = round_trip(model, 2)
        for original, copy in zip(model.nodes, rebuilt.nodes):
            for name, param in original.params.items():
                np.testing.assert_array_equal(copy.params[name].data, param.data)
                self.assertTrue(copy.params[name].trainable)

    def test_graph_with_skip_connections(self):
        model = support.mobilenet_v2_like()
        _, decoded, rebuilt = round_trip(model)
        self.assertEqual([n.inputs for n in rebuilt.nodes], [n.inputs for n in model.nodes])
        # stem 0..2, block0 3..10 + Add 11, block1 12..19, block2 20..27 + Add 28
        self.assertEqual([layer.index for layer in decoded.layers if layer.kind == "Add"], [11, 28])
        self.assertEqual([layer.predecessors for layer in decoded.layers if layer.kind == "Add"], [[2, 10], [19, 27]])
        self.assert_same_function(model, rebuilt)

    def test_fused_activations(self):
        model, _ = fold_batchnorm(support.mobilenet_v2_like())
        model, _ = fuse_activations(model)
        _, _, rebuilt = round_trip(model)
        self.assertEqual([n.activation for n in rebuilt.nodes], [n.activation for n in model.nodes])
        self.assertIn("ReLU6", [n.activation for n in rebuilt.nodes])
        self.assert_same_function(model, rebuilt)

    def test_recurrent_models(self):
        for kind in ("LSTM", "GRU"):
            model, _ = split_stacked_recurrent(support.recurrent_classifier(kind, layers=2, dropout=0.1))
            _, decoded, rebuilt = round_trip(model)
            self.assertEqual([n.kind for n in rebuilt.nodes], [kind, "Dropout", kind, "Linear"])
            self.assertEqual([n.attrs.get("return_sequences") for n in rebuilt.nodes], [True, None, False, None])
            self.assertEqual(rebuilt.input_shape, (6, 4))
            self.assert_same_function(model, rebuilt)

    def test_quantised_model_is_reproduced_exactly(self):
        model, _ = fold_batchnorm(support.mobilenet_v2_like())
        model, _ = fuse_activations(model)
        x = support.inputs_for(model, 8)
        quantized, _ = calibrate(model, x)
        _, decoded, rebuilt = round_trip(quantized)
        self.assertEqual(rebuilt.input_scale, quantized.input_scale)
        self.assertEqual(rebuilt.input_zero_point, quantized.input_zero_point)
        for original, copy in zip(quantized.nodes, rebuilt.nodes):
            self.assertEqual(copy.output_scale, float(np.float32(original.output_scale)))
            self.assertEqual(copy.output_zero_point, original.output_zero_point)
            if original.weight_scales is not None:
                np.testing.assert_array_equal(copy.weight_scales, original.weight_scales)
                np.testing.assert_array_equal(copy.params["weight"].data, original.params["weight"].data)
                self.assertEqual(copy.params["weight"].data.dtype, np.int8)
        for a, b in zip(run_quantized(rebuilt, x, return_all=True), run_quantized(quantized, x, return_all=True)):
            np.testing.assert_array_equal(a, b)

    def test_models_that_start_with_a_layer_without_parameters(self):
        rng = support.make_rng(6)
        image = Graph((3, 4, 5))
        image.linear(image.flatten(image.activation("ReLU", MODEL_INPUT)), support.weights(rng, 2, 60))
        feature_map = Graph((3, 7))
        feature_map.linear(
            feature_map.flatten(feature_map.activation("Tanh", MODEL_INPUT)), support.weights(rng, 2, 21)
        )
        vector = Graph((9,))
        vector.linear(vector.dropout(MODEL_INPUT, 0.1), support.weights(rng, 2, 9))
        for model in (image, feature_map, vector):
            for layout in (2, 3):
                _, _, rebuilt = round_trip(model, layout)
                self.assertEqual(rebuilt.input_shape, model.input_shape)
                self.assert_same_function(model, rebuilt)

    def test_frozen_blocks_and_flags(self):
        rng = support.make_rng(5)
        graph = Graph((4,))
        graph.linear(MODEL_INPUT, Param(support.weights(rng, 3, 4), False), Param(support.bias(rng, 3), True))
        _, decoded, rebuilt = round_trip(graph, 2, frozen_placement="model")
        self.assertIsNotNone(decoded.layers[0].weights_frozen)
        self.assertIsNone(decoded.layers[0].weights_trainable)
        self.assertIsNotNone(decoded.layers[0].bias_trainable)
        self.assertFalse(rebuilt.nodes[0].params["weight"].trainable)
        self.assertTrue(rebuilt.nodes[0].params["bias"].trainable)
        self.assert_same_function(graph, rebuilt)

    def test_float16_parameters(self):
        model = support.small_cnn()
        _, _, rebuilt = round_trip(model, 3, param_encoding="float16")
        expected = round_to_float16(model.nodes[0].params["weight"].data)
        np.testing.assert_array_equal(rebuilt.nodes[0].params["weight"].data, expected)
        self.assert_same_function(model, rebuilt, rtol=2e-2)

    def test_batch_norm_with_another_eps(self):
        model = support.mobilenet_v1_like(eps=1e-3, activation="ReLU")
        _, _, rebuilt = round_trip(model, 2)
        self.assertEqual(rebuilt.nodes[1].attrs["eps"], 1e-5)  # what the runtime uses
        self.assert_same_function(model, rebuilt, rtol=1e-5)

    def test_without_the_trainable_image(self):
        images = write_model(support.mlp())
        decoded = read_model(images.model)
        self.assertIsNone(decoded.layers[0].weights_trainable)
        self.assertEqual(decoded.layers[0].fields["weightsAmountTrainable"], 48)
        with self.assertRaisesRegex(FormatError, "trainable image"):
            to_graph(decoded)

    def test_reads_the_model_built_by_the_cpp_example(self):
        directory = os.path.join(support.REPO_DIR, "examples", "mnist_training")
        with open(os.path.join(directory, "model.hex"), "rb") as handle:
            model = handle.read()
        with open(os.path.join(directory, "model_trainable.hex"), "rb") as handle:
            trainable = handle.read()
        decoded = read_model(model, trainable)
        self.assertEqual((decoded.layout, decoded.version), (2, "02.00.00"))
        self.assertEqual([layer.kind for layer in decoded.layers], ["Linear", "Softmax"])
        self.assertEqual(decoded.layers[0].predecessors, [])  # the C++ builders write no predecessor table
        graph = to_graph(decoded)
        self.assertEqual((graph.input_shape, graph.output_shape), ((784,), (10,)))
        self.assertTrue(graph.is_chain())


class JsonTest(unittest.TestCase):
    def test_json_objects(self):
        model, _ = fuse_activations(support.small_cnn())
        images = write_model(model)
        objects = json_objects(read_model(images.model, images.trainable))
        text = json.dumps(objects)
        self.assertEqual(len(objects), 1 + len(model.nodes))
        header = objects[0]
        self.assertEqual((header["name"], header["layout"], header["version"]), ("Header", 3, "03.00.00"))
        self.assertEqual(header["layerOffsetTable"][0], header["headerSize"])
        conv = objects[1]
        self.assertEqual(list(conv)[:4], ["name", "id", "layerNr", "predecessorNr"])  # file order
        self.assertEqual((conv["name"], conv["id"], conv["activation"], conv["predecessors"]), ("Conv2d", 3, 1, [0]))
        np.testing.assert_array_equal(
            np.array(conv["weightsTrainable"], dtype=np.float32), model.nodes[0].params["weight"].data.reshape(-1)
        )
        self.assertNotIn("weightsFrozen", conv)
        self.assertIn("weightsTrainableOffset", text)
        slim = json_objects(read_model(images.model, images.trainable), include_data=False)
        self.assertNotIn("weightsTrainable", slim[1])


class MalformedImageTest(unittest.TestCase):
    def setUp(self):
        self.images = write_model(support.small_cnn(), WriterOptions(layout=2))
        self.model = bytearray(self.images.model)
        self.offsets = read_model(self.images.model, self.images.trainable).layer_offsets

    def check(self, message, model=None, trainable=None):
        with self.assertRaisesRegex(FormatError, message):
            read_model(
                bytes(self.model if model is None else model), self.images.trainable if trainable is None else trainable
            )

    def test_bad_magic_and_short_files(self):
        self.model[2] ^= 0xFF
        self.check("magic")
        self.check("shorter than the fixed header", model=self.images.model[:20])

    def test_bad_layer_count_and_header_size(self):
        struct.pack_into("<H", self.model, 14, 0)
        self.check("layer count")
        self.model = bytearray(self.images.model)
        struct.pack_into("<H", self.model, 0, 40)
        self.check("headerSize")

    def test_newer_version_is_rejected(self):
        self.model[6:8] = b"04"
        self.check("newer")

    def test_offsets_must_increase_and_stay_inside(self):
        struct.pack_into("<I", self.model, 36 + 4, self.offsets[0])
        self.check("strictly increasing")
        self.model = bytearray(self.images.model)
        struct.pack_into("<I", self.model, 36 + 4 * 7, len(self.model) + 4)
        self.check("outside the model image")

    def test_unknown_layer_id_and_wrong_layer_number(self):
        self.model[self.offsets[1]] = 99
        self.check("unsupported layer id")
        self.model = bytearray(self.images.model)
        self.model[self.offsets[1]] = 17  # Add does not exist in layout 2
        self.check("unsupported layer id")
        self.model = bytearray(self.images.model)
        self.model[self.offsets[2] + 1] = 5
        self.check("layerNr")

    def test_predecessor_must_be_an_earlier_layer(self):
        struct.pack_into("<H", self.model, self.offsets[3] + 75, 3)
        self.check("not an earlier layer")

    def test_parameter_counts_and_blocks(self):
        # Conv2d layer 0: weightsAmountTrainable sits behind 3 + 16 + 4 + 8 + 2 bytes and weightsAmountFrozen
        struct.pack_into("<I", self.model, self.offsets[0] + 33 + 4, 35)
        self.check("weight count")
        self.model = bytearray(self.images.model)
        self.check("outside its storage", trainable=self.images.trainable[:-8])

    def test_tensor_sizes_must_match_along_the_chain(self):
        # ReLU layer 1: dimensionInputX alone, then together with dimensionOutputX
        struct.pack_into("<I", self.model, self.offsets[1] + 3, 100)
        self.check("input and output dimensions must match")
        struct.pack_into("<I", self.model, self.offsets[1] + 7, 100)
        self.check("layer 1 .* expects 100 input elements, layer 0 .* produces")

    def test_truncated_layer(self):
        self.check("truncated|exceeds", model=self.images.model[: self.offsets[7] + 20])


if __name__ == "__main__":
    unittest.main()
