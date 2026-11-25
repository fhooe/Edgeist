"""Models: a definition, a list of layers, becomes two files the runtime reads; the store keeps models by their content."""

import os
import tempfile
import unittest

import helpers
import models
from profiles import ProfileError


def read(path):
    with open(path, "rb") as handle:
        return handle.read()


class Definitions(unittest.TestCase):
    def test_a_definition_in_its_normal_form(self):
        self.assertEqual(models.normal_definition({"kind": "mlp"}), {"kind": "mlp", "hidden": [16], "seed": 1})
        self.assertEqual(models.normal_definition({"kind": "mlp", "hidden": [], "seed": 7, "extra": 1}), {"kind": "mlp", "hidden": [], "seed": 7})
        self.assertEqual(models.normal_definition({"kind": "conv"}), {"kind": "conv", "filters": 8, "kernel": 5, "stride": 2, "seed": 1})
        self.assertEqual(models.normal_definition({"kind": "gru", "hidden_size": 24}), {"kind": "gru", "hidden_size": 24, "seed": 1})
        for bad in (None, {}, {"kind": "transformer"}, {"kind": "mlp", "hidden": "16"}, {"kind": "mlp", "hidden": [0]}, {"kind": "mlp", "hidden": [1] * 9},
                    {"kind": "conv", "filters": 0}, {"kind": "lstm", "hidden_size": 1.5}, {"kind": "mlp", "seed": -1}):
            with self.assertRaises(ProfileError):
                models.normal_definition(bad)

    def test_the_layers_in_words(self):
        self.assertEqual(models.describe_definition({"kind": "mlp", "hidden": [16], "seed": 1}, "statistics", 25, 8, 3),
                         "Linear(16, 16), ReLU, Linear(16, 3), Softmax")
        self.assertEqual(models.describe_definition({"kind": "mlp", "hidden": [], "seed": 1}, "samples", 25, 8, 3), "Linear(200, 3), Softmax")
        self.assertIn("kernel 5 x 8", models.describe_definition(models.normal_definition({"kind": "conv"}), "samples", 25, 8, 3))
        self.assertEqual(models.describe_definition(models.normal_definition({"kind": "lstm"}), "samples", 25, 6, 4),
                         "LSTM(6, 12) over 25 steps, Linear(12, 4), Softmax")

    def test_a_definition_must_fit_its_input(self):
        with tempfile.TemporaryDirectory() as out:
            for kind in ("conv", "gru", "lstm"):
                with self.assertRaisesRegex(ProfileError, "samples"):
                    models.build({"kind": kind}, "statistics", 25, 8, 3, out)
            with self.assertRaisesRegex(ProfileError, "kernel of 30 samples x 8 channels, larger than what comes in"):
                models.build({"kind": "conv", "kernel": 30}, "samples", 25, 8, 3, out)
            with self.assertRaises(ProfileError):
                models.build({"kind": "mlp"}, "statistics", 25, 0, 3, out)
            with self.assertRaises(ProfileError):
                models.build({"kind": "mlp"}, "statistics", 25, 8, 1, out)


def layers(*entries, seed=1):
    return {"kind": "layers", "layers": list(entries), "seed": seed}


class Layers(unittest.TestCase):
    """A model as a list of layers, each with its own settings."""

    def test_every_layer_in_its_normal_form(self):
        normal = models.normal_definition(layers({"type": "Linear"}, {"type": "Tanh", "units": 3}, {"type": "Conv2d", "filters": 4},
                                                 {"type": "Dropout"}, {"type": "GRU", "sequences": 1}, {"type": "Softmax"}, seed=3))
        self.assertEqual(normal, {"kind": "layers", "seed": 3, "layers": [
            {"type": "Linear", "units": 16}, {"type": "Tanh"}, {"type": "Conv2d", "filters": 4, "kernel_time": 5, "kernel_channels": 0, "stride": 1},
            {"type": "Dropout", "rate": 0.2}, {"type": "GRU", "units": 12, "sequences": True}, {"type": "Softmax"}]})
        # The model format cannot pool over time alone, so the editor has no pooling but the mean over time.
        for bad in (layers(), layers({"type": "Transformer"}), layers({"type": "MaxPool2d"}), layers({"type": "Linear", "units": 0}),
                    layers({"type": "Linear", "units": 2.5}),
                    layers({"type": "Conv2d", "stride": 0}), layers({"type": "Dropout", "rate": 0.95}), layers({"type": "LSTM", "units": 513}),
                    layers("Linear"), layers(*[{"type": "ReLU"}] * (models.MAX_LAYERS + 1)), {"kind": "layers", "layers": "Linear"}):
            with self.assertRaises(ProfileError):
                models.normal_definition(bad)
        # What the page offers for a new layer of every type.
        self.assertEqual(models.normal_layer({"type": "LSTM"}, 0), {"type": "LSTM", "units": 12, "sequences": False})
        self.assertEqual({models.normal_layer({"type": name}, 0)["type"] for name in models.LAYER_TYPES}, set(models.LAYER_TYPES))

    def test_the_short_forms_are_layers(self):
        self.assertEqual(models.layers_of(models.normal_definition({"kind": "mlp", "hidden": [16, 8]}), 3),
                         [{"type": "Linear", "units": 16}, {"type": "ReLU"}, {"type": "Linear", "units": 8}, {"type": "ReLU"},
                          {"type": "Linear", "units": 3}, {"type": "Softmax"}])
        self.assertEqual([layer["type"] for layer in models.layers_of(models.normal_definition({"kind": "conv"}), 3)],
                         ["Conv2d", "ReLU", "AdaptiveAvgPool2d", "Flatten", "Linear", "Softmax"])
        self.assertEqual(models.layers_of(models.normal_definition({"kind": "lstm", "hidden_size": 20}), 4),
                         [{"type": "LSTM", "units": 20, "sequences": False}, {"type": "Linear", "units": 4}, {"type": "Softmax"}])
        self.assertEqual([models.family_of(models.layers_of(models.normal_definition({"kind": kind}), 3)) for kind in ("mlp", "conv", "gru", "lstm")],
                         ["mlp", "conv", "gru", "lstm"])

    def test_the_first_layer_decides_how_the_window_is_read(self):
        linear, conv, gru = [{"type": "Linear", "units": 4}], [{"type": "Conv2d"}], [{"type": "GRU"}]
        self.assertEqual(models.input_shape(linear, "statistics", 25, 6), (12,))
        self.assertEqual(models.input_shape(conv, "statistics", 25, 6), (12,))  # the statistics are a vector; the layer then does not fit
        self.assertEqual(models.input_shape(linear, "samples", 25, 6), (150,))
        self.assertEqual(models.input_shape([{"type": "Tanh"}, *conv], "samples", 25, 6), (1, 25, 6))
        self.assertEqual(models.input_shape([{"type": "AdaptiveAvgPool2d"}], "samples", 25, 6), (1, 25, 6))
        self.assertEqual(models.input_shape([{"type": "Dropout"}, *gru], "samples", 25, 6), (25, 6))
        self.assertEqual(models.input_shape([{"type": "Flatten"}, *conv], "samples", 25, 6), (150,))

    @unittest.skipUnless(helpers.have_exporter(), "NumPy and nmcm/common are needed to look at a model")
    def test_what_every_layer_gives(self):
        preview = models.preview(layers({"type": "Linear", "units": 24}, {"type": "Tanh"}, {"type": "Linear", "units": 3}, {"type": "Softmax"}),
                                 "statistics", 25, 6, 3)
        self.assertEqual(preview["errors"], [])
        self.assertEqual((preview["input"], preview["inputs"], preview["parameters"], preview["bytes"]), ([12], 12, 387, 1548))
        self.assertEqual([(row["type"], row["output"], row["parameters"]) for row in preview["layers"]],
                         [("Linear", [24], 312), ("Tanh", [24], 0), ("Linear", [3], 75), ("Softmax", [3], 0)])
        self.assertEqual(preview["name"], "Linear(12, 24), Tanh, Linear(24, 3), Softmax")
        self.assertEqual(preview["family"], "mlp/statistics")

        # Two convolutions: the window as an image of one plane, time down, the channels across.
        preview = models.preview(layers({"type": "Conv2d", "filters": 4, "kernel_time": 3, "kernel_channels": 0, "stride": 2}, {"type": "ReLU"},
                                        {"type": "Conv2d", "filters": 6, "kernel_time": 3}, {"type": "AdaptiveAvgPool2d"},
                                        {"type": "Flatten"}, {"type": "Dropout", "rate": 0.1}, {"type": "Linear", "units": 4}, {"type": "Softmax"}),
                                 "samples", 25, 6, 4)
        self.assertEqual(preview["errors"], [])
        self.assertEqual(preview["input"], [1, 25, 6])
        self.assertEqual([row["output"] for row in preview["layers"]], [[4, 12, 1], [4, 12, 1], [6, 10, 1], [6, 1, 1], [6], [6], [4], [4]])
        self.assertEqual([row["parameters"] for row in preview["layers"]], [76, 0, 78, 0, 0, 0, 28, 0])
        self.assertEqual(preview["family"], "conv/samples")

        # Two recurrent layers: the first gives its state after every sample.
        preview = models.preview(layers({"type": "GRU", "units": 12, "sequences": True}, {"type": "LSTM", "units": 8}, {"type": "Linear", "units": 3},
                                        {"type": "Softmax"}), "samples", 25, 6, 3)
        self.assertEqual(preview["errors"], [])
        self.assertEqual([row["output"] for row in preview["layers"]], [[25, 12], [8], [3], [3]])
        self.assertEqual(preview["layers"][0]["parameters"], 3 * 12 * (6 + 12 + 2))
        self.assertEqual(preview["layers"][1]["parameters"], 4 * 8 * (12 + 8 + 2))
        self.assertEqual(preview["family"], "lstm/samples")

    @unittest.skipUnless(helpers.have_exporter(), "NumPy and nmcm/common are needed to look at a model")
    def test_what_does_not_fit_is_said_at_its_layer(self):
        def errors(definition, input_kind="samples", classes=3):
            return [(error["layer"], error["message"]) for error in models.preview(definition, input_kind, 25, 6, classes)["errors"]]

        softmax = {"type": "Softmax"}
        found = errors(layers({"type": "Conv2d"}, {"type": "Linear", "units": 3}, softmax))
        self.assertEqual(found[0][0], 1)
        self.assertIn("put a Flatten layer in front of it", found[0][1])
        found = errors(layers({"type": "GRU"}, {"type": "LSTM"}, {"type": "Linear", "units": 3}, softmax))
        self.assertEqual(found[0][0], 1)
        self.assertIn("state after every sample", found[0][1])
        self.assertIn("set the model input to", errors(layers({"type": "GRU"}, {"type": "Linear", "units": 3}, softmax), "statistics")[0][1])
        self.assertIn("larger than what comes in", errors(layers({"type": "Conv2d", "kernel_time": 26}, softmax))[0][1])
        self.assertIn("larger than what comes in", errors(layers({"type": "Conv2d", "kernel_channels": 7}, softmax))[0][1])
        self.assertEqual(errors(layers({"type": "Linear", "units": 3})), [(0, "The last layer must be Softmax: the boards train with the cross entropy of the "
                                                                              "classes' probabilities.")])
        self.assertEqual(errors(layers({"type": "Linear", "units": 16}, {"type": "ReLU"}, {"type": "Linear", "units": 3}, softmax), classes=4)[0][0], 2)
        self.assertIn("the profile has 4 classes", errors(layers({"type": "Linear", "units": 3}, softmax), classes=4)[0][1])
        self.assertIn("is the last layer", errors(layers(softmax, {"type": "Linear", "units": 3}, softmax))[0][1])
        self.assertIn("reads a vector", errors(layers({"type": "Conv2d"}, softmax))[0][1])
        self.assertIn("reads an image", errors(layers({"type": "Linear", "units": 8}, {"type": "AdaptiveAvgPool2d"}, softmax))[0][1])
        # The rows end at the layer that does not fit: the layers behind it have no input.
        preview = models.preview(layers({"type": "Conv2d"}, {"type": "Linear", "units": 3}, softmax), "samples", 25, 6, 3)
        self.assertEqual(len(preview["layers"]), 1)
        too_large = layers({"type": "Linear", "units": 4096}, {"type": "Linear", "units": 4096}, {"type": "Linear", "units": 3}, softmax)
        self.assertIn("too large", errors(too_large)[0][1])
        with tempfile.TemporaryDirectory() as out:
            with self.assertRaisesRegex(ProfileError, "layer 1: Linear reads a vector"):
                models.build(layers({"type": "Conv2d"}, {"type": "Linear", "units": 3}, softmax), "samples", 25, 6, 3, out)


@unittest.skipUnless(helpers.have_exporter(), "NumPy and nmcm/common are needed to write a model")
class Store(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.planner = helpers.planner()

    def setUp(self):
        if self.planner is None:
            self.skipTest("the host build (build/host-release) is needed to describe a model")
        self.directory = tempfile.TemporaryDirectory()
        self.store = models.Models(self.directory.name, lambda model, trainable: self.planner.run("describe", model, trainable))

    def tearDown(self):
        self.directory.cleanup()

    def test_every_kind_is_a_model_the_runtime_reads(self):
        expected = {
            ("mlp", "statistics"): (16, ["Linear", "ReLU", "Linear", "Softmax"]),
            ("mlp", "samples"): (200, ["Linear", "ReLU", "Linear", "Softmax"]),
            ("conv", "samples"): (200, ["Conv2D", "ReLU", "AdaptiveAvgPool2D", "Flatten", "Linear", "Softmax"]),
            ("gru", "samples"): (200, ["GRU", "Linear", "Softmax"]),
            ("lstm", "samples"): (200, ["LSTM", "Linear", "Softmax"]),
        }
        for (kind, input_kind), (inputs, layers) in expected.items():
            made = self.store.define({"kind": kind}, input_kind, 25, 8, 3)
            description = made["model"]["description"]
            self.assertEqual((description["inputs"], description["outputs"]), (inputs, 3), kind)
            self.assertEqual([layer["kind"] for layer in description["layers"]], layers, kind)
            self.assertEqual(made["model"]["origin"]["kind"], "defined")
            self.assertEqual(made["model"]["definition"]["kind"], kind)
            # What the page proposes for the training of this kind; a recurrent layer gets the window as BPTT window.
            suggested = made["suggested_training"]
            self.assertIn(suggested["optimizer"], ("sgd", "adam"))
            self.assertEqual(suggested["bptt_window"], 25 if kind in ("gru", "lstm") else 0)
            # The blocks of the trainable image cover the parameters of the layers that have some.
            blocks = models.layer_blocks(description)
            self.assertEqual(sum(block["bytes"] for block in blocks), description["trainable_bytes"], kind)
            with_parameters = [layer["index"] for layer in description["layers"] if layer["weights_trainable"]]
            self.assertEqual(sorted({block["layer"] for block in blocks}), with_parameters, kind)

    def test_a_list_of_layers_is_a_model_the_runtime_reads(self):
        definition = layers({"type": "Conv2d", "filters": 4, "kernel_time": 3, "kernel_channels": 2, "stride": 2}, {"type": "HardSwish"},
                            {"type": "Conv2d", "filters": 5, "kernel_time": 2, "kernel_channels": 0}, {"type": "ReLU6"},
                            {"type": "AdaptiveAvgPool2d"}, {"type": "Flatten"}, {"type": "Dropout", "rate": 0.1}, {"type": "Linear", "units": 8},
                            {"type": "Sigmoid"}, {"type": "Linear", "units": 6}, {"type": "HardSigmoid"}, {"type": "Linear", "units": 5}, {"type": "Tanh"},
                            {"type": "Linear", "units": 4}, {"type": "ReLU"}, {"type": "Linear", "units": 3}, {"type": "Softmax"})
        made = self.store.define(definition, "samples", 25, 6, 3)
        description = made["model"]["description"]
        self.assertEqual((description["inputs"], description["outputs"]), (150, 3))
        self.assertEqual([layer["kind"] for layer in description["layers"]],
                         ["Conv2D", "HardSwish", "Conv2D", "ReLU6", "AdaptiveAvgPool2D", "Flatten", "Dropout", "Linear", "Sigmoid", "Linear", "HardSigmoid",
                          "Linear", "Tanh", "Linear", "ReLU", "Linear", "Softmax"])
        # Every type the page offers is in this model or in the recurrent one below: what it offers can be written.
        self.assertEqual({layer["type"] for layer in models.normal_definition(definition)["layers"]} | {"GRU", "LSTM"}, set(models.LAYER_TYPES))
        self.assertEqual(description["trainable_bytes"], 4 * models.preview(definition, "samples", 25, 6, 3)["parameters"])
        self.assertEqual(made["family"], "conv/samples")
        self.assertEqual(made["model"]["origin"]["family"], "conv/samples")
        self.assertEqual(made["suggested_training"]["clip_norm"], 1.0)
        # Its layers come back as they were defined: the page changes them and makes a new model.
        self.assertEqual(models.editable_layers(made["model"]), models.normal_definition(definition)["layers"])
        stacked = self.store.define(layers({"type": "LSTM", "units": 8, "sequences": True}, {"type": "GRU", "units": 6}, {"type": "Linear", "units": 3},
                                           {"type": "Softmax"}), "samples", 25, 6, 3)
        self.assertEqual([layer["kind"] for layer in stacked["model"]["description"]["layers"]], ["LSTM", "GRU", "Linear", "Softmax"])
        self.assertEqual(stacked["suggested_training"]["bptt_window"], 25)

    def test_a_short_form_and_its_layers_are_the_same_model(self):
        for kind, input_kind in (("mlp", "statistics"), ("mlp", "samples"), ("conv", "samples"), ("gru", "samples"), ("lstm", "samples")):
            short = models.normal_definition({"kind": kind, "seed": 4})
            first = self.store.define(short, input_kind, 25, 8, 3)["model"]
            again = self.store.define({"kind": "layers", "layers": models.layers_of(short, 3), "seed": 4}, input_kind, 25, 8, 3)["model"]
            self.assertEqual(first["id"], again["id"], kind)
            self.assertEqual(models.editable_layers(first), models.layers_of(short, 3), kind)

    def test_the_layers_of_a_loaded_model(self):
        shipped = self.store.import_directory("examples/gestures/codecell_c6")  # no definition: read from its description
        self.assertEqual(models.editable_layers(shipped), [{"type": "Linear", "units": 16}, {"type": "ReLU"}, {"type": "Linear", "units": 3}, {"type": "Softmax"}])
        # The kernel of a convolution is not in the description: such a model is defined anew, not changed.
        conv = self.store.define({"kind": "conv"}, "samples", 25, 8, 3)["model"]
        model, trainable = (read(path) for path in self.store.files(conv["id"]))
        other = self.store.add("loaded", model, bytes(byte ^ 1 for byte in trainable), {"kind": "uploaded"})
        self.assertIsNone(models.editable_layers(other))

    def test_the_same_definition_is_the_same_model(self):
        first = self.store.define({"kind": "mlp", "hidden": [8], "seed": 5}, "statistics", 25, 6, 3)["model"]
        again = self.store.define({"kind": "mlp", "hidden": [8], "seed": 5}, "statistics", 25, 6, 3)["model"]
        other = self.store.define({"kind": "mlp", "hidden": [8], "seed": 6}, "statistics", 25, 6, 3)["model"]
        self.assertEqual(first["id"], again["id"])
        self.assertEqual(first["id"].split("-")[0], other["id"].split("-")[0])  # the same layers ...
        self.assertNotEqual(first["id"], other["id"])  # ... other weights
        self.assertEqual(len(self.store.list()), 2)
        self.assertEqual(self.store.meta(first["id"])["name"], "Linear(12, 8), ReLU, Linear(8, 3), Softmax")
        model, trainable = self.store.files(first["id"])
        self.assertEqual(os.path.getsize(trainable), first["description"]["trainable_bytes"])
        self.assertEqual(models.model_id(read(model), read(trainable)), first["id"])

    def test_models_of_the_repository_and_of_the_user(self):
        shipped = self.store.import_directory("examples/gestures/codecell_c6")
        self.assertEqual((shipped["description"]["inputs"], shipped["description"]["outputs"]), (16, 3))
        self.assertEqual(shipped["origin"], {"kind": "repository", "path": "examples/gestures/codecell_c6"})
        self.assertEqual(self.store.resolve({"path": "examples/gestures/codecell_c6"})["id"], shipped["id"])
        self.assertEqual(self.store.resolve({"id": shipped["id"]})["id"], shipped["id"])
        self.assertIsNone(self.store.resolve({}))
        blocks = models.blocks_of_layers(shipped["description"], 0, 2)
        self.assertEqual([(block["layer"], block["offset"], block["bytes"]) for block in blocks], [(0, 0, 1024), (0, 1024, 64)])
        self.assertEqual([block["layer"] for block in models.blocks_of_layers(shipped["description"], 2, 4)], [2, 2])

        # The weights after a training: the same model image, another trainable image, kept beside it.
        model, trainable = (read(path) for path in self.store.files(shipped["id"]))
        trained = bytes(byte ^ 1 for byte in trainable)
        collected = self.store.add("trained", model, trained, {"kind": "collected", "profile": "test"}, parent=shipped["id"])
        self.assertEqual(collected["parent"], shipped["id"])
        self.assertEqual(collected["id"].split("-")[0], shipped["id"].split("-")[0])
        self.assertEqual(self.store.add("again", model, trained, {"kind": "uploaded"})["name"], "trained")  # known already: kept as it is

        for bad in ("../outside", "/etc", "examples/gestures", "examples/no-such-directory"):
            with self.assertRaises(ProfileError):
                self.store.import_directory(bad)
        with self.assertRaisesRegex(ProfileError, "not a model"):
            self.store.add("junk", b"not a model", b"at all", {"kind": "uploaded"})
        with self.assertRaises(ProfileError):
            self.store.add("empty", b"", b"", {"kind": "uploaded"})
        for bad in ("../x", "1234", "zzzzzzzz-zzzzzzzz"):
            with self.assertRaises(ProfileError):
                self.store.meta(bad)
        with self.assertRaisesRegex(ProfileError, "not in the store"):
            self.store.meta("01234567-89abcdef")


if __name__ == "__main__":
    unittest.main()
