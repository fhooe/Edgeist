"""Models: a definition becomes two files the runtime reads; the store keeps models by their content."""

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
            with self.assertRaisesRegex(ProfileError, "longer than the window"):
                models.build({"kind": "conv", "kernel": 30}, "samples", 25, 8, 3, out)
            with self.assertRaises(ProfileError):
                models.build({"kind": "mlp"}, "statistics", 25, 0, 3, out)
            with self.assertRaises(ProfileError):
                models.build({"kind": "mlp"}, "statistics", 25, 8, 1, out)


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
