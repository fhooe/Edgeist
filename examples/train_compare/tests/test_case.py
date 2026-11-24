"""Architectures, initial weights and the export of a case directory (numpy backend), including the scripts."""

import contextlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import unittest
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import support  # noqa: E402
from train_compare import arch, case, dataset, recipe, result  # noqa: E402
from nmcm_common.executor import run_graph  # noqa: E402
from nmcm_common.nmcf import read_model, to_graph  # noqa: E402

sys.path.insert(0, support.EXAMPLE_DIR)
import export_case  # noqa: E402
import train_pc  # noqa: E402


def run_script(main, arguments):
    """Runs a command line script in this process; returns its exit status and what it printed."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = main(arguments)
    return status, out.getvalue(), err.getvalue()


class ArchTest(unittest.TestCase):
    def test_default_models(self):
        v1 = arch.default_config("mobilenet")
        self.assertEqual((v1.variant, v1.width, v1.input_size, v1.classes, v1.input_shape), ("v1", 0.25, 32, 10, (3, 32, 32)))
        plan = arch.mobilenet_plan(v1)
        self.assertEqual([unit.out_channels for block in plan for unit in block.units], [8, 8, 16, 16, 32, 32, 32, 32, 64, 64, 64])
        self.assertEqual([unit.stride for block in plan for unit in block.units], [2, 1, 1, 2, 1, 1, 1, 2, 1, 1, 1])
        self.assertTrue(all(block.is_plain and not block.residual for block in plan))
        depthwise = [unit for block in plan for unit in block.units if unit.groups > 1]
        self.assertTrue(all(unit.groups == unit.in_channels == unit.out_channels and unit.kernel == 3 for unit in depthwise))
        self.assertEqual(arch.feature_channels(v1), 64)

        v2 = arch.default_config("mobilenet", variant="v2")
        plan = arch.mobilenet_plan(v2)
        self.assertEqual([block.residual for block in plan], [False, True, False, True, False, True, False])
        self.assertEqual([len(block.units) for block in plan], [1, 2, 3, 3, 3, 3, 1])
        self.assertFalse(plan[1].is_plain)
        self.assertFalse(plan[2].units[-1].activation)  # linear projection
        self.assertEqual(plan[2].units[0].name, "features.2.conv.0")

        # v3 is MobileNetV3-Small: at width 1.0 the channels and parameters of torchvision's
        # mobilenet_v3_small (2,542,856 parameters with 1000 classes; without the Dropout).
        small = arch.default_config("mobilenet", variant="v3", width=1.0)
        plan = arch.mobilenet_plan(small)
        self.assertEqual(len(plan), 13)  # stem, 11 bneck blocks, last 1x1
        self.assertEqual([block.residual for block in plan[1:12]], [False, False, True, False, True, True, False, True, False, True, True])
        self.assertEqual([block.se is not None for block in plan[1:12]], [True, False, False] + [True] * 8)
        self.assertEqual([block.se.squeeze for block in plan[1:12] if block.se], [8, 24, 64, 64, 32, 40, 72, 144, 144])
        self.assertEqual([unit.act for unit in plan[0].units + plan[-1].units], ["HardSwish", "HardSwish"])
        self.assertEqual(plan[1].units[0].name, "features.1.block.0")  # no expansion: 16 -> 16
        self.assertEqual((plan[1].se.name, plan[1].units[1].name), ("features.1.block.1", "features.1.block.2"))
        # 2,542,856 - (1024 x 1000 + 1000) + (1024 x 10 + 10): the same network with 10 classes
        self.assertEqual(arch.parameter_count(small), 1528106)
        v3 = arch.default_config("mobilenet", variant="v3")
        self.assertEqual((arch.last_conv_channels(v3), arch.feature_channels(v3)), (144, 256))
        graph = arch.build_graph(v3, arch.init_state(v3))
        self.assertEqual(sum(node.kind == "Mul" for node in graph.nodes), 9)
        self.assertEqual(graph.nodes[-3].name, arch.PRE_HEAD)

        lstm = arch.default_config("lstm")
        self.assertEqual((lstm.hidden_size, lstm.seq_len, lstm.features, lstm.classes, lstm.input_shape), (16, 16, 4, 4, (16, 4)))
        self.assertEqual(arch.state_shapes(lstm)["rnn.weight_ih_l0"], (64, 4))
        self.assertEqual(arch.state_shapes(arch.default_config("gru"))["rnn.weight_hh_l0"], (48, 16))
        self.assertEqual(arch.parameter_count(lstm), 4 * 16 * (4 + 16) + 2 * 4 * 16 + 16 * 4 + 4)

    def test_invalid_descriptions(self):
        for arguments, message in (
            (("resnet",), "unknown architecture"),
            (("mobilenet", dict(variant="v4")), "variant"),
            (("mobilenet", dict(variant="v3", input_size=16)), "at least 32"),
            (("mobilenet", dict(input_size=20)), "multiple of 8"),
            (("mobilenet", dict(width=0.0)), "width"),
            (("mobilenet", dict(classes=1)), "classes"),
            (("gru", dict(classes=300)), "classes"),
            (("gru", dict(hidden_size=0)), "positive"),
        ):
            with self.assertRaisesRegex(arch.ArchError, message):
                arch.default_config(arguments[0], **(arguments[1] if len(arguments) > 1 else {}))

    def test_initial_weights_are_seeded(self):
        for name in ("mobilenet", "gru"):
            config = support.tiny_config(name)
            first, again = arch.init_state(config), arch.init_state(config)
            other = arch.init_state(support.tiny_config(name, seed=1))
            self.assertEqual(list(first), list(arch.state_shapes(config)))
            for key, shape in arch.state_shapes(config).items():
                self.assertEqual(first[key].shape, shape)
                self.assertEqual(first[key].dtype, np.float32)
                np.testing.assert_array_equal(first[key], again[key])
                self.assertFalse(np.array_equal(first[key], other[key]))
        self.assertEqual(arch.trainable_names(support.tiny_config("mobilenet")), ["classifier.weight", "classifier.bias"])
        self.assertEqual(len(arch.trainable_names(support.tiny_config("lstm"))), 6)

    def test_state_is_checked_against_the_architecture(self):
        config = support.tiny_config("gru")
        state = arch.init_state(config)
        with self.assertRaisesRegex(arch.ArchError, "missing classifier.bias"):
            arch.check_state(config, {key: value for key, value in state.items() if key != "classifier.bias"})
        with self.assertRaisesRegex(arch.ArchError, "unknown extra"):
            arch.check_state(config, dict(state, extra=np.zeros(1)))
        with self.assertRaisesRegex(arch.ArchError, "shape"):
            arch.check_state(config, dict(state, **{"classifier.bias": np.zeros(7)}))
        with self.assertRaisesRegex(arch.ArchError, "NaN"):
            arch.check_state(config, dict(state, **{"classifier.bias": np.full(3, np.nan)}))
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "weights.npz")
            arch.save_state(path, state)
            loaded = arch.load_state(path)
        self.assertEqual(list(loaded), list(state))
        np.testing.assert_array_equal(loaded["rnn.weight_hh_l0"], state["rnn.weight_hh_l0"])

    def test_graphs(self):
        for config in (support.tiny_config("mobilenet"), support.tiny_config("mobilenet", variant="v2")):
            state = arch.init_state(config)
            graph = arch.build_graph(config, state)
            kinds = [node.kind for node in graph.nodes]
            units = sum(len(block.units) for block in arch.mobilenet_plan(config))
            self.assertEqual(kinds.count("Conv2d"), units)
            self.assertEqual(kinds.count("BatchNorm2d"), units)
            self.assertEqual(kinds.count("Add"), sum(block.residual for block in arch.mobilenet_plan(config)))
            self.assertEqual(kinds[-3:], ["AdaptiveAvgPool2d", "Flatten", "Linear"])
            self.assertEqual(graph.output_shape, (config.classes,))
            # Only the classifier is trainable.
            self.assertEqual([node.name for node in graph.nodes if node.has_trainable_params()], ["classifier"])
            features = arch.build_graph(config, state, with_head=False)
            self.assertEqual(features.output_shape, (arch.feature_channels(config),))
        for name in ("lstm", "gru"):
            config = support.tiny_config(name)
            graph = arch.build_graph(config, arch.init_state(config))
            self.assertEqual([(node.kind, node.name) for node in graph.nodes], [(name.upper(), "rnn"), ("Linear", "classifier")])
            self.assertTrue(all(node.has_trainable_params() for node in graph.nodes))
            # A recipe that trains the classifier alone leaves the recurrent layer frozen.
            head = arch.build_graph(config, arch.init_state(config), trained=["classifier.weight", "classifier.bias"])
            self.assertEqual([node.has_trainable_params() for node in head.nodes], [False, True])
            with self.assertRaisesRegex(arch.ArchError, "trained together or not at all"):
                arch.build_graph(config, arch.init_state(config), trained=["rnn.weight_ih_l0", "classifier.weight", "classifier.bias"])
            with self.assertRaisesRegex(arch.ArchError, "classifier is trained by every recipe"):
                arch.build_graph(config, arch.init_state(config), trained=["classifier.weight"])
        with self.assertRaisesRegex(arch.ArchError, "cannot be trained"):
            arch.build_graph(support.tiny_config("mobilenet"), arch.init_state(support.tiny_config("mobilenet")), trained=["features.0.0.weight"])

    def test_batchnorm_calibration(self):
        config = support.tiny_config("mobilenet", variant="v2")
        data = dataset.generate(config, 24, 8)
        inputs = data.samples_float("train", config.input_shape)
        state = arch.init_state(config)
        calibrated = arch.calibrate_batchnorm(config, state, inputs)
        graph = arch.build_graph(config, calibrated)
        outputs = run_graph(graph, inputs, np.float64, return_all=True)
        for index, node in enumerate(graph.nodes):
            if node.kind == "BatchNorm2d":
                seen = outputs[node.inputs[0]]
                np.testing.assert_allclose(seen.mean(axis=(0, 2, 3)), node.params["running_mean"].data, rtol=1e-4, atol=1e-5)
                np.testing.assert_allclose(seen.var(axis=(0, 2, 3)), node.params["running_var"].data, rtol=1e-4, atol=1e-5)
                # ... so its output has the mean beta and the standard deviation |gamma| per channel.
                np.testing.assert_allclose(outputs[index].mean(axis=(0, 2, 3)), node.params["bias"].data, atol=1e-3)
                np.testing.assert_allclose(outputs[index].std(axis=(0, 2, 3)), np.abs(node.params["weight"].data), rtol=1e-2)
        for key in state:
            changed = not np.array_equal(state[key], calibrated[key])
            self.assertEqual(changed, key.endswith(("running_mean", "running_var")), key)
        recurrent = support.tiny_config("gru")
        untouched = arch.calibrate_batchnorm(recurrent, arch.init_state(recurrent), np.zeros((2,) + recurrent.input_shape))
        np.testing.assert_array_equal(untouched["rnn.bias_hh_l0"], arch.init_state(recurrent)["rnn.bias_hh_l0"])


class ExportTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp(prefix="train_compare_test_")
        self.addCleanup(shutil.rmtree, self.directory, True)

    def export(self, config, name="case", **arguments):
        path = os.path.join(self.directory, name)
        return path, case.export_case(path, config, **arguments)

    def test_mobilenet_case(self):
        config = support.tiny_config("mobilenet")
        path, manifest = self.export(config, train_count=20, eval_count=10, recipe_overrides={"steps": 5})
        for name in ("model.hex", "model_trainable.hex", "model.json", "weights.npz", "dataset.bin", "recipe.json", "recipe.bin", "manifest.json"):
            self.assertTrue(os.path.isfile(os.path.join(path, name)), name)
        with open(os.path.join(path, "manifest.json"), encoding="utf-8") as handle:
            self.assertEqual(json.load(handle), manifest)
        self.assertEqual((manifest["format"], manifest["version"], manifest["backend"]), ("edgeist-train-compare-case", 1, "numpy"))
        self.assertEqual(manifest["weights"], "numpy initialisation, seed 0")
        self.assertEqual(manifest["arch"], config.to_dict())
        self.assertEqual(manifest["recipe"]["steps"], 5)
        self.assertEqual(manifest["trained_parameters"], ["classifier.weight", "classifier.bias"])
        self.assertEqual(manifest["dataset"]["train_count"], 20)
        self.assertIsNone(manifest["memory_plan"])
        self.assertNotIn("arena_needed_bytes", manifest["board"])
        for name, entry in manifest["files"].items():
            with open(os.path.join(path, name), "rb") as handle:
                content = handle.read()
            self.assertEqual((entry["bytes"], entry["crc32"]), (len(content), f"{zlib.crc32(content):08x}"), name)
        self.assertEqual(manifest["board"]["case_flash_bytes"], sum(manifest["files"][name]["bytes"] for name in case.FILES))

        # The exported model: BatchNorm folded, ReLU6 fused, the classifier last.
        kinds = [layer["kind"] for layer in manifest["layers"]]
        self.assertEqual(kinds, ["Conv2d"] * 11 + ["AdaptiveAvgPool2d", "Flatten", "Linear"])
        self.assertEqual({layer["activation"] for layer in manifest["layers"][:11]}, {"ReLU6"})
        self.assertEqual(
            manifest["parameter_map"][-1],
            {"layer": 13, "kind": "Linear", "name": "classifier", "image": "trainable", "weights": ["classifier.weight"], "bias": ["classifier.bias"]},
        )
        self.assertTrue(all(entry.get("folded") for entry in manifest["parameter_map"][:-1]))
        self.assertEqual([check.split(":")[0] for check in manifest["export"]["verification"]], ["fold BatchNorm", "fuse activations", "written images decoded"])

        # The feature extractor is not trained: its parameters are in the model image, and the
        # trainable image, which the device copies to SRAM, is the classifier alone.
        self.assertEqual(manifest["export"]["options"]["frozen_placement"], "model")
        self.assertEqual({entry["image"] for entry in manifest["parameter_map"][:-1]}, {"model"})
        loaded = case.load_case(path)
        with open(os.path.join(path, "model_trainable.hex"), "rb") as handle:
            image = np.frombuffer(handle.read(), "<f4")
        np.testing.assert_array_equal(image, np.concatenate([loaded.state["classifier.weight"].ravel(), loaded.state["classifier.bias"]]))
        self.assertEqual(manifest["board"]["weights_sram_bytes"], 4 * image.size)
        folded = sum(layer["parameters"] for layer in manifest["layers"][:11])  # weights and one bias per channel
        self.assertGreater(manifest["files"]["model.hex"]["bytes"], 4 * folded)
        self.assertIn("(with the parameters that are not trained), model_trainable.hex", case.summary(manifest, path))

        # The images compute what the model as defined computes.
        loaded = case.load_case(path)
        self.assertEqual(loaded.config, config)
        with open(os.path.join(path, "model.hex"), "rb") as model, open(os.path.join(path, "model_trainable.hex"), "rb") as trainable:
            decoded = to_graph(read_model(model.read(), trainable.read()))
        inputs = loaded.data.samples_float("eval", config.input_shape)
        np.testing.assert_allclose(
            run_graph(decoded, inputs, np.float32), run_graph(arch.build_graph(config, loaded.state), inputs, np.float32), rtol=1e-4, atol=1e-5
        )
        self.assertEqual(loaded.packed.recipe.steps, 5)
        self.assertEqual(loaded.packed.train_count, 20)
        np.testing.assert_array_equal(loaded.packed.order, np.arange(40) % 20)
        self.assertEqual(sorted(loaded.identity), ["dataset", "model", "recipe", "trainable"])
        self.assertEqual(loaded.identity["model"], manifest["files"]["model.hex"]["crc32"])
        self.assertIn("Written to", case.summary(manifest, path))

    def test_recurrent_cases(self):
        for name in ("lstm", "gru"):
            config = support.tiny_config(name)
            path, manifest = self.export(config, name, train_count=12, eval_count=6)
            self.assertEqual([layer["kind"] for layer in manifest["layers"]], [name.upper(), "Linear"])
            self.assertEqual(manifest["parameter_map"][0]["weights"], ["rnn.weight_ih_l0", "rnn.weight_hh_l0"])
            self.assertEqual(manifest["parameter_map"][0]["bias"], ["rnn.bias_ih_l0", "rnn.bias_hh_l0"])
            self.assertEqual(manifest["dataset"]["encoding"], "float32")
            # The default: through the whole sequence, gradient norm clipped at 0.5.
            self.assertEqual(manifest["recipe"]["bptt_window"], config.seq_len)
            self.assertEqual((manifest["recipe"]["mode"], manifest["recipe"]["gradient_clip_norm"]), ("full", 0.5))
            gates = 4 if name == "lstm" else 3
            self.assertEqual(manifest["files"]["model_trainable.hex"]["bytes"], 4 * (gates * 5 * (3 + 5) + 2 * gates * 5 + 5 * 3 + 3))
            # The trainable image holds the tensors in the order of the parameter map.
            loaded = case.load_case(path)
            with open(os.path.join(path, "model_trainable.hex"), "rb") as handle:
                image = np.frombuffer(handle.read(), "<f4")
            names = [tensor for entry in manifest["parameter_map"] for tensor in entry["weights"] + entry["bias"]]
            np.testing.assert_array_equal(image, np.concatenate([loaded.state[tensor].ravel() for tensor in names]))
            self.assertEqual([entry["image"] for entry in manifest["parameter_map"]], ["trainable", "trainable"])
            self.assertNotIn("not trained", case.summary(manifest, path))

            # Head training: the recurrent layer is in the model image, the classifier in the trainable image.
            path, head = self.export(config, name + "_head", train_count=12, eval_count=6, recipe_overrides={"mode": "last_layer", "bptt_window": 0})
            self.assertEqual([entry["image"] for entry in head["parameter_map"]], ["model", "trainable"])
            self.assertEqual(head["parameter_map"][0]["weights"], ["rnn.weight_ih_l0", "rnn.weight_hh_l0"])
            self.assertEqual(head["trained_parameters"], ["classifier.weight", "classifier.bias"])
            self.assertEqual(head["files"]["model_trainable.hex"]["bytes"], 4 * (5 * 3 + 3))
            self.assertEqual(
                head["files"]["model.hex"]["bytes"] - manifest["files"]["model.hex"]["bytes"], 4 * (gates * 5 * (3 + 5) + 2 * gates * 5)
            )
            loaded = case.load_case(path)
            with open(os.path.join(path, "model_trainable.hex"), "rb") as handle:
                image = np.frombuffer(handle.read(), "<f4")
            np.testing.assert_array_equal(image, np.concatenate([loaded.state["classifier.weight"].ravel(), loaded.state["classifier.bias"]]))
            with open(os.path.join(path, "model.hex"), "rb") as model, open(os.path.join(path, "model_trainable.hex"), "rb") as trainable:
                decoded = to_graph(read_model(model.read(), trainable.read()))
            inputs = loaded.data.samples_float("eval", config.input_shape)
            np.testing.assert_allclose(
                run_graph(decoded, inputs, np.float32), run_graph(arch.build_graph(config, loaded.state), inputs, np.float32), rtol=1e-5, atol=1e-6
            )

    def test_weights_from_a_file_and_other_seeds(self):
        config = support.tiny_config("mobilenet", variant="v2")
        first, manifest = self.export(config, "first", train_count=16, eval_count=8)
        again, repeated = self.export(config, "again", train_count=16, eval_count=8, weights=os.path.join(first, "weights.npz"))
        self.assertEqual(manifest["files"]["model.hex"]["crc32"], repeated["files"]["model.hex"]["crc32"])
        self.assertEqual(manifest["files"]["model_trainable.hex"]["crc32"], repeated["files"]["model_trainable.hex"]["crc32"])
        _, same = self.export(config, "same", train_count=16, eval_count=8)
        self.assertEqual(manifest["files"], same["files"])  # an export is reproducible
        _, other_data = self.export(config, "data", train_count=16, eval_count=8, data_seed=1)
        self.assertNotEqual(manifest["files"]["dataset.bin"]["crc32"], other_data["files"]["dataset.bin"]["crc32"])
        _, other_seed = self.export(support.tiny_config("mobilenet", variant="v2", seed=1), "seed", train_count=16, eval_count=8)
        self.assertNotEqual(manifest["files"]["model_trainable.hex"]["crc32"], other_seed["files"]["model_trainable.hex"]["crc32"])
        with self.assertRaisesRegex(arch.ArchError, "do not belong"):
            self.export(support.tiny_config("gru"), "wrong", weights=os.path.join(first, "weights.npz"))

    def test_a_changed_case_is_noticed(self):
        path, _ = self.export(support.tiny_config("gru"), train_count=12, eval_count=6)
        case.load_case(path)
        with open(os.path.join(path, "dataset.bin"), "r+b") as handle:
            handle.seek(100)
            handle.write(b"\x7f")
        with self.assertRaisesRegex(case.CaseError, "changed after the export"):
            case.load_case(path)
        with self.assertRaisesRegex(case.CaseError, "manifest.json is missing"):
            case.load_case(self.directory)
        with self.assertRaisesRegex(case.CaseError, "unknown backend"):
            case.export_case(os.path.join(self.directory, "other"), support.tiny_config("gru"), backend="tensorflow")
        with self.assertRaisesRegex(case.CaseError, "unknown initialisation"):
            case.export_case(os.path.join(self.directory, "other"), support.tiny_config("gru"), init="zeros")

    def test_scripts(self):
        path = os.path.join(self.directory, "scripted")
        arguments = ["--arch", "gru", "--out", path, "--hidden-size", "5", "--seq-len", "6", "--features", "3", "--classes", "3",
                     "--train-samples", "16", "--eval-samples", "8", "--steps", "6", "--optimizer", "momentum", "--learning-rate", "0.1"]  # fmt: skip
        status, out, err = run_script(export_case.main, arguments)
        self.assertEqual((status, err), (0, ""))
        self.assertIn("Case: GRU(3 -> 5) over 6 steps", out)
        self.assertIn("momentum with learning rate 0.1, 6 steps of 8 samples", out)
        self.assertIn("Memory plan: not computed", out)

        status, out, err = run_script(train_pc.main, ["--case", path])
        self.assertEqual((status, err), (0, ""))
        self.assertIn("PC training (numpy)", out)
        stored = result.load(os.path.join(path, "pc_numpy.npz"))
        self.assertEqual(stored.meta["backend"], "numpy")
        self.assertEqual(stored.meta["identity"], case.load_case(path).identity)
        self.assertEqual(stored.step_loss.shape, (6,))
        self.assertEqual(stored.outputs_after.shape, (8, 3))
        self.assertEqual(sorted(stored.state), sorted(arch.state_shapes(support.tiny_config("gru"))))
        self.assertEqual(stored.meta["recipe"]["optimizer"], "momentum")
        # The gradient norm of every step is stored, and the summary says how often it was clipped.
        self.assertEqual(stored.gradient_norm.shape, (6,))
        self.assertTrue(np.all(stored.gradient_norm > 0.0))
        clipped = int(np.sum(stored.gradient_norm > 0.5))
        largest = int(np.argmax(stored.gradient_norm))
        self.assertIn(f"Gradient norm: largest {stored.gradient_norm[largest]:.3f} (step {largest}), clipped to 0.5 in {clipped} of 6 steps", out)
        self.assertNotIn("Sensitivity", out)

        # --sensitivity repeats the training with one weight changed by one unit in the last place.
        status, out, err = run_script(train_pc.main, ["--case", path, "--sensitivity"])
        self.assertEqual((status, err), (0, ""))
        number = r"(\d\.\d\de[-+]\d\d)"
        found = re.search(
            r"Sensitivity to rounding: the training repeated 8 times in float32, each time with one element of\n"
            r"rnn\.weight_ih_l0 changed by one unit in the last place\. Largest difference to the run above:\n"
            rf"  loss per step {number} \(step \d\), outputs after training {number}, trained parameters {number}\n",
            out,
        )
        self.assertIsNotNone(found, out)
        for value in found.groups():  # a stable recipe: rounding only
            self.assertLess(float(value), 1.0e-5)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as usage:
            train_pc.main(["--case", path, "--backend", "torch", "--sensitivity"])
        self.assertIn("--backend numpy only", usage.getvalue())

        # A result without gradient norms (written before they were stored) still loads.
        with np.load(os.path.join(path, "pc_numpy.npz")) as data:
            arrays = {name: data[name] for name in data.files if name != "gradient_norm"}
        np.savez(os.path.join(path, "old.npz"), **arrays)
        old = result.load(os.path.join(path, "old.npz"))
        self.assertEqual(old.gradient_norm.size, 0)
        self.assertNotIn("Gradient norm", result.summary(old, "old.npz"))
        # Without clipping the summary says so.
        stored.meta["recipe"]["gradient_clip_norm"] = 0.0
        self.assertIn(f"(step {largest}), not clipped", result.summary(stored, "x"))

        # A recipe file, with a command line option on top of it.
        recipe_file = os.path.join(self.directory, "recipe.json")
        with open(recipe_file, "w", encoding="utf-8") as handle:
            json.dump({"optimizer": "adam", "learning_rate": 0.02, "steps": 9}, handle)
        status, out, _ = run_script(export_case.main, ["--arch", "lstm", "--out", path + "2", "--recipe", recipe_file, "--steps", "4"])
        self.assertEqual(status, 0)
        with open(os.path.join(path + "2", "recipe.json"), encoding="utf-8") as handle:
            written = json.load(handle)
        self.assertEqual((written["optimizer"], written["steps"], written["learning_rate"]), ("adam", 4, 0.02))
        self.assertEqual(recipe.from_json(json.dumps(written), arch.default_config("lstm")).steps, 4)

        # Errors are one line on standard error and exit status 1.
        for bad, message in (
            (["--arch", "mobilenet", "--out", path + "3", "--mode", "full"], "last_layer"),
            (["--arch", "mobilenet", "--out", path + "3", "--input-size", "30"], "multiple of 8"),
            (["--arch", "gru", "--out", path + "3", "--weights", os.path.join(self.directory, "nothing.npz")], "nothing.npz"),
        ):
            status, out, err = run_script(export_case.main, bad)
            self.assertEqual((status, out), (1, ""))
            self.assertRegex(err, "^error: .*" + message)
        status, _, err = run_script(train_pc.main, ["--case", self.directory])
        self.assertEqual(status, 1)
        self.assertIn("not a case directory", err)


if __name__ == "__main__":
    unittest.main()
