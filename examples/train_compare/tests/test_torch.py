"""The PyTorch side.

``TraceEquivalenceTest`` needs no PyTorch. It writes down, by hand, the ``torch.fx`` trace of the
``forward`` functions of ``train_compare/torch_models.py`` (quoted in the comments), with stand-ins
for the layer modules, and checks that the exporter turns it into the same images as the graph that
``arch.build_graph`` builds. It tests the reading of the modules and of the calls in ``forward``,
not PyTorch itself.

``TorchTest`` is the real thing and is skipped when PyTorch is not installed: the ``torch.nn``
modules against the architecture plan, the export through the ``torch.fx`` front end against the
numpy export, and the PyTorch training against the numpy training.
"""

import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import support  # noqa: E402
from train_compare import REPO_DIR, arch, case, numpy_backend, recipe  # noqa: E402
from nmcm_common.export import export_graph  # noqa: E402
from nmcm_common.frontends import Ref, TraceNode, build_graph_from_trace, describe_module  # noqa: E402

sys.path.insert(0, os.path.join(REPO_DIR, "nmcm", "tests"))
import fake_torch  # noqa: E402  (stand-ins with the attributes of torch.nn modules)

try:
    import torch
except ImportError:
    torch = None

ALL = slice(None, None, None)


def call_module(name, instance, argument):
    return TraceNode(name, "call_module", name, (Ref(argument),), {}, describe_module(instance, name))


ACTIVATION_MODULES = {"ReLU6": fake_torch.ReLU6, "ReLU": fake_torch.ReLU, "HardSwish": fake_torch.Hardswish}


def mobilenet_trace(config, state):
    """What torch.fx records for MobileNet.forward:

        x = self.features(x); x = self.pool(x); x = torch.flatten(x, 1)
        [v3: x = self.pre_activation(self.pre_classifier(x))]; return self.classifier(x)

    with ConvBNAct = Sequential(Conv2d, BatchNorm2d[, activation]), in an inverted residual
    ``x + self.conv(x)`` (v3: ``x + self.block(x)``) and in a squeeze-and-excitation
    ``scale * x`` with ``scale = scale_activation(fc2(activation(fc1(avgpool(x)))))``.
    """
    nodes = [TraceNode("x", "placeholder", "x")]
    current = "x"
    for block in arch.mobilenet_plan(config):
        block_input = current
        for position, unit in enumerate(block.units):
            base = unit.name.replace(".", "_")
            conv = fake_torch.Conv2d(
                state[f"{unit.name}.0.weight"], None, unit.stride, unit.kernel // 2, 1, unit.groups, requires_grad=False
            )
            norm = fake_torch.BatchNorm2d(*(state[f"{unit.name}.1.{key}"] for key in ("weight", "bias", "running_mean", "running_var")), requires_grad=False)
            nodes.append(call_module(f"{base}_0", conv, current))
            nodes.append(call_module(f"{base}_1", norm, f"{base}_0"))
            current = f"{base}_1"
            if unit.activation:
                nodes.append(call_module(f"{base}_2", ACTIVATION_MODULES[unit.act](), current))
                current = f"{base}_2"
            if block.se is not None and position == block.se_after:
                se, base = block.se, block.se.name.replace(".", "_")
                fc1 = fake_torch.Conv2d(state[f"{se.name}.fc1.weight"], state[f"{se.name}.fc1.bias"], requires_grad=False)
                fc2 = fake_torch.Conv2d(state[f"{se.name}.fc2.weight"], state[f"{se.name}.fc2.bias"], requires_grad=False)
                nodes.append(call_module(f"{base}_avgpool", fake_torch.AdaptiveAvgPool2d(1), current))
                nodes.append(call_module(f"{base}_fc1", fc1, f"{base}_avgpool"))
                nodes.append(call_module(f"{base}_activation", fake_torch.ReLU(), f"{base}_fc1"))
                nodes.append(call_module(f"{base}_fc2", fc2, f"{base}_activation"))
                nodes.append(call_module(f"{base}_scale_activation", fake_torch.Hardsigmoid(), f"{base}_fc2"))
                nodes.append(TraceNode(f"{base}_mul", "call_function", "_operator.mul", (Ref(f"{base}_scale_activation"), Ref(current))))
                current = f"{base}_mul"
        if block.residual:
            nodes.append(TraceNode(f"add_{len(nodes)}", "call_function", "_operator.add", (Ref(block_input), Ref(current))))
            current = nodes[-1].name
    nodes.append(call_module("pool", fake_torch.AdaptiveAvgPool2d(1), current))
    nodes.append(TraceNode("flatten", "call_function", "torch.flatten", (Ref("pool"), 1)))
    current = "flatten"
    if arch.pre_classifier_features(config):
        pre = fake_torch.Linear(state[f"{arch.PRE_HEAD}.weight"], state[f"{arch.PRE_HEAD}.bias"], requires_grad=False)
        nodes.append(call_module("pre_classifier", pre, current))
        nodes.append(call_module("pre_activation", fake_torch.Hardswish(), "pre_classifier"))
        current = "pre_activation"
    nodes.append(call_module("classifier", fake_torch.Linear(state["classifier.weight"], state["classifier.bias"]), current))
    nodes.append(TraceNode("output", "output", "output", (Ref("classifier"),)))
    return nodes


def recurrent_trace(config, state):
    """What torch.fx records for RecurrentClassifier.forward:

        out = self.rnn(x)[0]; return self.classifier(out[:, -1, :])
    """
    layer = fake_torch.LSTM if config.arch == "lstm" else fake_torch.GRU
    weights = [state[f"rnn.{key}_l0"] for key in ("weight_ih", "weight_hh", "bias_ih", "bias_hh")]
    rnn = layer(weights, config.features, config.hidden_size, batch_first=True)
    return [
        TraceNode("x", "placeholder", "x"),
        call_module("rnn", rnn, "x"),
        TraceNode("getitem", "call_function", "_operator.getitem", (Ref("rnn"), 0)),
        TraceNode("getitem_1", "call_function", "_operator.getitem", (Ref("getitem"), (ALL, -1, ALL))),
        call_module("classifier", fake_torch.Linear(state["classifier.weight"], state["classifier.bias"]), "getitem_1"),
        TraceNode("output", "output", "output", (Ref("classifier"),)),
    ]


CONFIGS = (
    ("mobilenet", {}),
    ("mobilenet", {"variant": "v2"}),
    ("mobilenet", {"variant": "v3", "input_size": 32}),
    ("lstm", {}),
    ("gru", {}),
)


class TraceEquivalenceTest(unittest.TestCase):
    def test_traced_modules_export_to_the_images_of_the_numpy_graph(self):
        rng = np.random.default_rng(5)
        for name, overrides in CONFIGS:
            config = support.tiny_config(name, **overrides)
            with self.subTest(arch=arch.describe(config)):
                state = arch.init_state(config)
                nodes = recurrent_trace(config, state) if config.is_recurrent else mobilenet_trace(config, state)
                traced = build_graph_from_trace(nodes, config.input_shape)
                built = arch.build_graph(config, state)
                self.assertEqual([node.kind for node in traced.nodes], [node.kind for node in built.nodes])
                self.assertEqual([node.inputs for node in traced.nodes], [node.inputs for node in built.nodes])
                for ours, theirs in zip(built.nodes, traced.nodes):
                    self.assertEqual(
                        {key: param.trainable for key, param in ours.params.items()},
                        {key: param.trainable for key, param in theirs.params.items()},
                        ours.name,
                    )
                inputs = rng.random((4,) + config.input_shape).astype(np.float32)
                options = case.export_options(config)
                from_trace = export_graph(traced, options, inputs).images
                from_plan = export_graph(built, options, inputs).images
                self.assertEqual(from_trace.model, from_plan.model)
                self.assertEqual(from_trace.trainable, from_plan.trainable)


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TorchTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp(prefix="train_compare_test_")
        self.addCleanup(shutil.rmtree, self.directory, True)

    def test_modules_have_the_parameters_of_the_plan(self):
        from train_compare import torch_models

        for name, overrides in CONFIGS:
            config = support.tiny_config(name, **overrides)
            module = torch_models.build_module(config)
            self.assertFalse(module.training)
            state = torch_models.state_of(module)
            self.assertEqual(list(state), list(arch.state_shapes(config)))
            for key, shape in arch.state_shapes(config).items():
                self.assertEqual(state[key].shape, shape, key)
            trainable = [key for key, parameter in module.named_parameters() if parameter.requires_grad]
            self.assertEqual(trainable, arch.trainable_names(config))

            # The weights of a state dictionary arrive in the module unchanged, and its output is that of the numpy graph.
            weights = arch.init_state(config)
            loaded = torch_models.build_module(config, weights)
            for key, value in torch_models.state_of(loaded).items():
                np.testing.assert_array_equal(value, weights[key], key)
            inputs = np.random.default_rng(0).random((3,) + config.input_shape).astype(np.float32)
            with torch.no_grad():
                outputs = loaded(torch.from_numpy(inputs)).numpy()
            model = numpy_backend.make_model(config, weights, recipe.make(config))
            np.testing.assert_allclose(outputs, model.outputs(model.prepare(inputs)), rtol=1e-4, atol=1e-5)
            with self.assertRaises(arch.ArchError):
                torch_models.build_module(config, {key: value for key, value in weights.items() if key != "classifier.bias"})

    def test_truncated_forward_gives_the_same_output(self):
        from train_compare import torch_models

        for name in ("lstm", "gru"):
            config = support.tiny_config(name)
            module = torch_models.build_module(config, arch.init_state(config))
            inputs = torch.from_numpy(np.random.default_rng(1).random((2,) + config.input_shape).astype(np.float32))
            with torch.no_grad():
                expected = module(inputs).numpy()
                for window in (1, 3, config.seq_len, config.seq_len + 5):
                    np.testing.assert_allclose(module.forward_truncated(inputs, window).numpy(), expected, rtol=1e-5, atol=1e-6)

    def test_export_through_torch_fx_equals_the_numpy_export(self):
        for name, overrides in CONFIGS:
            config = support.tiny_config(name, **overrides)
            numpy_dir = os.path.join(self.directory, f"numpy_{name}_{len(overrides)}")
            torch_dir = os.path.join(self.directory, f"torch_{name}_{len(overrides)}")
            from_numpy = case.export_case(numpy_dir, config, train_count=16, eval_count=8, backend="numpy")
            from_torch = case.export_case(torch_dir, config, train_count=16, eval_count=8, backend="torch")
            self.assertEqual(from_torch["backend"], "torch")
            for file in case.FILES + ("weights.npz",):
                self.assertEqual(from_numpy["files"][file]["crc32"], from_torch["files"][file]["crc32"], file)
            self.assertIn("images identical to those of the numpy backend", from_torch["export"]["notes"])
            self.assertTrue(any("front end against PyTorch" in note for note in from_torch["export"]["notes"]))

    def test_weights_from_the_initialisation_of_pytorch(self):
        for name, overrides in CONFIGS:
            config = support.tiny_config(name, **overrides)
            path = os.path.join(self.directory, f"init_{name}_{len(overrides)}")
            manifest = case.export_case(path, config, {"steps": 6}, train_count=16, eval_count=8, backend="torch", init="torch")
            self.assertEqual(manifest["weights"], "torch initialisation, seed 0")
            loaded = case.load_case(path)
            self.assertFalse(np.array_equal(loaded.state["classifier.weight"], arch.init_state(config)["classifier.weight"]))
            again = case.export_case(path + "_again", config, {"steps": 6}, train_count=16, eval_count=8, backend="torch", init="torch")
            self.assertEqual(manifest["files"]["model_trainable.hex"]["crc32"], again["files"]["model_trainable.hex"]["crc32"])
            if not config.is_recurrent:  # the BatchNorm statistics were calibrated, not left at 0 and 1
                self.assertGreater(float(np.abs(loaded.state["features.0.1.running_mean"]).max()), 0.0)
            run = numpy_backend.train(config, loaded.state, loaded.data, loaded.packed.recipe, loaded.packed.order)
            self.assertTrue(np.all(np.isfinite(run.step_loss)))

    def test_training_agrees_with_the_numpy_backend(self):
        from train_compare import torch_backend

        recipes = (
            ("mobilenet", {}, {"steps": 10}),
            ("mobilenet", {"variant": "v2"}, {"steps": 10, "optimizer": "momentum", "learning_rate": 0.1, "loss": "mse"}),
            ("mobilenet", {}, {"steps": 10, "optimizer": "adam", "learning_rate": 0.03, "loss": "sigmoid_bce"}),
            ("lstm", {}, {"steps": 12}),
            ("gru", {}, {"steps": 12, "sample_order": "shuffled"}),
            ("lstm", {}, {"steps": 12, "mode": "last_layer", "bptt_window": 0}),
            ("gru", {}, {"steps": 12, "bptt_window": 3, "optimizer": "adam", "learning_rate": 0.02}),
            ("lstm", {}, {"steps": 12, "bptt_window": 2, "optimizer": "momentum", "learning_rate": 0.1}),
        )
        for index, (name, overrides, plan) in enumerate(recipes):
            config = support.tiny_config(name, **overrides)
            with self.subTest(arch=arch.describe(config), **plan):
                path = os.path.join(self.directory, f"case{index}")
                case.export_case(path, config, plan, train_count=24, eval_count=12)
                loaded = case.load_case(path)
                expected = numpy_backend.train(config, loaded.state, loaded.data, loaded.packed.recipe, loaded.packed.order)
                run, versions = torch_backend.train(loaded)
                self.assertEqual(versions["torch"], torch.__version__)
                self.assertEqual(run.trained, expected.trained)
                np.testing.assert_allclose(run.step_loss, expected.step_loss, rtol=1e-4, atol=1e-5)
                np.testing.assert_allclose(run.before.outputs, expected.before.outputs, rtol=1e-4, atol=1e-5)
                np.testing.assert_allclose(run.after.outputs, expected.after.outputs, rtol=1e-3, atol=1e-4)
                self.assertEqual(run.before.correct, expected.before.correct)
                for tensor, value in expected.state.items():
                    np.testing.assert_allclose(run.state[tensor], value, rtol=1e-3, atol=1e-4, err_msg=tensor)
                    if tensor not in expected.trained:
                        np.testing.assert_array_equal(run.state[tensor], loaded.state[tensor], tensor)

    def test_gradient_clipping_agrees_with_the_numpy_backend(self):
        """torch.nn.utils.clip_grad_norm_ and the numpy backend both scale by clip / (norm + 1e-6)."""
        from train_compare import torch_backend

        config = support.tiny_config("gru")
        path = os.path.join(self.directory, "clipped")
        case.export_case(path, config, {"steps": 12, "gradient_clip_norm": 0.05}, train_count=24, eval_count=12)
        loaded = case.load_case(path)
        expected = numpy_backend.train(config, loaded.state, loaded.data, loaded.packed.recipe, loaded.packed.order)
        self.assertGreater(float(expected.gradient_norm.min()), 0.05)  # every step is clipped
        run, _ = torch_backend.train(loaded)
        np.testing.assert_allclose(run.gradient_norm, expected.gradient_norm, rtol=1e-3)
        np.testing.assert_allclose(run.step_loss, expected.step_loss, rtol=1e-4, atol=1e-5)
        for tensor in expected.trained:
            np.testing.assert_allclose(run.state[tensor], expected.state[tensor], rtol=1e-3, atol=1e-4, err_msg=tensor)


if __name__ == "__main__":
    unittest.main()
