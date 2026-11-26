"""The PyTorch adapters, executed against a stand-in for the PyTorch API.

PyTorch is not available where these tests have to run. To execute the adapter
code at all, ``fake_torch`` imitates the calls the adapters make
(``register_forward_hook``, ``named_modules``, ``torch.fx.symbolic_trace``
returning a graph of nodes, ``torch.no_grad``, ...). This catches mistakes in
the adapters themselves; whether the imitation matches PyTorch is not tested
here. ``test_frontend_torch.py`` does that with the real library.
"""

import contextlib
import io
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_torch as nn  # noqa: E402
import numpy as np  # noqa: E402
import support  # noqa: E402
from nmcm_common.executor import run_graph  # noqa: E402
from nmcm_common.frontends import build_graph_from_sequence, describe_module  # noqa: E402
from nmcm_common.frontends.torch_fx import trace_fx  # noqa: E402
from nmcm_common.frontends.torch_hooks import trace_hooks  # noqa: E402
from nmcm_common.frontends.torch_verify import verify_against_torch  # noqa: E402
from nmcm_common.ir import UnsupportedError  # noqa: E402
from nmcm_common.nmcf import read_model, to_graph  # noqa: E402
from nmcm_common.passes import VerificationError  # noqa: E402
from nmcm_parser.__main__ import main as parser_main  # noqa: E402


def compute(layer, x):
    """Forward pass of a stand-in layer on a stand-in tensor, through the reference executor."""
    graph = build_graph_from_sequence([describe_module(layer)], x.shape[1:])
    return nn.FakeTensor(run_graph(graph, x.detach().numpy(), np.float32), requires_grad=False)


nn.Module.forward = compute


def small_model(rng, **kwargs):
    relu = nn.ReLU()
    layers = [
        nn.Conv2d(support.weights(rng, 3, 1, 3, 3), support.bias(rng, 3), padding=1),
        relu,
        nn.MaxPool2d(2),
        nn.Conv2d(support.weights(rng, 4, 3, 3, 3), support.bias(rng, 4), padding=1),
        relu,  # the same module instance is called twice
        nn.Flatten(),
        nn.Linear(support.weights(rng, 2, 64), support.bias(rng, 2)),
    ]
    return nn.Model(layers, **kwargs)


class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.rng = support.make_rng(111)
        modules = {}
        self.torch, self.fx = nn.install(modules)
        patcher = mock.patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_hooks_record_the_layers_in_call_order(self):
        model = small_model(self.rng)
        graph = trace_hooks(model, (1, 8, 8))
        self.assertEqual(
            [n.kind for n in graph.nodes], ["Conv2d", "ReLU", "MaxPool2d", "Conv2d", "ReLU", "Flatten", "Linear"]
        )
        self.assertEqual(graph.nodes[0].name, "layers.0")
        self.assertEqual(graph.nodes[4].name, "layers.1")  # the shared ReLU keeps its first name
        self.assertTrue(graph.nodes[0].params["weight"].trainable)
        # one forward pass in evaluation mode, mode restored, hooks removed
        self.assertEqual((model.calls, model.modes_seen, model.training), (1, [False], True))
        self.assertEqual(model.hooks_left(), 0)
        x = support.inputs_for(graph, 2)
        np.testing.assert_allclose(run_graph(graph, x, np.float32), model(nn.FakeTensor(x, False)).numpy(), rtol=1e-6)

    def test_hooks_are_removed_when_the_model_fails(self):
        def broken(model, x):
            model.layers[0](x)
            raise RuntimeError("boom")

        model = small_model(self.rng, forward_function=broken, training=False)
        with self.assertRaisesRegex(RuntimeError, "boom"):
            trace_hooks(model, (1, 8, 8))
        self.assertEqual(model.hooks_left(), 0)
        self.assertFalse(model.training)

    def test_hooks_notice_operations_between_the_modules(self):
        def with_hidden_flatten(model, x):
            for layer in model.layers[:5]:
                x = layer(x)
            x = nn.FakeTensor(x.numpy().reshape(x.shape[0], -1), False)  # torch.flatten(x, 1) in forward()
            return model.layers[6](x)

        model = small_model(self.rng, forward_function=with_hidden_flatten)
        with self.assertRaisesRegex(UnsupportedError, "outside of its modules"):
            trace_hooks(model, (1, 8, 8))

    def test_verification_against_the_model(self):
        model = small_model(self.rng)
        graph = trace_hooks(model, (1, 8, 8))
        result = verify_against_torch(model, graph, samples=3)
        self.assertEqual(result.samples, 3)
        self.assertLessEqual(result.max_abs_error, result.tolerance)
        self.assertTrue(model.training)  # restored
        self.assertEqual(model.modes_seen[-1], False)  # compared in evaluation mode
        graph.nodes[-1].params["bias"].data[0] += 0.5
        with self.assertRaises(VerificationError):
            verify_against_torch(model, graph)
        with self.assertRaisesRegex(UnsupportedError, "single tensor"):
            verify_against_torch(nn.Model([], forward_function=lambda m, x: (x, x)), graph)

    def test_verification_moves_the_batch_dimension(self):
        seen = {}

        def time_major(model, x):
            seen["shape"] = x.shape
            batch_first = np.moveaxis(x.numpy(), 1, 0)
            return nn.FakeTensor(np.tanh(batch_first), False)  # output (B, T, I)

        graph = build_graph_from_sequence([describe_module(nn.Tanh())], (5, 3))
        result = verify_against_torch(nn.Model([], forward_function=time_major), graph, samples=2, batch_dim=1)
        self.assertEqual(seen["shape"], (5, 2, 3))  # (T, B, I)
        self.assertLessEqual(result.max_abs_error, result.tolerance)

        def time_major_output(model, x):  # a sequence output that is time major as well, in a one-element tuple
            return (nn.FakeTensor(np.tanh(x.numpy()), False),)

        model = nn.Model([], forward_function=time_major_output)
        result = verify_against_torch(model, graph, samples=2, batch_dim=1)
        self.assertLessEqual(result.max_abs_error, result.tolerance)

    def test_fx_trace_is_copied_node_by_node(self):
        conv = nn.Conv2d(support.weights(self.rng, 2, 1, 3, 3), padding=1)
        linear = nn.Linear(support.weights(self.rng, 3, 128))
        node = nn.FxNode
        x = node("x", "placeholder", "x")
        flag = node("return_probs_1", "placeholder", "return_probs", (False,))
        c = node("conv", "call_module", "features.0", (x,))
        r = node("relu", "call_function", max, (c,))  # a callable target; its name decides
        r.target = type("fn", (), {"__module__": "torch.nn.functional", "__name__": "relu"})()
        a = node("add", "call_function", __import__("operator").add, (c, r))
        f = node("flatten", "call_method", "flatten", (a, 1))
        y = node("fc", "call_module", "classifier", (f,))
        out = node("output", "output", "output", (y,))
        calls = {}

        class Traced:
            graph = type("G", (), {"nodes": [x, flag, c, r, a, f, y, out]})()

            def named_modules(self):
                return [("", self), ("features.0", conv), ("classifier", linear)]

        def symbolic_trace(model, concrete_args=None):
            calls["concrete_args"] = concrete_args
            return Traced()

        self.fx.symbolic_trace = symbolic_trace

        class Net:
            def forward(self, x, return_probs=False):
                return x

        graph = trace_fx(Net(), (1, 8, 8))
        self.assertEqual(calls["concrete_args"], {"return_probs": False})
        self.assertEqual([n.kind for n in graph.nodes], ["Conv2d", "ReLU", "Add", "Flatten", "Linear"])
        self.assertEqual(graph.nodes[2].inputs, [0, 1])
        self.assertEqual((graph.nodes[0].name, graph.nodes[4].name), ("features.0", "classifier"))

        class Plain:
            def forward(self, x):
                return x

        trace_fx(Plain(), (1, 8, 8))
        self.assertIsNone(calls["concrete_args"])  # nothing to specialise
        trace_fx(Plain(), (1, 8, 8), concrete_args={"mode": 1})
        self.assertEqual(calls["concrete_args"], {"mode": 1})


class ParserModelPathTest(unittest.TestCase):
    """``nmcm_parser --model`` from loading the model to the written files, with the stand-in for PyTorch."""

    def setUp(self):
        self.rng = support.make_rng(112)
        modules = {}
        self.torch, self.fx = nn.install(modules)
        patcher = mock.patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.directory = tempfile.mkdtemp(prefix="nmcm_model_path_")
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)
        self.model = small_model(self.rng)
        self.loaded = []

        def load(path, weights_only=True):
            self.loaded.append((path, weights_only))
            return self.model

        self.torch.load = load

    def run_parser(self, *arguments):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            code = parser_main(["--model", "net.pth", "--hex_out_dir", self.directory, "--no-headers", *arguments])
        return code, stream.getvalue()

    def test_hook_front_end(self):
        code, text = self.run_parser("--input_size", "(1,8,8)")
        self.assertEqual(code, 0, text)
        self.assertEqual(self.loaded, [(os.path.abspath("net.pth"), False)])  # as the previous exporter loaded it
        self.assertIn("front end against PyTorch", text)
        with open(os.path.join(self.directory, "model.hex"), "rb") as handle:
            model = handle.read()
        with open(os.path.join(self.directory, "model_trainable.hex"), "rb") as handle:
            decoded = read_model(model, handle.read())
        self.assertEqual([layer.kind for layer in decoded.layers][:3], ["Conv2d", "ReLU", "MaxPool2d"])
        x = support.inputs_for(to_graph(decoded), 2)
        np.testing.assert_allclose(
            run_graph(to_graph(decoded), x, np.float32), self.model(nn.FakeTensor(x, False)).numpy(), rtol=1e-5
        )

    def test_a_model_whose_class_cannot_be_imported_is_explained(self):
        # torch.save(model, path) stores the class by its module; saved by the script that defines the
        # class, that is '__main__', which another program cannot import.
        def load(path, weights_only=True):
            raise AttributeError("Can't get attribute 'SmallCnn' on <module '__main__'>")

        self.torch.load = load
        code, text = self.run_parser("--input_size", "(1,8,8)")
        self.assertEqual(code, 1)
        self.assertIn("[ERROR] net.pth cannot be loaded: Can't get attribute 'SmallCnn'", text)
        self.assertIn("PYTHONPATH", text)
        self.assertIn("export from that script with nmcm_common", text)

    def test_front_end_check_can_be_switched_off_and_wrong_shapes_are_reported(self):
        code, text = self.run_parser("--input_size", "(1,8,8)", "--no-verify_frontend")
        self.assertEqual(code, 0, text)
        self.assertNotIn("front end against PyTorch", text)
        code, text = self.run_parser("--input_size", "(1,8,10)")  # the Linear layer no longer fits
        self.assertEqual(code, 1)
        self.assertIn("[ERROR]", text)

    def test_fx_front_end(self):
        node = nn.FxNode
        x = node("x", "placeholder", "x")
        layers = [node(f"n{i}", "call_module", f"layers.{i}", ()) for i in range(len(self.model.layers))]
        previous = x
        for item in layers:
            item.args = (previous,)
            previous = item
        nodes = [x] + layers + [node("output", "output", "output", (previous,))]
        model = self.model

        class Traced:
            graph = type("G", (), {"nodes": nodes})()

            def named_modules(self):
                return [(f"layers.{i}", layer) for i, layer in enumerate(model.layers)]

        self.fx.symbolic_trace = lambda module, concrete_args=None: Traced()
        code, text = self.run_parser("--input_size", "(1,8,8)", "--frontend", "fx")
        self.assertEqual(code, 0, text)
        self.assertIn("front end against PyTorch", text)
        self.assertIn("wrote layout 3", text)


if __name__ == "__main__":
    unittest.main()
