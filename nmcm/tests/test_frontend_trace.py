"""Front-end logic without PyTorch: module description by duck typing and the trace interpreter.

The traces below are written by hand in the form ``torch.fx.symbolic_trace``
produces for the forward functions quoted in the comments. They exercise the
code that decides what a module, function or method call means; the thin
adapters that obtain a real trace from PyTorch are covered by
``test_frontend_torch.py`` (skipped without PyTorch).
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_torch as nn  # noqa: E402
import numpy as np  # noqa: E402
import support  # noqa: E402
from nmcm_common.executor import run_graph  # noqa: E402
from nmcm_common.frontends import (  # noqa: E402
    Ref,
    TraceNode,
    build_graph_from_sequence,
    build_graph_from_trace,
    describe_module,
)
from nmcm_common.frontends.torch_fx import convert_argument, default_concrete_args, target_name  # noqa: E402
from nmcm_common.frontends.torch_hooks import sample_shape  # noqa: E402
from nmcm_common.ir import MODEL_INPUT, Graph, GraphError, UnsupportedError  # noqa: E402
from nmcm_common.passes import split_stacked_recurrent  # noqa: E402

ALL = slice(None, None, None)


def placeholder(name, *default):
    return TraceNode(name, "placeholder", name, tuple(default))


def module(name, instance, *args, **kwargs):
    return TraceNode(name, "call_module", name, args, kwargs, describe_module(instance, name))


def function(name, target, *args, **kwargs):
    return TraceNode(name, "call_function", target, args, kwargs)


def method(name, target, *args, **kwargs):
    return TraceNode(name, "call_method", target, args, kwargs)


def output(value):
    return TraceNode("output", "output", "output", (value,))


def kinds(graph):
    return [node.kind for node in graph.nodes]


class DescribeModuleTest(unittest.TestCase):
    def setUp(self):
        self.rng = support.make_rng(101)

    def test_linear_and_conv(self):
        weight, bias = support.weights(self.rng, 3, 4), support.bias(self.rng, 3)
        spec = describe_module(nn.Linear(weight, bias), "fc")
        self.assertEqual((spec.kind, spec.name), ("Linear", "fc"))
        np.testing.assert_array_equal(spec.params["weight"].data, weight)
        self.assertTrue(spec.params["weight"].trainable)
        frozen = describe_module(nn.Linear(weight, None, requires_grad=False))
        self.assertNotIn("bias", frozen.params)
        self.assertFalse(frozen.params["weight"].trainable)
        conv = describe_module(nn.Conv2d(support.weights(self.rng, 4, 2, 3, 3), None, stride=2, padding=1, groups=2))
        self.assertEqual(
            conv.attrs, {"stride": (2, 2), "padding": (1, 1), "dilation": (1, 1), "groups": 2, "padding_mode": "zeros"}
        )

    def test_parameters_are_copied(self):
        weight = support.weights(self.rng, 2, 2)
        module_ = nn.Linear(weight)
        spec = describe_module(module_)
        spec.params["weight"].data[0, 0] = 42.0
        self.assertNotEqual(module_.weight.detach().numpy()[0, 0], 42.0)

    def test_batch_norm(self):
        gamma, beta, mean, var = support.batch_norm_params(self.rng, 3)
        spec = describe_module(nn.BatchNorm2d(gamma, beta, mean, var, eps=1e-3))
        self.assertEqual(spec.attrs, {"eps": 1e-3})
        self.assertEqual(
            [spec.params[n].trainable for n in ("weight", "bias", "running_mean", "running_var")],
            [True, True, False, False],
        )
        plain = describe_module(nn.BatchNorm1d(None, None, mean, var))  # affine=False
        np.testing.assert_array_equal(plain.params["weight"].data, np.ones(3))
        np.testing.assert_array_equal(plain.params["bias"].data, np.zeros(3))
        self.assertFalse(plain.params["weight"].trainable)
        with self.assertRaisesRegex(UnsupportedError, "running statistics"):
            describe_module(nn.BatchNorm2d(gamma, beta, None, None))

    def test_recurrent(self):
        weights = support.recurrent_weights(self.rng, "LSTM", 4, 3, layers=2)
        spec = describe_module(nn.LSTM(weights, 4, 3, num_layers=2, batch_first=True, dropout=0.1))
        self.assertEqual(
            sorted(spec.params),
            sorted(f"{p}_l{k}" for p in ("weight_ih", "weight_hh", "bias_ih", "bias_hh") for k in (0, 1)),
        )
        self.assertEqual((spec.attrs["num_layers"], spec.attrs["batch_first"], spec.attrs["dropout"]), (2, True, 0.1))
        no_bias = describe_module(nn.GRU(support.recurrent_weights(self.rng, "GRU", 4, 3), 4, 3, bias=False))
        np.testing.assert_array_equal(no_bias.params["bias_ih_l0"].data, np.zeros(9))
        self.assertFalse(no_bias.params["bias_hh_l0"].trainable)
        with self.assertRaisesRegex(UnsupportedError, "bidirectional"):
            describe_module(nn.GRU(weights, 4, 3, bidirectional=True))
        projected = nn.LSTM(weights, 4, 3)
        projected.proj_size = 2
        with self.assertRaisesRegex(UnsupportedError, "proj_size"):
            describe_module(projected)

    def test_plain_modules_and_unknown_classes(self):
        self.assertEqual(describe_module(nn.MaxPool2d(2)).attrs["stride"], 2)
        self.assertEqual(describe_module(nn.Softmax(dim=1)).attrs, {"dim": 1})
        self.assertEqual(describe_module(nn.Flatten()).attrs, {"start_dim": 1, "end_dim": -1})
        self.assertEqual(describe_module(nn.Hardswish()).kind, "Hardswish")
        unknown = describe_module(nn.Upsample(), "up")
        self.assertEqual((unknown.kind, unknown.attrs, unknown.params), ("Upsample", {}, {}))


class SequenceTest(unittest.TestCase):
    """The hook front end: a list of modules in call order."""

    def setUp(self):
        self.rng = support.make_rng(102)

    def simple_nn(self):
        # nmcm_common.nn.SimpleNN with smaller tensors; relu and pool are called twice.
        relu, pool = nn.ReLU(), nn.MaxPool2d(2, 2)
        self.conv1 = (support.weights(self.rng, 4, 1, 3, 3), support.bias(self.rng, 4))
        self.conv2 = (support.weights(self.rng, 6, 4, 3, 3), support.bias(self.rng, 6))
        self.fc = (support.weights(self.rng, 5, 54), support.bias(self.rng, 5))
        return [
            nn.Conv2d(*self.conv1, padding=1), relu, pool, nn.Conv2d(*self.conv2, padding=1), relu, pool,
            nn.Flatten(), nn.Linear(*self.fc),
        ]  # fmt: skip

    def test_plain_chain(self):
        modules = self.simple_nn()
        specs = [describe_module(m, f"m{i}") for i, m in enumerate(modules)]
        shapes = [((1, 12, 12), (4, 12, 12)), ((4, 12, 12), (4, 12, 12)), ((4, 12, 12), (4, 6, 6)),
                  ((4, 6, 6), (6, 6, 6)), ((6, 6, 6), (6, 6, 6)), ((6, 6, 6), (6, 3, 3)), ((6, 3, 3), (54,)), ((54,), (5,))]  # fmt: skip
        graph = build_graph_from_sequence(specs, (1, 12, 12), shapes)
        self.assertEqual(
            kinds(graph), ["Conv2d", "ReLU", "MaxPool2d", "Conv2d", "ReLU", "MaxPool2d", "Flatten", "Linear"]
        )
        self.assertTrue(graph.is_chain())
        self.assertEqual(graph.nodes[0].name, "m0")
        expected = Graph((1, 12, 12))
        index = expected.conv2d(MODEL_INPUT, *self.conv1, padding=1)
        index = expected.max_pool2d(expected.activation("ReLU", index), 2, 2)
        index = expected.conv2d(index, *self.conv2, padding=1)
        index = expected.max_pool2d(expected.activation("ReLU", index), 2, 2)
        expected.linear(expected.flatten(index), *self.fc)
        x = support.inputs_for(expected, 2)
        np.testing.assert_array_equal(run_graph(graph, x), run_graph(expected, x))

    def test_other_modules(self):
        gamma, beta, mean, var = support.batch_norm_params(self.rng, 3)
        modules = [
            nn.Conv2d(support.weights(self.rng, 3, 2, 3, 3), padding="same"), nn.BatchNorm2d(gamma, beta, mean, var),
            nn.Hardswish(), nn.Identity(), nn.AvgPool2d(2), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(support.weights(self.rng, 4, 3)), nn.Hardsigmoid(), nn.Softmax(dim=1),
        ]  # fmt: skip
        graph = build_graph_from_sequence([describe_module(m) for m in modules], (2, 8, 8))
        self.assertEqual(
            kinds(graph),
            ["Conv2d", "BatchNorm2d", "HardSwish", "AdaptiveAvgPool2d", "AdaptiveAvgPool2d", "Flatten", "Dropout",
             "Linear", "HardSigmoid", "Softmax"],
        )  # fmt: skip
        self.assertEqual(graph.nodes[0].attrs["padding"], (1, 1))  # 'same' for a 3x3 kernel
        self.assertEqual(graph.nodes[3].attrs["output_size"], (4, 4))  # AvgPool2d(2) on 8x8
        self.assertEqual(graph.nodes[6].attrs["p"], 0.3)

    def test_invisible_operations_are_reported(self):
        modules = self.simple_nn()
        del modules[6]  # the model calls torch.flatten() in forward() instead of nn.Flatten
        specs = [describe_module(m) for m in modules]
        with self.assertRaisesRegex(UnsupportedError, "frontend fx"):
            build_graph_from_sequence(specs, (1, 12, 12))
        shapes = [((1, 12, 12), (4, 12, 12)), ((4, 12, 12), (4, 12, 12)), ((4, 12, 12), (4, 6, 6)),
                  ((4, 6, 6), (6, 6, 6)), ((6, 6, 6), (6, 6, 6)), ((6, 6, 6), (6, 3, 3)), ((54,), (5,))]  # fmt: skip
        with self.assertRaisesRegex(UnsupportedError, "outside of its modules"):
            build_graph_from_sequence(specs, (1, 12, 12), shapes)

    def test_softmax_dimension(self):
        for dim in (1, -1, None):  # None: PyTorch's implicit dimension of a (batch, features) tensor
            graph = build_graph_from_sequence([describe_module(nn.Softmax(dim=dim))], (5,))
            self.assertEqual(kinds(graph), ["Softmax"])
        with self.assertRaisesRegex(UnsupportedError, "softmax"):
            build_graph_from_sequence([describe_module(nn.Softmax(dim=0))], (5,))
        with self.assertRaisesRegex(UnsupportedError, "softmax"):
            build_graph_from_sequence([describe_module(nn.Softmax(dim=1))], (2, 3, 3))

    def test_unsupported_modules(self):
        with self.assertRaisesRegex(UnsupportedError, "Upsample"):
            build_graph_from_sequence([describe_module(nn.Upsample())], (2, 4, 4))
        recurrent = nn.GRU(support.recurrent_weights(self.rng, "GRU", 4, 3), 4, 3)
        with self.assertRaisesRegex(UnsupportedError, "tuple"):
            build_graph_from_sequence([describe_module(recurrent)], (5, 4))
        with self.assertRaisesRegex(UnsupportedError, "ceil_mode"):
            build_graph_from_sequence([describe_module(nn.MaxPool2d(2, ceil_mode=True))], (2, 5, 5))
        with self.assertRaisesRegex(UnsupportedError, "average pooling"):
            build_graph_from_sequence([describe_module(nn.AvgPool2d(3, stride=2))], (2, 7, 7))
        with self.assertRaisesRegex(UnsupportedError, "padding_mode"):
            conv = nn.Conv2d(support.weights(self.rng, 2, 2, 3, 3), padding=1, padding_mode="reflect")
            build_graph_from_sequence([describe_module(conv)], (2, 5, 5))
        with self.assertRaisesRegex(UnsupportedError, "asymmetric"):
            conv = nn.Conv2d(support.weights(self.rng, 2, 2, 2, 2), padding="same")
            build_graph_from_sequence([describe_module(conv)], (2, 5, 5))
        with self.assertRaisesRegex(GraphError, "no layer modules"):
            build_graph_from_sequence([], (4,))


class TraceTest(unittest.TestCase):
    """The torch.fx front end: traces with module, function and method calls."""

    def setUp(self):
        self.rng = support.make_rng(103)

    def residual_trace(self, add_node, flatten_nodes, pool_node):
        """
        def forward(self, x):
            y = self.relu(self.bn1(self.conv1(x)))
            z = self.bn2(self.conv2(y))
            out = y + z                                   # add_node
            out = F.adaptive_avg_pool2d(out, (1, 1))      # pool_node
            out = torch.flatten(out, 1)                   # flatten_nodes
            return self.fc(out)
        """
        self.w1 = support.weights(self.rng, 4, 3, 3, 3)
        self.w2 = support.weights(self.rng, 4, 4, 3, 3)
        self.bn = [support.batch_norm_params(self.rng, 4) for _ in range(2)]
        self.fc = (support.weights(self.rng, 5, 4), support.bias(self.rng, 5))
        return (
            [
                placeholder("x"),
                module("conv1", nn.Conv2d(self.w1, stride=2, padding=1), Ref("x")),
                module("bn1", nn.BatchNorm2d(*self.bn[0]), Ref("conv1")),
                module("relu", nn.ReLU6(), Ref("bn1")),
                module("conv2", nn.Conv2d(self.w2, padding=1), Ref("relu")),
                module("bn2", nn.BatchNorm2d(*self.bn[1]), Ref("conv2")),
                add_node,
                pool_node,
            ]
            + flatten_nodes
            + [module("fc", nn.Linear(*self.fc), Ref(flatten_nodes[-1].name)), output(Ref("fc"))]
        )

    def expected_residual(self):
        graph = Graph((3, 8, 8))
        index = graph.conv2d(MODEL_INPUT, self.w1, stride=2, padding=1)
        y = graph.activation("ReLU6", graph.batch_norm(index, *self.bn[0]))
        z = graph.batch_norm(graph.conv2d(y, self.w2, padding=1), *self.bn[1])
        index = graph.flatten(graph.adaptive_avg_pool2d(graph.add(y, z), 1))
        graph.linear(index, *self.fc)
        return graph

    def test_residual_block_with_the_usual_spellings(self):
        adds = [
            function("add", "_operator.add", Ref("relu"), Ref("bn2")),  # y + z
            function("add", "torch.add", Ref("relu"), Ref("bn2")),  # torch.add(y, z)
            function("add", "_operator.iadd", Ref("relu"), Ref("bn2")),  # y += z
            method("add", "add", Ref("relu"), Ref("bn2")),  # y.add(z)
            method("add", "add_", Ref("relu"), other=Ref("bn2")),  # y.add_(other=z)
        ]
        pools = [
            function("pool", "torch.nn.functional.adaptive_avg_pool2d", Ref("add"), (1, 1)),
            function("pool", "torch.nn.functional.adaptive_avg_pool2d", Ref("add"), output_size=1),
            module("pool", nn.AdaptiveAvgPool2d((1, 1)), Ref("add")),
            function("pool", "torch.nn.functional.avg_pool2d", Ref("add"), 4),  # 4x4 map: the same thing
            method("pool", "mean", Ref("add"), (2, 3), keepdim=True),
        ]
        flattens = [
            [function("flat", "torch.flatten", Ref("pool"), 1)],
            [method("flat", "flatten", Ref("pool"), 1)],
            [function("flat", "torch.flatten", Ref("pool"), start_dim=1, end_dim=-1)],
            [method("size", "size", Ref("pool"), 0), method("flat", "view", Ref("pool"), Ref("size"), -1)],
            [method("flat", "reshape", Ref("pool"), (-1, 4))],
            [function("shape", "builtins.getattr", Ref("pool"), "shape"),
             function("batch", "_operator.getitem", Ref("shape"), 0),
             method("flat", "view", Ref("pool"), Ref("batch"), 4)],
        ]  # fmt: skip
        for position in range(max(len(adds), len(pools), len(flattens))):
            with self.subTest(position=position):
                trace = self.residual_trace(
                    adds[position % len(adds)], flattens[position % len(flattens)], pools[position % len(pools)]
                )
                graph = build_graph_from_trace(trace, (3, 8, 8))
                expected = self.expected_residual()
                self.assertEqual(kinds(graph), kinds(expected))
                self.assertEqual([n.inputs for n in graph.nodes], [n.inputs for n in expected.nodes])
                # conv1 0, bn1 1, relu 2, conv2 3, bn2 4: the Add reads its true predecessors
                self.assertEqual((graph.nodes[5].kind, graph.nodes[5].inputs), ("Add", [2, 4]))
                x = support.inputs_for(expected, 2)
                np.testing.assert_array_equal(run_graph(graph, x), run_graph(expected, x))

    def test_mean_over_the_spatial_dimensions_is_pooling_plus_flatten(self):
        # torchvision's MobileNetV2: x = self.features(x); x = x.mean([2, 3]); x = self.classifier(x)
        weight = support.weights(self.rng, 3, 4)
        trace = [
            placeholder("x"),
            module("act", nn.ReLU(), Ref("x")),
            method("mean", "mean", Ref("act"), [2, 3]),
            module("fc", nn.Linear(weight), Ref("mean")),
            output(Ref("fc")),
        ]
        graph = build_graph_from_trace(trace, (4, 5, 5))
        self.assertEqual(kinds(graph), ["ReLU", "AdaptiveAvgPool2d", "Flatten", "Linear"])
        x = support.inputs_for(graph, 2)
        np.testing.assert_allclose(run_graph(graph, x), np.maximum(x, 0).mean(axis=(2, 3)) @ weight.T, rtol=1e-6)
        with self.assertRaisesRegex(UnsupportedError, "global average pooling"):
            build_graph_from_trace(trace[:2] + [method("mean", "mean", Ref("act"), 1), output(Ref("mean"))], (4, 5, 5))

    def test_functional_activations_pooling_dropout_softmax(self):
        """
        def forward(self, x):
            x = F.max_pool2d(F.relu(self.conv(x)), 2)
            x = F.hardswish(x); x = torch.sigmoid(x); x = x.tanh(); x = F.relu6(x, inplace=True)
            x = F.hardsigmoid(x); x = x.relu_()
            x = F.dropout(x.flatten(1), p=0.2, training=self.training)
            return F.softmax(self.fc(x), dim=1)
        """
        conv = nn.Conv2d(support.weights(self.rng, 2, 1, 3, 3), padding=1)
        trace = [
            placeholder("x"),
            module("conv", conv, Ref("x")),
            function("relu", "torch.nn.functional.relu", Ref("conv")),
            function("pool", "torch.nn.functional.max_pool2d", Ref("relu"), 2),
            function("hs", "torch.nn.functional.hardswish", Ref("pool")),
            function("sig", "torch.sigmoid", Ref("hs")),
            method("tanh", "tanh", Ref("sig")),
            function("r6", "torch.nn.functional.relu6", Ref("tanh"), inplace=True),
            function("hsig", "torch.nn.functional.hardsigmoid", Ref("r6")),
            method("relu2", "relu_", Ref("hsig")),
            method("flat", "flatten", Ref("relu2"), 1),
            function("drop", "torch.nn.functional.dropout", Ref("flat"), p=0.2, training=False),
            module("fc", nn.Linear(support.weights(self.rng, 3, 8)), Ref("drop")),
            function("soft", "torch.nn.functional.softmax", Ref("fc"), dim=1),
            output(Ref("soft")),
        ]
        graph = build_graph_from_trace(trace, (1, 4, 4))
        self.assertEqual(
            kinds(graph),
            ["Conv2d", "ReLU", "MaxPool2d", "HardSwish", "Sigmoid", "Tanh", "ReLU6", "HardSigmoid", "ReLU", "Flatten",
             "Dropout", "Linear", "Softmax"],
        )  # fmt: skip
        self.assertEqual(graph.nodes[2].attrs["kernel_size"], (2, 2))
        self.assertEqual(graph.nodes[2].attrs["stride"], (2, 2))
        self.assertEqual(graph.nodes[10].attrs["p"], 0.2)
        self.assertTrue(graph.is_chain())

    def test_forward_arguments_with_defaults(self):
        # SimpleNN.forward(self, x, return_probs=False) traced with concrete_args={"return_probs": False}:
        # torch.fx adds a placeholder with the default, an eq() and a torch._assert() call.
        trace = [
            placeholder("x"),
            placeholder("return_probs_1", False),
            function("eq", "_operator.eq", Ref("return_probs_1"), False),
            function("_assert", "torch._assert", Ref("eq"), "return_probs has been specialized to have value False"),
            module("fc", nn.Linear(support.weights(self.rng, 2, 4)), Ref("x")),
            output(Ref("fc")),
        ]
        self.assertEqual(kinds(build_graph_from_trace(trace, (4,))), ["Linear"])

    def test_squeeze_excitation_as_torchvision_writes_it(self):
        # torchvision's SqueezeExcitation: scale = hardsigmoid(fc2(relu(fc1(avgpool(x))))); scale * x.
        # The product is exported as a Mul whose first input is the full tensor, whatever the order.
        rng = support.make_rng(31)
        fc1 = nn.Conv2d(support.weights(rng, 2, 4, 1, 1), support.bias(rng, 2))
        fc2 = nn.Conv2d(support.weights(rng, 4, 2, 1, 1), support.bias(rng, 4))
        for spelling in (
            function("scaled", "_operator.mul", Ref("gate"), Ref("x")),  # scale * x
            function("scaled", "torch.mul", Ref("x"), Ref("gate")),  # torch.mul(x, scale)
            method("scaled", "mul", Ref("x"), Ref("gate")),  # x.mul(scale)
            function("scaled", "_operator.imul", Ref("x"), Ref("gate")),  # x *= scale
        ):
            with self.subTest(spelling=spelling.target):
                trace = [
                    placeholder("x"),
                    module("pool", nn.AdaptiveAvgPool2d(1), Ref("x")),
                    module("fc1", fc1, Ref("pool")),
                    module("relu", nn.ReLU(), Ref("fc1")),
                    module("fc2", fc2, Ref("relu")),
                    function("gate", "torch.nn.functional.hardsigmoid", Ref("fc2")),
                    spelling,
                    output(Ref("scaled")),
                ]
                graph = build_graph_from_trace(trace, (4, 3, 3))
                self.assertEqual(kinds(graph), ["AdaptiveAvgPool2d", "Conv2d", "ReLU", "Conv2d", "HardSigmoid", "Mul"])
                self.assertEqual(graph.nodes[5].inputs, [MODEL_INPUT, 4])
                x = support.inputs_for(graph, 2)
                gate = run_graph(graph, x, return_all=True)[4]
                np.testing.assert_allclose(run_graph(graph, x), x * gate.reshape(2, 4, 1, 1), rtol=1e-12)

    def test_unused_branches_are_dropped(self):
        trace = [
            placeholder("x"),
            module("used", nn.ReLU(), Ref("x")),
            module("unused", nn.Tanh(), Ref("x")),
            function("unsupported", "torch.cat", [Ref("used"), Ref("unused")], 1),
            module("fc", nn.Linear(support.weights(self.rng, 2, 4)), Ref("used")),
            output(Ref("fc")),
        ]
        self.assertEqual(kinds(build_graph_from_trace(trace, (4,))), ["ReLU", "Linear"])

    def test_unsupported_things_are_named_when_they_matter(self):
        relu = module("act", nn.ReLU(), Ref("x"))
        cases = [
            ([function("cat", "torch.cat", [Ref("act"), Ref("act")], 1), output(Ref("cat"))], "torch.cat"),
            ([function("mul", "_operator.mul", Ref("act"), 2.0), output(Ref("mul"))], "constant"),
            ([function("add", "_operator.add", Ref("act"), 1.0), output(Ref("add"))], "constant"),
            ([module("up", nn.Upsample(), Ref("act")), output(Ref("up"))], "Upsample"),
            ([TraceNode("w", "get_attr", "weight"), function("add", "_operator.add", Ref("act"), Ref("w")), output(Ref("add"))], "attribute"),
            ([output((Ref("act"), Ref("act")))], "returns 2 values"),
            ([method("flat", "flatten", Ref("act")), output(Ref("flat"))], "start_dim"),
            ([method("view", "view", Ref("act"), 2, 2), output(Ref("view"))], "flatten"),
            ([function("soft", "torch.softmax", Ref("act"), 0), output(Ref("soft"))], "softmax"),
            ([function("item", "_operator.getitem", Ref("act"), 0), output(Ref("item"))], "indexing"),
            ([placeholder("y"), function("add", "_operator.add", Ref("act"), Ref("y")), output(Ref("add"))], "second model input"),
        ]  # fmt: skip
        for tail, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(UnsupportedError, message):
                    build_graph_from_trace([placeholder("x"), relu] + tail, (4,))
        with self.assertRaisesRegex(UnsupportedError, "returns its input"):
            build_graph_from_trace([placeholder("x"), output(Ref("x"))], (4,))
        with self.assertRaisesRegex(GraphError, "no output"):
            build_graph_from_trace([placeholder("x"), relu], (4,))
        with self.assertRaisesRegex(GraphError, "not defined"):
            build_graph_from_trace([placeholder("x"), module("a", nn.ReLU(), Ref("nope")), output(Ref("a"))], (4,))


class TraceDetailTest(unittest.TestCase):
    def setUp(self):
        self.rng = support.make_rng(105)

    def test_output_need_not_be_the_last_call(self):
        # y = self.a(x); z = self.b(y); return y   -- and a model that returns a one-element tuple
        trace = [
            placeholder("x"),
            module("a", nn.ReLU(), Ref("x")),
            module("b", nn.Tanh(), Ref("a")),
            module("c", nn.Sigmoid(), Ref("b")),
            output((Ref("a"),)),
        ]
        self.assertEqual(kinds(build_graph_from_trace(trace, (4,))), ["ReLU"])

    def test_one_dimensional_pooling_valid_padding_and_contiguous(self):
        conv = nn.Conv2d(support.weights(self.rng, 2, 1, 3, 3), padding="valid")
        trace = [
            placeholder("x"),
            module("conv", conv, Ref("x")),
            method("cont", "contiguous", Ref("conv")),
            method("shape", "size", Ref("cont")),
            function("batch", "_operator.getitem", Ref("shape"), 0),
            function("sizes", "_operator.getitem", (4, 5), 1),  # indexing a constant tuple
            method("flat", "view", Ref("cont"), Ref("batch"), -1),
            output(Ref("flat")),
        ]
        graph = build_graph_from_trace(trace, (1, 5, 5))
        self.assertEqual(kinds(graph), ["Conv2d", "Flatten"])
        self.assertEqual(graph.nodes[0].attrs["padding"], (0, 0))
        self.assertEqual(graph.output_shape, (18,))
        for pool in (
            module("pool", nn.AdaptiveAvgPool1d(2), Ref("x")),
            function("pool", "torch.nn.functional.adaptive_avg_pool1d", Ref("x"), 2),
        ):
            pooled = build_graph_from_trace([placeholder("x"), pool, output(Ref("pool"))], (3, 8))
            self.assertEqual((kinds(pooled), pooled.output_shape), (["AdaptiveAvgPool1d"], (3, 2)))

    def test_recurrent_called_with_an_explicit_none_state(self):
        weights = support.recurrent_weights(self.rng, "GRU", 4, 5)
        trace = [
            placeholder("x"),
            module("gru", nn.GRU(weights, 4, 5, batch_first=True), Ref("x"), None),
            function("out", "_operator.getitem", Ref("gru"), 0),
            function("last", "_operator.getitem", Ref("out"), (ALL, -1)),
            output(Ref("last")),
        ]
        graph = build_graph_from_trace(trace, (6, 4))
        self.assertEqual((kinds(graph), graph.output_shape), (["GRU"], (5,)))
        # selecting another step, or a slice of the features, is not the last step
        for index in ((ALL, 0), (ALL, -1, 0), -1, (ALL, True)):
            trace[3] = function("last", "_operator.getitem", Ref("out"), index)
            with self.assertRaisesRegex(UnsupportedError, "last time step"):
                build_graph_from_trace(trace, (6, 4))


class RecurrentTraceTest(unittest.TestCase):
    def setUp(self):
        self.rng = support.make_rng(104)
        self.fc = (support.weights(self.rng, 2, 5), support.bias(self.rng, 2))

    def classifier(self, kind, selection, batch_first=True, layers=1):
        self.weights = support.recurrent_weights(self.rng, kind, 4, 5, layers)
        cls = nn.LSTM if kind == "LSTM" else nn.GRU
        rnn = cls(self.weights, 4, 5, num_layers=layers, batch_first=batch_first)
        trace = [placeholder("x"), module("rnn", rnn, Ref("x"))] + selection
        trace += [module("fc", nn.Linear(*self.fc), Ref(selection[-1].name)), output(Ref("fc"))]
        return build_graph_from_trace(trace, (6, 4))

    def expected(self, kind, layers=1):
        graph = Graph((6, 4))
        index = graph.recurrent(kind, MODEL_INPUT, self.weights, 5)
        graph.linear(index, *self.fc)
        return graph

    def check(self, graph, kind, layers=1):
        expected = self.expected(kind, layers)
        self.assertEqual(kinds(graph), [kind, "Linear"])
        self.assertFalse(graph.nodes[0].attrs["return_sequences"])
        self.assertEqual(graph.nodes[0].output_shape, (5,))
        x = support.inputs_for(expected, 3)
        np.testing.assert_array_equal(run_graph(graph, x), run_graph(expected, x))

    def test_last_step_of_a_batch_first_lstm(self):
        # out, _ = self.lstm(x); return self.fc(out[:, -1, :])
        selection = [
            function("out", "_operator.getitem", Ref("rnn"), 0),
            function("last", "_operator.getitem", Ref("out"), (ALL, -1, ALL)),
        ]
        self.check(self.classifier("LSTM", selection), "LSTM")
        # out[:, -1] and the explicit index of the last step
        for index in ((ALL, -1), (ALL, 5, ALL)):
            selection[1] = function("last", "_operator.getitem", Ref("out"), index)
            self.check(self.classifier("LSTM", selection), "LSTM")

    def test_last_step_of_a_time_major_gru(self):
        # out, h = self.gru(x); return self.fc(out[-1])
        selection = [
            function("out", "_operator.getitem", Ref("rnn"), 0),
            function("last", "_operator.getitem", Ref("out"), -1),
        ]
        self.check(self.classifier("GRU", selection, batch_first=False), "GRU")
        # the batch-first spelling does not select the last step of a time-major output
        selection[1] = function("last", "_operator.getitem", Ref("out"), (ALL, -1, ALL))
        with self.assertRaisesRegex(UnsupportedError, "last time step"):
            self.classifier("GRU", selection, batch_first=False)

    def test_final_hidden_state(self):
        # _, (h, c) = self.lstm(x); return self.fc(h[-1])
        selection = [
            function("state", "_operator.getitem", Ref("rnn"), 1),
            function("h", "_operator.getitem", Ref("state"), 0),
            function("last", "_operator.getitem", Ref("h"), -1),
        ]
        self.check(self.classifier("LSTM", selection), "LSTM")
        # _, h = self.gru(x); return self.fc(h.squeeze(0))
        selection = [function("h", "_operator.getitem", Ref("rnn"), 1), method("last", "squeeze", Ref("h"), 0)]
        self.check(self.classifier("GRU", selection), "GRU")
        # the cell state is not available
        selection = [
            function("state", "_operator.getitem", Ref("rnn"), 1),
            function("c", "_operator.getitem", Ref("state"), 1),
            function("last", "_operator.getitem", Ref("c"), -1),
        ]
        with self.assertRaisesRegex(UnsupportedError, "cell state"):
            self.classifier("LSTM", selection)

    def test_stacked_module_becomes_one_node_that_the_split_pass_handles(self):
        selection = [
            function("out", "_operator.getitem", Ref("rnn"), 0),
            function("last", "_operator.getitem", Ref("out"), (ALL, -1, ALL)),
        ]
        graph = self.classifier("GRU", selection, layers=2)
        self.assertEqual(graph.nodes[0].attrs["num_layers"], 2)
        split, _ = split_stacked_recurrent(graph)
        self.assertEqual(kinds(split), ["GRU", "GRU", "Linear"])
        x = support.inputs_for(graph, 2)
        np.testing.assert_array_equal(run_graph(split, x), run_graph(graph, x))

    def test_two_modules_in_a_row_use_the_whole_sequence(self):
        # out, _ = self.gru1(x); out, _ = self.gru2(out); return out   (sequence output)
        first = support.recurrent_weights(self.rng, "GRU", 4, 5)
        second = support.recurrent_weights(self.rng, "GRU", 5, 3)
        trace = [
            placeholder("x"),
            module("gru1", nn.GRU(first, 4, 5, batch_first=True), Ref("x")),
            function("out1", "_operator.getitem", Ref("gru1"), 0),
            module("gru2", nn.GRU(second, 5, 3, batch_first=True), Ref("out1")),
            function("out2", "_operator.getitem", Ref("gru2"), 0),
            output(Ref("out2")),
        ]
        graph = build_graph_from_trace(trace, (6, 4))
        self.assertEqual([n.attrs["return_sequences"] for n in graph.nodes], [True, True])
        self.assertEqual(graph.output_shape, (6, 3))

    def test_sequence_and_last_step_cannot_both_be_used(self):
        weights = support.recurrent_weights(self.rng, "GRU", 4, 5)
        trace = [
            placeholder("x"),
            module("gru", nn.GRU(weights, 4, 5, batch_first=True), Ref("x")),
            function("out", "_operator.getitem", Ref("gru"), 0),
            module("act", nn.Tanh(), Ref("out")),
            function("last", "_operator.getitem", Ref("out"), (ALL, -1, ALL)),
            module("act2", nn.Tanh(), Ref("last")),
            output(Ref("act2")),
        ]
        with self.assertRaisesRegex(UnsupportedError, "one output"):
            build_graph_from_trace(trace, (6, 4))

    def test_tuple_and_initial_state(self):
        weights = support.recurrent_weights(self.rng, "GRU", 4, 5)
        gru = nn.GRU(weights, 4, 5)
        with self.assertRaisesRegex(UnsupportedError, r"\[0\]"):
            build_graph_from_trace(
                [
                    placeholder("x"),
                    module("gru", gru, Ref("x")),
                    module("fc", nn.Linear(*self.fc), Ref("gru")),
                    output(Ref("fc")),
                ],
                (6, 4),
            )
        with self.assertRaisesRegex(UnsupportedError, "initial state"):
            build_graph_from_trace(
                [placeholder("x"), module("act", nn.Tanh(), Ref("x")), module("gru", gru, Ref("x"), Ref("act")),
                 function("out", "_operator.getitem", Ref("gru"), 0), output(Ref("out"))],
                (6, 4),
            )  # fmt: skip


class AdapterHelperTest(unittest.TestCase):
    """The parts of the PyTorch adapters that do not touch PyTorch."""

    def test_target_name(self):
        import operator

        self.assertEqual(target_name("relu"), "relu")
        self.assertEqual(target_name(operator.add), "_operator.add")
        self.assertEqual(target_name(len), "builtins.len")

    def test_default_concrete_args(self):
        class Model:
            def forward(self, x, return_probs=False, scale=None, *extra, **named):
                return x

            def plain(self, x):
                return x

        self.assertEqual(default_concrete_args(Model().forward), {"return_probs": False, "scale": None})
        self.assertEqual(default_concrete_args(Model().plain), {})

    def test_convert_argument(self):
        class Node:
            def __init__(self, name):
                self.name = name

        node = Node("n1")
        converted = convert_argument((node, [node, 2], slice(None, node, -1), "text", None), Node)
        self.assertEqual(converted, (Ref("n1"), [Ref("n1"), 2], slice(None, Ref("n1"), -1), "text", None))

    def test_sample_shape(self):
        self.assertEqual(sample_shape(nn.FakeTensor(np.zeros((2, 3, 4)))), (3, 4))
        self.assertEqual(sample_shape((1, 2)), ())


if __name__ == "__main__":
    unittest.main()
