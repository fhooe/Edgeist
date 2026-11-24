"""PyTorch front ends against real PyTorch models. Skipped as a whole when PyTorch is not installed.

Every test builds a small ``torch.nn.Module``, converts it with a front end and
compares the numpy reference executor with the output of the PyTorch model.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import support  # noqa: E402

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
except ImportError:  # the whole module is skipped below
    torch = None

from nmcm_common.executor import run_graph, run_quantized  # noqa: E402
from nmcm_common.export import ExportOptions, export_graph  # noqa: E402
from nmcm_common.ir import UnsupportedError  # noqa: E402
from nmcm_common.nmcf import read_model, to_graph  # noqa: E402
from nmcm_common.passes import VerificationError  # noqa: E402

if torch is not None:
    from nmcm_common.frontends.torch_fx import trace_fx
    from nmcm_common.frontends.torch_hooks import trace_hooks
    from nmcm_common.frontends.torch_verify import verify_against_torch

    class ConvBlock(nn.Sequential):
        def __init__(self, channels_in, channels_out, kernel, stride=1, groups=1, activation=True):
            layers = [
                nn.Conv2d(channels_in, channels_out, kernel, stride, kernel // 2, groups=groups, bias=False),
                nn.BatchNorm2d(channels_out),
            ]
            if activation:
                layers.append(nn.ReLU6(inplace=True))
            super().__init__(*layers)

    class InvertedResidual(nn.Module):
        def __init__(self, channels_in, channels_out, stride, expand):
            super().__init__()
            hidden = channels_in * expand
            self.use_residual = stride == 1 and channels_in == channels_out
            self.block = nn.Sequential(
                ConvBlock(channels_in, hidden, 1),
                ConvBlock(hidden, hidden, 3, stride, groups=hidden),
                ConvBlock(hidden, channels_out, 1, activation=False),
            )

        def forward(self, x):
            return x + self.block(x) if self.use_residual else self.block(x)

    class TinyMobileNetV2(nn.Module):
        def __init__(self, classes=5):
            super().__init__()
            self.features = nn.Sequential(
                ConvBlock(3, 6, 3, 2),
                InvertedResidual(6, 6, 1, 3),
                InvertedResidual(6, 12, 2, 3),
                InvertedResidual(12, 12, 1, 3),
                ConvBlock(12, 24, 1),
            )
            self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(24, classes))

        def forward(self, x):
            x = self.features(x)
            x = F.adaptive_avg_pool2d(x, (1, 1))
            x = torch.flatten(x, 1)
            return self.classifier(x)

    class TinyMobileNetV1(nn.Sequential):
        def __init__(self, classes=5):
            super().__init__(
                ConvBlock(3, 8, 3, 2),
                ConvBlock(8, 8, 3, groups=8),
                ConvBlock(8, 16, 1),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(16, classes),
            )

    class RecurrentClassifier(nn.Module):
        def __init__(self, kind, layers=1, batch_first=True, use_state=False):
            super().__init__()
            cls = nn.LSTM if kind == "LSTM" else nn.GRU
            self.rnn = cls(4, 5, num_layers=layers, batch_first=batch_first)
            self.fc = nn.Linear(5, 3)
            self.batch_first = batch_first
            self.use_state = use_state
            self.kind = kind

        def forward(self, x):
            out, state = self.rnn(x)
            if self.use_state:
                hidden = state[0] if self.kind == "LSTM" else state
                return self.fc(hidden[-1])
            return self.fc(out[:, -1, :] if self.batch_first else out[-1])

    def randomize_batch_norm(model, seed=0):
        """Gives BatchNorm layers non-trivial statistics, as a trained model has."""
        generator = torch.Generator().manual_seed(seed)
        for module in model.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                with torch.no_grad():
                    module.running_mean.copy_(0.3 * torch.randn(module.num_features, generator=generator))
                    module.running_var.copy_(0.5 + torch.rand(module.num_features, generator=generator))
                    module.weight.copy_(0.6 + 0.8 * torch.rand(module.num_features, generator=generator))
                    module.bias.copy_(0.2 * torch.randn(module.num_features, generator=generator))
        return model

    def torch_output(model, inputs, batch_dim=0):
        model.eval()
        with torch.no_grad():
            return model(torch.from_numpy(np.ascontiguousarray(np.moveaxis(inputs, 0, batch_dim)))).numpy()


@unittest.skipIf(torch is None, "PyTorch is not installed")
class TorchFrontEndTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def assert_matches_torch(self, model, graph, batch_dim=0):
        inputs = support.inputs_for(graph, 3)
        np.testing.assert_allclose(
            run_graph(graph, inputs, np.float32), torch_output(model, inputs, batch_dim), rtol=1e-4, atol=1e-5
        )
        result = verify_against_torch(model, graph, batch_dim=batch_dim)
        self.assertLessEqual(result.max_abs_error, result.tolerance)

    def test_sequential_model_with_both_front_ends(self):
        model = randomize_batch_norm(TinyMobileNetV1())
        for front_end in (trace_hooks, trace_fx):
            graph = front_end(model, (3, 16, 16))
            self.assertEqual(
                [node.kind for node in graph.nodes],
                ["Conv2d", "BatchNorm2d", "ReLU6"] * 3 + ["AdaptiveAvgPool2d", "Flatten", "Linear"],
            )
            self.assertTrue(graph.is_chain())
            self.assert_matches_torch(model, graph)

    def test_hooks_leave_batch_norm_statistics_and_mode_untouched(self):
        model = randomize_batch_norm(TinyMobileNetV1())
        model.train()
        before = model[0][1].running_mean.clone()
        trace_hooks(model, (3, 16, 16))
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(model[0][1].running_mean, before))

    def test_simple_nn_of_this_repository(self):
        from nmcm_common.nn import SimpleNN

        model = SimpleNN()
        for front_end in (trace_hooks, trace_fx):  # fx: return_probs keeps its default
            graph = front_end(model, (1, 28, 28))
            self.assertEqual(
                [node.kind for node in graph.nodes],
                ["Conv2d", "ReLU", "MaxPool2d", "Conv2d", "ReLU", "MaxPool2d", "Flatten", "Linear"],
            )
            self.assert_matches_torch(model, graph)

    def test_residual_model_needs_the_fx_front_end(self):
        model = randomize_batch_norm(TinyMobileNetV2())
        graph = trace_fx(model, (3, 16, 16))
        kinds = [node.kind for node in graph.nodes]
        self.assertEqual(kinds.count("Add"), 2)
        self.assertEqual(kinds[-4:], ["AdaptiveAvgPool2d", "Flatten", "Dropout", "Linear"])
        self.assertFalse(graph.is_chain())
        self.assert_matches_torch(model, graph)
        # Hooks see neither the additions nor the functional pooling and flatten.
        with self.assertRaises((UnsupportedError, VerificationError)):
            hooked = trace_hooks(model, (3, 16, 16))
            verify_against_torch(model, hooked)

    def test_exported_residual_model_matches_torch(self):
        model = randomize_batch_norm(TinyMobileNetV2())
        graph = trace_fx(model, (3, 16, 16))
        inputs = support.inputs_for(graph, 16)
        expected = torch_output(model, inputs)
        options = ExportOptions(fold_batchnorm=True, fuse_activations=True, freeze_all=True)
        result = export_graph(graph, options, inputs)
        self.assertNotIn("BatchNorm2d", [node.kind for node in result.graph.nodes])
        decoded = to_graph(read_model(result.images.model, result.images.trainable))
        np.testing.assert_allclose(run_graph(decoded, inputs, np.float32), expected, rtol=1e-3, atol=1e-4)
        options.quantize = True
        quantized = export_graph(graph, options, inputs)
        simulated = run_quantized(quantized.graph, inputs)
        self.assertLess(np.abs(simulated - expected).max(), 0.1 * (expected.max() - expected.min()))

    def test_recurrent_classifiers(self):
        for kind in ("LSTM", "GRU"):
            for layers in (1, 2):
                for batch_first in (True, False):
                    for use_state in (False, True):
                        with self.subTest(kind=kind, layers=layers, batch_first=batch_first, use_state=use_state):
                            model = RecurrentClassifier(kind, layers, batch_first, use_state)
                            graph = trace_fx(model, (6, 4))
                            self.assertEqual([node.kind for node in graph.nodes], [kind, "Linear"])
                            self.assertEqual(graph.nodes[0].attrs["num_layers"], layers)
                            self.assertFalse(graph.nodes[0].attrs["return_sequences"])
                            self.assert_matches_torch(model, graph, batch_dim=0 if batch_first else 1)
                            result = export_graph(graph, ExportOptions(), support.inputs_for(graph, 4))
                            self.assertEqual([node.kind for node in result.graph.nodes], [kind] * layers + ["Linear"])

    def test_recurrent_weights_are_copied_unchanged(self):
        model = RecurrentClassifier("GRU")
        graph = trace_fx(model, (6, 4))
        for name in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"):
            np.testing.assert_array_equal(graph.nodes[0].params[name].data, getattr(model.rnn, name).detach().numpy())

    def test_requires_grad_becomes_the_trainable_flag(self):
        model = TinyMobileNetV1()
        for parameter in model[0].parameters():
            parameter.requires_grad = False
        graph = trace_fx(model, (3, 16, 16))
        self.assertFalse(graph.nodes[0].params["weight"].trainable)
        self.assertFalse(graph.nodes[1].params["weight"].trainable)
        self.assertTrue(graph.nodes[3].params["weight"].trainable)
        self.assertFalse(graph.nodes[1].params["running_mean"].trainable)

    def test_hook_front_end_rejects_recurrent_models(self):
        with self.assertRaisesRegex(UnsupportedError, "fx"):
            trace_hooks(RecurrentClassifier("LSTM"), (6, 4))


if __name__ == "__main__":
    unittest.main()
