"""The exporter's reader on images that probe the rules of ``doc/file_format.md`` one at a time.

The images come from ``format_cases.py``; ``tools/validate_model.py`` and the
C++ reader are checked with the same images (``test_validate_model_tool.py``,
``tests/test_exporter_crosscheck.cpp``).
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import format_cases  # noqa: E402
from nmcm_common.ir import MODEL_INPUT  # noqa: E402
from nmcm_common.nmcf import FormatError, UnrepresentableError, read_model, to_graph  # noqa: E402


class FormatRulesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {case.name: case for case in format_cases.format_cases()}

    def decoded(self, name: str):
        case = self.cases[name]
        return read_model(case.model, case.trainable)

    def test_every_case(self):
        valid = 0
        for case in self.cases.values():
            with self.subTest(case=case.name):
                if case.valid:
                    read_model(case.model, case.trainable)
                    valid += 1
                else:
                    self.assertTrue(case.message)
                    with self.assertRaisesRegex(FormatError, case.message):
                        read_model(case.model, case.trainable)
        self.assertGreater(valid, 20)
        self.assertGreater(len(self.cases) - valid, 40)
        for layout in (2, 3):
            self.assertTrue(any(case.layout == layout and case.valid for case in self.cases.values()))
            self.assertTrue(any(case.layout == layout and not case.valid for case in self.cases.values()))

    def test_inputs_are_resolved_like_the_runtime_does_it(self):
        # written tables, omitted tables: the same chain
        for name in ("tables_written", "tables_omitted"):
            layers = self.decoded(name).layers
            self.assertEqual([layer.sources for layer in layers], [[MODEL_INPUT], [0]])
        self.assertEqual([layer.predecessors for layer in self.decoded("tables_written").layers], [[0], [0]])
        self.assertEqual([layer.predecessors for layer in self.decoded("tables_omitted").layers], [[], []])
        self.assertEqual(self.decoded("add").layers[2].sources, [0, 1])
        self.assertEqual(self.decoded("add_same_source_twice").layers[2].sources, [1, 1])
        self.assertEqual(self.decoded("mul_one_value_per_channel").layers[2].sources, [0, 1])
        # layout 2: stored entries are kept as they are, the inputs follow the rules of the reader
        first = self.decoded("l2_first_layer_entries_ignored").layers[0]
        self.assertEqual((first.predecessors, first.sources), ([7, 9], [MODEL_INPUT]))
        last = self.decoded("l2_first_of_two_entries_counts").layers[2]
        self.assertEqual((last.predecessors, last.sources), ([1, 0], [1]))

    def test_weight_scales_are_read_from_the_layer(self):
        for name, count in (("linear_one_scale", 1), ("linear_scale_per_row", 3), ("batchnorm_one_scale", 1)):
            layer = self.decoded(name).layers[0]
            self.assertEqual(layer.weight_scales.size, count)
            self.assertTrue((layer.weight_scales > 0).all())
        self.assertEqual(self.decoded("lstm_one_scale").layers[0].weight_scales.tolist(), [0.5])

    def test_valid_images_become_graphs_where_the_graph_can_hold_them(self):
        for name in (
            "tables_written",
            "tables_omitted",
            "add",
            "binary_fused_activation",
            "frozen_blocks",
            "lstm",
            "gru",
        ):
            graph = to_graph(self.decoded(name))
            self.assertEqual(len(graph.nodes), len(self.decoded(name).layers), name)
        self.assertEqual(to_graph(self.decoded("add")).nodes[2].inputs, [0, 1])
        self.assertEqual(to_graph(self.decoded("binary_fused_activation")).nodes[2].activation, "HardSwish")
        self.assertTrue(to_graph(self.decoded("tables_omitted")).is_chain())

    def test_graph_is_narrower_than_the_format(self):
        # Mul layers are represented.
        graph = to_graph(self.decoded("mul_same_size"))
        self.assertEqual([node.kind for node in graph.nodes], ["ReLU", "Tanh", "Mul"])
        self.assertEqual(graph.nodes[2].inputs, [0, 1])
        # Valid images the exporter's graph has no representation for are named, not misread.
        for name in ("linear_one_scale", "batchnorm_one_scale", "gru_one_scale"):  # scales on float weights
            with self.assertRaisesRegex(UnrepresentableError, "valid, but the exporter holds weight scales only"):
                to_graph(self.decoded(name))

    def test_int8_parameters_without_scales(self):
        # What the runtime's own test models do: int8 blocks, scales from the runtime configuration.
        linear = format_cases.layer(
            2, "Linear", 0, extra=bytes([3, 0xFD, 5, 7, 0xF9, 1, 2, 4]),
            dimensionInputX=3, dimensionOutputX=2, dataEncoding=5,
            weightsAmountFrozen=6, biasAmountFrozen=2, weightsFrozenOffset=54 + 2, biasFrozenOffset=54 + 2 + 6,
        )  # fmt: skip
        decoded = read_model(format_cases.image(2, [linear], 3, 2), b"")
        self.assertEqual(decoded.layers[0].weights().tolist(), [3, -3, 5, 7, -7, 1])
        self.assertEqual(decoded.layers[0].bias().tolist(), [2, 4])
        with self.assertRaisesRegex(UnrepresentableError, "int8 parameters only together with weight scales"):
            to_graph(decoded)


if __name__ == "__main__":
    unittest.main()
