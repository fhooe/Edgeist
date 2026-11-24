"""Exporter-written models read by ``tools/validate_model.py``, the second reader of the model format.

``tools/validate_model.py --dump`` prints one line per layer with what it
read from the header. This test exports models that together use every header
type and every layer id the exporter writes, in both layouts, and compares
each dump line with what was written. The expected line is put together from
the graph (kinds, shapes, edges, parameters, scales; ``written.py``), not from
the exporter's own reader, so the comparison covers the exporter's writer and
layout tables.

The second part runs the tool on the images of ``format_cases.py``: it has to
accept and reject exactly what the exporter's reader accepts and rejects.
"""

import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import format_cases  # noqa: E402
import numpy as np  # noqa: E402
import support  # noqa: E402
import written  # noqa: E402
from nmcm_common.export import ExportOptions, export_graph  # noqa: E402
from nmcm_common.ir import KIND_IDS, MODEL_INPUT, Graph  # noqa: E402
from nmcm_common.nmcf import FormatError, read_model  # noqa: E402
from nmcm_common.passes import U8Input  # noqa: E402

TOOL = os.path.join(support.REPO_DIR, "tools", "validate_model.py")


def run_tool(model: bytes, trainable: bytes) -> subprocess.CompletedProcess:
    with tempfile.TemporaryDirectory() as directory:
        paths = [os.path.join(directory, name) for name in ("model.bin", "trainable.bin")]
        for path, data in zip(paths, (model, trainable)):
            with open(path, "wb") as handle:
                handle.write(data)
        command = [sys.executable, "-B", TOOL, "--model", paths[0], "--trainable", paths[1], "--dump"]
        return subprocess.run(command, capture_output=True, text=True, timeout=120)


def expected_dump(graph: Graph, layout: int, options: ExportOptions) -> list[str]:
    """The ``--dump`` output of the tool for ``graph`` as the exporter writes it with ``options``."""
    records = written.layer_records(graph, layout, options.param_encoding, options.frozen_placement)
    return [written.model_dump_line(graph, layout)] + [record.dump_line() for record in records]


def chain_models() -> list[tuple[str, Graph, ExportOptions, object]]:
    """Models both layouts can hold: ``(name, graph, options, calibration inputs)``."""
    rng = support.make_rng(800)
    models = [
        ("mlp", support.mlp(), ExportOptions(), None),
        ("cnn", support.small_cnn(), ExportOptions(), None),
        ("mobilenet_v1", support.mobilenet_v1_like(activation="ReLU", eps=1.0e-3), ExportOptions(), None),
        ("cnn_float16", support.small_cnn(), ExportOptions(param_encoding="float16"), None),
    ]
    vector = Graph((6,))
    index = vector.linear(MODEL_INPUT, support.weights(rng, 7, 6))  # no bias: a zero bias is written
    index = vector.batch_norm(index, *support.batch_norm_params(rng, 7))
    for kind in ("ReLU6", "Sigmoid", "Tanh", "HardSigmoid", "HardSwish"):
        index = vector.activation(kind, index)
    vector.softmax(vector.linear(vector.dropout(index, 0.25), support.weights(rng, 3, 7), support.bias(rng, 3)))
    models.append(("batchnorm1d_activations", vector, ExportOptions(), None))

    sequence = Graph((3, 10))
    index = sequence.flatten(sequence.adaptive_avg_pool1d(MODEL_INPUT, 4))
    sequence.linear(index, support.weights(rng, 2, 12), support.bias(rng, 2))
    models.append(("adaptive_avg_pool1d", sequence, ExportOptions(), None))

    nonsquare = Graph((4, 9, 7))
    index = nonsquare.conv2d(
        MODEL_INPUT, support.weights(rng, 6, 2, 3, 2), support.bias(rng, 6),
        stride=(2, 1), padding=(1, 0), dilation=(1, 2), groups=2,
    )  # fmt: skip
    index = nonsquare.adaptive_avg_pool2d(nonsquare.max_pool2d(index, 2, 1), (2, 3))
    nonsquare.linear(nonsquare.flatten(index), support.weights(rng, 4, 36), support.bias(rng, 4))
    models.append(("nonsquare", nonsquare, ExportOptions(), None))

    # Frozen blocks in the layers: the first Conv2d and BatchNorm2d entirely, of a later BatchNorm2d and of
    # the Linear layer only the bias block. (The convolutions have no bias; their zero bias is frozen, too.)
    frozen = support.mobilenet_v1_like(activation="ReLU")
    for node in frozen.nodes[:2]:
        for param in node.params.values():
            param.trainable = False
    frozen.nodes[4].params["bias"].trainable = False
    frozen.nodes[18].params["bias"].trainable = False
    models.append(("frozen_blocks", frozen, ExportOptions(frozen_placement="model"), None))
    return models


def layout3_models() -> list[tuple[str, Graph, ExportOptions, object]]:
    rng = support.make_rng(801)
    fused = ExportOptions(fold_batchnorm=True, fuse_activations=True)
    models = [
        ("mobilenet_v2", support.mobilenet_v2_like(), ExportOptions(), None),
        ("mobilenet_v2_fused", support.mobilenet_v2_like(), fused, None),
        ("mobilenet_v1_fused", support.mobilenet_v1_like(), fused, None),
        ("mobilenet_v3_fused", support.mobilenet_v3_like(), fused, None),
        ("lstm", support.recurrent_classifier("LSTM"), ExportOptions(), None),
        ("gru_stacked", support.recurrent_classifier("GRU", layers=2, dropout=0.1), ExportOptions(), None),
    ]
    # An activation behind an Add is fused into the Add; every activation kind in a Linear.
    residual = Graph((6,))
    stem = residual.linear(MODEL_INPUT, support.weights(rng, 6, 6), support.bias(rng, 6))
    index = stem
    for kind in ("ReLU", "ReLU6", "Sigmoid", "Tanh", "HardSigmoid"):
        index = residual.activation(kind, residual.linear(index, support.weights(rng, 6, 6), support.bias(rng, 6)))
    index = residual.activation("ReLU", residual.add(stem, index))
    residual.linear(index, support.weights(rng, 2, 6), support.bias(rng, 2))
    models.append(("fused_add", residual, ExportOptions(fuse_activations=True), None))

    wide = Graph((3, 4, 4))
    index = wide.conv2d(MODEL_INPUT, support.weights(rng, 300, 3, 1, 1), support.bias(rng, 300))
    index = wide.conv2d(index, support.weights(rng, 300, 1, 3, 3), support.bias(rng, 300), padding=1, groups=300)
    wide.linear(wide.flatten(wide.adaptive_avg_pool2d(index, 1)), support.weights(rng, 3, 300))
    models.append(("groups_300", wide, ExportOptions(), None))

    deep = Graph((3,))
    index = MODEL_INPUT
    for _ in range(300):
        index = deep.activation("ReLU", index)
    models.append(("layers_300", deep, ExportOptions(), None))

    for mode in ("per-channel", "per-layer"):
        options = ExportOptions(
            fold_batchnorm=True, fuse_activations=True, freeze_all=True, quantize=True, conv_weight_scales=mode
        )
        graph = support.mobilenet_v2_like()
        models.append((f"int8_{mode}", graph, options, support.inputs_for(graph, 8)))
    # int8 with frozen blocks in the layers: weight scales lie behind them
    options = ExportOptions(fuse_activations=True, freeze_all=True, quantize=True, frozen_placement="model")
    models.append(("int8_frozen_blocks", support.small_cnn(), options, support.inputs_for(support.small_cnn(), 8)))
    # inference_u8: the model header carries the input scale (pixel units) and the zero point -128
    options = ExportOptions(freeze_all=True, quantize=True, u8_input=U8Input())
    pixels = support.make_rng(802).integers(0, 256, (8, 1, 12, 12)).astype(np.float32)
    models.append(("inference_u8", support.small_cnn(), options, pixels))
    return models


@unittest.skipUnless(os.path.isfile(TOOL), "tools/validate_model.py is not part of this checkout")
class DumpTest(unittest.TestCase):
    def check(self, name, graph, options, calibration, layout, seen):
        options.layout = layout
        result = export_graph(graph, options, calibration)
        run = run_tool(result.images.model, result.images.trainable)
        self.assertEqual(run.returncode, 0, f"{name}: {run.stdout}{run.stderr}")
        lines = run.stdout.splitlines()
        expected = expected_dump(result.graph, layout, options)
        self.assertIn(
            f"layout={layout} layers={len(result.graph.nodes)} model_bytes={len(result.images.model)}", lines[0]
        )
        self.assertIn(f"trainable_bytes={len(result.images.trainable)}", lines[0])
        self.assertEqual(lines[1 : 1 + len(expected)], expected, name)
        self.assertEqual(lines[1 + len(expected) :], ["Python validation passed"])
        for node in result.graph.nodes:
            seen.setdefault(layout, set()).add(node.kind)
        return result

    def test_every_header_type_in_both_layouts(self):
        seen: dict[int, set[str]] = {}
        for name, graph, options, calibration in chain_models():
            for layout in (2, 3):
                with self.subTest(model=name, layout=layout):
                    self.check(name, graph, options, calibration, layout, seen)
        for name, graph, options, calibration in layout3_models():
            with self.subTest(model=name, layout=3):
                self.check(name, graph, options, calibration, 3, seen)
        # every layer id of the format, Mul included, and with it every header type
        writable = set(KIND_IDS)
        self.assertEqual(seen[3], writable)
        self.assertEqual(seen[2], writable - {"Add", "Mul", "LSTM", "GRU"})

    def test_expectation_reflects_the_features(self):
        # The expected lines are not trivially equal: spot checks of what they contain.
        result = export_graph(support.mobilenet_v2_like(), ExportOptions(fold_batchnorm=True, fuse_activations=True))
        lines = expected_dump(result.graph, 3, ExportOptions())
        adds = [line for line in lines if " id=17 " in line]
        self.assertEqual(len(adds), 2)
        self.assertRegex(
            adds[0], r"header=28 preds=\d+,\d+ in=(\d+) out=\1 in2=\1 act=0 groups=1 params=- quant=0,0,0$"
        )
        self.assertTrue(any(" id=3 " in line and " act=2 " in line and " groups=18 " in line for line in lines), lines)
        graph = support.small_cnn()
        options = ExportOptions(freeze_all=True, quantize=True, u8_input=U8Input())
        pixels = support.make_rng(802).integers(0, 256, (8, 1, 12, 12)).astype(np.float32)
        lines = expected_dump(export_graph(graph, options, pixels).graph, 3, options)
        self.assertEqual(lines[0], "model: in=144 out=5 input_quant=0.00392156886,-128")  # 1 / 255 per pixel step
        self.assertRegex(lines[1], r"^layer 0: id=3 header=91 preds=input .* params=5,0,0,36,0,4 quant=0\.\d+,-?\d+,4$")
        lines = expected_dump(chain_models()[-1][1], 2, ExportOptions(frozen_placement="model"))
        self.assertIn(" id=3 header=75 preds=input in=768 out=512 in2=0 act=0 groups=1 params=0,0,216,0,8,0 ", lines[1])
        self.assertIn(" id=11 header=58 preds=3 in=512 out=512 in2=0 act=0 groups=1 params=0,0,0,16,16,0 ", lines[5])
        self.assertIn(" id=3 header=75 preds=2 in=512 out=512 in2=0 act=0 groups=8 params=0,0,0,72,8,0 ", lines[4])
        lines = expected_dump(support.recurrent_classifier("GRU"), 3, ExportOptions())
        self.assertRegex(lines[1], r"^layer 0: id=20 header=72 preds=input in=24 out=5 .* rnn=4,5,6,0$")


@unittest.skipUnless(os.path.isfile(TOOL), "tools/validate_model.py is not part of this checkout")
class VerdictTest(unittest.TestCase):
    def test_tool_and_exporter_reader_agree_on_every_format_case(self):
        for case in format_cases.format_cases():
            with self.subTest(case=case.name):
                run = run_tool(case.model, case.trainable)
                try:
                    read_model(case.model, case.trainable)
                    accepted = True
                except FormatError:
                    accepted = False
                self.assertEqual(accepted, case.valid)
                self.assertEqual(run.returncode == 0, case.valid, run.stdout + run.stderr)
                self.assertEqual("ERROR:" in run.stderr, not case.valid, run.stdout + run.stderr)

    def test_inputs_are_resolved_like_the_exporter_reader_does_it(self):
        cases = {case.name: case for case in format_cases.format_cases()}
        for name in (
            "tables_omitted",
            "add_same_source_twice",
            "l2_first_layer_entries_ignored",
            "l2_first_of_two_entries_counts",
        ):
            case = cases[name]
            lines = run_tool(case.model, case.trainable).stdout.splitlines()[2:-1]
            decoded = read_model(case.model, case.trainable)
            self.assertEqual(len(lines), len(decoded.layers))
            for line, layer in zip(lines, decoded.layers):
                sources = ",".join("input" if source == MODEL_INPUT else str(source) for source in layer.sources)
                self.assertIn(f" preds={sources} in=", line, name)


if __name__ == "__main__":
    unittest.main()
