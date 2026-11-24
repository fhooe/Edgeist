"""Command line tools without PyTorch: the parser on a graph file, the checker, config files, generated headers."""

import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import support  # noqa: E402
from nmcm_checker.__main__ import main as checker_main  # noqa: E402
from nmcm_common.ir import KIND_IDS, MODEL_INPUT, Graph, save_graph  # noqa: E402
from nmcm_common.nmcf import (  # noqa: E402
    FormatError,
    config_layout,
    kinds_in_layout,
    layer_header_fields,
    layout_config,
    model_header_fields,
    read_model,
    render_config_md,
    struct_size,
    verify_config,
)
from nmcm_common.utils import ConfigParser, Datatype, HexWriter, JSONWriter, Sizeof  # noqa: E402
from nmcm_parser.__main__ import main as parser_main  # noqa: E402
from nmcm_parser.__main__ import parse_floats, parse_shape  # noqa: E402

PARSER_DIR = os.path.join(support.NMCM_DIR, "parser")


def run(main, *arguments):
    """Runs a command line entry point in this process; returns (exit code, output)."""
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        code = main([str(argument) for argument in arguments])
    return code, stream.getvalue()


class ParserCliTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.mkdtemp(prefix="nmcm_cli_")
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)
        self.model = support.mobilenet_v1_like()
        self.graph_file = os.path.join(self.directory, "model.npz")
        save_graph(self.model, self.graph_file)
        self.out = os.path.join(self.directory, "out")

    def path(self, name):
        return os.path.join(self.out, name)

    def test_default_export_writes_all_outputs(self):
        code, text = run(
            parser_main, "--graph", self.graph_file, "--hex_out_dir", self.out, "--header_out_dir", self.out
        )
        self.assertEqual(code, 0, text)
        for name in (
            "model.hex",
            "model_trainable.hex",
            "model.json",
            "model_types.h",
            "model_structs.h",
            "model_enums.h",
        ):
            self.assertTrue(os.path.isfile(self.path(name)), name)
        self.assertIn("wrote layout 3 (version 03.00.00)", text)
        self.assertIn("written images decoded", text)
        with open(self.path("model.hex"), "rb") as handle:
            model = handle.read()
        with open(self.path("model_trainable.hex"), "rb") as handle:
            decoded = read_model(model, handle.read())
        self.assertEqual([layer.kind for layer in decoded.layers], [node.kind for node in self.model.nodes])
        with open(self.path("model.json")) as handle:
            objects = json.load(handle)
        self.assertEqual(len(objects), 1 + len(self.model.nodes))
        self.assertEqual(objects[0]["version"], "03.00.00")

    def test_checker_accepts_the_parser_output_and_reproduces_its_json(self):
        run(parser_main, "--graph", self.graph_file, "--hex_out_dir", self.out, "--no-headers")
        self.assertFalse(os.path.exists(self.path("model_types.h")))
        checked = os.path.join(self.directory, "checked.json")
        code, text = run(checker_main, "--model", self.path("model.hex"), "--json", checked)
        self.assertEqual(code, 0, text)
        self.assertIn("layout 3", text)
        self.assertIn("consistent model with output shape (5,)", text)
        self.assertTrue(text.rstrip().endswith("OK"))
        with open(checked) as first, open(self.path("model.json")) as second:
            self.assertEqual(json.load(first), json.load(second))
        # the old option name and an explicit trainable image
        code, _ = run(checker_main, "--name", self.path("model.hex"), "--trainable", self.path("model_trainable.hex"))
        self.assertEqual(code, 0)

    def test_passes_and_quantisation_from_the_command_line(self):
        pixels = os.path.join(self.directory, "pixels.npy")
        np.save(pixels, support.make_rng(3).integers(0, 256, size=(12, 3, 16, 16)))
        code, text = run(
            parser_main, "--graph", self.graph_file, "--hex_out_dir", self.out, "--no-headers", "--no-json_data",
            "--fold_batchnorm", "--fuse_activations", "--freeze_all", "--quantize", "--calibration_data", pixels,
            "--inference_u8", "--u8_std", "0.25,0.2,0.3", "--conv_weight_scales", "per-layer",
            "--quantization_tolerance", "0.05",
        )  # fmt: skip
        self.assertEqual(code, 0, text)
        for expected in (
            "fold BatchNorm",
            "fuse activations",
            "input normalisation fold",
            "inference_u8",
            "freeze_all",
        ):
            self.assertIn(expected, text)
        with open(self.path("model.json")) as handle:
            objects = json.load(handle)
        self.assertEqual(objects[0]["inputZeroPoint"], -128)
        self.assertAlmostEqual(objects[0]["inputScale"], 1 / 255, places=8)
        self.assertEqual([entry["name"] for entry in objects[1:6]], ["Conv2d"] * 5)
        self.assertEqual([entry["activation"] for entry in objects[1:6]], [2] * 5)
        self.assertEqual([entry["weightScaleCount"] for entry in objects[1:6]], [1] * 5)
        self.assertEqual(objects[1]["dataEncoding"], 5)
        self.assertNotIn("weightsTrainable", objects[1])  # --no-json_data
        code, text = run(checker_main, "--model", self.path("model.hex"))
        self.assertEqual(code, 0, text)
        self.assertIn("input zero point -128", text)

    def test_layout_2_and_config_files(self):
        base = ("--graph", self.graph_file, "--hex_out_dir", self.out, "--no-headers")
        code, text = run(parser_main, *base, "--layout", 2)
        self.assertEqual(code, 0, text)
        self.assertIn("wrote layout 2 (version 02.00.00)", text)
        code, text = run(parser_main, *base, "--config", os.path.join(PARSER_DIR, "config_layout2.md"))
        self.assertEqual(code, 0, text)
        self.assertIn("wrote layout 2 (version 02.00.00)", text)
        code, text = run(parser_main, *base, "--config", os.path.join(support.TESTS_DIR, "previous_config.md"))
        self.assertIn("wrote layout 2 (version 01.00.00)", text)
        code, text = run(
            parser_main, *base, "--config", os.path.join(PARSER_DIR, "config.md"), "--format_version", "03.01.00"
        )
        self.assertIn("wrote layout 3 (version 03.01.00)", text)
        code, text = run(
            checker_main, "--model", self.path("model.hex"), "--config", os.path.join(PARSER_DIR, "config.md")
        )
        self.assertEqual(code, 0, text)
        code, text = run(
            checker_main, "--model", self.path("model.hex"), "--config", os.path.join(PARSER_DIR, "config_layout2.md")
        )
        self.assertEqual(code, 1)
        self.assertIn("describes layout 2, the model is layout 3", text)

    def test_contradictions_and_errors_have_a_message_and_an_exit_code(self):
        base = ("--graph", self.graph_file, "--hex_out_dir", self.out, "--no-headers")
        code, text = run(parser_main, *base, "--layout", 3, "--config", os.path.join(PARSER_DIR, "config_layout2.md"))
        self.assertEqual(code, 1)
        self.assertIn("contradicts", text)
        with open(os.path.join(PARSER_DIR, "config.md")) as handle:
            changed = handle.read().replace("groups: uint16_t", "groups: uint8_t")
        tampered = os.path.join(self.directory, "tampered.md")
        with open(tampered, "w") as handle:
            handle.write(changed)
        code, text = run(parser_main, *base, "--config", tampered)
        self.assertEqual(code, 1)
        self.assertIn("section 'Conv2d'", text)
        self.assertIn("groups", text)
        code, text = run(parser_main, *base, "--quantize")
        self.assertEqual(code, 1)
        self.assertIn("[ERROR]", text)
        self.assertIn("calibration", text)
        code, text = run(parser_main, *base, "--layout", 2, "--fuse_activations")
        self.assertEqual(code, 1)
        code, text = run(parser_main, "--hex_out_dir", self.out)
        self.assertEqual(code, 2)
        code, text = run(parser_main, "--graph", os.path.join(self.directory, "missing.npz"), "--hex_out_dir", self.out)
        self.assertEqual(code, 1)
        self.assertFalse(os.path.exists(self.path("model.hex")))  # nothing was written by the failed runs

    def test_reading_a_pytorch_model_without_pytorch_says_so(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            code, text = run(parser_main, "--model", "model.pth", "--hex_out_dir", self.out)
            self.assertEqual(code, 1)
            self.assertIn("needs pytorch", text)
            self.assertIn("--graph", text)
        else:
            self.skipTest("PyTorch is installed")

    def test_module_entry_point(self):
        environment = dict(os.environ)
        paths = [os.path.join(support.NMCM_DIR, name) for name in ("common", "parser", "checker")]
        environment["PYTHONPATH"] = os.pathsep.join(paths + [environment.get("PYTHONPATH", "")])
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        command = [
            sys.executable,
            "-m",
            "nmcm_parser",
            "--graph",
            self.graph_file,
            "--hex_out_dir",
            self.out,
            "--no-headers",
        ]
        done = subprocess.run(command, env=environment, capture_output=True, text=True, check=False)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        command = [sys.executable, "-m", "nmcm_checker", "--model", self.path("model.hex")]
        done = subprocess.run(command, env=environment, capture_output=True, text=True, check=False)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn("OK", done.stdout)

    def test_model_the_format_cannot_express_is_refused_with_the_reason(self):
        # A skip connection that starts at the model input: only layer 0 can read the input.
        graph = Graph((4,))
        graph.add(MODEL_INPUT, graph.linear(MODEL_INPUT, support.weights(support.make_rng(1), 4, 4)))
        residual = os.path.join(self.directory, "residual.npz")
        save_graph(graph, residual)
        code, text = run(parser_main, "--graph", residual, "--hex_out_dir", self.out)
        self.assertEqual(code, 1)
        self.assertIn("[ERROR] layer 1 (Add) reads the model input, but in the model format only layer 0 can", text)
        self.assertFalse(os.path.exists(self.path("model.hex")))

    def test_checker_accepts_valid_images_the_exporter_does_not_write(self):
        import format_cases

        cases = {case.name: case for case in format_cases.format_cases()}
        os.makedirs(self.out, exist_ok=True)
        for name, reason in (("batchnorm_one_scale", "weight scales only for"),):
            with open(self.path("model.hex"), "wb") as handle:
                handle.write(cases[name].model)
            with open(self.path("model_trainable.hex"), "wb") as handle:
                handle.write(cases[name].trainable)
            code, text = run(checker_main, "--model", self.path("model.hex"))
            self.assertEqual(code, 0, text)
            self.assertIn("the files are a valid model; the graph check was skipped", text)
            self.assertIn(reason, text)
            self.assertTrue(text.rstrip().endswith("OK"))
        # ... and still rejects what breaks a rule of the format
        with open(self.path("model.hex"), "wb") as handle:
            handle.write(cases["binary_first_layer"].model)
        code, text = run(checker_main, "--model", self.path("model.hex"))
        self.assertEqual(code, 1)
        self.assertIn("[ERROR] layer 0 (Add): the first layer reads the model input", text)

    def test_checker_rejects_a_damaged_file(self):
        run(parser_main, "--graph", self.graph_file, "--hex_out_dir", self.out, "--no-headers", "--no-json")
        with open(self.path("model.hex"), "rb") as handle:
            data = bytearray(handle.read())
        data[3] ^= 0x01
        with open(self.path("model.hex"), "wb") as handle:
            handle.write(data)
        code, text = run(checker_main, "--model", self.path("model.hex"))
        self.assertEqual(code, 1)
        self.assertIn("[ERROR]", text)
        self.assertIn("magic", text)
        code, text = run(checker_main, "--model", self.path("nothing.hex"))
        self.assertEqual(code, 1)


class ConfigFileTest(unittest.TestCase):
    def test_shipped_config_files_are_the_rendered_tables(self):
        for name, layout in (("config.md", 3), ("config_layout2.md", 2)):
            with open(os.path.join(PARSER_DIR, name)) as handle:
                self.assertEqual(
                    handle.read(), render_config_md(layout), f"{name}: regenerate it with render_config_md"
                )
            config = ConfigParser(os.path.join(PARSER_DIR, name)).ReadConfigfile()
            self.assertEqual(config_layout(config)[0], layout)
            self.assertEqual(config, layout_config(layout))
            verify_config(config, layout)

    def test_layout_2_is_the_layout_of_the_previous_exporter(self):
        previous = ConfigParser(os.path.join(support.TESTS_DIR, "previous_config.md")).ReadConfigfile()
        self.assertEqual(config_layout(previous), (2, "01.00.00"))
        verify_config(previous, 2)
        # it described the eleven layers of that time: ids 1 to 11
        self.assertEqual(
            sorted(set(previous) - {"Config-Info", "Offset_Table", "Header"}), sorted(kinds_in_layout(2)[:11])
        )
        with self.assertRaisesRegex(FormatError, "layout 3 needs"):
            verify_config(previous, 3)

    def test_deviations_are_named(self):
        config = layout_config(3)
        del config["Linear"]["activation"]
        with self.assertRaisesRegex(FormatError, "section 'Linear', field 8"):
            verify_config(config, 3)
        config = layout_config(2)
        config["Pooling3d"] = {}
        with self.assertRaisesRegex(FormatError, "Pooling3d"):
            verify_config(config, 2)
        with self.assertRaisesRegex(FormatError, "version"):
            config_layout({"Config-Info": {}})


class GeneratedHeaderTest(unittest.TestCase):
    """The generated C++ headers still describe what is written: they compile and the offsets agree."""

    def setUp(self):
        self.compiler = os.environ.get("NMCM_TEST_CXX") or shutil.which("c++") or shutil.which("g++")
        if not self.compiler:
            self.skipTest("no C++ compiler found")
        self.directory = tempfile.mkdtemp(prefix="nmcm_headers_")
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)

    def test_headers_compile_and_match_the_layout_tables(self):
        from nmcm_common.utils import HeaderWriter

        for layout in (2, 3):
            folder = os.path.join(self.directory, f"layout{layout}")
            os.makedirs(folder)
            writer = HeaderWriter(
                os.path.join(folder, "model_types.h"),
                os.path.join(folder, "model_structs.h"),
                os.path.join(folder, "model_enums.h"),
            )
            writer.write(layout_config(layout, layer_count=7))
            lines = ["#include <cstddef>", '#include "model_structs.h"', '#include "model_enums.h"']
            header_size = struct_size(model_header_fields(layout))
            lines.append(f"static_assert(sizeof(Nmcm::Header::NeuralNetwork) == {header_size + 7 * 4});")
            lines.append(f"static_assert(offsetof(Nmcm::Header::NeuralNetwork, layerOffsetTable) == {header_size});")
            for kind in kinds_in_layout(layout):
                fields = layer_header_fields(kind, layout)
                # the predecessor table (a pointer member) starts directly behind the fixed header
                lines.append(
                    f"static_assert(offsetof(Nmcm::{kind}::NeuralNetwork, predecessors) == {struct_size(fields)});"
                )
                position = 0
                for item in fields:
                    lines.append(f"static_assert(offsetof(Nmcm::{kind}::NeuralNetwork, {item.name}) == {position});")
                    position += item.size
                lines.append(f"static_assert(static_cast<int>(Nmcm::LayerId::{kind}) == {KIND_IDS[kind]});")
            lines.append("static_assert(static_cast<int>(Nmcm::DataEncodingId::Int8) == 5);")
            if layout == 3:
                lines.append("static_assert(static_cast<int>(Nmcm::ActivationKind::HardSwish) == 6);")
            lines.append("int main() { return 0; }")
            source = os.path.join(folder, "check.cpp")
            with open(source, "w") as handle:
                handle.write("\n".join(lines) + "\n")
            done = subprocess.run(
                [self.compiler, "-std=c++20", "-fsyntax-only", "-Wno-invalid-offsetof", "-I", folder, source],
                capture_output=True, text=True, check=False,
            )  # fmt: skip
            self.assertEqual(done.returncode, 0, done.stderr)


class UtilsTest(unittest.TestCase):
    def test_parse_helpers(self):
        self.assertEqual(parse_shape("(1,28,28)"), (1, 28, 28))
        self.assertEqual(parse_shape(" (6, 4) "), (6, 4))
        self.assertEqual(parse_shape("(10,)"), (10,))
        with self.assertRaises(ValueError):
            parse_shape("1,28,28")
        self.assertEqual(parse_floats("0.5, 0.25,1"), (0.5, 0.25, 1.0))

    def test_datatype_without_pytorch(self):
        self.assertEqual(Datatype("float32").get_number(), 0)
        self.assertEqual(Datatype("torch.float16").get_number(), 1)  # the text of a torch dtype
        self.assertEqual(Datatype(np.dtype("int8")).get_number(), 5)
        self.assertEqual(Datatype.get_str(5), "int8_t")
        self.assertEqual(Datatype.get_all_datatypes(), [0, 1, 2, 3, 4, 5])
        with self.assertRaises(ValueError):
            Datatype("complex64")

    def test_sizeof(self):
        self.assertEqual(
            [Sizeof(t) for t in ("uint8_t", "uint16_t", "int16_t", "uint32_t", "float32_t")], [1, 2, 2, 4, 4]
        )
        with self.assertRaises(TypeError):
            Sizeof("double")

    def test_file_writers_check_their_extension(self):
        with self.assertRaises(ValueError):
            HexWriter("model.bin")
        with self.assertRaises(ValueError):
            JSONWriter("model.txt")
        self.assertEqual(HexWriter("some/dir/net.hex").filename_trainable, "some/dir/net_trainable.hex")

    def test_common_package_does_not_import_pytorch(self):
        code = (
            "import sys; import nmcm_common, nmcm_common.ir, nmcm_common.executor, nmcm_common.passes, "
            "nmcm_common.nmcf, nmcm_common.export, nmcm_common.utils, nmcm_common.frontends, "
            "nmcm_common.frontends.torch_fx, nmcm_common.frontends.torch_hooks, nmcm_common.frontends.torch_verify; "
            "sys.exit(1 if 'torch' in sys.modules else 0)"
        )
        environment = dict(os.environ)
        environment["PYTHONPATH"] = os.path.join(support.NMCM_DIR, "common")
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        done = subprocess.run(
            [sys.executable, "-c", code], env=environment, capture_output=True, text=True, check=False
        )
        self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()
