"""The example "a model of your own" from end to end: every script trains, saves and exports its
model and writes its samples, and the device program runs what was written.

    python3 -m unittest discover -s examples/own_model/tests

The scripts need PyTorch; the device program is the one of the host build
(build/host-release/examples/own_model). Without either the tests skip themselves. The programs
with the models of the repository linked in are CTest tests (edgeist_own_model_*).
"""
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(EXAMPLE))
PROGRAM = os.path.join(os.environ.get("EDGEIST_HOST_BUILD", os.path.join(ROOT, "build", "host-release")), "examples", "own_model", "edgeist-own-model-vision")
HEADER = "<8s11I2fI"  # common.write_samples() and SamplesHeader of device/run_model.cpp

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

# name -> (inputs, outputs, task, loss, mode): what the header of its samples says
EXPECTED = {
    "vision": (144, 3, 0, 1, 2),  # classification, softmax cross entropy, last layer
    "timeseries": (72, 3, 0, 1, 1),  # classification, softmax cross entropy, all layers
    "regression": (4, 1, 1, 2, 1),  # regression, mean squared error, all layers
    "clustering": (2, 3, 0, 0, 1),  # classification, cross entropy on probabilities, all layers
}


@unittest.skipUnless(HAVE_TORCH, "the scripts of the example need PyTorch")
class OwnModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.mkdtemp(prefix="edgeist-own-model-")
        cls.said = {}
        for name in EXPECTED:
            done = subprocess.run([sys.executable, "-B", os.path.join(EXAMPLE, f"{name}.py"), "--out", os.path.join(cls.directory, name)],
                                  capture_output=True, text=True, check=False)
            cls.said[name] = (done.returncode, done.stdout + done.stderr)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.directory, ignore_errors=True)

    def test_every_script_writes_its_model_and_its_samples(self):
        for name, (inputs, outputs, task, loss, mode) in EXPECTED.items():
            with self.subTest(name):
                code, text = self.said[name]
                self.assertEqual(code, 0, text)
                self.assertIn("front end against PyTorch", text)  # the exported graph computes what PyTorch computes
                out = os.path.join(self.directory, name)
                for file in ("model.pth", "model.hex", "model_trainable.hex", "model.json", "samples.bin"):
                    self.assertGreater(os.path.getsize(os.path.join(out, file)), 0, file)
                with open(os.path.join(out, "samples.bin"), "rb") as handle:
                    data = handle.read()
                header = struct.unpack(HEADER, data[:64])
                self.assertEqual(header[0], b"EDGSAMP1")
                self.assertEqual((header[1], header[2], header[5], header[6], header[7]), (inputs, outputs, task, loss, mode))
                train, test = header[3], header[4]
                self.assertEqual(len(data), 64 + 4 * (train * (inputs + outputs) + test * (inputs + 2 * outputs)))

    @unittest.skipUnless(os.path.exists(PROGRAM), f"no device program at {PROGRAM} (cmake --build --preset host-release)")
    def test_the_device_program_runs_what_the_scripts_wrote(self):
        for name in EXPECTED:
            with self.subTest(name):
                done = subprocess.run([PROGRAM, os.path.join(self.directory, name), "--expect-improvement", "--restart"], capture_output=True, text=True,
                                      check=False)
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                first, _, second = done.stdout.partition("--- restart")
                self.assertIn("Weights: as built into the firmware, checkpoint generation 0", first)
                self.assertIn("Done: the device computes what the PC computed", first)
                self.assertIn("Checkpoint: generation 1 committed", first)
                # The second start, as after a reset: the retrained weights come from the checkpoint,
                # and they are not compared with what the PC computed with the weights of the firmware.
                self.assertIn("Weights: from a checkpoint, checkpoint generation 1", second)
                self.assertIn("not compared with the outputs of the PC", second)
                self.assertIn("Done: the device runs the weights of its checkpoint", second)
                self.assertIn("Checkpoint: generation 2 committed", second)

    def test_the_command_line_writes_what_a_script_writes(self):
        # A model of standard layers, saved with torch.save(model, path), goes through the command
        # line of the exporter as well (README.md, step 3).
        out = os.path.join(self.directory, "regression-cli")
        environment = dict(os.environ, PYTHONPATH=os.pathsep.join(os.path.join(ROOT, "nmcm", part) for part in ("common", "parser")))
        done = subprocess.run([sys.executable, "-B", "-m", "nmcm_parser", "--model", os.path.join(self.directory, "regression", "model.pth"),
                               "--input_size", "(4,)", "--hex_out_dir", out, "--no-headers"], capture_output=True, text=True, env=environment, check=False)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        for file in ("model.hex", "model_trainable.hex"):
            with open(os.path.join(out, file), "rb") as one, open(os.path.join(self.directory, "regression", file), "rb") as other:
                self.assertEqual(one.read(), other.read(), file)


if __name__ == "__main__":
    unittest.main()
