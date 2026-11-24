"""capture_log.py against a pseudo-terminal that plays the board: other output around the log,
CR LF line ends, data arriving in pieces, a run whose beginning is missing, silence and other
firmware on the port, an interrupted capture, and the search for the port."""

import contextlib
import io
import os
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402
import support  # noqa: E402
from train_compare import device_log  # noqa: E402

sys.path.insert(0, support.EXAMPLE_DIR)
import capture_log  # noqa: E402

try:
    import pty
    import termios  # noqa: F401
except ImportError:  # Windows
    pty = None


def board_log():
    identity = {"model": "11111111", "trainable": "22222222", "dataset": "33333333", "recipe": "44444444"}
    outputs = np.array([[0.5, -1.0, 2.0], [1.5, 0.25, -3.0]], dtype=np.float32)
    evaluations = {"before": (outputs, [2, 1], 1.25), "after": (outputs + 1, [2, 1], 0.5)}
    parameters = {1: ("Linear", np.arange(40, dtype=np.float32), np.zeros(2, dtype=np.float32))}
    return support.make_log(identity, [2.0, 1.0, 0.5], evaluations, parameters)


@unittest.skipIf(pty is None, "no pseudo-terminals on this platform")
class CaptureTest(unittest.TestCase):
    def setUp(self):
        self.master, self.slave = pty.openpty()
        self.addCleanup(os.close, self.master)
        self.addCleanup(os.close, self.slave)
        self.port = os.ttyname(self.slave)
        self.directory = tempfile.TemporaryDirectory(prefix="train_compare_test_")
        self.addCleanup(self.directory.cleanup)
        self.out = os.path.join(self.directory.name, "board.log")

    def play(self, data, piece=37, delay=0.2):
        """Sends ``data`` to the port in small pieces, like a UART delivers it, after a short delay."""

        def send():
            time.sleep(delay)
            for start in range(0, len(data), piece):
                os.write(self.master, data[start : start + piece])
                time.sleep(0.001)

        thread = threading.Thread(target=send, daemon=True)
        thread.start()
        self.addCleanup(thread.join)

    def run_capture(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = capture_log.main(["--port", self.port, "--out", self.out] + list(arguments))
        return status, out.getvalue(), err.getvalue()

    def test_a_run_is_captured_and_parsed(self):
        log = board_log()
        stream = "\r\nEdgeist 2.0.0 on NUCLEO-H563ZI, train_compare, training enabled, core clock 250000000 Hz\r\n"
        stream += log.replace("\n", "\r\n") + "train_compare: 1 of 2 correct before training\r\nEdgeist: done\r\n"
        self.play(stream.encode())
        status, out, err = self.run_capture("--timeout", "20")
        self.assertEqual((status, err), (0, ""))
        self.assertIn(f"A complete run was captured in {self.out} ({len(stream.splitlines()) - 2} lines)", out)
        self.assertIn(f"Capturing {self.port} at 115200 baud into {self.out}", out)
        self.assertIn("Press the black RESET button of the board now", out)
        self.assertIn("Edgeist 2.0.0 on NUCLEO-H563ZI", out)
        self.assertIn("@tc eval phase=after", out)
        self.assertRegex(out, r"\.\.\. \d+ lines \(out, p, step\)")
        self.assertNotIn("@tc p ", out)
        with open(self.out, "rb") as handle:
            captured = handle.read()
        self.assertNotIn(b"\r", captured)
        self.assertTrue(captured.endswith(log.splitlines()[-1].encode() + b"\n"))  # stopped at the end line
        parsed = device_log.parse_log(captured.decode("latin-1"))
        np.testing.assert_array_equal(parsed.step_loss, np.array([2.0, 1.0, 0.5], dtype=np.float32))
        np.testing.assert_array_equal(parsed.parameters[1].weight_values, np.arange(40, dtype=np.float32))

    def test_the_capture_waits_for_a_run_from_its_beginning(self):
        log = board_log()
        tail = "\n".join(log.splitlines()[5:]) + "\n"  # the capture started in the middle of a run
        self.play((tail + "Edgeist: done\n" + log).encode())
        status, out, _ = self.run_capture("--timeout", "20")
        self.assertEqual(status, 0)
        self.assertIn("beginning was not captured", out)
        with open(self.out, "rb") as handle:
            captured = handle.read().decode("latin-1")
        self.assertEqual(captured.count("@tc end"), 2)
        self.assertEqual(device_log.parse_log(captured).lines, len(log.splitlines()))

    def test_silence_and_missing_ports(self):
        self.play(b"Edgeist 2.0.0 on NUCLEO-H563ZI\r\n@tc begin format=1 training=enabled\r\n", delay=0.0)
        status, out, err = self.run_capture("--timeout", "0.6", "--quiet")
        self.assertEqual(status, 1)
        self.assertIn("no complete run within 0.6 s", err)
        self.assertIn("the run began but did not end", err)
        self.assertIn(f"What arrived is in {self.out}", err)
        self.assertNotIn("@tc begin", out)
        with open(self.out, "rb") as handle:
            self.assertIn(b"@tc begin format=1", handle.read())  # what arrived is kept
        status, _, err = self.run_capture("--port", os.path.join(self.directory.name, "no_such_port"))
        self.assertEqual(status, 1)
        self.assertIn("cannot open", err)
        status, _, err = self.run_capture("--baud", "12345")
        self.assertEqual(status, 1)
        self.assertIn("12345 baud", err)

    def test_the_reason_for_an_incomplete_capture_is_named(self):
        # Nothing at all: the wrong port, or the board was not reset.
        status, _, err = self.run_capture("--timeout", "0.3", "--quiet")
        self.assertEqual(status, 1)
        self.assertIn(f"nothing was received from {self.port}", err)
        self.assertIn("black RESET button", err)
        # Text, but not the log: another firmware, or another speed.
        self.play(b"Edgeist 2.0.0 on NUCLEO-H563ZI, node 0 of 1\r\nEdgeist: done\r\n", delay=0.0)
        status, _, err = self.run_capture("--timeout", "0.6", "--quiet")
        self.assertEqual(status, 1)
        self.assertIn("but no line of the log ('@tc ...')", err)
        # The end of a run without its beginning.
        self.play(("\n".join(board_log().splitlines()[5:]) + "\n").encode(), delay=0.0)
        status, _, err = self.run_capture("--timeout", "0.8", "--quiet")
        self.assertEqual(status, 1)
        self.assertIn("started in the middle of a run", err)

    def test_long_lists_show_a_sign_of_life(self):
        shown = []
        reader, writer = os.pipe()
        self.addCleanup(os.close, reader)
        steps = b"".join(b"@tc step index=%d loss=1.000000e+00 loss_bits=3f800000\n" % index for index in range(6))
        os.write(writer, b"@tc begin format=1 training=enabled\n" + steps)
        os.close(writer)
        saved = capture_log.PROGRESS_SECONDS
        capture_log.PROGRESS_SECONDS = 0.0  # every hidden line is due
        try:
            progress = capture_log.capture(reader, io.BytesIO(), 0.3, shown.append)
        finally:
            capture_log.PROGRESS_SECONDS = saved
        self.assertEqual(shown, ["@tc begin format=1 training=enabled"] + ["... 1 lines (out, p, step)"] * 6)
        self.assertEqual((progress.complete, progress.began, progress.lines, progress.log_lines), (False, True, 7, 7))

    def test_ctrl_c_stops_the_capture(self):
        def interrupted(*_arguments, **_keywords):
            raise KeyboardInterrupt

        saved = capture_log.capture
        capture_log.capture = interrupted
        try:
            status, _, err = self.run_capture()
        finally:
            capture_log.capture = saved
        self.assertEqual(status, 1)
        self.assertIn("stopped before a complete run arrived", err)
        self.assertNotIn("Traceback", err)


class PortSearchTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="train_compare_test_")
        self.addCleanup(self.directory.cleanup)
        self.saved = capture_log.PORT_PATTERNS
        self.addCleanup(setattr, capture_log, "PORT_PATTERNS", self.saved)
        root = self.directory.name
        capture_log.PORT_PATTERNS = (os.path.join(root, "by-id", "*STLINK*"), os.path.join(root, "ttyACM*"))

    def touch(self, name):
        path = os.path.join(self.directory.name, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8"):
            pass
        return path

    def run_main(self, *arguments):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = capture_log.main(list(arguments))
        return status, out.getvalue(), err.getvalue()

    def test_candidates(self):
        self.assertEqual(capture_log.candidate_ports(capture_log.PORT_PATTERNS), [])
        status, out, _ = self.run_main("--list")
        self.assertEqual(status, 1)
        self.assertIn("no serial port of an ST-LINK was found", out)
        status, _, err = self.run_main("--out", os.path.join(self.directory.name, "x.log"))
        self.assertEqual(status, 1)
        self.assertIn("no serial port of an ST-LINK was found", err)
        self.assertIn("--port", err)

        first = self.touch("ttyACM0")
        self.assertEqual(capture_log.candidate_ports(capture_log.PORT_PATTERNS), [first])
        self.assertEqual(capture_log.choose_port([first]), (first, ""))
        status, out, _ = self.run_main("--list")
        self.assertEqual((status, out), (0, first + "\n"))
        # The only port is used without --port (it is a plain file here, so opening it as a serial port fails).
        status, _, err = self.run_main("--out", os.path.join(self.directory.name, "x.log"))
        self.assertEqual(status, 1)
        self.assertIn(f"cannot open {first}: it is not a serial port", err)

        # A link to the same port under the adapter's name counts once, and is listed under that name.
        os.makedirs(os.path.join(self.directory.name, "by-id"))
        link = os.path.join(self.directory.name, "by-id", "usb-STMicroelectronics_STLINK-V3_0123-if02")
        os.symlink(first, link)
        self.assertEqual(capture_log.candidate_ports(capture_log.PORT_PATTERNS), [link])

        second = self.touch("ttyACM1")
        self.assertEqual(capture_log.candidate_ports(capture_log.PORT_PATTERNS), [link, second])
        status, _, err = self.run_main("--out", os.path.join(self.directory.name, "x.log"))
        self.assertEqual(status, 1)
        self.assertIn(f"several serial ports were found, name one with --port: {link}, {second}", err)

    def test_out_is_required(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as usage:
            capture_log.main(["--port", "/dev/null"])
        self.assertIn("--out is required", usage.getvalue())


if __name__ == "__main__":
    unittest.main()
