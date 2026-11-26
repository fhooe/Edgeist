"""examples/gestures/run.py without a board: the lines of the sensor application, the command port
with its resends, and whole sessions against a stand-in board on the loopback interface.

    python3 -m unittest discover -s examples/gestures/tests

The stand-in (FakeBoard) answers the commands of boards/common/app/app_sensors.cpp and streams
predictions. It "learns" as a board does: what its sensors see while a class is taught is that
class afterwards. What the sensors see is set by the test, in place of a person who moves the board.
"""
import contextlib
import io
import json
import os
import socket
import sys
import tempfile
import threading
import time
import types
import unittest

# The lab files as the repository has them: not with the probe serials and addresses that a
# lab.local.json of this PC lays over them (boards/common/tools/lab_file.py).
os.environ["EDGEIST_LAB_LOCAL"] = ""

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import run  # noqa: E402

INFO = ("info board=CODECELL-C6 channels=accel_x:m/s2,accel_y:m/s2,accel_z:m/s2,gyro_x:rad/s,gyro_y:rad/s,gyro_z:rad/s,light:lux,proximity:counts "
        "rate=25 steps=25 hop=12 classes=3 generation=4 updates=0 training=1 input=statistics rehearsal=32 labels=Ruhe,Kippen,Schütteln")
OLD_INFO = "info board=CODECELL-C6 channels=accel_x:m/s2,light:lux rate=25 steps=25 hop=12 classes=3 generation=1 updates=7 training=1"
NAMES = ["Ruhe", "Kippen", "Schütteln"]


class FakeBoard:
    """The command port of the sensor application on 127.0.0.1, with a window every `period` s."""

    def __init__(self, info=INFO, period=0.02, drop=0):
        self.info, self.period = info, period
        self.drop = drop  # this many datagrams are ignored first, as a WLAN loses them
        self.movement = 0  # what the sensors see
        self.learned = {}  # movement -> class
        self.label, self.watch, self.batch, self.updates, self.generation, self.windows = -1, False, 0, 0, 4, 0
        self.commands = []
        self.client = None
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.settimeout(period)
        self.port = self.sock.getsockname()[1]
        self.running = True
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def close(self):
        self.running = False
        self.thread.join(timeout=2.0)
        self.sock.close()

    def _send(self, text):
        if self.client:
            self.sock.sendto((text + "\n").encode("utf-8"), self.client)

    def _close_batch(self):
        if self.batch:
            self.updates += 1
            self._send(f"train class={self.label} loss={1.0 / self.updates:.3f} windows={self.batch} updates={self.updates}")
            self.batch = 0

    def _window(self):
        self.windows += 1
        predicted = self.learned.get(self.movement, 0)
        if self.watch:
            self._send(f"pred class={predicted} p=0.900 scores=0.050,0.900,0.050 window={self.windows} us=950" + (f" label={self.label}" if self.label >= 0 else ""))
        if self.label >= 0:
            self.learned[self.movement] = self.label
            self.batch += 1
            if self.batch == 5:
                self._close_batch()

    def _command(self, text):
        self.commands.append(text)
        if text == "info":
            self._send(self.info)
        elif text in ("watch on", "watch off"):
            self.watch = text.endswith("on")
            self._send("ok " + text)
        elif text == "label off":
            self._close_batch()
            self.label = -1
            self._send("ok label off")
        elif text.startswith("label "):
            self._close_batch()
            self.label = int(text.split()[1])
            self._send(f"ok label {self.label} ({NAMES[self.label]})")
        elif text == "save":
            self.generation += 1
            self._send(f"ok saved generation {self.generation}")
        elif text == "forget":
            self.learned.clear()
            self._send("ok factory weights")
        else:
            self._send("error unknown command")

    def _serve(self):
        next_window = time.monotonic() + self.period
        while self.running:
            try:
                data, sender = self.sock.recvfrom(512)
            except socket.timeout:
                data = None
            except OSError:
                return
            if data is not None:
                if self.drop > 0:
                    self.drop -= 1
                else:
                    self.client = sender
                    self._command(data.decode("utf-8"))
            if time.monotonic() >= next_window:
                next_window += self.period
                self._window()


def options(**changes):
    """The options of a quick session: no countdown, half seconds (some twenty windows of the stand-in
    each, so that a busy PC still leaves enough of them)."""
    values = {"teach": 0.5, "check": 0.5, "classes": None, "countdown": 0, "lead": 0.1, "step": False, "keep": False, "save": True, "status": True,
              "watch": 0.0, "require": 0.8}
    values.update(changes)
    return types.SimpleNamespace(**values)


class Lines(unittest.TestCase):
    def test_info_of_the_showcase_firmware(self):
        info = run.parse_info(INFO)
        self.assertEqual(info["board"], "CODECELL-C6")
        self.assertEqual(len(info["channels"]), 8)
        self.assertEqual(info["channels"][0], "accel_x")
        self.assertEqual((info["rate"], info["steps"], info["classes"], info["generation"]), (25, 25, 3, 4))
        self.assertEqual((info["input"], info["rehearsal"], info["training"]), ("statistics", 32, True))
        self.assertEqual(info["labels"], NAMES)

    def test_info_of_a_firmware_without_names(self):
        info = run.parse_info(OLD_INFO)
        self.assertEqual((info["input"], info["rehearsal"]), ("samples", 0))
        self.assertEqual(info["labels"], ["Klasse 0", "Klasse 1", "Klasse 2"])

    def test_a_class_without_a_name_is_its_number(self):
        info = run.parse_info(INFO.replace("labels=Ruhe,Kippen,Schütteln", "labels=Ruhe,1,Hand_drauf"))
        self.assertEqual(info["labels"], ["Ruhe", "Klasse 1", "Hand_drauf"])

    def test_other_lines_are_not_an_info(self):
        for line in (None, "", "ok watch on", "info frame=12 size=96x96", "info board=X channels=a:b classes=many"):
            self.assertIsNone(run.parse_info(line))

    def test_prediction_and_training_lines(self):
        self.assertEqual(run.parse_prediction("pred class=1 p=0.816 scores=0.104,0.816,0.080 window=63 us=957 label=1"), (1, 0.816))
        self.assertIsNone(run.parse_prediction("train class=1 loss=0.393 windows=5 updates=4"))
        self.assertIsNone(run.parse_prediction("pred class=x p=0.8"))
        self.assertEqual(run.parse_training("train class=1 loss=0.393 windows=5 updates=4"), 0.393)
        self.assertIsNone(run.parse_training("pred class=1 p=0.816"))
        self.assertIsNone(run.parse_training("train class=1"))


class CommandPort(unittest.TestCase):
    def setUp(self):
        self.fake = FakeBoard()
        self.addCleanup(self.fake.close)

    def test_commands_and_their_answers(self):
        board = run.Board("127.0.0.1", self.fake.port, wait=0.5)
        self.addCleanup(board.close)
        self.assertEqual(board.command("info"), INFO)
        self.assertEqual(board.expect_ok("label 1"), "ok label 1 (Kippen)")
        with self.assertRaises(run.ShowcaseError):
            board.expect_ok("dance")

    def test_a_lost_command_is_sent_again(self):
        self.fake.drop = 1
        board = run.Board("127.0.0.1", self.fake.port, wait=0.2, tries=3)
        self.addCleanup(board.close)
        self.assertEqual(board.command("watch on"), "ok watch on")
        self.assertEqual(self.fake.commands, ["watch on"])

    def test_no_answer_is_an_error(self):
        self.fake.drop = 100
        board = run.Board("127.0.0.1", self.fake.port, wait=0.1, tries=2)
        self.addCleanup(board.close)
        with self.assertRaises(run.ShowcaseError):
            board.command("info")

    def test_stream_lines_that_arrive_before_an_answer_are_kept(self):
        board = run.Board("127.0.0.1", self.fake.port, wait=0.5)
        self.addCleanup(board.close)
        board.expect_ok("watch on")
        board.expect_ok("label 2")
        time.sleep(0.15)  # some windows: a micro batch was closed or is open
        board.expect_ok("label off")  # the board closes the batch first: a train line, then the answer
        self.assertTrue(any(run.parse_training(line) is not None for line in board.pending))
        lines = list(board.stream(0.1))
        self.assertTrue(any(run.parse_prediction(line) for line in lines))
        board.drain()
        self.assertEqual(board.pending, [])

    def test_the_boards_with_the_sensor_application_are_found(self):
        other = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)  # a board that runs something else: no answer
        other.bind(("127.0.0.2", self.fake.port))
        self.addCleanup(other.close)
        found = run.sensor_boards(["127.0.0.2", "127.0.0.1"], self.fake.port, wait=0.2)
        self.assertEqual([address for address, _ in found], ["127.0.0.1"])
        self.assertEqual(found[0][1]["labels"], NAMES)

    def test_announcements(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]

        def announce():
            time.sleep(0.1)
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
                sender.sendto(b"edgeist board=MCBSTM32F200 ip=10.42.1.244 mac=02:ed:00:00:00:01 via=static link=ethernet echo=7 uptime=5\n", ("127.0.0.1", port))
                sender.sendto(b"something else\n", ("127.0.0.1", port))

        thread = threading.Thread(target=announce)
        thread.start()
        found = run.discover(0.4, port)
        thread.join()
        self.assertEqual(list(found), ["10.42.1.244"])
        self.assertEqual(found["10.42.1.244"]["board"], "MCBSTM32F200")


class Sessions(unittest.TestCase):
    def setUp(self):
        self.fake = FakeBoard()
        self.addCleanup(self.fake.close)
        self.board = run.Board("127.0.0.1", self.fake.port, wait=0.5)
        self.addCleanup(self.board.close)
        self.printed, self.status = [], []

    def session(self, presenter, **changes):
        showcase = run.Showcase(self.board, run.parse_info(INFO), options(**changes), out=self.printed.append, status=self.status.append,
                                presenter=presenter)
        return showcase.run()

    def move(self, k):
        self.fake.movement = k

    def test_three_classes_taught_checked_and_saved(self):
        result = self.session(self.move)
        self.assertTrue(result["passed"])
        self.assertEqual(result["recognised"], 3)
        self.assertEqual([entry["name"] for entry in result["taught"]], NAMES)
        for entry in result["taught"]:
            self.assertGreater(entry["windows"], 3)
            self.assertGreater(entry["batches"], 0)
            self.assertLess(entry["last_loss"], entry["first_loss"] + 1e-9)
        for entry in result["checked"]:
            self.assertGreater(entry["windows"], 3)
            self.assertEqual(entry["right"], entry["windows"])
            self.assertEqual(entry["others"], {})
        self.assertEqual(result["generation"], 5)
        # The board: factory weights first, every class with its label, the label off again, saved, quiet at the end.
        self.assertEqual(self.fake.commands[:2], ["forget", "watch on"])
        self.assertEqual([c for c in self.fake.commands if c.startswith("label")], ["label 0", "label off", "label 1", "label off", "label 2", "label off", "label off"])
        self.assertEqual(self.fake.commands[-3:], ["save", "label off", "watch off"])
        self.assertFalse(self.fake.watch)
        # The status lines of the steps, for the dashboards: what is taught, what is checked, that it is saved; short lines.
        self.assertEqual(self.status, ["Showcase: Gesten lernen", "Anlernen: Ruhe", "Anlernen: Kippen", "Anlernen: Schütteln", "Prüfen: Ruhe", "Prüfen: Kippen",
                                       "Prüfen: Schütteln", "Gespeichert: Gen. 5"])
        self.assertTrue(all(len(line) <= 25 for line in self.status))
        self.assertTrue(any("3 of 3 classes" in line for line in self.printed))

    def test_a_movement_the_board_takes_for_another(self):
        def presenter(k):
            # In the check (every class has been taught by then) class 1 is shown with the movement of class 2.
            self.fake.movement = 2 if k == 1 and len(self.fake.learned) == 3 else k

        result = self.session(presenter)
        self.assertFalse(result["passed"])
        self.assertEqual(result["recognised"], 2)
        kippen = result["checked"][1]
        self.assertEqual(kippen["right"], 0)
        self.assertEqual(list(kippen["others"]), ["Schütteln"])
        self.assertTrue(any("(" in line and "Schütteln)" in line for line in self.printed))

    def test_some_classes_in_another_order_without_saving(self):
        result = self.session(self.move, classes=[2, 0], save=False, status=False, keep=True)
        self.assertTrue(result["passed"])
        self.assertEqual([entry["class"] for entry in result["taught"]], [2, 0])
        self.assertIsNone(result["generation"])
        self.assertNotIn("save", self.fake.commands)
        self.assertNotIn("forget", self.fake.commands)
        self.assertEqual(self.status, [])

    def test_watching_prints_the_changes_of_class(self):
        self.fake.learned = {0: 0, 1: 1}
        showcase = run.Showcase(self.board, run.parse_info(INFO), options(), out=self.printed.append, status=self.status.append)
        self.board.expect_ok("watch on")
        threading.Timer(0.3, lambda: setattr(self.fake, "movement", 1)).start()
        showcase.watch(1.0)
        self.assertEqual(len(self.printed), 2)
        self.assertTrue(self.printed[0].endswith("Ruhe 90 %") and self.printed[1].endswith("Kippen 90 %"))

    def test_a_board_that_stops_answering_ends_the_session(self):
        def presenter(k):
            if k == 1:
                self.fake.drop = 1000

        self.board.wait, self.board.tries = 0.1, 1
        with self.assertRaises(run.ShowcaseError):
            self.session(presenter)


class Program(unittest.TestCase):
    def setUp(self):
        self.fake = FakeBoard()
        self.addCleanup(self.fake.close)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def main(self, *arguments):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            status = run.main(["--board", "127.0.0.1", "--port", str(self.fake.port), "--discover", "0", "--countdown", "0", "--lead", "0.1", "--teach", "0.5",
                               "--check", "0.5", "--watch", "0", "--no-status", *arguments])
        return status, output.getvalue(), errors.getvalue()

    def test_one_class_and_the_result_file(self):
        log = os.path.join(self.directory.name, "result.json")
        status, output, _ = self.main("--classes", "1", "--log", log)
        self.assertEqual(status, 0)
        self.assertIn("the statistics of 25 samples as model input, rehearsal with 32 windows per class", output)
        self.assertIn("Classes: 0 Ruhe, 1 Kippen, 2 Schütteln", output)
        with open(log, encoding="utf-8") as handle:
            result = json.load(handle)
        self.assertTrue(result["passed"])
        self.assertEqual(result["board"], "CODECELL-C6")
        self.assertEqual(result["checked"][0]["name"], "Kippen")
        self.assertEqual(result["generation"], 5)

    def test_classes_that_are_not_told_apart_give_status_1(self):
        # Nobody moves the stand-in: all three classes see the same, the one taught last wins.
        status, output, _ = self.main("--log", "-")
        self.assertEqual(status, 1)
        self.assertIn("1 of 3 classes", output)

    def test_a_firmware_that_was_not_built_for_the_showcase_is_named(self):
        self.fake.info = OLD_INFO
        _, output, _ = self.main("--classes", "0", "--log", "-")
        self.assertIn("not built for the showcase", output)
        self.assertIn("shaking is not learned", output)
        self.assertIn("the class taught last wins", output)

    def test_no_board_gives_status_2(self):
        self.fake.drop = 1000
        status, _, errors = self.main("--log", "-")
        self.assertEqual(status, 2)
        self.assertIn("does not answer `info`", errors)

    def test_a_class_the_model_does_not_have(self):
        status, _, errors = self.main("--classes", "0,3", "--log", "-")
        self.assertEqual(status, 2)
        self.assertIn("classes 0 to 2", errors)


if __name__ == "__main__":
    unittest.main()
