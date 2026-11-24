"""Running saved tests: run_test.py up to the host runs, the readiness of a test, the run API.

No board is touched and no firmware is built: run_test.py runs with --stop-after host.

    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s boards/common/tools/control_dashboard/tests -v
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import helpers  # noqa: F401  (paths; sys.path)
from helpers import HAVE_HOST_BUILD, HERE, HOST_BUILD, ROOT, SKIP_REASON, TINY_MODEL, TINY_TRAINABLE

import control_dashboard  # noqa: E402
import run_test  # noqa: E402
import runs  # noqa: E402
import store  # noqa: E402

CASE = os.path.join(ROOT, "build", "cluster_tests_2026-11-23", "mobilenet_v1", "case")
HAVE_CASE = os.path.exists(os.path.join(CASE, "pc_numpy.npz"))
CASE_REASON = f"no train_compare case at {CASE}"


def read(path: str) -> bytes:
    with open(path, "rb") as handle:
        return handle.read()


def v1_test(nodes: list[tuple[str, int, int]], **training) -> dict:
    return {"format": "edgeist-control-test", "version": 1, "name": "MobileNetV1 test", "scope": "network",
            "model": {"id": store.Store.model_id(read(os.path.join(CASE, "model.hex")), read(os.path.join(CASE, "model_trainable.hex"))), "name": "v1"},
            "training": {"mode": "last_layer", "optimizer": "sgd", "bptt_window": 0, "frozen_prefix": 0, **training},
            "lab": "examples/train_compare/lab_5boards.json", "nodes": [{"board": name, "first": first, "last": last} for name, first, last in nodes]}


@unittest.skipUnless(HAVE_HOST_BUILD and HAVE_CASE, SKIP_REASON if not HAVE_HOST_BUILD else CASE_REASON)
class Runner(unittest.TestCase):
    """run_test.py with a temporary data folder: the case is found, copied, divided as the test says, run on the host."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory()
        cls.store = store.Store(cls.temp.name)
        cls.store.add_model("v1", read(os.path.join(CASE, "model.hex")), read(os.path.join(CASE, "model_trainable.hex")), lambda *_: {"layers": []})

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()

    def run_runner(self, test: dict, *options: str) -> tuple[int, dict, str]:
        path = os.path.join(self.temp.name, "tests", "t.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(test, handle)
        run_dir = tempfile.mkdtemp(dir=self.temp.name)
        result = subprocess.run([sys.executable, os.path.join(HERE, "run_test.py"), "--test", path, "--run-dir", run_dir, "--data", self.temp.name,
                                 "--host-build", HOST_BUILD, *options], capture_output=True, text=True, cwd=ROOT, timeout=600,
                                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        with open(os.path.join(run_dir, "state.json"), encoding="utf-8") as handle:
            return result.returncode, json.load(handle), run_dir

    def test_the_case_is_found_by_the_model(self) -> None:
        case = run_test.find_case(os.path.join(CASE, "model.hex"), os.path.join(CASE, "model_trainable.hex"))
        self.assertIsNotNone(case)
        self.assertEqual(read(os.path.join(case, "model.hex")), read(os.path.join(CASE, "model.hex")))
        self.assertIsNone(run_test.find_case(TINY_MODEL, TINY_TRAINABLE))

    def test_host_runs_with_the_tests_division(self) -> None:
        code, state, run_dir = self.run_runner(v1_test([("h563", 0, 7), ("f767", 7, 14)]), "--stop-after", "host")
        self.assertEqual(code, 0, state.get("error"))
        self.assertEqual(state["phase"], "host done")
        self.assertTrue(state["host_local"]["pass"] and state["host_cluster"]["pass"])
        with open(os.path.join(run_dir, "case", "nodes", "partitions.json"), encoding="utf-8") as handle:
            self.assertEqual(json.load(handle)["split"], [7])
        # The arena measured on the host lies within the plan of the dashboard.
        plan = helpers.planner().run("plan", os.path.join(CASE, "model.hex"), os.path.join(CASE, "model_trainable.hex"), "--split", "7",
                                     "--mode", "last_layer", "--optimizer", "sgd")
        for node, planned in zip(state["nodes"], plan["nodes"]):
            self.assertLessEqual(node["arena_peak"], planned["arena_training"])
            self.assertEqual(node["status"], "waiting")
        self.assertFalse(os.path.exists(os.path.join(run_dir, "board.log")))  # no board was touched

    def test_the_recipe_decides_the_training(self) -> None:
        code, state, _ = self.run_runner(v1_test([("h563", 0, 7), ("f767", 7, 14)], mode="full"), "--stop-after", "host")
        self.assertEqual(code, 1)
        self.assertEqual(state["phase"], "failed")
        self.assertIn("recipe", state["error"])

    def test_an_esp_board_is_no_coordinator(self) -> None:
        code, state, _ = self.run_runner(dict(v1_test([("d1mini", 0, 7), ("f767", 7, 14)]), lab="examples/train_compare/lab_mixed.json"), "--stop-after", "host")
        self.assertEqual(code, 1)
        self.assertIn("ESP board", state["error"])


@unittest.skipUnless(HAVE_HOST_BUILD and HAVE_CASE, SKIP_REASON if not HAVE_HOST_BUILD else CASE_REASON)
class Readiness(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory()
        cls.runs = runs.Runs(cls.temp.name, HOST_BUILD)
        cls.files = (os.path.join(CASE, "model.hex"), os.path.join(CASE, "model_trainable.hex"))
        cls.labs = {"examples/train_compare/lab_5boards.json": ["h563", "f767", "n657", "mcxn", "mcb"],
                    "examples/train_compare/lab_mixed.json": ["h563", "f767", "n657", "mcxn", "mcb", "psoc", "d1mini", "pi"]}
        cls.entries = {"h563": {"flash": "openocd-stlink-dap"}, "f767": {"flash": "openocd-stlink"}, "n657": {"flash": "n6-load"},
                       "d1mini": {"flash": "esp-idf", "console": "/dev/x"}, "pi": {"flash": "pi", "ip": "auto"}}

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()

    def setUp(self) -> None:
        self.saved_busy = run_test.busy_processes
        run_test.busy_processes = lambda *args, **kwargs: []

    def tearDown(self) -> None:
        run_test.busy_processes = self.saved_busy

    def test_a_ready_test(self) -> None:
        ready = self.runs.readiness(v1_test([("h563", 0, 7), ("f767", 7, 14)]), {"errors": 0}, self.files, self.labs, self.entries)
        self.assertTrue(ready["can_build"] and ready["can_run"], ready)
        self.assertEqual(ready["recipe"], {"mode": "last_layer", "optimizer": "sgd", "bptt_window": 0})
        self.assertEqual(ready["lab_files"][0], "examples/train_compare/lab_5boards.json")  # the smallest lab file first

    def test_what_stands_in_the_way(self) -> None:
        ready = self.runs.readiness(None, {"errors": 2}, None, self.labs, self.entries)
        self.assertFalse(ready["can_build"])
        self.assertTrue(any("Save the test first" in reason for reason in ready["build"]))
        self.assertTrue(any("2 error" in reason for reason in ready["build"]))
        ready = self.runs.readiness(v1_test([("h563", 0, 7), ("f767", 7, 14)], optimizer="adam"), {"errors": 0}, self.files, self.labs, self.entries)
        self.assertTrue(any("recipe" in reason for reason in ready["build"]))
        tiny = dict(v1_test([("h563", 0, 2), ("f767", 2, 4)]), model={"id": "4c8613ec-02c9f444"})
        ready = self.runs.readiness(tiny, {"errors": 0}, (TINY_MODEL, TINY_TRAINABLE), self.labs, self.entries)
        self.assertTrue(any("no data set and recipe" in reason for reason in ready["build"]))
        single = dict(v1_test([("d1mini", 0, 14)]), scope="single")
        ready = self.runs.readiness(single, {"errors": 0}, self.files, self.labs, self.entries)
        self.assertTrue(any("ESP board" in reason for reason in ready["build"]))

    def test_busy_boards_stop_a_run_but_not_a_build(self) -> None:
        run_test.busy_processes = lambda *args, **kwargs: ["openocd (pid 123)"]
        ready = self.runs.readiness(v1_test([("h563", 0, 7), ("n657", 7, 14)]), {"errors": 0}, self.files, self.labs, self.entries)
        self.assertTrue(ready["can_build"])
        self.assertFalse(ready["can_run"])
        self.assertTrue(any("development boot" in note for note in ready["notes"]))


class Busy(unittest.TestCase):
    """Which programs keep a run off the boards: real processes with the names of the lab's tools."""

    def start(self, folder: str, relative: str) -> subprocess.Popen:
        path = os.path.join(folder, relative)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("import time\ntime.sleep(60)\n")
        process = subprocess.Popen([sys.executable, path])
        self.addCleanup(process.wait)
        self.addCleanup(process.kill)
        return process

    def test_an_esp_boards_usb_socket_marks_its_tools(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            device = os.path.join(folder, "ttyUSB0")
            socket_path = os.path.join(folder, "pci-0000:07:00.3-usb-0:1.3.3.2:1.0-port0")
            open(device, "w").close()
            os.symlink(device, socket_path)
            marks = run_test.board_marks({"name": "thingplus", "board": "esp32-thing-plus", "console": "/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0",
                                          "usb_path": socket_path, "mac": "b8:d6:1a:00:00:0c"})
        self.assertIn("pci-0000:07:00.3-usb-0:1.3.3.2:1.0-port0", marks)
        self.assertIn("/dev/ttyUSB0", marks)  # esptool -p /dev/ttyUSB0 is this board

    def test_a_runner_counts_for_every_board_a_console_for_its_own(self) -> None:
        h563 = {"name": "h563", "board": "nucleo-h563zi", "serial": "000000000000000000000563"}
        mcxn = {"name": "mcxn", "board": "frdm-mcxn947", "serial": "MCULINK000947"}
        with tempfile.TemporaryDirectory() as folder:
            # Only this test's own processes are asserted: other sessions of the lab may run tools of these boards now.
            console = self.start(folder, "boards/frdm-mcxn947/tools/console.py")
            self.assertNotIn(f"pid {console.pid})", " ".join(run_test.busy_processes([h563], [h563, mcxn])))
            self.assertIn(f"console.py (pid {console.pid})", run_test.busy_processes([mcxn], [h563, mcxn]))
            runner = self.start(folder, "examples/train_compare/cluster_test.py")
            self.assertIn(f"cluster_test.py (pid {runner.pid})", run_test.busy_processes([h563], [h563, mcxn]))
        # A shell that only names them in its script is none of them.
        shell = subprocess.Popen(["/bin/sh", "-c", "sleep 60 # cluster_test.py boards/frdm-mcxn947/tools/console.py"])
        self.addCleanup(shell.wait)
        self.addCleanup(shell.kill)
        self.assertNotIn(f"pid {shell.pid})", " ".join(run_test.busy_processes([mcxn], [h563, mcxn])))


@unittest.skipUnless(HAVE_HOST_BUILD, SKIP_REASON)
class RunApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory()
        args = argparse.Namespace(lab=None, data=cls.temp.name, host_build=HOST_BUILD, port=0, bind="127.0.0.1", no_listen=True)
        control_dashboard.Handler.dashboard = control_dashboard.Dashboard(args)
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), control_dashboard.Handler)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.temp.cleanup()

    def call(self, method: str, path: str, body=None) -> tuple[int, object]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(self.base + path, data=data, method=method, headers={"Content-Type": "application/json"} if data else {})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    def test_runs_that_are_refused(self) -> None:
        self.assertEqual(self.call("GET", "/api/runs"), (200, []))
        self.assertEqual(self.call("POST", "/api/runs", {"file": "nothing.json"})[0], 400)
        self.assertEqual(self.call("GET", "/api/runs/..%2Fx")[0], 400)
        self.assertEqual(self.call("GET", "/api/runs/20000101-000000-none")[0], 400)
        self.assertEqual(self.call("POST", "/api/runs/20000101-000000-none/stop")[0], 400)
        # A saved test whose model has no case cannot run; without "confirm" nothing goes to the boards.
        with open(TINY_MODEL, "rb") as model, open(TINY_TRAINABLE, "rb") as trainable:
            import base64  # noqa: PLC0415

            self.call("POST", "/api/models", {"name": "tiny", "model": base64.b64encode(model.read()).decode(), "trainable": base64.b64encode(trainable.read()).decode()})
        test = {"format": "edgeist-control-test", "version": 1, "name": "tiny", "scope": "network", "model": {"id": "4c8613ec-02c9f444", "name": "tiny"},
                "training": {"mode": "full", "optimizer": "sgd"}, "nodes": [{"board": "h563", "first": 0, "last": 2}, {"board": "f767", "first": 2, "last": 4}]}
        status, saved = self.call("POST", "/api/tests", {"test": test})
        self.assertEqual(status, 200)
        status, ready = self.call("POST", "/api/run-check", {"config": test, "file": saved["file"]})
        self.assertEqual(status, 200)
        self.assertFalse(ready["can_build"])
        status, answer = self.call("POST", "/api/runs", {"file": saved["file"], "build_only": True})
        self.assertEqual(status, 400)
        self.assertIn("no data set and recipe", answer["error"])
        status, answer = self.call("POST", "/api/runs", {"file": saved["file"], "build_only": False})
        self.assertEqual(status, 400)


if __name__ == "__main__":
    unittest.main()
