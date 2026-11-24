"""Saving and loading tests, and giving models to the dashboard: through its HTTP API, as the page does it.

The server runs in this process on a free port, with a data folder of its own in a temporary
directory, without listening for the boards (--no-listen).

    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s boards/common/tools/control_dashboard/tests -v
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import helpers  # noqa: F401  (paths; sys.path)
from helpers import HAVE_HOST_BUILD, HOST_BUILD, SKIP_REASON, TINY_MODEL, TINY_TRAINABLE

import control_dashboard  # noqa: E402
import store  # noqa: E402

TINY_ID = "4c8613ec-02c9f444"  # CRC-32 of examples/mnist_tiny/model.hex and model_trainable.hex


def read(path: str) -> bytes:
    with open(path, "rb") as handle:
        return handle.read()


class StoreRules(unittest.TestCase):
    """The format of a saved test (store.py), without a server."""

    def test_a_test_keeps_what_the_page_set(self) -> None:
        document = {"format": "edgeist-control-test", "version": 1, "name": "  Five boards ", "notes": "n", "scope": "network",
                    "model": {"id": TINY_ID, "name": "tiny"}, "training": {"mode": "frozen_prefix", "frozen_prefix": 2, "optimizer": "adam"},
                    "lab": "examples/train_compare/lab_5boards.json", "nodes": [{"board": "h563", "kind": "nucleo-h563zi", "first": 0, "last": 2, "extra": 1}]}
        clean = store.validate_test(document)
        self.assertEqual(clean["name"], "Five boards")
        self.assertEqual(clean["training"], {"mode": "frozen_prefix", "frozen_prefix": 2, "optimizer": "adam", "bptt_window": 0})
        self.assertEqual(clean["nodes"], [{"board": "h563", "kind": "nucleo-h563zi", "first": 0, "last": 2}])

    def test_malformed_tests_are_refused(self) -> None:
        for document in ({}, {"name": "x", "scope": "moon"}, {"name": "", "scope": "single"}, {"name": "x", "scope": "single", "nodes": [{"first": 0}]},
                         {"name": "x", "scope": "single", "model": {"id": "../../etc"}}, {"name": "x", "scope": "single", "nodes": [{"board": "a", "first": "0"}]},
                         {"format": "other", "name": "x", "scope": "single"}):
            with self.subTest(document=document):
                with self.assertRaises(store.StoreError):
                    store.validate_test(document)

    def test_file_names_stay_in_the_folder(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            tests = store.Store(folder)
            for name in ("../x.json", "a/b.json", ".hidden.json", "x.txt", ""):
                with self.subTest(name=name):
                    with self.assertRaises(store.StoreError):
                        tests.load_test(name)
            self.assertEqual(store.slug("MLP über 5 Boards!"), "mlp-ber-5-boards")


@unittest.skipUnless(HAVE_HOST_BUILD, SKIP_REASON)
class Api(unittest.TestCase):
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

    def upload_tiny(self) -> dict:
        status, meta = self.call("POST", "/api/models", {"name": "mnist_tiny", "model": base64.b64encode(read(TINY_MODEL)).decode(),
                                                         "trainable": base64.b64encode(read(TINY_TRAINABLE)).decode()})
        self.assertEqual(status, 200, meta)
        return meta

    def config(self, name: str = "Tiny on two boards") -> dict:
        return {"format": "edgeist-control-test", "version": 1, "name": name, "notes": "", "scope": "network",
                "model": {"id": TINY_ID, "name": "mnist_tiny", "model_bytes": 228, "trainable_bytes": 2000, "layers": 4},
                "training": {"mode": "full", "frozen_prefix": 0, "optimizer": "sgd", "bptt_window": 0}, "lab": "",
                "nodes": [{"board": "h563", "kind": "nucleo-h563zi", "first": 0, "last": 2}, {"board": "f767", "kind": "nucleo-f767zi", "first": 2, "last": 4}]}

    def test_page_and_state(self) -> None:
        with urllib.request.urlopen(self.base + "/", timeout=30) as response:
            self.assertIn(b"Edgeist Control", response.read())
        for name in ("app.js", "style.css"):
            with urllib.request.urlopen(f"{self.base}/static/{name}", timeout=30) as response:
                self.assertEqual(response.status, 200)
        status, state = self.call("GET", "/api/state")
        self.assertEqual(status, 200)
        self.assertIsNone(state["planner"]["error"])
        self.assertEqual({board["name"] for board in state["boards"]} >= {"h563", "f767", "n657", "mcxn", "mcb", "psoc", "pi", "heltec"}, True)

    def test_a_model_is_stored_once_and_described(self) -> None:
        meta = self.upload_tiny()
        self.assertEqual(meta["id"], TINY_ID)
        self.assertEqual([layer["kind"] for layer in meta["description"]["layers"]], ["AdaptiveAvgPool2D", "Flatten", "Linear", "Softmax"])
        self.assertEqual(meta["description"]["cuts"], [1, 2, 3])
        self.assertEqual(self.upload_tiny()["added"], meta["added"])  # the same files: the same model
        status, models = self.call("GET", "/api/models")
        self.assertEqual([model["id"] for model in models].count(TINY_ID), 1)
        folder = os.path.join(self.temp.name, "models", TINY_ID)
        self.assertEqual(read(os.path.join(folder, "model.hex")), read(TINY_MODEL))
        self.assertEqual(read(os.path.join(folder, "model_trainable.hex")), read(TINY_TRAINABLE))

    def test_a_broken_model_is_refused(self) -> None:
        status, answer = self.call("POST", "/api/models", {"name": "broken", "model": base64.b64encode(b"not a model").decode(),
                                                           "trainable": base64.b64encode(b"").decode()})
        self.assertEqual(status, 422)
        self.assertIn("cannot be read", answer["error"])
        self.assertFalse([name for name in os.listdir(os.path.join(self.temp.name, "models")) if name.startswith(".") or ".new" in name])

    def test_check_and_divide(self) -> None:
        self.upload_tiny()
        status, result = self.call("POST", "/api/check", {"config": self.config()})
        self.assertEqual(status, 200)
        self.assertTrue(result["ok"], result["findings"])
        self.assertEqual([(row["first"], row["last"]) for row in result["nodes"]], [(0, 2), (2, 4)])
        self.assertEqual(result["lab_file"], "examples/train_compare/lab_5boards.json")  # the smallest lab file with both boards
        status, divided = self.call("POST", "/api/divide", {"config": self.config(), "how": "even"})
        self.assertEqual([(node["first"], node["last"]) for node in divided["nodes"]], [(0, 2), (2, 4)])
        status, fitted = self.call("POST", "/api/divide", {"config": self.config(), "how": "fit"})
        self.assertEqual(status, 200, fitted)
        self.assertEqual(len(fitted["nodes"]), 2)

    def test_save_list_load_change_delete(self) -> None:
        self.upload_tiny()
        config = self.config()
        status, saved = self.call("POST", "/api/tests", {"test": config, "overwrite": False})
        self.assertEqual(status, 200, saved)
        self.assertEqual(saved["file"], "tiny-on-two-boards.json")
        # The same name again without overwrite: refused; with overwrite: replaced.
        status, answer = self.call("POST", "/api/tests", {"test": config, "overwrite": False})
        self.assertEqual(status, 400)
        self.assertIn("exists already", answer["error"])
        # Listed, and loaded back as it was saved.
        status, listing = self.call("GET", "/api/tests")
        entry = next(item for item in listing if item["file"] == saved["file"])
        self.assertEqual((entry["name"], entry["scope"], entry["nodes"], entry["mode"]), ("Tiny on two boards", "network", ["h563", "f767"], "full"))
        status, loaded = self.call("GET", f"/api/tests/{saved['file']}")
        self.assertEqual(status, 200)
        self.assertEqual({key: value for key, value in loaded.items() if key != "saved"}, store.validate_test(config))
        self.assertEqual(loaded["saved"], saved["saved"])
        with open(os.path.join(self.temp.name, "tests", saved["file"]), encoding="utf-8") as handle:
            self.assertEqual(json.load(handle)["nodes"], config["nodes"])
        # Changed and saved under the same file.
        config["training"]["mode"] = "last_layer"
        config["nodes"][0]["last"] = config["nodes"][1]["first"] = 3
        status, _ = self.call("PUT", f"/api/tests/{saved['file']}", config)
        self.assertEqual(status, 200)
        status, loaded = self.call("GET", f"/api/tests/{saved['file']}")
        self.assertEqual((loaded["training"]["mode"], loaded["nodes"][0]["last"]), ("last_layer", 3))
        # A loaded test checks as before.
        status, result = self.call("POST", "/api/check", {"config": loaded})
        self.assertTrue(result["ok"], result["findings"])
        # Deleted: moved to the trash, no longer listed or loadable.
        status, deleted = self.call("DELETE", f"/api/tests/{saved['file']}")
        self.assertEqual(status, 200)
        self.assertTrue(os.path.exists(deleted["trash"]))
        self.assertEqual(self.call("GET", f"/api/tests/{saved['file']}")[0], 400)
        self.assertNotIn(saved["file"], [item["file"] for item in self.call("GET", "/api/tests")[1]])

    def test_a_test_whose_model_is_missing(self) -> None:
        config = self.config()
        config["model"] = {"id": "deadbeef-deadbeef", "name": "gone"}
        status, result = self.call("POST", "/api/check", {"config": config})
        self.assertEqual(status, 200)
        self.assertIn("not in the store", result["model_error"])
        self.assertFalse(result["ok"])

    def test_requests_that_are_refused(self) -> None:
        self.assertEqual(self.call("PUT", "/api/tests/x.json", {"name": "x", "scope": "moon"})[0], 400)
        self.assertEqual(self.call("GET", "/api/tests/..%2F..%2Fetc%2Fpasswd")[0], 400)
        self.assertEqual(self.call("POST", "/api/models/import", {"path": "/etc/passwd"})[0], 400)
        self.assertEqual(self.call("GET", "/api/models/..%2Fx")[0], 400)
        self.assertEqual(self.call("GET", "/api/nothing")[0], 404)


@unittest.skipUnless(HAVE_HOST_BUILD, SKIP_REASON)
class LabFiles(unittest.TestCase):
    def test_a_changed_lab_file_is_read_again(self) -> None:
        # Other sessions edit the lab files while the page runs (2026-11-23: lab_mixed.json moved into 10.42.1.x).
        with tempfile.TemporaryDirectory() as folder:
            lab = os.path.join(folder, "lab.json")

            def write(ip: str, stamp: float) -> None:
                with open(lab, "w", encoding="utf-8") as handle:
                    json.dump({"boards": [{"name": "h563", "board": "nucleo-h563zi", "ip": ip, "flash": "openocd-stlink-dap"}]}, handle)
                os.utime(lab, (stamp, stamp))

            write("192.168.178.201", 1_000_000)
            args = argparse.Namespace(lab=[lab], data=folder, host_build=HOST_BUILD, port=0, bind="127.0.0.1", no_listen=True)
            dashboard = control_dashboard.Dashboard(args)
            self.assertEqual(dashboard.entries["h563"]["ip"], "192.168.178.201")
            write("10.42.1.240", 1_000_100)
            dashboard.refresh_lab()
            self.assertEqual(dashboard.entries["h563"]["ip"], "10.42.1.240")
            self.assertEqual(list(dashboard.lab_boards.values()), [["h563"]])


if __name__ == "__main__":
    unittest.main()
