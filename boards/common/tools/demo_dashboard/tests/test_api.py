"""The dashboard through its HTTP API, as the page uses it: profiles, models, checks, a session, the weights.

The server runs in this process on a port of the loopback interface with a folder of its own; a
stand-in board (helpers.FakeNode) is the head of a session. No firmware is built and no board is
touched: what a deploy does on the boards is not a unit test.
"""

import argparse
import base64
import json
import os
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import helpers
import demo_dashboard
import deploy
import link
import profiles
import recordings
from helpers import FakeNode

C6_MAC = "cc:ba:97:00:00:c6"  # the "mac" of the CodeCell C6 in the lab file


@unittest.skipUnless(helpers.have_exporter(), "NumPy and nmcm/common are needed to write a model")
class Api(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if helpers.planner() is None:
            raise unittest.SkipTest("the host build (build/host-release) is needed")
        cls.directory = tempfile.TemporaryDirectory()
        arguments = argparse.Namespace(data=cls.directory.name, lab=[helpers.LAB], host_build=helpers.HOST_BUILD)
        cls.dashboard = demo_dashboard.Dashboard(arguments)
        cls.said = []  # the status lines of a session: kept here, not sent into the network of this PC
        cls.dashboard.status = cls.said.append
        handler = type("Handler", (demo_dashboard.Handler,), {"dashboard": cls.dashboard})
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        threading.Thread(target=cls.dashboard.poll_nodes, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.dashboard.close_session()
        cls.server.shutdown()
        cls.server.server_close()
        cls.directory.cleanup()

    def call(self, path, body=None, method=None, raw=False):
        request = urllib.request.Request(self.base + path, data=json.dumps(body).encode("utf-8") if body is not None else None, method=method)
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                data = response.read()
                return data if raw else json.loads(data)
        except urllib.error.HTTPError as error:
            return {"http": error.code, **json.loads(error.read() or b"{}")}

    def example(self, file="s1_c6.json"):
        return self.call(f"/api/profiles/{file}?example=1")["profile"]

    def test_the_boards_with_what_a_profile_needs_of_them(self):
        state = self.call("/api/state")
        boards = {board["name"]: board for board in state["boards"]}
        self.assertEqual([sensor["part"] for sensor in boards["c6"]["sensors"]], ["BNO085", "VCNL4040"])
        self.assertEqual(boards["h563"]["sensors"], [])
        self.assertEqual(boards["h563"]["checkpoint"]["bytes"], 64 * 1024 - 128)
        self.assertEqual(boards["f767"]["address"], "10.42.1.241")
        self.assertTrue(boards["mcb"]["monitor"])
        self.assertEqual(state["defaults"]["format"], profiles.FORMAT)
        self.assertEqual(state["limits"]["sources"], 4)
        self.assertIn("conv/samples", state["suggested_training"])
        self.assertIsNone(state["deploy"])
        # What the layer editor offers, with the settings a new layer of each type starts with.
        self.assertEqual(state["layer_types"][0], "Linear")
        self.assertEqual(state["layer_types"][-1], "Softmax")
        self.assertEqual(state["layer_defaults"]["Conv2d"], {"type": "Conv2d", "filters": 8, "kernel_time": 5, "kernel_channels": 0, "stride": 1})
        self.assertEqual(sorted(state["layer_defaults"]), sorted(state["layer_types"]))
        # Connected is what is in the network or on a USB port of this PC (the test listens to no announcements).
        for board in state["boards"]:
            self.assertEqual(board["available"], bool(board["online"] or board["usb"]), board["name"])

    def test_a_shipped_profile_is_opened_changed_and_saved_under_a_new_name(self):
        listing = self.call("/api/profiles")
        self.assertGreaterEqual(len(listing["examples"]), 3)
        profile = self.example("s1_c6_psoc_split.json")
        self.assertRegex(profile["model"]["id"], profiles.MODEL_ID)  # its model came into the store
        check = self.call("/api/check", {"profile": profile})
        self.assertEqual(check["errors"], 0)
        self.assertEqual([(build["board"], build["job"]) for build in check["builds"]], [("c6", "head"), ("psoc", "worker"), ("mcb", "sink"), ("heltec", "sink")])

        # The rebuild of the request: the PSOC kit leaves the nodes and becomes a source, three other boards compute.
        profile["name"] = "My rebuild"
        profile["nodes"] = [{"board": name, "kind": "", "first": 0, "last": 0} for name in ("f767", "h563", "mcxn")]
        profile["sources"] = [{"board": name, "kind": "", "channels": ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]} for name in ("c6", "psoc")]
        profile["fusion"] = "separate"
        check = self.call("/api/check", {"profile": profile})
        self.assertIn("model_inputs", [finding["kind"] for finding in check["findings"]])  # the old model took 16 inputs
        made = self.call("/api/models/define", {"definition": {"kind": "mlp", "hidden": [16]}, "profile": profile})
        self.assertEqual(made["model"]["description"]["inputs"], 12)
        profile["model"] = {"id": made["model"]["id"]}
        profile = self.call("/api/divide", {"profile": profile})["profile"]
        self.assertEqual([(node["first"], node["last"]) for node in profile["nodes"]], [(0, 1), (1, 3), (3, 4)])
        check = self.call("/api/check", {"profile": profile})
        self.assertEqual((check["errors"], check["persistent"]), (0, True))
        self.assertEqual([(build["board"], build["job"]) for build in check["builds"]][:5],
                         [("f767", "head"), ("h563", "worker"), ("mcxn", "worker"), ("c6", "source"), ("psoc", "source")])

        saved = self.call("/api/profiles", {"profile": profile})
        self.assertEqual(saved["file"], "My_rebuild.json")
        self.assertEqual(self.call("/api/profiles/My_rebuild.json")["profile"]["nodes"][2]["board"], "mcxn")
        self.assertIn("My_rebuild.json", [entry["file"] for entry in self.call("/api/profiles")["saved"]])
        self.assertEqual(self.call("/api/profiles", {"profile": profile, "file": "My_rebuild.json", "overwrite": False})["http"], 400)
        self.assertIn("trash", self.call("/api/profiles/My_rebuild.json", method="DELETE")["moved_to"])
        self.assertEqual(self.call("/api/profiles/My_rebuild.json")["http"], 400)

    def test_models_defined_loaded_and_downloaded(self):
        profile = self.example()
        conv = self.call("/api/models/define", {"definition": {"kind": "conv"}, "profile": profile})
        self.assertEqual(conv["http"], 400)  # a convolution reads the samples
        profile["input"]["kind"] = "samples"
        conv = self.call("/api/models/define", {"definition": {"kind": "conv", "filters": 4}, "profile": profile})
        self.assertEqual((conv["model"]["description"]["inputs"], conv["suggested_training"]["clip_norm"]), (200, 1.0))
        identifier = conv["model"]["id"]
        self.assertIn(identifier, [model["id"] for model in self.call("/api/models")])
        meta = self.call(f"/api/models/{identifier}")
        self.assertEqual(meta["definition"]["filters"], 4)
        self.assertEqual([entry["id"] for entry in meta["related"]], [identifier])
        model = self.call(f"/api/models/{identifier}/model.hex", raw=True)
        trainable = self.call(f"/api/models/{identifier}/model_trainable.hex", raw=True)
        self.assertEqual(len(trainable), meta["description"]["trainable_bytes"])
        self.assertEqual(self.call(f"/api/models/{identifier}/other.bin")["http"], 400)

        # The same two files given to the page: the same model. Other weights: a model beside it.
        uploaded = self.call("/api/models", {"name": "again", "model": base64.b64encode(model).decode(), "trainable": base64.b64encode(trainable).decode()})
        self.assertEqual(uploaded["id"], identifier)
        other = self.call("/api/models", {"name": "other weights", "model": base64.b64encode(model).decode(),
                                          "trainable": base64.b64encode(bytes(byte ^ 1 for byte in trainable)).decode()})
        self.assertEqual(other["origin"], {"kind": "uploaded"})
        self.assertEqual(len(self.call(f"/api/models/{identifier}")["related"]), 2)
        self.assertEqual(self.call("/api/models", {"name": "junk", "model": "!!", "trainable": "!!"})["http"], 400)
        self.assertEqual(self.call("/api/models", {"name": "junk", "model": base64.b64encode(b"junk").decode(), "trainable": base64.b64encode(b"junk").decode()})["http"], 400)

        paths = [entry["path"] for entry in self.call("/api/repo-models")]
        self.assertIn("examples/gestures/codecell_c6", paths)
        self.assertEqual(self.call("/api/models/import", {"path": "examples/gestures/motion6"})["description"]["inputs"], 12)
        self.assertEqual(self.call("/api/models/import", {"path": "../.."})["http"], 400)

    def test_a_model_layer_by_layer(self):
        profile = self.example()  # the CodeCell C6 with its 8 channels as statistics: 16 inputs, 3 classes
        definition = {"kind": "layers", "seed": 2, "layers": [{"type": "Linear", "units": 24}, {"type": "Tanh"}, {"type": "Linear", "units": 3},
                                                              {"type": "Softmax"}]}
        preview = self.call("/api/models/preview", {"definition": definition, "profile": profile})
        self.assertEqual(preview["errors"], [])
        self.assertEqual((preview["inputs"], preview["parameters"], preview["family"]), (16, 16 * 24 + 24 + 24 * 3 + 3, "mlp/statistics"))
        self.assertEqual([row["output"] for row in preview["layers"]], [[24], [24], [3], [3]])
        self.assertNotIn(preview["name"], [model["name"] for model in self.call("/api/models")])  # looking at a definition stores nothing

        # A layer that does not fit is named with its place; such a definition makes no model.
        wrong = json.loads(json.dumps(definition))
        wrong["layers"][2]["units"] = 4
        self.assertEqual(self.call("/api/models/preview", {"definition": wrong, "profile": profile})["errors"][0]["layer"], 2)
        refused = self.call("/api/models/define", {"definition": wrong, "profile": profile})
        self.assertEqual(refused["http"], 400)
        self.assertIn("the profile has 3 classes", refused["error"])
        self.assertEqual(self.call("/api/models/preview", {"definition": {"kind": "layers", "layers": [{"type": "Pool"}]}, "profile": profile})["http"], 400)
        without_sources = dict(profile, sources=[])
        self.assertIn("choose the data sources", self.call("/api/models/preview", {"definition": definition, "profile": without_sources})["error"])

        made = self.call("/api/models/define", {"definition": definition, "profile": profile})
        self.assertEqual(made["model"]["name"], "Linear(16, 24), Tanh, Linear(24, 3), Softmax")
        self.assertEqual((made["family"], made["model"]["layer_family"]), ("mlp/statistics", "mlp"))
        self.assertEqual(made["model"]["editable_layers"], definition["layers"])  # as defined: to change one of them and create again
        # One layer changed is another model; the layers of the model the repository ships can be changed too.
        definition["layers"][0]["units"] = 12
        other = self.call("/api/models/define", {"definition": definition, "profile": profile})
        self.assertNotEqual(other["model"]["id"].split("-")[0], made["model"]["id"].split("-")[0])
        shipped = self.call(f"/api/models/{profile['model']['id']}")
        self.assertEqual(shipped["editable_layers"], [{"type": "Linear", "units": 16}, {"type": "ReLU"}, {"type": "Linear", "units": 3}, {"type": "Softmax"}])
        self.assertEqual(self.call("/api/check", {"profile": profile})["model"]["editable_layers"], shipped["editable_layers"])

    def test_a_deploy_takes_the_profile_the_page_shows(self):
        started = []
        dashboard = self.dashboard
        original_start, original_availability = dashboard.deploys.start, dashboard.availability
        self.addCleanup(lambda: (setattr(dashboard.deploys, "start", original_start), setattr(dashboard, "availability", original_availability)))
        dashboard.deploys.start = lambda path, profile, options: started.append((path, profile["name"], options)) or f"run-{len(started)}"
        dashboard.availability = lambda: ({}, {})  # no board is connected, whatever is on this PC's USB ports

        profile = self.example()
        profile["name"] = "Deploy me"
        profile["sinks"] = []
        saved_before = len(self.call("/api/profiles")["saved"])
        # A profile that was never saved: stored under a name made from its own, and the run reads that file.
        answer = self.call("/api/deploys", {"profile": profile, "build_only": True})
        self.assertEqual((answer["id"], answer["file"]), ("run-1", "Deploy_me.json"))
        self.assertTrue(started[0][0].endswith(os.path.join("profiles", "Deploy_me.json")))
        self.assertTrue(started[0][2]["build_only"])
        self.assertEqual(self.call("/api/profiles/Deploy_me.json")["profile"]["name"], "Deploy me")
        self.assertIn("saved", answer["profile"])
        # The same profile once more finds its file again; another one of the same name gets a file of its own.
        self.assertEqual(self.call("/api/deploys", {"profile": profile, "build_only": True})["file"], "Deploy_me.json")
        profile["notes"] = "another profile with the same name"
        self.assertEqual(self.call("/api/deploys", {"profile": profile, "build_only": True})["file"], "Deploy_me_2.json")
        # A profile with a file: what the page changed is saved to it.
        profile["notes"] = "changed on the page"
        self.assertEqual(self.call("/api/deploys", {"profile": profile, "file": "Deploy_me.json", "build_only": True})["file"], "Deploy_me.json")
        self.assertEqual(self.call("/api/profiles/Deploy_me.json")["profile"]["notes"], "changed on the page")
        self.assertEqual(len(self.call("/api/profiles")["saved"]), saved_before + 2)

        # A profile with errors is neither saved nor built.
        broken = json.loads(json.dumps(profile))
        broken["name"] = "Broken"
        broken["classes"].append("Drehen")
        refused = self.call("/api/deploys", {"profile": broken, "build_only": True})
        self.assertEqual(refused["http"], 400)
        self.assertIn("errors", refused["error"])
        self.assertNotIn("Broken.json", [entry["file"] for entry in self.call("/api/profiles")["saved"]])
        self.assertEqual(len(started), 4)

        # Flashing needs the boards: here none is connected, and the answer names the one that is missing.
        self.assertEqual(self.call("/api/check", {"profile": profile})["connected"], {"missing": ["c6"], "not_flashable": []})
        refused = self.call("/api/deploys", {"profile": profile, "file": "Deploy_me.json", "confirm": True})
        self.assertEqual(refused["http"], 400)
        self.assertIn("c6: not connected", refused["error"])
        # In the network, but not on a USB port of this PC: it cannot be flashed from here.
        dashboard.availability = lambda: ({"c6": {"online": True, "usb": False, "ip": "10.42.1.9"}}, {})
        self.assertEqual(self.call("/api/check", {"profile": profile})["connected"], {"missing": [], "not_flashable": ["c6"]})
        self.assertEqual(self.call("/api/deploys", {"profile": profile, "file": "Deploy_me.json", "confirm": True})["http"], 400)
        # Connected: the run starts. A sink that is not connected stops it only when the sinks are flashed too.
        dashboard.availability = lambda: ({"c6": {"online": True, "usb": True, "ip": "10.42.1.9"}}, {})
        self.assertEqual(self.call("/api/check", {"profile": profile})["connected"], {"missing": [], "not_flashable": []})
        self.assertEqual(self.call("/api/deploys", {"profile": profile, "file": "Deploy_me.json", "confirm": True})["id"], "run-5")
        self.assertFalse(started[-1][2]["build_only"])
        profile["sinks"] = [{"board": "mcb", "kind": "mcbstm32f200"}]
        self.assertEqual(self.call("/api/check", {"profile": profile})["connected"]["missing"], ["mcb"])
        self.assertEqual(self.call("/api/deploys", {"profile": profile, "file": "Deploy_me.json", "confirm": True})["id"], "run-6")
        refused = self.call("/api/deploys", {"profile": profile, "file": "Deploy_me.json", "confirm": True, "sinks": True})
        self.assertIn("mcb: not connected", refused["error"])
        self.assertEqual(len(started), 6)

    def test_what_the_displays_show(self):
        lab = self.dashboard.lab
        with lab.lock:
            lab.results.clear()
            lab.on_status("Verbund: bereit".encode(), "10.42.1.241")
            lab.on_status("class\t\tKippen\t93".encode(), "10.42.1.241")
        state = self.call("/api/state")
        self.assertEqual(state["display"]["rows"], ["Kippen", "93 %"])
        self.assertEqual(state["display"]["results"][0]["from"], "10.42.1.241")
        self.assertEqual([line["text"] for line in state["status_lines"]][-1], "Verbund: bereit")  # the result is not a status line
        with lab.lock:
            lab.on_status("class\tc6\tRuhe\t80\nQuelle c6: sendet".encode(), "10.42.1.241")  # one datagram, a result and a status line
        live = self.call("/api/live")
        self.assertEqual(live["display"]["rows"], ["Kippen 93 %", "c6: Ruhe 80 %"])
        self.assertEqual(live["status_lines"][-1]["text"], "Quelle c6: sendet")
        with lab.lock:  # ten seconds without news: the displays forget the class, and so does the page
            for result in lab.results.values():
                result["time"] -= 11.0
        self.assertEqual(self.call("/api/state")["display"], {"results": [], "rows": []})

    def test_what_is_refused(self):
        self.assertEqual(self.call("/api/check", {"profile": {"format": "something"}})["http"], 400)
        self.assertEqual(self.call("/api/nothing")["http"], 404)
        self.assertEqual(self.call("/api/profiles/..%2Fx.json")["http"], 400)
        profile = self.example()
        saved = self.call("/api/profiles", {"profile": profile, "file": "to_deploy.json"})
        self.assertIn("confirmation", self.call("/api/deploys", {"file": saved["file"]})["error"])  # flashing needs "confirm": true
        self.assertEqual(self.call("/api/deploys", {"file": "never_saved.json", "build_only": True})["http"], 400)
        profile["classes"].append("Drehen")  # the model has three outputs
        self.call("/api/profiles", {"profile": profile, "file": "broken.json"})
        self.assertIn("errors", self.call("/api/deploys", {"file": "broken.json", "build_only": True})["error"])
        self.assertEqual(self.call("/api/deploys"), [])
        self.assertEqual(self.call("/api/live/steps", {"guided": True})["http"], 400)  # no session
        self.assertFalse(self.call("/api/live")["open"])

    def test_requests_on_one_connection(self):
        # The page keeps its connection (HTTP/1.1). A request whose body the server has no use for must not leave
        # that body on the connection: it would be read as the start of the next request.
        import http.client
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=10)
        self.addCleanup(connection.close)

        def ask(method, path, body=None):
            connection.request(method, path, body=body, headers={"Content-Type": "application/json"} if body is not None else {})
            response = connection.getresponse()
            return response.status, json.loads(response.read())

        self.assertEqual(ask("POST", "/api/live/close", "{}"), (200, {"closed": True}))  # the body is not looked at
        self.assertEqual(ask("GET", "/api/live")[0], 200)
        self.assertEqual(ask("POST", "/api/deploys/20000101-000000-none/stop", json.dumps({"why": "x" * 2000}))[0], 400)  # no such run
        self.assertEqual(ask("GET", "/api/deploys"), (200, []))
        self.assertEqual(ask("DELETE", "/api/profiles/none.json", "{}")[0], 400)
        status, state = ask("GET", "/api/state")
        self.assertEqual((status, state["defaults"]["format"]), (200, profiles.FORMAT))

    def test_answers_on_a_kept_connection_do_not_wait(self):
        # The headers and the body of an answer, written one after the other onto a kept connection, met Nagle's
        # algorithm and the client's delayed acknowledgement: 44 ms for every answer, whatever it took to make.
        import http.client
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=10)
        self.addCleanup(connection.close)
        connection.request("GET", "/api/deploys")
        connection.getresponse().read()
        started = time.monotonic()
        for _ in range(12):
            connection.request("GET", "/api/deploys")
            response = connection.getresponse()
            self.assertEqual((response.status, response.read()), (200, b"[]"))
        self.assertLess(time.monotonic() - started, 0.3)  # 12 answers; with the wait they took 0.53 s

    def test_the_boards_are_looked_for_once_a_second(self):
        # The page asks for the state and for the checks of its profile several times a second while somebody
        # works on it; finding the boards reads some 200 files, so what was found is kept for a second.
        dashboard = self.dashboard
        looked = []
        original = demo_dashboard.control.Dashboard.availability
        self.addCleanup(setattr, demo_dashboard.control.Dashboard, "availability", original)
        demo_dashboard.control.Dashboard.availability = lambda _self: (looked.append(1), ({}, {}))[1]
        dashboard.found = None
        profile = self.example()
        self.call("/api/state")
        self.call("/api/check", {"profile": profile})
        self.call("/api/state")
        self.assertEqual(len(looked), 1)
        # Somebody who wants to talk to the boards gets them looked for now.
        self.assertIn("not in the network", self.call("/api/live/open", {"profile": profile})["error"])
        self.assertEqual(len(looked), 2)
        dashboard.found = (time.monotonic() - 2.0, ({}, {}))  # what was found two seconds ago is too old
        self.call("/api/state")
        self.assertEqual(len(looked), 3)
        dashboard.found = None

    def test_the_page_and_its_stylesheets(self):
        self.assertIn(b"<title>Edgeist Demos</title>", self.call("/", raw=True))
        self.assertIn(b"renderLive", self.call("/app.js", raw=True))
        self.assertIn(b"--panel", self.call("/control.css", raw=True))  # the control dashboard's, served from its folder
        for path in ("/../demo_dashboard.py", "/%2e%2e/profiles.py", "/missing.js"):
            with self.assertRaises(urllib.error.HTTPError):
                urllib.request.urlopen(self.base + path, timeout=10)

    def test_a_session_with_the_head_and_its_weights(self):
        profile = self.example()
        meta = self.call(f"/api/models/{profile['model']['id']}")
        factory = self.call(f"/api/models/{meta['id']}/model_trainable.hex", raw=True)
        node = FakeNode(model=meta["id"].split("-")[0], factory=factory, blocks=[(block["offset"], block["bytes"]) for block in meta["description"]["blocks"]],
                        local=True)
        port = link.COMMAND_PORT
        link.COMMAND_PORT = node.port
        try:
            self.assertIn("not in the network", self.call("/api/live/open", {"profile": profile})["error"])
            # The board announces itself (as the dashboard hears it on UDP 7007).
            with self.dashboard.lab.lock:
                self.dashboard.lab.announced[C6_MAC] = {"board": "CODECELL-C6", "ip": "127.0.0.1", "mac": C6_MAC, "via": "dhcp", "link": "wlan",
                                                        "first_seen": time.time(), "last_seen": time.time() + 3600, "count": 3}
            self.assertEqual(self.call("/api/live/open", {"profile": profile}), {"address": "127.0.0.1"})
            end = time.monotonic() + 8
            live = self.call("/api/live")
            while time.monotonic() < end and not (live["session"]["info"] and live["session"]["streams"]):
                time.sleep(0.05)
                live = self.call("/api/live")
            self.assertEqual((live["profile"], live["classes"], live["matches"]["problems"]), (profile["name"], profile["classes"], []))
            self.assertEqual(live["session"]["info"]["role"], "alone")
            # Nothing was taught yet: the book of this head and model is empty, connected or not.
            self.assertEqual((live["recorded"]["measurements"], live["recorded"]["file"]), (0, f"c6-{meta['id'].split('-')[0]}.json"))
            self.assertEqual(self.call("/api/check", {"profile": profile})["recorded"]["measurements"], 0)

            # One class taught and checked with the times the page has now, then saved.
            queued = self.call("/api/live/steps", {"steps": [{"kind": "teach", "class": 1}, {"kind": "check", "class": 1}, {"kind": "save"}],
                                                   "session": {"teach_seconds": 1, "check_seconds": 1, "countdown_seconds": 0}})
            self.assertEqual(queued, {"queued": 3})
            end = time.monotonic() + 15
            while time.monotonic() < end and self.call("/api/live")["session"]["busy"]:
                time.sleep(0.05)
            results = self.call("/api/live")["session"]["results"]
            self.assertEqual([result["kind"] for result in results], ["teach", "check", "save"])
            self.assertGreater(results[0]["windows"], 5)
            self.assertEqual(results[1]["right"], results[1]["windows"])
            self.assertEqual(results[2]["answer"], "ok saved generation 1")
            # The steps were said to the network as status lines (for the dashboards; the displays show the class only).
            self.assertEqual(self.said[-3:], ["Anlernen: Kippen", "Prüfen: Kippen", "Gespeichert"])

            # What was taught is in the book, with the head's numbers and the channels as the profile names them.
            live = self.call("/api/live")
            self.assertTrue(live["session"]["counts_measurements"])
            recorded = live["recorded"]
            self.assertEqual((recorded["measurements"], recorded["unsaved"], recorded["estimated"], recorded["head"]), (1, 0, 0, "c6"))
            entry = recorded["list"][0]
            self.assertEqual((entry["number"], entry["name"], entry["counted"], entry["saved"], entry["windows"]), (1, "Kippen", "head", True, results[0]["windows"]))
            self.assertEqual(entry["samples"], entry["windows"] * FakeNode.HOP)
            self.assertEqual((recorded["longest"]["number"], recorded["shortest"]["number"]), (1, 1))
            channels = recorded["classes"][0]["channels"]
            self.assertEqual([(channel["name"], channel["unit"]) for channel in channels],
                             [("accel_x", "m/s2"), ("accel_y", "m/s2"), ("accel_z", "m/s2"), ("gyro_x", "rad/s"), ("gyro_y", "rad/s"), ("gyro_z", "rad/s"),
                              ("light", "lux"), ("proximity", "counts")])
            self.assertEqual((round(channels[2]["mean"], 5), channels[2]["dev"], channels[2]["samples"]), (1.2, 0.5, entry["samples"]))
            # The page shows the same book when it is not connected (the checks of the profile bring it along) ...
            self.assertEqual(self.call("/api/check", {"profile": profile})["recorded"]["list"], recorded["list"])
            self.assertTrue(os.path.exists(os.path.join(self.directory.name, "recordings", recorded["file"])))
            # ... and a profile with another head has another one.
            other_head = json.loads(json.dumps(profile))
            other_head["nodes"][0].update(board="psoc", kind="psoc-edge-e84-ai")
            self.assertEqual(self.call("/api/check", {"profile": other_head})["recorded"]["measurements"], 0)
            self.assertEqual(self.call("/api/live/steps", {"steps": [{"kind": "teach", "class": 9}]})["http"], 400)
            self.assertEqual(self.call("/api/live/steps", {"steps": [{"kind": "dance"}]})["http"], 400)

            # What it learned, read from the board and kept as a model beside the one that was flashed.
            collected = self.call("/api/weights/collect", {"profile": profile})
            self.assertFalse(collected["same_as_flashed"])
            self.assertEqual(collected["model"]["parent"], meta["id"])
            self.assertEqual(collected["model"]["origin"]["kind"], "collected")
            self.assertEqual(collected["model"]["id"].split("-")[0], meta["id"].split("-")[0])
            self.assertEqual([(block["layer"], block["part"], block["count"]) for block in collected["blocks"]],
                             [(0, "weights", 256), (0, "bias", 16), (2, "weights", 48), (2, "bias", 3)])
            self.assertGreater(collected["blocks"][0]["changed"], 0)
            self.assertEqual(collected["nodes"][0]["generation"], 1)
            self.assertTrue(collected["persistent"])
            trained = self.call(f"/api/models/{collected['model']['id']}/model_trainable.hex", raw=True)
            self.assertEqual(trained, bytes(node.weights))
            self.assertEqual(len(self.call(f"/api/models/{meta['id']}")["related"]), 2)
            # A deploy with these weights is a deploy of the same model image; other models are refused.
            self.call("/api/profiles", {"profile": profile, "file": "session.json"})
            other = self.call("/api/models/import", {"path": "examples/gestures/motion6"})
            self.assertIn("another model", self.call("/api/deploys", {"file": "session.json", "build_only": True, "model": other["id"]})["error"])

            # The book is emptied by hand: the weights on the board stay, their record goes.
            before = bytes(node.weights)
            cleared = self.call("/api/recorded/clear", {"profile": profile})
            self.assertEqual((cleared["cleared"], cleared["recorded"]["measurements"]), (1, 0))
            self.assertIn("1 measurement taken out of the book: emptied on the page", cleared["recorded"]["notes"][-1]["text"])
            self.assertEqual(self.call("/api/live")["recorded"]["measurements"], 0)
            self.assertEqual(bytes(node.weights), before)
            self.assertEqual(self.call("/api/recorded/clear", {"profile": {"format": profiles.FORMAT}})["http"], 400)

            # Another profile on the same board: the page says that the board runs something else.
            wrong = json.loads(json.dumps(profile))
            wrong["classes"] = ["a", "b"]
            self.call("/api/live/open", {"profile": wrong})
            end = time.monotonic() + 8
            live = self.call("/api/live")
            while time.monotonic() < end and not live["session"]["info"]:
                time.sleep(0.05)
                live = self.call("/api/live")
            self.assertIn("the board knows 3 classes, the profile 2", live["matches"]["problems"])
            self.assertEqual(self.call("/api/live/close", {}), {"closed": True})
            self.assertFalse(self.call("/api/live")["open"])
        finally:
            link.COMMAND_PORT = port
            self.dashboard.close_session()
            node.close()
            with self.dashboard.lab.lock:
                self.dashboard.lab.announced.pop(C6_MAC, None)


class Deploy(unittest.TestCase):
    def test_the_book_starts_anew_with_the_factory_weights(self):
        with tempfile.TemporaryDirectory() as data:
            book = recordings.Recordings(data, "c6", "e11100cf-80d71958")
            taught = {"class": 1, "name": "Kippen", "seconds": 15.0, "samples": 375, "windows": 30, "counted": "head", "channels": []}
            book.add(taught, updates=6)
            # Weights that were collected after a training and flashed as the firmware's own still hold what the book says.
            self.assertEqual(deploy.empty_the_book(data, "c6", {"id": "e11100cf-c30b72d6", "origin": {"kind": "collected"}}), 0)
            self.assertEqual(book.summary()["measurements"], 1)
            # The model as it was defined or loaded: the nodes start from weights that have seen nothing.
            self.assertEqual(deploy.empty_the_book(data, "c6", {"id": "e11100cf-80d71958", "origin": {"kind": "defined"}}), 1)
            summary = book.summary()
            self.assertEqual(summary["measurements"], 0)
            self.assertIn("the nodes were flashed and started from the factory weights of their firmware", summary["notes"][-1]["text"])
            self.assertEqual(deploy.empty_the_book(data, "c6", {"id": "e11100cf-80d71958"}), 0)  # nothing left to take out

    """The parts of deploy.py that touch no board."""

    def test_what_a_board_must_say_once_it_runs_its_build(self):
        head = {"job": "head", "node": 0, "settings": {}}
        self.assertEqual(deploy.expected_info(head, "1afd1a12-538d5d95"), {"role": "head", "node": 0, "model": "1afd1a12"})
        source = {"job": "source", "node": None, "settings": {"EDGEIST_BOARD_SENSOR_NAME": "psoc"}}
        self.assertEqual(deploy.expected_info(source, "1afd1a12-538d5d95"), {"role": "source", "name": "psoc"})
        self.assertTrue(deploy.matches({"role": "head", "node": 0, "model": "1afd1a12", "generation": 4}, deploy.expected_info(head, "1afd1a12-538d5d95")))
        self.assertFalse(deploy.matches({"role": "head", "node": 0, "model": "e11100cf"}, deploy.expected_info(head, "1afd1a12-538d5d95")))  # the old firmware
        self.assertFalse(deploy.matches({"role": "alone", "node": 0, "model": "1afd1a12"}, deploy.expected_info(head, "1afd1a12-538d5d95")))

    def test_where_a_board_with_a_lease_is(self):
        c6 = {"name": "c6", "board": "codecell-c6", "mac": C6_MAC}
        seen = [{"board": "CODECELL-C6", "ip": "10.42.1.9", "mac": C6_MAC}, {"board": "CODECELL-C6", "ip": "10.42.1.77", "mac": "cc:ba:97:00:00:01"},
                {"board": "KIT_PSE84_AI", "ip": "10.42.1.54", "mac": "b0:65:3a:00:00:84"}]
        self.assertEqual(deploy.announced_address(c6, seen), "10.42.1.9")
        self.assertIsNone(deploy.announced_address(c6, seen[1:]))  # another board of its kind is not it
        self.assertEqual(deploy.announced_address({"name": "psoc", "board": "psoc-edge-e84-ai"}, seen), "10.42.1.54")  # the only one of its kind
        self.assertIsNone(deploy.announced_address({"name": "c6", "board": "codecell-c6"}, seen))  # two of a kind and no MAC to tell them apart

    def test_the_names_of_the_classes_as_a_file(self):
        with tempfile.TemporaryDirectory() as data:
            path = deploy.labels_file(data, ["Ruhe", "Kippen", "Schütteln"])
            with open(path, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "Ruhe\nKippen\nSchütteln\n")
            self.assertEqual(deploy.labels_file(data, ["Ruhe", "Kippen", "Schütteln"]), path)  # the same names: the same file
            self.assertNotEqual(deploy.labels_file(data, ["Ruhe", "Kippen"]), path)

    def test_a_run_whose_process_is_gone(self):
        with tempfile.TemporaryDirectory() as data:
            deploys = demo_dashboard.Deploys(data, helpers.HOST_BUILD)
            self.assertEqual((deploys.list(), deploys.active()), ([], None))
            run = os.path.join(deploys.directory, "20261125-120000-test")
            os.makedirs(run)
            with open(os.path.join(run, "state.json"), "w", encoding="utf-8") as handle:
                json.dump({"profile": "test", "phase": "flashing", "pid": 2 ** 22 - 5, "boards": []}, handle)
            self.assertEqual(deploys.state("20261125-120000-test")["phase"], "lost")
            self.assertIsNone(deploys.active())
            with open(os.path.join(run, "state.json"), "w", encoding="utf-8") as handle:
                json.dump({"profile": "test", "phase": "done", "pid": 1, "boards": []}, handle)
            self.assertEqual([(entry["id"], entry["phase"]) for entry in deploys.list()], [("20261125-120000-test", "done")])
            for bad in ("../x", ".hidden", "nothing"):
                with self.assertRaises(profiles.ProfileError):
                    deploys.state(bad)

    @unittest.skipUnless(helpers.have_exporter(), "NumPy and nmcm/common are needed")
    def test_a_profile_is_made_ready_as_the_page_checks_it(self):
        if helpers.planner() is None:
            self.skipTest("the host build (build/host-release) is needed")
        with tempfile.TemporaryDirectory() as data, open(os.path.join(helpers.EXAMPLES, "s1_raw_three_nodes.json"), encoding="utf-8") as handle:
            profile = profiles.validate(json.load(handle))
            ready = deploy.prepare(profile, data, helpers.LAB, helpers.HOST_BUILD)
            self.assertEqual(ready["check"]["errors"], 0)
            self.assertTrue(ready["check"]["persistent"])
            self.assertEqual(len(ready["plan"]["nodes"]), 3)
            self.assertTrue(all(os.path.exists(path) for path in ready["files"]))
            self.assertEqual(ready["meta"]["origin"]["path"], "examples/gestures/motion6")


if __name__ == "__main__":
    unittest.main()
