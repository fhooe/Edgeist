"""The checks of a profile against the boards of the lab file and its model, and what is built for each board."""

import copy
import json
import os
import tempfile
import unittest

import helpers
import models
import profile_checks
import profiles


def lab():
    with open(helpers.LAB, encoding="utf-8") as handle:
        document = json.load(handle)
    return document, {entry["name"]: entry for entry in document["boards"]}


class Rules(unittest.TestCase):
    """Rules that need no model file: where a board keeps its checkpoints, how numbers and divisions are written."""

    def test_where_a_board_keeps_its_checkpoints(self):
        # Half of the region is one slot; header and marker take at most 128 bytes of it.
        linker = profile_checks.checkpoint_capacity("nucleo-h563zi")
        self.assertEqual((linker["region"], linker["bytes"]), (128 * 1024, 64 * 1024 - 128))
        self.assertTrue(linker["source"]["path"].endswith(".ld"))
        self.assertEqual(profile_checks.checkpoint_capacity("nucleo-f767zi")["bytes"], 256 * 1024 - 128)
        partition = profile_checks.checkpoint_capacity("codecell-c6")
        self.assertEqual((partition["region"], partition["bytes"]), (1024 * 1024, 512 * 1024 - 128))
        self.assertTrue(partition["source"]["path"].endswith("partitions.csv"))
        self.assertEqual(profile_checks.checkpoint_capacity("heltec-wifi-kit-8")["bytes"], 64 * 1024 - 128)
        self.assertIsNone(profile_checks.checkpoint_capacity("raspberry-pi-zero-w")["bytes"])  # a file of the operating system
        # Every board of the lab file has a place for its checkpoints that this module finds.
        for entry in lab()[1].values():
            directory = profile_checks.cluster_test.board_dir(entry)
            if directory != "raspberry-pi-zero-w":
                self.assertGreater(profile_checks.checkpoint_capacity(directory)["bytes"], 0, directory)

    def test_numbers_as_the_configuration_header_takes_them(self):
        self.assertEqual([profile_checks.decimal(value) for value in (0.2, 1, 0, 0.05, 1.5e-3, 10)], ["0.2", "1.0", "0.0", "0.05", "0.0015", "10.0"])

    def test_layers_divided_on_the_cuts_of_the_model(self):
        mlp = {"layers": [{}] * 4, "cuts": [1, 2, 3]}
        self.assertEqual(profile_checks.even_division(mlp, 1), [(0, 4)])
        self.assertEqual(profile_checks.even_division(mlp, 2), [(0, 2), (2, 4)])
        self.assertEqual(profile_checks.even_division(mlp, 3), [(0, 1), (1, 3), (3, 4)])  # the cuts nearest to 4/3 and 8/3
        self.assertEqual(profile_checks.even_division(mlp, 4), [(0, 1), (1, 2), (2, 3), (3, 4)])
        skip = {"layers": [{}] * 10, "cuts": [4, 9]}  # a model that can be cut in two places only
        self.assertEqual(profile_checks.even_division(skip, 2), [(0, 4), (4, 10)])
        self.assertEqual(profile_checks.even_division(skip, 3), [(0, 4), (4, 9), (9, 10)])
        self.assertEqual(len(profile_checks.even_division(skip, 4)), 3)  # no fourth part: the caller says so


@unittest.skipUnless(helpers.have_exporter(), "NumPy and nmcm/common are needed to write a model")
class Profiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.planner = helpers.planner()
        cls.directory = tempfile.TemporaryDirectory()
        if cls.planner is not None:
            cls.store = models.Models(cls.directory.name, lambda model, trainable: cls.planner.run("describe", model, trainable))
        cls.lab_file, cls.lab = lab()
        cls.everything = {name: {"online": True, "usb": True, "ip": "10.42.1.1"} for name in cls.lab}

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def setUp(self):
        if self.planner is None:
            self.skipTest("the host build (build/host-release) is needed to plan a model")

    def example(self, file):
        with open(os.path.join(helpers.EXAMPLES, file), encoding="utf-8") as handle:
            return profiles.validate(json.load(handle))

    def check(self, profile, available=None):
        """As the dashboard checks: the model of the store, the plan of its division, the rules."""
        meta = self.store.resolve(profile["model"])
        description = meta["description"] if meta else None
        plan, plan_error = None, None
        if description and profile_checks.structure(profile, description, self.lab, profile_checks.control_checks.Findings()):
            files = self.store.files(meta["id"])
            try:
                plan = self.planner.run("plan", files[0], files[1], *profile_checks.planner_options(profile, description))
            except Exception as error:  # noqa: BLE001
                plan_error = str(error)
        result = profile_checks.evaluate(profile, description, plan, self.lab, self.everything if available is None else available, plan_error)
        result["description"], result["plan"] = description, plan
        return result

    def kinds(self, result, level="error"):
        return sorted({finding["kind"] for finding in result["findings"] if finding["level"] == level})

    def test_the_shipped_profiles_fit_their_boards(self):
        for file in sorted(os.listdir(helpers.EXAMPLES)):
            result = self.check(self.example(file))
            self.assertEqual(self.kinds(result), [], f"{file}: {[finding['message'] for finding in result['findings']]}")
            self.assertEqual(self.kinds(result, "warning"), [], file)
            self.assertTrue(result["persistent"], file)
            self.assertIn("persistent", self.kinds(result, "note"))
            for row in result["nodes"]:
                self.assertLess(row["ram"], row["ram_budget"], f"{file}: {row['board']}")
                self.assertTrue(row["keeps_weights"])

    def test_what_is_built_for_the_board_alone(self):
        profile = self.example("s1_c6.json")
        result = self.check(profile)
        built = profile_checks.builds(profile, result["description"], result["plan"], self.lab, {"model": "m", "trainable": "t", "labels": "l"}, self.lab_file)
        self.assertEqual([(entry["board"], entry["job"], entry["address"], entry["directory"]) for entry in built], [("c6", "alone", "dhcp", "c6-node")])
        settings = built[0]["settings"]
        self.assertEqual({key: settings[key] for key in ("EDGEIST_BOARD_APP", "EDGEIST_BOARD_SENSOR_ROLE", "EDGEIST_BOARD_PEERS", "EDGEIST_BOARD_USE_DHCP",
                                                         "EDGEIST_BOARD_SENSOR_SOURCES", "EDGEIST_BOARD_SENSOR_INPUT", "EDGEIST_BOARD_LEARNING_RATE",
                                                         "EDGEIST_BOARD_CLIP_NORM", "EDGEIST_ENABLE_TRAINING", "EDGEIST_BOARD_FROZEN_PREFIX")},
                         {"EDGEIST_BOARD_APP": "sensors", "EDGEIST_BOARD_SENSOR_ROLE": "node", "EDGEIST_BOARD_PEERS": "", "EDGEIST_BOARD_USE_DHCP": "ON",
                          "EDGEIST_BOARD_SENSOR_SOURCES": "local", "EDGEIST_BOARD_SENSOR_INPUT": "statistics", "EDGEIST_BOARD_LEARNING_RATE": "0.2",
                          "EDGEIST_BOARD_CLIP_NORM": "0.0", "EDGEIST_ENABLE_TRAINING": "ON", "EDGEIST_BOARD_FROZEN_PREFIX": "0"})
        self.assertEqual(settings["EDGEIST_BOARD_SENSOR_CHANNELS"], "accel_x,accel_y,accel_z,gyro_x,gyro_y,gyro_z,light,proximity")
        self.assertEqual(settings["EDGEIST_BOARD_SENSOR_REHEARSAL_BYTES"], str(3 * 32 * 16 * 4))  # 32 windows of 16 inputs for each of 3 classes
        self.assertEqual(int(settings["EDGEIST_BOARD_ARENA_BYTES"]) % 1024, 0)
        # With the sinks: their default firmware.
        with_sinks = profile_checks.builds(profile, result["description"], result["plan"], self.lab, {"model": "m", "trainable": "t", "labels": "l"},
                                           self.lab_file, with_sinks=True)
        self.assertEqual([(entry["board"], entry["job"], entry["settings"]["EDGEIST_BOARD_APP"]) for entry in with_sinks[1:]],
                         [("mcb", "sink", "default"), ("heltec", "sink", "default")])

    def test_what_is_built_for_a_cluster_with_sources(self):
        profile = self.example("s1_raw_three_nodes.json")
        result = self.check(profile)
        built = {entry["board"]: entry for entry in profile_checks.builds(profile, result["description"], result["plan"], self.lab,
                                                                          {"model": "m", "trainable": "t", "labels": "l"}, self.lab_file)}
        self.assertEqual([(name, entry["job"]) for name, entry in built.items()],
                         [("f767", "head"), ("h563", "worker"), ("mcxn", "worker"), ("c6", "source"), ("psoc", "source")])
        peers = "10.42.1.241:47000;10.42.1.240:47000;10.42.1.243:47000"
        for index, name in enumerate(("f767", "h563", "mcxn")):
            settings = built[name]["settings"]
            self.assertEqual((settings["EDGEIST_BOARD_PEERS"], settings["EDGEIST_BOARD_NODE_INDEX"], settings["EDGEIST_BOARD_SPLIT"]), (peers, str(index), "1;2"))
            self.assertEqual(built[name]["address"], peers.split(";")[index].split(":")[0])
            self.assertEqual(settings["EDGEIST_BOARD_GATEWAY"], "10.42.1.254")
        head = built["f767"]["settings"]
        self.assertEqual((head["EDGEIST_BOARD_SENSOR_SOURCES"], head["EDGEIST_BOARD_SENSOR_FUSION"], head["EDGEIST_BOARD_SENSOR_CHANNELS"]),
                         ("c6:6,psoc:6", "separate", ""))
        self.assertEqual(built["h563"]["settings"]["EDGEIST_BOARD_SENSOR_REHEARSAL_BYTES"], "0")  # a worker keeps no windows
        for name in ("c6", "psoc"):
            settings = built[name]["settings"]
            self.assertEqual((settings["EDGEIST_BOARD_SENSOR_ROLE"], settings["EDGEIST_BOARD_SENSOR_NAME"], settings["EDGEIST_BOARD_SENSOR_TARGET"]),
                             ("source", name, "10.42.1.241"))
            self.assertEqual(settings["EDGEIST_BOARD_SENSOR_CHANNELS"], "accel_x,accel_y,accel_z,gyro_x,gyro_y,gyro_z")
            self.assertEqual((built[name]["address"], built[name]["directory"]), ("dhcp", f"{name}-source"))
            self.assertNotIn("EDGEIST_BOARD_MODEL", settings)
        # The head alone, with sources that send to it: a fixed address, so that they find it.
        profile["nodes"] = [{"board": "f767", "kind": "nucleo-f767zi", "first": 0, "last": 4}]
        result = self.check(profile)
        alone = profile_checks.builds(profile, result["description"], result["plan"], self.lab, {"model": "m", "trainable": "t", "labels": "l"}, self.lab_file)[0]
        self.assertEqual((alone["job"], alone["address"], alone["settings"]["EDGEIST_BOARD_USE_DHCP"], alone["settings"]["EDGEIST_BOARD_STATIC_IP"]),
                         ("alone", "10.42.1.241", "OFF", "10.42.1.241"))

    def test_the_head_reads_its_own_sensors_and_takes_a_source(self):
        profile = self.example("s1_c6_psoc_split.json")
        profile["sources"].append({"board": "mcxn", "kind": "frdm-mcxn947", "channels": ["temperature"]})
        profile["model"] = {"id": self.store.define({"kind": "mlp"}, "statistics", 25, 9, 3)["model"]["id"]}
        result = self.check(profile)
        self.assertEqual(self.kinds(result), [])
        self.assertEqual((result["stream_channels"], result["expected_inputs"]), (9, 18))
        built = {entry["board"]: entry for entry in profile_checks.builds(profile, result["description"], result["plan"], self.lab,
                                                                          {"model": "m", "trainable": "t", "labels": "l"}, self.lab_file)}
        self.assertEqual(built["c6"]["settings"]["EDGEIST_BOARD_SENSOR_SOURCES"], "local,mcxn:1")
        self.assertEqual(built["c6"]["settings"]["EDGEIST_BOARD_SENSOR_NAME"], "c6")
        self.assertEqual((built["mcxn"]["job"], built["mcxn"]["settings"]["EDGEIST_BOARD_SENSOR_TARGET"]), ("source", "10.42.1.249"))

    def test_what_does_not_fit_is_said(self):
        good = self.example("s1_raw_three_nodes.json")

        def kinds(change, level="error"):
            profile = copy.deepcopy(good)
            change(profile)
            return self.kinds(self.check(profiles.validate(profile)), level)

        self.assertIn("no_source", kinds(lambda p: p.update(sources=[])))
        self.assertIn("no_node", kinds(lambda p: p.update(nodes=[])))
        self.assertIn("no_model", kinds(lambda p: p.update(model={})))
        self.assertIn("unknown_board", kinds(lambda p: p["nodes"][1].update(board="nobody")))
        self.assertIn("no_sensors", kinds(lambda p: p["sources"][0].update(board="lolin32")))
        self.assertIn("unknown_channel", kinds(lambda p: p["sources"][0]["channels"].append("pressure")))
        self.assertIn("no_channels", kinds(lambda p: p["sources"][0].update(channels=[])))
        self.assertIn("separate_channels", kinds(lambda p: p["sources"][1].update(channels=["accel_x"])))
        self.assertIn("model_inputs", kinds(lambda p: p.update(fusion="fused")))  # 12 channels side by side: 24 inputs, the model takes 12
        self.assertIn("model_inputs", kinds(lambda p: p["input"].update(kind="samples")))
        self.assertIn("model_outputs", kinds(lambda p: p["classes"].append("Drehen")))
        # One more class: the finding says what it means and what to do, not only that the numbers differ.
        grown = copy.deepcopy(good)
        grown["classes"].append("Drehen")
        said = next(finding["message"] for finding in self.check(profiles.validate(grown))["findings"] if finding["kind"] == "model_outputs")
        self.assertIn("The model has 3 outputs, the profile names 4 classes.", said)
        self.assertIn("create it again for 4 classes", said)
        self.assertIn("its weights then start anew", said)
        self.assertIn("two_jobs", kinds(lambda p: p["sources"].append({"board": "mcxn", "kind": "frdm-mcxn947", "channels": ["touch"]})))  # a worker as a source
        self.assertIn("two_jobs", kinds(lambda p: p["sinks"].append({"board": "h563", "kind": "nucleo-h563zi"})))
        self.assertIn("board_twice", kinds(lambda p: p["nodes"].append(dict(p["nodes"][0]))))
        self.assertIn("division", kinds(lambda p: p["nodes"][1].update(last=3)))
        self.assertIn("division", kinds(lambda p: p["nodes"][0].update(first=1)))
        self.assertIn("more_nodes_than_layers", kinds(lambda p: p.update(nodes=[{"board": name, "kind": "", "first": i, "last": i + 1}
                                                                                 for i, name in enumerate(("f767", "h563", "mcxn", "n657", "psoc"))], sources=[])))
        self.assertIn("frozen_prefix", kinds(lambda p: p["training"].update(mode="frozen_prefix", frozen_prefix=9)))
        self.assertIn("no_address", kinds(lambda p: p["nodes"][2].update(board="pi")))  # "ip": "auto" in the lab file
        self.assertIn("long_names", kinds(lambda p: p["classes"].__setitem__(0, "Ruhe auf dem Tisch"), "warning"))
        self.assertIn("inference_only", kinds(lambda p: p["training"].update(mode="inference"), "note"))
        self.assertIn("sink_without_display", kinds(lambda p: p["sinks"].append({"board": "lolin32", "kind": "wemos-lolin32"}), "warning"))

        # Where the boards are now: warnings, not errors.
        result = self.check(good, available={"f767": {"online": True, "usb": True, "ip": "10.42.1.241"}, "h563": {"online": False, "usb": False},
                                             "mcxn": {"online": True, "usb": False, "ip": "192.168.178.9"}})
        self.assertEqual(self.kinds(result), [])
        messages = " ".join(finding["message"] for finding in result["findings"] if finding["level"] == "warning")
        for expected in ("h563 (worker) is neither in the network nor on a USB port", "mcxn (worker) is not on a USB port", "different networks"):
            self.assertIn(expected, messages)

    def test_what_the_displays_get_of_a_profile(self):
        good = self.example("s1_raw_three_nodes.json")  # its sinks are the two boards with a display
        self.assertTrue(good["sinks"])

        def findings(change):
            profile = copy.deepcopy(good)
            change(profile)
            return {finding["kind"]: finding for finding in self.check(profiles.validate(profile))["findings"]}

        # A display shows the class and nothing else; a board flashed before this version has to be flashed once.
        self.assertIn("flash it once", findings(lambda p: None)["sink_firmware"]["message"])
        self.assertEqual(findings(lambda p: None)["sink_firmware"]["level"], "note")
        self.assertNotIn("sink_firmware", findings(lambda p: p.update(sinks=[])))
        # Names of up to 12 characters keep the letters of the smallest display large; that matters where a display is a sink.
        self.assertNotIn("long_names", findings(lambda p: p["classes"].__setitem__(0, "Zwölf Zeichn")))
        self.assertIn("large letters", findings(lambda p: p["classes"].__setitem__(0, "Dreizehn Zeic"))["long_names"]["message"])
        self.assertNotIn("long_names", findings(lambda p: (p["classes"].__setitem__(0, "Dreizehn Zeic"), p.update(sinks=[]))))
        # The line of a result carries 27 bytes of a name, whoever shows it.
        cut = findings(lambda p: (p["classes"].__setitem__(0, "Ä" * 14), p.update(sinks=[])))
        self.assertIn("first 27 bytes", cut["cut_names"]["message"])
        self.assertNotIn("long_names", cut)
        self.assertIn("nothing to show the class on", findings(lambda p: p["sinks"].append({"board": "lolin32", "kind": "wemos-lolin32"}))
                      ["sink_without_display"]["message"])

    def test_a_cut_must_be_one_of_the_model(self):
        profile = self.example("s1_c6_psoc_split.json")
        made = self.store.define({"kind": "gru"}, "samples", 25, 8, 3)
        profile["model"] = {"id": made["model"]["id"]}
        profile["input"]["kind"] = "samples"
        profile["training"].update(made["suggested_training"])
        profile["nodes"][0]["last"], profile["nodes"][1]["first"], profile["nodes"][1]["last"] = 1, 1, 3
        self.assertEqual(self.kinds(self.check(profile)), [])
        # A recurrent layer that is trained needs a BPTT window.
        profile["training"]["bptt_window"] = 0
        self.assertEqual(self.kinds(self.check(profile)), ["bptt"])
        profile["training"].update(mode="frozen_prefix", frozen_prefix=1)  # only the Linear behind it is trained: no gradient through the GRU
        self.assertEqual(self.kinds(self.check(profile)), [])

    def test_a_node_that_cannot_keep_the_weights(self):
        # 150 inputs and 128 hidden units: 78,860 bytes of weights. The slot of the NUCLEO-H563ZI holds 65,408.
        profile = self.example("s1_raw_three_nodes.json")
        profile["sources"] = profile["sources"][:1]
        profile["fusion"] = "fused"
        profile["input"]["kind"] = "samples"
        profile["nodes"] = [{"board": "f767", "kind": "nucleo-f767zi", "first": 0, "last": 2}, {"board": "h563", "kind": "nucleo-h563zi", "first": 2, "last": 4}]
        profile["model"] = {"id": self.store.define({"kind": "mlp", "hidden": [128]}, "samples", 25, 6, 3)["model"]["id"]}
        result = self.check(profile)
        self.assertEqual(self.kinds(result), [])
        self.assertFalse(result["persistent"])
        self.assertEqual([row["keeps_weights"] for row in result["nodes"]], [True, False])
        self.assertEqual(self.kinds(result, "warning"), ["not_persistent", "weights_menu"])
        message = next(finding["message"] for finding in result["findings"] if finding["kind"] == "not_persistent")
        self.assertIn("Node 1 (h563) cannot keep the trained weights", message)
        self.assertIn("65,408", message)
        self.assertIn("78,860", message)
        # Inference only: nothing to keep.
        profile["training"]["mode"] = "inference"
        result = self.check(profile)
        self.assertIsNone(result["persistent"])
        self.assertEqual(self.kinds(result, "warning"), [])

    def test_the_training_mode_as_the_firmware_takes_it(self):
        description = self.store.resolve({"path": "examples/gestures/codecell_c6"})["description"]
        training = dict(profiles.DEFAULT_TRAINING)
        self.assertEqual(profile_checks.frozen_prefix(training, description), 0)
        self.assertEqual(profile_checks.frozen_prefix(training | {"mode": "last_layer"}, description), 2)  # the second Linear
        self.assertEqual(profile_checks.frozen_prefix(training | {"mode": "frozen_prefix", "frozen_prefix": 1}, description), 1)
        profile = self.example("s1_c6_psoc_split.json")
        self.assertEqual(profile_checks.planner_options(profile, description), ["--mode", "full", "--optimizer", "sgd", "--bptt-window", "0", "--split", "2"])
        profile["training"]["mode"] = "last_layer"
        self.assertEqual(profile_checks.planner_options(profile, description)[:4], ["--mode", "frozen_prefix", "--frozen-prefix", "2"])
        profile["training"]["mode"] = "inference"
        profile["nodes"] = profile["nodes"][:1]
        self.assertEqual(profile_checks.planner_options(profile, description), ["--mode", "inference", "--optimizer", "sgd", "--bptt-window", "0", "--single"])
        self.assertEqual(profile_checks.rehearsal_bytes(profile, 16), 0)


if __name__ == "__main__":
    unittest.main()
