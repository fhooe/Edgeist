"""The sensor catalogue and the profile format: what a profile may say, what it means, how it is kept."""

import copy
import json
import os
import tempfile
import unittest

import helpers  # noqa: F401  (the paths)
import catalog
import profiles
from profiles import ProfileError

C6 = ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z", "light", "proximity"]


def example(file="s1_c6.json"):
    with open(os.path.join(helpers.EXAMPLES, file), encoding="utf-8") as handle:
        return json.load(handle)


class Catalog(unittest.TestCase):
    def test_the_sensors_of_the_boards_come_from_their_sources(self):
        boards = catalog.all_boards()
        self.assertEqual(sorted(boards), ["codecell-c6", "frdm-mcxn947", "psoc-edge-e84-ai"])
        self.assertEqual(catalog.channel_names("codecell-c6"), C6)
        self.assertEqual(len(catalog.channel_names("psoc-edge-e84-ai")), 16)
        self.assertEqual(catalog.channel_names("frdm-mcxn947"), ["temperature", "touch"])
        self.assertEqual(catalog.channel_names("nucleo-h563zi"), [])
        motion = boards["codecell-c6"][0]
        self.assertEqual((motion["id"], motion["part"]), ("motion", "BNO085"))
        self.assertEqual(motion["channels"][0], {"name": "accel_x", "unit": "m/s2", "scale": 9.81})
        self.assertTrue(motion["source"]["path"].endswith("boards/codecell-c6/board/sensors.c"))
        # A scale given by a #define of the file (TOUCH_SCALE).
        touch = boards["frdm-mcxn947"][1]["channels"][0]
        self.assertEqual((touch["name"], touch["scale"]), ("touch", 30.0))

    def test_every_table_has_a_part_and_every_part_a_table(self):
        for board, sensors in catalog.all_boards().items():
            tables = [sensor["id"] for sensor in sensors]
            self.assertEqual(sorted(tables), sorted(catalog.PARTS[board]), board)
            names = catalog.channel_names(board)
            self.assertEqual(len(names), len(set(names)), f"{board}: a channel name twice")
            self.assertLessEqual(len(names), catalog.MAX_CHANNELS)
            for name in names:
                self.assertRegex(name, profiles.CHANNEL_NAME)
        self.assertEqual(sorted(catalog.PARTS), sorted(catalog.all_boards()))

    def test_chosen_channels_in_the_order_of_the_board(self):
        self.assertEqual(catalog.in_board_order("codecell-c6", ["light", "gyro_z", "accel_x"]), ["accel_x", "gyro_z", "light"])


class Format(unittest.TestCase):
    def test_the_shipped_profiles_are_profiles(self):
        files = sorted(name for name in os.listdir(helpers.EXAMPLES) if name.endswith(".json"))
        self.assertGreaterEqual(len(files), 3)
        for file in files:
            profile = profiles.validate(example(file))
            self.assertEqual(profiles.validate(profile), profile, file)  # the normal form is stable
            self.assertTrue(profile["model"].get("path"), file)
            self.assertTrue(os.path.exists(os.path.join(helpers.ROOT, profile["model"]["path"], "model.hex")), file)

    def test_the_normal_form_has_every_field(self):
        profile = profiles.validate({"format": profiles.FORMAT, "version": 1, "name": "  small  ", "classes": ["a", " b "]})
        self.assertEqual(profile["name"], "small")
        self.assertEqual(profile["classes"], ["a", "b"])
        self.assertEqual(profile["training"], profiles.DEFAULT_TRAINING)
        self.assertEqual(profile["input"], profiles.DEFAULT_INPUT)
        self.assertEqual(profile["session"], profiles.DEFAULT_SESSION)
        self.assertEqual((profile["sources"], profile["nodes"], profile["sinks"], profile["fusion"]), ([], [], [], "fused"))
        self.assertEqual(profiles.validate(profiles.empty_profile())["name"], "New profile")

    def test_what_is_not_a_profile_is_refused(self):
        good = example()

        def broken(change):
            document = copy.deepcopy(good)
            change(document)
            with self.assertRaises(ProfileError):
                profiles.validate(document)

        for document in (None, [], {}, {"format": "edgeist-control-test", "version": 1, "name": "x"}):
            with self.assertRaises(ProfileError):
                profiles.validate(document)
        broken(lambda d: d.update(version=2))
        broken(lambda d: d.update(name=""))
        broken(lambda d: d.update(application="camera"))
        broken(lambda d: d.update(fusion="mixed"))
        broken(lambda d: d.update(classes=["only one"]))
        broken(lambda d: d.update(classes=["a", "two\nlines"]))
        broken(lambda d: d["input"].update(kind="spectrum"))
        broken(lambda d: d["input"].update(window=1))
        broken(lambda d: d["input"].update(window=2.5))
        broken(lambda d: d["sources"][0].update(channels=["accel_x", "accel_x"]))
        broken(lambda d: d["sources"][0].update(channels="accel_x"))
        broken(lambda d: d["sources"][0].update(board="a board"))
        broken(lambda d: d.update(sources=[d["sources"][0]] * 5))
        broken(lambda d: d["nodes"][0].update(first=-1))
        broken(lambda d: d["training"].update(mode="some"))
        broken(lambda d: d["training"].update(optimizer="rmsprop"))
        broken(lambda d: d["training"].update(learning_rate=0))
        broken(lambda d: d["training"].update(batch=True))
        broken(lambda d: d["session"].update(teach_seconds=0))
        broken(lambda d: d.update(model={"id": "not-an-id"}))
        broken(lambda d: d.update(model={"path": "/etc"}))
        broken(lambda d: d.update(model={"path": "../outside"}))

    def test_what_a_profile_means(self):
        alone = profiles.validate(example("s1_c6.json"))
        self.assertEqual(profiles.head(alone), "c6")
        self.assertTrue(profiles.is_local(alone, alone["sources"][0]))
        self.assertEqual(profiles.remote_sources(alone), [])
        self.assertEqual((profiles.stream_channels(alone), profiles.model_inputs(alone)), (8, 16))
        self.assertEqual(profiles.board_jobs(alone), {"c6": ["head", "source"], "mcb": ["sink"], "heltec": ["sink"]})

        raw = profiles.validate(example("s1_raw_three_nodes.json"))
        self.assertEqual(profiles.head(raw), "f767")
        self.assertEqual([source["board"] for source in profiles.remote_sources(raw)], ["c6", "psoc"])
        self.assertEqual((profiles.stream_channels(raw), profiles.model_inputs(raw)), (6, 12))  # separate: each source on its own
        raw["fusion"] = "fused"
        self.assertEqual((profiles.stream_channels(raw), profiles.model_inputs(raw)), (12, 24))
        raw["input"] = {"kind": "samples", "window": 20, "rate_hz": 25}
        self.assertEqual(profiles.model_inputs(raw), 240)
        raw["fusion"] = "separate"
        raw["sources"][1]["channels"] = ["accel_x"]
        self.assertIsNone(profiles.stream_channels(raw))
        self.assertIsNone(profiles.model_inputs(raw))
        self.assertEqual(profiles.board_jobs(raw)["h563"], ["worker"])
        self.assertEqual(profiles.source_name({"board": "a-long-board-name"}), "a-long-b")
        self.assertEqual(profiles.stream_channels(profiles.empty_profile()), 0)


class Files(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.store = profiles.Profiles(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def test_saved_opened_changed_saved_again_and_deleted(self):
        listing = self.store.list()
        self.assertEqual(listing["saved"], [])
        self.assertIn("s1_c6.json", [entry["file"] for entry in listing["examples"]])
        self.assertTrue(all(entry["error"] is None for entry in listing["examples"]))

        profile = self.store.load("s1_c6.json", example=True)
        saved = self.store.save(profile)
        self.assertEqual(saved["file"], "S1_gestures_on_the_CodeCell_C6.json")
        self.assertIn("saved", saved["profile"])
        with self.assertRaises(ProfileError):
            self.store.save(profile, overwrite=False)

        changed = self.store.load(saved["file"])
        changed["name"] = "S1 on three boards"
        changed["nodes"].append({"board": "psoc", "kind": "psoc-edge-e84-ai", "first": 2, "last": 4})
        again = self.store.save(changed)
        self.assertEqual(again["file"], "S1_on_three_boards.json")
        self.assertEqual(sorted(entry["file"] for entry in self.store.list()["saved"]), ["S1_gestures_on_the_CodeCell_C6.json", "S1_on_three_boards.json"])
        self.assertEqual(len(self.store.load(again["file"])["nodes"]), 2)
        # A shipped profile is never written back.
        self.assertEqual(len(self.store.load("s1_c6.json", example=True)["nodes"]), 1)

        moved = self.store.delete(saved["file"])
        self.assertTrue(os.path.exists(moved))
        self.assertEqual([entry["file"] for entry in self.store.list()["saved"]], ["S1_on_three_boards.json"])
        with self.assertRaises(ProfileError):
            self.store.load(saved["file"])
        with self.assertRaises(ProfileError):
            self.store.delete(saved["file"])

    def test_file_names_stay_inside_the_folder(self):
        for name in ("../outside.json", "/etc/passwd", "a/b.json", ".hidden.json", "no-extension", ""):
            with self.assertRaises(ProfileError):
                self.store.load(name)
            if name:  # without a name the store makes one from the profile's
                with self.assertRaises(ProfileError):
                    self.store.save(profiles.empty_profile(), name)
        self.assertEqual(self.store.save(profiles.empty_profile(), "")["file"], "New_profile.json")

    def test_a_broken_file_is_listed_with_its_error(self):
        with open(os.path.join(self.store.directory, "broken.json"), "w", encoding="utf-8") as handle:
            handle.write("{\"format\": \"something else\"}")
        entry = self.store.list()["saved"][0]
        self.assertEqual(entry["file"], "broken.json")
        self.assertIn("not a profile", entry["error"])


if __name__ == "__main__":
    unittest.main()
