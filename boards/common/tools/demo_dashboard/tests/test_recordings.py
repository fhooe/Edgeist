"""The book of a training: the measurements of a head and a model, and what the page draws of them."""

import json
import math
import os
import tempfile
import unittest

import helpers  # noqa: F401  (the paths)
import recordings


def channel(name, samples, mean, dev, low, high, unit="m/s2", stream=""):
    return {"stream": stream, "name": name, "unit": unit, "samples": samples, "mean": mean, "dev": dev, "min": low, "max": high}


def measurement(klass, name, seconds, samples, windows, channels=(), counted="head"):
    return {"class": klass, "name": name, "stream": "", "started": 1000.0 + klass, "seconds": seconds, "samples": samples, "windows": windows,
            "rehearsed": 2 * windows, "counted": counted, "channels": list(channels), "loss_first": 1.0, "loss_last": 0.25, "generation": 1}


class Pooling(unittest.TestCase):
    def test_measurements_of_a_channel_together(self):
        # 2, 4, 4, 4 (mean 3.5) and 5, 5, 7, 9 (mean 6.5) are 2, 4, 4, 4, 5, 5, 7, 9 together: mean 5, deviation 2.
        first = [2.0, 4.0, 4.0, 4.0]
        second = [5.0, 5.0, 7.0, 9.0]
        parts = []
        for values in (first, second):
            mean = sum(values) / len(values)
            parts.append({"samples": len(values), "mean": mean, "dev": math.sqrt(sum((value - mean) ** 2 for value in values) / len(values)),
                          "min": min(values), "max": max(values)})
        together = recordings.pooled(parts)
        self.assertEqual((together["samples"], together["min"], together["max"]), (8, 2.0, 9.0))
        self.assertAlmostEqual(together["mean"], 5.0)
        self.assertAlmostEqual(together["dev"], 2.0)

    def test_a_measurement_without_samples_counts_for_nothing(self):
        self.assertIsNone(recordings.pooled([]))
        self.assertIsNone(recordings.pooled([{"samples": 0, "mean": 9.0, "dev": 9.0, "min": 9.0, "max": 9.0}]))
        one = recordings.pooled([{"samples": 0, "mean": 9.0, "dev": 9.0, "min": 9.0, "max": 9.0}, {"samples": 10, "mean": 1.0, "dev": 0.5, "min": 0.0, "max": 2.0}])
        self.assertEqual((one["samples"], one["mean"], one["dev"], one["min"], one["max"]), (10, 1.0, 0.5, 0.0, 2.0))


class Book(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.book = recordings.Recordings(self.directory.name, "c6", "e11100cf-80d71958")

    def tearDown(self):
        self.directory.cleanup()

    def test_one_book_per_head_and_model_image(self):
        self.assertEqual(os.path.relpath(self.book.path, self.directory.name), os.path.join("recordings", "c6-e11100cf.json"))
        # The weights a model started with do not make another book; another head or another image does.
        self.assertEqual(recordings.path_of(self.directory.name, "c6", "e11100cf-c30b72d6"), self.book.path)
        self.assertNotEqual(recordings.path_of(self.directory.name, "psoc", "e11100cf-80d71958"), self.book.path)
        self.assertNotEqual(recordings.path_of(self.directory.name, "c6", "1afd1a12-80d71958"), self.book.path)
        self.assertEqual(os.path.basename(recordings.path_of(self.directory.name, "../x y", "a/b")), "_x_y-a_b.json")
        self.assertIsNone(recordings.summary_of(self.directory.name, None, "e11100cf"))
        self.assertEqual(recordings.summary_of(self.directory.name, "c6", "e11100cf-1")["measurements"], 0)

    def test_an_empty_book(self):
        summary = self.book.summary()
        self.assertEqual((summary["measurements"], summary["samples"], summary["windows"], summary["seconds"], summary["unsaved"]), (0, 0, 0, 0, 0))
        self.assertEqual((summary["longest"], summary["shortest"], summary["classes"], summary["channels"], summary["list"]), (None, None, [], [], []))
        self.assertEqual((summary["head"], summary["model"], summary["file"]), ("c6", "e11100cf", "c6-e11100cf.json"))
        self.assertFalse(os.path.exists(self.book.path))  # looking at a book does not make one

    def test_what_the_page_draws(self):
        self.book.add(measurement(0, "Ruhe", 15.0, 375, 30, [channel("accel_x", 375, 0.0, 0.1, -0.5, 0.5), channel("gyro_x", 375, 0.0, 0.01, -0.1, 0.1, "rad/s")]), updates=18)
        self.book.add(measurement(1, "Kippen", 10.0, 250, 20, [channel("accel_x", 250, 6.0, 1.0, 3.0, 8.0), channel("gyro_x", 250, 0.2, 0.3, -1.0, 1.0, "rad/s")]), updates=30)
        added = self.book.add(measurement(0, "Ruhe", 5.0, 125, 10, [channel("accel_x", 125, 0.4, 0.1, 0.0, 0.9), channel("gyro_x", 125, 0.0, 0.01, -0.1, 0.1, "rad/s")]), updates=36)
        self.assertEqual((added["number"], added["saved"]), (3, False))
        summary = self.book.summary()
        self.assertEqual((summary["measurements"], summary["samples"], summary["windows"], summary["rehearsed"], summary["seconds"]), (3, 750, 60, 120, 30.0))
        self.assertEqual((summary["unsaved"], summary["estimated"]), (3, 0))
        self.assertEqual((summary["longest"]["number"], summary["longest"]["name"], summary["longest"]["seconds"]), (1, "Ruhe", 15.0))
        self.assertEqual((summary["shortest"]["number"], summary["shortest"]["seconds"]), (3, 5.0))
        self.assertAlmostEqual(summary["mean_seconds"], 10.0)
        self.assertAlmostEqual(summary["dev_seconds"], math.sqrt(50.0 / 3.0))
        rest, tilt = summary["classes"]
        self.assertEqual((rest["class"], rest["name"], rest["measurements"], rest["samples"], rest["windows"], rest["seconds"]), (0, "Ruhe", 2, 500, 40, 20.0))
        self.assertEqual((rest["longest"], rest["shortest"], rest["mean_seconds"], rest["unsaved"]), (15.0, 5.0, 10.0, 2))
        self.assertEqual((tilt["name"], tilt["measurements"], tilt["samples"]), ("Kippen", 1, 250))
        # The channels of a class over all its samples: 375 at 0.0 and 125 at 0.4 are 0.1 on average.
        x = rest["channels"][0]
        self.assertEqual((x["name"], x["unit"], x["samples"], x["measurements"], x["min"], x["max"]), ("accel_x", "m/s2", 500, 2, -0.5, 0.9))
        self.assertAlmostEqual(x["mean"], 0.1)
        self.assertAlmostEqual(x["dev"], math.sqrt(0.01 + (375 * 0.01 + 125 * 0.09) / 500))
        self.assertEqual([entry["name"] for entry in summary["channels"]], ["accel_x", "gyro_x"])
        self.assertEqual(summary["channels"][0]["samples"], 750)
        self.assertEqual([(entry["number"], entry["name"], entry["seconds"], entry["samples"], entry["windows"], entry["saved"], entry["counted"]) for entry in summary["list"]],
                         [(1, "Ruhe", 15.0, 375, 30, False, "head"), (2, "Kippen", 10.0, 250, 20, False, "head"), (3, "Ruhe", 5.0, 125, 10, False, "head")])
        self.assertNotIn("channels", summary["list"][0])  # the list is for the bars of the measurements

    def test_the_summary_follows_the_file(self):
        self.book.add(measurement(0, "Ruhe", 15.0, 375, 30))
        first = self.book.summary()
        self.assertIs(self.book.summary(), first)  # asked every second by the page: read once
        self.book.add(measurement(1, "Kippen", 10.0, 250, 20))
        self.assertEqual(self.book.summary()["measurements"], 2)
        # Another process (a deploy) empties the book: the next look sees it.
        recordings.clear(self.directory.name, "c6", "e11100cf-80d71958", "a test")
        self.assertEqual(recordings.Recordings(self.directory.name, "c6", "e11100cf").summary()["measurements"], 0)
        self.assertEqual(self.book.summary()["measurements"], 0)

    def test_a_measurement_counted_by_this_pc(self):
        self.book.add(measurement(2, "Schütteln", 4.2, 105, 8, counted="pc"))
        summary = self.book.summary()
        self.assertEqual((summary["estimated"], summary["channels"], summary["classes"][0]["channels"]), (1, [], []))

    def test_saved_measurements_survive_a_head_that_starts_again(self):
        self.book.add(measurement(0, "Ruhe", 15.0, 375, 30), updates=6)
        self.book.add(measurement(1, "Kippen", 15.0, 375, 30), updates=12)
        self.assertEqual(self.book.saved(4), 2)
        self.assertEqual(self.book.saved(5), 0)  # nothing new to save
        self.book.add(measurement(2, "Schütteln", 15.0, 375, 30), updates=18)
        summary = self.book.summary()
        self.assertEqual((summary["unsaved"], [entry["saved"] for entry in summary["list"]]), (1, [True, True, False]))
        # The head goes on counting its optimizer steps: nothing happens. Then it counts from 0: it started again.
        self.assertEqual(self.book.seen(18), 0)
        self.assertEqual(self.book.seen(25), 0)
        self.assertEqual(self.book.seen(None), 0)
        self.assertEqual(self.book.seen(0), 1)
        summary = self.book.summary()
        self.assertEqual(([entry["name"] for entry in summary["list"]], summary["unsaved"]), (["Ruhe", "Kippen"], 0))
        self.assertIn("1 measurement taken out of the book: the head started again before it was saved", summary["notes"][-1]["text"])
        self.assertEqual(self.book.seen(0), 0)  # said once
        # The next measurement gets the next number, not the one of the measurement that went.
        self.assertEqual(self.book.add(measurement(2, "Schütteln", 15.0, 375, 30), updates=3)["number"], 4)

    def test_a_head_that_cannot_keep_its_weights_loses_everything_when_it_starts_again(self):
        self.book.add(measurement(0, "Ruhe", 15.0, 375, 30), updates=6)
        self.book.saved(None)
        self.assertEqual(self.book.seen(0, persistent=False), 1)
        self.assertEqual(self.book.summary()["measurements"], 0)

    def test_forgetting_empties_the_book_and_says_why(self):
        self.book.add(measurement(0, "Ruhe", 15.0, 375, 30), updates=6)
        self.book.add(measurement(1, "Kippen", 15.0, 375, 30), updates=12)
        self.assertEqual(self.book.forget("the nodes took the factory weights of their firmware again (Forget)"), 2)
        summary = self.book.summary()
        self.assertEqual(summary["measurements"], 0)
        self.assertEqual(summary["notes"][-1]["text"], "2 measurements taken out of the book: the nodes took the factory weights of their firmware again (Forget)")
        self.assertEqual(self.book.forget("again"), 0)
        self.assertEqual(len(self.book.summary()["notes"]), 1)
        # A head that counts from 0 after that is no head that started again with something to lose.
        self.assertEqual(self.book.seen(0), 0)
        self.assertEqual(recordings.clear(self.directory.name, "h563", "e11100cf", "nothing there"), 0)
        self.assertFalse(os.path.exists(recordings.path_of(self.directory.name, "h563", "e11100cf")))

    def test_a_file_that_is_no_book(self):
        os.makedirs(os.path.dirname(self.book.path))
        with open(self.book.path, "w", encoding="utf-8") as handle:
            handle.write("{ not json")
        self.assertEqual(self.book.summary()["measurements"], 0)
        self.assertEqual(self.book.add(measurement(0, "Ruhe", 1.0, 25, 2))["number"], 1)
        with open(self.book.path, encoding="utf-8") as handle:
            stored = json.load(handle)
        self.assertEqual((stored["format"], stored["version"], stored["head"], stored["model"], len(stored["measurements"])),
                         (recordings.FORMAT, 1, "c6", "e11100cf", 1))


if __name__ == "__main__":
    unittest.main()
