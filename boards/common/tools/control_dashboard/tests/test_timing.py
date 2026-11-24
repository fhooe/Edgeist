"""The time model of the dashboard (timing.py): work of the layers, frames of the protocol, the division with the least time.

    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s boards/common/tools/control_dashboard/tests -v
"""

from __future__ import annotations

import itertools
import json
import os
import tempfile
import unittest

import helpers  # noqa: F401  (paths; sys.path)
from helpers import HAVE_HOST_BUILD, ROOT, SKIP_REASON, planner

import timing  # noqa: E402
from resources import Source  # noqa: E402


def layer(index, kind, shape_in, shape_out, weights=0, trainable=0):
    return {"index": index, "kind": kind, "input": shape_in, "output": shape_out, "weights_trainable": trainable, "bias_trainable": 0,
            "weights_frozen": weights - trainable, "bias_frozen": 0}


class Work(unittest.TestCase):
    def test_work_of_the_kinds_of_layers(self) -> None:
        self.assertEqual(timing.layer_work(layer(0, "Linear", [1, 1, 784], [1, 1, 16], 784 * 16)), 784 * 16)
        # Conv2D 3 -> 8, 3x3, output 8x16x16: the weights times the output positions.
        self.assertEqual(timing.layer_work(layer(0, "Conv2D", [3, 32, 32], [8, 16, 16], 8 * 3 * 3 * 3)), 216 * 256)
        self.assertEqual(timing.layer_work(layer(0, "LSTM", [16, 1, 4], [1, 1, 16], 4 * 16 * (4 + 16))), 4 * 16 * 20 * 16)
        self.assertEqual(timing.layer_work(layer(0, "ReLU", [1, 1, 16], [1, 1, 16])), 16)
        self.assertEqual(timing.layer_work(layer(0, "AdaptiveAvgPool2D", [64, 4, 4], [64, 1, 1])), 1024)
        self.assertEqual(timing.layer_work(layer(0, "Flatten", [64, 1, 1], [1, 1, 64])), 0)

    def test_training_adds_the_backward_pass_from_the_first_trained_layer(self) -> None:
        model = {"layers": [layer(0, "Linear", [1, 1, 8], [1, 1, 4], 32, 32), layer(1, "ReLU", [1, 1, 4], [1, 1, 4]),
                            layer(2, "Linear", [1, 1, 4], [1, 1, 2], 8, 8)], "output": [1, 1, 2]}
        full = timing.Work.of(model, {"mode": "full"}, micro_batch=4)
        self.assertEqual(full.forward, [32, 4, 8])
        self.assertEqual(full.training, [32 + 64 + 8, 4 + 4, 8 + 16 + 2])  # trained: 2x backward + update / batch; ReLU: 1x
        last = timing.Work.of(model, {"mode": "last_layer"}, micro_batch=4)
        self.assertEqual(last.training, [32, 4, 8 + 16 + 2])  # no backward in front of the last trained layer


class Frames(unittest.TestCase):
    def setUp(self) -> None:
        self.saved = dict(timing.LINKS)
        timing.LINKS.clear()
        timing.LINKS.update({"a": timing.Link(1e-3, 1e6, Source("x", 1, "")), "b": timing.Link(3e-3, 0.5e6, Source("x", 1, ""))})

    def tearDown(self) -> None:
        timing.LINKS.clear()
        timing.LINKS.update(self.saved)

    def test_a_frame_takes_half_the_round_trips_and_the_slower_rate(self) -> None:
        self.assertAlmostEqual(timing.hop_seconds("a", "b", 1000), (1e-3 + 3e-3) / 4 + 1000 / 0.5e6)

    def test_the_frames_of_a_sample(self) -> None:
        model = {"layers": [layer(0, "Linear", [1, 1, 8], [1, 1, 4], 32, 32), layer(1, "Linear", [1, 1, 4], [1, 1, 2], 8, 8)], "output": [1, 1, 2]}
        speeds = {kind: timing.Speed(1e-6, timing.Point(kind, "", 0, None, "full", ""), 1) for kind in ("a", "b")}
        times = timing.division_times(model, ["a", "b"], [0, 1], {"mode": "full"}, speeds, batch=1)
        link = times["links"][0]
        # Train: header 20 + 12 + 4 x (4 activations + 2 targets); Backward: 20 + 12 + 4 x 4 gradients (layer 0 is trained).
        self.assertEqual(link["training_bytes"], [20 + 12 + 4 * 6, 20 + 12 + 4 * 4])
        # Inference: 20 + 4 + 4 x 4 down, the output 20 + 4 + 4 x 2 back.
        self.assertEqual(link["inference_bytes"], [20 + 4 + 16, 20 + 4 + 8])
        compute = (32 + 64 + 32) * 1e-6 * 1e3 + (8 + 16 + 8) * 1e-6 * 1e3
        self.assertAlmostEqual(times["compute_training_ms"], compute)
        self.assertAlmostEqual(times["training_ms"], compute + link["training_ms"])
        self.assertEqual(times["missing"], [])
        self.assertFalse(timing.division_times(model, ["a", "c"], [0, 1], {"mode": "full"}, speeds)["complete"])


class Fit(unittest.TestCase):
    """fit_by_time finds the least time of every order and split that fits, as trying them all does."""

    def setUp(self) -> None:
        self.saved = dict(timing.LINKS)
        timing.LINKS.update({"fast": timing.Link(0.5e-3, 6e6, Source("x", 1, "")), "slow": timing.Link(20e-3, 150e3, Source("x", 1, "")),
                             "mid": timing.Link(4e-3, 800e3, Source("x", 1, ""))})

    def tearDown(self) -> None:
        timing.LINKS.clear()
        timing.LINKS.update(self.saved)

    def test_against_every_division(self) -> None:
        widths = [784, 64, 64, 32, 32, 16, 10]
        layers = []
        for index in range(len(widths) - 1):
            layers.append(layer(len(layers), "Linear", [1, 1, widths[index]], [1, 1, widths[index + 1]], widths[index] * widths[index + 1],
                                widths[index] * widths[index + 1]))
            layers.append(layer(len(layers), "ReLU", [1, 1, widths[index + 1]], [1, 1, widths[index + 1]]))
        model = {"layers": layers, "output": [1, 1, 10]}
        count = len(layers)

        class Sizes:
            cuts = list(range(1, count))
            layers = count

            @staticmethod
            def bytes(first, last):
                return 100 * (last - first)

        class Plans:
            @staticmethod
            def ram(first, last):
                return 1000 * (last - first)

        kinds = ["fast", "slow", "mid", "fast"]
        speeds = {"fast": timing.Speed(50e-9, None, 1), "slow": timing.Speed(400e-9, None, 1), "mid": timing.Speed(120e-9, None, 1)}
        budgets, ram_budgets, extras = [10**6] * 4, [6000, 3000, 4000, 9000], [0] * 4
        for training in ({"mode": "full"}, {"mode": "inference"}, {"mode": "last_layer"}):
            with self.subTest(mode=training["mode"]):
                order, starts, best_ms = timing.fit_by_time(model, Sizes, Plans, [{}] * 4, kinds, training, speeds, budgets, ram_budgets, extras, batch=8)
                brute = None
                for rest in itertools.permutations(range(1, 4)):
                    trial = [0, *rest]
                    for cuts in itertools.combinations(range(1, count), 3):
                        bounds = [0, *cuts, count]
                        if any(Plans.ram(bounds[k], bounds[k + 1]) > ram_budgets[trial[k]] for k in range(4)):
                            continue
                        times = timing.division_times(model, [kinds[i] for i in trial], bounds[:-1], training, speeds, batch=8)
                        value = times["training_ms" if training["mode"] != "inference" else "inference_ms"]
                        if brute is None or value < brute[0]:
                            brute = (value, trial, bounds[:-1])
                self.assertAlmostEqual(best_ms, brute[0], places=9)
                times = timing.division_times(model, [kinds[i] for i in order], starts, training, speeds, batch=8)
                self.assertAlmostEqual(times["training_ms" if training["mode"] != "inference" else "inference_ms"], best_ms, places=9)

    def test_no_speed_no_fit(self) -> None:
        with self.assertRaisesRegex(ValueError, "no measured speed"):
            timing.fit_by_time({"layers": [], "output": [1]}, None, None, [{}], ["unknown"], {}, {}, [1], [1], [0])


class Calibration(unittest.TestCase):
    def test_single_board_runs_are_read(self) -> None:
        with tempfile.TemporaryDirectory() as runs:
            folder = os.path.join(runs, "20261123-000000-x")
            os.makedirs(os.path.join(folder, "case"))
            with open(os.path.join(folder, "case", "model.hex"), "wb"):
                pass
            with open(os.path.join(folder, "state.json"), "w", encoding="utf-8") as handle:
                json.dump({"pass": True, "test": {"scope": "single", "training": {"mode": "last_layer"}}, "nodes": [{"kind": "psoc-edge-e84-ai"}]}, handle)
            with open(os.path.join(folder, "compare_boards.txt"), "w", encoding="utf-8") as handle:
                handle.write("Time on the device (calls of the runtime only)\n"
                             "  inference before training             64 samples       1.087 s      16.980 ms per sample\n"
                             "  training                             512 samples       8.770 s      17.128 ms per sample\n")
            points = timing.measured_points(runs)
        self.assertEqual(len(points), 1)
        self.assertEqual((points[0].kind, points[0].mode), ("psoc-edge-e84-ai", "last_layer"))
        self.assertAlmostEqual(points[0].inference, 16.980e-3)
        self.assertAlmostEqual(points[0].training, 17.128e-3)

    def test_the_newest_run_of_this_dashboard_counts(self) -> None:
        # 2026-11-23: the M0S Dock ran MobileNetV1 at 19.7 ms per sample, after its flash went to 80 MHz at 18.2 ms.
        model = {"layers": [layer(0, "Linear", [100], [10], weights=1000, trainable=1000)]}

        def describe(model_path: str, trainable_path: str) -> dict:
            return model

        stated = timing.Point("sipeed-m0s-dock", "build/train_compare/mobilenet", 78e-3, 79e-3, "last_layer", "boards/sipeed-m0s-dock/README.md", 257)
        older = timing.Point("sipeed-m0s-dock", "build/control_dashboard/runs/a/case", 19.7e-3, 20.3e-3, "last_layer", "build/control_dashboard/runs/a/compare_boards.txt")
        newer = timing.Point("sipeed-m0s-dock", "build/control_dashboard/runs/b/case", 18.2e-3, 18.4e-3, "last_layer", "build/control_dashboard/runs/b/compare_boards.txt")
        self.assertAlmostEqual(timing.calibrate([stated, older, newer], describe)["sipeed-m0s-dock"].per_work, 18.2e-3 / 1000)
        self.assertAlmostEqual(timing.calibrate([newer, stated], describe)["sipeed-m0s-dock"].per_work, 18.2e-3 / 1000)  # stated never beats measured

    def test_a_run_stated_in_words_is_read(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "README.md")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("# A board\n\n* **`train_compare`:** MobileNetV1: PASS, 64 samples evaluated in 1.3 s,\n  512 trained in 10.4 s.\n")
            inference, training, line = timing.stated_run(path)
            self.assertIsNone(timing.stated_run(os.path.join(folder, "missing.md")))
        self.assertAlmostEqual(inference, 1.3 / 64)
        self.assertAlmostEqual(training, 10.4 / 512)
        self.assertEqual(line, 3)

    def test_every_link_and_documented_point_has_its_source(self) -> None:
        for kind, link in timing.LINKS.items():
            with self.subTest(kind=kind):
                self.assertIsNotNone(link.source.line, link.source.text)
        for point in timing.documented_points():
            with self.subTest(point=point.case):
                self.assertIsNotNone(point.line)
        if os.path.exists(os.path.join(ROOT, "build", "train_compare", "mobilenet", "model.hex")):
            # The Sipeed's speed is read from its README's sentence: a README that words it differently loses it.
            self.assertIn("sipeed-m0s-dock", [point.kind for point in timing.documented_points()],
                          "boards/sipeed-m0s-dock/README.md no longer states its run as timing.STATED_RUN reads it")

    @unittest.skipUnless(HAVE_HOST_BUILD, SKIP_REASON)
    def test_mobilenet_v1_work_and_a_speed(self) -> None:
        case = os.path.join(ROOT, "build", "cluster_tests_2026-11-23", "mobilenet_v1", "case")
        if not os.path.exists(os.path.join(case, "model.hex")):
            self.skipTest("no MobileNetV1 case")
        describe = planner().run
        model = describe("describe", os.path.join(case, "model.hex"), os.path.join(case, "model_trainable.hex"))
        work = [timing.layer_work(entry) for entry in model["layers"]]
        self.assertEqual(sum(work), 346_240)  # 98 % in the eleven convolutions
        point = timing.Point("psoc-edge-e84-ai", os.path.relpath(case, ROOT), 16.980e-3, 17.128e-3, "last_layer", "measured")
        speeds = timing.calibrate([point], lambda m, t: describe("describe", m, t))
        self.assertAlmostEqual(speeds["psoc-edge-e84-ai"].per_work, 16.980e-3 / 346_240)


if __name__ == "__main__":
    unittest.main()
