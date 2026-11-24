"""The memory checks of the dashboard against cases whose numbers are known.

* the five-board MLP of boards/README.md ("Cluster over Ethernet"): the arena peaks measured on
  the boards (772, 1860, 772 and 1468 bytes) against the planned arenas;
* every case of examples/train_compare/cluster_test.py in build/ (cluster_tests*/<scenario>/case):
  the plans of edgeist-plan-model against edgeist-train-compare --plan-ranges, the arena peaks
  measured on the host (result.json) against the plans, the RAM of every node and the budgets
  against what cluster_test.py wrote into partitions.json, and the division it chose;
* two cases that must fail: a model whose inference does not fit a board, and one that fits for
  inference but not with retraining.

    PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s boards/common/tools/control_dashboard/tests -v
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import unittest

import helpers  # noqa: F401  (paths; sys.path)
from helpers import HAVE_HOST_BUILD, MAKE_MLP, ROOT, SKIP_REASON, TRAIN_COMPARE, case_dirs, planner

import checks  # noqa: E402
import resources  # noqa: E402
from resources import cluster_test, nodes  # noqa: E402

LAB = {}
for _name in ("lab_mixed.json", "lab_5boards.json"):
    with open(os.path.join(ROOT, "examples", "train_compare", _name), encoding="utf-8") as _handle:
        for _entry in json.load(_handle)["boards"]:
            LAB.setdefault(_entry["name"], _entry)
EVERYONE_THERE = {name: {"online": True, "usb": True} for name in LAB}


def recipe_training(case: str) -> dict:
    with open(os.path.join(case, "recipe.json"), encoding="utf-8") as handle:
        recipe = json.load(handle)
    return {"mode": recipe["mode"], "optimizer": recipe["optimizer"], "bptt_window": recipe["bptt_window"], "frozen_prefix": 0}


def options(training: dict) -> list[str]:
    return ["--mode", training["mode"], "--optimizer", training["optimizer"], "--bptt-window", str(training.get("bptt_window", 0))]


def readme_measured_peaks() -> dict[int, tuple[int, int, int]]:
    """node -> (first, last, arena peak) of the table "Cluster over Ethernet" in boards/README.md."""
    pattern = re.compile(r"^\| (\d) \| [^|]+ \| \[(\d+), (\d+)\)[^|]*\| [^|]*arena peak (\d+) bytes", re.MULTILINE)
    with open(os.path.join(ROOT, "boards", "README.md"), encoding="utf-8") as handle:
        text = handle.read()
    return {int(node): (int(first), int(last), int(peak)) for node, first, last, peak in pattern.findall(text)}


def division_of(work: str) -> tuple[list[str], dict] | None:
    """The boards in node order (split_<n>nodes.txt) and partitions.json of a cluster_test.py run, or None."""
    description = os.path.join(work, "case", "nodes", "partitions.json")
    splits = [name for name in os.listdir(work) if re.fullmatch(r"split_\d+nodes\.txt", name)] if os.path.isdir(work) else []
    if not os.path.exists(description) or len(splits) != 1:
        return None
    with open(os.path.join(work, splits[0]), encoding="utf-8") as handle:
        boards = [match.group(2) for match in re.finditer(r"^node (\d+) = (\S+)$", handle.read(), re.MULTILINE)]
    with open(description, encoding="utf-8") as handle:
        return boards, json.load(handle)


@unittest.skipUnless(HAVE_HOST_BUILD, SKIP_REASON)
class FiveBoardMlp(unittest.TestCase):
    """boards/README.md: the MLP 784-16-16-10 of 2026-11-19 on five boards, split 1;2;3;4, retrained (SGD)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory()
        cls.model = os.path.join(cls.temp.name, "mlp.hex")
        cls.trainable = os.path.join(cls.temp.name, "mlp_trainable.hex")
        subprocess.run([MAKE_MLP, "--layers", "784,16,16,10", "--seed", "7", "--model", cls.model, "--trainable", cls.trainable], check=True,
                       capture_output=True)
        cls.plan = planner().run("plan", cls.model, cls.trainable, "--split", "1,2,3,4", "--mode", "full", "--optimizer", "sgd")

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()

    def test_planned_arena_is_the_measured_peak_plus_the_alignment_reserve(self) -> None:
        measured = readme_measured_peaks()
        self.assertEqual(sorted(measured), [1, 2, 3, 4], "the table of boards/README.md changed")
        for node, (first, last, peak) in measured.items():
            planned = self.plan["nodes"][node]
            self.assertEqual((planned["first"], planned["last"]), (first, last))
            # A worker's arena on the board: the runtime's plan and the protocol buffers. Node::arena_bytes
            # reserves 4 * alignof(std::max_align_t) = 32 bytes on a 32-bit board for alignment, which the
            # allocations of this model did not need: the planned arena is the measured peak plus these 32.
            board_arena = planned["training"]["peak"] + planned["protocol_buffers_board"]
            self.assertEqual(board_arena, peak + 32, f"node {node}")

    def test_every_node_holds_the_whole_trainable_image(self) -> None:
        # boards/README.md: "Every node keeps the whole trainable image in SRAM (52008 bytes here)" (layout 2).
        self.assertFalse(self.plan["partition_images"])
        self.assertEqual({node["weights_bytes"] for node in self.plan["nodes"]}, {52008})

    def test_the_five_boards_fit(self) -> None:
        description = planner().run("describe", self.model, self.trainable)
        config = {"scope": "network", "training": {"mode": "full", "optimizer": "sgd"}, "model": {"id": "00000000-00000000"},
                  "nodes": [{"board": name, "first": first, "last": last}
                            for name, (first, last) in zip(["h563", "f767", "n657", "mcxn", "mcb"], [(0, 1), (1, 2), (2, 3), (3, 4), (4, 6)])]}
        result = checks.evaluate(config, description, self.plan, LAB, EVERYONE_THERE)
        self.assertTrue(result["ok"], result["findings"])
        self.assertEqual([item["kind"] for item in result["findings"]], ["layout"])  # layout 2: complete images on every node
        mcb = result["nodes"][4]
        # The MCBSTM32F200 with 128 KiB: 83,200 bytes for a node alone, 3,084 per other node.
        self.assertEqual(mcb["budget"]["ram"], 83_200 - 4 * 3_084)
        self.assertLess(mcb["training"]["ram"], mcb["budget"]["ram"])


@unittest.skipUnless(HAVE_HOST_BUILD, SKIP_REASON)
class ClusterTestCases(unittest.TestCase):
    """The cases of cluster_test.py runs in build/: the same plans, the same RAM and the same division as the test runner."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cases = case_dirs()
        cls.planner = planner()

    def setUp(self) -> None:
        if not self.cases:
            self.skipTest("no case of examples/train_compare/cluster_test.py in build/")

    def test_ranges_equal_edgeist_train_compare_plan_ranges(self) -> None:
        for case in self.cases:
            with self.subTest(case=os.path.relpath(case, ROOT)):
                output = subprocess.run([TRAIN_COMPARE, "--case", case, "--plan-ranges"], capture_output=True, text=True, check=True).stdout
                theirs = {}
                for line in output.splitlines():
                    if line.startswith("range "):
                        fields = dict(item.split("=", 1) for item in line.split()[1:])
                        theirs[(int(fields["first"]), int(fields["last"]))] = (int(fields["arena"]), int(fields["weights"]))
                training = recipe_training(case)
                ranges = self.planner.run("ranges", os.path.join(case, "model.hex"), os.path.join(case, "model_trainable.hex"), *options(training))
                mine = {(r["first"], r["last"]): (r["arena_training"], r["weights_bytes"]) for r in ranges["ranges"]}
                self.assertTrue(theirs)
                self.assertEqual(mine, theirs)

    def test_measured_host_peaks_lie_within_the_plan(self) -> None:
        checked = 0
        for case in self.cases:
            work = os.path.dirname(case)
            result_file = os.path.join(work, "result.json")
            if not os.path.exists(result_file):
                continue
            with open(result_file, encoding="utf-8") as handle:
                rows = sorted(json.load(handle).get("nodes", []), key=lambda row: row["node"])
            if not rows or "arena_peak" not in rows[0]:
                continue
            training = recipe_training(case)
            split = ",".join(str(row["first"]) for row in rows[1:])
            plan = self.planner.run("plan", os.path.join(case, "model.hex"), os.path.join(case, "model_trainable.hex"), "--split", split, *options(training))
            for row, planned in zip(rows, plan["nodes"]):
                with self.subTest(case=os.path.relpath(work, ROOT), node=row["node"]):
                    # The host run measured the arena (examples/train_compare/cluster_test.py, host_cluster());
                    # the plan holds it, plus at most the 256-byte reserve and the 64-byte alignment reserve.
                    slack = planned["arena_training"] - row["arena_peak"]
                    self.assertGreaterEqual(slack, 0)
                    self.assertLessEqual(slack, 256 + 64)
                    checked += 1
        if not checked:
            self.skipTest("no result.json with measured arena peaks")

    def test_ram_and_budgets_equal_partitions_json(self) -> None:
        checked = 0
        for case in self.cases:
            work = os.path.dirname(case)
            division = division_of(work)
            if division is None or "ram_bytes" not in division[1]["node_images"][0]:
                continue
            boards, description = division
            training = recipe_training(case)
            files = (os.path.join(case, "model.hex"), os.path.join(case, "model_trainable.hex"))
            model = self.planner.run("describe", *files)
            split = description["split"]
            plan = self.planner.run("plan", *files, "--split", ",".join(map(str, split)), *options(training))
            bounds = [0] + split + [len(model["layers"])]
            config = {"scope": "network", "training": training, "model": {"id": "00000000-00000000"},
                      "nodes": [{"board": board, "first": bounds[k], "last": bounds[k + 1]} for k, board in enumerate(boards)]}
            result = checks.evaluate(config, model, plan, LAB, EVERYONE_THERE)
            for entry, row in zip(description["node_images"], result["nodes"]):
                with self.subTest(case=os.path.relpath(work, ROOT), node=entry["node"]):
                    self.assertEqual(row["training"]["ram"], entry["ram_bytes"])
                    self.assertEqual(row["budget"]["ram"], entry["ram_budget"])
                    self.assertEqual(row["flash"]["model"], entry["model_bytes"])
                    self.assertEqual(row["flash"]["trainable"], entry["trainable_bytes"])
                    self.assertTrue(row["training"]["fits"] and row["inference"]["fits"] and row["flash"]["fits"])
                    checked += 1
        if not checked:
            self.skipTest("no partitions.json with RAM figures")

    def test_fit_chooses_the_division_of_cluster_test(self) -> None:
        checked = 0
        for case in self.cases:
            work = os.path.dirname(case)
            division = division_of(work)
            if division is None or not os.path.exists(os.path.join(case, "dataset.bin")):
                continue
            boards, description = division
            training = recipe_training(case)
            files = (os.path.join(case, "model.hex"), os.path.join(case, "model_trainable.hex"))
            model = self.planner.run("describe", *files)
            ranges = self.planner.run("ranges", *files, *options(training))
            with open(files[0], "rb") as model_file, open(files[1], "rb") as trainable_file:
                sizes = nodes.image_sizes(model_file.read(), trainable_file.read())
            recipe, dataset = (os.path.getsize(os.path.join(case, name)) for name in ("recipe.bin", "dataset.bin"))
            # The boards in the order of lab_5boards.json, as cluster_test.py had them before it ordered them.
            lab_order = [name for name in ("h563", "f767", "n657", "mcxn", "mcb") if name in boards]
            if sorted(lab_order) != sorted(boards):
                continue
            entries = [LAB[name] for name in lab_order]
            order, split = checks.fitting_division(model, sizes, ranges, entries, training, [recipe + dataset] + [recipe] * (len(entries) - 1))
            with self.subTest(case=os.path.relpath(work, ROOT)):
                self.assertEqual([lab_order[index] for index in order], boards)
                self.assertEqual(split, description["split"])
                checked += 1
        if not checked:
            self.skipTest("no cluster_test.py division to compare with")


@unittest.skipUnless(HAVE_HOST_BUILD, SKIP_REASON)
class Errors(unittest.TestCase):
    """The error messages of requirement 4 (inference does not fit) and 5 (retraining does not fit)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.planner = planner()

    def check_single(self, case: str, board: str, training: dict) -> dict:
        files = (os.path.join(ROOT, case, "model.hex"), os.path.join(ROOT, case, "model_trainable.hex"))
        if not os.path.exists(files[0]):
            self.skipTest(f"{case} is not in build/")
        model = self.planner.run("describe", *files)
        plan = self.planner.run("plan", *files, "--single", *options(training))
        config = {"scope": "single", "training": training, "model": {"id": "00000000-00000000"},
                  "nodes": [{"board": board, "first": 0, "last": len(model["layers"])}]}
        return checks.evaluate(config, model, plan, LAB, EVERYONE_THERE)

    def test_inference_does_not_fit(self) -> None:
        # MobileNetV3-Small, width 0.5 (80 layers, 1.59 MB): too large for the MCBSTM32F200 alone, already for inference.
        result = self.check_single("build/cluster_tests/partitioned/case", "mcb", {"mode": "inference", "optimizer": "sgd"})
        kinds = sorted(item["kind"] for item in result["findings"] if item["level"] == "error")
        self.assertEqual(kinds, ["flash", "inference-ram"])
        row = result["nodes"][0]
        self.assertEqual(row["budget"]["ram"], cluster_test.RAM_BUDGETS["mcbstm32f200"])
        self.assertGreater(row["inference"]["ram"], row["budget"]["ram"])
        message = next(item["message"] for item in result["findings"] if item["kind"] == "inference-ram")
        self.assertIn("too many layers for inference", message)
        self.assertIn(f"{row['inference']['ram']:,} bytes", message)

    def test_retraining_does_not_fit(self) -> None:
        # MobileNetV1 width 0.25 on the MCBSTM32F200 alone: inference fits, retraining every layer does not.
        result = self.check_single("build/cluster_tests_2026-11-23/mobilenet_v1/case", "mcb", {"mode": "full", "optimizer": "sgd"})
        errors = [item for item in result["findings"] if item["level"] == "error"]
        self.assertEqual([item["kind"] for item in errors], ["training-ram"])
        row = result["nodes"][0]
        self.assertTrue(row["inference"]["fits"])
        self.assertFalse(row["training"]["fits"])
        self.assertIn("Inference alone fits", errors[0]["message"])
        # Retraining the last layer only fits.
        self.assertTrue(self.check_single("build/cluster_tests_2026-11-23/mobilenet_v1/case", "mcb", {"mode": "last_layer", "optimizer": "sgd"})["ok"])


@unittest.skipUnless(HAVE_HOST_BUILD, SKIP_REASON)
class Rules(unittest.TestCase):
    """Configurations that must be refused before any memory is planned."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.model = planner().run("describe", helpers.TINY_MODEL, helpers.TINY_TRAINABLE)

    def evaluate(self, **config) -> dict:
        base = {"scope": "network", "training": {"mode": "full", "optimizer": "sgd"}, "model": {"id": "00000000-00000000"}, "nodes": []}
        base.update(config)
        return checks.evaluate(base, self.model, None, LAB, EVERYONE_THERE)

    def kinds(self, result: dict) -> list[str]:
        return [item["kind"] for item in result["findings"] if item["level"] == "error"]

    def test_more_boards_than_parts(self) -> None:
        names = ["h563", "f767", "n657", "mcxn", "mcb"]  # 4 layers, 3 valid cuts: 4 parts at most
        result = self.evaluate(nodes=[{"board": name, "first": None, "last": None} for name in names])
        self.assertEqual(self.kinds(result), ["nodes"])
        self.assertIn("4 parts at most", result["findings"][0]["message"])

    def test_a_board_twice_and_an_unknown_board(self) -> None:
        result = self.evaluate(nodes=[{"board": "h563", "first": 0, "last": 2}, {"board": "h563", "first": 2, "last": 4}, {"board": "nope", "first": 4, "last": 4}])
        self.assertIn("nodes", self.kinds(result))
        self.assertIn("board", self.kinds(result))

    def test_an_esp_board_cannot_be_the_coordinator(self) -> None:
        result = self.evaluate(nodes=[{"board": "d1mini", "first": 0, "last": 2}, {"board": "h563", "first": 2, "last": 4}])
        self.assertIn("coordinator", self.kinds(result))

    def test_one_controller_runs_every_layer(self) -> None:
        result = self.evaluate(scope="single", nodes=[{"board": "h563", "first": 0, "last": 2}])
        self.assertEqual(self.kinds(result), ["layers"])

    def test_recurrent_layers_need_a_bptt_window(self) -> None:
        case = os.path.join(ROOT, "build", "cluster_tests", "lstm", "case")
        if not os.path.exists(os.path.join(case, "model.hex")):
            self.skipTest("the LSTM case is not in build/")
        model = planner().run("describe", os.path.join(case, "model.hex"), os.path.join(case, "model_trainable.hex"))
        self.assertTrue(any(layer["recurrent"] for layer in model["layers"]))
        nodes_ = [{"board": "h563", "first": 0, "last": len(model["layers"])}]
        for window, expected in ((0, ["training"]), (16, [])):
            config = {"scope": "single", "training": {"mode": "full", "optimizer": "adam", "bptt_window": window}, "model": {"id": "00000000-00000000"},
                      "nodes": nodes_}
            result = checks.evaluate(config, model, None, LAB, EVERYONE_THERE)
            with self.subTest(bptt_window=window):
                self.assertEqual([item["kind"] for item in result["findings"] if item["kind"] == "training"], expected)

    def test_unavailable_board_is_a_warning(self) -> None:
        available = dict(EVERYONE_THERE, f767={"online": False, "usb": False})
        config = {"scope": "network", "training": {"mode": "inference", "optimizer": "sgd"}, "model": {"id": "00000000-00000000"},
                  "nodes": [{"board": "h563", "first": 0, "last": 2}, {"board": "f767", "first": 2, "last": 4}]}
        result = checks.evaluate(config, self.model, None, LAB, available)
        warnings = [item for item in result["findings"] if item["level"] == "warning"]
        self.assertEqual([item["kind"] for item in warnings], ["available"])


class Sources(unittest.TestCase):
    """Every number of the board table has a source that is still in its file."""

    def test_every_region_has_its_line(self) -> None:
        for directory, board in resources.BOARDS.items():
            with self.subTest(board=directory):
                self.assertTrue(board.regions)
                self.assertGreater(board.ram_total(), 0)
                for region in board.regions:
                    self.assertIsNotNone(region.source.line, f"{region.name}: {region.source.text}")

    def test_every_lab_board_has_budgets(self) -> None:
        for name, entry in LAB.items():
            with self.subTest(board=name):
                budgets = resources.lab_entry_budgets(entry, 1)
                self.assertIn(cluster_test.board_dir(entry), resources.BOARDS)
                self.assertGreater(budgets["ram_alone"], 0)
                self.assertGreater(budgets["case"], 0)
                self.assertLess(budgets["ram_alone"], resources.BOARDS[cluster_test.board_dir(entry)].ram_total())

    def test_budget_sources_are_found(self) -> None:
        for key, source in resources.budget_sources().items():
            with self.subTest(key=key):
                self.assertIsNotNone(source.line, source.text)


if __name__ == "__main__":
    unittest.main()
