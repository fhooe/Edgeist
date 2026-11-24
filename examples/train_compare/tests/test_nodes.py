"""The partition images of the nodes of a cluster (train_compare/nodes.py, split_case.py).

Every node of a distributed run embeds the partition image of its own layers
(doc/file_format.md, section 3.3). These tests check the divisions (even, with budgets of
flash and RAM, with the order of the nodes), that the sizes the division is planned with are
those of the images that are written, the directory that split_case.py writes, and that the
log parser reads the ``partition_image`` line. That the device program cuts the same bytes and
runs them is tested by run_flow.py (``--nodes``).
"""

import contextlib
import io
import itertools
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import support  # noqa: E402
from train_compare import case, nodes  # noqa: E402
from train_compare.device_log import parse_log  # noqa: E402
from nmcm_common.nmcf import join_partitions, read_model, write_partition  # noqa: E402

sys.path.insert(0, support.EXAMPLE_DIR)
import split_case  # noqa: E402


def run_script(main, arguments):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        status = main(arguments)
    return status, out.getvalue(), err.getvalue()


class NodeImagesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.mkdtemp(prefix="train_compare_nodes_")
        cls.case = os.path.join(cls.directory, "case")
        # A MobileNetV3-Small: skip connections and squeeze-and-excitation blocks that cannot be cut.
        case.export_case(cls.case, support.tiny_config("mobilenet", variant="v3", input_size=32), train_count=16, eval_count=8)
        with open(os.path.join(cls.case, "model.hex"), "rb") as handle:
            cls.model = handle.read()
        with open(os.path.join(cls.case, "model_trainable.hex"), "rb") as handle:
            cls.trainable = handle.read()
        cls.sizes = nodes.image_sizes(cls.model, cls.trainable)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.directory, ignore_errors=True)

    def bounds(self):
        return [0] + self.sizes.cuts + [self.sizes.layers]

    def test_even_division_is_the_default_of_the_device_program(self):
        # default_partitions() of examples/common: boundary k is the valid cut closest to k * layers / nodes.
        self.assertEqual(nodes.even_starts(list(range(1, 10)), 10, 3), [0, 3, 6])
        self.assertEqual(nodes.even_starts([2, 5, 6], 8, 3), [0, 2, 5])
        self.assertEqual(nodes.even_starts([4, 5], 8, 3), [0, 4, 5])  # the second boundary must leave a cut behind it
        self.assertEqual(nodes.even_starts([], 3, 1), [0])
        with self.assertRaisesRegex(nodes.NodesError, "cannot be divided"):
            nodes.even_starts([2], 8, 3)
        for count in (1, 2, 3, 5):
            starts = nodes.even_starts(self.sizes.cuts, self.sizes.layers, count)
            self.assertEqual(len(starts), count)
            self.assertEqual(starts[0], 0)
            self.assertTrue(all(start in self.sizes.cuts for start in starts[1:]))
            self.assertEqual(starts, sorted(set(starts)))

    def test_planned_sizes_are_those_of_the_written_images(self):
        bounds = self.bounds()
        some = sorted(set(bounds[::4] + bounds[-2:]))  # every fourth boundary and the end: enough, and quick
        for first, last in itertools.combinations(some, 2):
            images = write_partition(self.model, self.trainable, first, last)
            self.assertEqual(len(images.model), self.sizes.model_bytes(first, last), (first, last))
            self.assertEqual(len(images.trainable), self.sizes.trainable_bytes(first, last), (first, last))
            self.assertEqual(self.sizes.bytes(first, last), len(images.model) + len(images.trainable))

    def fills(self, starts, budgets, extras, ram_budgets=None, plans=None):
        ends = list(starts[1:]) + [self.sizes.layers]
        values = []
        for node, (first, last) in enumerate(zip(starts, ends)):
            fill = (self.sizes.bytes(first, last) + extras[node]) / budgets[node]
            if plans is not None:
                fill = max(fill, plans.ram(first, last) / ram_budgets[node])
            values.append(fill)
        return values

    def test_the_fullest_node_is_least_full(self):
        bounds = self.bounds()
        complete = len(self.model) + len(self.trainable)
        extras = [5000, 100, 100]
        for budgets in ([complete, complete, complete], [2 * complete, complete // 2, complete], [complete, complete, complete // 3]):
            starts = nodes.fitting_starts(self.sizes, budgets, extras)
            best = max(self.fills(starts, budgets, extras))
            # No other division of three nodes is better.
            for middle in itertools.combinations(bounds[1:-1], 2):
                self.assertGreaterEqual(max(self.fills([0, *middle], budgets, extras)), best - 1e-12, middle)
            self.assertLessEqual(best, 1.0)
        with self.assertRaisesRegex(nodes.NodesError, "no division of the model fits the budgets"):
            nodes.fitting_starts(self.sizes, [complete // 10] * 3, extras)
        with self.assertRaisesRegex(nodes.NodesError, "one positive budget"):
            nodes.fitting_starts(self.sizes, [complete, 0], [0, 0])

    def test_ram_and_the_order_of_the_nodes(self):
        bounds = self.bounds()
        layers = self.sizes.layers
        # Plans as the device program would print them: the node with the last layer trains the
        # classifier and needs much more RAM than the others.
        arena = {(a, b): (30000 if b == layers else 2000) for a, b in itertools.combinations(bounds, 2)}
        weights = {(a, b): self.sizes.trainable_bytes(a, b) for a, b in itertools.combinations(bounds, 2)}
        plans = nodes.RangePlans(layers, arena, weights)
        self.assertEqual(plans.ram(0, bounds[1]), nodes.firmware_arena(2000) + nodes.HEAP_FIXED_BYTES + nodes.HEAP_BYTES_PER_LAYER * layers)
        complete = len(self.model) + len(self.trainable)
        budgets, extras = [complete] * 3, [0] * 3
        small = plans.ram(bounds[1], bounds[2]) + 1000  # enough for a frozen range, not for the classifier
        ram_budgets = [10**6, 10**6, small]
        with self.assertRaisesRegex(nodes.NodesError, "RAM"):
            nodes.fitting_starts(self.sizes, budgets, extras, ram_budgets, plans)
        order, starts = nodes.fitting_order(self.sizes, budgets, extras, ram_budgets, plans)
        self.assertEqual(order[0], 0)
        self.assertNotEqual(order[-1], 2)  # the small node is not the last one any more
        picked = [ram_budgets[index] for index in order]
        self.assertLessEqual(max(self.fills(starts, budgets, extras, picked, plans)), 1.0)
        with self.assertRaisesRegex(nodes.NodesError, "fits no order"):
            nodes.fitting_order(self.sizes, budgets, extras, [small] * 3, plans)
        with self.assertRaisesRegex(nodes.NodesError, "memory plans"):
            nodes.fitting_starts(self.sizes, budgets, extras, ram_budgets, None)

    def plans_with_a_heavy_last_node(self):
        bounds = self.bounds()
        layers = self.sizes.layers
        arena = {(a, b): (30000 if b == layers else 2000) for a, b in itertools.combinations(bounds, 2)}
        weights = {(a, b): self.sizes.trainable_bytes(a, b) for a, b in itertools.combinations(bounds, 2)}
        return nodes.RangePlans(layers, arena, weights)

    def test_searched_order_of_a_large_cluster(self):
        # More nodes than EXHAUSTIVE_NODES: the order is searched. Small nodes must not get the
        # classifier (the last layer), and the search must find a division that fits.
        plans = self.plans_with_a_heavy_last_node()
        bounds = self.bounds()
        count = min(len(bounds) - 1, 12)
        self.assertGreater(count, nodes.EXHAUSTIVE_NODES, "the test model has too few cuts for a searched order")
        complete = len(self.model) + len(self.trainable)
        small = plans.ram(bounds[1], bounds[2]) + 1000
        ram_budgets = [10**6] + [small] * (count - 3) + [10**6, 10**6]  # the large nodes at the end of the list
        budgets, extras = [complete] * count, [0] * count
        order, starts = nodes.fitting_order(self.sizes, budgets, extras, ram_budgets, plans)
        self.assertEqual(order[0], 0)
        self.assertEqual(sorted(order), list(range(count)))
        picked = [ram_budgets[index] for index in order]
        self.assertEqual(picked[-1], 10**6)  # a large node trains the classifier
        self.assertLessEqual(max(self.fills(starts, budgets, extras, picked, plans)), 1.0)
        with self.assertRaisesRegex(nodes.NodesError, "fits no order"):
            nodes.fitting_order(self.sizes, budgets, extras, [10**6] + [small] * (count - 1), plans)
        with self.assertRaisesRegex(nodes.NodesError, "fits no order"):  # more nodes than parts of the model
            nodes.fitting_order(self.sizes, [complete] * len(bounds), [0] * len(bounds), [10**6] * len(bounds), plans)

    def test_searched_order_is_as_good_as_trying_every_order(self):
        plans = self.plans_with_a_heavy_last_node()
        bounds = self.bounds()
        complete = len(self.model) + len(self.trainable)
        small = plans.ram(bounds[1], bounds[2]) + 1000
        budgets, extras = [complete, complete // 2, complete, complete // 3, complete], [3000, 100, 100, 100, 100]
        ram_budgets = [10**6, small, 10**6, small, 2 * small]
        exhaustive = nodes.fitting_order(self.sizes, budgets, extras, ram_budgets, plans)
        saved = nodes.EXHAUSTIVE_NODES
        nodes.EXHAUSTIVE_NODES = 2
        try:
            searched = nodes.fitting_order(self.sizes, budgets, extras, ram_budgets, plans)
        finally:
            nodes.EXHAUSTIVE_NODES = saved

        def largest(result):
            order, starts = result
            pick = lambda values: [values[index] for index in order]  # noqa: E731
            return max(self.fills(starts, pick(budgets), pick(extras), pick(ram_budgets), plans))

        self.assertAlmostEqual(largest(searched), largest(exhaustive), places=12)

    def test_best_worker_fill(self):
        plans = self.plans_with_a_heavy_last_node()
        bounds = self.bounds()
        complete = len(self.model) + len(self.trainable)
        smallest_ram = min(plans.ram(a, b) for a, b in itertools.combinations(bounds[1:], 2))
        self.assertLess(nodes.best_worker_fill(self.sizes, complete, 100, 10**6, plans), 1.0)
        self.assertGreater(nodes.best_worker_fill(self.sizes, complete, 100, smallest_ram - 1, plans), 1.0)
        self.assertLessEqual(nodes.best_worker_fill(self.sizes, complete, 100, smallest_ram, plans), 1.0)
        smallest_flash = min(self.sizes.bytes(a, b) for a, b in itertools.combinations(bounds[1:], 2))
        self.assertGreater(nodes.best_worker_fill(self.sizes, smallest_flash + 99, 100), 1.0)
        self.assertLessEqual(nodes.best_worker_fill(self.sizes, smallest_flash + 100, 100), 1.0)

    def test_written_images(self):
        out = os.path.join(self.directory, "written")
        starts = nodes.even_starts(self.sizes.cuts, self.sizes.layers, 3)
        description = nodes.write_node_images(self.model, self.trainable, starts, out, [7, 1, 1], [10**7] * 3, "test")
        self.assertEqual(nodes.load_description(out), description)
        self.assertEqual((description["nodes"], description["split"], description["how"]), (3, starts[1:], "test"))
        parts = []
        for entry in description["node_images"]:
            folder = os.path.join(out, f"node{entry['node']}")
            with open(os.path.join(folder, "model.hex"), "rb") as model, open(os.path.join(folder, "model_trainable.hex"), "rb") as trainable:
                parts.append((model.read(), trainable.read()))
            decoded = read_model(*parts[-1])
            self.assertEqual((decoded.partition["firstLayer"], decoded.partition["lastLayer"]), (entry["first"], entry["last"]))
            self.assertEqual(entry["case_bytes"], entry["model_bytes"] + entry["trainable_bytes"] + (7 if entry["node"] == 0 else 1))
        joined = join_partitions(parts)
        self.assertEqual((joined.model, joined.trainable), (self.model, self.trainable))
        self.assertIn("3 nodes (test)", nodes.describe(description))
        with open(os.path.join(out, "partitions.json"), "w", encoding="utf-8") as handle:
            json.dump({"format": "something else"}, handle)
        with self.assertRaisesRegex(nodes.NodesError, "not a description"):
            nodes.load_description(out)

    def test_split_case_script(self):
        out = os.path.join(self.case, nodes.NODES_DIRECTORY)
        status, text, _ = run_script(split_case.main, ["--case", self.case, "--nodes", "3"])
        self.assertEqual(status, 0, text)
        self.assertEqual(nodes.load_description(out)["split"], nodes.even_starts(self.sizes.cuts, self.sizes.layers, 3)[1:])
        cuts = self.sizes.cuts
        status, text, _ = run_script(split_case.main, ["--case", self.case, "--split", f"{cuts[0]},{cuts[-1]}"])
        self.assertEqual(status, 0, text)
        self.assertEqual(nodes.load_description(out)["split"], [cuts[0], cuts[-1]])
        self.assertFalse(os.path.exists(os.path.join(out, "node3")))
        complete = len(self.model) + len(self.trainable) + os.path.getsize(os.path.join(self.case, "dataset.bin")) + 4096
        status, text, _ = run_script(split_case.main, ["--case", self.case, "--budgets", f"{complete},{complete}"])
        self.assertEqual(status, 0, text)
        self.assertIn("flash", text)
        status, _, error = run_script(split_case.main, ["--case", self.case, "--budgets", "1000,1000"])
        self.assertEqual(status, 1)
        self.assertIn("no division", error)
        status, _, error = run_script(split_case.main, ["--case", self.case, "--split", "2,1"])
        self.assertEqual(status, 1)
        self.assertIn("increasing", error)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            split_case.main(["--case", self.case, "--budgets", "1,1", "--ram-budgets", "1,1"])  # needs --planner

    def test_the_log_names_the_partition_image(self):
        lines = [
            "@tc begin format=1 training=enabled",
            "@tc model layers=80 model_bytes=1587192 trainable_bytes=20520 inputs=3072 outputs=10 fingerprint=223fd012 trainable_crc=8944b949",
            "@tc partition_image first=0 last=29 model_bytes=98792 trainable_bytes=0 trainable_offset=0 crc=f6bdc01f",
        ]
        log = parse_log(support.finish_log(lines))
        self.assertEqual(log.model["model_bytes"], "1587192")
        self.assertEqual(log.partition_image, {"first": 0, "last": 29, "model_bytes": 98792, "trainable_bytes": 0, "trainable_offset": 0, "crc": "f6bdc01f"})
        self.assertEqual(parse_log(support.finish_log(lines[:2])).partition_image, {})


if __name__ == "__main__":
    unittest.main()
