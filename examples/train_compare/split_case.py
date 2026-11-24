#!/usr/bin/env python3
"""Writes the partition images of the nodes of a cluster for a case of examples/train_compare.

    python3 examples/train_compare/split_case.py --case build/v3 --nodes 5
    python3 examples/train_compare/split_case.py --case build/v3 --split 59,67,75,79
    python3 examples/train_compare/split_case.py --case build/v3 --budgets 1667484,1360748,817852,1746124,571344

Every node of a distributed run embeds the partition image of its own layers
(doc/file_format.md, section 3.3): the headers of all layers, the parameters of its own and,
as trainable image, the window of its layers in the complete trainable image. A model can
then be larger than any single node. The images go to <case>/nodes (or --out):

    partitions.json              the division, the images, the complete images they belong to
    node<k>/model.hex            partition image of node k
    node<k>/model_trainable.hex

``edgeist-train-compare --node-images <case>/nodes`` runs them on an in-process cluster, and
the firmware build of a cluster node embeds its images (EDGEIST_BOARD_CASE_DIR=<case>,
boards/common/cmake/EdgeistFirmware.cmake).

The division: ``--split`` (first layer of node 1, 2, ...), or ``--budgets`` (bytes of flash
every node has for the files of the case: its images and the recipe, on node 0 also the data
set), which takes the division in which the fullest node is least full, or ``--nodes`` alone,
which divides the layers evenly on the valid cuts as edgeist-train-compare does by default.
With ``--ram-budgets`` (bytes of RAM every node has for its arena, its trainable image and the
heap of the runtime's tables) and ``--planner <edgeist-train-compare>`` the RAM of every node
counts as well: the device program plans what each layer range needs. The partition images are
checked: together they give the complete images back.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_compare import nodes  # noqa: E402
from nmcm_common.nmcf import FormatError  # noqa: E402


def parse_list(text: str, what: str) -> list[int]:
    try:
        values = [int(item) for item in text.split(",") if item.strip()]
    except ValueError:
        raise SystemExit(f"{what}: expected numbers separated by commas, got '{text}'") from None
    return values


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", required=True, help="case directory written by export_case.py")
    parser.add_argument("--nodes", type=int, default=None, help="number of nodes (default: from --split or --budgets)")
    parser.add_argument("--split", default=None, help="first layer of node 1, 2, ... (comma-separated)")
    parser.add_argument("--budgets", default=None, help="bytes of flash every node has for the files of the case (comma-separated, node 0 first)")
    parser.add_argument("--ram-budgets", default=None, help="with --budgets: bytes of RAM every node has for arena, trainable image and heap")
    parser.add_argument("--planner", default=None, help="path of edgeist-train-compare, for --ram-budgets")
    parser.add_argument("--out", default=None, help=f"directory to write (default: <case>/{nodes.NODES_DIRECTORY})")
    args = parser.parse_args(arguments)

    def read(name: str) -> bytes:
        with open(os.path.join(args.case, name), "rb") as handle:
            return handle.read()

    model, trainable = read("model.hex"), read("model_trainable.hex")
    extra_worker = len(read("recipe.bin"))
    extra_coordinator = extra_worker + len(read("dataset.bin"))
    try:
        sizes = nodes.image_sizes(model, trainable)
        budgets = parse_list(args.budgets, "--budgets") if args.budgets else None
        if args.split is not None:
            starts = [0] + parse_list(args.split, "--split")
            how = "given split"
        elif budgets is not None:
            extras = [extra_coordinator] + [extra_worker] * (len(budgets) - 1)
            ram_budgets = parse_list(args.ram_budgets, "--ram-budgets") if args.ram_budgets else None
            if ram_budgets is not None and not args.planner:
                parser.error("--ram-budgets needs --planner (the path of edgeist-train-compare)")
            plans = nodes.plan_ranges(args.planner, args.case) if ram_budgets is not None else None
            starts = nodes.fitting_starts(sizes, budgets, extras, ram_budgets, plans)
            how = "the fullest node least full" + (" (flash and RAM)" if plans is not None else " (flash)")
        elif args.nodes:
            starts = nodes.even_starts(sizes.cuts, sizes.layers, args.nodes)
            how = "layers divided evenly on valid cuts"
        else:
            parser.error("give --nodes, --split or --budgets")
        count = len(starts)
        if args.nodes is not None and args.nodes != count:
            parser.error(f"--nodes {args.nodes} but the division has {count} nodes")
        if budgets is not None and len(budgets) != count:
            parser.error(f"--budgets names {len(budgets)} nodes, the division has {count}")
        extras = [extra_coordinator] + [extra_worker] * (count - 1)
        out = args.out or os.path.join(args.case, nodes.NODES_DIRECTORY)
        if os.path.isdir(out):
            shutil.rmtree(out)  # images of another division must not stay behind
        ram = None
        if budgets is not None and args.ram_budgets and args.split is None:
            ends = starts[1:] + [sizes.layers]
            ram = [(plans.ram(first, last), budget) for first, last, budget in zip(starts, ends, ram_budgets)]
        description = nodes.write_node_images(model, trainable, starts, out, extras, budgets, how, ram)
    except (nodes.NodesError, FormatError) as error:
        print(f"split_case.py: {error}", file=sys.stderr)
        return 1
    if budgets is not None:
        for entry in description["node_images"]:
            if entry["case_bytes"] > entry["budget"]:
                print(f"split_case.py: node {entry['node']} needs {entry['case_bytes']} of {entry['budget']} bytes", file=sys.stderr)
                return 1
    print(nodes.describe(description))
    print(f"Written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
