#!/usr/bin/env python3
"""CTest driver: the whole workflow of examples/train_compare for one small case.

    run_flow.py --device <edgeist-train-compare> --work-dir <dir> --arch <arch> [options] [-- export options]

runs the commands of README.md one after the other, as a user would:

1. ``export_case.py`` (numpy backend) with the host device program as planner,
2. the host device program on the case, with exactly the arena the planner asked for,
3. ``train_pc.py`` with its default backend: numpy, and for an int8 case
   (``--data-type int8`` among the export options) the int8 simulation and numpy,
4. ``compare.py``, which must report that both sides agree within the tolerances. For an
   int8 case that means identical int8 weights, and the report must show the fp32 training
   beside the device.

``--nodes N`` runs the device program as an in-process cluster of N nodes (``--nodes`` of
edgeist-train-compare: the layers divided over the nodes, every node with the arena it
measured) instead of on one device; the comparison with the PC is the same. Every node holds
the partition image of its own layers only: ``split_case.py`` writes them (the layers
divided evenly), the device program runs them (``--node-images``), and the images that the
device program cuts itself (``--write-node-images``) must be the same bytes.

``--inference-only`` is for a build without training support: the device evaluates only, and
the comparison covers that. ``--require-clipping`` is for a case whose recipe clips the
gradient: the PC training must report that the clipping acted in at least one step, so that
the case tests what its name says.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys

EXAMPLE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(command: list[str], expected_status: int = 0) -> str:
    print("$ " + " ".join(command), flush=True)
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    output = completed.stdout + completed.stderr
    print(output, flush=True)
    if completed.returncode != expected_status:
        sys.exit(f"FAILED: exit status {completed.returncode}, expected {expected_status}: {' '.join(command)}")
    return output


def require(condition: bool, message: str) -> None:
    if not condition:
        sys.exit(f"FAILED: {message}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True, help="path of edgeist-train-compare")
    parser.add_argument("--work-dir", required=True, help="case directory; removed and written again")
    parser.add_argument("--arch", required=True)
    parser.add_argument("--inference-only", action="store_true")
    parser.add_argument("--require-clipping", action="store_true")
    parser.add_argument("--nodes", type=int, default=1, help="run the device program on an in-process cluster of this many nodes")
    parser.add_argument("export_options", nargs="*", help="further options of export_case.py, after --")
    args = parser.parse_args()

    python = [sys.executable, "-B"]
    work = args.work_dir
    shutil.rmtree(work, ignore_errors=True)
    log = os.path.join(work, "device.log")

    run(
        python
        + [os.path.join(EXAMPLE_DIR, "export_case.py"), "--arch", args.arch, "--out", work, "--planner", args.device]
        + args.export_options
    )
    with open(os.path.join(work, "manifest.json"), encoding="utf-8") as handle:
        manifest = json.load(handle)
    plan = manifest["memory_plan"]

    require("error" not in plan, f"the planner turned the model down: {plan.get('error')}")
    require(manifest["board"]["arena_needed_bytes"] == plan["needs"]["arena"], "manifest: arena numbers disagree")
    if args.nodes > 1:
        # Distributed: every node holds the partition image of its own layers. The exporter writes
        # them; the device program, which cuts its own without --node-images, must cut the same bytes.
        node_images = os.path.join(work, "nodes")
        run(python + [os.path.join(EXAMPLE_DIR, "split_case.py"), "--case", work, "--nodes", str(args.nodes)])
        own_cut = os.path.join(work, "nodes_device")
        run([args.device, "--case", work, "--nodes", str(args.nodes), "--plan-only", "--write-node-images", own_cut])
        for node in range(args.nodes):
            for name in ("model.hex", "model_trainable.hex"):
                with open(os.path.join(node_images, f"node{node}", name), "rb") as a, open(os.path.join(own_cut, f"node{node}", name), "rb") as b:
                    require(a.read() == b.read(), f"node {node}: the exporter and the device program cut different {name}")
        output = run([args.device, "--case", work, "--log", log, "--node-images", node_images])
        require(f"node {args.nodes - 1}: layers" in output, f"the device program did not run on {args.nodes} nodes")
        require("each with the partition image of its own layers" in output, "the nodes did not run with partition images")
    else:
        # The device program with exactly the arena it asked for, as on a board.
        output = run([args.device, "--case", work, "--log", log, "--arena-bytes", str(plan["needs"]["arena"])])
    require("Accuracy before training" in output, "the device program printed no summary")
    quantized = manifest["data_type"] == "int8"
    require(quantized == ("int8" in args.export_options), "manifest: the data type is not the one that was asked for")
    if quantized:
        files = manifest["files"]
        require(manifest["quantization"]["input_zero_point"] == -128, "manifest: an int8 case uses the inference_u8 input convention")
        require(files["model_trainable.hex"]["bytes"] == plan["needs"]["weights"], "the device does not copy exactly the trainable image")
        elements = manifest["dataset"]["dims"][0] * manifest["dataset"]["dims"][1] * manifest["dataset"]["dims"][2]
        require(plan["needs"]["sample_buffers"] < 4 * elements, "an int8 case needs no float32 input buffer")
    output = run(python + [os.path.join(EXAMPLE_DIR, "train_pc.py"), "--case", work])
    require(("int8 arithmetic simulated" in output) == quantized, "train_pc.py did not choose the backends of the case")
    if args.require_clipping:
        clipped = re.search(r"clipped to \S+ in (\d+) of (\d+) steps", output)
        require(clipped is not None, "the PC training did not report gradient clipping")
        require(int(clipped.group(1)) > 0, "the gradient clipping of this case never acted; lower --gradient-clip-norm")
    compare = python + [os.path.join(EXAMPLE_DIR, "compare.py"), "--case", work]
    if args.inference_only:
        output = run(compare, expected_status=1)
        require("the device did not train" in output, "compare.py accepted a log without training")
        compare.append("--inference-only")
    output = run(compare)
    require("Verdict: PASS" in output, "compare.py did not report PASS")
    if quantized:
        require("int8 on the device beside the fp32 training" in output, "the comparison does not show the fp32 training beside the device")
        if not args.inference_only:
            require("classifier.weight (int8)" in output, "the comparison did not compare the int8 weights")
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
