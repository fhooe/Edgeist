"""How long a sample takes on a division of a model over boards: compute and transfer, from measurements.

Edgeist runs a sample through the chain of nodes one at a time (doc/distributed_protocol.md):
node 0 computes its layers and sends a `Train` frame (activations and the expected output) to
node 1, ..., the last node computes the loss and the gradient goes back in `Backward` frames; for
inference an `Inference` frame goes down and the model output comes back in `InferenceResult`
over every hop. The time of a sample is therefore the sum of the compute time of every node and
the transfer time of every frame, and spreading a model over more boards divides its memory,
not its time (examples/train_compare/README.md, section 14.3).

The model of this module:

* **Work** of a layer: its multiply-accumulates (Linear: its weights; Conv2D: its weights times the
  output positions; LSTM/GRU: their weights times the time steps), or, for a layer without
  weights, its output elements (pooling: input elements). Training adds the backward pass through
  the layers from the first trained one on: twice the work for a trained layer (the gradient of
  its input and of its weights), once for the others, and the parameter update once per micro-batch.
* **Speed** of a kind of board: seconds per unit of work, from a measured run of a whole model on
  that board alone (its inference time per sample divided by the model's work). The runs are the
  single-controller runs of this dashboard (`<data>/runs/*`, read from their `compare_boards.txt`)
  and the measurements stated in the repository (``DOCUMENTED``), each with its source.
* **Transfer**: per frame half the measured UDP round trip of each of the two boards plus its bytes
  over the slower of the two boards' measured TCP rates (``LINKS``, boards/README.md and the boards'
  READMEs).

It is a model calibrated with measurements, not a measurement: a layer's real speed depends on its
kind (a depthwise convolution is slower per MAC than a pointwise one), and the network's latency
varies (the phone hotspot by up to 2 s). README.md (next to this file) says how it compares with
measured clusters.
"""

from __future__ import annotations

import glob
import itertools
import json
import math
import os
import re
from dataclasses import dataclass

from resources import ROOT, Source, find_line

FRAME_HEADER = 20  # doc/distributed_protocol.md, "Frame format"
TRAIN_FIXED = 12  # u32 RNG state, u32 activation count, u32 target count
BACKWARD_FIXED = 12  # f32 loss, u32 RNG state, u32 gradient count
INFERENCE_FIXED = 4  # u32 count
CONTROL_BYTES = 28  # BeginBatch / Update and their Ack: a header and a few words


def elements(shape) -> int:
    return int(math.prod(shape)) if shape else 0


def layer_work(layer: dict) -> int:
    """Forward work of a layer: multiply-accumulates, or elements for a layer without weights."""
    weights = layer.get("weights_trainable", 0) + layer.get("weights_frozen", 0)
    kind = layer["kind"]
    if kind == "Conv2D":
        out = layer["output"]
        return weights * out[1] * out[2]
    if kind == "Linear":
        return weights
    if kind in ("LSTM", "GRU"):
        return weights * max(1, layer["input"][0])
    if kind in ("Flatten", "Dropout"):
        return 0
    if kind in ("AdaptiveAvgPool2D", "AdaptiveAvgPool1D", "MaxPool2D"):
        return elements(layer["input"])
    return elements(layer["output"])


def has_params(layer: dict) -> bool:
    return layer.get("weights_trainable", 0) + layer.get("bias_trainable", 0) > 0


def trained_indices(model: dict, training: dict) -> list[int]:
    """The layers the training mode updates (checks.trained_layers, repeated here to keep this module free of the checks)."""
    with_params = [layer["index"] for layer in model["layers"] if has_params(layer)]
    mode = training.get("mode", "inference")
    if mode == "full":
        return with_params
    if mode == "last_layer":
        return with_params[-1:]
    if mode == "frozen_prefix":
        return [index for index in with_params if index >= int(training.get("frozen_prefix", 0) or 0)]
    return []


@dataclass
class Work:
    """Forward and training work of every layer of a model, for one training setting."""

    forward: list[int]
    training: list[float]  # forward + backward (+ the update spread over the micro-batch)

    @classmethod
    def of(cls, model: dict, training: dict, micro_batch: int = 8) -> "Work":
        layers = model["layers"]
        forward = [layer_work(layer) for layer in layers]
        trained = set(trained_indices(model, training))
        first_backward = min(trained) if trained else len(layers)
        total = []
        for layer, work in zip(layers, forward):
            index = layer["index"]
            backward = 0.0
            if index >= first_backward:
                backward = 2.0 * work if index in trained else float(work)
            update = (layer.get("weights_trainable", 0) + layer.get("bias_trainable", 0)) / max(1, micro_batch) if index in trained else 0.0
            total.append(work + backward + update)
        return cls(forward, total)

    def forward_sum(self, first: int, last: int) -> int:
        return sum(self.forward[first:last])

    def training_sum(self, first: int, last: int) -> float:
        return sum(self.training[first:last])


# --- Measured links -----------------------------------------------------------------------------

@dataclass
class Link:
    """A board's network as measured from the laptop: UDP echo round trip of 1 KiB, TCP echo rate."""

    round_trip: float  # seconds
    rate: float  # bytes per second
    source: Source

    def as_dict(self) -> dict:
        return {"round_trip_ms": round(self.round_trip * 1e3, 3), "rate_kib_s": round(self.rate / 1024, 1), "source": self.source.as_dict()}


KIB = 1024.0
MB = 1e6


def _links() -> dict[str, Link]:
    table = "boards/README.md"
    return {
        "nucleo-h563zi": Link(0.50e-3, 6.8 * MB, find_line(table, "| NUCLEO-H563ZI | 0.15 ms |")),
        "nucleo-f767zi": Link(0.46e-3, 6.6 * MB, find_line(table, "| NUCLEO-F767ZI | 0.37 ms |")),
        "nucleo-n657x0-q": Link(0.45e-3, 7.3 * MB, find_line(table, "| NUCLEO-N657X0-Q | 0.15 ms |")),
        "frdm-mcxn947": Link(0.52e-3, 4.0 * MB, find_line(table, "| FRDM-MCXN947 | 0.20 ms |")),
        "mcbstm32f200": Link(0.48e-3, 4.0 * MB, find_line(table, "| MCBSTM32F200 | 0.15 ms |")),
        "esp32-thing-plus": Link(26e-3, 143 * KIB, find_line(table, "UDP echo 26 ms per round trip")),
        "codecell-c6": Link(21e-3, 277 * KIB, find_line(table, "the CodeCell C6 in the same WLAN")),
        "wemos-lolin32": Link(9.4e-3, 181 * KIB, find_line(table, "the Wemos LOLIN32: UDP echo 9.4 ms")),
        "d1-mini-esp32": Link(4.1e-3, 282 * KIB, find_line(table, "the D1 Mini ESP32: UDP echo 4.1 ms")),
        # 21 to 67 ms: the middle of the range.
        "heltec-wifi-kit-8": Link(44e-3, 165 * KIB, find_line(table, "Heltec WiFi Kit 8 (ESP8266): UDP echo 21 to")),
        # 10 to 12 ms and 370 to 480 KiB/s: the middle of the ranges.
        "psoc-edge-e84-ai": Link(11e-3, 425 * KIB, find_line("boards/psoc-edge-e84-ai/README.md", "UDP echo 10 to 12 ms")),
        "raspberry-pi-zero-w": Link(4.3e-3, 890 * KIB, find_line("boards/raspberry-pi-zero-w/README.md", "UDP echo 100 of 100 at 4.3 ms")),
        # The hotspot: TCP 164 KiB/s measured; its UDP round trips spread from 10 to 890 ms (ping of 1 KiB),
        # without a stated average: the round trip of the PSOC in the same hotspot stands in.
        "sipeed-m0s-dock": Link(11e-3, 164 * KIB, find_line("boards/sipeed-m0s-dock/README.md", "correctly at 164 KiB/s")),
    }


LINKS = _links()


def hop_seconds(kind_a: str, kind_b: str, size: int) -> float:
    """One frame of ``size`` bytes from a board of kind a to one of kind b."""
    a, b = LINKS[kind_a], LINKS[kind_b]
    return (a.round_trip + b.round_trip) / 4.0 + size / min(a.rate, b.rate)


# --- Measured speeds ------------------------------------------------------------------------------

@dataclass
class Point:
    """A model measured on one board alone: inference and training time per sample."""

    kind: str
    case: str  # the case directory of the model (model.hex, recipe.json)
    inference: float  # seconds per sample
    training: float | None
    mode: str
    source: str
    line: int | None = None

    def as_dict(self) -> dict:
        return {"kind": self.kind, "case": self.case, "inference_ms": round(self.inference * 1e3, 3),
                "training_ms": round(self.training * 1e3, 3) if self.training else None, "mode": self.mode, "source": self.source, "line": self.line}


#: "64 samples evaluated in 5.0 s, 512 trained in 40.7 s": a train_compare run as a board's README states it.
STATED_RUN = re.compile(r"(\d+) samples evaluated in ([0-9.]+) s,\s+(\d+) trained in ([0-9.]+) s")


def stated_run(path: str) -> tuple[float, float, int] | None:
    """The times per sample (inference, training) of the run a README states, and its line; None without one."""
    try:
        with open(os.path.join(ROOT, path), encoding="utf-8", errors="replace") as handle:
            text = handle.read()
    except OSError:
        return None
    match = STATED_RUN.search(text)
    if match is None:
        return None
    evaluated, seconds, trained, training_seconds = match.groups()
    return float(seconds) / int(evaluated), float(training_seconds) / int(trained), text.count("\n", 0, match.start()) + 1


def documented_points() -> list[Point]:
    """Single-board runs stated in the repository, with the case of their model."""
    stated = []
    # The Sipeed M0S Dock's README states its run in words; its numbers are read from there, so that
    # they follow the README when the firmware gets faster (-O2 since 2026-11-23).
    sipeed = "boards/sipeed-m0s-dock/README.md"
    times = stated_run(sipeed)
    if times is not None:
        stated.append(("sipeed-m0s-dock", "build/train_compare/mobilenet", times[0], times[1], "last_layer", sipeed, times[2]))
    for kind, case, inference, training, mode, path, phrase in (
        ("nucleo-h563zi", "build/cluster_tests/mobilenet_v3/case", 19.7e-3, 20.5e-3, "last_layer", "examples/train_compare/README.md",
         "The same MobileNetV3-Small case on a single NUCLEO-H563ZI"),
        ("mcbstm32f200", "build/train_compare/gru", 27.2e-3, 57.8e-3, "full", "boards/mcbstm32f200/README.md", "inference 27.2 ms, training 57.8 ms"),
    ):
        stated.append((kind, case, inference, training, mode, path, find_line(path, phrase).line))
    return [Point(kind, case, inference, training, mode, path, line) for kind, case, inference, training, mode, path, line in stated
            if os.path.exists(os.path.join(ROOT, case, "model.hex"))]


TIME_LINE = re.compile(r"^\s*(inference before training|training)\s+(\d+) samples\s+([0-9.]+) s\s+([0-9.]+) ms per sample", re.MULTILINE)


def measured_points(runs: str) -> list[Point]:
    """Single-controller runs of this dashboard that passed: their board, case and times."""
    points = []
    for state_path in sorted(glob.glob(os.path.join(runs, "*", "state.json"))):
        folder = os.path.dirname(state_path)
        try:
            with open(state_path, encoding="utf-8") as handle:
                state = json.load(handle)
            with open(os.path.join(folder, "compare_boards.txt"), encoding="utf-8") as handle:
                report = handle.read()
        except (OSError, ValueError):
            continue
        if (state.get("test") or {}).get("scope") != "single" or not state.get("pass") or len(state.get("nodes", [])) != 1:
            continue
        times = {name: float(ms) * 1e-3 for name, _, _, ms in TIME_LINE.findall(report)}
        if "inference before training" not in times or not os.path.exists(os.path.join(folder, "case", "model.hex")):
            continue
        points.append(Point(state["nodes"][0]["kind"], os.path.relpath(os.path.join(folder, "case"), ROOT), times["inference before training"],
                            times.get("training"), (state["test"].get("training") or {}).get("mode", "last_layer"),
                            os.path.relpath(os.path.join(folder, "compare_boards.txt"), ROOT)))
    return points


@dataclass
class Speed:
    """Seconds per unit of forward work on a kind of board, and the run it comes from."""

    per_work: float
    point: Point
    work: int

    def as_dict(self) -> dict:
        return {"ns_per_work": round(self.per_work * 1e9, 3), "work": self.work, **self.point.as_dict()}


def calibrate(points: list[Point], describe) -> dict[str, Speed]:
    """Speed of every kind of board with a measured point.

    A run of this dashboard beats a run stated in the repository; of the dashboard's runs the newest
    counts (``points`` in the order of the runs: the firmware of a board gets faster or slower), of
    the stated ones the one with the most work (the least overhead per unit).
    ``describe(model, trainable)`` is edgeist-plan-model describe.
    """
    speeds: dict[str, Speed] = {}
    for point in points:
        case = os.path.join(ROOT, point.case)
        model = describe(os.path.join(case, "model.hex"), os.path.join(case, "model_trainable.hex"))
        work = sum(layer_work(layer) for layer in model["layers"])
        if work <= 0:
            continue
        speed = Speed(point.inference / work, point, work)
        current = speeds.get(point.kind)
        measured, current_measured = point.source.startswith("build/"), current is not None and current.point.source.startswith("build/")
        if current is None or (measured and not current_measured) or (measured and current_measured) or \
                (not measured and not current_measured and work > current.work):
            speeds[point.kind] = speed
    return speeds


# --- Times of a division ------------------------------------------------------------------------------


def micro_batch(case_recipe: dict | None) -> int:
    return int((case_recipe or {}).get("micro_batch_size", 8) or 8)


def division_times(model: dict, kinds: list[str], starts: list[int], training: dict, speeds: dict[str, Speed], batch: int = 8) -> dict:
    """Time per sample of the division ``starts`` (first layer of every node) over boards of ``kinds``, inference and (when it trains) training."""
    layers = model["layers"]
    count = len(layers)
    bounds = list(starts) + [count]
    work = Work.of(model, training, batch)
    trains = training.get("mode", "inference") != "inference"
    trained = trained_indices(model, training)
    first_trained = min(trained) if trained else count
    output = elements(model["output"])
    missing = sorted({kind for kind in kinds if kind not in speeds} | {f"{kind} (network)" for kind in kinds if kind not in LINKS})
    nodes, links = [], []
    for index, kind in enumerate(kinds):
        first, last = bounds[index], bounds[index + 1]
        speed = speeds.get(kind)
        entry = {"node": index, "kind": kind, "first": first, "last": last, "work": work.forward_sum(first, last)}
        if speed:
            entry["inference_ms"] = work.forward_sum(first, last) * speed.per_work * 1e3
            entry["training_ms"] = work.training_sum(first, last) * speed.per_work * 1e3 if trains else None
        nodes.append(entry)
    for index in range(1, len(kinds)):
        a, b = kinds[index - 1], kinds[index]
        cut = bounds[index]
        activations = elements(layers[cut - 1]["output"])
        link = {"from": index - 1, "to": index, "cut": cut, "activations": activations,
                "inference_bytes": [FRAME_HEADER + INFERENCE_FIXED + 4 * activations, FRAME_HEADER + INFERENCE_FIXED + 4 * output]}
        known = a in LINKS and b in LINKS and kinds[0] in LINKS
        link["inference_ms"] = (hop_seconds(a, b, link["inference_bytes"][0]) + hop_seconds(b, a, link["inference_bytes"][1])) * 1e3 if known else None
        if trains:
            gradient = activations if first_trained < cut else 0
            link["training_bytes"] = [FRAME_HEADER + TRAIN_FIXED + 4 * (activations + output), FRAME_HEADER + BACKWARD_FIXED + 4 * gradient]
            if known:
                # BeginBatch and Update with their Ack, once per micro-batch, from node 0 to this worker.
                control = 2 * (hop_seconds(kinds[0], b, CONTROL_BYTES) + hop_seconds(b, kinds[0], CONTROL_BYTES)) / max(1, batch)
                link["training_ms"] = (hop_seconds(a, b, link["training_bytes"][0]) + hop_seconds(b, a, link["training_bytes"][1]) + control) * 1e3
            else:
                link["training_ms"] = None
        links.append(link)
    result = {"nodes": nodes, "links": links, "missing": missing, "complete": not missing}
    if not missing:
        result["inference_ms"] = sum(node["inference_ms"] for node in nodes) + sum(link["inference_ms"] for link in links)
        result["compute_inference_ms"] = sum(node["inference_ms"] for node in nodes)
        if trains:
            result["training_ms"] = sum(node["training_ms"] for node in nodes) + sum(link["training_ms"] for link in links)
            result["compute_training_ms"] = sum(node["training_ms"] for node in nodes)
        # Were samples pipelined (Edgeist does not), the slowest stage would set the pace.
        key = "training_ms" if trains else "inference_ms"
        stages = [nodes[0][key]] + [nodes[index][key] + links[index - 1][key] for index in range(1, len(nodes))]
        result["bottleneck_ms"] = max(stages)
    return result


def fit_by_time(model: dict, sizes, plans, entries: list[dict], kinds: list[str], training: dict, speeds: dict[str, Speed], budgets: list[int],
                ram_budgets: list[int], extras: list[int], batch: int = 8, exhaustive: int = 6) -> tuple[list[int], list[int], float]:
    """The order of the boards behind node 0 and the split with the least time per sample that fits every board (flash and RAM).

    The time is that of training when the test trains, else that of inference. Up to ``exhaustive``
    boards every order is tried, with more a swap search from the given order. Returns (order,
    starts, milliseconds). Raises ValueError when a board has no measured speed or nothing fits.
    """
    missing = sorted({kind for kind in kinds if kind not in speeds})
    if missing:
        raise ValueError(f"no measured speed for {', '.join(missing)}: run a test of a case on that board alone first (it calibrates the time)")
    no_link = sorted({kind for kind in kinds if kind not in LINKS})
    if no_link:
        raise ValueError(f"no measured network for {', '.join(no_link)}")
    layers = model["layers"]
    count = len(layers)
    work = Work.of(model, training, batch)
    trains = training.get("mode", "inference") != "inference"
    trained = trained_indices(model, training)
    first_trained = min(trained) if trained else count
    output = elements(model["output"])
    bounds = [0] + list(sizes.cuts) + [count]
    position = {boundary: index for index, boundary in enumerate(bounds)}
    prefix_forward = list(itertools.accumulate([0] + work.forward))
    prefix_training = list(itertools.accumulate([0] + work.training))

    def compute(kind: str, first: int, last: int) -> float:
        per = speeds[kind].per_work
        if trains:
            return (prefix_training[last] - prefix_training[first]) * per
        return (prefix_forward[last] - prefix_forward[first]) * per

    def link(kind_a: str, kind_b: str, kind_0: str, cut: int) -> float:
        activations = elements(layers[cut - 1]["output"])
        if not trains:
            return hop_seconds(kind_a, kind_b, FRAME_HEADER + INFERENCE_FIXED + 4 * activations) + hop_seconds(kind_b, kind_a, FRAME_HEADER + INFERENCE_FIXED + 4 * output)
        gradient = activations if first_trained < cut else 0
        control = 2 * (hop_seconds(kind_0, kind_b, CONTROL_BYTES) + hop_seconds(kind_b, kind_0, CONTROL_BYTES)) / max(1, batch)
        return (hop_seconds(kind_a, kind_b, FRAME_HEADER + TRAIN_FIXED + 4 * (activations + output))
                + hop_seconds(kind_b, kind_a, FRAME_HEADER + BACKWARD_FIXED + 4 * gradient) + control)

    def fits(node: int, first: int, last: int) -> bool:
        flash = (sizes.bytes(first, last) + extras[node]) <= budgets[node]
        return flash and plans.ram(first, last) <= ram_budgets[node]

    def best(order: list[int]) -> tuple[float, list[int]] | None:
        nodes = len(order)
        table: list[dict[int, tuple[float, int]]] = [dict() for _ in range(nodes)]
        kind_0 = kinds[order[0]]
        for last in bounds[1:]:
            if fits(order[0], 0, last):
                table[0][last] = (compute(kind_0, 0, last), 0)
        for node in range(1, nodes):
            kind, previous = kinds[order[node]], kinds[order[node - 1]]
            for last in bounds[node + 1:]:
                choice = None
                for first in bounds[node:position[last]]:
                    if first not in table[node - 1] or not fits(order[node], first, last):
                        continue
                    total = table[node - 1][first][0] + compute(kind, first, last) + link(previous, kind, kind_0, first)
                    if choice is None or total < choice[0]:
                        choice = (total, first)
                if choice is not None:
                    table[node][last] = choice
        if count not in table[nodes - 1]:
            return None
        total = table[nodes - 1][count][0]
        starts = [count]
        for node in range(nodes - 1, -1, -1):
            starts.append(table[node][starts[-1]][1])
        return total, list(reversed(starts))[:-1]

    budgets, ram_budgets, extras = list(budgets), list(ram_budgets), list(extras)
    count_nodes = len(entries)
    if count_nodes > len(bounds) - 1:
        raise ValueError(f"the model can be divided into {len(bounds) - 1} parts at most")
    candidates: list[tuple[float, list[int], list[int]]] = []
    if count_nodes <= exhaustive:
        orders = [[0, *rest] for rest in itertools.permutations(range(1, count_nodes))]
        for order in orders:
            found = best(order)
            if found:
                candidates.append((found[0], order, found[1]))
    else:
        order = list(range(count_nodes))
        found = best(order)
        current = (found[0], order, found[1]) if found else None
        improved = True
        while improved:
            improved = False
            for i in range(1, count_nodes):
                for j in range(i + 1, count_nodes):
                    trial = list(current[1] if current else order)
                    trial[i], trial[j] = trial[j], trial[i]
                    found = best(trial)
                    if found and (current is None or found[0] < current[0] - 1e-12):
                        current, improved = (found[0], trial, found[1]), True
        if current:
            candidates.append(current)
    if not candidates:
        raise ValueError("no division of the model fits these boards")
    total, order, starts = min(candidates, key=lambda item: item[0])
    return order, starts, total * 1e3
