"""The partition images of the nodes of a cluster: which layers each node holds, and the images it embeds.

A distributed run divides the layers of the model among the nodes. Every node embeds the
*partition image* of its own layers (``doc/file_format.md`` section 3.3): the headers of
all layers and the parameters of its own, and as trainable image the window of its layers
in the complete trainable image. A model can then be larger than any single node.

:func:`even_starts` divides the layers as the device program does by default
(``examples/common/include/default_partitions.hpp``); :func:`fitting_starts` chooses the
division in which the fullest node is least full, for given budgets of flash per node and,
with the memory plans of the device program (:func:`plan_ranges`), of RAM per node;
:func:`fitting_order` also chooses the order of the nodes behind node 0 (every order up to
:data:`EXHAUSTIVE_NODES` nodes, a local search with more), :func:`best_worker_fill` tells
whether a node can hold any part of the model at all.
:func:`write_node_images` writes the images of a division into a directory, in the layout
that ``edgeist-train-compare --node-images`` and the firmware build
(``boards/common/cmake/EdgeistFirmware.cmake``) read::

    <out>/partitions.json        the division, the images and the complete images they belong to
    <out>/node<k>/model.hex      partition image of node k
    <out>/node<k>/model_trainable.hex

The bytes are those of ``write_partition_image`` in the C++ runtime (``nmcm_common.nmcf.writer``).
"""

from __future__ import annotations

import itertools
import json
import math
import os
import subprocess
import zlib
from dataclasses import dataclass
from typing import Any, Sequence

import train_compare  # noqa: F401  (puts the exporter on sys.path)
from nmcm_common.nmcf import join_partitions, read_model, split_model, trainable_window, valid_cuts

FORMAT = "edgeist-train-compare-node-images"
VERSION = 1
#: The directory of a case that holds the partition images of its nodes.
NODES_DIRECTORY = "nodes"


#: Heap that the runtime of a node takes at start-up for its tables: one LayerInfo per layer
#: (172 bytes on a Cortex-M) and the per-layer tables of ModelRuntime, with the allocator's
#: overhead; estimated generously per layer, plus a fixed part for the C library.
HEAP_BYTES_PER_LAYER = 300
HEAP_FIXED_BYTES = 2048
#: Up to this many nodes :func:`fitting_order` tries every order of the nodes behind node 0
#: (7! = 5040 orders); with more it searches (:func:`_searched_order`), since 11! orders of a
#: cluster of twelve nodes would take hours.
EXHAUSTIVE_NODES = 8


class NodesError(RuntimeError):
    """A division that does not exist or does not fit."""


def firmware_arena(peak: int) -> int:
    """The arena a firmware gets for a node that needs ``peak`` bytes: 15 % and 2 KiB more, in whole KiB (cluster_test.py)."""
    return int(math.ceil((peak * 1.15 + 2048) / 1024.0)) * 1024


@dataclass
class RangePlans:
    """What a node needs for every layer range it could own, from ``edgeist-train-compare --plan-ranges``."""

    layers: int
    #: ``(first, last)`` -> bytes of arena (runtime, protocol buffers, on node 0 the sample buffers).
    arena: dict[tuple[int, int], int]
    #: ``(first, last)`` -> bytes of the node's trainable image (its SRAM copy).
    weights: dict[tuple[int, int], int]

    def ram(self, first: int, last: int) -> int:
        """RAM of a node with the layers ``[first, last)``: firmware arena, trainable image and the heap of its tables."""
        return firmware_arena(self.arena[(first, last)]) + self.weights[(first, last)] + HEAP_FIXED_BYTES + HEAP_BYTES_PER_LAYER * self.layers


def plan_ranges(planner: str, case: str) -> RangePlans:
    """Runs ``<planner> --case <case> --plan-ranges`` and reads its lines."""
    completed = subprocess.run([planner, "--case", case, "--plan-ranges"], capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise NodesError(f"{planner} --plan-ranges failed: {completed.stderr.strip() or completed.stdout.strip()}")
    layers, arena, weights = 0, {}, {}
    for line in completed.stdout.splitlines():
        fields = dict(item.split("=", 1) for item in line.split()[1:] if "=" in item)
        if line.startswith("range_plans "):
            layers = int(fields["layers"])
        elif line.startswith("range "):
            key = (int(fields["first"]), int(fields["last"]))
            arena[key], weights[key] = int(fields["arena"]), int(fields["weights"])
    if not layers or not arena:
        raise NodesError(f"{planner} --plan-ranges printed no plans")
    return RangePlans(layers, arena, weights)


def _align(value: int) -> int:
    return (value + 3) // 4 * 4


@dataclass
class ImageSizes:
    """What the partition images of a model weigh, for every layer range, without writing them."""

    layers: int
    cuts: list[int]
    #: Bytes of the model header, the offset table and the partition descriptor.
    header: int
    #: Per layer: bytes in a node that holds it, and in a node that holds its header only.
    full: list[int]
    stripped: list[int]
    decoded: Any

    def model_bytes(self, first: int, last: int) -> int:
        """Bytes of the partition image of the layers ``[first, last)``."""
        return self.header + sum(self.stripped) + sum(self.full[first:last]) - sum(self.stripped[first:last])

    def trainable_bytes(self, first: int, last: int) -> int:
        return trainable_window(self.decoded, first, last)[1]

    def bytes(self, first: int, last: int) -> int:
        return self.model_bytes(first, last) + self.trainable_bytes(first, last)


def image_sizes(model: bytes, trainable: bytes) -> ImageSizes:
    decoded = read_model(model, trainable)
    if decoded.layout != 3:
        raise NodesError("partition images need a model image of layout 3")
    count = len(decoded.layers)
    full = [_align(layer.size) for layer in decoded.layers]
    stripped = [_align(layer.header_size + 2 * layer.fields["predecessorNr"]) for layer in decoded.layers]
    header = 44 + 4 * count + 32
    return ImageSizes(count, valid_cuts(decoded), header, full, stripped, decoded)


def even_starts(cuts: Sequence[int], layers: int, nodes: int) -> list[int]:
    """The first layer of every node: the layers divided evenly on valid cuts.

    The same table as ``default_partitions()`` of the device program: boundary ``k`` is the
    valid cut closest to ``k * layers / nodes`` behind boundary ``k - 1`` that leaves a cut for
    every node still to come; of two cuts at the same distance the earlier one.
    """
    if nodes < 1:
        raise NodesError("a cluster has at least one node")
    available = len(cuts)
    if available + 1 < nodes:
        raise NodesError(f"the model has {available} valid cuts: it cannot be divided among {nodes} nodes")
    starts = [0]
    previous, used = 0, 0
    for node in range(1, nodes):
        even = node * layers // nodes
        needed_behind = nodes - 1 - node
        best, best_distance, best_index, index = 0, layers, used, used
        for boundary in cuts:
            if boundary <= previous:
                continue
            index += 1
            if available - index < needed_behind:
                break
            distance = abs(boundary - even)
            if distance < best_distance:
                best, best_distance, best_index = boundary, distance, index
            elif boundary > even:
                break
        starts.append(best)
        previous, used = best, best_index
    return starts


class _RangeCosts:
    """Flash (partition images) and RAM (:meth:`RangePlans.ram`) of every layer range, each computed once.

    The divisions of :func:`fitting_order` look at the same ranges for every order of the nodes.
    """

    def __init__(self, sizes: ImageSizes, plans: RangePlans | None) -> None:
        self.sizes, self.plans = sizes, plans
        self._flash: dict[tuple[int, int], int] = {}
        self._ram: dict[tuple[int, int], int] = {}

    def flash(self, first: int, last: int) -> int:
        key = (first, last)
        value = self._flash.get(key)
        if value is None:
            value = self._flash[key] = self.sizes.bytes(first, last)
        return value

    def ram(self, first: int, last: int) -> int:
        assert self.plans is not None
        key = (first, last)
        value = self._ram.get(key)
        if value is None:
            value = self._ram[key] = self.plans.ram(first, last)
        return value


def _best_division(sizes: ImageSizes, budgets: Sequence[int], extras: Sequence[int], ram_budgets: Sequence[int] | None,
                   plans: RangePlans | None, costs: _RangeCosts | None = None) -> tuple[float, float, list[int]]:
    """``(largest fill, sum of squared fills, starts)`` of the best division; see :func:`fitting_starts`."""
    costs = costs if costs is not None else _RangeCosts(sizes, plans)
    nodes = len(budgets)
    if nodes < 1 or len(extras) != nodes or any(budget <= 0 for budget in budgets):
        raise NodesError("one positive budget and one extra size per node")
    if (ram_budgets is None) != (plans is None) or (ram_budgets is not None and (len(ram_budgets) != nodes or min(ram_budgets) <= 0)):
        raise NodesError("RAM budgets need the memory plans of the device program, one positive budget per node")
    bounds = [0] + list(sizes.cuts) + [sizes.layers]
    if len(bounds) - 1 < nodes:
        raise NodesError(f"the model has {len(sizes.cuts)} valid cuts: it cannot be divided among {nodes} nodes")
    position = {boundary: index for index, boundary in enumerate(bounds)}

    def fill(node: int, first: int, last: int) -> float:
        flash = (costs.flash(first, last) + extras[node]) / budgets[node]
        if plans is None:
            return flash
        return max(flash, costs.ram(first, last) / ram_budgets[node])

    # best[k][b]: (largest fill, sum of squares, previous boundary) of nodes 0..k with node k ending at b.
    best: list[dict[int, tuple[float, float, int]]] = [dict() for _ in range(nodes)]
    for last in bounds[1:]:
        value = fill(0, 0, last)
        best[0][last] = (value, value * value, 0)
    for node in range(1, nodes):
        for last in bounds[node + 1 :]:
            choice = None
            for first in bounds[node : position[last]]:
                if first not in best[node - 1]:
                    continue
                largest, squares, _ = best[node - 1][first]
                value = fill(node, first, last)
                candidate = (max(largest, value), squares + value * value, first)
                if choice is None or candidate[:2] < choice[:2]:
                    choice = candidate
            if choice is not None:
                best[node][last] = choice
    if sizes.layers not in best[nodes - 1]:
        raise NodesError(f"the model cannot be divided among {nodes} nodes")
    largest, squares, _ = best[nodes - 1][sizes.layers]
    starts = [sizes.layers]
    for node in range(nodes - 1, -1, -1):
        starts.append(best[node][starts[-1]][2])
    return largest, squares, list(reversed(starts))[:-1]


def _needs(sizes: ImageSizes, starts: Sequence[int], budgets: Sequence[int], extras: Sequence[int], ram_budgets: Sequence[int] | None,
           plans: RangePlans | None) -> str:
    ends = list(starts[1:]) + [sizes.layers]
    parts = []
    for node, (first, last) in enumerate(zip(starts, ends)):
        text = f"node {node} [{first}, {last}): flash {sizes.bytes(first, last) + extras[node]} of {budgets[node]} bytes"
        if plans is not None:
            text += f", RAM {plans.ram(first, last)} of {ram_budgets[node]} bytes"
        parts.append(text)
    return "; ".join(parts)


def fitting_starts(sizes: ImageSizes, budgets: Sequence[int], extras: Sequence[int], ram_budgets: Sequence[int] | None = None,
                   plans: RangePlans | None = None) -> list[int]:
    """The division in which the fullest node is least full.

    ``budgets[k]`` is the flash that node ``k`` has for the files of the case, ``extras[k]``
    what it holds besides its partition images (the recipe; on node 0 also the data set). A
    node's fill is ``(model image + trainable image + extra) / budget``. With ``ram_budgets``
    (the RAM a node has for its arena, its trainable image and the heap of the runtime's tables)
    and the memory plans of the device program, a node's fill is the larger of that and
    :meth:`RangePlans.ram` ``/ ram budget``. Of the divisions with the same largest fill the one
    whose fills are most even is taken (smallest sum of squares). Raises :class:`NodesError`
    when no division fits.
    """
    largest, _, starts = _best_division(sizes, budgets, extras, ram_budgets, plans)
    if largest > 1.0:
        raise NodesError(f"no division of the model fits the budgets; the best one needs {_needs(sizes, starts, budgets, extras, ram_budgets, plans)}")
    return starts


#: A division of :func:`fitting_order`: (largest fill, sum of squared fills, order, starts).
_Division = tuple[float, float, list[int], list[int]]


def fitting_order(sizes: ImageSizes, budgets: Sequence[int], extras: Sequence[int], ram_budgets: Sequence[int] | None = None,
                  plans: RangePlans | None = None) -> tuple[list[int], list[int]]:
    """The order of the nodes behind node 0 and the division that fit best: ``(order, starts)``.

    ``order`` lists the indices of the nodes as given (node 0 stays first: it holds the data set
    and the console). Up to :data:`EXHAUSTIVE_NODES` nodes every order is tried with
    :func:`fitting_starts` and the one whose fullest node is least full wins; with more nodes
    :func:`_searched_order` looks for it (the best order it finds, not necessarily the best
    one). Raises :class:`NodesError` when no order fits.
    """
    count = len(budgets)
    costs = _RangeCosts(sizes, plans)

    def division(order: list[int]) -> _Division | None:
        pick = lambda values: None if values is None else [values[index] for index in order]  # noqa: E731
        try:
            largest, squares, starts = _best_division(sizes, pick(budgets), pick(extras), pick(ram_budgets), plans, costs)
        except NodesError:
            return None
        return largest, squares, list(order), starts

    best: _Division | None = None
    if count <= EXHAUSTIVE_NODES:
        for rest in itertools.permutations(range(1, count)):
            candidate = division([0, *rest])
            if candidate is not None and (best is None or candidate[:2] < best[:2]):
                best = candidate
    else:
        best = _searched_order(count, budgets, ram_budgets, division)
    if best is None or best[0] > 1.0:
        raise NodesError(f"the model fits no order of the {count} nodes")
    return best[2], best[3]


def _searched_order(count: int, budgets: Sequence[int], ram_budgets: Sequence[int] | None, division) -> _Division | None:
    """The best division a local search finds, for clusters with too many nodes to try every order.

    It starts from the nodes as given, the nodes largest first and the nodes smallest first (by
    RAM budget, then flash budget) and changes the order while that makes the fullest node less
    full (or the fills more even): two nodes swapped or one node moved to another place, always
    the best such change, until none is better. Node 0 stays first.
    """
    rest = list(range(1, count))
    size = lambda index: (ram_budgets[index] if ram_budgets is not None else 0, budgets[index])  # noqa: E731
    best: _Division | None = None
    tried: set[tuple[int, ...]] = set()
    for start in (rest, sorted(rest, key=size, reverse=True), sorted(rest, key=size)):
        if tuple(start) in tried:
            continue
        tried.add(tuple(start))
        current = division([0, *start])
        if current is None:  # the model has fewer parts than there are nodes: no order helps
            return None
        while True:
            better = None
            for order in _neighbour_orders(current[2]):
                candidate = division(order)
                if candidate is not None and candidate[:2] < (better or current)[:2]:
                    better = candidate
            if better is None:
                break
            current = better
        if best is None or current[:2] < best[:2]:
            best = current
    return best


def _neighbour_orders(order: list[int]):
    """The orders that differ from ``order`` by two nodes swapped or one node moved elsewhere (node 0 stays first)."""
    count = len(order)
    for i in range(1, count):
        for j in range(i + 1, count):
            swapped = list(order)
            swapped[i], swapped[j] = swapped[j], swapped[i]
            yield swapped
    for i in range(1, count):
        for j in range(1, count):
            if abs(i - j) > 1:  # next to each other, a move is a swap
                moved = list(order)
                moved.insert(j, moved.pop(i))
                yield moved


def best_worker_fill(sizes: ImageSizes, budget: int, extra: int, ram_budget: int | None = None, plans: RangePlans | None = None) -> float:
    """The fill of a node that is not node 0 with the layer range that fills it least.

    Above 1.0 the node can hold no part of the model as a worker (not even its smallest range,
    in flash or, with ``plans``, in RAM), and no division includes it. ``extra`` is what it
    holds besides its partition images (the recipe).
    """
    costs = _RangeCosts(sizes, plans)
    bounds = [0] + list(sizes.cuts) + [sizes.layers]
    best = math.inf
    for index, first in enumerate(bounds[1:-1], start=1):
        for last in bounds[index + 1 :]:
            fill = (costs.flash(first, last) + extra) / budget
            if plans is not None and ram_budget is not None:
                fill = max(fill, costs.ram(first, last) / ram_budget)
            best = min(best, fill)
    return best


def write_node_images(model: bytes, trainable: bytes, starts: Sequence[int], out: str, extras: Sequence[int] | None = None,
                      budgets: Sequence[int] | None = None, how: str = "", ram: Sequence[tuple[int, int]] | None = None) -> dict[str, Any]:
    """Writes the partition images of the division ``starts`` (first layer of every node) to ``out``.

    Checks that the images give the complete images back (``join_partitions``) and returns
    the description that is written to ``out/partitions.json``.
    """
    parts = split_model(model, trainable, list(starts))
    joined = join_partitions(parts)
    if joined.model != model or joined.trainable != trainable:
        raise NodesError("the partition images do not give the complete images back")
    os.makedirs(out, exist_ok=True)
    nodes = []
    for node, part in enumerate(parts):
        folder = os.path.join(out, f"node{node}")
        os.makedirs(folder, exist_ok=True)
        for name, data in (("model.hex", part.model), ("model_trainable.hex", part.trainable)):
            with open(os.path.join(folder, name), "wb") as handle:
                handle.write(data)
        entry: dict[str, Any] = {
            "node": node,
            "first": part.partition[0],
            "last": part.partition[1],
            "model_bytes": len(part.model),
            "trainable_bytes": len(part.trainable),
            "model_crc32": f"{zlib.crc32(part.model):08x}",
            "trainable_crc32": f"{zlib.crc32(part.trainable):08x}",
        }
        if extras is not None:
            entry["case_bytes"] = len(part.model) + len(part.trainable) + extras[node]
        if budgets is not None:
            entry["budget"] = budgets[node]
        if ram is not None:
            entry["ram_bytes"], entry["ram_budget"] = ram[node]
        nodes.append(entry)
    description = {
        "format": FORMAT,
        "version": VERSION,
        "nodes": len(parts),
        "split": list(starts[1:]),
        "how": how,
        "model": {"bytes": len(model), "crc32": f"{zlib.crc32(model):08x}"},
        "trainable": {"bytes": len(trainable), "crc32": f"{zlib.crc32(trainable):08x}"},
        "node_images": nodes,
    }
    with open(os.path.join(out, "partitions.json"), "w", encoding="utf-8") as handle:
        json.dump(description, handle, indent=2)
        handle.write("\n")
    return description


def load_description(directory: str) -> dict[str, Any]:
    with open(os.path.join(directory, "partitions.json"), encoding="utf-8") as handle:
        description = json.load(handle)
    if description.get("format") != FORMAT or description.get("version") != VERSION:
        raise NodesError(f"{directory}/partitions.json is not a description of node images of version {VERSION}")
    return description


def describe(description: dict[str, Any]) -> str:
    """The division as a table for the console."""
    lines = [f"{description['nodes']} nodes ({description['how'] or 'given split'}), split {','.join(str(s) for s in description['split']) or '-'}:"]
    for entry in description["node_images"]:
        budget = f", flash {100.0 * entry['case_bytes'] / entry['budget']:.1f} % of {entry['budget']} bytes" if "budget" in entry else ""
        if "ram_budget" in entry:
            budget += f", RAM {100.0 * entry['ram_bytes'] / entry['ram_budget']:.1f} % of {entry['ram_budget']} bytes"
        lines.append(
            f"  node {entry['node']}: layers [{entry['first']}, {entry['last']}), model image {entry['model_bytes']} bytes, "
            f"trainable image {entry['trainable_bytes']} bytes{budget}"
        )
    lines.append(f"  complete: model image {description['model']['bytes']} bytes, trainable image {description['trainable']['bytes']} bytes")
    return "\n".join(lines)
