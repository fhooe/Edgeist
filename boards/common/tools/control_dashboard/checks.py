"""The checks of a test configuration: does every node fit its board, for inference and with retraining?

A node of a test needs, in RAM (the rule of examples/train_compare/cluster_test.py,
``train_compare.nodes.RangePlans.ram``):

    firmware arena (arena + 15 % + 2 KiB, in whole KiB)
  + its trainable image in SRAM (the window of its layers; the whole image for a layout-2 model)
  + the heap of the runtime's tables (2048 bytes + 300 bytes per layer of the model)

where ``arena`` is what edgeist-plan-model computes with the runtime's own planner: the planned
peak (MemoryPlanner::estimate) + the sample buffers (node 0) + 256 bytes reserve + the protocol
buffers of a cluster node (Node::arena_bytes). It is computed twice: with the runtime in
inference (RuntimeMode::InferenceOnly) and in the training mode of the test.

A board has for it ``cluster_test.ram_budget(board, nodes)``: its measured RAM budget minus
the RAM it holds for every other node of the test. In flash a node holds its partition image
(model and trainable image), which must fit ``cluster_test.case_budget(board)``.

All functions here are pure: they take the model description, the plan of edgeist-plan-model,
the boards of the lab files and their availability, and return numbers and findings.
"""

from __future__ import annotations

from typing import Any

import resources
from resources import cluster_test, nodes

MODES = ("inference", "full", "last_layer", "frozen_prefix")
OPTIMIZERS = ("sgd", "momentum", "adam")
SCOPES = ("single", "network")
MODE_TITLES = {
    "inference": "inference only",
    "full": "retraining of every layer",
    "last_layer": "retraining of the last layer",
    "frozen_prefix": "retraining from a layer on",
}


def tables_bytes(layer_count: int) -> int:
    """Heap of the runtime's tables on a node (cluster_test.py's rule, train_compare/nodes.py)."""
    return nodes.HEAP_FIXED_BYTES + nodes.HEAP_BYTES_PER_LAYER * layer_count


def ram_need(arena: int, weights: int, layer_count: int) -> dict[str, int]:
    """RAM of a node: firmware arena, trainable image and tables, as RangePlans.ram() adds them."""
    firmware_arena = nodes.firmware_arena(arena)
    tables = tables_bytes(layer_count)
    return {"arena": arena, "firmware_arena": firmware_arena, "weights": weights, "tables": tables, "ram": firmware_arena + weights + tables}


def trained_layers(model: dict, training: dict) -> list[int]:
    """The layers the training mode updates (those with trainable parameters), as training_plan.hpp selects them."""
    with_params = [layer["index"] for layer in model["layers"] if layer["weights_trainable"] + layer["bias_trainable"] > 0]
    mode = training.get("mode", "inference")
    if mode == "full":
        return with_params
    if mode == "last_layer":
        return with_params[-1:]
    if mode == "frozen_prefix":
        prefix = int(training.get("frozen_prefix", 0))
        return [index for index in with_params if index >= prefix]
    return []


def fmt(value: int) -> str:
    return f"{value:,}"


class Findings:
    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def add(self, level: str, kind: str, message: str, node: int | None = None, board: str | None = None) -> None:
        self.items.append({"level": level, "kind": kind, "message": message, "node": node, "board": board})

    def error(self, kind: str, message: str, node: int | None = None, board: str | None = None) -> None:
        self.add("error", kind, message, node, board)

    def warning(self, kind: str, message: str, node: int | None = None, board: str | None = None) -> None:
        self.add("warning", kind, message, node, board)

    @property
    def errors(self) -> int:
        return sum(1 for item in self.items if item["level"] == "error")


def structure(config: dict, model: dict | None, lab: dict[str, dict], findings: Findings) -> list[int] | None:
    """Checks what the planner needs: a model, boards, contiguous ranges on valid cuts. Returns the split (first layer of node 1, 2, ...) or None."""
    scope = config.get("scope")
    entries = config.get("nodes") or []
    training = config.get("training") or {}
    if scope not in SCOPES:
        findings.error("config", f"Unknown scope {scope!r}: 'single' (one controller) or 'network'.")
        return None
    if training.get("mode", "inference") not in MODES:
        findings.error("config", f"Unknown training mode {training.get('mode')!r}.")
        return None
    if training.get("optimizer", "sgd") not in OPTIMIZERS:
        findings.error("config", f"Unknown optimizer {training.get('optimizer')!r}.")
        return None
    if model is None:
        findings.error("model", "No model: upload a model (model.hex and model_trainable.hex) or choose one of the stored models.")
        return None
    if not entries:
        findings.error("nodes", "No board in the test: click a board in the list on the left and add it.")
        return None
    if scope == "single" and len(entries) != 1:
        findings.error("nodes", f"A test on a single controller has exactly one board, this one has {len(entries)}.")
        return None
    if scope == "network" and len(entries) < 2:
        findings.error("nodes", "A test in the network needs at least two boards.")
        return None
    if len(entries) > cluster_test.DEFAULT_MAX_NODES:
        findings.error("nodes", f"At most {cluster_test.DEFAULT_MAX_NODES} nodes ({len(entries)} given).")
        return None
    names = [entry.get("board") for entry in entries]
    for name in sorted({name for name in names if names.count(name) > 1}):
        findings.error("nodes", f"The board {name} is in the test more than once.", board=name)
    for index, name in enumerate(names):
        if name not in lab:
            findings.error("board", f"Node {index}: the board {name!r} is in none of the lab files.", node=index, board=name)
        elif not resources.lab_entry_budgets(lab[name], 1)["ram_alone"]:
            findings.error("board", f"Node {index}: no RAM budget is known for {name} ({cluster_test.board_dir(lab[name])}); cluster_test.py has none either.",
                           node=index, board=name)
    if findings.errors:
        return None
    layer_count = len(model["layers"])
    if scope == "single":
        first, last = entries[0].get("first", 0), entries[0].get("last", layer_count)
        if (first, last) != (0, layer_count):
            findings.error("layers", f"On a single controller the board runs every layer: [0, {layer_count}), not [{first}, {last}).", node=0, board=names[0])
            return None
        return []
    cuts = set(model.get("cuts", []))
    parts = len(cuts) + 1
    if len(entries) > parts:
        findings.error("nodes", f"The model can be divided into {parts} parts at most ({len(cuts)} valid cuts between its {layer_count} layers); "
                       f"this test has {len(entries)} boards: take {len(entries) - parts} out.")
        return None
    expected = 0
    for index, entry in enumerate(entries):
        first, last = entry.get("first"), entry.get("last")
        if not isinstance(first, int) or not isinstance(last, int) or first != expected or last <= first or last > layer_count:
            findings.error("layers", f"Node {index} ({names[index]}): its layers [{first}, {last}) must follow the previous node's and hold at least one layer "
                           "(Divide evenly sets them).", node=index, board=names[index])
            return None
        if index + 1 < len(entries) and last >= layer_count:
            findings.error("layers", f"Node {index} ({names[index]}) runs the model to its end, but {len(entries) - 1 - index} more node(s) follow it.",
                           node=index, board=names[index])
            return None
        if index + 1 < len(entries) and last not in cuts:
            findings.error("layers", f"Node {index} ({names[index]}): the model cannot be divided behind layer {last - 1}: it is not a valid cut "
                           "(a tensor from in front of it is read behind it, as across a skip connection).", node=index, board=names[index])
            return None
        expected = last
    if expected != layer_count:
        findings.error("layers", f"The last node must run the model to its end: layer {layer_count - 1}.", node=len(entries) - 1, board=names[-1])
        return None
    return [entry["first"] for entry in entries[1:]]


def training_rules(config: dict, model: dict, findings: Findings) -> None:
    training = config.get("training") or {}
    mode = training.get("mode", "inference")
    if mode == "inference":
        return
    layer_count = len(model["layers"])
    if mode == "frozen_prefix":
        prefix = training.get("frozen_prefix", 0)
        if not isinstance(prefix, int) or prefix < 0 or prefix >= layer_count:
            findings.error("training", f"Retraining from layer {prefix} on: the model has the layers 0 to {layer_count - 1}.")
            return
    trained = trained_layers(model, training)
    if not trained:
        findings.error("training", f"{MODE_TITLES[mode].capitalize()}: no layer of the model has trainable parameters there.")
        return
    recurrent = [layer["index"] for layer in model["layers"] if layer.get("recurrent")]
    if recurrent and not training.get("bptt_window") and min(trained) <= max(recurrent):
        findings.error("training", "The trained layers include or precede an LSTM/GRU layer: set a BPTT window above 0 "
                       "(with 0 the runtime refuses to train them, TrainingConfig::bptt_window).")


def coordinator_rules(config: dict, lab: dict[str, dict], findings: Findings) -> None:
    """What examples/train_compare/cluster_test.py requires of node 0 (check_lab) and of the cluster size."""
    entries = config.get("nodes") or []
    if config.get("scope") != "network" or not entries:
        return
    first = lab.get(entries[0].get("board"))
    if first:
        method = first.get("flash")
        if method in cluster_test.ESP_METHODS:
            findings.error("coordinator", f"Node 0 ({first['name']}) is an ESP board: opening its console resets the chip, and the coordinator's "
                           "log is read from its console. Put another board first.", node=0, board=first["name"])
        elif method == "n6-load":
            findings.error("coordinator", f"Node 0 ({first['name']}) runs its node from RAM: an old one cannot be stopped before the workers start. "
                           "Put another board first.", node=0, board=first["name"])
        elif method == "bouffalo":
            findings.error("coordinator", f"Node 0 ({first['name']}) has its console on the chip's own USB, which is gone while it is flashed: "
                           "the coordinator's log cannot be read from the start. Put another board first.", node=0, board=first["name"])
        elif method != "pi" and not first.get("console"):
            findings.error("coordinator", f"Node 0 ({first['name']}) has no console in the lab file: the coordinator's log is read from there.",
                           node=0, board=first["name"])
    count = len(entries)
    for index, entry in enumerate(entries):
        board = lab.get(entry.get("board"))
        if board and cluster_test.max_nodes(board) < count:
            findings.error("nodes", f"Node {index} ({board['name']}) can be in a cluster of {cluster_test.max_nodes(board)} nodes at most "
                           f"(sockets of its SDK); this test has {count}.", node=index, board=board["name"])


def availability(config: dict, available: dict[str, dict], findings: Findings) -> None:
    for index, entry in enumerate(config.get("nodes") or []):
        state = available.get(entry.get("board"))
        if state is not None and not (state.get("online") or state.get("usb")):
            findings.warning("available", f"Node {index} ({entry['board']}) is not available now: not in the network and not on USB.",
                             node=index, board=entry["board"])
    # The boards of a cluster reach each other only within one IP network (no NAT, doc/networking.md):
    # boards that announce themselves now from different /24 networks cannot form one.
    if config.get("scope") == "network":
        networks: dict[str, list[str]] = {}
        for entry in config.get("nodes") or []:
            state = available.get(entry.get("board")) or {}
            address = state.get("ip") if state.get("online") else None
            if address and address.count(".") == 3:
                networks.setdefault(address.rsplit(".", 1)[0], []).append(entry["board"])
        if len(networks) > 1:
            described = "; ".join(f"{', '.join(boards)} in {network}.x" for network, boards in sorted(networks.items()))
            findings.warning("network", f"The boards are in different IP networks now ({described}): a cluster needs one network "
                             "(cluster_test.py moves the lab file's addresses with --subnet, but the boards must reach each other).")


def evaluate(config: dict, model: dict | None, plan: dict | None, lab: dict[str, dict], available: dict[str, dict], plan_error: str | None = None) -> dict:
    """Numbers and findings of a test configuration (``plan``: edgeist-plan-model plan for its split, None if not planned)."""
    findings = Findings()
    split = structure(config, model, lab, findings)
    result: dict[str, Any] = {"split": split, "nodes": [], "findings": findings.items}
    if split is None:
        return finish(result, findings)
    training_rules(config, model, findings)
    coordinator_rules(config, lab, findings)
    availability(config, available, findings)
    if plan_error or plan is None:
        findings.error("plan", f"The runtime cannot plan this division: {plan_error or 'no plan'}")
        return finish(result, findings)
    scope = config["scope"]
    training = config.get("training") or {}
    trains = training.get("mode", "inference") != "inference"
    layer_count = len(model["layers"])
    count = len(config["nodes"])
    if scope == "network" and not plan.get("partition_images"):
        findings.warning("layout", "The model has layout 2: every node holds the complete model and trainable image. cluster_test.py and "
                         "split_case.py cut partition images from layout-3 models only (export it with nmcm in layout 3).")
    for entry, planned in zip(config["nodes"], plan["nodes"]):
        node, name = planned["node"], entry["board"]
        lab_entry = lab[name]
        budgets = resources.lab_entry_budgets(lab_entry, count)
        inference = ram_need(planned["arena_inference"], planned["weights_bytes"], layer_count)
        inference["plan"] = planned["inference"]
        row: dict[str, Any] = {
            "node": node,
            "board": name,
            "first": planned["first"],
            "last": planned["last"],
            "budget": budgets,
            "peers": count - 1 if scope == "network" else 0,
            "protocol_buffers": planned["protocol_buffers"],
            "protocol_buffers_board": planned["protocol_buffers_board"],
            "sample_buffers": planned["sample_buffers"],
            "reserve": planned["reserve"],
            "inference": inference,
            "training": None,
        }
        inference["free"] = budgets["ram"] - inference["ram"]
        inference["fits"] = inference["free"] >= 0
        if trains:
            trained = ram_need(planned["arena_training"], planned["weights_bytes"], layer_count)
            trained["plan"] = planned["training"]
            trained["free"] = budgets["ram"] - trained["ram"]
            trained["fits"] = trained["free"] >= 0
            row["training"] = trained
        flash_bytes = planned["image_model_bytes"] + planned["image_trainable_bytes"]
        row["flash"] = {"model": planned["image_model_bytes"], "trainable": planned["image_trainable_bytes"], "bytes": flash_bytes,
                        "budget": budgets["case"], "free": budgets["case"] - flash_bytes, "fits": flash_bytes <= budgets["case"]}
        title = resources.BOARDS.get(cluster_test.board_dir(lab_entry))
        label = f"Node {node} ({name}{', ' + title.title if title else ''})"
        layers = f"[{planned['first']}, {planned['last']})"
        where = f"a node of a {count}-node test" if scope == "network" else "a test on this board alone"
        if not inference["fits"]:
            findings.error("inference-ram", f"{label}: too many layers for inference. The layers {layers} need {fmt(inference['ram'])} bytes of RAM, "
                           f"the board has {fmt(budgets['ram'])} bytes for {where}: {fmt(-inference['free'])} bytes too many.", node=node, board=name)
        if trains and not row["training"]["fits"]:
            plan_t = planned["training"]
            detail = (f"saved activations {fmt(plan_t['saved'])}, gradients {fmt(plan_t['gradients'])}, optimizer state {fmt(plan_t['optimizer_state'])}, "
                      f"temporaries {fmt(plan_t['temporaries'])} bytes")
            if inference["fits"]:
                findings.error("training-ram", f"{label}: with {MODE_TITLES[training['mode']]} the layers {layers} need {fmt(row['training']['ram'])} bytes "
                               f"of RAM ({detail}), the board has {fmt(budgets['ram'])}: {fmt(-row['training']['free'])} bytes too many. "
                               f"Inference alone fits ({fmt(inference['ram'])} bytes).", node=node, board=name)
            else:
                findings.error("training-ram", f"{label}: with {MODE_TITLES[training['mode']]} the layers {layers} would need "
                               f"{fmt(row['training']['ram'])} bytes of RAM ({detail}).", node=node, board=name)
        if not row["flash"]["fits"]:
            findings.error("flash", f"{label}: the model images of the layers {layers} take {fmt(flash_bytes)} bytes, the board has "
                           f"{fmt(budgets['case'])} bytes of flash for the files of a test: {fmt(-row['flash']['free'])} bytes too many.",
                           node=node, board=name)
        result["nodes"].append(row)
    return finish(result, findings)


def finish(result: dict, findings: Findings) -> dict:
    order = {"error": 0, "warning": 1}
    findings.items.sort(key=lambda item: (order[item["level"]], item["node"] if item["node"] is not None else -1))
    result["findings"] = findings.items
    result["errors"] = findings.errors
    result["warnings"] = len(findings.items) - findings.errors
    result["ok"] = findings.errors == 0
    return result


class CompleteImages:
    """Flash of a node of a layout-2 model: the complete images, whatever its layers (duck type of nodes.ImageSizes)."""

    def __init__(self, layers: int, cuts: list[int], total: int) -> None:
        self.layers, self.cuts, self.total = layers, list(cuts), total

    def bytes(self, first: int, last: int) -> int:  # noqa: ARG002  (every node holds the same images)
        return self.total


def even_split(model: dict, count: int) -> list[int]:
    """The layers divided evenly on valid cuts, as the device program's default_partitions() does."""
    starts = nodes.even_starts(model["cuts"], len(model["layers"]), count)
    return starts[1:]


def fitting_division(model: dict, sizes, ranges: dict, entries: list[dict], training: dict,
                     extras: list[int] | None = None) -> tuple[list[int], list[int]]:
    """cluster_test.py's division: the order of the nodes behind node 0 and the split in which the fullest board is least full (flash and RAM).

    ``ranges``: edgeist-plan-model ranges for the test's mode; ``sizes``: nodes.image_sizes() of the
    model (layout 3) or CompleteImages; ``extras``: flash a node holds besides its images (cluster_test.py:
    the recipe, on node 0 also the data set; an uploaded model brings neither: 0). Returns (order,
    split). Raises nodes.NodesError.
    """
    trains = training.get("mode", "inference") != "inference"
    key = "arena_training" if trains else "arena_inference"
    plans = nodes.RangePlans(ranges["layers"], {(r["first"], r["last"]): r[key] for r in ranges["ranges"]},
                             {(r["first"], r["last"]): r["weights_bytes"] for r in ranges["ranges"]})
    count = len(entries)
    budgets = [cluster_test.case_budget(entry) for entry in entries]
    ram_budgets = [cluster_test.ram_budget(entry, count) for entry in entries]
    extras = list(extras) if extras is not None else [0] * count  # an uploaded model brings no data set and no recipe
    order, starts = nodes.fitting_order(sizes, budgets, extras, ram_budgets, plans)
    return order, starts[1:]
