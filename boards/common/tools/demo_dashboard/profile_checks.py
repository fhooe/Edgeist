"""The checks of a profile, and what is built for each of its boards.

``evaluate()`` takes a profile (profiles.validate()), the boards of the lab files, the model the
profile names and the memory plan of edgeist-plan-model for its division, and returns

* ``findings``: every error, warning and note as a sentence with its numbers;
* ``nodes``: for every processing node its layers, the RAM and flash its part of the model needs
  against what the board has, and whether it can keep the trained weights;
* ``persistent``: whether every node can keep the weights (then ``save`` writes a checkpoint on
  all of them); if not, the weights are read from the nodes and flashed (the *Weights* menu);
* ``builds``: for every board that gets a firmware, its job and the EDGEIST_BOARD_* settings.

All functions are pure. The memory rules are those of the control dashboard
(``../control_dashboard/checks.py``), whose budgets come from examples/train_compare/cluster_test.py;
what the sensor application holds on top of them is ``APPLICATION_RAM`` below.

Where a board keeps its checkpoints, and how large an image a slot holds
(``checkpoint_capacity()``): the CHECKPOINT region of its linker script, or the ``edgeist``
partition of its partition table; half of it is one slot, of which the header and the marker
take at most 128 bytes (runtime/src/checkpoint.cpp). A Linux board keeps them in a file. Every
node of a cluster holds the complete trainable image (complete images, NodeConfig::sync_full_image),
so each of them needs a slot for all of it.
"""

from __future__ import annotations

import os
import re
import sys
from typing import Any

import catalog
import profiles
from profiles import ROOT

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "control_dashboard"))
import checks as control_checks  # noqa: E402  (ram_need, trained_layers, Findings)
import resources  # noqa: E402  (BOARDS, the budgets of cluster_test.py)
from resources import cluster_test  # noqa: E402

#: Static RAM of the sensor application besides the arena and the trainable image
#: (boards/common/app/app_sensors.cpp): the windows of the streams (g_samples, 16 KiB), the model
#: input (g_window, 8 KiB), the reply line and its tables (2 KiB); the head adds the kept windows
#: (EDGEIST_BOARD_SENSOR_REHEARSAL_BYTES) and, per source that sends its samples, its queue and
#: six waiting datagrams (1.7 KiB).
APPLICATION_RAM = 16 * 1024 + 8 * 1024 + 2 * 1024
REMOTE_SOURCE_RAM = 1700
#: Limits of the firmware (app_sensors.cpp): model inputs, samples of all windows together.
MAX_MODEL_INPUTS = 2048
MAX_RING_VALUES = 4096
MAX_KEEP = 32  # kept windows per class
MAX_REHEARSAL_BYTES = 128 * 1024
#: The smallest display (Heltec WiFi Kit 8) shows a class name of up to 12 characters in large letters; the
#: line of a result carries 27 bytes of it (boards/common/include/edgeist_results.h).
DISPLAY_NAME = 12
RESULT_LABEL_BYTES = 27
SLOT_OVERHEAD = 128  # header and marker of a checkpoint slot, at most
SAMPLE_PORT = 7014
CLUSTER_PORT = 47000

PARTITION = re.compile(r"^\s*edgeist\s*,\s*data\s*,[^,]*,\s*(0x[0-9A-Fa-f]+|\d+)\s*,\s*(0x[0-9A-Fa-f]+|\d+)", re.MULTILINE)


def checkpoint_capacity(directory: str) -> dict:
    """The largest trainable image a checkpoint slot of this kind of board holds, with where the number comes from.
    {"bytes": None} for a board whose checkpoints are a file (Linux) or whose region this module does not find."""
    board = resources.BOARDS.get(directory)
    for region in board.regions if board else []:
        if region.kind == "checkpoint":
            return {"bytes": region.bytes // 2 - SLOT_OVERHEAD, "region": region.bytes, "source": region.source.as_dict()}
    path = os.path.join(ROOT, "boards", directory, "partitions.csv")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        match = PARTITION.search(text)
        if match:
            size = int(match.group(2), 0)
            line = text[: match.start()].count("\n") + 1
            return {"bytes": size // 2 - SLOT_OVERHEAD, "region": size,
                    "source": {"path": os.path.relpath(path, ROOT), "line": line, "text": match.group(0).strip()}}
    return {"bytes": None, "region": None, "source": None}


def decimal(value: float) -> str:
    """A number as the firmware's configuration header takes it: always with a decimal point."""
    text = f"{float(value):.6f}".rstrip("0")
    return text + "0" if text.endswith(".") else text


def frozen_prefix(training: dict, description: dict | None) -> int:
    """The first layer that is trained, as EDGEIST_BOARD_FROZEN_PREFIX takes it (0: every layer)."""
    if training["mode"] == "frozen_prefix":
        return int(training["frozen_prefix"])
    if training["mode"] == "last_layer" and description:
        trained = control_checks.trained_layers(description, {"mode": "last_layer"})
        return trained[0] if trained else 0
    return 0


def planner_options(profile: dict, description: dict | None) -> list[str]:
    """The options of `edgeist-plan-model plan` for the division and the training of a profile."""
    training = profile["training"]
    mode = "inference" if training["mode"] == "inference" else "full"
    prefix = frozen_prefix(training, description)
    options = ["--optimizer", training["optimizer"], "--bptt-window", str(training["bptt_window"])]
    if mode != "inference" and prefix > 0:
        options = ["--mode", "frozen_prefix", "--frozen-prefix", str(prefix), *options]
    else:
        options = ["--mode", mode, *options]
    nodes = profile["nodes"]
    if len(nodes) <= 1:
        return [*options, "--single"]
    return [*options, "--split", ",".join(str(node["first"]) for node in nodes[1:])]


def rehearsal_bytes(profile: dict, inputs: int) -> int:
    """RAM for the kept windows on the head: 32 of every class, as long as that stays below 128 KiB."""
    if not profile["training"]["rehearsal"] or profile["training"]["mode"] == "inference":
        return 0
    return min(MAX_REHEARSAL_BYTES, len(profile["classes"]) * MAX_KEEP * inputs * 4)


def structure(profile: dict, description: dict | None, lab: dict[str, dict], findings: control_checks.Findings) -> bool:
    """The rules a profile must keep before memory is looked at. False: the division cannot be planned."""
    jobs = profiles.board_jobs(profile)
    for board, held in jobs.items():
        if board not in lab:
            findings.error("unknown_board", f"{board} is not a board of the lab files.", board=board)
        if held.count("head") + held.count("worker") > 1:
            findings.error("board_twice", f"{board} is a processing node more than once: a board runs one part of the model.", board=board)
        if held.count("source") > 1:
            findings.error("board_twice", f"{board} is a data source more than once.", board=board)
        if "worker" in held and "source" in held:
            findings.error("two_jobs", f"{board} is a worker and a data source: a worker does not read sensors. Make it node 0 (the head reads its own "
                           "sensors), or take it out of the sources.", board=board)
        if "sink" in held and len(held) > 1:
            findings.error("two_jobs", f"{board} is a data sink and {' and '.join(job for job in held if job != 'sink')}: a display board runs its "
                           "default firmware, which shows the class the head recognises.", board=board)

    if not profile["sources"]:
        findings.error("no_source", "The profile has no data source: choose a board with sensors.")
    for source in profile["sources"]:
        entry = lab.get(source["board"])
        if entry is None:
            continue
        directory = cluster_test.board_dir(entry)
        known = catalog.channel_names(directory)
        if not known:
            findings.error("no_sensors", f"{source['board']} ({directory}) has no sensors: boards/{directory}/board/sensors.c does not exist. Boards "
                           f"with sensors: {', '.join(sorted(catalog.all_boards()))}.", board=source["board"])
            continue
        if not source["channels"]:
            findings.error("no_channels", f"No channel of {source['board']} is chosen.", board=source["board"])
        missing = [name for name in source["channels"] if name not in known]
        if missing:
            findings.error("unknown_channel", f"{source['board']} has no channel {', '.join(missing)} (it has {', '.join(known)}).", board=source["board"])
        if len(source["channels"]) > catalog.MAX_CHANNELS:
            findings.error("too_many_channels", f"{source['board']}: {len(source['channels'])} channels, a source sends at most {catalog.MAX_CHANNELS}.",
                           board=source["board"])
    names = [profiles.source_name(source) for source in profiles.remote_sources(profile)]
    if len(set(names)) != len(names):
        findings.error("source_names", f"Two sources would send under the same name ({', '.join(names)}): the first 8 characters of their lab names "
                       "must differ.")
    if profile["fusion"] == "separate" and len(profile["sources"]) > 1 and profiles.stream_channels(profile) is None:
        counts = ", ".join(f"{source['board']} {len(source['channels'])}" for source in profile["sources"])
        findings.error("separate_channels", f"Separate sources go through the same model and need the same number of channels ({counts}): choose the "
                       "same channels on each, or fuse them.")
    if not profile["nodes"]:
        findings.error("no_node", "The profile has no processing node: choose the board that runs the model.")
        return False

    if description is None:
        findings.error("no_model", "The profile has no model: define one, or load one.")
        return False
    layers = len(description["layers"])
    cuts = set(description.get("cuts") or [])
    nodes = profile["nodes"]
    if len(nodes) > layers:
        findings.error("more_nodes_than_layers", f"{len(nodes)} nodes for a model of {layers} layers: every node runs at least one layer.")
        return False
    ok = nodes[0]["first"] == 0 and nodes[-1]["last"] == layers
    for index, node in enumerate(nodes):
        ok = ok and node["first"] < node["last"] and (index == 0 or node["first"] == nodes[index - 1]["last"])
        if index > 0 and node["first"] not in cuts:
            findings.error("invalid_cut", f"Node {index} ({node['board']}) cannot start at layer {node['first']}: the model can be cut in front of the "
                           f"layers {', '.join(str(cut) for cut in sorted(cuts)) or 'none'}.", node=index, board=node["board"])
            ok = False
    if not ok and not any(finding["kind"] == "invalid_cut" for finding in findings.items):
        findings.error("division", f"The layers of the nodes do not cover the model: they must follow each other from layer 0 to layer {layers} "
                       "(Divide evenly sets them).")
    return ok


def model_rules(profile: dict, description: dict, findings: control_checks.Findings) -> None:
    expected = profiles.model_inputs(profile)
    channels = profiles.stream_channels(profile)
    kind = profile["input"]["kind"]
    window = profile["input"]["window"]
    if expected is not None and channels:
        rule = f"2 x {channels} channels" if kind == "statistics" else f"{window} samples x {channels} channels"
        if description["inputs"] != expected:
            findings.error("model_inputs", f"The model takes {description['inputs']} inputs; the sources give {expected} ({rule}). Define a model for "
                           "these sources, or change the channels, the window or the model input.")
        if expected > MAX_MODEL_INPUTS:
            findings.error("too_many_inputs", f"{expected} model inputs ({rule}): the sensor application takes at most {MAX_MODEL_INPUTS}.")
        streams = len(profile["sources"]) if profile["fusion"] == "separate" else 1
        if streams * window * channels > MAX_RING_VALUES:
            findings.error("window_memory", f"{streams} window(s) of {window} samples x {channels} channels are {streams * window * channels} values: "
                           f"the sensor application keeps at most {MAX_RING_VALUES}.")
    if description["outputs"] != len(profile["classes"]):
        findings.error("model_outputs", f"The model has {description['outputs']} outputs, the profile names {len(profile['classes'])} classes. A model cannot grow or "
                       f"lose a class: create it again for {len(profile['classes'])} classes (Model: \"Create it again\", or \"Edit its layers\"); its weights "
                       "then start anew, and the nodes need Build and flash.")
    kinds = [layer["kind"] for layer in description["layers"]]
    if kinds and kinds[-1] != "Softmax":
        findings.error("no_softmax", f"The model ends in {kinds[-1]}: the sensor application trains with the cross entropy of probabilities, the last "
                       "layer must be Softmax.")
    training = profile["training"]
    recurrent = [layer["index"] for layer in description["layers"] if layer.get("recurrent")]
    if training["mode"] != "inference":
        trained = control_checks.trained_layers(description, {"mode": "frozen_prefix", "frozen_prefix": frozen_prefix(training, description)}
                                                if training["mode"] != "full" else {"mode": "full"})
        if not trained:
            findings.error("nothing_trained", "The training mode trains no layer of this model.")
        # A recurrent layer is trained, or the gradient of a trained layer in front of it has to pass it.
        if recurrent and training["bptt_window"] == 0 and trained and min(trained) <= max(recurrent):
            findings.error("bptt", f"The model has a recurrent layer (layer {recurrent[0]}): its training needs a BPTT window, the time steps the "
                           f"backward pass covers (the window of {window} samples covers all of them).")
        if training["mode"] == "frozen_prefix" and training["frozen_prefix"] >= len(description["layers"]):
            findings.error("frozen_prefix", f"Training from layer {training['frozen_prefix']} on: the model has {len(description['layers'])} layers.")
    else:
        findings.add("note", "inference_only", "Inference only: the firmware is built without training, classes cannot be taught on the boards.")
    cut_names = [name for name in profile["classes"] if len(name.encode("utf-8")) > RESULT_LABEL_BYTES]
    if cut_names:
        findings.warning("cut_names", f"Class name(s) {', '.join(cut_names)}: the displays get the first {RESULT_LABEL_BYTES} bytes of a name.")
    long_names = [name for name in profile["classes"] if len(name) > DISPLAY_NAME and name not in cut_names]
    if long_names and profile["sinks"]:
        findings.warning("long_names", f"Class name(s) {', '.join(long_names)}: the Heltec's display shows names of up to {DISPLAY_NAME} characters "
                         "in large letters, longer ones in small letters.")


def network_rules(profile: dict, lab: dict[str, dict], available: dict[str, dict], findings: control_checks.Findings) -> None:
    jobs = profiles.board_jobs(profile)
    count = len(profile["nodes"])
    for index, node in enumerate(profile["nodes"]):
        entry = lab.get(node["board"])
        if entry is None:
            continue
        limit = cluster_test.max_nodes(entry)
        if count > limit:
            findings.error("max_nodes", f"{node['board']} takes part in clusters of at most {limit} nodes (its SDK's sockets); the profile has {count}.",
                           node=index, board=node["board"])
        if (count > 1 or profiles.remote_sources(profile)) and not re.match(r"^\d+\.\d+\.\d+\.\d+$", str(entry.get("ip", ""))):
            findings.error("no_address", f"{node['board']} has no fixed address in the lab file (\"ip\": {entry.get('ip')!r}): the nodes of a cluster "
                           "and the sources find each other by their addresses.", node=index, board=node["board"])
    networks: dict[str, list[str]] = {}
    for board, held in jobs.items():
        seen = available.get(board) or {}
        if not seen.get("online") and not seen.get("usb"):
            findings.warning("not_available", f"{board} ({', '.join(held)}) is neither in the network nor on a USB port of this PC now.", board=board)
        elif not seen.get("usb") and held != ["sink"]:
            findings.warning("not_on_usb", f"{board} ({', '.join(held)}) is not on a USB port of this PC: it cannot be flashed from here.", board=board)
        if seen.get("online") and seen.get("ip"):
            networks.setdefault(".".join(str(seen["ip"]).split(".")[:3]), []).append(board)
    if len(networks) > 1:
        text = "; ".join(f"{', '.join(boards)} in {network}.x" for network, boards in sorted(networks.items()))
        findings.warning("networks", f"The boards announce themselves from different networks ({text}): sources, nodes and sinks must reach each "
                         "other, and what the displays show comes as broadcasts of one network.")
    for sink in profile["sinks"]:
        entry = lab.get(sink["board"])
        if entry is not None and not entry.get("monitor"):
            findings.warning("sink_without_display", f"{sink['board']} is not marked as a board with a display in the lab file "
                             "(\"monitor\": true): its default firmware has nothing to show the class on.", board=sink["board"])
    if profile["sinks"]:
        findings.add("note", "sink_firmware", "The sinks show the class the head recognises, and nothing else, with their default firmware of this "
                     "version. A display board that was flashed before shows status lines: flash it once (Deploy with \"also give the sinks their "
                     "default firmware\").")


def node_numbers(profile: dict, description: dict, plan: dict | None, lab: dict[str, dict], findings: control_checks.Findings) -> list[dict]:
    """RAM, flash and checkpoint slot of every node against its board."""
    training = profile["training"]
    inference_only = training["mode"] == "inference"
    layers = len(description["layers"])
    count = len(profile["nodes"])
    inputs = description["inputs"]
    image = description["trainable_bytes"]  # complete images: every node holds all of it
    rows = []
    for index, node in enumerate(profile["nodes"]):
        entry = lab.get(node["board"])
        row: dict[str, Any] = {"node": index, "board": node["board"], "first": node["first"], "last": node["last"],
                               "job": "alone" if count == 1 else "head" if index == 0 else "worker"}
        if entry is None:
            rows.append(row)
            continue
        directory = cluster_test.board_dir(entry)
        row["kind"] = directory
        planned = (plan or {}).get("nodes") or []
        if index < len(planned):
            arena = planned[index]["arena_inference" if inference_only else "arena_training"]
            need = control_checks.ram_need(arena, image, layers)
            application = APPLICATION_RAM
            if index == 0:
                application += rehearsal_bytes(profile, inputs) + REMOTE_SOURCE_RAM * len(profiles.remote_sources(profile))
            budgets = resources.lab_entry_budgets(entry, count)
            flash = description["model_bytes"] + image
            row.update({"arena": arena, "firmware_arena": need["firmware_arena"], "weights": image, "tables": need["tables"], "application": application,
                        "ram": need["ram"] + application, "ram_budget": budgets["ram"], "flash": flash, "flash_budget": budgets["case"]})
            if budgets["ram"] and row["ram"] > budgets["ram"]:
                findings.error("ram", f"Node {index} ({node['board']}): its layers [{node['first']}, {node['last']}) need {control_checks.fmt(row['ram'])} "
                               f"bytes of RAM ({control_checks.fmt(need['firmware_arena'])} arena, {control_checks.fmt(image)} weights, "
                               f"{control_checks.fmt(application)} for the windows of the application), the board has "
                               f"{control_checks.fmt(budgets['ram'])} for a node.", node=index, board=node["board"])
            if budgets["case"] and flash > budgets["case"]:
                findings.error("flash", f"Node {index} ({node['board']}): the model takes {control_checks.fmt(flash)} bytes of flash, the board has "
                               f"{control_checks.fmt(budgets['case'])} for it.", node=index, board=node["board"])
        capacity = checkpoint_capacity(directory)
        row["checkpoint"] = capacity
        if inference_only:
            row["keeps_weights"] = None
        elif capacity["bytes"] is None:
            row["keeps_weights"] = True  # a file of the operating system
        else:
            row["keeps_weights"] = image <= capacity["bytes"]
            if not row["keeps_weights"]:
                findings.warning("not_persistent", f"Node {index} ({node['board']}) cannot keep the trained weights: a checkpoint slot of the board "
                                 f"holds {control_checks.fmt(capacity['bytes'])} bytes, the trainable image has {control_checks.fmt(image)}.",
                                 node=index, board=node["board"])
        if directory == "nucleo-n657x0-q":
            findings.warning("ram_node", f"Node {index} ({node['board']}) runs from RAM in development boot: its checkpoints stay in the NOR flash, "
                             "the node itself is gone after a power cycle and has to be loaded again (Deploy).", node=index, board=node["board"])
        rows.append(row)
    return rows


def addresses(profile: dict, lab: dict[str, dict]) -> dict[str, str]:
    """board -> its fixed address in the profile's network, where it needs one."""
    return {name: str(entry["ip"]) for name, entry in lab.items() if re.match(r"^\d+\.\d+\.\d+\.\d+$", str(entry.get("ip", "")))}


def builds(profile: dict, description: dict, plan: dict | None, lab: dict[str, dict], files: dict[str, str], lab_file: dict | None = None,
           with_sinks: bool = False) -> list[dict]:
    """What is built for every board of the profile: its job, its build directory name and its settings.

    ``files``: "model", "trainable" and "labels", the paths the firmware embeds. A node of a cluster
    takes its address from the lab file (its entry of the peer list); a board alone asks DHCP unless
    sources send it their samples; a source asks DHCP and is told the head's address.
    """
    lab_file = lab_file or {}
    fixed = addresses(profile, lab)
    training = profile["training"]
    nodes = profile["nodes"]
    count = len(nodes)
    head_board = nodes[0]["board"] if nodes else None
    remote = profiles.remote_sources(profile)
    inference_only = training["mode"] == "inference"
    network = {"EDGEIST_BOARD_GATEWAY": str(lab_file.get("gateway", "192.168.31.1")), "EDGEIST_BOARD_NETMASK": str(lab_file.get("netmask", "255.255.255.0"))}
    port = int(lab_file.get("port", CLUSTER_PORT))
    planned = (plan or {}).get("nodes") or []
    out = []

    entries = []
    for source in profile["sources"]:
        entries.append("local" if source["board"] == head_board else f"{profiles.source_name(source)}:{len(source['channels'])}")
    local = next((source for source in profile["sources"] if source["board"] == head_board), None)

    for index, node in enumerate(nodes):
        entry = lab.get(node["board"]) or {}
        settings = {"EDGEIST_BOARD_APP": "sensors", "EDGEIST_BOARD_SENSOR_ROLE": "node", "EDGEIST_ENABLE_TRAINING": "OFF" if inference_only else "ON",
                    "EDGEIST_BOARD_MODEL": files["model"], "EDGEIST_BOARD_TRAINABLE": files["trainable"], "EDGEIST_BOARD_LABELS": files["labels"],
                    "EDGEIST_BOARD_SENSOR_INPUT": profile["input"]["kind"], "EDGEIST_BOARD_SENSOR_WINDOW": str(profile["input"]["window"]),
                    "EDGEIST_BOARD_SENSOR_RATE_HZ": str(profile["input"]["rate_hz"]),
                    "EDGEIST_BOARD_LEARNING_RATE": decimal(training["learning_rate"]), "EDGEIST_BOARD_BATCH_SIZE": str(training["batch"]),
                    "EDGEIST_BOARD_OPTIMIZER": training["optimizer"], "EDGEIST_BOARD_BPTT_WINDOW": str(training["bptt_window"]),
                    "EDGEIST_BOARD_CLIP_NORM": decimal(training["clip_norm"]), "EDGEIST_BOARD_FROZEN_PREFIX": str(frozen_prefix(training, description)),
                    **network}
        if index < len(planned):
            arena = planned[index]["arena_inference" if inference_only else "arena_training"]
            settings["EDGEIST_BOARD_ARENA_BYTES"] = str(control_checks.ram_need(arena, 0, 0)["firmware_arena"])
        if count > 1:
            settings["EDGEIST_BOARD_PEERS"] = ";".join(f"{fixed.get(other['board'], '0.0.0.0')}:{port}" for other in nodes)
            settings["EDGEIST_BOARD_NODE_INDEX"] = str(index)
            settings["EDGEIST_BOARD_SPLIT"] = ";".join(str(other["first"]) for other in nodes[1:])
        else:
            settings["EDGEIST_BOARD_PEERS"] = ""
            settings["EDGEIST_BOARD_NODE_INDEX"] = "0"
            settings["EDGEIST_BOARD_SPLIT"] = ""
            if remote:  # the sources need to know where it is
                settings["EDGEIST_BOARD_USE_DHCP"] = "OFF"
                settings["EDGEIST_BOARD_STATIC_IP"] = fixed.get(node["board"], "0.0.0.0")
            else:
                settings["EDGEIST_BOARD_USE_DHCP"] = "ON"
        if index == 0:
            settings["EDGEIST_BOARD_SENSOR_SOURCES"] = ",".join(entries) or "local"
            settings["EDGEIST_BOARD_SENSOR_FUSION"] = profile["fusion"]
            settings["EDGEIST_BOARD_SENSOR_CHANNELS"] = ",".join(local["channels"]) if local else ""
            settings["EDGEIST_BOARD_SENSOR_NAME"] = profiles.source_name(local) if local else ""
            settings["EDGEIST_BOARD_SENSOR_REHEARSAL_BYTES"] = str(rehearsal_bytes(profile, description["inputs"]))
        else:
            settings.update({"EDGEIST_BOARD_SENSOR_SOURCES": "local", "EDGEIST_BOARD_SENSOR_FUSION": "fused", "EDGEIST_BOARD_SENSOR_CHANNELS": "",
                             "EDGEIST_BOARD_SENSOR_NAME": "", "EDGEIST_BOARD_SENSOR_REHEARSAL_BYTES": "0"})
        address = fixed.get(node["board"], "") if count > 1 or remote else "dhcp"
        out.append({"board": node["board"], "kind": cluster_test.board_dir(entry) if entry else node.get("kind", ""),
                    "job": "alone" if count == 1 else "head" if index == 0 else "worker", "node": index, "directory": f"{node['board']}-node",
                    "address": address, "settings": settings})

    for source in remote:
        entry = lab.get(source["board"]) or {}
        settings = {"EDGEIST_BOARD_APP": "sensors", "EDGEIST_BOARD_SENSOR_ROLE": "source", "EDGEIST_BOARD_SENSOR_NAME": profiles.source_name(source),
                    "EDGEIST_BOARD_SENSOR_TARGET": fixed.get(head_board or "", "0.0.0.0"), "EDGEIST_BOARD_SENSOR_CHANNELS": ",".join(source["channels"]),
                    "EDGEIST_BOARD_SENSOR_RATE_HZ": str(profile["input"]["rate_hz"]), "EDGEIST_BOARD_PEERS": "", "EDGEIST_BOARD_NODE_INDEX": "0",
                    "EDGEIST_BOARD_USE_DHCP": "ON", **network}
        out.append({"board": source["board"], "kind": cluster_test.board_dir(entry) if entry else source.get("kind", ""), "job": "source", "node": None,
                    "directory": f"{source['board']}-source", "address": "dhcp", "settings": settings})

    if with_sinks:
        for sink in profile["sinks"]:
            entry = lab.get(sink["board"]) or {}
            out.append({"board": sink["board"], "kind": cluster_test.board_dir(entry) if entry else sink.get("kind", ""), "job": "sink", "node": None,
                        "directory": f"{sink['board']}-sink", "address": "dhcp",
                        "settings": {"EDGEIST_BOARD_APP": "default", "EDGEIST_BOARD_PEERS": "", "EDGEIST_BOARD_NODE_INDEX": "0", "EDGEIST_BOARD_USE_DHCP": "ON"}})
    return out


def evaluate(profile: dict, description: dict | None, plan: dict | None, lab: dict[str, dict], available: dict[str, dict],
             plan_error: str | None = None, model_error: str | None = None) -> dict:
    """Everything the page shows about a profile: findings, the numbers of the nodes, whether the weights can be kept."""
    findings = control_checks.Findings()
    if model_error:
        findings.error("model", model_error)
    planned = structure(profile, description, lab, findings)
    result: dict[str, Any] = {"expected_inputs": profiles.model_inputs(profile), "stream_channels": profiles.stream_channels(profile),
                              "jobs": profiles.board_jobs(profile), "nodes": [], "persistent": None,
                              "sources": [{"board": source["board"], "channels": len(source["channels"]), "local": profiles.is_local(profile, source),
                                           "name": profiles.source_name(source)} for source in profile["sources"]]}
    if description is not None:
        model_rules(profile, description, findings)
    network_rules(profile, lab, available, findings)
    if plan_error and not any(finding["kind"] == "bptt" for finding in findings.items):  # a missing BPTT window is said already
        findings.error("plan", f"The memory of this division cannot be planned: {plan_error}")
    if description is not None and planned:
        result["nodes"] = node_numbers(profile, description, plan, lab, findings)
        keeps = [row.get("keeps_weights") for row in result["nodes"]]
        if profile["training"]["mode"] != "inference" and keeps:
            result["persistent"] = all(keep is not False for keep in keeps)
            if result["persistent"]:
                findings.add("note", "persistent", "Every node can keep the trained weights: Save writes a checkpoint on all of them, and they load "
                             "it after a reset or a power cycle.")
            else:
                findings.warning("weights_menu", "The weights cannot be kept on every node, so Save will be refused. The model is still trained on "
                                 "the nodes: read the weights and biases with Weights > Collect from the nodes, and flash the nodes with them when "
                                 "they are needed again (Weights > Flash the nodes).")
    result["findings"] = findings.items
    result["errors"] = findings.errors
    result["warnings"] = sum(1 for finding in findings.items if finding["level"] == "warning")
    return result


def even_division(description: dict, count: int) -> list[tuple[int, int]]:
    """The layers divided evenly over `count` nodes, on the valid cuts of the model: [(first, last)]. A model
    with fewer cuts than that gives as many parts as it has (the caller says that it wanted more)."""
    layers = len(description["layers"])
    cuts = sorted(set(description.get("cuts") or []))
    count = min(count, len(cuts) + 1)
    if count <= 1:
        return [(0, layers)]
    chosen: list[int] = []
    for index in range(1, count):
        ideal = index * layers / count
        free = [cut for cut in cuts if cut not in chosen and (not chosen or cut > chosen[-1]) and len(cuts) - cuts.index(cut) >= count - index]
        if not free:
            break
        chosen.append(min(free, key=lambda cut: abs(cut - ideal)))
    bounds = [0, *chosen, layers]
    return [(bounds[index], bounds[index + 1]) for index in range(len(bounds) - 1)]
