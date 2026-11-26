#!/usr/bin/env python3
"""Control dashboard of the Edgeist lab: configure tests, give them models, check that they fit.

    python3 boards/common/tools/control_dashboard/control_dashboard.py          # then open http://127.0.0.1:8091
    python3 boards/common/tools/control_dashboard/control_dashboard.py --data ~/edgeist-tests --port 8092

The page shows the boards of the lab files (examples/train_compare/lab_mixed.json and
lab_5boards.json) as the showcase dashboard does (boards/common/tools/edgeist_dashboard.py): the
ones in the network (their announcements, UDP 7007) or on a USB port of this PC first, the ones
not available now folded away. A test is configured on it: a model given to the page (its
model.hex and model_trainable.hex), the boards that run it (one controller, or several in the
network, node 0 the coordinator), the layers of each node, and inference only or retraining
(every layer, the last layer, from a layer on; SGD, momentum or Adam).

Every change is checked with the numbers of the runtime and of the boards (README.md: where
each number comes from): a node whose layers need more RAM for inference than its board has,
or more with retraining, or more flash, is an error on the page. Tests are saved as JSON files
in build/control_dashboard/tests (--data). Nothing here builds, flashes or starts anything on a
board: this version configures and checks.

Standard library only; numpy for the model files (nmcm_common, as the test runner uses it); the
memory plans come from edgeist-plan-model (plan_model.cpp), which this script builds against the
host build of the repository (build/host-release) when it is missing or out of date.
"""

from __future__ import annotations

import argparse
import base64
import glob
import importlib
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

sys.dont_write_bytecode = True  # no __pycache__ in this folder or in the modules it imports from the repository

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import checks  # noqa: E402
import resources  # noqa: E402
import runs  # noqa: E402
import store  # noqa: E402
import timing  # noqa: E402
from resources import ROOT, cluster_test, nodes  # noqa: E402

import edgeist_dashboard  # noqa: E402  (boards/common/tools: lab files, announcements, USB, as the showcase dashboard)
import lab_file  # noqa: E402  (boards/common/tools: a lab file with what only this lab knows laid over it)

STATIC = os.path.join(HERE, "static")
PLANNER_SOURCES = [os.path.join(HERE, "plan_model.cpp"), os.path.join(HERE, "build_planner.sh")]
DEFAULT_LABS = [os.path.join(ROOT, "examples", "train_compare", name) for name in ("lab_mixed.json", "lab_5boards.json")]
MAX_BODY = 200 * 1024 * 1024
CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}


class PlannerError(RuntimeError):
    """edgeist-plan-model is missing, cannot be built, or refused the model or the division."""


class Planner:
    """edgeist-plan-model: built when needed, its answers cached."""

    def __init__(self, host_build: str, out_dir: str) -> None:
        self.host_build = os.path.abspath(host_build)
        self.path = os.path.join(out_dir, "edgeist-plan-model")
        self.out_dir = out_dir
        self.lock = threading.Lock()
        self.cache: dict[tuple, dict] = {}
        self.error: str | None = None

    def libraries(self) -> list[str]:
        return [os.path.join(self.host_build, "runtime", "libedgeist_runtime.a"), os.path.join(self.host_build, "distributed", "libedgeist_distributed.a")]

    def ensure(self) -> None:
        """Builds the program when it is missing or older than its sources or the host libraries."""
        with self.lock:
            inputs = [path for path in PLANNER_SOURCES + self.libraries() if os.path.exists(path)]
            if os.path.exists(self.path) and all(os.path.getmtime(path) <= os.path.getmtime(self.path) for path in inputs):
                self.error = None
                return
            env = dict(os.environ, EDGEIST_HOST_BUILD=self.host_build, EDGEIST_PLANNER_DIR=self.out_dir)
            result = subprocess.run([os.path.join(HERE, "build_planner.sh")], capture_output=True, text=True, env=env, check=False)
            if result.returncode != 0:
                self.error = (result.stderr or result.stdout).strip()[-1500:]
                raise PlannerError(f"edgeist-plan-model cannot be built: {self.error}")
            self.cache.clear()
            self.error = None

    def run(self, command: str, model: str, trainable: str, *options: str) -> dict:
        key = (command, model, os.path.getmtime(model), trainable, options)
        with self.lock:
            if key in self.cache:
                return self.cache[key]
        self.ensure()
        result = subprocess.run([self.path, command, "--model", model, "--trainable", trainable, *options], capture_output=True, text=True, check=False)
        try:
            answer = json.loads(result.stdout)
        except ValueError as error:
            raise PlannerError(f"edgeist-plan-model {command}: {result.stderr.strip() or result.stdout.strip() or error}") from error
        if "error" in answer:
            raise PlannerError(answer["error"])
        with self.lock:
            if len(self.cache) > 256:
                self.cache.clear()
            self.cache[key] = answer
        return answer


#: Seconds after its last announcement (one every 5 s) that a board counts as in the network.
ONLINE_SECONDS = 12


def announced_kind(info: dict) -> str:
    """The directory under boards/ of the board that sent an announcement (its board= field)."""
    return edgeist_dashboard.ANNOUNCED_AS.get(info["board"], info["board"].lower())


def mac_number(text: object) -> int | None:
    """A MAC address as a number, whatever its separators and case; the EUI-64 that esptool shows for an
    ESP32-C6 (xx:xx:xx:ff:fe:xx:xx:xx) as the MAC it is made of. None when it is none."""
    digits = re.sub(r"[^0-9a-fA-F]", "", str(text or ""))
    if len(digits) == 16 and digits[6:10].lower() == "fffe":
        digits = digits[:6] + digits[10:]
    return int(digits, 16) if len(digits) == 12 else None


def same_board_mac(entry: dict, announced: object) -> bool:
    """Whether an announcement's MAC is the board of a lab entry with "mac". An ESP chip has four MACs from
    its base MAC on (station, access point, Bluetooth, Ethernet: base + 0 to 3) and esptool read-mac shows
    the base: an ESP board of the lab file is also its announcement from one of the others."""
    want, got = mac_number(entry.get("mac")), mac_number(announced)
    if want is None or got is None:
        return False
    if entry.get("flash") in cluster_test.ESP_METHODS:
        return 0 <= got - want <= 3
    return got == want


def match_boards(entries: list[dict], announced: list[dict], usb: list[dict], ports: list[str], now: float) -> dict[str, dict]:
    """Which announcement belongs to which board of the lab files, and which boards are on USB.

    A board of a lab file is the announcement with its "mac" (optional in the lab file), else the
    one from its own address (a node's static address), else, when it is the only board of its kind
    in the lab files, the newest announcement of that kind. Two or more boards of one kind without
    "mac" cannot be told apart by their announcements (the same board= field, DHCP addresses): none
    of them is guessed, their announcements are listed apart and marked "ambiguous". On USB a
    board is its probe's serial number or its serial port, whatever its kind. Returns name ->
    state; announcements that belong to no board of the lab files under names of their own.
    """
    serials = {device["serial"] for device in usb if device.get("serial")}
    # One board, one MAC: its older announcements (from its node's static address during a run, from DHCP
    # with its default firmware) are not other boards. Only the newest announcement of each MAC counts.
    newest: dict[object, dict] = {}
    for position, info in enumerate(announced):
        mac = mac_number(info.get("mac"))
        key = mac if mac is not None else ("no mac", position)
        if key not in newest or info["last_seen"] > newest[key]["last_seen"]:
            newest[key] = info
    infos = list(newest.values())
    owner: dict[int, str] = {}  # index in infos -> name of the lab entry

    def take(name: str, index: int) -> None:
        owner[index] = name

    def free(kind: str | None = None) -> list[int]:
        return [index for index, info in enumerate(infos) if index not in owner and (kind is None or announced_kind(info) == kind)]

    named = {entry["name"]: entry for entry in entries}
    kinds: dict[str, list[dict]] = {}
    for entry in entries:
        kinds.setdefault(cluster_test.board_dir(entry), []).append(entry)
    for entry in entries:  # 1. by MAC
        hit = next((index for index in free() if same_board_mac(entry, infos[index].get("mac"))), None)
        if hit is not None:
            take(entry["name"], hit)
    for entry in entries:  # 2. by the board's own (static) address, where boards of one kind are to be told apart
        if entry["name"] in owner.values() or entry.get("mac") or entry.get("ip") in (None, "", "auto"):
            continue
        if len(kinds[cluster_test.board_dir(entry)]) < 2:
            continue  # the only board of its kind: its newest announcement (3.), not an old one from its node's address
        hit = next((index for index in free(cluster_test.board_dir(entry)) if infos[index].get("ip") == entry["ip"]), None)
        if hit is not None:
            take(entry["name"], hit)
    ambiguous_kinds = set()
    for kind, same in kinds.items():  # 3. by kind, only when one board of the lab files is of this kind
        waiting = [entry for entry in same if entry["name"] not in owner.values() and not entry.get("mac")]
        candidates = free(kind)
        if not waiting or not candidates:
            continue
        if len(same) == 1:
            take(waiting[0]["name"], max(candidates, key=lambda index: infos[index]["last_seen"]))
        else:
            ambiguous_kinds.add(kind)

    def live(info: dict) -> dict:
        age = now - info["last_seen"]
        return {"ip": info.get("ip"), "via": info.get("via"), "rssi": info.get("rssi"), "uptime": info.get("uptime"), "mac": info.get("mac"),
                "link": info.get("link", "ethernet"), "age": age, "online": age < ONLINE_SECONDS, "announcements": info.get("count")}

    result: dict[str, dict] = {}
    by_name = {name: index for index, name in owner.items()}
    for entry in entries:
        name = entry["name"]
        console = entry.get("console", "")
        on_usb = bool(entry.get("serial") and (entry["serial"] in serials or any(entry["serial"] in port for port in ports)))
        if entry.get("usb_path"):
            # Its USB socket (an ESP board whose serial chip has no serial number: two such boards share a by-id name).
            on_usb = on_usb or os.path.exists(entry["usb_path"])
        else:
            on_usb = on_usb or bool(console and (glob.glob(console) if glob.has_magic(console) else os.path.exists(console)))
        method = entry.get("flash", "")
        state = {"board": cluster_test.board_dir(entry), "usb": on_usb, "online": False,
                 "expected_link": "wlan" if method in ("psoc", "pi", "esp-idf", "esp8266", "bouffalo") else "ethernet",
                 "ambiguous": cluster_test.board_dir(entry) in ambiguous_kinds and name not in by_name}
        if name in by_name:
            state.update(live(infos[by_name[name]]))
        result[name] = state
    unknown_names: dict[str, int] = {}
    shown_online = {announced_kind(infos[index]) for index in owner if now - infos[index]["last_seen"] < ONLINE_SECONDS}
    for index in free():
        info = infos[index]
        if now - info["last_seen"] >= ONLINE_SECONDS and announced_kind(info) in shown_online:
            continue  # an older announcement of a board shown with a newer one (a node's static address after a run)
        base = info["board"].lower()
        unknown_names[base] = unknown_names.get(base, 0) + 1
        name = base if unknown_names[base] == 1 and base not in named else f"{base} {str(info.get('mac') or info.get('ip'))[-8:]}"
        result[name] = dict(live(info), board=info["board"], ambiguous=announced_kind(info) in ambiguous_kinds)
    return result


def training_options(config: dict) -> list[str]:
    training = config.get("training") or {}
    options = ["--mode", str(training.get("mode", "inference")), "--optimizer", str(training.get("optimizer", "sgd")),
               "--bptt-window", str(int(training.get("bptt_window", 0) or 0))]
    if training.get("mode") == "frozen_prefix":
        options += ["--frozen-prefix", str(int(training.get("frozen_prefix", 0) or 0))]
    return options


class Dashboard:
    """What the page asks for: the lab, the models, the tests and the checks."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.lab_files = [os.path.abspath(path) for path in (args.lab or DEFAULT_LABS)]
        self.lab = edgeist_dashboard.Lab(self.lab_files)
        self.lab_lock = threading.Lock()
        self.load_lab()
        self.store = store.Store(args.data)
        self.planner = Planner(args.host_build, os.path.join(ROOT, "build", "control_dashboard", "bin"))
        self.sizes_cache: dict[str, object] = {}
        self.runs = runs.Runs(self.store.data, os.path.abspath(args.host_build))

    def lab_times(self) -> dict[str, float | None]:
        # cluster_test.py too: its budgets are read from it, and other sessions change them.
        watched = [path for lab in self.lab_files for path in lab_file.files(lab)]  # a lab file and its lab.local.json
        return {path: os.path.getmtime(path) if os.path.exists(path) else None for path in [*watched, cluster_test.__file__]}

    def load_lab(self) -> None:
        """The boards of the lab files, as the showcase's Lab reads them (the first entry of a name counts)."""
        times = self.lab_times()
        boards: list[dict] = []
        in_files: dict[str, list[str]] = {}
        for path in self.lab_files:
            try:
                entries = lab_file.load(path).get("boards", [])
            except (OSError, ValueError) as error:
                print(f"lab file {path}: {error}", file=sys.stderr)
                continue
            for entry in entries:
                in_files.setdefault(entry.get("name"), []).append(os.path.relpath(path, ROOT))
                if entry.get("name") and not any(known["name"] == entry["name"] for known in boards):
                    boards.append(entry)
        self.lab.boards = boards
        self.in_files = in_files
        self.entries = {entry["name"]: entry for entry in boards}
        #: lab file (relative to the repository) -> the names of its boards
        self.lab_boards = {os.path.relpath(path, ROOT): [name for name, files in in_files.items() if os.path.relpath(path, ROOT) in files]
                           for path in self.lab_files}
        self.lab_loaded = times

    def refresh_lab(self) -> None:
        """Reads the lab files and cluster_test.py's budgets again when one has changed since (other sessions
        edit them while the page runs)."""
        with self.lab_lock:
            times = self.lab_times()
            if times == self.lab_loaded:
                return
            if times.get(cluster_test.__file__) != self.lab_loaded.get(cluster_test.__file__):
                try:
                    importlib.reload(cluster_test)  # the same module object: resources, checks and run_test see it
                except Exception as error:  # noqa: BLE001  (a file being edited: keep what was read before)
                    print(f"cluster_test.py not read again: {error}", file=sys.stderr)
            self.load_lab()

    def listen(self) -> None:
        threading.Thread(target=self.lab.listen, args=(edgeist_dashboard.ANNOUNCE_PORT, self.lab.on_announcement), daemon=True).start()

    # --- Lab ---------------------------------------------------------------------------------

    def availability(self) -> tuple[dict[str, dict], dict]:
        """name -> online, USB, address ... of every board of the lab files and of every other board that announces itself; and this PC."""
        with self.lab.lock:
            announced = [dict(info) for info in self.lab.announced.values()]
        usb = edgeist_dashboard.Lab.usb_devices()
        seen = match_boards(list(self.entries.values()), announced, usb, edgeist_dashboard.Lab.serial_ports(), time.time())
        return seen, {"interfaces": edgeist_dashboard.pc_interfaces()}

    def state(self) -> dict:
        seen, pc = self.availability()
        boards = []
        for name, entry in self.entries.items():
            board = resources.describe_board(entry)
            live = seen.get(name, {})
            board.update({key: live.get(key) for key in ("online", "usb", "ip", "via", "rssi", "uptime", "age", "mac", "ambiguous")})
            board["link"] = board.get("link") or live.get("expected_link") or "ethernet"
            board["available"] = bool(live.get("online") or live.get("usb"))
            board["lab_files"] = self.in_files.get(name, [])
            boards.append(board)
        for name, live in seen.items():
            if name not in self.entries:
                boards.append({"name": name, "board": live.get("board"), "known": False, "online": live.get("online"), "usb": False,
                               "available": bool(live.get("online")), "link": live.get("link", "ethernet"), "ip": live.get("ip"),
                               "mac": live.get("mac"), "via": live.get("via"), "uptime": live.get("uptime"), "age": live.get("age"),
                               "rssi": live.get("rssi"), "unknown": True, "ambiguous": live.get("ambiguous"), "budgets": {}})
        try:
            self.planner.ensure()
        except PlannerError:
            pass
        sources = {key: source.as_dict() for key, source in resources.budget_sources().items()}
        active = self.runs.active()
        run = None
        if active:
            state = self.runs.state(active)
            run = {"id": active, "phase": state.get("phase"), "message": state.get("message"), "test": (state.get("test") or {}).get("name"),
                   "build_only": state.get("build_only")}
        return {
            "run": run,
            "now": time.time(),
            "pc": {"hostname": socket.gethostname(), "interfaces": pc.get("interfaces", []), "memory": resources.pc_memory()},
            "boards": boards,
            "lab_files": [os.path.relpath(path, ROOT) for path in self.lab_files],
            "data": self.store.data,
            "planner": {"path": self.planner.path, "error": self.planner.error},
            "sources": sources,
            "rule": {"heap_fixed": nodes.HEAP_FIXED_BYTES, "heap_per_layer": nodes.HEAP_BYTES_PER_LAYER},
            "speeds": {kind: speed.as_dict() for kind, speed in self.speeds().items()},
            "links": {kind: link.as_dict() for kind, link in timing.LINKS.items()},
        }

    def lab_file_for(self, names: list[str]) -> str:
        """The lab file with the fewest boards that holds every board of a test (its addresses and probes for a run)."""
        candidates = [path for path, boards in self.lab_boards.items() if all(name in boards for name in names)]
        return min(candidates, key=lambda path: len(self.lab_boards[path]), default="")

    # --- Models ------------------------------------------------------------------------------

    def describe(self, model: str, trainable: str) -> dict:
        return self.planner.run("describe", model, trainable)

    def with_case(self, meta: dict) -> dict:
        """A model's meta with the train_compare case it belongs to (data set, recipe, PC reference), if one is in build/."""
        files = self.store.model_files(meta["id"])
        case = self.runs.case_of(meta["id"], files)
        meta = dict(meta, case=os.path.relpath(case, ROOT) if case else None)
        if case:
            meta["recipe"] = runs.run_test.recipe_training(case)
        return meta

    def add_model(self, body: dict) -> dict:
        try:
            model = base64.b64decode(body.get("model", ""), validate=True)
            trainable = base64.b64decode(body.get("trainable", ""), validate=True)
        except ValueError as error:
            raise store.StoreError(f"the files did not arrive (base64: {error})") from error
        return self.with_case(self.store.add_model(str(body.get("name", "model")), model, trainable, self.describe))

    def repo_models(self) -> list[dict]:
        """Complete models in build/ and examples/ (X.hex with X_trainable.hex), newest first; partition images of nodes left out."""
        found = []
        skip = {"CMakeFiles", "builds", "esp-idf", "bootloader", "nodes", "node0", "node1", "node2", "node3", "node4", "node5", "_deps", "Testing"}
        for top, depth in ((os.path.join(ROOT, "build"), 4), (os.path.join(ROOT, "examples"), 3)):
            base_depth = top.rstrip(os.sep).count(os.sep)
            for folder, folders, files in os.walk(top):
                if folder.count(os.sep) - base_depth >= depth:
                    folders[:] = []
                # Not the dashboard's own store: those models are listed as "given to the page".
                folders[:] = [name for name in folders if name not in skip and not name.startswith(".")
                              and os.path.join(folder, name) != self.store.data]
                for file in files:
                    if file.endswith("_trainable.hex"):
                        model = os.path.join(folder, file[: -len("_trainable.hex")] + ".hex")
                        if os.path.exists(model):
                            found.append({"path": os.path.relpath(model, ROOT), "trainable": os.path.relpath(os.path.join(folder, file), ROOT),
                                          "bytes": os.path.getsize(model) + os.path.getsize(os.path.join(folder, file)),
                                          "modified": os.path.getmtime(model)})
        found.sort(key=lambda item: item["modified"], reverse=True)
        return found[:80]

    def import_model(self, body: dict) -> dict:
        wanted = body.get("path")
        match = next((item for item in self.repo_models() if item["path"] == wanted), None)
        if not match:
            raise store.StoreError(f"{wanted!r} is not one of the models listed in this repository")
        with open(os.path.join(ROOT, match["path"]), "rb") as handle:
            model = handle.read()
        with open(os.path.join(ROOT, match["trainable"]), "rb") as handle:
            trainable = handle.read()
        name = body.get("name") or match["path"]
        return self.with_case(self.store.add_model(name, model, trainable, self.describe))

    def model_of(self, config: dict) -> tuple[dict | None, tuple[str, str] | None]:
        model = config.get("model") or {}
        if not model.get("id"):
            return None, None
        meta = self.store.model_meta(model["id"])
        return meta["description"], self.store.model_files(model["id"])

    # --- Checks ------------------------------------------------------------------------------

    def check(self, config: dict) -> dict:
        available, _ = self.availability()
        try:
            description, files = self.model_of(config)
        except store.StoreError as error:
            return checks.evaluate(config, None, None, self.entries, available) | {"model_error": str(error)}
        probe = checks.Findings()
        split = checks.structure(config, description, self.entries, probe) if description else None
        plan, plan_error = None, None
        if split is not None and files:
            options = training_options(config)
            options += ["--single"] if config.get("scope") == "single" else (["--split", ",".join(str(s) for s in split)] if split else [])
            try:
                plan = self.planner.run("plan", files[0], files[1], *options)
            except PlannerError as error:
                plan_error = str(error)
        result = checks.evaluate(config, description, plan, self.entries, available, plan_error)
        result["lab_file"] = self.lab_file_for([entry.get("board") for entry in config.get("nodes") or []])
        result["partition_images"] = bool(plan and plan.get("partition_images"))
        if split is not None and description and all(entry.get("board") in self.entries for entry in config.get("nodes") or []):
            kinds = [cluster_test.board_dir(self.entries[entry["board"]]) for entry in config["nodes"]]
            result["times"] = timing.division_times(description, kinds, [0] + list(split), config.get("training") or {}, self.speeds(),
                                                    self.micro_batch(config))
        return result

    def speeds(self) -> dict:
        """Seconds per unit of work of every kind of board with a measured run (timing.py), cached until a run is added."""
        # A run's state.json changes until it ends: its time joins the speeds then.
        runs_now = tuple(sorted((name, os.path.getmtime(path)) for name in os.listdir(self.runs.folder)
                                if os.path.exists(path := os.path.join(self.runs.folder, name, "state.json"))))
        if getattr(self, "_speeds_key", None) != runs_now:
            points = timing.documented_points() + timing.measured_points(self.runs.folder)
            self._speeds = timing.calibrate(points, self.describe)
            self._speeds_key = runs_now
        return self._speeds

    def micro_batch(self, config: dict) -> int:
        """Samples per optimizer step: the case's recipe when the model has one, else 8 (the recipes' default)."""
        model_id = (config.get("model") or {}).get("id")
        try:
            case = self.runs.case_of(model_id, self.store.model_files(model_id)) if model_id else None
        except store.StoreError:
            case = None
        if case:
            try:
                with open(os.path.join(case, "recipe.json"), encoding="utf-8") as handle:
                    return int(json.load(handle).get("micro_batch_size", 8))
            except (OSError, ValueError):
                pass
        return 8

    def run_check(self, body: dict) -> dict:
        """Whether the test on the page can be built and run: it must be saved, checked without errors, with a case."""
        config = body.get("config") or {}
        file = body.get("file")
        saved = None
        if file:
            try:
                saved = self.store.load_test(file)
            except store.StoreError:
                saved = None
        check = self.check(config)
        try:
            _, files = self.model_of(config)
        except store.StoreError:
            files = None
        return self.runs.readiness(config if saved else None, check, files, self.lab_boards, self.entries)

    def start_run(self, body: dict) -> dict:
        """Starts run_test.py for a saved test: a build only, or (with "confirm") a run on the boards."""
        file = body.get("file") or ""
        test = self.store.load_test(file)
        check = self.check(test)
        _, files = self.model_of(test)
        ready = self.runs.readiness(test, check, files, self.lab_boards, self.entries)
        if not ready["can_build"]:
            raise store.StoreError("the test cannot run: " + " ".join(ready["build"]))
        build_only = bool(body.get("build_only", True))
        if not build_only:
            if not body.get("confirm"):
                raise store.StoreError("a run on the boards flashes them: it needs \"confirm\": true")
            if not ready["can_run"]:
                raise store.StoreError("not on the boards now: " + " ".join(ready["boards"]))
        lab = body.get("lab") or (ready["lab_files"][0] if ready["lab_files"] else "")
        if lab not in ready["lab_files"]:
            raise store.StoreError(f"the lab file {lab!r} does not hold all boards of the test")
        options = {"lab": os.path.join(ROOT, lab), "subnet": body.get("subnet"), "gateway": body.get("gateway"), "build_only": build_only,
                   "keep": bool(body.get("keep")), "board_timeout": body.get("board_timeout") or 1200}
        run_id = self.runs.start(os.path.join(self.store.tests, file), test, options)
        return {"id": run_id}

    def image_sizes(self, model_id: str, description: dict, files: tuple[str, str]):
        if model_id not in self.sizes_cache:
            if description.get("layout") == 3:
                with open(files[0], "rb") as model, open(files[1], "rb") as trainable:
                    self.sizes_cache[model_id] = nodes.image_sizes(model.read(), trainable.read())
            else:
                self.sizes_cache[model_id] = checks.CompleteImages(len(description["layers"]), description["cuts"],
                                                                   description["model_bytes"] + description["trainable_bytes"])
        return self.sizes_cache[model_id]

    def divide(self, body: dict) -> dict:
        """The layers divided over the boards of a test: evenly on valid cuts, or as cluster_test.py divides them."""
        config = body.get("config") or {}
        how = body.get("how", "even")
        description, files = self.model_of(config)
        entries = config.get("nodes") or []
        if description is None or not entries:
            return {"error": "a model and at least one board first"}
        layer_count = len(description["layers"])
        if config.get("scope") == "single" or len(entries) == 1:
            return {"nodes": [dict(entries[0], first=0, last=layer_count)]}
        if len(entries) > len(description["cuts"]) + 1:
            return {"error": f"the model can be divided into {len(description['cuts']) + 1} parts at most ({len(entries)} boards in the test)"}
        estimate = None
        if how == "even":
            split = checks.even_split(description, len(entries))
            order = list(range(len(entries)))
        elif how == "time":
            unknown = [entry.get("board") for entry in entries if entry.get("board") not in self.entries]
            if unknown:
                return {"error": f"not in the lab files: {', '.join(map(str, unknown))}"}
            lab_entries = [self.entries[entry["board"]] for entry in entries]
            training = config.get("training") or {}
            ranges = self.planner.run("ranges", files[0], files[1], *training_options(config))
            key = "arena_training" if training.get("mode", "inference") != "inference" else "arena_inference"
            plans = nodes.RangePlans(ranges["layers"], {(r["first"], r["last"]): r[key] for r in ranges["ranges"]},
                                     {(r["first"], r["last"]): r["weights_bytes"] for r in ranges["ranges"]})
            sizes = self.image_sizes(config["model"]["id"], description, files)
            count = len(lab_entries)
            try:
                order, starts, estimate = timing.fit_by_time(
                    description, sizes, plans, lab_entries, [cluster_test.board_dir(entry) for entry in lab_entries], training, self.speeds(),
                    [cluster_test.case_budget(entry) for entry in lab_entries], [cluster_test.ram_budget(entry, count) for entry in lab_entries],
                    [0] * count, self.micro_batch(config))
            except ValueError as error:
                return {"error": str(error)}
            split = starts[1:]
        else:
            unknown = [entry.get("board") for entry in entries if entry.get("board") not in self.entries]
            if unknown:
                return {"error": f"not in the lab files: {', '.join(map(str, unknown))}"}
            lab_entries = [self.entries[entry["board"]] for entry in entries]
            ranges = self.planner.run("ranges", files[0], files[1], *training_options(config))
            sizes = self.image_sizes(config["model"]["id"], description, files)
            try:
                order, split = checks.fitting_division(description, sizes, ranges, lab_entries, config.get("training") or {})
            except nodes.NodesError as error:
                return {"error": f"no division fits these boards: {error}"}
        bounds = [0] + list(split) + [layer_count]
        ordered = [entries[index] for index in order]
        return {"nodes": [dict(entry, first=bounds[k], last=bounds[k + 1]) for k, entry in enumerate(ordered)], "order": order, "estimate_ms": estimate}


class Handler(BaseHTTPRequestHandler):
    dashboard: Dashboard
    server_version = "EdgeistControl/1"

    def log_message(self, *_args) -> None:  # one request per change on the page
        return

    def reply(self, code: int, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def json(self, code: int, value) -> None:
        self.reply(code, json.dumps(value).encode("utf-8"))

    def body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            raise store.StoreError(f"a request may have {MAX_BODY} bytes at most")
        data = self.rfile.read(length) if length else b"{}"
        try:
            value = json.loads(data.decode("utf-8"))
        except ValueError as error:
            raise store.StoreError(f"the request is not JSON: {error}") from error
        if not isinstance(value, dict):
            raise store.StoreError("the request must be a JSON object")
        return value

    def handle_api(self, method: str) -> None:
        path = urlparse(self.path).path
        parts = [unquote(part) for part in path.strip("/").split("/")]
        board = self.dashboard
        board.refresh_lab()
        try:
            if method == "GET" and path == "/api/state":
                return self.json(200, board.state())
            if method == "GET" and path == "/api/models":
                return self.json(200, board.store.list_models())
            if method == "POST" and path == "/api/models":
                return self.json(200, board.add_model(self.body()))
            if method == "GET" and path == "/api/repo-models":
                return self.json(200, board.repo_models())
            if method == "POST" and path == "/api/models/import":
                return self.json(200, board.import_model(self.body()))
            if method == "GET" and len(parts) == 3 and parts[:2] == ["api", "models"]:
                return self.json(200, board.with_case(board.store.model_meta(parts[2])))
            if method == "POST" and path == "/api/run-check":
                return self.json(200, board.run_check(self.body()))
            if method == "GET" and path == "/api/runs":
                return self.json(200, board.runs.list())
            if method == "POST" and path == "/api/runs":
                return self.json(200, board.start_run(self.body()))
            if method == "GET" and len(parts) == 3 and parts[:2] == ["api", "runs"]:
                return self.json(200, board.runs.get(parts[2]))
            if method == "POST" and len(parts) == 4 and parts[:2] == ["api", "runs"] and parts[3] == "stop":
                return self.json(200, board.runs.stop(parts[2]))
            if method == "POST" and path == "/api/check":
                return self.json(200, board.check(self.body().get("config") or {}))
            if method == "POST" and path == "/api/divide":
                return self.json(200, board.divide(self.body()))
            if method == "GET" and path == "/api/tests":
                return self.json(200, board.store.list_tests())
            if method == "POST" and path == "/api/tests":
                body = self.body()
                return self.json(200, board.store.save_test(body.get("test"), body.get("file"), overwrite=bool(body.get("overwrite"))))
            if len(parts) == 3 and parts[:2] == ["api", "tests"]:
                if method == "GET":
                    return self.json(200, board.store.load_test(parts[2]))
                if method == "PUT":
                    return self.json(200, board.store.save_test(self.body(), parts[2], overwrite=True))
                if method == "DELETE":
                    return self.json(200, {"trash": board.store.delete_test(parts[2])})
            return self.json(404, {"error": f"no such request: {method} {path}"})
        except store.StoreError as error:
            return self.json(400, {"error": str(error)})
        except PlannerError as error:
            return self.json(422, {"error": str(error)})

    def do_GET(self) -> None:  # noqa: N802  (http.server's name)
        path = urlparse(self.path).path
        if path.startswith("/api/"):
            return self.handle_api("GET")
        if path in ("/", "/index.html"):
            path = "/static/index.html"
        if path.startswith("/static/"):
            name = os.path.basename(path)
            full = os.path.join(STATIC, name)
            if os.path.isfile(full):
                with open(full, "rb") as handle:
                    return self.reply(200, handle.read(), CONTENT_TYPES.get(os.path.splitext(name)[1], "application/octet-stream"))
        return self.reply(404, b"not found", "text/plain")

    def do_POST(self) -> None:  # noqa: N802
        self.handle_api("POST")

    def do_PUT(self) -> None:  # noqa: N802
        self.handle_api("PUT")

    def do_DELETE(self) -> None:  # noqa: N802
        self.handle_api("DELETE")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8091, help="HTTP port (default 8091; the showcase dashboard has 8090)")
    parser.add_argument("--bind", default="127.0.0.1", help="address to serve on (default 127.0.0.1: this PC only)")
    parser.add_argument("--lab", action="append", help="lab files with the boards (default: examples/train_compare/lab_mixed.json and lab_5boards.json)")
    parser.add_argument("--data", default=os.path.join(ROOT, "build", "control_dashboard"),
                        help="folder of the saved tests and the given models (default build/control_dashboard)")
    parser.add_argument("--host-build", default=os.path.join(ROOT, "build", "host-release"),
                        help="host build whose runtime library edgeist-plan-model is built against (default build/host-release)")
    parser.add_argument("--no-listen", action="store_true", help="do not listen for the announcements of the boards (UDP 7007)")
    args = parser.parse_args()
    dashboard = Dashboard(args)
    try:
        dashboard.planner.ensure()
    except PlannerError as error:
        print(f"warning: {error}", file=sys.stderr)
    if not args.no_listen:
        dashboard.listen()
    Handler.dashboard = dashboard
    server = ThreadingHTTPServer((args.bind, args.port), Handler)
    print(f"Edgeist control dashboard on http://{'127.0.0.1' if args.bind == '0.0.0.0' else args.bind}:{args.port}/ "
          f"(lab files: {', '.join(os.path.relpath(path, ROOT) for path in dashboard.lab_files)}; tests and models: {dashboard.store.data})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
