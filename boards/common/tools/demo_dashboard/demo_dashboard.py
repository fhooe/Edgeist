#!/usr/bin/env python3
"""Edgeist demo dashboard: demonstrations as profiles (data sources, processing nodes, data sinks).

    python3 boards/common/tools/demo_dashboard/demo_dashboard.py          # then open http://127.0.0.1:8092

A web page on which a demonstration is put together and run: which boards with sensors deliver
the data, which boards run the model and which layers each of them runs, which boards show the
result; the model, defined here, loaded or kept after a training; the training itself, which the
boards do while the page tells them the class that is shown. A profile is saved, opened again,
changed and saved under another name; the repository ships the gesture showcase
(examples/gestures) as profiles.

It stands beside the showcase dashboard (../edgeist_dashboard.py, port 8090) and the control
dashboard (../control_dashboard, port 8091), looks like them and uses the control dashboard's
parts for the lab (lab files, announcements, USB) and for the memory plans (edgeist-plan-model).
The page has no external resources; the server is the standard library. README.md (next to this
file) describes the page, the profile format, the API and what was run on the boards.

Looking and checking touch no board: the dashboard listens for announcements (UDP 7007) and
for status lines and results (UDP 7010; the results are what the displays show). *Build only* touches none either. *Build and flash* flashes after a
confirmation; a teaching session and *Collect from the nodes* talk to the boards' command port
(UDP 7012).
"""

from __future__ import annotations

import argparse
import array
import base64
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import catalog  # noqa: E402
import link  # noqa: E402
import models as model_store  # noqa: E402
import profile_checks  # noqa: E402
import recordings  # noqa: E402
import profiles  # noqa: E402
from profile_checks import cluster_test, resources  # noqa: E402
from profiles import ROOT, ProfileError  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(HERE), "control_dashboard"))
import control_dashboard as control  # noqa: E402  (its lab part and its planner)

import edgeist_dashboard  # noqa: E402  (boards/common/tools: lab files, announcements, status lines, USB)
import lab_file  # noqa: E402  (boards/common/tools: a lab file with what only this lab knows laid over it)

STATIC = os.path.join(HERE, "static")
CONTROL_STYLE = os.path.join(os.path.dirname(HERE), "control_dashboard", "static", "style.css")
DEPLOYER = os.path.join(HERE, "deploy.py")
DEFAULT_LABS = [os.path.join(ROOT, "examples", "train_compare", "lab_mixed.json")]
MAX_BODY = 200 * 1024 * 1024
CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}
REPO_MODEL_DIRECTORIES = ("examples",)


def tail(path: str, lines: int) -> list[str]:
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            handle.seek(max(0, handle.tell() - 64 * 1024))
            return handle.read().decode("utf-8", "replace").splitlines()[-lines:]
    except OSError:
        return []


def pid_runs_deployer(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as handle:
            return b"deploy.py" in handle.read()
    except OSError:
        return False


class Deploys:
    """Runs of deploy.py: one at a time (the boards are shared), each a process of its own with a folder."""

    def __init__(self, data: str, host_build: str) -> None:
        self.directory = os.path.join(data, "deploys")
        self.data = data
        self.host_build = host_build
        self.lock = threading.Lock()
        os.makedirs(self.directory, exist_ok=True)

    def state(self, run_id: str) -> dict:
        if os.sep in run_id or run_id.startswith("."):
            raise ProfileError("not a run")
        try:
            with open(os.path.join(self.directory, run_id, "state.json"), encoding="utf-8") as handle:
                state = json.load(handle)
        except (OSError, ValueError) as error:
            raise ProfileError(f"no run {run_id}") from error
        if state.get("phase") not in ("done", "built", "failed", "stopped") and not pid_runs_deployer(state.get("pid")):
            state.update(phase="lost", message="the run ended without saying how (its process is gone)")
        state["id"] = run_id
        return state

    def ids(self) -> list[str]:
        return sorted((entry for entry in os.listdir(self.directory) if os.path.exists(os.path.join(self.directory, entry, "state.json"))), reverse=True)

    def active(self) -> str | None:
        for run_id in self.ids()[:5]:
            if self.state(run_id).get("phase") not in ("done", "built", "failed", "stopped", "lost"):
                return run_id
        return None

    def list(self, limit: int = 12) -> list[dict]:
        out = []
        for run_id in self.ids()[:limit]:
            state = self.state(run_id)
            out.append({key: state.get(key) for key in ("id", "profile", "phase", "message", "started", "updated", "build_only")})
        return out

    def get(self, run_id: str, lines: int = 80) -> dict:
        state = self.state(run_id)
        state["log"] = tail(os.path.join(self.directory, run_id, "deploy.log"), lines)
        return state

    def start(self, profile_path: str, profile: dict, options: dict) -> str:
        with self.lock:
            if self.active():
                raise ProfileError("another deploy is running: one at a time, the boards are shared")
            run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{profiles.slug(profile['name'])}"
            run_dir = os.path.join(self.directory, run_id)
            os.makedirs(run_dir)
            command = [sys.executable, "-B", DEPLOYER, "--profile", profile_path, "--data", self.data, "--host-build", self.host_build, "--run-dir", run_dir]
            if options.get("lab"):
                command += ["--lab", options["lab"]]
            for flag, key in (("--build-only", "build_only"), ("--sinks", "sinks"), ("--keep-weights", "keep_weights")):
                if options.get(key):
                    command.append(flag)
            if options.get("only"):
                command += ["--only", ",".join(options["only"])]
            if options.get("model"):
                command += ["--model", options["model"]]
            profiles.write_atomically(os.path.join(run_dir, "state.json"), json.dumps(
                {"profile": profile["name"], "phase": "starting", "message": "", "boards": [], "started": time.time(), "build_only": bool(options.get("build_only"))}
            ).encode("utf-8"))
            with open(os.path.join(run_dir, "deploy.log"), "wb") as log:
                process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=ROOT, start_new_session=True)
            state = json.load(open(os.path.join(run_dir, "state.json"), encoding="utf-8"))
            if "pid" not in state:
                state["pid"] = process.pid
                profiles.write_atomically(os.path.join(run_dir, "state.json"), json.dumps(state).encode("utf-8"))
            return run_id

    def stop(self, run_id: str) -> dict:
        state = self.state(run_id)
        if pid_runs_deployer(state.get("pid")):
            try:
                os.killpg(os.getpgid(state["pid"]), signal.SIGTERM)
            except OSError:
                pass
        return {"stopping": run_id}


def float_summary(data: bytes) -> dict:
    """What a block of float32 parameters holds: how many, the smallest, the largest, the mean, the mean magnitude."""
    values = array.array("f")
    values.frombytes(data[: len(data) - len(data) % 4])
    if sys.byteorder != "little":
        values.byteswap()
    if not values:
        return {"count": 0}
    return {"count": len(values), "min": min(values), "max": max(values), "mean": sum(values) / len(values),
            "mean_abs": sum(abs(value) for value in values) / len(values)}


class Dashboard(control.Dashboard):
    """What the page asks for. The lab part (lab files, announcements, USB) is the control dashboard's."""

    def __init__(self, args: argparse.Namespace) -> None:  # pylint: disable=super-init-not-called  (only its lab part is used)
        self.args = args
        self.data = os.path.abspath(args.data)
        self.lab_files = [os.path.abspath(path) for path in (args.lab or DEFAULT_LABS)]
        self.lab = edgeist_dashboard.Lab(self.lab_files)
        self.lab_lock = threading.Lock()
        self.load_lab()
        self.planner = control.Planner(args.host_build, os.path.join(ROOT, "build", "control_dashboard", "bin"))
        self.profiles = profiles.Profiles(self.data)
        self.models = model_store.Models(self.data, lambda model, trainable: self.planner.run("describe", model, trainable))
        self.deploys = Deploys(self.data, os.path.abspath(args.host_build))
        self.session: link.Session | None = None
        self.session_profile: dict | None = None
        self.session_lock = threading.Lock()
        self.node_infos: dict[str, dict] = {}
        self.status = link.send_status  # how a session says its steps to the network (a test keeps them to itself)
        self.found: tuple[float, tuple] | None = None  # when the boards were last looked for, and what was found
        self.found_lock = threading.Lock()

    def availability(self):
        """Which boards are in the network and on a USB port, as the control dashboard finds them (it reads some
        200 files of the system and asks for the interfaces: 6 ms). The page asks for the state and for the
        checks of its profile several times in a second while somebody works on it, so what was found is kept
        for one second."""
        now = time.monotonic()
        with self.found_lock:
            if self.found is None or now - self.found[0] > 1.0:
                self.found = (now, super().availability())
            return self.found[1]

    def listen(self) -> None:
        super().listen()
        threading.Thread(target=self.lab.listen, args=(edgeist_dashboard.STATUS_PORT, self.lab.on_status), daemon=True).start()
        threading.Thread(target=self.poll_nodes, daemon=True).start()

    # --- Lab ---------------------------------------------------------------------------------

    def lab_document(self) -> dict:
        try:
            return lab_file.load(self.lab_files[0])
        except (OSError, ValueError):
            return {}

    def state(self) -> dict:
        self.refresh_lab()
        seen, pc = self.availability()
        sensors = catalog.all_boards()
        boards = []
        for name, entry in self.entries.items():
            board = resources.describe_board(entry)
            live = seen.get(name, {})
            board.update({key: live.get(key) for key in ("online", "usb", "ip", "via", "rssi", "uptime", "age", "mac", "ambiguous")})
            board["link"] = board.get("link") or live.get("expected_link") or "ethernet"
            board["available"] = bool(live.get("online") or live.get("usb"))
            board["address"] = entry.get("ip")
            board["sensors"] = sensors.get(board["board"], [])
            board["checkpoint"] = profile_checks.checkpoint_capacity(board["board"])
            boards.append(board)
        for name, live in seen.items():
            if name not in self.entries:
                boards.append({"name": name, "board": live.get("board"), "known": False, "unknown": True, "online": live.get("online"), "usb": False,
                               "available": bool(live.get("online")), "link": live.get("link", "ethernet"), "ip": live.get("ip"), "mac": live.get("mac"),
                               "sensors": [], "budgets": {}})
        try:
            self.planner.ensure()
        except control.PlannerError:
            pass
        with self.lab.lock:
            status_lines = list(self.lab.status_lines)[-40:]
            display = self.lab.display()
        active = self.deploys.active()
        return {"now": time.time(), "pc": {"hostname": socket.gethostname(), "interfaces": pc.get("interfaces", [])}, "boards": boards,
                "lab_files": [os.path.relpath(path, ROOT) for path in self.lab_files], "data": os.path.relpath(self.data, ROOT),
                "planner": {"path": self.planner.path, "error": self.planner.error}, "status_lines": status_lines, "display": display,
                "deploy": self.deploys.get(active, 12) if active else None,
                "limits": {"sources": catalog.MAX_SOURCES, "channels": catalog.MAX_CHANNELS, "model_inputs": profile_checks.MAX_MODEL_INPUTS,
                           "display_name": profile_checks.DISPLAY_NAME},
                "suggested_training": {f"{kind}/{input_kind}": values for (kind, input_kind), values in model_store.SUGGESTED_TRAINING.items()},
                "layer_types": list(model_store.LAYER_TYPES),
                "layer_defaults": {name: model_store.normal_layer({"type": name}, 0) for name in model_store.LAYER_TYPES},
                "defaults": profiles.empty_profile()}

    # --- Profiles and checks -------------------------------------------------------------------

    def resolve_model(self, profile: dict) -> tuple[dict | None, tuple[str, str] | None, str | None]:
        """The model of a profile: (meta, files, error). A shipped profile names it by its path; it is taken into the store."""
        try:
            meta = self.models.resolve(profile["model"])
        except ProfileError as error:
            return None, None, str(error)
        if meta is None:
            return None, None, None
        profile["model"] = {"id": meta["id"], "name": meta["name"], **({"definition": meta["definition"]} if meta.get("definition") else {})}
        return meta, self.models.files(meta["id"]), None

    def check(self, document: dict) -> dict:
        profile = profiles.validate(document)
        self.refresh_lab()
        available, _ = self.availability()
        meta, files, model_error = self.resolve_model(profile)
        description = meta["description"] if meta else None
        plan, plan_error = None, None
        probe = profile_checks.control_checks.Findings()
        if description is not None and files and profile_checks.structure(profile, description, self.entries, probe):
            try:
                plan = self.planner.run("plan", files[0], files[1], *profile_checks.planner_options(profile, description))
            except control.PlannerError as error:
                plan_error = str(error)
        result = profile_checks.evaluate(profile, description, plan, self.entries, available, plan_error, model_error)
        result["profile"] = profile
        result["model"] = self.with_layers(meta) | {"related": self.collected_models(meta["id"])} if meta else None
        result["connected"] = self.connected(profile, available)
        result["recorded"] = self.recorded(profile)
        if description is not None and files and not result["errors"]:
            labels = os.path.join(self.data, "builds", "labels", "<names of the classes>.txt")
            result["builds"] = profile_checks.builds(profile, description, plan, self.entries, {"model": os.path.relpath(files[0], ROOT),
                                                                                                 "trainable": os.path.relpath(files[1], ROOT),
                                                                                                 "labels": os.path.relpath(labels, ROOT)},
                                                     self.lab_document(), with_sinks=True)
        return result

    def connected(self, profile: dict, available: dict[str, dict]) -> dict:
        """Which boards of a profile are connected now, and which of those that get a firmware cannot be flashed
        from this PC: {"missing": [board], "not_flashable": [board]}. A board is connected when it announces
        itself in the network or is on a USB port; it is flashed over USB (a Raspberry Pi over the network)."""
        missing, not_flashable = [], []
        for board, held in profiles.board_jobs(profile).items():
            seen = available.get(board) or {}
            entry = self.entries.get(board) or {}
            if not seen.get("online") and not seen.get("usb"):
                missing.append(board)
            elif held != ["sink"] and not seen.get("usb") and not (entry.get("flash") == "pi" and seen.get("online")):
                not_flashable.append(board)
        return {"missing": missing, "not_flashable": not_flashable}

    def divide(self, document: dict) -> dict:
        profile = profiles.validate(document)
        meta, _files, error = self.resolve_model(profile)
        if meta is None:
            raise ProfileError(error or "the profile has no model to divide")
        ranges = profile_checks.even_division(meta["description"], len(profile["nodes"]))
        if len(ranges) != len(profile["nodes"]):
            raise ProfileError(f"the model can be cut into {len(ranges)} parts at most, the profile has {len(profile['nodes'])} nodes")
        for node, (first, last) in zip(profile["nodes"], ranges):
            node["first"], node["last"] = first, last
        return {"profile": profile}

    # --- Models --------------------------------------------------------------------------------------

    def model_input(self, document: Any) -> tuple[str, int, int, int]:
        """What a profile gives a model: (kind of input, samples of a window, channels of a window, classes)."""
        profile = profiles.validate(document)
        channels = profiles.stream_channels(profile)
        if not channels:
            raise ProfileError("choose the data sources and their channels first: they give the model its inputs" if channels == 0 else
                               "separate sources need the same number of channels before a model can be defined for them")
        return profile["input"]["kind"], profile["input"]["window"], channels, len(profile["classes"])

    def define_model(self, body: dict) -> dict:
        made = self.models.define(body.get("definition"), *self.model_input(body.get("profile")), str(body.get("name") or ""))
        made["model"] = self.with_layers(made["model"])
        return made

    def preview_model(self, body: dict) -> dict:
        """What a definition would give for the profile's sources, layer by layer; nothing is stored."""
        return model_store.preview(body.get("definition"), *self.model_input(body.get("profile")))

    def with_layers(self, meta: dict) -> dict:
        """A model's meta.json with its layers as a definition lists them (None: they cannot be read back)."""
        kinds = [{"type": layer.get("kind")} for layer in (meta.get("description") or {}).get("layers") or []]
        return meta | {"editable_layers": model_store.editable_layers(meta), "layer_family": model_store.family_of(kinds)}

    def add_model(self, body: dict) -> dict:
        try:
            model = base64.b64decode(body["model"], validate=True)
            trainable = base64.b64decode(body["trainable"], validate=True)
        except (KeyError, ValueError, TypeError) as error:
            raise ProfileError("a model is given as {\"name\", \"model\", \"trainable\"} with both files in base64") from error
        return self.models.add(str(body.get("name") or ""), model, trainable, {"kind": "uploaded"})

    def repo_models(self) -> list[dict]:
        found = []
        for top in REPO_MODEL_DIRECTORIES:
            for directory, _subdirectories, files in os.walk(os.path.join(ROOT, top)):
                if "model.hex" in files and "model_trainable.hex" in files:
                    relative = os.path.relpath(directory, ROOT)
                    found.append({"path": relative, "model_bytes": os.path.getsize(os.path.join(directory, "model.hex")),
                                  "trainable_bytes": os.path.getsize(os.path.join(directory, "model_trainable.hex"))})
        return sorted(found, key=lambda entry: entry["path"])

    def model_file(self, identifier: str, name: str) -> bytes:
        if name not in ("model.hex", "model_trainable.hex"):
            raise ProfileError("a model has the files model.hex and model_trainable.hex")
        with open(self.models.files(identifier)[0 if name == "model.hex" else 1], "rb") as handle:
            return handle.read()

    # --- Deploy -----------------------------------------------------------------------------------------

    def start_deploy(self, body: dict) -> dict:
        """Starts a run of deploy.py for a profile: the one the page shows (it is saved first, since the run takes
        a file: in its own file, or under a new name when it has none), or a saved one by its file name."""
        file = body.get("file")
        given = body.get("profile")
        if given is None:
            profile = self.profiles.load(file)
        else:
            profile = profiles.validate(given)
        check = self.check(profile)
        errors = [finding["message"] for finding in check["findings"] if finding["level"] == "error"]
        if errors:
            raise ProfileError("the profile has errors: " + " | ".join(errors))
        build_only = bool(body.get("build_only"))
        if not build_only and body.get("confirm") is not True:
            raise ProfileError("flashing the boards needs a confirmation (\"confirm\": true)")
        if not build_only:
            wanted = {name for name in body.get("only") or [] if isinstance(name, str)}
            sinks = {sink["board"] for sink in profile["sinks"]} if not body.get("sinks") else set()
            absent = [board for board in check["connected"]["missing"] + check["connected"]["not_flashable"]
                      if board not in sinks and (not wanted or board in wanted)]
            if absent:
                raise ProfileError(f"{', '.join(absent)}: not connected to this PC now, so it cannot be flashed. Connect it (USB or debug probe), "
                                   "or take it out of the profile; Build only needs no board.")
        if given is not None:
            kept = self.profiles.keep(check["profile"], file if isinstance(file, str) and file else None)
            file, profile = kept["file"], kept["profile"]
        options = {"build_only": build_only, "sinks": bool(body.get("sinks")), "keep_weights": bool(body.get("keep_weights")),
                   "only": [name for name in body.get("only") or [] if isinstance(name, str)], "model": body.get("model"), "lab": self.lab_files[0]}
        if options["model"]:
            other = self.models.meta(options["model"])
            if other["description"]["model_bytes"] != check["model"]["description"]["model_bytes"] or other["id"].split("-")[0] != check["model"]["id"].split("-")[0]:
                raise ProfileError("these weights belong to another model than the profile's (the model image differs)")
        return {"id": self.deploys.start(self.profiles.path(file), profile, options), "file": file, "profile": profile}

    # --- A teaching session, and the nodes while it runs -------------------------------------------------

    def addresses(self, profile: dict) -> dict[str, str | None]:
        """board -> where it answers: its fixed address when the profile gives it one, else where it announces itself."""
        self.refresh_lab()
        self.found = None  # somebody wants to talk to the boards now: looked for afresh
        available, _ = self.availability()
        fixed = profile_checks.addresses(profile, self.entries)
        cluster = len(profile["nodes"]) > 1 or bool(profiles.remote_sources(profile))
        found: dict[str, str | None] = {}
        for index, node in enumerate(profile["nodes"]):
            seen = available.get(node["board"], {})
            found[node["board"]] = fixed.get(node["board"]) if cluster else (seen.get("ip") if seen.get("online") else None)
        for source in profiles.remote_sources(profile):
            seen = available.get(source["board"], {})
            found[source["board"]] = seen.get("ip") if seen.get("online") else None
        return found

    def channel_names(self, profile: dict) -> dict[str, list[dict]]:
        """The channels of every source of a profile with their units, under the name the head lists the source
        with (`info`: sources=): its own sensors are "local", another board the name it sends its samples under."""
        names = {}
        for source in profile["sources"]:
            units = {channel["name"]: channel["unit"] for sensor in catalog.board_sensors(source["kind"]) for channel in sensor["channels"]}
            names["local" if profiles.is_local(profile, source) else profiles.source_name(source)] = [
                {"name": name, "unit": units.get(name, "")} for name in source["channels"]]
        return names

    def book(self, profile: dict) -> recordings.Recordings | None:
        """The book of what the nodes of a profile were taught: one per head and model."""
        head, model = profiles.head(profile), (profile.get("model") or {}).get("id")
        return recordings.Recordings(self.data, head, model) if head and model else None

    def recorded(self, profile: dict) -> dict | None:
        book = self.book(profile)
        return book.summary() if book is not None else None

    def clear_recorded(self, document: dict) -> dict:
        """Empties the book of a profile by hand (the weights on the nodes stay as they are)."""
        profile = profiles.validate(document)
        self.resolve_model(profile)
        book = self.book(profile)
        if book is None:
            raise ProfileError("the profile has no head or no model: there is no book of it")
        gone = book.forget("emptied on the page")
        with self.session_lock:
            session = self.session
        if session is not None and session.book is not None and session.book.path == book.path:
            with session.lock:
                session.measurements.clear()
        return {"cleared": gone, "recorded": book.summary()}

    def open_session(self, document: dict) -> dict:
        profile = profiles.validate(document)
        self.resolve_model(profile)
        head = profiles.head(profile)
        if head is None:
            raise ProfileError("the profile has no processing node")
        address = self.addresses(profile).get(head)
        if not address:
            raise ProfileError(f"{head} is not in the network: deploy the profile, or wait until the board announces itself")
        with self.session_lock:
            if self.session is not None and self.session.address == address and self.session_profile == profile:
                return {"address": address}
            if self.session is not None:
                self.session.close()
            self.session = link.Session(address, profile["classes"], status=self.status, book=self.book(profile),
                                        channels=self.channel_names(profile), head=head)
            self.session_profile = profile
            self.node_infos = {}
        return {"address": address}

    def close_session(self) -> dict:
        with self.session_lock:
            if self.session is not None:
                self.session.close()
            self.session, self.session_profile = None, None
        return {"closed": True}

    def poll_nodes(self) -> None:
        """While a session is open: what the workers and the sources of its profile say about themselves."""
        while True:
            time.sleep(3.0)
            with self.session_lock:
                profile = self.session_profile
            if profile is None:
                continue
            try:
                addresses = self.addresses(profile)
            except Exception:  # noqa: BLE001  (a lab file being edited)
                continue
            infos = {}
            for board in [node["board"] for node in profile["nodes"][1:]] + [source["board"] for source in profiles.remote_sources(profile)]:
                address = addresses.get(board)
                if not address:
                    infos[board] = {"error": "not in the network"}
                    continue
                try:
                    with link.Link(address, wait=0.6, tries=2) as node:
                        infos[board] = {key: value for key, value in node.info().items() if key != "raw"} | {"address": address}
                except link.LinkError as error:
                    infos[board] = {"error": str(error), "address": address}
            self.node_infos = infos

    def live(self) -> dict:
        with self.session_lock:
            session, profile = self.session, self.session_profile
        with self.lab.lock:
            status_lines = list(self.lab.status_lines)[-30:]
            display = self.lab.display()
        if session is None or profile is None:
            return {"open": False, "status_lines": status_lines, "display": display}
        state = session.state()
        expected = {}
        if state.get("info"):
            info = state["info"]
            nodes = profile["nodes"]
            model = (profile.get("model") or {}).get("id", "")
            problems = []
            if info.get("role") == "source":
                problems.append("the board runs the sensor application as a source, not the model")
            elif (info.get("nodes"), info.get("first"), info.get("last")) != (len(nodes), nodes[0]["first"], nodes[0]["last"]):
                problems.append(f"the board runs layers {info.get('first')} to {info.get('last')} of {info.get('nodes')} node(s); the profile gives it "
                                f"{nodes[0]['first']} to {nodes[0]['last']} of {len(nodes)}")
            if model and info.get("model") and info["model"] != model.split("-")[0]:
                problems.append("the board runs another model than the profile's")
            if info.get("classes") not in (None, len(profile["classes"])):
                problems.append(f"the board knows {info.get('classes')} classes, the profile {len(profile['classes'])}")
            expected = {"problems": problems}
        return {"open": True, "profile": profile["name"], "classes": profile["classes"], "session": state, "nodes": self.node_infos,
                "status_lines": status_lines, "display": display, "matches": expected, "recorded": session.recorded()}

    def session_steps(self, body: dict) -> dict:
        with self.session_lock:
            session, profile = self.session, self.session_profile
        if session is None or profile is None:
            raise ProfileError("no session is open")
        # The times as the page has them now: they may have been changed since the session was opened.
        timing = dict(profile["session"])
        given = body.get("session") if isinstance(body.get("session"), dict) else {}
        for key, highest in (("teach_seconds", 600), ("check_seconds", 600), ("countdown_seconds", 30)):
            value = given.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool) and 0 <= value <= highest:
                timing[key] = max(value, 1) if key != "countdown_seconds" else value
        if body.get("stop"):
            session.stop_steps()
            return {"stopped": True}
        if body.get("guided"):
            steps = link.guided_steps(profile["classes"], timing["teach_seconds"], timing["check_seconds"], timing["countdown_seconds"],
                                      save=bool(body.get("save", True)))
        else:
            steps = []
            for step in body.get("steps") or []:
                kind = step.get("kind")
                if kind not in ("teach", "check", "save", "forget", "countdown"):
                    raise ProfileError(f"a step is teach, check, save, forget or countdown, not {kind!r}")
                entry = {"kind": kind, "seconds": float(step.get("seconds", timing["teach_seconds"] if kind == "teach" else timing["check_seconds"] if kind == "check" else 0))}
                if kind in ("teach", "check", "countdown"):
                    k = step.get("class")
                    if not isinstance(k, int) or not 0 <= k < len(profile["classes"]):
                        raise ProfileError("a step that teaches or checks needs a class of the profile")
                    entry["class"] = k
                    if kind != "countdown" and timing["countdown_seconds"] > 0 and step.get("countdown", True):
                        steps.append({"kind": "countdown", "class": k, "seconds": timing["countdown_seconds"]})
                if step.get("stream"):
                    entry["stream"] = str(step["stream"])
                steps.append(entry)
        session.queue(steps)
        return {"queued": len(steps)}

    # --- Weights -----------------------------------------------------------------------------------------

    def collect_weights(self, document: dict) -> dict:
        """Reads the weights and biases from the nodes of a profile and keeps them as a model of the store."""
        profile = profiles.validate(document)
        meta, files, error = self.resolve_model(profile)
        if meta is None or files is None:
            raise ProfileError(error or "the profile has no model")
        addresses = self.addresses(profile)
        nodes = []
        for node in profile["nodes"]:
            address = addresses.get(node["board"])
            if not address:
                raise ProfileError(f"{node['board']} is not in the network: its weights cannot be read")
            nodes.append({"board": node["board"], "address": address, "first": node["first"], "last": node["last"]})
        with self.session_lock:
            session = self.session
        if session is not None:
            session.stop_steps()
            session.request("label off")
        with open(files[1], "rb") as handle:
            factory = handle.read()
        with open(files[0], "rb") as handle:
            model = handle.read()
        try:
            collected = link.collect_weights(nodes, model_store.layer_blocks(meta["description"]), factory)
        except link.LinkError as error:
            raise ProfileError(str(error)) from error
        image = collected["image"]
        origin = {"kind": "collected", "profile": profile["name"], "collected": profiles.now_iso(),
                  "nodes": [{key: node[key] for key in ("board", "address", "first", "last", "bytes", "crc", "generation", "persistent")}
                            for node in collected["nodes"]]}
        name = f"{meta['name']}, trained ({time.strftime('%Y-%m-%d %H:%M')})"
        stored = self.models.add(name, model, image, origin, meta.get("definition"), parent=meta["id"])
        kinds = {layer["index"]: layer["kind"] for layer in meta["description"]["layers"]}
        blocks = []
        seen_layers: set[int] = set()
        for node in collected["nodes"]:
            for block in node["blocks"]:
                part = "bias" if block["layer"] in seen_layers else "weights"
                seen_layers.add(block["layer"])
                data = image[block["offset"]: block["offset"] + block["bytes"]]
                before = factory[block["offset"]: block["offset"] + block["bytes"]]
                blocks.append({"board": node["board"], "layer": block["layer"], "kind": kinds.get(block["layer"], "?"), "part": part,
                               "offset": block["offset"], "bytes": block["bytes"], "changed": sum(1 for a, b in zip(data, before) if a != b),
                               **float_summary(data)})
        return {"model": stored, "same_as_flashed": stored["id"] == meta["id"], "nodes": origin["nodes"], "blocks": blocks,
                "persistent": all(node["persistent"] for node in origin["nodes"])}

    def collected_models(self, identifier: str) -> list[dict]:
        """The models of the store with the same model image: the one that was defined or loaded, and what was collected after trainings."""
        image = identifier.split("-")[0]
        return [{key: meta.get(key) for key in ("id", "name", "added", "origin", "parent")} for meta in self.models.list() if meta["id"].split("-")[0] == image]


class Handler(BaseHTTPRequestHandler):
    dashboard: Dashboard
    protocol_version = "HTTP/1.1"
    # An answer is its headers and its body. Written one after the other onto a connection that is kept, the
    # second write waits until the browser has acknowledged the first (Nagle's algorithm), and the browser
    # waits with that for more to come (delayed acknowledgement): every answer then takes 40 ms longer than
    # the work behind it. So nothing waits here, and the two parts leave together.
    disable_nagle_algorithm = True
    wbufsize = 256 * 1024

    def log_message(self, *_args) -> None:  # one request per second from the page
        pass

    def reply(self, code: int, body: bytes, content_type: str = "application/json", name: str | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if name:
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.end_headers()
        self.wfile.write(body)

    def json(self, code: int, value) -> None:
        self.reply(code, json.dumps(value, ensure_ascii=False).encode("utf-8"))

    def take_body(self) -> None:
        """Takes the body of the request off the connection, whether the request is going to look at it or not:
        the connection is kept for the next request (HTTP/1.1), and a body left on it would be read as the start
        of that request. A body that is too large is not read; the connection then ends with the answer."""
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY:
            self.raw_body = None
            self.close_connection = True
        else:
            self.raw_body = self.rfile.read(length) if length else b""

    def body(self) -> dict:
        raw = getattr(self, "raw_body", b"")
        if raw is None:
            raise ProfileError("request too large")
        if not raw:
            return {}
        try:
            value = json.loads(raw)
        except ValueError as error:
            raise ProfileError(f"the request body is not JSON: {error}") from error
        if not isinstance(value, dict):
            raise ProfileError("the request body must be a JSON object")
        return value

    def handle_api(self, method: str) -> None:
        board = self.dashboard
        url = urlparse(self.path)
        query = parse_qs(url.query)
        parts = [unquote(part) for part in url.path.split("/") if part][1:]
        try:
            if method == "GET" and parts == ["state"]:
                return self.json(200, board.state())
            if method == "POST" and parts == ["check"]:
                return self.json(200, board.check(self.body().get("profile")))
            if method == "POST" and parts == ["divide"]:
                return self.json(200, board.divide(self.body().get("profile")))
            if parts[:1] == ["profiles"]:
                if method == "GET" and len(parts) == 1:
                    return self.json(200, board.profiles.list())
                if method == "GET" and len(parts) == 2:
                    profile = board.profiles.load(parts[1], example=query.get("example") == ["1"])
                    board.resolve_model(profile)
                    return self.json(200, {"file": parts[1], "profile": profile})
                if method == "POST" and len(parts) == 1:
                    body = self.body()
                    return self.json(200, board.profiles.save(body.get("profile"), body.get("file"), bool(body.get("overwrite", True))))
                if method == "DELETE" and len(parts) == 2:
                    return self.json(200, {"moved_to": os.path.relpath(board.profiles.delete(parts[1]), ROOT)})
            if parts[:1] == ["models"]:
                if method == "GET" and len(parts) == 1:
                    return self.json(200, [{key: meta.get(key) for key in ("id", "name", "added", "origin", "parent", "definition")}
                                           | {"inputs": meta["description"]["inputs"], "outputs": meta["description"]["outputs"],
                                              "layers": len(meta["description"]["layers"]), "trainable_bytes": meta["description"]["trainable_bytes"]}
                                           for meta in board.models.list()])
                if method == "GET" and len(parts) == 2:
                    return self.json(200, board.with_layers(board.models.meta(parts[1])) | {"related": board.collected_models(parts[1])})
                if method == "GET" and len(parts) == 3:
                    return self.reply(200, board.model_file(parts[1], parts[2]), "application/octet-stream", parts[2])
                if method == "POST" and len(parts) == 1:
                    return self.json(200, board.with_layers(board.add_model(self.body())))
                if method == "POST" and parts[1:] == ["define"]:
                    return self.json(200, board.define_model(self.body()))
                if method == "POST" and parts[1:] == ["preview"]:
                    return self.json(200, board.preview_model(self.body()))
                if method == "POST" and parts[1:] == ["import"]:
                    return self.json(200, board.with_layers(board.models.import_directory(str(self.body().get("path", "")))))
            if method == "GET" and parts == ["repo-models"]:
                return self.json(200, board.repo_models())
            if parts[:1] == ["deploys"]:
                if method == "GET" and len(parts) == 1:
                    return self.json(200, board.deploys.list())
                if method == "POST" and len(parts) == 1:
                    return self.json(200, board.start_deploy(self.body()))
                if method == "GET" and len(parts) == 2:
                    return self.json(200, board.deploys.get(parts[1]))
                if method == "POST" and len(parts) == 3 and parts[2] == "stop":
                    return self.json(200, board.deploys.stop(parts[1]))
            if parts[:1] == ["live"]:
                if method == "GET" and len(parts) == 1:
                    return self.json(200, board.live())
                if method == "POST" and parts[1:] == ["open"]:
                    return self.json(200, board.open_session(self.body().get("profile")))
                if method == "POST" and parts[1:] == ["close"]:
                    return self.json(200, board.close_session())
                if method == "POST" and parts[1:] == ["steps"]:
                    return self.json(200, board.session_steps(self.body()))
            if method == "POST" and parts == ["weights", "collect"]:
                return self.json(200, board.collect_weights(self.body().get("profile")))
            if method == "POST" and parts == ["recorded", "clear"]:
                return self.json(200, board.clear_recorded(self.body().get("profile")))
            self.json(404, {"error": f"no such request: {method} {url.path}"})
        except (ProfileError, control.PlannerError) as error:
            self.json(400, {"error": str(error)})
        except Exception as error:  # noqa: BLE001  (the page shows it instead of a dropped connection)
            self.json(500, {"error": f"{type(error).__name__}: {error}"})

    def do_GET(self) -> None:  # noqa: N802  (http.server's name)
        self.take_body()
        path = urlparse(self.path).path
        if path.startswith("/api/"):
            return self.handle_api("GET")
        name = "index.html" if path in ("/", "") else path.lstrip("/")
        full = os.path.normpath(os.path.join(STATIC, name))
        if name == "control.css":  # the look of the control dashboard: its stylesheet, not a copy of it
            full = CONTROL_STYLE
        elif not full.startswith(STATIC + os.sep) or not os.path.isfile(full):
            return self.reply(404, b"not found", "text/plain")
        with open(full, "rb") as handle:
            self.reply(200, handle.read(), CONTENT_TYPES.get(os.path.splitext(full)[1], "application/octet-stream"))

    def do_POST(self) -> None:  # noqa: N802
        self.take_body()
        self.handle_api("POST")

    def do_DELETE(self) -> None:  # noqa: N802
        self.take_body()
        self.handle_api("DELETE")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8092, help="HTTP port (default 8092; the showcase dashboard has 8090, the control dashboard 8091)")
    parser.add_argument("--bind", default="127.0.0.1", help="address to serve on (default 127.0.0.1; 0.0.0.0 serves the network too)")
    parser.add_argument("--data", default=os.path.join(ROOT, "build", "demo_dashboard"), help="folder of the saved profiles, the models and the builds")
    parser.add_argument("--lab", action="append", help="lab file with the boards (default examples/train_compare/lab_mixed.json)")
    parser.add_argument("--host-build", default=os.path.join(ROOT, "build", "host-release"), help="host build whose runtime library the planner uses")
    parser.add_argument("--no-listen", action="store_true", help="do not listen for the announcements and status lines of the boards")
    args = parser.parse_args()
    dashboard = Dashboard(args)
    if not args.no_listen:
        dashboard.listen()
    Handler.dashboard = dashboard
    server = ThreadingHTTPServer((args.bind, args.port), Handler)
    print(f"Edgeist demo dashboard: http://{args.bind}:{args.port}/ (profiles and models in {os.path.relpath(dashboard.data, ROOT)})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    dashboard.close_session()
    return 0


if __name__ == "__main__":
    sys.exit(main())
