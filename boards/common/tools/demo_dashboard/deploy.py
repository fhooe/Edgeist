#!/usr/bin/env python3
"""Builds the firmware of every board of a profile, flashes the boards and waits until they run it.

    python3 boards/common/tools/demo_dashboard/deploy.py --profile examples/gestures/profiles/s1_c6.json --build-only
    python3 boards/common/tools/demo_dashboard/deploy.py --profile build/demo_dashboard/profiles/<file>.json

The dashboard starts this program for *Build only* and *Build and flash*; it also runs by hand.
What it does, with the functions of examples/train_compare/cluster_test.py for building and
flashing (imported, not changed):

1. **Profile and model.** The profile is checked as the page checks it (profile_checks.py); an
   error stops the run. The memory of every node's layers is planned with edgeist-plan-model,
   and its arena is sized from that plan (plus 15 % and 2 KiB, as cluster_test.py sizes it).
2. **Builds**, one build directory per board and job (``<data>/builds/<board>-node``,
   ``-source``, ``-sink``): a processing node gets the sensor application with the model, its
   layers and the addresses of the other nodes; a source the sensor application as a source,
   with the head's address; a sink (only with --sinks) its default firmware. *Build only* ends
   here: no board is touched.
3. **Boards.** The addresses of the nodes are checked (nobody else may answer on them), the
   boards are flashed (the head first, then the workers, then the sources) and asked with `info`
   until each of them runs what the profile gives it. Unless --keep-weights is given, the head
   then takes the factory weights of the flashed firmware on every node (`forget`) and saves
   them as a new checkpoint (`save`), so that a checkpoint of an earlier training of the same
   model is not what the nodes start with.

The run's folder, ``<data>/deploys/<time>-<profile>/``: state.json (what the page shows: phase,
every board with its status), deploy.log, profile.json, the logs of every configure, build and
flash.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import sys
import time
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import link  # noqa: E402
import models as model_store  # noqa: E402
import profile_checks  # noqa: E402
import recordings  # noqa: E402
import profiles  # noqa: E402
from profile_checks import cluster_test as ct  # noqa: E402
from profiles import ROOT  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(HERE), "control_dashboard"))
import control_dashboard as control  # noqa: E402  (the planner; importing it starts nothing)
import run_test  # noqa: E402  (busy_processes)

sys.path.insert(0, os.path.dirname(HERE))
import lab_file  # noqa: E402  (a lab file with what only this lab knows laid over it)
import net_addresses  # noqa: E402

DEFAULT_LAB = os.path.join(ROOT, "examples", "train_compare", "lab_mixed.json")
DEFAULT_DATA = os.path.join(ROOT, "build", "demo_dashboard")
ANNOUNCE_PORT = 7007
FINAL = ("done", "built", "failed", "stopped")
#: Findings that say where a board is now: a build does not need the board, and flashing says itself what is missing.
PRESENCE = ("not_available", "not_on_usb", "networks")


class Stopped(BaseException):
    """SIGTERM or SIGINT: the run ends, the state says "stopped"."""


def on_signal(_signum, _frame) -> None:
    raise Stopped()


class State:
    """state.json of the run: what the page shows. Written whole after every change."""

    def __init__(self, path: str, initial: dict) -> None:
        self.path = path
        self.data = initial

    def update(self, **values) -> None:
        self.data.update(values)
        self.data["updated"] = time.time()
        profiles.write_atomically(self.path, (json.dumps(self.data, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))

    def board(self, name: str, **values) -> None:
        for entry in self.data["boards"]:
            if entry["board"] == name:
                entry.update(values)
        self.update()

    def phase(self, phase: str, message: str) -> None:
        ct.log(f"[{phase}] {message}")
        self.update(phase=phase, message=message)


def load_lab(path: str) -> tuple[dict, dict[str, dict]]:
    lab = lab_file.load(path)  # with the probe serials and addresses of this lab (lab.local.json)
    return lab, {entry["name"]: entry for entry in lab.get("boards", []) if entry.get("name")}


def labels_file(data: str, classes: list[str]) -> str:
    """The names of the classes as the firmware embeds them, one per line; the file is named by its content,
    so that a build is configured again only when the names change."""
    text = "".join(name + "\n" for name in classes).encode("utf-8")
    path = os.path.join(data, "builds", "labels", f"{zlib.crc32(text) & 0xFFFFFFFF:08x}.txt")
    if not os.path.exists(path):
        profiles.write_atomically(path, text)
    return path


def prepare(profile: dict, data: str, lab_path: str, host_build: str) -> dict:
    """The profile with its model, its plan, its checks and its builds: everything a run needs, nothing touched."""
    lab, entries = load_lab(lab_path)
    planner = control.Planner(host_build, os.path.join(ROOT, "build", "control_dashboard", "bin"))
    store = model_store.Models(data, lambda model, trainable: planner.run("describe", model, trainable))
    meta = store.resolve(profile["model"])
    description = meta["description"] if meta else None
    files = store.files(meta["id"]) if meta else None
    plan, plan_error = None, None
    probe = profile_checks.control_checks.Findings()
    if description is not None and files and profile_checks.structure(profile, description, entries, probe):
        try:
            plan = planner.run("plan", files[0], files[1], *profile_checks.planner_options(profile, description))
        except control.PlannerError as error:
            plan_error = str(error)
    check = profile_checks.evaluate(profile, description, plan, entries, {}, plan_error)
    return {"lab": lab, "entries": entries, "store": store, "meta": meta, "description": description, "files": files, "plan": plan, "check": check}


def build(board: dict, directory: str, settings: dict[str, str], output: str) -> tuple[str, str]:
    """Configures and builds one firmware; returns (firmware, output of the build)."""
    name = ct.board_dir(board)
    defines = [f"-D{key}={value}" for key, value in settings.items()]
    if board["flash"] in ct.ESP_METHODS:
        _, text = ct.run([ct.esp_tool(board), *defines, "build"], env={"EDGEIST_ESP_BUILD_DIR": directory}, timeout=3600, output=output + ".build.txt")
        return os.path.join(directory, f"edgeist-{name}.elf"), text
    command = ["cmake", "--preset", f"{name}-release", "-B", directory, *defines]
    target: list[str] = []
    if board["flash"] == "pi":
        command += ["-DEDGEIST_BUILD_TESTS=OFF", "-DEDGEIST_BUILD_EXAMPLES=OFF"]
        target = ["--target", ct.PI_PROGRAM]
    ct.run(command, timeout=600, output=output + ".configure.txt")
    _, text = ct.run(["cmake", "--build", directory, *target], timeout=3600, output=output + ".build.txt")
    return os.path.join(directory, "boards", name, ct.PI_PROGRAM if board["flash"] == "pi" else f"edgeist-{name}.elf"), text


def announcements(seconds: float, port: int = ANNOUNCE_PORT) -> list[dict]:
    """The boards that announce themselves within `seconds`: [{board, ip, mac, ...}], the newest of every MAC."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if hasattr(socket, "SO_REUSEPORT"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    found: dict[str, dict] = {}
    try:
        sock.bind(("", port))
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            sock.settimeout(max(0.05, end - time.monotonic()))
            try:
                data, sender = sock.recvfrom(1024)
            except OSError:
                continue
            text = data.decode("ascii", "replace").strip()
            if not text.startswith("edgeist "):
                continue
            info = dict(part.split("=", 1) for part in text.split()[1:] if "=" in part)
            info.setdefault("ip", sender[0])
            found[info.get("mac") or f"{info.get('board')}@{info['ip']}"] = info
    finally:
        sock.close()
    return list(found.values())


def announced_address(board: dict, seen: list[dict]) -> str | None:
    """Where a board with a DHCP address is: the announcement with its MAC (the lab entry's "mac"), else the
    only announcement of its kind."""
    wanted = control.mac_number(board.get("mac"))
    name = net_addresses.ANNOUNCED_NAMES.get(ct.board_dir(board), ct.board_dir(board).upper())
    same_kind = [info for info in seen if info.get("board") == name]
    if wanted is not None:
        for info in same_kind:
            if control.same_board_mac(board, info.get("mac")):
                return info["ip"]
        return None
    return same_kind[0]["ip"] if len(same_kind) == 1 else None


def expected_info(entry: dict, model_id: str) -> dict:
    """What `info` of a board must say once it runs its build of the profile."""
    if entry["job"] == "source":
        return {"role": "source", "name": entry["settings"]["EDGEIST_BOARD_SENSOR_NAME"]}
    return {"role": entry["job"], "node": entry["node"], "model": model_id.split("-")[0]}


def matches(info: dict, expected: dict) -> bool:
    return all(str(info.get(key)) == str(value) for key, value in expected.items())


def wait_for_boards(state: State, builds: list[dict], entries: dict[str, dict], model_id: str, seconds: float) -> dict[str, str]:
    """Asks every board with `info` until it runs what the profile gives it; returns board -> address."""
    waiting = {entry["board"]: entry for entry in builds if entry["job"] != "sink"}
    addresses: dict[str, str] = {}
    end = time.monotonic() + seconds
    seen: list[dict] = []
    while waiting and time.monotonic() < end:
        if any(entry["address"] == "dhcp" for entry in waiting.values()):
            seen = announcements(6.0)
        else:
            time.sleep(2.0)
        for name, entry in list(waiting.items()):
            address = entry["address"] if entry["address"] != "dhcp" else announced_address(entries[name], seen)
            if not address:
                continue
            try:
                with link.Link(address, wait=0.8, tries=2) as board:
                    info = board.info()
            except link.LinkError:
                continue
            if not matches(info, expected_info(entry, model_id)):
                state.board(name, status="other firmware", note=f"answers as {info.get('role')} at {address}; waiting for the new firmware")
                continue
            if entry["job"] == "head" and info.get("cluster") != "up":
                state.board(name, status="connecting", address=address, note="waiting for the session with the workers")
                continue
            addresses[name] = address
            state.board(name, status="running", address=address, note="", generation=info.get("generation"), persistent=info.get("persistent"),
                        capacity=info.get("capacity"))
            del waiting[name]
    if waiting:
        raise ct.TestError("not running the profile after " + f"{seconds:g} s: " + ", ".join(sorted(waiting))
                           + " (boards/common/tools/net_discover.py lists who is in the network; a WLAN board joins the WLAN its firmware was built for)")
    return addresses


def empty_the_book(data: str, head: str, meta: dict) -> int:
    """After the nodes started from the factory weights of their firmware: what they were taught before is not
    in their weights any more, so the book of it (recordings.py) starts anew. Not when the firmware's own
    weights are weights that were collected after a training: they hold what the book says. Returns how many
    measurements went."""
    if (meta.get("origin") or {}).get("kind") == "collected":
        return 0
    return recordings.clear(data, head, meta["id"], "the nodes were flashed and started from the factory weights of their firmware")


def start_from_factory(state: State, address: str, persistent: bool) -> None:
    """The weights of the flashed firmware on every node, and as the newest checkpoint where the nodes can keep one."""
    with link.Link(address, wait=8.0, tries=1) as head:
        answer = head.command("forget", expect=("ok", "error"))
        ct.log(f"forget: {answer}")
        if not answer.startswith("ok"):
            raise ct.TestError(f"the head answered \"{answer}\" to `forget`")
        if persistent:
            answer = head.command("save", expect=("ok", "error"))
            ct.log(f"save: {answer}")
            if not answer.startswith("ok"):
                raise ct.TestError(f"the head answered \"{answer}\" to `save`")
            match = re.search(r"generation (\d+)", answer)
            state.update(generation=int(match.group(1)) if match else None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", required=True, help="a profile: a file saved by the dashboard, or one of examples/gestures/profiles")
    parser.add_argument("--data", default=DEFAULT_DATA, help="folder of the dashboard's files (default build/demo_dashboard)")
    parser.add_argument("--lab", default=None, help="lab file with the boards (default: the profile's, else examples/train_compare/lab_mixed.json)")
    parser.add_argument("--host-build", default=os.path.join(ROOT, "build", "host-release"), help="host build for the planner (default build/host-release)")
    parser.add_argument("--build-only", action="store_true", help="build, touch no board")
    parser.add_argument("--only", default="", help="build and flash these boards only (lab names, separated by ',')")
    parser.add_argument("--sinks", action="store_true", help="also give the data sinks their default firmware")
    parser.add_argument("--keep-weights", action="store_true", help="leave the weights the nodes hold (a checkpoint of an earlier training of this model)")
    parser.add_argument("--model", default=None, help="flash this model of the store instead of the profile's (its weights; the same layers)")
    parser.add_argument("--wait", type=float, default=180.0, help="seconds to wait for the boards after flashing (default 180)")
    parser.add_argument("--no-address-check", action="store_true", help="do not check that nobody else answers on the nodes' addresses")
    parser.add_argument("--run-dir", default=None, help="folder of this run (default <data>/deploys/<time>-<profile>)")
    args = parser.parse_args()

    data = os.path.abspath(args.data)
    with open(args.profile, encoding="utf-8") as handle:
        profile = profiles.validate(json.load(handle))
    if args.model:
        profile["model"] = {"id": args.model}
    lab_path = os.path.abspath(args.lab or os.path.join(ROOT, profile.get("lab") or DEFAULT_LAB))
    run_dir = os.path.abspath(args.run_dir or os.path.join(data, "deploys", f"{time.strftime('%Y%m%d-%H%M%S')}-{profiles.slug(profile['name'])}"))
    os.makedirs(run_dir, exist_ok=True)
    state = State(os.path.join(run_dir, "state.json"), {"profile": profile["name"], "file": os.path.abspath(args.profile), "started": time.time(),
                                                         "pid": os.getpid(), "build_only": args.build_only, "lab": os.path.relpath(lab_path, ROOT),
                                                         "phase": "starting", "message": "", "boards": [], "result": None})
    profiles.write_atomically(os.path.join(run_dir, "profile.json"), (json.dumps(profile, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    ct.SEND_STATUS = False

    try:
        state.phase("checking", "the profile, its model and the memory of its nodes")
        ready = prepare(profile, data, lab_path, os.path.abspath(args.host_build))
        errors = [finding["message"] for finding in ready["check"]["findings"] if finding["level"] == "error"]
        if errors:
            raise ct.TestError("the profile has errors: " + " | ".join(errors))
        meta, entries, lab = ready["meta"], ready["entries"], ready["lab"]
        files = {"model": ready["files"][0], "trainable": ready["files"][1], "labels": labels_file(data, profile["classes"])}
        builds = profile_checks.builds(profile, ready["description"], ready["plan"], entries, files, lab, with_sinks=args.sinks)
        only = {name for name in args.only.split(",") if name}
        if only - {entry["board"] for entry in builds}:
            raise ct.TestError(f"--only names boards the profile does not build: {', '.join(sorted(only - {entry['board'] for entry in builds}))}")
        builds = [entry for entry in builds if not only or entry["board"] in only]
        state.update(model=meta["id"], persistent=ready["check"]["persistent"],
                     boards=[{"board": entry["board"], "kind": entry["kind"], "job": entry["job"], "node": entry["node"], "address": entry["address"],
                              "status": "waiting", "note": ""} for entry in builds])

        firmware: dict[str, str] = {}
        for entry in builds:
            board = entries[entry["board"]]
            directory = os.path.join(data, "builds", entry["directory"])
            state.phase("building", f"{entry['board']} ({entry['job']}) in {os.path.relpath(directory, ROOT)}")
            state.board(entry["board"], status="building")
            try:
                firmware[entry["board"]], text = build(board, directory, entry["settings"], os.path.join(run_dir, entry["directory"]))
            except ct.TestError as error:
                state.board(entry["board"], status="failed", note=f"does not build: see {entry['directory']}.build.txt")
                raise ct.TestError(f"{entry['board']} does not build ({error}); a firmware that does not fit its board fails here") from error
            state.board(entry["board"], status="built", firmware=os.path.relpath(firmware[entry["board"]], ROOT), memory=run_test.memory_use(text))
        if args.build_only:
            state.phase("built", f"{len(builds)} firmware(s) built; no board was touched")
            state.update(result={"built": len(builds)})
            return 0

        boards = [entries[entry["board"]] for entry in builds]
        busy = run_test.busy_processes(boards, list(entries.values()))
        if busy:
            raise ct.TestError("another program uses the boards: " + ", ".join(busy))
        planned = {entry["address"]: entry["kind"] for entry in builds if entry["address"] not in ("dhcp", "") and entry["job"] != "sink"}
        if planned and not args.no_address_check:
            state.phase("addresses", "checking that nobody else answers on the addresses of the nodes")
            problems, notes = net_addresses.check(planned)
            for note in notes:
                ct.log(note)
            if problems:
                raise ct.TestError("address conflict: " + "; ".join(problems) + f" (the addresses come from {os.path.relpath(lab_path, ROOT)})")

        # The head first: a head of an earlier profile that still ran would take the new workers into
        # its cluster (the addresses are the same). The new head waits for its workers.
        order = sorted(builds, key=lambda entry: {"head": 0, "alone": 0, "worker": 1, "source": 2, "sink": 3}[entry["job"]])
        for entry in order:
            board = entries[entry["board"]]
            state.phase("flashing", f"{entry['board']} ({entry['job']})")
            state.board(entry["board"], status="flashing")
            ct.quiesce(lab, board, run_dir)
            ct.flash(lab, board, firmware[entry["board"]], run_dir)
            state.board(entry["board"], status="flashed")

        state.phase("waiting", "until every board runs its part of the profile")
        addresses = wait_for_boards(state, builds, entries, meta["id"], args.wait)
        head = next((entry for entry in builds if entry["job"] in ("head", "alone")), None)
        if head is not None and not args.keep_weights and profile["training"]["mode"] != "inference":
            state.phase("weights", "the factory weights of this firmware on every node")
            start_from_factory(state, addresses[head["board"]], bool(ready["check"]["persistent"]))
            gone = empty_the_book(data, head["board"], meta)
            if gone:
                ct.log(f"book of the training: {gone} measurement(s) taken out, the nodes start from the factory weights")
        state.phase("done", f"{len(builds)} board(s) run the profile")
        state.update(result={"addresses": addresses})
        return 0
    except Stopped:
        state.phase("stopped", "stopped")
        return 2
    except (ct.TestError, profiles.ProfileError, control.PlannerError, link.LinkError, OSError, ValueError) as error:
        state.phase("failed", str(error))
        return 1


if __name__ == "__main__":
    sys.exit(main())
