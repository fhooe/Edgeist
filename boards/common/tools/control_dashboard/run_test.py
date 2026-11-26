#!/usr/bin/env python3
"""Runs a saved test of the control dashboard: with its boards, in its order, with its division of the layers.

    python3 boards/common/tools/control_dashboard/run_test.py --test build/control_dashboard/tests/<file>.json --build-only
    python3 boards/common/tools/control_dashboard/run_test.py --test <file> --lab examples/train_compare/lab_5boards.json

control_dashboard.py starts it for the page and shows its state; it can be run by hand as well.
It does what examples/train_compare/cluster_test.py does for one scenario, with the functions of
that script (imported, not changed), but the boards, their order and the split come from the
test instead of being chosen:

1. the case of the test's model (its data set, recipe and PC reference: a directory written by
   export_case.py) is copied into the run's folder, and the partition image of every node is
   written for the test's split (doc/file_format.md, section 3.3);
2. the device program runs on this PC, on one device and as an in-process cluster of these
   nodes, and both are compared with the PC reference; the cluster run measures the arena of
   every node;
3. the firmware of every node is built (EDGEIST_BOARD_APP=train_compare, the arena measured
   plus 15 % and 2 KiB, as cluster_test.py sizes it); a node that does not link stops the run;
   with --build-only the run ends here and no board is touched;
4. the coordinator's board gets its default firmware first, old nodes in RAM or on the Pi are
   stopped, the workers are flashed, then the coordinator while its console is captured; its log
   is compared with the PC reference;
5. every board that got a node gets its default firmware back (--keep: they keep their nodes),
   also when the run fails or is stopped (SIGTERM, SIGINT).

A test on one controller builds the train_compare firmware without peers (its arena: what the
case needs) and runs it the same way.

The run's folder (--run-dir) holds state.json (phase, nodes, results; control_dashboard.py reads
it), the copy of the case, the logs of the host runs, of every build and flash, the board's log
and result.json. The builds are kept in <data>/runs/builds/<board> and are built again
incrementally by the next run.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import zlib

sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import store  # noqa: E402
from resources import ROOT, nodes  # noqa: E402
from resources import cluster_test as ct  # noqa: E402

import lab_file  # noqa: E402  (boards/common/tools)

#: The case files a run needs; the PC reference is pc_numpy.npz (pc_int8.npz for an int8 case).
CASE_FILES = ("model.hex", "model_trainable.hex", "dataset.bin", "recipe.bin", "recipe.json", "manifest.json")


class Stopped(BaseException):
    """SIGTERM or SIGINT: the run ends, the boards get their default firmware back."""


def on_signal(signum, _frame) -> None:
    raise Stopped(signal.Signals(signum).name)


class State:
    """state.json of the run: what the page shows. Written whole after every change."""

    def __init__(self, path: str, initial: dict) -> None:
        self.path = path
        self.data = initial

    def update(self, **values) -> None:
        self.data.update(values)
        self.data["updated"] = time.time()
        store.write_atomically(self.path, (json.dumps(self.data, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))

    def node(self, index: int, **values) -> None:
        self.data["nodes"][index].update(values)
        self.update()

    def phase(self, phase: str, message: str) -> None:
        ct.log(f"[{phase}] {message}")
        self.update(phase=phase, message=message)


def find_case(model: str, trainable: str) -> str | None:
    """The case directory in build/ whose manifest names exactly these model files (by their CRC-32)."""
    with open(model, "rb") as handle:
        model_crc = f"{zlib.crc32(handle.read()):08x}"
    with open(trainable, "rb") as handle:
        trainable_crc = f"{zlib.crc32(handle.read()):08x}"
    for manifest in case_manifests():
        files = manifest[1].get("files", {})
        if files.get("model.hex", {}).get("crc32") == model_crc and files.get("model_trainable.hex", {}).get("crc32") == trainable_crc:
            return manifest[0]
    return None


def case_manifests() -> list[tuple[str, dict]]:
    """(case directory, manifest) of every complete train_compare case in build/, three levels deep at most."""
    found = []
    top = os.path.join(ROOT, "build")
    for pattern in ("*/case", "*/*/case", "*/*/*/case"):
        for case in sorted(glob.glob(os.path.join(top, pattern))):
            if os.sep + "runs" + os.sep in case or not all(os.path.exists(os.path.join(case, name)) for name in CASE_FILES):
                continue
            try:
                with open(os.path.join(case, "manifest.json"), encoding="utf-8") as handle:
                    manifest = json.load(handle)
            except (OSError, ValueError):
                continue
            if manifest.get("format") != "edgeist-train-compare-case":
                continue
            reference = "pc_int8.npz" if manifest.get("data_type") == "int8" else "pc_numpy.npz"
            if os.path.exists(os.path.join(case, reference)):
                found.append((case, manifest))
    return found


def recipe_training(case: str) -> dict:
    """The training of a case as the dashboard names it."""
    with open(os.path.join(case, "recipe.json"), encoding="utf-8") as handle:
        recipe = json.load(handle)
    return {"mode": recipe["mode"], "optimizer": recipe["optimizer"], "bptt_window": int(recipe.get("bptt_window", 0))}


def copy_case(case: str, out: str) -> str:
    """The case into the run's folder (without the partition images of an earlier division)."""
    if os.path.exists(out):
        shutil.rmtree(out)
    shutil.copytree(case, out, ignore=shutil.ignore_patterns(ct.nodes.NODES_DIRECTORY, "device.log"))
    return out


def lab_for(test: dict, lab_path: str, subnet: str | None, gateway: str | None) -> dict:
    """The lab file with the test's boards only, in node order (node 0 is the coordinator)."""
    lab = lab_file.load(lab_path)  # with the probe serials and addresses of this lab: the run's own lab file carries them
    entries = {entry.get("name"): entry for entry in lab.get("boards", [])}
    missing = [node["board"] for node in test["nodes"] if node["board"] not in entries]
    if missing:
        raise ct.TestError(f"{os.path.relpath(lab_path, ROOT)} has no board {', '.join(missing)}")
    lab["boards"] = [dict(entries[node["board"]]) for node in test["nodes"]]
    if subnet:
        ct.move_to_subnet(lab, subnet, gateway)
    elif gateway:
        lab["gateway"] = gateway
    return lab


MEMORY_LINE = re.compile(r"^\s*(\w+):\s+(\d+) (B|KB|MB)\s+(\d+) (B|KB|MB)\s+[0-9.]+%", re.MULTILINE)
UNITS = {"B": 1, "KB": 1024, "MB": 1024 * 1024}


def memory_use(build_output: str) -> dict:
    """The memory regions of a linked firmware as its build printed them: name -> (used, size) in bytes.

    cluster_test.memory_use() reads used sizes in bytes only; a region the linker reports in KB (the
    Sipeed's OCRAM, filled to the end by its heap) is read here too.
    """
    regions = ct.memory_use(build_output)
    try:
        with open(build_output, encoding="utf-8", errors="replace") as handle:
            text = handle.read()
    except OSError:
        return regions
    for name, used, used_unit, size, size_unit in MEMORY_LINE.findall(text):
        regions.setdefault(name, (int(used) * UNITS[used_unit], int(size) * UNITS[size_unit]))
    return regions


def single_board_checks(board: dict) -> None:
    method = board.get("flash")
    if method not in ct.CMAKE_METHODS:
        raise ct.TestError(f"{board['name']}: a test on one controller is captured from its console; an ESP board resets when it is opened "
                           "(cluster_test.py does not use one as coordinator either)")
    if method in ct.PROBE_METHODS and not board.get("serial"):
        raise ct.TestError(f"{board['name']}: no \"serial\" (of its probe) in the lab file")
    if method != "pi" and not board.get("console"):
        raise ct.TestError(f"{board['name']}: no \"console\" in the lab file: its log is read from there")


def build_single(args, board: dict, case: str, work: str) -> str | None:
    """The train_compare firmware of one board without peers (its arena: what the case needs). None when it does not link."""
    directory = os.path.join(os.path.abspath(args.work_dir), "builds", f"{board['name']}-single")
    output = os.path.join(work, f"single_{board['name']}")
    name = ct.board_dir(board)
    settings = {"EDGEIST_BOARD_APP": "train_compare", "EDGEIST_BOARD_CASE_DIR": case, "EDGEIST_BOARD_PEERS": "", "EDGEIST_BOARD_NODE_INDEX": "0",
                "EDGEIST_BOARD_SPLIT": "", "EDGEIST_BOARD_ARENA_BYTES": "case"}
    if board["flash"] == "bouffalo":
        # Alone without WLAN: its console then keeps 64 KiB in the WRAM until the port is opened, the whole
        # log of a run (boards/sipeed-m0s-dock/README.md, "Applications").
        settings["EDGEIST_BOARD_WLAN"] = "OFF"
    defines = [f"-D{key}={value}" for key, value in settings.items()]
    command = ["cmake", "--preset", f"{name}-release", "-B", directory, *defines]
    target = []
    if board["flash"] == "pi":
        command += ["-DEDGEIST_BUILD_TESTS=OFF", "-DEDGEIST_BUILD_EXAMPLES=OFF"]
        target = ["--target", ct.PI_PROGRAM]
    ct.run(command, timeout=600, output=output + ".configure.txt")
    code, text = ct.run(["cmake", "--build", directory, *target], timeout=1800, output=output + ".build.txt", check=False)
    if code != 0:
        if any(marker in text for marker in ct.OVERFLOW_MARKERS):
            return None
        raise ct.TestError(f"building {board['name']} failed, see {output}.build.txt")
    return os.path.join(directory, "boards", name, ct.PI_PROGRAM if board["flash"] == "pi" else f"edgeist-{name}.elf")


def capture_while_flashing(args, lab: dict, board: dict, firmware: str, work: str, state: dict) -> bool:
    """Flashes the coordinator (or the only board) while its console is captured; True when a complete run arrived."""
    board_log = os.path.join(work, "board.log")
    if os.path.exists(board_log):
        os.remove(board_log)
    state[board["name"]] = "node"
    if board["flash"] == "pi":
        ct.flash(lab, board, firmware, work)
        return ct.capture_pi(board, board_log, args.board_timeout)
    if board["flash"] == "bouffalo":
        # Its console is the chip's own USB: gone while it is flashed. The firmware keeps what it writes
        # until a host opens the port, so the port is opened after the flashing, once it is back.
        ct.flash(lab, board, firmware, work)
        port = wait_for_port(board.get("console", ""), 30.0)
        capture = subprocess.run([sys.executable, os.path.join(ct.HERE, "capture_log.py"), "--port", port, "--out", board_log,
                                  "--timeout", str(args.board_timeout), "--quiet"], cwd=ROOT, check=False)
        return capture.returncode == 0 and os.path.exists(board_log)
    capture = subprocess.Popen([sys.executable, os.path.join(ct.HERE, "capture_log.py"), "--port", ct.console_port(board), "--out", board_log,
                                "--timeout", str(args.board_timeout), "--quiet"], cwd=ROOT)
    try:
        time.sleep(1.0)
        ct.flash(lab, board, firmware, work)
        capture.wait(timeout=args.board_timeout + 60)
    finally:
        if capture.poll() is None:
            capture.terminate()
            capture.wait(timeout=30)
    return capture.returncode == 0 and os.path.exists(board_log)


#: Programs that use many boards: while one runs, no test runs on the boards.
RUNNERS = ("cluster_test.py", "examples/showcase/run.py", "distribute_model.py", "run_test.py")
#: Programs that use one board (flash, debug, console): they keep a run off the boards they name.
BOARD_TOOLS = ("openocd", "pyocd", "mcxn_flash.py", "n6_load.sh", "n6_flash.sh", "esptool", "idf.py", "idf.sh", "sdk.sh", "capture_log.py",
               "tools/flash.sh", "tools/flash.py", "tools/console.py", "tools/pi.sh", "bflb", "bflb_mcu_tool")
#: Of these, the ones whose command line may not say which board they use: unknown, they count for every board.
UNNAMED_TOOLS = ("openocd", "pyocd", "esptool")


def board_marks(board: dict) -> list[str]:
    """What a command line that uses this board contains: its directory under boards/, its probe's serial number, its serial port
    (and, for an ESP board with "usb_path", that port by its USB socket and the device it is now, e.g. ttyUSB0)."""
    directory = board.get("board") or board.get("preset")
    marks = [f"boards/{directory}/"] if directory else []
    if board.get("serial"):
        marks.append(board["serial"])
    if board.get("console"):
        marks.append(os.path.basename(board["console"]).replace("*", ""))
    if board.get("usb_path"):
        marks.append(os.path.basename(board["usb_path"]))
        if os.path.exists(board["usb_path"]):
            marks.append(f"/dev/{os.path.basename(os.path.realpath(board['usb_path']))}")
    return [mark for mark in marks if len(mark) > 3]


def wait_for_port(pattern: str, seconds: float) -> str:
    """The serial port of ``pattern`` once exactly one exists (a board's own USB comes back after flashing)."""
    end = time.monotonic() + seconds
    while True:
        found = sorted(glob.glob(pattern)) if glob.has_magic(pattern) else ([pattern] if os.path.exists(pattern) else [])
        if len(found) == 1:
            time.sleep(0.5)  # udev sets the permissions just after the link appears
            return found[0]
        if time.monotonic() > end:
            raise ct.TestError(f"the serial port {pattern} did not come back within {seconds:.0f} s after flashing")
        time.sleep(0.5)


def busy_processes(boards: list[dict] | None = None, lab_boards: list[dict] | None = None) -> list[str]:
    """Programs that use the boards of a test now (another test, a flash, a debugger, a console): a run on the boards waits for them.

    A runner of many boards always counts; a tool of one board counts when its command line names one
    of ``boards`` (all boards when None), or, for a debugger or esptool, when it names no board of
    ``lab_boards`` at all (then it may use any).
    """
    ours = [mark for board in boards or [] for mark in board_marks(board)]
    known = [mark for board in lab_boards or boards or [] for mark in board_marks(board)]
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) == os.getpid():
            continue
        try:
            with open(f"/proc/{entry}/cmdline", "rb") as handle:
                argv = [part.decode("utf-8", "replace") for part in handle.read().split(b"\0") if part]
        except OSError:
            continue
        # The program and its script are among the first arguments (python3 -B script.py ..., bash tool.sh ...,
        # openocd -f ...); a shell's -c script only names what it starts, and that is a process of its own.
        if not argv or (len(argv) > 1 and argv[1] == "-c"):
            continue
        heads = argv[:3]
        command = " ".join(argv)

        def runs(marker: str) -> bool:
            return any(head.endswith(marker) or os.path.basename(head) == marker for head in heads)

        program = next((marker for marker in RUNNERS if runs(marker)), None)
        if program is None:
            tool = next((marker for marker in BOARD_TOOLS if runs(marker) or (marker == "esptool" and "esptool" in " ".join(heads))), None)
            if tool is None:
                continue
            names_ours = boards is None or any(mark in command for mark in ours)
            names_none = tool in UNNAMED_TOOLS and not any(mark in command for mark in known)
            if not (names_ours or names_none):
                continue
            program = tool
        found.append(f"{program.split('/')[-1]} (pid {entry})")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", required=True, help="a saved test of the dashboard (JSON)")
    parser.add_argument("--run-dir", help="the run's folder (default <data>/runs/<time>-<test>)")
    parser.add_argument("--data", default=os.path.join(ROOT, "build", "control_dashboard"), help="data folder of the dashboard (its models)")
    parser.add_argument("--lab", help="lab file with the addresses and probes of the boards (default: the test's)")
    parser.add_argument("--subnet", help="move the boards' addresses into this /24 network, e.g. 10.42.1")
    parser.add_argument("--gateway", help="the gateway of the boards")
    parser.add_argument("--build-only", action="store_true", help="stop after the builds: no board is touched")
    parser.add_argument("--keep", action="store_true", help="leave the nodes on the boards (no default firmware afterwards)")
    parser.add_argument("--board-timeout", type=int, default=1200, help="seconds to wait for the coordinator's log")
    parser.add_argument("--host-build", default=os.path.join(ROOT, "build", "host-release"), help="host build with edgeist-train-compare")
    parser.add_argument("--no-address-check", dest="address_check", action="store_false", help="do not check who answers on the boards' addresses")
    parser.add_argument("--stop-after", choices=("host",), help="for tests of this script: stop after the host runs")
    args = parser.parse_args()

    with open(args.test, encoding="utf-8") as handle:
        test = store.validate_test(json.load(handle))
    data = store.Store(args.data)
    run_dir = os.path.abspath(args.run_dir or os.path.join(data.data, "runs", f"{time.strftime('%Y%m%d-%H%M%S')}-{store.slug(test['name'])}"))
    os.makedirs(run_dir, exist_ok=True)
    # The builds of all runs of the dashboard, one per board (cluster_test.py: <work-dir>/builds/<board>).
    args.work_dir = os.path.join(data.data, "runs")
    args.all_boards, args.keep_monitor, args.reuse_case = True, True, True
    ct.SEND_STATUS = not args.build_only and not args.stop_after
    lab_path = os.path.abspath(os.path.join(ROOT, args.lab or test.get("lab") or "examples/train_compare/lab_5boards.json"))
    state_file = State(os.path.join(run_dir, "state.json"), {
        "format": "edgeist-control-run", "version": 1, "id": os.path.basename(run_dir), "pid": os.getpid(), "work": run_dir,
        "test": {"name": test["name"], "file": os.path.basename(args.test), "scope": test["scope"], "training": test["training"]},
        "lab": os.path.relpath(lab_path, ROOT), "subnet": args.subnet, "build_only": bool(args.build_only), "keep": bool(args.keep),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "finished": None, "phase": "starting", "message": "", "nodes": [],
        "host_local": None, "host_cluster": None, "boards": None, "pass": None, "error": None, "restored": []})
    shutil.copyfile(args.test, os.path.join(run_dir, "test.json"))
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    flashed: dict[str, str] = {}  # board name -> "node" / "default" (cluster_test.py's state)
    lab = None
    pis = []
    try:
        model = (test.get("model") or {}).get("id")
        if not model:
            raise ct.TestError("the test has no model")
        model_path, trainable_path = data.model_files(model)
        case = find_case(model_path, trainable_path)
        if case is None:
            raise ct.TestError("no train_compare case (data set, recipe, PC reference) in build/ belongs to the test's model: "
                               "a run needs one (examples/train_compare/export_case.py, or a case of cluster_test.py)")
        recipe = recipe_training(case)
        trains = {key: test["training"].get(key) for key in recipe}
        if trains != recipe:
            raise ct.TestError(f"the test trains {trains}, its case's recipe {recipe}: a run trains as the recipe says")
        lab = lab_for(test, lab_path, args.subnet, args.gateway)
        members = lab["boards"]
        state_file.update(case=os.path.relpath(case, ROOT), nodes=[
            {"node": index, "board": node["board"], "kind": ct.board_dir(board), "ip": board.get("ip"), "first": node.get("first"), "last": node.get("last"),
             "status": "waiting"} for index, (node, board) in enumerate(zip(test["nodes"], members))])
        single = test["scope"] == "single"
        if single:
            single_board_checks(members[0])
        else:
            ct.check_lab(lab)

        state_file.phase("preparing", f"case {os.path.relpath(case, ROOT)} into the run's folder")
        work_case = copy_case(case, os.path.join(run_dir, "case"))
        with open(os.path.join(work_case, "model.hex"), "rb") as handle:
            model_bytes = handle.read()
        with open(os.path.join(work_case, "model_trainable.hex"), "rb") as handle:
            trainable_bytes = handle.read()

        ct.status(f"Dashboard: {test['name'][:60]}")
        state_file.phase("host", "the device program on this PC: one device")
        local_log = os.path.join(run_dir, "host_local.log")
        ct.run([ct.tool(args), "--case", work_case, "--log", local_log], timeout=1800, output=os.path.join(run_dir, "host_local.txt"))
        state_file.update(host_local=ct.compare(work_case, local_log, os.path.join(run_dir, "compare_host_local.txt")))

        firmware: list[str | None] = [None] * len(members)
        if single:
            if args.stop_after == "host":
                raise ct.BuildOnly()
            board = members[0]
            state_file.phase("building", f"firmware of {board['name']}")
            state_file.node(0, status="building")
            firmware[0] = build_single(args, board, work_case, run_dir)
            if firmware[0] is None:
                state_file.node(0, status="does not link")
                raise ct.TestError(f"{board['name']}: the firmware does not link (its memory overflowed)")
            state_file.node(0, status="built", memory=memory_use(os.path.join(run_dir, f"single_{board['name']}.build.txt")), firmware=firmware[0])
        else:
            starts = [node["first"] for node in test["nodes"]]
            recipe_bytes, dataset_bytes = (os.path.getsize(os.path.join(work_case, name)) for name in ("recipe.bin", "dataset.bin"))
            extras = [recipe_bytes + dataset_bytes] + [recipe_bytes] * (len(members) - 1)
            nodes.write_node_images(model_bytes, trainable_bytes, starts, os.path.join(work_case, nodes.NODES_DIRECTORY), extras,
                                    [ct.case_budget(board) for board in members], "the division of the control dashboard's test")
            state_file.phase("host", f"the device program on this PC: an in-process cluster of {len(members)} nodes")
            host_log, table = ct.host_cluster(args, work_case, run_dir, len(members))
            for entry in table:
                state_file.node(entry["node"], arena_peak=entry["arena_peak"], arena=ct.arena_for(entry["arena_peak"]),
                                model_bytes=entry["model_bytes"], trainable_bytes=entry["trainable_bytes"])
            state_file.update(host_cluster=ct.compare(work_case, host_log, os.path.join(run_dir, "compare_host_cluster.txt")))
            if args.stop_after == "host":
                raise ct.BuildOnly()
            for board in members:
                if board["flash"] == "pi" and board["ip"] == "auto":
                    # Its DHCP lease, asked over SSH; a build only takes 0.0.0.0 into the peer tables (cluster_test.py does the same).
                    try:
                        board["ip"] = (ct.pi_addresses(board) or ["0.0.0.0"])[0]
                    except ct.TestError as error:
                        if not args.build_only:
                            raise
                        ct.log(f"{error}; build only: its address in the builds is 0.0.0.0")
                        board["ip"] = "0.0.0.0"
            peers = ";".join(f"{board['ip']}:{lab['port']}" for board in members)
            for node in sorted(range(len(members)), key=lambda index: not members[index].get("monitor")):
                board = members[node]
                state_file.phase("building", f"firmware of node {node}, {board['name']}")
                state_file.node(node, status="building")
                built = ct.build_node(args, lab, board, node, peers, starts[1:], ct.arena_for(table[node]["arena_peak"]), work_case, run_dir)
                if built is None:
                    state_file.node(node, status="does not link")
                    raise ct.TestError(f"node {node} ({board['name']}) does not link: its memory overflowed (the case budget or RAM budget of the board)")
                firmware[node] = built
                state_file.node(node, status="built", firmware=built,
                                memory=memory_use(os.path.join(run_dir, f"node{node}_{board['name']}.build.txt")))
        if args.build_only:
            raise ct.BuildOnly()

        # --- On the boards -------------------------------------------------------------------------
        busy = busy_processes(members)
        if busy:
            raise ct.TestError("the boards are in use: " + "; ".join(busy[:4]))
        for board in members:
            if board["flash"] == "pi":
                if board["ip"] == "auto":
                    found = ct.pi_addresses(board)
                    if not found:
                        raise ct.TestError(f"the Raspberry Pi {board['name']} has no IPv4 address")
                    board["ip"] = found[0]
                ct.check_pi(board)
        if args.address_check and not single:
            state_file.phase("checking", "who answers on the boards' addresses")
            ct.check_addresses(lab, lab_path)
        pis = [board for board in members if board["flash"] == "pi"]
        coordinator = members[0]
        if not single:
            # As cluster_test.py: no old coordinator may answer the new workers, no old node in RAM join them.
            state_file.phase("flashing", f"{coordinator['name']}: default firmware first")
            ct.restore(lab, coordinator, run_dir, flashed)
            for board in members[1:]:
                ct.quiesce(lab, board, run_dir)
            for node, board in list(enumerate(members))[1:]:
                state_file.phase("flashing", f"node {node}, {board['name']}")
                flashed[board["name"]] = "node"
                state_file.node(node, status="flashing")
                ct.flash(lab, board, firmware[node], run_dir)
                state_file.node(node, status="flashed")
        else:
            ct.quiesce(lab, coordinator, run_dir)
        state_file.phase("running", f"{coordinator['name']}: flashed while its console is captured; the run takes up to {args.board_timeout} s")
        ct.status(f"Dashboard: läuft auf {len(members)} Board(s)")
        complete = capture_while_flashing(args, lab, coordinator, firmware[0], run_dir, flashed)
        state_file.node(0, status="ran" if complete else "no complete log")
        if not complete:
            raise ct.TestError("no complete log from the coordinator (see its console and board.log)")
        state_file.phase("comparing", "the board's log against the PC reference")
        boards_result = ct.compare(work_case, os.path.join(run_dir, "board.log"), os.path.join(run_dir, "compare_boards.txt"))
        state_file.update(boards=boards_result)
        passed = all((state_file.data.get(key) or {"pass": True})["pass"] for key in ("host_local", "host_cluster")) and boards_result["pass"]
        state_file.update(**{"pass": passed})
        ct.status(f"Dashboard: Boards {'PASS' if boards_result['pass'] else 'FAIL'}")
        final = "done"
    except ct.BuildOnly:
        host_ok = all((state_file.data.get(key) or {"pass": True})["pass"] for key in ("host_local", "host_cluster"))
        state_file.update(**{"pass": host_ok, "boards": {"pass": None, "verdict": "not run: build only", "loss_per_step_abs": None}})
        final = "built" if not args.stop_after else "host done"
    except ct.TestError as error:
        state_file.update(**{"pass": False, "error": str(error)})
        ct.log(f"error: {error}")
        final = "failed"
    except Stopped as stop:
        state_file.update(**{"pass": False, "error": f"stopped ({stop})"})
        ct.log(f"stopped ({stop})")
        final = "stopped"
        # What a build or a flash started (ninja, the compilers, a capture) ends with the run: started by
        # the dashboard, this process leads a process group of its own, and the group gets SIGTERM.
        if os.getpgid(0) == os.getpid():
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            try:
                os.killpg(os.getpid(), signal.SIGTERM)
            except OSError:
                pass
        for node in state_file.data.get("nodes", []):
            if node.get("status") in ("building", "flashing"):
                node["status"] = "stopped"
    except Exception as error:  # noqa: BLE001  (an unexpected error still restores the boards and is shown)
        state_file.update(**{"pass": False, "error": f"{type(error).__name__}: {error}"})
        ct.log(f"error: {type(error).__name__}: {error}")
        final = "failed"
    finally:
        # Signals during the clean-up would leave a board half flashed: they wait.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        for board in pis:
            try:
                ct.stop_pi(board, os.path.join(run_dir, f"pi_{board['name']}.log"))
            except ct.TestError as error:
                ct.log(f"{board['name']}: {error}")
        if lab is not None and not args.keep:
            restored = []
            for board in lab["boards"]:
                if flashed.get(board["name"]) == "node":
                    state_file.phase("restoring", f"{board['name']}: default firmware")
                    try:
                        if ct.restore(lab, board, run_dir, flashed):
                            restored.append(board["name"])
                            back = ("stopped (its own firmware starts in flash boot: BOOT1 on 1-2, RESET)" if board["flash"] == "n6-load"
                                    else "node stopped (default firmware in ~/edgeist)" if board["flash"] == "pi" else "default firmware back")
                            for node in state_file.data.get("nodes", []):
                                if node.get("board") == board["name"]:
                                    node["status"] = f"{node.get('status') or 'flashed'}; {back}"
                    except ct.TestError as error:
                        ct.log(f"{board['name']}: default firmware not restored: {str(error).splitlines()[0]}")
            state_file.update(restored=restored)
    state_file.update(phase=final, finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                      message={"done": "finished on the boards", "built": "every node built; no board touched", "host done": "host runs done",
                               "failed": state_file.data.get("error") or "failed", "stopped": "stopped"}[final])
    with open(os.path.join(run_dir, "result.json"), "w", encoding="utf-8") as handle:
        json.dump(state_file.data, handle, indent=2, ensure_ascii=False)
    return 0 if state_file.data.get("pass") else 1


if __name__ == "__main__":
    sys.exit(main())
