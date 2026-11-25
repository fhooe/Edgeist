#!/usr/bin/env python3
"""Showcase, step 2 of 2: the network of prepare.py on a cluster of this PC and the boards of a lab.

    python3 examples/showcase/run.py --dry-run          # plan and run the whole cluster on this PC only
    python3 examples/showcase/run.py                    # this PC and the head board (the board with the most RAM on USB)
    python3 examples/showcase/run.py --head h563        # ... a given head board
    python3 examples/showcase/run.py --all-boards       # every board of lab_5boards.json on USB (see README.md: fails today)
    python3 boards/common/tools/edgeist_dashboard.py    # in a second terminal: watch it in the browser

1. Nodes: this PC is node 0, the coordinator: it holds the data and computes the first layers.
   The last node is the board that retrains the head: of the boards of the lab file (default
   examples/train_compare/lab_5boards.json) whose probe is on USB now, the one with the most RAM
   for a node (cluster_test.py's budgets), or --head. By default it is the only board: this PC
   computes the whole frozen backbone. --all-boards (or --boards a,b,...) puts further boards in
   between, which compute parts of the backbone; on 2026-11-23 such runs failed on the boards
   (a frame from one board to the next did not arrive; README.md), while the same clusters ran
   bit-identically on this PC and this PC with one board passed. Boards with a display
   ("monitor" in the lab file: the MCBSTM32F200, the Heltec, the two smallest) are left out
   (--with-displays: they compute too). Their displays show the class a model reports, and no
   status lines, since 2026-11-25; built with -DEDGEIST_BOARD_DISPLAY=status they log the progress. A board whose node does not fit after all (its
   build overflows: the default application keeps a RAM copy of the whole trainable image on every
   node) is left out, and the division is made again.
2. Division: the frozen backbone (layers in front of the frozen prefix of showcase.json) evenly
   over this PC and the other boards, the head (fc1, relu4, fc2, softmax) on the head board. All
   nodes train with FrozenLayerTraining from the head on: the nodes of the backbone only compute
   forward passes, no gradient goes back to them.
3. The cluster runs once on this PC (a process per node on 127.0.0.1, one epoch): the division
   works, and every node's peak RAM is measured (its arena: that plus 25 % and 4 KiB).
4. Boards: the default application with the model, the peer list (this PC first), the division,
   the frozen prefix and the learning rate (EDGEIST_BOARD_*); one build directory per board in
   <work>/builds/<name>; flashed in the order of their index (cluster_test.py's methods).
5. Run: the coordinator on this PC evaluates the test set (per digit), retrains the head over
   the cluster with the examples of all ten digits, evaluates again and (--verify) repeats the
   run in one process: the results must be the same bits.
6. Afterwards every board gets its default firmware back (--keep: not).

Every phase goes into <work>/state.json, which the dashboard shows (nodes, the division, which
node infers and which one retrains, the loss of every epoch, the accuracy per digit), and as a
status line into the network (UDP 7010: the dashboards list it).

The boards must reach this PC: it is node 0, and the boards connect to it on TCP port 47000.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "examples", "train_compare"))
sys.path.insert(0, os.path.join(ROOT, "boards", "common", "tools"))
import cluster_test  # noqa: E402  (flashing, the budgets of the boards, the lab file)
import net_addresses  # noqa: E402
from net_status import send_status  # noqa: E402

PORT = 47000
LOCAL_PORT = 47300
#: Bytes of one of the two checkpoint slots of a board's default application (its CHECKPOINT
#: region of the linker script, halved): it keeps the whole trainable image in each, so a board
#: whose slot is smaller cannot take part ("checkpoint slot is too small for the trainable image").
CHECKPOINT_SLOT_BYTES = {
    "nucleo-h563zi": 64 * 1024, "frdm-mcxn947": 64 * 1024, "nucleo-n657x0-q": 64 * 1024, "nucleo-f767zi": 256 * 1024,
    "mcbstm32f200": 128 * 1024,
}
#: Header and commit marker in front of the image in a slot (runtime/src/checkpoint.cpp), generously.
CHECKPOINT_OVERHEAD = 256
#: "[node k] worker of N nodes, layers [a, b) of L, ... planned peak SRAM P bytes, node buffers B bytes": the
#: runtime's peak and the node's frame buffers (Node::arena_bytes), which the arena of a board must hold both.
PLAN_LINE = re.compile(r"\[node (\d+)\] (?:coordinator|worker) of (\d+) nodes, layers \[(\d+), (\d+)\) of (\d+), .*planned peak SRAM (\d+) bytes"
                       r"(?:, node buffers (\d+) bytes)?")


class ShowcaseError(RuntimeError):
    pass


def log(text: str) -> None:
    print(time.strftime("%H:%M:%S"), text, flush=True)


# --- State for the dashboard -------------------------------------------------------------------------


class State:
    """<work>/state.json: what the dashboard shows. Written whole after every change (atomic rename)."""

    def __init__(self, path: str, showcase: dict, send: bool) -> None:
        self.path = path
        self.send = send
        self.data = {"format": "edgeist-showcase-state", "version": 1, "started": time.time(), "updated": time.time(), "phase": "starting",
                     "message": "", "showcase": showcase, "nodes": [], "training": {"epoch_losses": []}, "log": []}

    def save(self) -> None:
        self.data["updated"] = time.time()
        directory = os.path.dirname(self.path)
        handle, temporary = tempfile.mkstemp(dir=directory, prefix=".state.", suffix=".json")
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            json.dump(self.data, out, indent=1)
        os.replace(temporary, self.path)

    def phase(self, phase: str, message: str, status_line: str | None = None) -> None:
        self.data["phase"], self.data["message"] = phase, message
        log(f"[{phase}] {message}")
        self.save()
        if status_line and self.send:
            send_status(status_line)

    def line(self, text: str) -> None:
        self.data["log"] = (self.data["log"] + [text])[-200:]


# --- Nodes ---------------------------------------------------------------------------------------------


def present(board: dict) -> bool:
    """Is the board on USB now? Its console, or its probe's serial number on the USB bus."""
    console = board.get("console")
    if console and (glob.glob(console) if glob.has_magic(console) else os.path.exists(console)):
        return True
    serial = board.get("serial")
    if not serial:
        return False
    if glob.glob(f"/dev/serial/by-id/*{serial}*"):
        return True
    for device in glob.glob("/sys/bus/usb/devices/*/serial"):
        try:
            if open(device, encoding="ascii", errors="replace").read().strip() == serial:
                return True
        except OSError:
            continue
    return False


def local_address(remote: str) -> tuple[str, str, str]:
    """This PC's address on the way to `remote`, the netmask and the gateway of that network."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.connect((remote, 9))
    address = probe.getsockname()[0]
    probe.close()
    netmask, gateway, device = "255.255.255.0", None, None
    for line in subprocess.run(["ip", "-o", "-4", "addr", "show"], capture_output=True, text=True).stdout.splitlines():
        match = re.search(r"^\d+:\s+(\S+)\s+inet\s+([0-9.]+)/(\d+)", line)
        if match and match.group(2) == address:
            device, bits = match.group(1), int(match.group(3))
            mask = (0xFFFFFFFF << (32 - bits)) & 0xFFFFFFFF
            netmask = ".".join(str((mask >> shift) & 0xFF) for shift in (24, 16, 8, 0))
    for line in subprocess.run(["ip", "-4", "route", "show", "default"], capture_output=True, text=True).stdout.splitlines():
        match = re.search(r"default via ([0-9.]+) dev (\S+)", line)
        if match and (device is None or match.group(2) == device):
            gateway = match.group(1)
            break
    return address, netmask, gateway or ".".join(address.split(".")[:3] + ["1"])


def check_addresses(state: State, boards: list[dict], lab_path: str) -> None:
    """Stops when another device answers on a board's address: the run would start and then lose
    the frames to that address (found on 2026-11-23, see net_addresses.py)."""
    planned = {board["ip"]: cluster_test.board_dir(board) for board in boards if board["flash"] != "pi" and board["ip"] != "auto"}
    if not planned:
        return
    state.phase("checking", "who answers on the boards' addresses (ping and ARP, at most 15 s)")
    problems, notes = net_addresses.check(planned)
    for note in notes:
        log(note)
    if problems:
        network = next(iter(planned)).rsplit(".", 1)[0]
        free = net_addresses.free_addresses(network, len(problems) + 2, avoid=set(planned))
        lab_path = os.path.abspath(lab_path)
        shown = os.path.relpath(lab_path, ROOT) if lab_path.startswith(ROOT + os.sep) else lab_path
        raise ShowcaseError("address conflict: " + "; ".join(problems) + f". Give those boards other addresses in {shown}"
                            + (f" (nobody answers on {', '.join(free)})" if free else "") + ", or start with --no-address-check")


def link_of(board: dict) -> str:
    return "wlan" if board["flash"] in ("psoc", "pi") + cluster_test.ESP_METHODS else "ethernet"


def choose_nodes(args, lab: dict) -> tuple[list[dict], dict]:
    """The boards that take part, the head board last."""
    boards = lab["boards"]
    if args.boards:
        names = [name for value in args.boards for name in value.split(",") if name]
        unknown = [name for name in names if name not in {board["name"] for board in boards}]
        if unknown:
            raise ShowcaseError(f"--boards: no board {', '.join(unknown)} in the lab file")
        chosen = [board for board in boards if board["name"] in names]
    elif args.dry_run:
        chosen = list(boards)
    else:
        chosen = [board for board in boards if present(board)]
        if args.head and args.head not in {board["name"] for board in chosen}:
            raise ShowcaseError(f"--head {args.head}: that board is not on USB")
        missing = [board["name"] for board in boards if board not in chosen]
        if missing:
            log(f"not on USB, left out: {', '.join(missing)}")
    chosen = [board for board in chosen if board["name"] not in set(args.skip) | set(getattr(args, "left_out", []))]
    if not args.with_displays and not args.boards:
        displays = [board["name"] for board in chosen if board.get("monitor")]
        if displays:
            log(f"boards with a display are left out: {', '.join(displays)} (--with-displays: they compute too)")
        chosen = [board for board in chosen if not board.get("monitor")]
    if not chosen:
        raise ShowcaseError("no board of the lab file is on USB (or --boards names none)")
    if args.head:
        head = next((board for board in chosen if board["name"] == args.head), None)
        if head is None:
            raise ShowcaseError(f"--head {args.head}: not among the boards that take part")
    else:
        # The head trains: the board with the most RAM for a node (and not a display: it is the slowest).
        head = max(chosen, key=lambda board: (not board.get("monitor"), cluster_test.ram_budget(board, len(chosen) + 1)))
    others = [board for board in chosen if board is not head]
    if not (args.all_boards or args.boards or args.dry_run):
        if others:
            log(f"the head on {head['name']}; this PC computes the backbone (--all-boards: also {', '.join(board['name'] for board in others)})")
        others = []
    return others + [head], head


def even_starts(first: int, last: int, count: int) -> list[int]:
    """The first layer of each of `count` nodes over the layers [first, last), divided evenly."""
    if last - first < count:
        raise ShowcaseError(f"{last - first} layers of the backbone cannot be divided among {count} nodes: take fewer boards (--boards)")
    return [first + (index * (last - first)) // count for index in range(count)]


# --- The cluster on this PC ----------------------------------------------------------------------------


def host_program(args) -> str:
    path = os.path.join(ROOT, args.host_build, "examples", "distributed_host", "edgeist-distributed-host")
    if not os.path.exists(path):
        raise ShowcaseError(f"{path} is missing: cmake --preset host-release && cmake --build --preset host-release")
    return path


def common_options(args, showcase_dir: str, peers: str, split: list[int], frozen_prefix: int) -> list[str]:
    return ["--peers", peers, "--model", os.path.join(showcase_dir, "model.hex"), "--trainable", os.path.join(showcase_dir, "model_trainable.hex"),
            "--split", ",".join(map(str, split)), "--learning-rate", str(args.learning_rate), "--optimizer", "sgd", "--loss", "cross-entropy",
            "--frozen-prefix", str(frozen_prefix)]


def coordinator_options(args, showcase_dir: str, epochs: int) -> list[str]:
    options = ["--train-images", os.path.join(showcase_dir, "device_train.bin"), "--test-images", os.path.join(showcase_dir, "test.bin"),
               "--epochs", str(epochs), "--batch-size", str(args.batch_size)]
    return options + (["--verify"] if args.verify else [])


def dry_run(args, work: str, showcase_dir: str, count: int, split: list[int], frozen_prefix: int) -> dict[int, int]:
    """The cluster once on this PC (processes on 127.0.0.1): every node's planned peak RAM, its frame buffers included."""
    peers = os.path.join(work, "local_peers.txt")
    with open(peers, "w", encoding="utf-8") as handle:
        for index in range(count):
            handle.write(f"{index} 127.0.0.1:{LOCAL_PORT + index}\n")
    program = host_program(args)
    options = common_options(args, showcase_dir, peers, split, frozen_prefix)
    workers = []
    for index in range(1, count):
        out = open(os.path.join(work, f"local-node{index}.log"), "w", encoding="utf-8")
        workers.append((subprocess.Popen([program, "--node", str(index), *options], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT), out))
    coordinator = subprocess.run([program, "--node", "0", *options, *coordinator_options(args, showcase_dir, 1)], cwd=ROOT, capture_output=True,
                                 text=True, timeout=900)
    texts = [coordinator.stdout + coordinator.stderr]
    for process, out in workers:
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
        out.close()
    with open(os.path.join(work, "local-node0.log"), "w", encoding="utf-8") as handle:
        handle.write(texts[0])
    texts += [open(os.path.join(work, f"local-node{index}.log"), encoding="utf-8").read() for index in range(1, count)]
    if coordinator.returncode != 0:
        raise ShowcaseError(f"the cluster did not run on this PC (exit {coordinator.returncode}); logs in {os.path.relpath(work, ROOT)}/local-node*.log\n"
                            + "\n".join(texts[0].splitlines()[-8:]))
    peaks = {}
    for text in texts:
        for match in PLAN_LINE.finditer(text):
            peaks[int(match.group(1))] = int(match.group(6)) + int(match.group(7) or 0)
    if len(peaks) != count:
        raise ShowcaseError("the run on this PC did not report every node's plan")
    return peaks


def arena_for(peak: int) -> int:
    return int((peak * 1.25 + 4096 + 1023) // 1024) * 1024


# --- Boards --------------------------------------------------------------------------------------------


def build_board(args, lab: dict, board: dict, node: int, peers: str, split: list[int], arena: int, showcase_dir: str, frozen_prefix: int,
                network: tuple[str, str, str], work: str) -> str:
    """The default application for one node; returns its firmware (an ELF; on the Pi its program)."""
    directory = os.path.join(work, "builds", board["name"])
    output = os.path.join(work, f"node{node}_{board['name']}")
    name = cluster_test.board_dir(board)
    _, netmask, gateway = network
    settings = {
        "EDGEIST_BOARD_APP": "default",
        "EDGEIST_BOARD_MODEL": os.path.join(showcase_dir, "model.hex"),
        "EDGEIST_BOARD_TRAINABLE": os.path.join(showcase_dir, "model_trainable.hex"),
        "EDGEIST_BOARD_PEERS": peers,
        "EDGEIST_BOARD_NODE_INDEX": str(node),
        "EDGEIST_BOARD_SPLIT": ";".join(map(str, split)),
        "EDGEIST_BOARD_LEARNING_RATE": str(args.learning_rate),
        "EDGEIST_BOARD_FROZEN_PREFIX": str(frozen_prefix),
        "EDGEIST_BOARD_ARENA_BYTES": str(arena),
        "EDGEIST_BOARD_NETMASK": board.get("netmask", netmask),
        "EDGEIST_BOARD_GATEWAY": board.get("gateway", gateway),
        "EDGEIST_BOARD_TRANSPORT_TRACE": "ON" if args.trace_transport else "OFF",
    }
    defines = [f"-D{key}={value}" for key, value in settings.items()]
    method = board["flash"]
    if method in cluster_test.ESP_METHODS:
        code, text = cluster_test.run([cluster_test.esp_tool(board), *defines, f"-DEDGEIST_SHOWCASE_BUILD={time.time_ns()}", "build"],
                                      env={"EDGEIST_ESP_BUILD_DIR": directory}, timeout=3600, output=output + ".build.txt", check=False)
        firmware = os.path.join(directory, f"edgeist-{name}.elf")
    else:
        command = ["cmake", "--preset", f"{name}-release", "-B", directory, *defines]
        target = []
        if method == "pi":
            command += ["-DEDGEIST_BUILD_TESTS=OFF", "-DEDGEIST_BUILD_EXAMPLES=OFF"]
            target = ["--target", cluster_test.PI_PROGRAM]
        cluster_test.run(command, timeout=600, output=output + ".configure.txt")
        code, text = cluster_test.run(["cmake", "--build", directory, *target], timeout=1800, output=output + ".build.txt", check=False)
        firmware = os.path.join(directory, "boards", name, cluster_test.PI_PROGRAM if method == "pi" else f"edgeist-{name}.elf")
    if code != 0:
        if any(marker in text for marker in cluster_test.OVERFLOW_MARKERS):
            return None
        raise ShowcaseError(f"building node {node} ({board['name']}) failed, see {output}.build.txt")
    return firmware


def wait_for_boards(boards: list[dict], flashed_at: dict[str, float], timeout: float) -> list[str]:
    """Waits until every board announces itself (UDP 7007) from its address, started after its flash.

    Then each new node has connected to the nodes in front of it while they still wait for this
    PC, and has replaced any connection that an old firmware of its board had made before it was
    flashed. Returns the boards that did not announce themselves in time.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if hasattr(socket, "SO_REUSEPORT"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    sock.bind(("", 7007))
    sock.settimeout(0.5)
    waiting = {board["ip"]: board["name"] for board in boards}
    end = time.monotonic() + timeout
    try:
        while waiting and time.monotonic() < end:
            try:
                data, sender = sock.recvfrom(512)
            except socket.timeout:
                continue
            fields = dict(item.split("=", 1) for item in data.decode("ascii", "replace").split()[1:] if "=" in item)
            address = fields.get("ip", sender[0])
            name = waiting.get(address)
            if name and float(fields.get("uptime", "1e9")) <= time.time() - flashed_at[name] + 2:
                del waiting[address]
                log(f"{name}: up with its node ({address}, {fields.get('uptime')} s)")
    finally:
        sock.close()
    return sorted(waiting.values())


# --- The run -------------------------------------------------------------------------------------------

EPOCH_LINE = re.compile(r"Epoch (\d+)/(\d+): mean training loss ([0-9.eE+-]+)")
ACCURACY_LINE = re.compile(r"Accuracy (before|after) training: ([0-9.]+)%, loss ([0-9.eE+-]+)")
CLASS_LINE = re.compile(r"Per class (before|after) training: (.*)")
RUN_LINE = re.compile(r"Distributed run: (\d+) training samples, (\d+) frames sent, ([0-9.]+) s")


def per_class(text: str) -> dict[str, list[int]]:
    return {digit: [int(right), int(total)] for digit, right, total in re.findall(r"(\d+)=(\d+)/(\d+)", text)}


def run_coordinator(args, state: State, work: str, showcase_dir: str, peers: str, split: list[int], frozen_prefix: int) -> int:
    program = host_program(args)
    command = [program, "--node", "0", *common_options(args, showcase_dir, peers, split, frozen_prefix), *coordinator_options(args, showcase_dir, args.epochs),
               "--connect-timeout-ms", str(args.connect_timeout * 1000)]
    log("coordinator: " + shlex.join(os.path.relpath(part, ROOT) if part.startswith(ROOT) else part for part in command))
    training = state.data["training"]
    training.update(epochs=args.epochs, learning_rate=args.learning_rate, batch_size=args.batch_size)
    with open(os.path.join(work, "coordinator.log"), "w", encoding="utf-8") as out:
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
        for line in process.stdout:
            out.write(line)
            out.flush()
            line = line.rstrip()
            print(line, flush=True)
            state.line(line)
            if line.startswith("Session started"):
                state.phase("before", "cluster connected: evaluating the test set", "Showcase: Cluster verbunden")
            elif match := ACCURACY_LINE.search(line):
                training[f"accuracy_{match.group(1)}"] = float(match.group(2)) / 100.0
                training[f"loss_{match.group(1)}"] = float(match.group(3))
                if match.group(1) == "before":
                    state.phase("training", "retraining the head on the cluster", f"Showcase: vorher {match.group(2)}%, Kopf wird trainiert")
                else:
                    state.phase("after", "evaluated after the retraining", f"Showcase: nachher {match.group(2)}%")
            elif match := CLASS_LINE.search(line):
                training[f"per_class_{match.group(1)}"] = per_class(match.group(2))
                state.save()
            elif match := EPOCH_LINE.search(line):
                training["epoch_losses"].append(float(match.group(3)))
                state.phase("training", f"epoch {match.group(1)} of {match.group(2)}: loss {float(match.group(3)):.4f}")
            elif match := RUN_LINE.search(line):
                training.update(samples=int(match.group(1)), frames=int(match.group(2)), seconds=float(match.group(3)))
                state.save()
            elif line.startswith("Single-process check"):
                training["verify"] = line
                state.phase("verify", line)
        return process.wait()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--showcase", default=os.path.join(ROOT, "build", "showcase"), help="the files of prepare.py (default build/showcase)")
    parser.add_argument("--lab", default=os.path.join(ROOT, "examples", "train_compare", "lab_5boards.json"))
    parser.add_argument("--boards", action="append", default=[], help="the boards that take part, by name (default: those on USB)")
    parser.add_argument("--skip", action="append", default=[], help="a board to leave out")
    parser.add_argument("--head", help="the board that retrains the head (default: the one with the most RAM)")
    parser.add_argument("--with-displays", action="store_true", help="boards with a display compute as well")
    parser.add_argument("--all-boards", action="store_true", help="every board on USB computes a part of the backbone (see README.md)")
    parser.add_argument("--trace-transport", action="store_true", help="the boards print what their cluster transport does (console)")
    parser.add_argument("--epochs", type=int, default=20, help="epochs of the retraining on the cluster (default 20)")
    parser.add_argument("--batch-size", type=int, default=5, help="micro-batch size (default 5)")
    parser.add_argument("--learning-rate", type=float, default=0.002, help="SGD; built into the boards as well (default 0.002)")
    parser.add_argument("--no-verify", dest="verify", action="store_false", help="leave out the single-process check after the run")
    parser.add_argument("--connect-timeout", type=int, default=240, help="seconds the coordinator waits for the boards (default 240)")
    parser.add_argument("--no-address-check", dest="address_check", action="store_false",
                        help="do not check before building that no other device answers on a board's address")
    parser.add_argument("--dry-run", action="store_true", help="plan and run the whole cluster on this PC; build and flash nothing")
    parser.add_argument("--build-only", action="store_true", help="also build every board's firmware, but flash nothing")
    parser.add_argument("--keep", action="store_true", help="leave the boards with the firmware of the showcase")
    parser.add_argument("--host-build", default=os.path.join("build", "host-release"))
    parser.add_argument("--work", help="files of the run (default: <showcase>/run)")
    args = parser.parse_args()

    showcase_dir = os.path.abspath(args.showcase)
    try:
        with open(os.path.join(showcase_dir, "showcase.json"), encoding="utf-8") as handle:
            showcase = json.load(handle)
    except OSError:
        parser.error(f"{showcase_dir}/showcase.json is missing: run examples/showcase/prepare.py first")
    work = os.path.abspath(args.work or os.path.join(showcase_dir, "run"))
    os.makedirs(work, exist_ok=True)
    with open(args.lab, encoding="utf-8") as handle:
        lab = json.load(handle)
    state = State(os.path.join(work, "state.json"), {**showcase, "directory": showcase_dir}, send=not (args.dry_run or args.build_only))
    flashed: list[dict] = []
    exit_status = 1
    try:
        cluster_test.check_lab(lab)
        trainable_bytes = os.path.getsize(os.path.join(showcase_dir, "model_trainable.hex"))
        for board in lab["boards"]:
            slot = CHECKPOINT_SLOT_BYTES.get(cluster_test.board_dir(board))
            if slot is not None and trainable_bytes + CHECKPOINT_OVERHEAD > slot and board["name"] not in args.skip:
                log(f"{board['name']}: its checkpoint slots ({slot} bytes) cannot hold the trainable image ({trainable_bytes} bytes): left out")
                args.skip.append(board["name"])
        frozen_prefix = int(showcase["frozen_prefix"])
        layer_count = len(showcase["layers"])
        args.left_out = []
        addresses_checked = not args.address_check or args.dry_run or args.build_only
        while True:
            boards, head = choose_nodes(args, lab)
            if not addresses_checked:
                check_addresses(state, boards, args.lab)
                addresses_checked = True
            # Node 0 is this PC; the backbone [0, frozen prefix) over the PC and the boards before the head.
            starts = even_starts(0, frozen_prefix, len(boards)) + [frozen_prefix]
            split = starts[1:]
            address, netmask, gateway = local_address(boards[0]["ip"]) if not args.dry_run else ("127.0.0.1", "255.255.255.0", "127.0.0.1")
            nodes = [{"index": 0, "name": "PC", "board": "this PC", "ip": address, "link": "ethernet", "flash": None}]
            nodes += [{"index": index, "name": board["name"], "board": cluster_test.board_dir(board), "ip": board["ip"], "link": link_of(board),
                       "flash": board["flash"]} for index, board in enumerate(boards, start=1)]
            for node, first, last in zip(nodes, [0] + split, split + [layer_count]):
                node["layers"] = [first, last]
                node["role"] = "retraining" if last > frozen_prefix else "inference"
            nodes[0]["role"] = "coordinator, inference"
            state.data["nodes"] = nodes
            state.data["head"] = head["name"]
            state.data["left_out"] = list(args.left_out)
            state.phase("planning", f"{len(nodes)} nodes: " + ", ".join(f"{node['name']} [{node['layers'][0]}, {node['layers'][1]}) {node['role']}" for node in nodes),
                        f"Showcase: {len(nodes)} Knoten, Kopf auf {head['name']}")

            state.phase("dry-run", "the whole cluster once on this PC (one process per node)")
            peaks = dry_run(args, work, showcase_dir, len(nodes), split, frozen_prefix)
            for node in nodes:
                node["peak_ram"] = peaks[node["index"]]
                node["arena"] = arena_for(peaks[node["index"]])
                if node["index"] > 0:
                    node["ram_budget"] = cluster_test.ram_budget(boards[node["index"] - 1], len(nodes))
            state.phase("planned", "the cluster ran on this PC; arenas: " + ", ".join(f"{node['name']} {node['arena']} B" for node in nodes[1:]))
            if args.dry_run:
                state.phase("done", "dry run: nothing built or flashed")
                return 0

            peers = ";".join([f"{address}:{PORT}"] + [f"{board['ip']}:{PORT}" for board in boards])
            with open(os.path.join(work, "peers.txt"), "w", encoding="utf-8") as handle:
                handle.write(f"0 {address}:{PORT}\n" + "".join(f"{index} {board['ip']}:{PORT}\n" for index, board in enumerate(boards, start=1)))
            firmware = {}
            too_big = None
            for node in nodes[1:]:
                board = boards[node["index"] - 1]
                state.phase("building", f"node {node['index']} {board['name']}: the default application with its part", f"Showcase: baue {board['name']}")
                built = build_board(args, lab, board, node["index"], peers, split, node["arena"], showcase_dir, frozen_prefix,
                                    (address, netmask, gateway), work)
                if built is None:
                    too_big = board
                    break
                firmware[board["name"]] = built
            if too_big is None:
                break
            if too_big is head or len(boards) <= 1:
                raise ShowcaseError(f"the node of {too_big['name']} does not fit into its RAM")
            log(f"{too_big['name']}: its node does not fit into its RAM, left out; the division is made again")
            args.left_out.append(too_big["name"])
        if args.build_only:
            state.phase("done", "every board's firmware is built; nothing flashed")
            return 0

        # An old node that flashing does not replace at once (in RAM on the N657, on the Pi) would
        # join the new cluster before it is replaced: stop those first.
        for board in boards:
            if board["flash"] == "pi":
                cluster_test.check_pi(board)
            cluster_test.quiesce(lab, board, work)
        flashed_at = {}
        for node in nodes[1:]:
            board = boards[node["index"] - 1]
            state.phase("flashing", f"node {node['index']} {board['name']}", f"Showcase: flashe {board['name']}")
            flashed.append(board)
            cluster_test.flash(lab, board, firmware[board["name"]], work)
            flashed_at[board["name"]] = time.time()
        state.phase("starting", "waiting until every board announces itself with its node")
        late = wait_for_boards(boards, flashed_at, 90)
        if late:
            log(f"no announcement of {', '.join(late)} since its flash: starting the coordinator anyway")
        state.phase("connecting", f"coordinator on this PC ({address}:{PORT}); the boards connect to it", "Showcase: warte auf die Boards")
        exit_status = run_coordinator(args, state, work, showcase_dir, os.path.join(work, "peers.txt"), split, frozen_prefix)
        if exit_status == 0:
            state.phase("done", "retrained on the cluster" + (" and checked against one process" if args.verify else ""), "Showcase: PASS")
        else:
            state.phase("failed", f"the coordinator ended with exit status {exit_status}; see {os.path.relpath(work, ROOT)}/coordinator.log",
                        "Showcase: FAIL")
        return exit_status
    except (ShowcaseError, cluster_test.TestError) as error:
        state.phase("failed", str(error).splitlines()[0], "Showcase: Fehler")
        print(f"error: {error}", file=sys.stderr)
        return 1
    finally:
        final_phase, final_message = state.data["phase"], state.data["message"]
        if final_phase not in ("done", "failed"):  # interrupted
            final_phase, final_message = "failed", f"stopped during {final_phase}"
        for board in flashed if not args.keep else []:
            try:
                state.phase("restoring", f"{board['name']}: default firmware")
                cluster_test.restore(lab, board, work, {})
            except cluster_test.TestError as error:
                log(f"{board['name']}: default firmware not restored: {str(error).splitlines()[0]}")
        if flashed and not args.keep:
            state.phase(final_phase, final_message + "; default firmware back on the boards")


if __name__ == "__main__":
    sys.exit(main())
