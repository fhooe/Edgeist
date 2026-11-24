#!/usr/bin/env python3
"""Distributes one model over every node that is there now, this PC and the boards in its network,
trains it on them and checks the result bit for bit against one process.

    python3 boards/common/tools/distribute_model.py --dry-run     # nodes, split, arenas: nothing is flashed
    python3 boards/common/tools/distribute_model.py               # an MLP over all nodes, 10 epochs
    python3 boards/common/tools/distribute_model.py --pc-nodes 1 --epochs 20
    python3 boards/common/tools/distribute_model.py --model m.hex --trainable t.hex --split 1,3

1. Nodes: this PC is node 0, the coordinator, which holds the data. The boards are those that
   announce themselves (UDP 7007, as net_discover.py lists them) and the Raspberry Pi over SSH
   (boards/raspberry-pi-zero-w/tools/board_ssh.sh), which needs no running firmware. An ESP board
   must also be on a USB port of this PC, found by the MAC of its announcement (esptool). Boards
   this script cannot program (the Ethernet boards: examples/train_compare/cluster_test.py) and
   boards in --skip are left out; --pc-nodes adds nodes on this PC behind the boards.
2. Model and split: an MLP 784-32-...-10 with a layer for every node (edgeist-make-mlp-model),
   or --model/--trainable; the layers divided evenly, or --split. The whole cluster runs once on
   this PC (a process per node on 127.0.0.1): the split must work, and it gives the arena of every
   node. A board whose arena and weights do not fit its RAM is left out, and the plan is made
   again.
3. Boards: one firmware per board (the default application with the same peer list, split and
   learning rate for all, its index and its arena; a board's address is its entry of the peer
   list); the ESP boards are flashed over USB, the Raspberry Pi gets the program in
   ~/edgeist-cluster and runs it there (its default firmware in ~/edgeist stays).
4. Run: the coordinator on this PC trains with --train-images, commits a checkpoint on every node
   and runs the same once more in one process (--verify): the results must be the same bits.
5. Afterwards the ESP boards get their default firmware back and ~/edgeist-cluster on the Pi is
   removed (--keep: everything stays as the cluster had it).

Files in build/distribute (--work): the model, peers.txt, the logs of the local run, of the builds
and of every node, and the build of every board (an incremental build when the script runs again). Exit status: 0 when the cluster trained and its results equal those of one process.
"""
import argparse
import math
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time

sys.dont_write_bytecode = True  # no __pycache__ in the sources
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
from net_discover import parse  # noqa: E402

PORT = 47000
LOCAL_PORT = 47100
IDF_PYTHON = os.path.expanduser("~/.espressif/python_env/idf6.1_py3.13_env/bin/python")
PI_TOOLS = os.path.join(ROOT, "boards", "raspberry-pi-zero-w", "tools")

#: Boards this script makes nodes of: name in the announcement -> (directory, kind, bytes of RAM for
#: the node's arena and its copy of the trainable image; the rest stays for the network stack).
BOARDS = {
    "D1-MINI-ESP32": ("d1-mini-esp32", "esp", 130_000),
    "WEMOS-LOLIN32": ("wemos-lolin32", "esp", 130_000),
    "ESP32-THING-PLUS": ("esp32-thing-plus", "esp", 130_000),
    "CODECELL-C6": ("codecell-c6", "esp", 200_000),
    "HELTEC-WIFI-KIT-8": ("heltec-wifi-kit-8", "esp", 14_000),
    "RPI-ZERO-W": ("raspberry-pi-zero-w", "linux", 64_000_000),
}

#: The node's plan as edgeist-distributed-host prints it: the runtime's peak and the node's frame
#: buffers (Node::arena_bytes); a board's arena holds both.
PLAN_LINE = re.compile(r"\[node (\d+)\] (?:coordinator|worker) of (\d+) nodes, layers \[(\d+), (\d+)\) of (\d+), .*planned peak SRAM (\d+) bytes"
                       r"(?:, node buffers (\d+) bytes)?")


class Failure(RuntimeError):
    pass


def log(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


def run(command, output, env=None, timeout=None, check=True):
    """Runs a command in the repository; its output goes to `output`. Returns (exit code, output)."""
    merged = dict(os.environ)
    merged.update(env or {})
    try:
        result = subprocess.run(command, cwd=ROOT, env=merged, timeout=timeout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                errors="replace")
    except subprocess.TimeoutExpired as expired:
        raise Failure(f"timeout after {timeout} s: {shlex.join(command)}") from expired
    with open(output, "w", encoding="utf-8") as handle:
        handle.write(result.stdout)
    if check and result.returncode != 0:
        tail = "\n".join(result.stdout.splitlines()[-12:])
        raise Failure(f"exit {result.returncode}: {shlex.join(command)} (log: {os.path.relpath(output, ROOT)})\n{tail}")
    return result.returncode, result.stdout


def on_pi(command, timeout=60, check=True):
    return subprocess.run([os.path.join(PI_TOOLS, "pi.sh"), "ssh", command], cwd=ROOT, timeout=timeout, capture_output=True, text=True,
                          check=check)


# --- Nodes -----------------------------------------------------------------------------------------


def announced_boards(seconds):
    """The boards that announce themselves within `seconds`: board name -> announcement."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("", 7007))
    sock.settimeout(0.5)
    boards = {}
    end = time.monotonic() + seconds
    try:
        while time.monotonic() < end:
            try:
                data, sender = sock.recvfrom(512)
            except socket.timeout:
                continue
            info = parse(data.decode("ascii", "replace"))
            if info and "board" in info:
                info.setdefault("ip", sender[0])
                boards[info["board"]] = info
    finally:
        sock.close()
    return boards


def pi_over_ssh():
    """The Raspberry Pi of board_ssh.sh when it answers over SSH, as an announcement would give it."""
    host = os.environ.get("EDGEIST_RPI_HOST", "edgeist-pi0w.local")
    try:
        if on_pi("true", timeout=20, check=False).returncode != 0:
            return None
        return {"board": "RPI-ZERO-W", "ip": socket.gethostbyname(host), "mac": "", "via": "ssh"}
    except (OSError, subprocess.TimeoutExpired):
        return None


def serial_ports():
    return sorted(p for p in (os.path.join("/dev", name) for name in os.listdir("/dev")) if re.match(r"/dev/tty(USB|ACM)\d+$", p))


def mac_of_port(port, work):
    """The MAC of the ESP chip on `port` (esptool resets the chip), or None."""
    if not os.path.exists(IDF_PYTHON):
        return None
    try:
        code, text = run([IDF_PYTHON, "-m", "esptool", "--port", port, "read-mac"], os.path.join(work, f"mac-{os.path.basename(port)}.log"),
                         timeout=60, check=False)
    except Failure:
        return None
    found = re.findall(r"MAC:\s*([0-9a-f:]{17})", text, re.IGNORECASE)
    return found[0].lower() if code == 0 and found else None


def local_address(remote):
    """This PC's address on the way to `remote`, its netmask and the gateway of that network."""
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.connect((remote, 9))
    address = probe.getsockname()[0]
    probe.close()
    netmask, gateway, device = "255.255.255.0", None, None
    addresses = subprocess.run(["ip", "-o", "-4", "addr", "show"], capture_output=True, text=True).stdout
    for line in addresses.splitlines():
        match = re.search(r"^\d+:\s+(\S+)\s+inet\s+([0-9.]+)/(\d+)", line)
        if match and match.group(2) == address:
            device, bits = match.group(1), int(match.group(3))
            mask = (0xFFFFFFFF << (32 - bits)) & 0xFFFFFFFF
            netmask = ".".join(str((mask >> shift) & 0xFF) for shift in (24, 16, 8, 0))
    routes = subprocess.run(["ip", "-4", "route", "show", "default"], capture_output=True, text=True).stdout
    for line in routes.splitlines():
        match = re.search(r"default via ([0-9.]+) dev (\S+)", line)
        if match and (device is None or match.group(2) == device):
            gateway = match.group(1)
            break
    if gateway is None:
        gateway = ".".join(address.split(".")[:3] + ["1"])
    return address, netmask, gateway


def find_nodes(args, work):
    """The nodes in their order: this PC, the boards, further nodes on this PC."""
    log(f"listening {args.discover:.0f} s for the announcements of the boards (UDP 7007)")
    boards = announced_boards(args.discover)
    if "RPI-ZERO-W" not in boards and not args.no_pi_ssh:
        pi = pi_over_ssh()
        if pi:
            boards["RPI-ZERO-W"] = pi
    skip = {name.upper() for name in args.skip}
    members = []
    ports = dict(spec.split("=", 1) for spec in args.port)
    macs = None
    for name in sorted(boards):
        info = boards[name]
        if name in skip:
            log(f"{name} at {info['ip']}: left out (--skip)")
            continue
        if name not in BOARDS:
            log(f"{name} at {info['ip']}: left out, this script does not program it (cluster_test.py does the Ethernet boards)")
            continue
        directory, kind, ram = BOARDS[name]
        node = {"board": name, "kind": kind, "ip": info["ip"], "dir": directory, "ram": ram, "via": "ssh" if info.get("via") == "ssh" else "announcement"}
        if kind == "esp":
            port = ports.get(name)
            if port is None and not args.dry_run:
                if macs is None:
                    macs = {}
                    for candidate in serial_ports():
                        if subprocess.run(["fuser", candidate], capture_output=True).returncode == 0:
                            log(f"{candidate}: in use by another program, not looked at")
                            continue
                        mac = mac_of_port(candidate, work)
                        if mac:
                            macs[mac] = candidate
                port = macs.get(info.get("mac", "").lower())
            if port is None and not args.dry_run:
                log(f"{name} at {info['ip']}: left out, not on a USB port of this PC (or give --port {name}=/dev/ttyUSB0)")
                continue
            node["port"] = port or "(USB, found before flashing)"
        members.append(node)
    first = members[0]["ip"] if members else "192.168.178.1"
    address, netmask, gateway = local_address(first)
    nodes = [{"board": "PC", "kind": "pc", "ip": address, "via": "this PC"}]
    nodes += members
    for k in range(args.pc_nodes):
        nodes.append({"board": f"PC-{k + 2}", "kind": "pc", "ip": address, "via": "this PC"})
    used = {}
    for index, node in enumerate(nodes):
        node["index"] = index
        node["port_tcp"] = PORT + 2 * used.get(node["ip"], 0)
        used[node["ip"]] = used.get(node["ip"], 0) + 1
    return nodes, netmask, gateway


# --- Model, split, the run on this PC ----------------------------------------------------------------


def host_program(args, name):
    path = os.path.join(ROOT, args.host_build, "examples", "distributed_host", name)
    if not os.path.exists(path):
        raise Failure(f"{path} is missing: cmake --preset host-release && cmake --build --preset host-release")
    return path


def make_model(args, count, work):
    """--model/--trainable, or an MLP 784-32-...-10 with at least `count` layers."""
    if args.model:
        if not args.trainable:
            raise Failure("--model needs --trainable")
        return os.path.abspath(args.model), os.path.abspath(args.trainable)
    hidden = max(1, math.ceil((count - 2) / 2))  # Linear and ReLU per hidden layer, then Linear and Softmax
    widths = [784] + [32] * hidden + [10]
    model, trainable = os.path.join(work, "model.hex"), os.path.join(work, "model_trainable.hex")
    run([host_program(args, "edgeist-make-mlp-model"), "--layers", ",".join(map(str, widths)), "--seed", "1", "--model", model,
         "--trainable", trainable], os.path.join(work, "make-model.log"))
    log(f"model: MLP {'-'.join(map(str, widths))}, {2 * hidden + 2} layers, trainable image {os.path.getsize(trainable)} bytes")
    return model, trainable


def common_options(args, peers, model, trainable, split, checkpoints):
    options = ["--peers", peers, "--model", model, "--trainable", trainable, "--learning-rate", str(args.learning_rate), "--optimizer", "sgd",
               "--loss", "cross-entropy"]
    if split:
        options += ["--split", ",".join(map(str, split))]
    if args.inference_only:
        options.append("--inference-only")
    elif checkpoints:
        options += ["--checkpoint-dir", checkpoints]
    return options


def coordinator_options(args):
    data = os.path.abspath(args.train_images)
    test = os.path.abspath(args.test_images or args.train_images)
    if args.inference_only:
        return ["--test-images", test, "--verify"]
    return ["--train-images", data, "--test-images", test, "--epochs", str(args.epochs), "--batch-size", str(args.batch_size), "--verify"]


def local_run(args, nodes, model, trainable, split, work):
    """The cluster once on this PC; returns per node (first layer, end, planned arena) and the coordinator's output."""
    peers = os.path.join(work, "local_peers.txt")
    with open(peers, "w") as handle:
        for node in nodes:
            handle.write(f"{node['index']} 127.0.0.1:{LOCAL_PORT + node['index']}\n")
    checkpoints = os.path.join(work, "local_checkpoints")
    shutil.rmtree(checkpoints, ignore_errors=True)
    options = common_options(args, peers, model, trainable, split, checkpoints)
    program = host_program(args, "edgeist-distributed-host")
    workers = []
    for node in nodes[1:]:
        handle = open(os.path.join(work, f"local-node{node['index']}.log"), "w")
        workers.append((subprocess.Popen([program, "--node", str(node["index"]), *options], cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT),
                        handle))
    code, text = run([program, "--node", "0", *options, *coordinator_options(args)], os.path.join(work, "local-node0.log"), timeout=600,
                     check=False)
    for process, handle in workers:
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()
        handle.close()
    texts = [text] + [open(os.path.join(work, f"local-node{node['index']}.log")).read() for node in nodes[1:]]
    if code != 0:
        raise Failure(f"the cluster did not run on this PC (exit {code}); logs: {os.path.relpath(work, ROOT)}/local-node*.log\n"
                      + "\n".join(text.splitlines()[-8:]))
    plans = {}
    for part in texts:
        for match in PLAN_LINE.finditer(part):
            plans[int(match.group(1))] = (int(match.group(3)), int(match.group(4)), int(match.group(6)) + int(match.group(7) or 0))
    if len(plans) != len(nodes):
        raise Failure("the run on this PC did not report the plan of every node")
    return plans, text


def arena_for(planned):
    return int(math.ceil((planned * 1.25 + 4096) / 1024.0)) * 1024


# --- Boards -------------------------------------------------------------------------------------------


def board_options(args, nodes, node, model, trainable, split, netmask, gateway):
    peers = ";".join(f"{other['ip']}:{other['port_tcp']}" for other in nodes)
    options = {
        "EDGEIST_BOARD_MODEL": model,
        "EDGEIST_BOARD_TRAINABLE": trainable,
        "EDGEIST_BOARD_PEERS": peers,
        "EDGEIST_BOARD_NODE_INDEX": str(node["index"]),
        "EDGEIST_BOARD_SPLIT": ";".join(map(str, split)),
        "EDGEIST_BOARD_LEARNING_RATE": str(args.learning_rate),
        "EDGEIST_BOARD_ARENA_BYTES": str(node["arena"]),
        "EDGEIST_BOARD_NETMASK": netmask,
        "EDGEIST_BOARD_GATEWAY": gateway,
    }
    if args.inference_only:
        options["EDGEIST_BOARD_TRAIN_EPOCHS"] = "0"
    return [f"-D{key}={value}" for key, value in options.items()]


def build_esp(args, nodes, node, model, trainable, split, netmask, gateway, work):
    tools = os.path.join(ROOT, "boards", node["dir"], "tools")
    tool = os.path.join(tools, "idf.sh") if os.path.exists(os.path.join(tools, "idf.sh")) else os.path.join(tools, "sdk.sh")
    build = os.path.join(work, f"{node['dir']}-node{node['index']}")
    log(f"node {node['index']} {node['board']}: building and flashing on {node['port']} ({os.path.relpath(build, ROOT)})")
    run([tool, *board_options(args, nodes, node, model, trainable, split, netmask, gateway), "-p", node["port"], "flash"],
        os.path.join(work, f"build-node{node['index']}.log"), env={"EDGEIST_ESP_BUILD_DIR": build}, timeout=3600)


def build_pi(args, nodes, node, model, trainable, split, netmask, gateway, work):
    build = os.path.join(work, f"rpi-zero-w-node{node['index']}")
    log(f"node {node['index']} {node['board']}: building ({os.path.relpath(build, ROOT)}) and copying to the board")
    run(["cmake", "--preset", "raspberry-pi-zero-w-release", "-B", build, "-DEDGEIST_BUILD_TESTS=OFF", "-DEDGEIST_BUILD_EXAMPLES=OFF",
         *board_options(args, nodes, node, model, trainable, split, netmask, gateway)], os.path.join(work, f"configure-node{node['index']}.log"),
        timeout=600)
    run(["cmake", "--build", build, "--target", "edgeist-raspberry-pi-zero-w"], os.path.join(work, f"build-node{node['index']}.log"), timeout=3600)
    on_pi("mkdir -p ~/edgeist-cluster")
    run([os.path.join(PI_TOOLS, "pi.sh"), "copy", os.path.join(build, "boards", "raspberry-pi-zero-w", "edgeist-raspberry-pi-zero-w"),
         "edgeist-cluster"], os.path.join(work, f"copy-node{node['index']}.log"), timeout=300)


def start_pi(node):
    """Runs the node's program on the Pi in the background, with a checkpoint file of its own."""
    index = node["index"]
    command = (f"cd ~/edgeist-cluster && (EDGEIST_STORAGE_FILE=$HOME/.local/state/edgeist/cluster-node{index}.bin "
               f"nohup ./edgeist-raspberry-pi-zero-w > node{index}.log 2>&1 & echo $! > node{index}.pid)")
    on_pi(command)


def stop_pi(node, work):
    index = node["index"]
    result = on_pi(f"cat ~/edgeist-cluster/node{index}.log; kill $(cat ~/edgeist-cluster/node{index}.pid) 2>/dev/null", check=False)
    with open(os.path.join(work, f"node{index}.log"), "w") as handle:
        handle.write(result.stdout)


def start_console(node, work, seconds):
    """The ESP board's console with a reset: a clean start of the node, and its log."""
    console = os.path.join(ROOT, "boards", node["dir"], "tools", "console.py")
    handle = open(os.path.join(work, f"node{node['index']}.log"), "w")
    process = subprocess.Popen([IDF_PYTHON, console, "--reset", "--time", str(seconds), "--port", node["port"]], cwd=ROOT, stdout=handle,
                               stderr=subprocess.STDOUT)
    return process, handle


def restore(args, nodes, work):
    for node in nodes:
        if node["kind"] == "esp":
            tools = os.path.join(ROOT, "boards", node["dir"], "tools")
            tool = os.path.join(tools, "idf.sh") if os.path.exists(os.path.join(tools, "idf.sh")) else os.path.join(tools, "sdk.sh")
            log(f"node {node['index']} {node['board']}: flashing its default firmware again (build/{node['dir']})")
            try:
                run([tool, "-p", node["port"], "flash"], os.path.join(work, f"restore-node{node['index']}.log"), timeout=3600)
            except Failure as error:
                log(f"  failed: {error}")
        elif node["kind"] == "linux":
            log(f"node {node['index']} {node['board']}: removing ~/edgeist-cluster (the default firmware in ~/edgeist stays)")
            on_pi(f"rm -rf ~/edgeist-cluster ~/.local/state/edgeist/cluster-node{node['index']}.bin", check=False)


# --- The whole --------------------------------------------------------------------------------------------


def print_plan(nodes, layers):
    log(f"{len(nodes)} nodes, {layers} layers:")
    for node in nodes:
        where = f"{node['ip']}:{node['port_tcp']}"
        extra = f", {node['port']}" if node.get("port") else ""
        log(f"  node {node['index']}  {node['board']:<18} {where:<22} layers [{node['first']}, {node['end']})  arena {node['arena']} bytes"
            f"  ({node['via']}{extra})")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="find the nodes, plan and run the cluster on this PC; flash nothing")
    parser.add_argument("--model", help="NMCF model image (default: an MLP made for the nodes)")
    parser.add_argument("--trainable", help="its trainable image")
    parser.add_argument("--split", help="first layer of node 1, 2, ... (default: evenly)")
    parser.add_argument("--pc-nodes", type=int, default=0, help="further nodes on this PC behind the boards (default 0)")
    parser.add_argument("--skip", action="append", default=[], help="a board to leave out, by its name (D1-MINI-ESP32, RPI-ZERO-W, ...)")
    parser.add_argument("--port", action="append", default=[], help="USB port of an ESP board: NAME=/dev/ttyUSB0 (default: found by MAC)")
    parser.add_argument("--no-pi-ssh", action="store_true", help="take the Raspberry Pi only when it announces itself")
    parser.add_argument("--epochs", type=int, default=10, help="passes over the training set (default 10)")
    parser.add_argument("--batch-size", type=int, default=5, help="micro-batch size (default 5)")
    parser.add_argument("--learning-rate", type=float, default=0.05, help="SGD on every node; the boards get it built in (default 0.05)")
    parser.add_argument("--inference-only", action="store_true", help="a session without training")
    parser.add_argument("--train-images", default=os.path.join(ROOT, "examples", "mnist_training", "mnist_train_all_random.bin"),
                        help="packed records of 784 float32 and a label byte (default: the 5 samples of examples/mnist_training)")
    parser.add_argument("--test-images", help="the same for the test before and after training (default: the training set)")
    parser.add_argument("--discover", type=float, default=12.0, help="seconds to listen for the announcements (default 12)")
    parser.add_argument("--host-build", default=os.path.join("build", "host-release"), help="build of edgeist-distributed-host")
    parser.add_argument("--work", default=os.path.join(ROOT, "build", "distribute"), help="directory of the files and builds of the run")
    parser.add_argument("--keep", action="store_true", help="leave the boards with the firmware of the cluster")
    args = parser.parse_args()

    work = os.path.abspath(args.work)
    os.makedirs(work, exist_ok=True)
    try:
        nodes, netmask, gateway = find_nodes(args, work)
        if len(nodes) < 2:
            raise Failure("no board to distribute over: no announcement and no Raspberry Pi over SSH (--pc-nodes 1 for a cluster on this PC)")
        model, trainable = make_model(args, len(nodes), work)
        split = [int(value) for value in args.split.split(",")] if args.split else None
        while True:
            plans, _ = local_run(args, nodes, model, trainable, split, work)
            layers = None
            too_big = None
            for node in nodes:
                first, end, planned = plans[node["index"]]
                node.update(first=first, end=end, arena=arena_for(planned))
                need = node["arena"] + os.path.getsize(trainable)
                if node["kind"] != "pc" and need > node["ram"]:
                    too_big = (node, need)
            layers = max(end for _, end, _ in plans.values())
            if too_big is None:
                break
            node, need = too_big
            log(f"{node['board']}: arena and weights need {need} bytes, the board has {node['ram']}: left out")
            nodes.remove(node)
            for index, other in enumerate(nodes):
                other["index"] = index
            split = None
            if len(nodes) < 2:
                raise Failure("no board can hold its part of this model")
        split = [node["first"] for node in nodes[1:]]
        print_plan(nodes, layers)
        log(f"the cluster ran on this PC with this split; logs in {os.path.relpath(work, ROOT)}/local-node*.log")
        if args.dry_run:
            return 0

        boards = [node for node in nodes if node["kind"] != "pc"]
        try:
            for node in boards:
                if node["kind"] == "esp":
                    build_esp(args, nodes, node, model, trainable, split, netmask, gateway, work)
                else:
                    build_pi(args, nodes, node, model, trainable, split, netmask, gateway, work)
            peers = os.path.join(work, "peers.txt")
            with open(peers, "w") as handle:
                for node in nodes:
                    handle.write(f"{node['index']} {node['ip']}:{node['port_tcp']}\n")
            consoles = []
            for node in boards:
                if node["kind"] == "esp":
                    consoles.append(start_console(node, work, 240))
                else:
                    start_pi(node)
            program = host_program(args, "edgeist-distributed-host")
            checkpoints = os.path.join(work, "checkpoints")
            shutil.rmtree(checkpoints, ignore_errors=True)
            options = common_options(args, peers, model, trainable, split, checkpoints) + ["--connect-timeout-ms", "180000"]
            workers = []
            for node in nodes[1:]:
                if node["kind"] == "pc":
                    handle = open(os.path.join(work, f"node{node['index']}.log"), "w")
                    workers.append((subprocess.Popen([program, "--node", str(node["index"]), *options], cwd=ROOT, stdout=handle,
                                                     stderr=subprocess.STDOUT), handle))
            log("coordinator (node 0) on this PC; the boards connect to it")
            started = time.monotonic()
            coordinator = subprocess.Popen([program, "--node", "0", *options, *coordinator_options(args)], cwd=ROOT, stdout=subprocess.PIPE,
                                           stderr=subprocess.STDOUT, text=True, errors="replace")
            with open(os.path.join(work, "node0.log"), "w") as handle:
                for line in coordinator.stdout:  # live, and into the log
                    print(line, end="", flush=True)
                    handle.write(line)
            exit_status = coordinator.wait()
            log(f"coordinator ended with exit status {exit_status} after {time.monotonic() - started:.0f} s")
            for process, handle in workers:
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    process.kill()
                handle.close()
            for node in boards:
                if node["kind"] == "linux":
                    stop_pi(node, work)
            for process, handle in consoles:
                process.terminate()
                process.wait(timeout=30)
                handle.close()
            for node in boards:
                text = open(os.path.join(work, f"node{node['index']}.log"), errors="replace").read()
                lines = [line for line in text.splitlines() if re.search(r"Worker: session|Cluster: connected|Checkpoint|Layers \[", line)]
                log(f"node {node['index']} {node['board']}: " + (" | ".join(line.strip() for line in lines[-3:]) or "(no lines of the cluster in its log)"))
        finally:
            if not args.keep:
                restore(args, nodes, work)
        return 0 if exit_status == 0 else 1
    except Failure as error:
        log(f"error: {error}")
        return 1
    except KeyboardInterrupt:
        log("stopped")
        return 1


if __name__ == "__main__":
    sys.exit(main())
