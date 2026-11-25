#!/usr/bin/env python3
"""One scenario of "train on the PC and on a cluster of boards, then compare", end to end.

For a scenario (a model of examples/train_compare) the script

1. creates the model, exports it with a data set and a training recipe (export_case.py),
2. trains the local model on the PC (train_pc.py, numpy: the reference),
3. chooses the boards of the lab that take part and divides the layers among them so that
   the fullest board is least full, in flash (the files of the case) and in RAM (arena,
   trainable image, heap of the runtime's tables, as edgeist-train-compare --plan-ranges plans
   them), ordering the boards behind the coordinator for that (train_compare/nodes.py); writes
   the partition image of every node (doc/file_format.md, section 3.3): each board holds the
   parameters of its own layers only, so the model may be larger than any one board,
4. runs the device program on the host, once on one device and once distributed over an
   in-process cluster of these nodes with these images (edgeist-train-compare --node-images),
   compares both with the reference (compare.py) and measures the arena every node needs,
5. builds one firmware per board (EDGEIST_BOARD_APP=train_compare, the same peer list and
   split for all, the arena measured for the node, the partition image of the node),
   flashes the workers and then the coordinator while its console is captured,
6. compares the log of the boards with the reference and writes result.json.

After the last scenario every board that ran a node gets its default firmware back (--keep:
the boards keep the nodes of the last scenario).

Every kind of board of the repository can be a node; the "flash" method of a board in the lab
file says how it is built and put on the board:

    openocd-stlink-dap, openocd-stlink  NUCLEO-H563ZI, NUCLEO-F767ZI (Ethernet), OpenOCD
    n6-load                             NUCLEO-N657X0-Q (Ethernet), loaded into RAM in development boot
    mcxn, mcb                           FRDM-MCXN947, MCBSTM32F200 (Ethernet), pyOCD, OpenOCD
    psoc                                PSOC Edge E84 AI Kit (WLAN), QSPI flash through its KitProg3
    esp-idf                             ESP32 boards (WLAN): tools/idf.sh -p <console> flash (the port
                                        whose chip has the board's "mac", esptool read-mac; its
                                        "usb_path", a /dev/serial/by-path name, is asked first)
    esp8266                             Heltec WiFi Kit 8 (WLAN): tools/sdk.sh -p <console> flash
    pi                                  Raspberry Pi Zero W (WLAN, Linux): over SSH into ~/edgeist-cluster,
                                        beside its default firmware in ~/edgeist
    bouffalo                            Sipeed M0S Dock (WLAN): tools/flash.py through the boot ROM over the
                                        chip's own USB (no probe); not the coordinator

All nodes must reach each other in one IP network, Ethernet and WLAN boards alike (the switch
of the Ethernet boards on the LAN of the WLAN router, or the WLAN as an access point of the
Ethernet network; no NAT in between). Every board takes the address of its entry; the
Raspberry Pi keeps its DHCP lease ("ip": "auto" asks it over SSH). --subnet moves the
addresses of a lab file into another /24 network. Before the first scenario the script checks
that no other device answers on those addresses (boards/common/tools/net_addresses.py; it
stops on a conflict and names free addresses; --no-address-check skips it): with two devices on
one address a scenario starts and then loses its frames. The coordinator (the first board) needs a
console this script can read without resetting the chip: the serial port of an ST-LINK,
MCU-Link or KitProg3, or the Raspberry Pi over SSH (not an ESP board).

Which boards take part: a board that cannot hold even the smallest part of the model is left
out, and so are boards beyond the number of parts the model can be divided into; when no
division fits, boards are left out one by one, boards with a display ("monitor": true) first, then
the smallest (RAM, then flash). --all-boards makes that an error (displays excepted). A display
without a node runs its default firmware; another board left out that still runs a node of an
earlier scenario gets its default firmware back.

``--build-only`` stops after step 5's builds: the firmware of every node is linked (so it is
known to fit its board), no board is touched and no status line is sent.

Every phase is also sent as a status line into the network (UDP 7010): the dashboards list them.
The boards with a display (MCBSTM32F200, Heltec WiFi Kit 8) show the class a model reports and no
status lines since 2026-11-25; built with -DEDGEIST_BOARD_DISPLAY=status they log these lines.

    python3 examples/train_compare/cluster_test.py --scenario mobilenet_v1
    python3 examples/train_compare/cluster_test.py --scenario all --lab examples/train_compare/lab_5boards.json
    python3 examples/train_compare/cluster_test.py --lab examples/train_compare/lab_mixed.json --scenario mobilenet_v3 --build-only
    python3 examples/train_compare/cluster_test.py --list

The NUCLEO-N657X0-Q must be in development boot (BOOT1 on 2-3, RESET pressed once): its
node is loaded into RAM. Results go to build/cluster_tests/<scenario>/ (--work-dir: elsewhere),
the builds of the boards to build/cluster_tests/builds/<board>/ (one per board, built again
incrementally for every scenario).
"""
import argparse
import glob
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "boards", "common", "tools"))
sys.path.insert(0, HERE)
from capture_log import capture  # noqa: E402
import net_addresses  # noqa: E402
from net_status import send_status  # noqa: E402
from train_compare import nodes  # noqa: E402

#: name -> (title, export_case.py arguments, split policy). The split is chosen by the host
#: program (layers divided evenly on valid cuts) unless the scenario gives one.
SCENARIOS = {
    "mobilenet_v1": ("MobileNetV1", ["--arch", "mobilenet", "--variant", "v1"]),
    "mobilenet_v2": ("MobileNetV2", ["--arch", "mobilenet", "--variant", "v2"]),
    "mobilenet_v3": ("MobileNetV3", ["--arch", "mobilenet", "--variant", "v3"]),
    # Three stacked recurrent layers and a hidden Linear: six layers, so all five boards get one.
    # Adam: with the default SGD recipe the stacked LSTM does not learn (checked on the PC). The
    # number of steps keeps the training out of the regime that amplifies rounding (README.md
    # section 10.3): with 150 steps of Adam 0.02 one changed last bit of one weight moves the
    # loss of the PC training itself by 0.5 (train_pc.py --sensitivity), so no device could be
    # compared with it. These recipes move it by less than 1e-6 and still learn: LSTM 32 -> 83,
    # GRU 32 -> 128 of 128 training samples right.
    "lstm": ("LSTM, 3 Schichten", ["--arch", "lstm", "--num-layers", "3", "--dense-layers", "1", "--optimizer", "adam", "--learning-rate", "0.02",
                                   "--steps", "40"]),
    "gru": ("GRU, 3 Schichten", ["--arch", "gru", "--num-layers", "3", "--dense-layers", "1", "--optimizer", "adam", "--learning-rate", "0.005",
                                 "--steps", "100"]),
    # The largest models of the lab of 2026-11-19, when every node held the complete model
    # image and so the smallest flash decided: width 0.285 with the MCBSTM32F200 as a node
    # (768 KB flash minus about 200 KB firmware), width 0.35 without it (the 1 MB code RAM of
    # the NUCLEO-N657X0-Q). With partition images every node holds its own layers only.
    # The learning rate of width 0.285 is 0.02: with the default 0.05 its classifier overshoots
    # and the run amplifies rounding (PC and device differ from step 29 on).
    "largest_5": ("Größtes Modell, 5 Boards", ["--arch", "mobilenet", "--variant", "v3", "--width", "0.285", "--learning-rate", "0.02"]),
    "largest": ("Größtes Modell", ["--arch", "mobilenet", "--variant", "v3", "--width", "0.35"]),
    # A MobileNetV3-Small that no board of the lab holds: 403,354 parameters, a model image of
    # 1.59 MB. The boards hold the partition images of their layers (split_case.py --budgets).
    "partitioned": ("MobileNetV3 0.5, verteilt gespeichert", ["--arch", "mobilenet", "--variant", "v3", "--width", "0.5"]),
}

#: Flash every board has for the files of a case (its images and the recipe; on the coordinator
#: also the data set): the firmware region minus the code of the train_compare firmware of a
#: cluster node, minus 16 KiB of margin. Ethernet boards measured on 2026-11-19/20, the others on
#: 2026-11-23 with the nodes of MobileNetV1 on lab_mixed.json (an ESP board: its app partition
#: minus the app; the PSOC: its 44 MiB of QSPI flash for the firmware; the Raspberry Pi: a limit
#: of this script, its program is a file). A board of the lab file may give its own "case_budget".
CASE_BUDGETS = {
    "nucleo-h563zi": 1_667_484,
    "nucleo-f767zi": 1_360_748,
    "nucleo-n657x0-q": 817_852,
    "frdm-mcxn947": 1_746_124,
    "mcbstm32f200": 571_344,
    "psoc-edge-e84-ai": 45_525_040,
    "esp32-thing-plus": 2_107_584,
    "wemos-lolin32": 2_055_056,
    "d1-mini-esp32": 2_055_056,
    "codecell-c6": 1_957_136,
    "heltec-wifi-kit-8": 51_872,
    "raspberry-pi-zero-w": 64_000_000,
    # Its firmware region (3 MiB - 4 KiB) minus the 1,166,232 bytes of a node's code (MobileNetV1, node 1 of 2,
    # with WLAN, as the board builds since 2026-11-23: -O2, its own and the vendor's C code -mstrict-align,
    # its flash in quad I/O at 80 MHz, its C++ constructors run, the reason of every start in its console;
    # 1,044,856 at -Os), minus 16 KiB.
    "sipeed-m0s-dock": 1_959_016,
}
#: RAM every board has for a node's arena, its trainable image and the heap of the runtime's
#: tables, as the node of a cluster without other nodes: the RAM region minus what the
#: train_compare firmware of a cluster node takes besides them, minus 4 KiB of margin, plus what
#: that firmware held for its peers (PEER_RAM_BYTES). Ethernet boards measured on 2026-11-20 with
#: five nodes, the PSOC on 2026-11-23 with two (with its HyperRAM driver). A WLAN board keeps the
#: rest for its WLAN driver and IP stack: the PSOC 1 MiB of its SoCMEM (663 KB of the 5 MiB are
#: code and static data), the ESP32 boards what boards/common/tools/distribute_model.py leaves them
#: (130,000 and 200,000 bytes for arena and weights, minus 4 KiB), the ESP8266 12 KB (its node
#: firmware has 19 KB less static data than its default firmware, which runs with 12 KB free), the
#: Sipeed M0S Dock its OCRAM heap of a node with WLAN (157,152 bytes, node 1 of 2, MobileNetV1, as the
#: board builds since 2026-11-23: -O2, the flash's code for 80 MHz in RAM, the reason of every start;
#: 159,184 at -Os) plus that node's arena and weights, minus the 54,588 bytes the WLAN, lwIP, mbedTLS and
#: the services took from it at most (measured on the board on 2026-11-23 after a WPA3 join and 1 MB of
#: TCP echo), minus 4 KiB.
#: A board may give its own "ram_budget" in the lab file: that is used as it is.
RAM_BUDGETS = {
    "nucleo-h563zi": 570_232,
    "nucleo-f767zi": 440_520,
    "nucleo-n657x0-q": 850_128,
    "frdm-mcxn947": 350_520,
    "mcbstm32f200": 83_200,
    "psoc-edge-e84-ai": 3_522_940,
    "esp32-thing-plus": 126_000,
    "wemos-lolin32": 126_000,
    "d1-mini-esp32": 126_000,
    "codecell-c6": 196_000,
    "heltec-wifi-kit-8": 12_000,
    "raspberry-pi-zero-w": 64_000_000,
    "sipeed-m0s-dock": 150_220,
}
#: RAM a node holds for every other node of its cluster: on lwIP (Ethernet boards, PSOC) the
#: receive window of the lwip_tcp transport (TCP_WND of boards/common/network/lwip/port/lwipopts.h,
#: 5,840 bytes; the MCBSTM32F200 sets 2,920) and a TCP connection of lwIP (164 bytes). On the ESP
#: boards and the Raspberry Pi the windows are buffers of the IP stack, inside its own reserve. The
#: Sipeed M0S Dock keeps windows, buffers and connections in its WRAM; in the OCRAM a socket takes
#: its mailbox (64 entries) and a semaphore from the heap, about 432 bytes by the code: 512.
PEER_RAM_BYTES = {
    "nucleo-h563zi": 6_004,
    "nucleo-f767zi": 6_004,
    "nucleo-n657x0-q": 6_004,
    "frdm-mcxn947": 6_004,
    "mcbstm32f200": 3_084,
    "psoc-edge-e84-ai": 6_004,
    "sipeed-m0s-dock": 512,
}
#: The most nodes a cluster may have with this board in it. The ESP8266 RTOS SDK allows 16
#: sockets, and a node's network services take up to seven of them besides the cluster's listener
#: and one connection per other node (boards/common/network/sockets). The Sipeed M0S Dock: 16
#: sockets of its lwIP as well (MEMP_NUM_NETCONN). Every other board: 16, the most
#: edgeist-train-compare runs (on lwIP, EdgeistFirmware.cmake sizes the connections).
MAX_NODES = {"heltec-wifi-kit-8": 8, "sipeed-m0s-dock": 8}
DEFAULT_MAX_NODES = 16

#: Flash methods of the lab file (see the top): built with a CMake preset of the repository, or
#: with the SDK wrapper of an ESP board (tools/idf.sh, tools/sdk.sh).
CMAKE_METHODS = ("openocd-stlink-dap", "openocd-stlink", "n6-load", "mcxn", "mcb", "psoc", "pi", "bouffalo")
ESP_METHODS = ("esp-idf", "esp8266")
#: Methods that need the serial number of the board's probe ("serial" in the lab file).
PROBE_METHODS = ("openocd-stlink-dap", "openocd-stlink", "n6-load", "mcxn", "mcb")

PI_TOOLS = os.path.join(ROOT, "boards", "raspberry-pi-zero-w", "tools")
PI_PROGRAM = "edgeist-raspberry-pi-zero-w"
#: The node's directory on the Raspberry Pi, beside its default firmware in ~/edgeist, and its
#: storage file (the default firmware's checkpoints stay untouched).
PI_DIRECTORY = "edgeist-cluster"
PI_STORAGE = "$HOME/.local/state/edgeist/cluster-node.bin"
#: The name of the node's process on the Pi as /proc/<pid>/comm shows it (15 characters).
PI_COMM = PI_PROGRAM[:15]


class TestError(RuntimeError):
    pass


class BuildOnly(Exception):
    """--build-only: the scenario stops after the builds."""


def expand(path):
    return os.path.expanduser(path)


def log(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


#: False with --build-only: nothing goes into the network of the lab.
SEND_STATUS = True


def status(text):
    log(f"[status] {text}")
    if SEND_STATUS:
        send_status(text)


def run(command, env=None, timeout=None, output=None, check=True):
    """Runs a command; returns its exit code and its combined output (also written to `output`)."""
    merged = dict(os.environ)
    merged.update(env or {})
    try:
        result = subprocess.run(command, cwd=ROOT, env=merged, timeout=timeout, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                errors="replace")
    except subprocess.TimeoutExpired as expired:
        raise TestError(f"timeout after {timeout} s: {shlex.join(command)}") from expired
    if output:
        with open(output, "w", encoding="utf-8") as handle:
            handle.write(result.stdout)
    if check and result.returncode != 0:
        tail = "\n".join(result.stdout.splitlines()[-15:])
        raise TestError(f"exit {result.returncode}: {shlex.join(command)}\n{tail}")
    return result.returncode, result.stdout


# --- The lab file ------------------------------------------------------------------------------------


def board_dir(board):
    """The board's directory under boards/, also the base name of its CMake presets ("preset": its older name)."""
    return board.get("board") or board["preset"]


def esp_tool(board):
    """The SDK wrapper of an ESP board: tools/idf.sh (ESP-IDF) or tools/sdk.sh (ESP8266 RTOS SDK)."""
    tools = os.path.join(ROOT, "boards", board_dir(board), "tools")
    return os.path.join(tools, "idf.sh" if board["flash"] == "esp-idf" else "sdk.sh")


def console_port(board):
    """The board's serial port: its "console", which may be a pattern (/dev/serial/by-id/*000000D1*)."""
    pattern = board.get("console")
    if not pattern:
        raise TestError(f"{board['name']} has no \"console\" in the lab file")
    if not glob.has_magic(pattern):
        return pattern
    found = sorted(glob.glob(pattern))
    if len(found) != 1:
        raise TestError(f"{board['name']}: {'no' if not found else len(found)} serial ports match {pattern}{': ' + ', '.join(found) if found else ''}")
    return found[0]


#: ESP-IDF's Python with esptool (as boards/common/tools/distribute_model.py uses it).
IDF_PYTHON = os.path.expanduser("~/.espressif/python_env/idf6.1_py3.13_env/bin/python")


def read_mac(port):
    """The MAC address the ESP chip on `port` reports (esptool resets the chip), or None."""
    if not os.path.exists(IDF_PYTHON):
        raise TestError(f"ESP-IDF's Python with esptool is missing ({IDF_PYTHON}): it checks the MAC of an ESP board before flashing")
    try:
        result = subprocess.run([IDF_PYTHON, "-m", "esptool", "--port", port, "read-mac"], capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return None
    return net_addresses.esptool_mac(result.stdout) if result.returncode == 0 else None


def usb_id(port):
    """(vendor, product) of the USB device behind a serial port (sysfs), or None."""
    device = os.path.realpath(os.path.join("/sys/class/tty", os.path.basename(os.path.realpath(port)), "device"))
    while device not in ("/", "/sys"):
        if os.path.exists(os.path.join(device, "idVendor")):
            with open(os.path.join(device, "idVendor"), encoding="ascii") as vendor, open(os.path.join(device, "idProduct"), encoding="ascii") as product:
                return vendor.read().strip(), product.read().strip()
        device = os.path.dirname(device)
    return None


def esp_port(board):
    """The serial port of an ESP board, checked against the lab file's "mac" before it is flashed. Two
    USB-UARTs without a serial number (the CH340 of the SparkFun Thing Plus and the one of the lab
    bridge, boards/esp32-poe-iso) share one /dev/serial/by-id name, which points to the one plugged in
    last. esptool resets every chip it asks, so the board's "usb_path" (a /dev/serial/by-path name: the
    USB socket it is plugged into) is asked first: then the other board is not touched. After it the
    console, then the other ports of the same USB kind. Without "mac": the console."""
    port = console_port(board)
    mac = board.get("mac", "").lower()
    if not mac:
        return port
    first = os.path.realpath(port)
    hint = board.get("usb_path")
    preferred = os.path.realpath(hint) if hint and os.path.exists(hint) else None
    kind = usb_id(first) or (usb_id(preferred) if preferred else None)
    others = sorted(p for p in glob.glob("/dev/ttyUSB*") + glob.glob("/dev/ttyACM*") if kind and usb_id(p) == kind)
    candidates = list(dict.fromkeys(([preferred] if preferred else []) + [first] + others))
    tried = []
    for candidate in candidates:
        found = read_mac(candidate)
        tried.append(f"{candidate}: {found or 'no answer'}")
        if found == mac:
            if hint and candidate != preferred:
                log(f"{board['name']}: {hint} {'answers with another MAC' if preferred else 'is not there'} (another USB socket?); its MAC {mac} answers on {candidate}")
            elif not hint and candidate != first:
                log(f"{board['name']}: {port} leads to another board; its MAC {mac} answers on {candidate}")
            return candidate
    raise TestError(f"{board['name']}: no serial port answers with its MAC {mac} ({'; '.join(tried)})")


def check_lab(lab):
    """Stops early on an entry this script cannot use."""
    if not lab.get("boards"):
        raise TestError("the lab file names no boards")
    names = [board.get("name") for board in lab["boards"]]
    if None in names or len(set(names)) != len(names):
        raise TestError("every board of the lab file needs a name of its own")
    for board in lab["boards"]:
        method = board.get("flash")
        if method not in CMAKE_METHODS + ESP_METHODS:
            raise TestError(f"{board['name']}: unknown flash method {method}")
        if not (board.get("board") or board.get("preset")):
            raise TestError(f"{board['name']}: no \"board\" (its directory under boards/)")
        if not os.path.isdir(os.path.join(ROOT, "boards", board_dir(board))):
            raise TestError(f"{board['name']}: there is no boards/{board_dir(board)}")
        if not board.get("ip"):
            raise TestError(f"{board['name']}: no \"ip\"")
        if method in PROBE_METHODS and not board.get("serial"):
            raise TestError(f"{board['name']}: no \"serial\" (of its probe)")
        if method in ESP_METHODS and not board.get("console"):
            raise TestError(f"{board['name']}: no \"console\" (its USB serial port, for flashing)")
        if board.get("mac") and not re.fullmatch(r"([0-9a-f]{2}:){5}[0-9a-f]{2}", board["mac"].lower()):
            raise TestError(f"{board['name']}: \"mac\" {board['mac']} is not a MAC address (aa:bb:cc:dd:ee:ff)")
        if "usb_path" in board and not (isinstance(board["usb_path"], str) and board["usb_path"] and board.get("mac")):
            raise TestError(f"{board['name']}: \"usb_path\" is the board's serial port by its USB socket (/dev/serial/by-path/...), asked first for its \"mac\": it needs both")
    coordinator = lab["boards"][0]
    if coordinator["flash"] in ESP_METHODS:
        raise TestError(f"the coordinator {coordinator['name']} is an ESP board: opening its console resets the chip; put another board first")
    if coordinator["flash"] == "n6-load":
        raise TestError(f"the coordinator {coordinator['name']} runs its node from RAM: an old one cannot be stopped before the workers start; "
                        "put another board first")
    if coordinator["flash"] == "bouffalo":
        raise TestError(f"the coordinator {coordinator['name']} has its console on the chip's own USB, which is gone while it is flashed: "
                        "its log cannot be captured from the start; put another board first")
    if coordinator["flash"] != "pi" and not coordinator.get("console"):
        raise TestError(f"the coordinator {coordinator['name']} has no \"console\": its log is read from there")


def move_to_subnet(lab, subnet, gateway):
    """--subnet: every address of the lab file into <subnet>.0/24, with its host number."""
    if not re.fullmatch(r"\d{1,3}\.\d{1,3}\.\d{1,3}", subnet):
        raise TestError(f"--subnet {subnet}: expected the first three numbers of the network, e.g. 10.42.1")
    move = lambda address: f"{subnet}.{address.rsplit('.', 1)[1]}"  # noqa: E731
    lab["gateway"] = gateway or move(lab["gateway"])
    for board in lab["boards"]:
        if board["ip"] != "auto":
            board["ip"] = move(board["ip"])
        if board.get("gateway"):
            board["gateway"] = gateway or move(board["gateway"])
        if board["flash"] == "pi" and board["ip"] != "auto":
            log(f"{board['name']}: the Raspberry Pi keeps its DHCP lease; {board['ip']} is checked before flashing (\"ip\": \"auto\" asks it)")


def check_addresses(lab, lab_path):
    """Stops when another device answers on a board's address (net_addresses.py). The Raspberry Pi
    keeps its DHCP lease and is left out."""
    planned = {board["ip"]: board_dir(board) for board in lab["boards"] if board["flash"] != "pi"}
    if not planned:
        return
    log("checking who answers on the boards' addresses (ping and ARP, at most 15 s)")
    problems, notes = net_addresses.check(planned)
    for note in notes:
        log(note)
    if problems:
        network = next(iter(planned)).rsplit(".", 1)[0]
        free = net_addresses.free_addresses(network, len(problems) + 2, avoid=set(planned))
        raise TestError("address conflict: " + "; ".join(problems) + f". Give those boards other addresses in {lab_path}"
                        + (f" (nobody answers on {', '.join(free)})" if free else "") + ", or start with --no-address-check")


# --- The Raspberry Pi, over SSH ------------------------------------------------------------------------


def pi_environment(board):
    """EDGEIST_RPI_HOST for boards/raspberry-pi-zero-w/tools: "host", else the address (with "auto": edgeist-pi0w.local)."""
    host = board.get("host") or (board["ip"] if board["ip"] != "auto" else None)
    return {"EDGEIST_RPI_HOST": host} if host else {}


def on_pi(board, command, timeout=60, check=True):
    """Runs a command line on the Raspberry Pi of `board` (pi.sh ssh)."""
    merged = dict(os.environ)
    merged.update(pi_environment(board))
    try:
        result = subprocess.run([os.path.join(PI_TOOLS, "pi.sh"), "ssh", command], cwd=ROOT, env=merged, timeout=timeout, capture_output=True,
                                text=True, errors="replace")
    except subprocess.TimeoutExpired as expired:
        raise TestError(f"the Raspberry Pi {board['name']} did not answer within {timeout} s") from expired
    if check and result.returncode != 0:
        raise TestError(f"on the Raspberry Pi {board['name']}: exit {result.returncode}: {command}\n{result.stderr.strip()[-400:]}")
    return result


def pi_addresses(board):
    result = on_pi(board, "hostname -I", timeout=30, check=False)
    if result.returncode != 0:
        where = pi_environment(board).get("EDGEIST_RPI_HOST", "edgeist-pi0w.local")
        raise TestError(f"the Raspberry Pi {board['name']} does not answer over SSH at {where}: {result.stderr.strip()[-200:]}")
    return [address for address in result.stdout.split() if re.fullmatch(r"\d+\.\d+\.\d+\.\d+", address)]


def check_pi(board):
    """The Pi answers and has the address of its entry: it takes its address by DHCP, a node cannot set one."""
    addresses = pi_addresses(board)
    if board["ip"] not in addresses:
        raise TestError(f"the Raspberry Pi {board['name']} has the address {', '.join(addresses) or 'none'}, not {board['ip']} of the lab file "
                        "(give it there, or \"ip\": \"auto\")")


def stop_pi(board, log_file=None):
    """Stops the node on the Pi (its process, by the pid it left); its log goes to `log_file`."""
    command = (f"cd ~/{PI_DIRECTORY} 2>/dev/null || exit 0; if [ -f node.pid ]; then pid=$(cat node.pid); "
               f"[ \"$(cat /proc/$pid/comm 2>/dev/null)\" = \"{PI_COMM}\" ] && kill $pid; rm -f node.pid; fi; cat node.log 2>/dev/null")
    result = on_pi(board, command, check=False)
    if log_file:
        with open(log_file, "w", encoding="utf-8") as handle:
            handle.write(result.stdout)


def start_pi(board, program, output):
    """The node's program into ~/edgeist-cluster on the Pi, started in the background with a storage file of its own."""
    stop_pi(board)
    on_pi(board, f"mkdir -p ~/{PI_DIRECTORY} && rm -f ~/{PI_DIRECTORY}/{PI_PROGRAM} ~/{PI_DIRECTORY}/node.log")
    run([os.path.join(PI_TOOLS, "pi.sh"), "copy", program, PI_DIRECTORY], env=pi_environment(board), timeout=600, output=output)
    on_pi(board, f"cd ~/{PI_DIRECTORY} && mkdir -p $HOME/.local/state/edgeist && rm -f {PI_STORAGE} && "
                 f"(EDGEIST_STORAGE_FILE={PI_STORAGE} nohup ./{PI_PROGRAM} > node.log 2>&1 < /dev/null & echo $! > node.pid)")


def capture_pi(board, out, timeout):
    """The coordinator's log on the Pi, followed until a complete run (@tc begin ... @tc end) is in `out`."""
    merged = dict(os.environ)
    merged.update(pi_environment(board))
    follower = subprocess.Popen([os.path.join(PI_TOOLS, "pi.sh"), "ssh", f"tail -n +1 -F ~/{PI_DIRECTORY}/node.log"], cwd=ROOT, env=merged,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        with open(out, "wb") as handle:
            return capture(follower.stdout.fileno(), handle, timeout).complete
    finally:
        follower.terminate()
        follower.wait(timeout=30)


# --- PC side -------------------------------------------------------------------------------------


def tool(args):
    return os.path.join(ROOT, args.host_build, "examples", "train_compare", "edgeist-train-compare")


def export_and_train(args, scenario, work):
    case = os.path.join(work, "case")
    _, export_args = SCENARIOS[scenario]
    if not (args.reuse_case and os.path.exists(os.path.join(case, "pc_numpy.npz"))):
        run([sys.executable, os.path.join(HERE, "export_case.py"), *export_args, "--out", case, "--planner", tool(args)], timeout=1800,
            output=os.path.join(work, "export.txt"))
        run([sys.executable, os.path.join(HERE, "train_pc.py"), "--case", case], timeout=3600, output=os.path.join(work, "train_pc.txt"))
    return case


def compare(case, device_log, output):
    code, text = run([sys.executable, os.path.join(HERE, "compare.py"), "--case", case, "--device", device_log], timeout=600, output=output,
                     check=False)
    verdict = next((line for line in reversed(text.splitlines()) if line.startswith("Verdict")), "Verdict: none")
    loss = re.search(r"loss per step\s+([0-9.e+-]+)", text)
    return {"pass": code == 0, "verdict": verdict, "loss_per_step_abs": float(loss.group(1)) if loss else None}


NODE_LINE = re.compile(r"node (\d+): layers \[(\d+), (\d+)\), arena peak (\d+) bytes, model image (\d+) bytes, trainable image (\d+) bytes")


def read_bytes(path):
    with open(path, "rb") as handle:
        return handle.read()


def case_budget(board):
    return board.get("case_budget", CASE_BUDGETS.get(board_dir(board), 0))


def ram_budget(board, nodes=1):
    """RAM the board has for a node's arena, trainable image and tables in a cluster of `nodes` nodes."""
    if "ram_budget" in board:
        return board["ram_budget"]
    base = RAM_BUDGETS.get(board_dir(board), 0)
    return max(0, base - (nodes - 1) * PEER_RAM_BYTES.get(board_dir(board), 0)) if base else 0


def max_nodes(board):
    return board.get("max_nodes", MAX_NODES.get(board_dir(board), DEFAULT_MAX_NODES))


def divide(args, case, work, boards):
    """Chooses the boards that take part, orders them behind the coordinator and divides the layers so that the fullest board is least full.

    Writes the partition images into <case>/nodes. Returns the boards in node order and the
    boards left out, as (board, reason). Raises TestError when fewer than two boards remain.
    """
    missing = [board["name"] for board in boards if not case_budget(board) or not ram_budget(board)]
    if missing:
        raise TestError(f"no case_budget or ram_budget for {', '.join(missing)} in the lab file, and no default for its board")
    model, trainable = (read_bytes(os.path.join(case, name)) for name in ("model.hex", "model_trainable.hex"))
    recipe, dataset = (os.path.getsize(os.path.join(case, name)) for name in ("recipe.bin", "dataset.bin"))
    sizes = nodes.image_sizes(model, trainable)
    plans = nodes.plan_ranges(tool(args), case)
    members = list(boards)
    left_out = []

    def leave_out(board, reason):
        if args.all_boards and not board.get("monitor"):
            raise TestError(f"{board['name']} would be left out ({reason}), and --all-boards is given")
        members.remove(board)
        left_out.append((board, reason))
        log(f"{board['name']} left out: {reason}")

    def next_to_leave_out():
        # Never the coordinator; displays first, then the smallest board (RAM, flash), the later one of the lab file.
        count = len(members)
        return min(members[1:], key=lambda board: (not board.get("monitor"), ram_budget(board, count), case_budget(board), -members.index(board)))

    # Boards that cannot hold the connections of a cluster this large, the one that allows the fewest first.
    while len(members) > 2 and any(max_nodes(board) < len(members) for board in members[1:]):
        board = min(members[1:], key=lambda board: (max_nodes(board), -members.index(board)))
        leave_out(board, f"it can be in a cluster of {max_nodes(board)} nodes at most (sockets of its SDK)")
    for board in list(members[1:]):
        room = ram_budget(board, len(members))
        fill = nodes.best_worker_fill(sizes, case_budget(board), recipe, room, plans) if room > 0 else float("inf")
        if fill > 1.0:
            leave_out(board, f"too small for any part of the model (the smallest needs {fill:.1f} times its budget)")
    most = len(sizes.cuts) + 1
    while len(members) > max(most, 1):
        leave_out(next_to_leave_out(), f"the model can be divided into {most} parts at most")
    while True:
        if len(members) < 2:
            raise TestError("fewer than two boards can take part")
        budgets = [case_budget(board) for board in members]
        ram_budgets = [ram_budget(board, len(members)) for board in members]
        extras = [recipe + dataset] + [recipe] * (len(members) - 1)
        try:
            order, starts = nodes.fitting_order(sizes, budgets, extras, ram_budgets, plans)
            break
        except nodes.NodesError as error:
            log(str(error))
            if len(members) == 2:
                raise TestError(f"the case fits into no division of the boards: {error}") from error
            leave_out(next_to_leave_out(), "no division of the model fits with it")
    ordered = [members[index] for index in order]
    ends = starts[1:] + [sizes.layers]
    ram = [(plans.ram(first, last), ram_budgets[index]) for first, last, index in zip(starts, ends, order)]
    out = os.path.join(case, nodes.NODES_DIRECTORY)
    if os.path.isdir(out):
        shutil.rmtree(out)
    description = nodes.write_node_images(model, trainable, starts, out, [extras[index] for index in order], [budgets[index] for index in order],
                                          "the fullest board least full (flash and RAM)", ram)
    text = nodes.describe(description)
    lines = [f"node {entry['node']} = {board['name']}" for entry, board in zip(description["node_images"], ordered)]
    lines += [f"left out: {board['name']}: {reason}" for board, reason in left_out]
    with open(os.path.join(work, f"split_{len(ordered)}nodes.txt"), "w", encoding="utf-8") as handle:
        handle.write(text + "\n" + "\n".join(lines) + "\n")
    log("division: " + ", ".join(f"{board['name']} [{entry['first']},{entry['last']})" for entry, board in zip(description["node_images"], ordered)))
    return ordered, left_out


def host_cluster(args, case, work, count):
    """The case on an in-process cluster of its partition images: partitions, images and arena peak of every node."""
    out = os.path.join(work, f"host_{count}nodes.log")
    command = [tool(args), "--case", case, "--node-images", os.path.join(case, "nodes"), "--log", out]
    _, text = run(command, timeout=1800, output=os.path.join(work, f"host_{count}nodes.txt"))
    table = []
    for match in NODE_LINE.finditer(text):
        index, first, last, peak, model_bytes, trainable_bytes = (int(group) for group in match.groups())
        table.append({"node": index, "first": first, "last": last, "arena_peak": peak, "model_bytes": model_bytes, "trainable_bytes": trainable_bytes})
    if len(table) != count:
        raise TestError(f"the host run did not report {count} nodes:\n{text}")
    return out, table


# --- Boards ----------------------------------------------------------------------------------------


def arena_for(peak):
    """Arena of a node on the board: the host peak plus 15 % and 2 KiB, in whole KiB."""
    return nodes.firmware_arena(peak)


#: What a linker or an SDK says when a node does not fit into its board.
OVERFLOW_MARKERS = ("overflowed", "will not fit", "too small for binary")


def build_node(args, lab, board, node, peers, split, arena, case, work):
    """Configures and builds one node; returns its firmware (an ELF; on the Raspberry Pi its program), or None when it does not fit into the board.

    Every board has one build directory for all scenarios, <work-dir>/builds/<name>: the next
    scenario builds it again incrementally. The output of the build goes to
    <scenario>/node<k>_<name>.build.txt.
    """
    directory = os.path.join(os.path.abspath(args.work_dir), "builds", board["name"])
    output = os.path.join(work, f"node{node}_{board['name']}")
    name = board_dir(board)
    method = board["flash"]
    settings = {
        "EDGEIST_BOARD_APP": "train_compare",
        "EDGEIST_BOARD_CASE_DIR": case,
        "EDGEIST_BOARD_PEERS": peers,
        "EDGEIST_BOARD_NODE_INDEX": str(node),
        "EDGEIST_BOARD_SPLIT": ";".join(str(s) for s in split),
        "EDGEIST_BOARD_ARENA_BYTES": str(arena),
        "EDGEIST_BOARD_GATEWAY": board.get("gateway", lab["gateway"]),
        "EDGEIST_BOARD_NETMASK": board.get("netmask", lab.get("netmask", "255.255.255.0")),
    }
    defines = [f"-D{key}={value}" for key, value in settings.items()]
    if method in ESP_METHODS:
        # idf.py configures again only when a -D value differs from its cache, and the
        # partition image is chosen when it configures: a value of its own for every build.
        defines.append(f"-DEDGEIST_CLUSTER_TEST_BUILD={time.time_ns()}")
        code, text = run([esp_tool(board), *defines, "build"], env={"EDGEIST_ESP_BUILD_DIR": directory}, timeout=3600, output=output + ".build.txt",
                         check=False)
        configured = text
        firmware = os.path.join(directory, f"edgeist-{name}.elf")
    else:
        command = ["cmake", "--preset", f"{name}-release", "-B", directory, *defines]
        target = []
        if method == "pi":
            command += ["-DEDGEIST_BUILD_TESTS=OFF", "-DEDGEIST_BUILD_EXAMPLES=OFF"]
            target = ["--target", PI_PROGRAM]
        _, configured = run(command, timeout=600, output=output + ".configure.txt")
        if "embeds the partition image" not in configured:
            raise TestError(f"node {node} ({board['name']}) would embed the complete model image, see {output}.configure.txt")
        code, text = run(["cmake", "--build", directory, *target], timeout=1800, output=output + ".build.txt", check=False)
        firmware = os.path.join(directory, "boards", name, PI_PROGRAM if method == "pi" else f"edgeist-{name}.elf")
    if code != 0:
        if any(marker in text for marker in OVERFLOW_MARKERS):
            return None
        raise TestError(f"building node {node} ({board['name']}) failed, see {output}.build.txt")
    if "embeds the partition image" not in configured:
        raise TestError(f"node {node} ({board['name']}) would embed the complete model image, see {output}.build.txt")
    return firmware


MEMORY_LINE = re.compile(r"^\s*(\w+):\s+(\d+) B\s+(\d+) (KB|MB)\s+([0-9.]+)%", re.MULTILINE)
ESP_SIZE_LINE = re.compile(r"\.bin binary size (0x[0-9a-fA-F]+) bytes\. Smallest app partition is (0x[0-9a-fA-F]+) bytes")


def memory_use(build_output):
    """The memory regions of a linked node as its build printed them: name -> (used bytes, region bytes); an ESP board: its app partition."""
    regions = {}
    if os.path.exists(build_output):
        with open(build_output, encoding="utf-8", errors="replace") as handle:
            text = handle.read()
        for name, used, size, unit, _ in MEMORY_LINE.findall(text):
            regions[name] = (int(used), int(size) * (1024 if unit == "KB" else 1024 * 1024))
        for used, size in ESP_SIZE_LINE.findall(text):
            regions["app"] = (int(used, 16), int(size, 16))
    return regions


def flash(lab, board, firmware, work):
    """Puts a firmware on the board and starts it (the Raspberry Pi: copies the program and starts it)."""
    tools = lab["tools"]
    method = board["flash"]
    output = os.path.join(work, f"flash_{board['name']}.txt")
    quiet = ["-c", "gdb_port disabled", "-c", "tcl_port disabled", "-c", "telnet_port disabled"]
    if method == "openocd-stlink-dap":
        run([expand(tools["openocd_st"]), "-f", "interface/stlink-dap.cfg", "-c", f"adapter serial {board['serial']}", "-c", "transport select dapdirect_swd",
             "-f", board["target"], "-c", "adapter speed 200", *quiet, "-c", f"program {firmware} verify reset exit"], timeout=300, output=output)
    elif method == "openocd-stlink":
        run([expand(tools["openocd_st"]), "-f", "interface/stlink.cfg", "-c", f"adapter serial {board['serial']}", "-f", board["target"], *quiet,
             "-c", f"program {firmware} verify reset exit"], timeout=300, output=output)
    elif method == "n6-load":
        run([os.path.join(ROOT, "boards", "nucleo-n657x0-q", "tools", "n6_load.sh"), firmware],
            env={"OPENOCD": expand(tools["openocd_st"]), "N6_PROBE": board["serial"]}, timeout=300, output=output)
    elif method == "mcxn":
        run([expand(tools["pyocd_python"]), os.path.join(ROOT, "boards", "frdm-mcxn947", "tools", "mcxn_flash.py"), "flash", firmware],
            env={"MCXN_PROBE": board["serial"]}, timeout=600, output=output)
    elif method == "mcb":
        run([os.path.join(ROOT, "boards", "mcbstm32f200", "tools", "flash.sh"), firmware],
            env={"OPENOCD": expand(tools.get("openocd", "openocd")), "MCB_PROBE": board["serial"]}, timeout=300, output=output)
    elif method == "psoc":
        # The starter (Cortex-M33) and the firmware (Cortex-M55), each with its own addresses.
        images = [os.path.join(os.path.dirname(firmware), "starter", "edgeist-psoc-edge-starter.hex"), os.path.splitext(firmware)[0] + ".hex"]
        env = {"KITPROG3_SERIAL": board["serial"]} if board.get("serial") else {}
        if tools.get("mtb_progtools"):
            env["MTB_PROGTOOLS"] = expand(tools["mtb_progtools"])
        run([os.path.join(ROOT, "boards", "psoc-edge-e84-ai", "tools", "flash.sh"), *images], env=env, timeout=900, output=output)
    elif method in ESP_METHODS:
        # Flashes the build of `firmware` (idf.py builds it first: nothing to do) and starts it, on
        # the port whose chip has the board's MAC (esp_port).
        run([esp_tool(board), "-p", esp_port(board), "flash"], env={"EDGEIST_ESP_BUILD_DIR": os.path.dirname(firmware)}, timeout=1800, output=output)
    elif method == "pi":
        start_pi(board, firmware, output)
    elif method == "bouffalo":
        # The image for flash offset 0 beside the ELF; the firmware restarts into the boot ROM when its
        # port is closed at 1200 baud, and the script flashes through the ROM (boards/sipeed-m0s-dock/README.md).
        run([sys.executable, os.path.join(ROOT, "boards", "sipeed-m0s-dock", "tools", "flash.py"), os.path.splitext(firmware)[0] + ".flash.bin"],
            timeout=600, output=output)
    else:
        raise TestError(f"unknown flash method {method}")


def stop_ram_node(lab, board, work):
    """A NUCLEO-N657X0-Q in development boot: a reset stops what runs from RAM (the core waits in the boot ROM)."""
    run([expand(lab["tools"]["openocd_st"]), "-f", os.path.join(ROOT, "boards", "nucleo-n657x0-q", "tools", "n6_ram.cfg"), "-c", "n6_stop"],
        env={"N6_PROBE": board["serial"]}, timeout=120, output=os.path.join(work, f"stop_{board['name']}.txt"))


def quiesce(lab, board, work):
    """Stops an old node that flashing does not replace at once: one in RAM (N657), one on the Raspberry Pi."""
    if board["flash"] == "n6-load":
        stop_ram_node(lab, board, work)
    elif board["flash"] == "pi":
        stop_pi(board)


def default_firmware(board):
    """The board's default firmware: build/<board>-release (ESP boards: build/<board>), or the lab file's "default_build"."""
    name = board_dir(board)
    if board["flash"] in ESP_METHODS:
        return os.path.join(ROOT, board.get("default_build", os.path.join("build", name)), f"edgeist-{name}.elf")
    return os.path.join(ROOT, board.get("default_build", os.path.join("build", f"{name}-release")), "boards", name, f"edgeist-{name}.elf")


def restore(lab, board, work, state):
    """Puts the board's default firmware back; returns False when there is none to put."""
    method = board["flash"]
    if method == "n6-load":
        # Its node runs from RAM until a reset: stop it, so that it cannot join the next cluster.
        stop_ram_node(lab, board, work)
        log(f"{board['name']}: its node in RAM is stopped; its own firmware starts again in flash boot (BOOT1 back to 1-2, then RESET)")
    elif method == "pi":
        log(f"{board['name']}: stopping its node and removing ~/{PI_DIRECTORY} (the default firmware in ~/edgeist stays)")
        stop_pi(board)
        on_pi(board, f"rm -rf ~/{PI_DIRECTORY} {PI_STORAGE}", check=False)
    else:
        firmware = default_firmware(board)
        if not os.path.exists(firmware):
            log(f"{board['name']}: no default firmware at {os.path.relpath(firmware, ROOT)}: not restored")
            return False
        log(f"{board['name']}: default firmware ({os.path.relpath(firmware, ROOT)})")
        flash(lab, board, firmware, work)
    state[board["name"]] = "default"
    return True


# --- One scenario ------------------------------------------------------------------------------------


def run_scenario(args, lab, scenario, number, total, state):
    title, _ = SCENARIOS[scenario]
    work = os.path.abspath(os.path.join(args.work_dir, scenario))
    os.makedirs(work, exist_ok=True)
    result = {"scenario": scenario, "title": title, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    status(f"Test {number}/{total}: {title}")
    boards = lab["boards"]
    pis = []
    try:
        status(f"{title}: Modell erstellen, PC-Training")
        case = export_and_train(args, scenario, work)
        with open(os.path.join(case, "manifest.json"), encoding="utf-8") as handle:
            manifest = json.load(handle)
        result["model"] = {"description": manifest.get("description"), "parameters": manifest.get("parameters"),
                           "trainable_bytes": os.path.getsize(os.path.join(case, "model_trainable.hex")),
                           "model_bytes": os.path.getsize(os.path.join(case, "model.hex")), "dataset_bytes": os.path.getsize(os.path.join(case, "dataset.bin"))}

        # Local model on the device program (one device, host).
        local_log = os.path.join(work, "host_local.log")
        run([tool(args), "--case", case, "--log", local_log], timeout=1800, output=os.path.join(work, "host_local.txt"))
        result["host_local"] = compare(case, local_log, os.path.join(work, "compare_host_local.txt"))

        # Distributed: the boards that can take part. Every board holds the partition image of its
        # layers; the division fills the fullest board least (split_case.py --budgets). A board
        # whose node does not link after all (its budgets are too large) is left out, and the
        # division is made again without it.
        pool = list(boards)
        not_linked = []
        while True:
            status(f"{title}: Aufteilung auf bis zu {len(pool)} Boards")
            members, left_out = divide(args, case, work, pool)
            if left_out:
                status(f"{title}: ohne {', '.join(board['name'] for board, _ in left_out)}")
            status(f"{title}: PC-Cluster, {len(members)} Knoten")
            host_log, table = host_cluster(args, case, work, len(members))
            peers = ";".join(f"{b['ip']}:{lab['port']}" for b in members)
            split = [entry["first"] for entry in table[1:]]
            firmware = [None] * len(members)
            too_big = None
            # The displays first: they are the boards that are most likely too small.
            for node in sorted(range(len(members)), key=lambda index: not members[index].get("monitor")):
                board = members[node]
                log(f"build node {node} {board['name']} ({board_dir(board)})")
                built = build_node(args, lab, board, node, peers, split, arena_for(table[node]["arena_peak"]), case, work)
                if built is None:
                    too_big = (node, board)
                    break
                firmware[node] = built
            if too_big is None:
                break
            node, board = too_big
            if node == 0 or (args.all_boards and not board.get("monitor")):
                raise TestError(f"node {node} does not fit into {board['name']}")
            status(f"{title}: zu groß für {board['name']}" + (", zeigt nur den Status" if board.get("monitor") else ""))
            pool.remove(board)
            not_linked.append((board, "its node did not link (memory overflowed: check its case_budget and ram_budget)"))
        left_out = not_linked + left_out
        result["left_out"] = [{"board": board["name"], "reason": reason} for board, reason in left_out]
        result["nodes"] = [{"board": board["name"], **entry, "arena": arena_for(entry["arena_peak"]),
                            "memory": memory_use(os.path.join(work, f"node{entry['node']}_{board['name']}.build.txt"))}
                           for board, entry in zip(members, table)]
        result["host_cluster"] = compare(case, host_log, os.path.join(work, "compare_host_cluster.txt"))
        status(f"{title}: PC lokal {'PASS' if result['host_local']['pass'] else 'FAIL'}, PC verteilt {'PASS' if result['host_cluster']['pass'] else 'FAIL'}")
        if args.build_only:
            # Every node is linked for its board; no board is touched.
            for entry in result["nodes"]:
                regions = ", ".join(f"{name} {used}/{size} B" for name, (used, size) in entry["memory"].items() if used)
                log(f"node {entry['node']} {entry['board']}: layers [{entry['first']}, {entry['last']}), arena {entry['arena']} B, {regions or 'no memory report'}")
            result["pass"] = result["host_local"]["pass"] and result["host_cluster"]["pass"]
            result["boards"] = {"pass": None, "verdict": "not run (--build-only)", "loss_per_step_abs": None}
            raise BuildOnly()

        for board in members:
            if board["flash"] == "pi":
                check_pi(board)
        # Boards without a node: a display keeps its default firmware, another board that still
        # runs a node of an earlier scenario gets its default firmware back.
        for board in boards:
            if board in members:
                continue
            if board.get("monitor") and not args.keep_monitor and state.get(board["name"]) != "default":
                restore(lab, board, work, state)
            elif not board.get("monitor") and state.get(board["name"]) == "node":
                restore(lab, board, work, state)

        # The coordinator's board first gets its default firmware (on the Pi: its node is stopped).
        # Every node connects to the nodes with a lower index, and a node that one of them
        # answers with the hello of another cluster gives up for good (lwip_tcp, posix_tcp). The
        # workers are flashed in the order of their index, so the only old node a new worker can
        # meet is the coordinator: on 2026-11-23 the NUCLEO-H563ZI still ran the coordinator of a
        # five-node cluster after a power-on, waiting for its workers, and all new workers stopped.
        coordinator = members[0]
        if state.get(coordinator["name"]) != "default":
            log(f"{coordinator['name']}: default firmware first, so that no old coordinator answers the new workers")
            restore(lab, coordinator, work, state)
        # An old node in RAM (N657) or on the Pi stays up while the boards in front of it are flashed,
        # and joins their new cluster when it has the same peer table: stop it first.
        for board in members[1:]:
            quiesce(lab, board, work)

        # Flash: workers first, then the coordinator while its console is captured.
        status(f"{title}: {len(members)} Boards flashen")
        pis = [board for board in members if board["flash"] == "pi"]
        for node, (board, built) in list(enumerate(zip(members, firmware)))[1:]:
            log(f"flash node {node} {board['name']}")
            state[board["name"]] = "node"
            flash(lab, board, built, work)
        board_log = os.path.join(work, "board.log")
        if os.path.exists(board_log):
            os.remove(board_log)
        state[coordinator["name"]] = "node"
        if coordinator["flash"] == "pi":
            log(f"flash node 0 {coordinator['name']} (coordinator)")
            flash(lab, coordinator, firmware[0], work)
            status(f"{title}: läuft auf {len(members)} Boards")
            complete = capture_pi(coordinator, board_log, args.board_timeout)
        else:
            capture_process = subprocess.Popen([sys.executable, os.path.join(HERE, "capture_log.py"), "--port", console_port(coordinator), "--out", board_log,
                                                "--timeout", str(args.board_timeout), "--quiet"], cwd=ROOT)
            time.sleep(1.0)
            log(f"flash node 0 {coordinator['name']} (coordinator)")
            flash(lab, coordinator, firmware[0], work)
            status(f"{title}: läuft auf {len(members)} Boards")
            capture_process.wait(timeout=args.board_timeout + 60)
            complete = capture_process.returncode == 0
        if not complete or not os.path.exists(board_log):
            raise TestError("no complete log from the coordinator (see its console)")
        result["boards"] = compare(case, board_log, os.path.join(work, "compare_boards.txt"))
        verdict = "PASS" if result["boards"]["pass"] else "FAIL"
        loss = result["boards"]["loss_per_step_abs"]
        status(f"{title}: Boards {verdict}" + (f", Verlust ±{loss:.1e}" if loss is not None else ""))
        result["pass"] = result["host_local"]["pass"] and result["host_cluster"]["pass"] and result["boards"]["pass"]
    except BuildOnly:
        status(f"{title}: Firmware aller Knoten gebaut, Boards nicht angefasst")
    except TestError as error:
        result["pass"] = False
        result["error"] = str(error)
        status(f"{title}: FAIL ({str(error).splitlines()[0][:60]})")
    finally:
        # The nodes on a Raspberry Pi end with the scenario; their logs stay.
        for board in pis:
            try:
                stop_pi(board, os.path.join(work, f"pi_{board['name']}.log"))
            except TestError as error:
                log(f"{board['name']}: {error}")
    result["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(work, "result.json"), "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
    return result


def summary_table(results):
    lines = ["| Szenario | Knoten | Ausgelassen | PC lokal | PC verteilt | Boards | max. Verlustabw. |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for result in results:
        members = ", ".join(f"{entry['board']} [{entry['first']},{entry['last']})" for entry in result.get("nodes", [])) or result.get("error", "-")[:60]
        left = ", ".join(entry["board"] for entry in result.get("left_out", [])) or "-"
        cell = lambda key: ("-" if result[key]["pass"] is None else "PASS" if result[key]["pass"] else "FAIL") if key in result else "-"  # noqa: E731
        loss = result.get("boards", {}).get("loss_per_step_abs")
        lines.append(f"| {result['title']} | {members} | {left} | {cell('host_local')} | {cell('host_cluster')} | {cell('boards')} | "
                     f"{'-' if loss is None else f'{loss:.1e}'} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenario", default="all", help="one of " + ", ".join(SCENARIOS) + ", a comma-separated list, or 'all'")
    parser.add_argument("--lab", default=os.path.join(HERE, "lab_5boards.json"))
    parser.add_argument("--skip", action="append", default=[], help="boards of the lab file to leave out, by name: a comma-separated list (repeatable)")
    parser.add_argument("--subnet", help="move every address of the lab file into this /24 network, e.g. 10.42.1 (host numbers stay)")
    parser.add_argument("--gateway", help="the gateway of the boards (default: that of the lab file, moved by --subnet)")
    parser.add_argument("--all-boards", action="store_true", help="fail instead of leaving a board out of a scenario (displays excepted)")
    parser.add_argument("--host-build", default="build/host-release", help="host build directory with edgeist-train-compare")
    parser.add_argument("--board-timeout", type=int, default=1200, help="seconds to wait for the coordinator's log")
    parser.add_argument("--reuse-case", action="store_true", help="keep an exported case and its PC training")
    parser.add_argument("--keep-monitor", action="store_true", help="do not reflash a display board with its default firmware")
    parser.add_argument("--keep", action="store_true", help="leave the nodes of the last scenario on the boards (no default firmware afterwards)")
    parser.add_argument("--build-only", action="store_true", help="stop after the firmware of every node is built: no board is flashed")
    parser.add_argument("--no-address-check", dest="address_check", action="store_false",
                        help="do not check before the first scenario that no other device answers on a board's address")
    parser.add_argument("--work-dir", default=os.path.join(ROOT, "build", "cluster_tests"),
                        help="directory of the results: <dir>/<scenario>/, <dir>/builds/<board>/ and <dir>/summary.md (default build/cluster_tests)")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        for name, (title, export_args) in SCENARIOS.items():
            print(f"{name:14} {title:38} {' '.join(export_args)}")
        return 0
    global SEND_STATUS  # pylint: disable=global-statement
    SEND_STATUS = not args.build_only
    names = list(SCENARIOS) if args.scenario == "all" else args.scenario.split(",")
    unknown = [name for name in names if name not in SCENARIOS]
    if unknown:
        parser.error(f"unknown scenario {', '.join(unknown)}")
    with open(args.lab, encoding="utf-8") as handle:
        lab = json.load(handle)
    skipped = {name for value in args.skip for name in value.split(",") if name}
    unknown = skipped - {board.get("name") for board in lab.get("boards", [])}
    if unknown:
        parser.error(f"--skip: no board {', '.join(sorted(unknown))} in {args.lab}")
    lab["boards"] = [board for board in lab.get("boards", []) if board.get("name") not in skipped]
    try:
        check_lab(lab)
        if args.subnet:
            move_to_subnet(lab, args.subnet, args.gateway)
        elif args.gateway:
            lab["gateway"] = args.gateway
        for board in lab["boards"]:
            if board["flash"] == "pi" and board["ip"] == "auto":
                try:
                    found = pi_addresses(board)
                except TestError as error:
                    if not args.build_only:
                        raise
                    # Only the peer tables of the builds hold it, and they are not flashed.
                    log(f"{error}; --build-only: its address in the builds is 0.0.0.0")
                    found = ["0.0.0.0"]
                if not found:
                    raise TestError(f"the Raspberry Pi {board['name']} has no IPv4 address")
                board["ip"] = found[0]
                log(f"{board['name']}: address {board['ip']}")
        if args.address_check and not args.build_only:
            check_addresses(lab, args.lab)
    except TestError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    log("boards: " + ", ".join(f"{board['name']} {board['ip']}" for board in lab["boards"]) + f"; gateway {lab['gateway']}")
    state = {}
    results = []
    try:
        for number, name in enumerate(names, 1):
            results.append(run_scenario(args, lab, name, number, len(names), state))
    finally:
        if not args.keep and not args.build_only:
            # Every board that ran a node gets its default firmware back.
            for board in lab["boards"]:
                if state.get(board["name"]) == "node":
                    try:
                        restore(lab, board, os.path.abspath(args.work_dir), state)
                    except TestError as error:
                        log(f"{board['name']}: default firmware not restored: {str(error).splitlines()[0]}")
    summary = summary_table(results)
    os.makedirs(args.work_dir, exist_ok=True)
    with open(os.path.join(args.work_dir, "summary.md"), "w", encoding="utf-8") as handle:
        handle.write(summary + "\n")
    print(summary)
    passed = sum(1 for result in results if result.get("pass"))
    status(f"== Alle Tests: {passed}/{len(results)} PASS" + (" (nur gebaut)" if args.build_only else ""))
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
