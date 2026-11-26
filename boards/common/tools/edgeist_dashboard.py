#!/usr/bin/env python3
"""Dashboard of the Edgeist lab in the browser: the nodes in the network, the model, who computes what.

    python3 boards/common/tools/edgeist_dashboard.py                 # then open http://127.0.0.1:8090
    python3 boards/common/tools/edgeist_dashboard.py --bind 0.0.0.0  # also for other computers (a projector)
    python3 boards/common/tools/edgeist_dashboard.py --model m.hex --trainable t.hex   # show another model

It shows, every second:

* Nodes: every board that announces itself (UDP 7007, as net_discover.py lists them), by link
  (Ethernet or WLAN, with the signal strength), address, DHCP or static, uptime; the boards of
  the lab files that are on a USB port of this PC (by their probe's serial number or their
  serial port), also when they are not in the network; this PC and its interfaces.
* The model: its layers (from the model file, nmcm_common's reader), which node computes which
  layers, which layers are frozen (only inference) and which are retrained.
* The run: the phase, the loss of every epoch, the accuracy before and after per class, the
  timing, the single-process check, from the state file of examples/showcase/run.py
  (default build/showcase/run/state.json).
* The status lines that go through the network (UDP 7010), and what the displays of the
  MCBSTM32F200 and the Heltec WiFi Kit 8 show: the classes the models recognise, which come
  on the same port as results.

Standard library only (and numpy for the model file, through nmcm_common of this repository).
The page has no external resources: it works without internet in the lab. Other programs can
listen to UDP 7007 and 7010 at the same time (SO_REUSEPORT).
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import lab_file  # noqa: E402  (a lab file with the probe serials and addresses of this lab laid over it)
import net_status  # noqa: E402  (what a result line is, and the rows a display makes of results)
from net_discover import parse  # noqa: E402

ANNOUNCE_PORT = 7007
STATUS_PORT = 7010
PAGE = os.path.join(HERE, "dashboard", "index.html")
#: Board names in announcements that are not the directory of the board in upper case.
ANNOUNCED_AS = {"KIT_PSE84_AI": "psoc-edge-e84-ai", "RPI-ZERO-W": "raspberry-pi-zero-w"}
#: USB debug probes and serial adapters of the lab: vendor:product -> what it is.
USB_KINDS = {
    "0483:374b": "ST-LINK/V2-1", "0483:374e": "STLINK-V3", "0483:3754": "STLINK-V3", "0483:3753": "STLINK-V3",
    "1fc9:0143": "MCU-Link", "c251:2723": "ULINK-ME", "04b4:f155": "KitProg3",
    "10c4:ea60": "CP210x (ESP board)", "1a86:7523": "CH340 (ESP board)", "303a:1001": "ESP USB-Serial/JTAG",
}


class Lab:
    """What this dashboard knows: announcements, status lines, the USB bus; updated by threads."""

    def __init__(self, lab_files: list[str]) -> None:
        self.lock = threading.Lock()
        self.announced: dict[str, dict] = {}
        self.status_lines: collections.deque = collections.deque(maxlen=100)
        self.results: dict[tuple[str, str], dict] = {}  # (sender, stream) -> the newest result of the stream
        self.boards: list[dict] = []
        for path in lab_files:
            try:
                entries = lab_file.load(path).get("boards", [])
            except (OSError, ValueError) as error:
                print(f"lab file {path}: {error}", file=sys.stderr)
                continue
            for entry in entries:
                if not any(known["name"] == entry.get("name") for known in self.boards):
                    self.boards.append(entry)

    # --- Network -----------------------------------------------------------------------------------

    def listen(self, port: int, handler) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        sock.bind(("", port))
        while True:
            data, sender = sock.recvfrom(1024)
            with self.lock:
                handler(data, sender[0])

    def on_announcement(self, data: bytes, sender: str) -> None:
        info = parse(data.decode("ascii", "replace"))
        if not info or "board" not in info:
            return
        info.setdefault("ip", sender)
        key = info.get("mac") or f"{info['board']}@{info['ip']}"
        previous = self.announced.get(key, {})
        info["first_seen"] = previous.get("first_seen", time.time())
        info["last_seen"] = time.time()
        info["count"] = previous.get("count", 0) + 1
        self.announced[key] = info

    def on_status(self, data: bytes, sender: str) -> None:
        """A datagram of the status port: its results (what the displays show) are kept by stream, its other
        lines are status lines."""
        now = time.time()
        lines = []
        for line in data.decode("utf-8", "replace").splitlines():
            result = net_status.parse_result(line)
            if result is None:
                lines.append(line)
            else:
                key = (sender, result["stream"])
                self.results[key] = dict(result, **{"from": sender, "time": now, "since": self.results.get(key, {}).get("since", now)})
        text = "\n".join(lines).strip()
        if text:
            self.status_lines.append({"time": now, "from": sender, "text": text})

    def display(self, now: float | None = None) -> dict:
        """What a display of the network shows now: the results heard of within the last ten seconds, in the
        order their streams appeared, and the rows a display makes of them. Call with the lock held."""
        now = time.time() if now is None else now
        for key in [key for key, result in self.results.items() if now - result["time"] > net_status.RESULT_TIMEOUT_SECONDS]:
            del self.results[key]
        results = sorted(self.results.values(), key=lambda result: result["since"])
        return {"results": [dict(result, age=now - result["time"]) for result in results], "rows": net_status.display_rows(results)}

    # --- USB ---------------------------------------------------------------------------------------

    @staticmethod
    def usb_devices() -> list[dict]:
        devices = []
        for path in glob.glob("/sys/bus/usb/devices/*"):
            def read(name: str) -> str:
                try:
                    with open(os.path.join(path, name), encoding="ascii", errors="replace") as handle:
                        return handle.read().strip()
                except OSError:
                    return ""
            vendor, product = read("idVendor"), read("idProduct")
            kind = USB_KINDS.get(f"{vendor}:{product}")
            if kind:
                devices.append({"kind": kind, "id": f"{vendor}:{product}", "serial": read("serial"), "product": read("product")})
        return devices

    @staticmethod
    def serial_ports() -> list[str]:
        return sorted(glob.glob("/dev/serial/by-id/*"))


def pc_interfaces() -> list[dict]:
    interfaces = []
    try:
        text = subprocess.run(["ip", "-o", "-4", "addr", "show"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return interfaces
    for line in text.splitlines():
        match = re.search(r"^\d+:\s+(\S+)\s+inet\s+([0-9.]+)/(\d+)", line)
        if match and match.group(1) != "lo":
            name = match.group(1)
            interfaces.append({"name": name, "ip": match.group(2), "prefix": int(match.group(3)),
                               "link": "wlan" if name.startswith(("wl", "wlan")) else "ethernet"})
    return interfaces


# --- Model -----------------------------------------------------------------------------------------------

_MODEL_CACHE: dict[tuple, dict] = {}


def describe_model(model_path: str, trainable_path: str, names: list[str] | None = None) -> dict | None:
    """The layers of a model file: kind, parameters frozen and trainable, and their names from the showcase."""
    try:
        key = (model_path, os.path.getmtime(model_path), trainable_path, os.path.getmtime(trainable_path))
    except OSError:
        return None
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    try:
        sys.path.insert(0, os.path.join(ROOT, "nmcm", "common"))
        from nmcm_common.nmcf.reader import read_model  # pylint: disable=import-outside-toplevel

        with open(model_path, "rb") as model, open(trainable_path, "rb") as trainable:
            decoded = read_model(model.read(), trainable.read())
    except Exception as error:  # noqa: BLE001  (a model the reader does not know: show what is there)
        return {"error": f"{type(error).__name__}: {error}", "layers": []}

    def count(array) -> int:
        return int(array.size) if array is not None else 0

    layers = []
    for layer in decoded.layers:
        trainable = count(layer.weights_trainable) + count(layer.bias_trainable)
        frozen = count(layer.weights_frozen) + count(layer.bias_frozen)
        entry = {"index": layer.index, "kind": layer.kind, "trainable": trainable, "frozen": frozen}
        if names and layer.index < len(names):
            entry["name"] = names[layer.index]
        layers.append(entry)
    description = {"source": os.path.relpath(model_path, ROOT), "layers": layers, "model_bytes": decoded.model_bytes,
                   "trainable_bytes": decoded.trainable_bytes}
    _MODEL_CACHE.clear()
    _MODEL_CACHE[key] = description
    return description


# --- State of the page -----------------------------------------------------------------------------------


def read_run_state(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def snapshot(lab: Lab, args) -> dict:
    now = time.time()
    run = read_run_state(args.state)
    with lab.lock:
        announced = [dict(info) for info in lab.announced.values()]
        status_lines = list(lab.status_lines)
        display = lab.display(now)
    usb = Lab.usb_devices()
    ports = Lab.serial_ports()
    usb_serials = {device["serial"] for device in usb if device["serial"]}
    run_nodes = {node["name"]: node for node in (run or {}).get("nodes", [])}

    boards = []
    matched = set()
    for entry in lab.boards:
        directory = entry.get("board") or entry.get("preset", "")
        console = entry.get("console", "")
        on_usb = bool(entry.get("serial") and (entry["serial"] in usb_serials or any(entry["serial"] in port for port in ports)))
        on_usb = on_usb or bool(console and (glob.glob(console) if glob.has_magic(console) else os.path.exists(console)))
        candidates = [info for info in announced if ANNOUNCED_AS.get(info["board"], info["board"].lower()) == directory]
        info = max(candidates, key=lambda item: item["last_seen"], default=None)
        for candidate in candidates:
            matched.add(id(candidate))
        flash = entry.get("flash", "")
        expected_link = "wlan" if flash in ("psoc", "pi", "esp-idf", "esp8266") else "ethernet"
        board = {"name": entry["name"], "board": directory, "monitor": bool(entry.get("monitor")), "usb": on_usb,
                 "link": (info or {}).get("link", expected_link), "expected_link": expected_link}
        if info:
            board.update(ip=info.get("ip"), via=info.get("via"), rssi=info.get("rssi"), uptime=info.get("uptime"), mac=info.get("mac"),
                         age=now - info["last_seen"], announcements=info["count"])
        board["online"] = bool(info and now - info["last_seen"] < 12)
        node = run_nodes.get(entry["name"])
        if node:
            board.update(node=node["index"], layers=node.get("layers"), role=node.get("role"))
        boards.append(board)
    for info in announced:
        if id(info) not in matched:
            # A bridge between the Ethernet and a WLAN (boards/esp32-poe-iso) is not a node: no lab file names it.
            bridge = info.get("link") == "bridge"
            boards.append({"name": info["board"].lower(), "board": info["board"], "usb": False, "link": info.get("link", "ethernet"),
                           "ip": info.get("ip"), "via": info.get("via"), "rssi": info.get("rssi"), "uptime": info.get("uptime"),
                           "wlan": info.get("wlan"), "stations": info.get("stations"),
                           "age": now - info["last_seen"], "online": now - info["last_seen"] < 12, "unknown": not bridge})

    model = None
    names = None
    model_path, trainable_path = args.model, args.trainable
    if run and not model_path:
        directory = run.get("showcase", {}).get("directory")
        if directory:
            model_path, trainable_path = os.path.join(directory, "model.hex"), os.path.join(directory, "model_trainable.hex")
        names = [layer.get("name") for layer in run.get("showcase", {}).get("layers", [])]
    if model_path and trainable_path:
        model = describe_model(model_path, trainable_path, names)
    if run:
        run = dict(run, log=run.get("log", [])[-40:], age=now - run.get("updated", now))
    return {"now": now, "pc": {"hostname": socket.gethostname(), "interfaces": pc_interfaces(), "node": run_nodes.get("PC")},
            "boards": boards, "usb": usb, "run": run, "model": model, "status_lines": status_lines[-40:], "display": display}


class Handler(BaseHTTPRequestHandler):
    lab: Lab
    args: argparse.Namespace

    def do_GET(self) -> None:  # noqa: N802  (http.server's name)
        if self.path in ("/", "/index.html"):
            with open(PAGE, "rb") as handle:
                self.reply(200, "text/html; charset=utf-8", handle.read())
        elif self.path.startswith("/api/state"):
            self.reply(200, "application/json", json.dumps(snapshot(self.lab, self.args)).encode("utf-8"))
        else:
            self.reply(404, "text/plain", b"not found")

    def reply(self, code: int, content_type: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args) -> None:  # quiet: one request per second
        return


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8090, help="HTTP port (default 8090)")
    parser.add_argument("--bind", default="127.0.0.1", help="address to serve on (default 127.0.0.1: this PC only; 0.0.0.0: the network too)")
    parser.add_argument("--lab", action="append", help="lab files with the boards (default: examples/train_compare/lab_mixed.json and lab_5boards.json)")
    parser.add_argument("--state", default=os.path.join(ROOT, "build", "showcase", "run", "state.json"), help="state file of examples/showcase/run.py")
    parser.add_argument("--model", help="a model to show (default: the one of the showcase run)")
    parser.add_argument("--trainable", help="its trainable image")
    args = parser.parse_args()
    if bool(args.model) != bool(args.trainable):
        parser.error("--model and --trainable go together")
    labs = args.lab or [os.path.join(ROOT, "examples", "train_compare", name) for name in ("lab_mixed.json", "lab_5boards.json")]
    lab = Lab(labs)
    for port, handler in ((ANNOUNCE_PORT, lab.on_announcement), (STATUS_PORT, lab.on_status)):
        threading.Thread(target=lab.listen, args=(port, handler), daemon=True).start()
    Handler.lab, Handler.args = lab, args
    server = ThreadingHTTPServer((args.bind, args.port), Handler)
    print(f"Edgeist dashboard on http://{'127.0.0.1' if args.bind == '0.0.0.0' else args.bind}:{args.port}/ "
          f"(lab files: {', '.join(os.path.relpath(path, ROOT) for path in labs)}; run state: {os.path.relpath(args.state, ROOT)})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
