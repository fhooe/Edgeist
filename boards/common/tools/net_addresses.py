#!/usr/bin/env python3
"""Who answers on an IPv4 address of this PC's networks: checks the fixed addresses of a cluster
before its boards are flashed, and finds free ones for a lab file.

    net_addresses.py check <address>...         who answers on each address
    net_addresses.py check --lab <lab file>     the addresses of a lab file (examples/train_compare)
    net_addresses.py free 10.42.1 [--count 5]   free addresses of 10.42.1.0/24, from .250 downwards

Two devices with the same address break a cluster in a way that looks like a fault of its
transport: the session starts, then a frame to that address goes to the other device and never
arrives. In a network whose DHCP server hands out the whole range an address that was free
yesterday can be taken today (2026-11-23: three of the five fixed addresses of
lab_5boards.json answered with the MAC addresses of other devices).

Without root rights the script sends no ARP request of its own. It pings every address and reads
the kernel's neighbour table (``ip neigh``) until the entry has settled: REACHABLE with the MAC
address that answered (also for a device that ignores pings: the kernel's ARP request is answered
all the same), FAILED after the kernel's own broadcast request went unanswered. An older entry
(STALE) is first checked with unicast requests to its MAC address, so a check takes up to 15
seconds, for all addresses at the same time. Meanwhile the script listens for the announcements of
the boards (UDP 7007, ``net_discover.py``), which carry their MAC addresses: an address held by a
board of the run is no conflict.
"""
from __future__ import annotations

import argparse
import json
import re
import socket
import subprocess
import sys
import time

import lab_file  # the lab file with what only this lab knows laid over it

ANNOUNCE_PORT = 7007
#: The derived MAC addresses of the boards (boards/common/include/edgeist_net.h).
EDGEIST_MAC_PREFIX = "02:ed:"
SETTLE_SECONDS = 15.0
#: Boards announce themselves every 5 s: an unknown MAC address is only judged after this long.
LISTEN_SECONDS = 6.0


def _ip_json(*args: str) -> list:
    result = subprocess.run(["ip", "-j", *args], capture_output=True, text=True, check=False)
    if result.returncode != 0 or not result.stdout.strip():
        return []
    return json.loads(result.stdout)


def route_kind(address: str) -> str:
    """'link' for an address in a network of this PC, 'local' for one of this PC's own, 'routed'
    for one behind a router (or without a route): only 'link' addresses can be checked."""
    routes = _ip_json("route", "get", address)
    if not routes:
        return "routed"
    if routes[0].get("type") == "local":
        return "local"
    return "routed" if routes[0].get("gateway") else "link"


def esptool_mac(text: str) -> str | None:
    """The MAC address in the output of `esptool read-mac`, in lower case, or None. A chip that also
    has an 802.15.4 radio (ESP32-C6) prints its 8-byte address as "MAC:" and the 6-byte one, which
    its WLAN uses and the lab files name, as "BASE MAC:"."""
    six = r"((?:[0-9a-f]{2}:){5}[0-9a-f]{2})(?![0-9a-f:])"
    found = re.findall(r"BASE MAC:\s*" + six, text, re.IGNORECASE) or re.findall(r"(?<![A-Z_] )\bMAC:\s*" + six, text, re.IGNORECASE)
    return found[0].lower() if found else None


#: Boards whose board_name() is not their directory's name in capitals.
ANNOUNCED_NAMES = {"psoc-edge-e84-ai": "KIT_PSE84_AI", "raspberry-pi-zero-w": "RPI-ZERO-W"}


def normal(name: str) -> str:
    """A board's name as it announces itself (NUCLEO-H563ZI) or as its directory (nucleo-h563zi),
    in one spelling."""
    name = ANNOUNCED_NAMES.get(name, name)
    return name.lower().replace("_", "-")


class Announcements:
    """The boards that announce themselves while it is open: MAC address -> announced fields."""

    def __init__(self) -> None:
        self.boards: dict[str, dict] = {}
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):  # next to net_discover.py and the dashboard
            self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        try:
            self._socket.bind(("", ANNOUNCE_PORT))
        except OSError:
            self._socket.close()
            raise
        self._socket.setblocking(False)

    def poll(self) -> None:
        while True:
            try:
                data, sender = self._socket.recvfrom(2048)
            except (BlockingIOError, InterruptedError):
                return
            fields = data.decode("utf-8", "replace").split()
            if fields and fields[0] == "edgeist":
                info = dict(field.split("=", 1) for field in fields[1:] if "=" in field)
                info.setdefault("ip", sender[0])
                if info.get("mac"):
                    self.boards[info["mac"].lower()] = info

    def close(self) -> None:
        self._socket.close()


def probe(addresses: list[str], seconds: float = SETTLE_SECONDS, announcements: Announcements | None = None) -> dict[str, str | None]:
    """address -> the MAC address that answers on it, None when nobody does, '?' when the kernel had
    not settled its entry within `seconds`. For addresses of this PC's networks (route_kind 'link')."""
    answers: dict[str, str | None] = {}
    pings: dict[str, subprocess.Popen] = {}
    replied: set[str] = set()
    broadcast: set[str] = set()  # the kernel asked the whole network (INCOMPLETE) since the first ping
    deadline = time.monotonic() + seconds
    try:
        while True:
            # The table first: a new ping turns a FAILED entry into INCOMPLETE again at once.
            table = {entry.get("dst"): entry for entry in _ip_json("-4", "neigh", "show")}
            for address in addresses:
                if address in answers:
                    continue
                ping = pings.get(address)
                if ping is not None and ping.poll() == 0:
                    replied.add(address)
                entry = table.get(address, {})
                states = set(entry.get("state", []))
                mac = entry.get("lladdr")
                if "INCOMPLETE" in states:
                    broadcast.add(address)
                if mac and (address in replied or states & {"REACHABLE", "PERMANENT", "NOARP"}):
                    answers[address] = mac.lower()
                elif "FAILED" in states and address in broadcast:
                    # Not after the unicast requests to an older entry's MAC address: another
                    # device may hold the address now, and only the broadcast request finds it.
                    answers[address] = None
                elif ping is None or ping.poll() is not None:
                    # One ping a second keeps the kernel's neighbour entry moving.
                    pings[address] = subprocess.Popen(["ping", "-n", "-q", "-c", "1", "-W", "1", address],
                                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if announcements is not None:
                announcements.poll()
            if len(answers) == len(addresses) or time.monotonic() >= deadline:
                break
            time.sleep(0.25)
    finally:
        for ping in pings.values():
            if ping.poll() is None:
                ping.kill()
                ping.wait()
    for address in addresses:
        answers.setdefault(address, "?")
    return answers


def survey(addresses: list[str], seconds: float = SETTLE_SECONDS) -> tuple[dict[str, dict], str | None]:
    """address -> {"route": route_kind, "mac": MAC address, None (free) or '?', "board": the name
    of the board that announced this MAC address, or None}, and a note when the boards could not
    be heard."""
    start = time.monotonic()
    result = {address: {"route": route_kind(address), "mac": None, "board": None} for address in dict.fromkeys(addresses)}
    note = None
    try:
        heard: Announcements | None = Announcements()
    except OSError as error:
        heard = None
        note = f"the announcements of the boards (UDP {ANNOUNCE_PORT}) cannot be heard ({error}): every MAC address counts as another device's"
    try:
        links = [address for address, entry in result.items() if entry["route"] == "link"]
        answers = probe(links, seconds, heard)
        if heard is not None and any(mac not in (None, "?") and mac not in heard.boards for mac in answers.values()):
            while time.monotonic() - start < LISTEN_SECONDS:
                heard.poll()
                time.sleep(0.2)
            heard.poll()
        for address, mac in answers.items():
            result[address]["mac"] = mac
            if heard is not None and mac in heard.boards:
                result[address]["board"] = heard.boards[mac].get("board")
    finally:
        if heard is not None:
            heard.close()
    return result, note


def check(planned: dict[str, str], seconds: float = SETTLE_SECONDS) -> tuple[list[str], list[str]]:
    """planned: address -> the directory (boards/<directory>) of the board that gets it, e.g.
    {"10.42.1.240": "nucleo-h563zi"}. Returns the conflicts and the notes, one line each."""
    found, note = survey(list(planned), seconds)
    problems, notes = [], [note] if note else []
    taking_part = {normal(board) for board in planned.values()}
    for address, board in planned.items():
        entry = found[address]
        mac, holder = entry["mac"], entry["board"]
        if entry["route"] == "local":
            problems.append(f"{address} ({board}) is an address of this PC")
        elif entry["route"] == "routed":
            notes.append(f"{address} ({board}) is not in a network of this PC: not checked")
        elif mac == "?":
            notes.append(f"{address} ({board}): no clear answer within {seconds:.0f} s")
        elif mac is None or (holder and normal(holder) == normal(board)):
            continue  # free, or the board itself holds it
        elif holder and normal(holder) in taking_part:
            notes.append(f"{address} ({board}) is held by {holder}, which takes part: flashed, it takes its own address")
        elif holder:
            problems.append(f"{address} ({board}) is taken by the board {holder} ({mac}), which does not take part")
        elif mac.startswith(EDGEIST_MAC_PREFIX):
            notes.append(f"{address} ({board}) answers with {mac}, a board that does not announce itself (a node of an earlier run?)")
        else:
            problems.append(f"{address} ({board}) is taken by another device (MAC {mac})")
    return problems, notes


def free_addresses(network: str, count: int, first: int = 250, last: int = 200, avoid: set[str] | frozenset = frozenset()) -> list[str]:
    """Up to `count` addresses of <network>.0/24 that nobody answers on, from <network>.<first>
    downwards to <network>.<last>."""
    step = -1 if first >= last else 1
    candidates = [f"{network}.{host}" for host in range(first, last + step, step) if f"{network}.{host}" not in avoid]
    candidates = [address for address in candidates if route_kind(address) == "link"]
    answers = probe(candidates)
    return [address for address in candidates if answers.get(address) is None][:count]


def lab_addresses(path: str) -> dict[str, str]:
    """address -> board directory of a lab file of examples/train_compare (its "ip": "auto" entries
    are left out: those boards keep the address they have)."""
    lab = lab_file.load(path)
    return {board["ip"]: board.get("board") or board.get("preset") or board.get("name", "?") for board in lab.get("boards", [])
            if board.get("ip") and board["ip"] != "auto"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    check_parser = commands.add_parser("check", help="who answers on each address")
    check_parser.add_argument("addresses", nargs="*")
    check_parser.add_argument("--lab", help="a lab file of examples/train_compare: the addresses of its boards")
    free_parser = commands.add_parser("free", help="free addresses of a /24 network of this PC")
    free_parser.add_argument("network", help="its first three numbers, e.g. 10.42.1")
    free_parser.add_argument("--count", type=int, default=5)
    free_parser.add_argument("--from", dest="first", type=int, default=250, help="the first host number (default 250)")
    free_parser.add_argument("--to", dest="last", type=int, default=200, help="the last host number (default 200)")
    args = parser.parse_args(argv)

    if args.command == "free":
        free = free_addresses(args.network, args.count, args.first, args.last)
        print("\n".join(free) if free else f"no free address between {args.network}.{args.first} and {args.network}.{args.last}")
        return 0 if free else 1
    if args.lab:
        problems, notes = check(lab_addresses(args.lab))
        for line in notes:
            print(f"note: {line}")
        for line in problems:
            print(f"conflict: {line}")
        if not problems:
            print("no conflict")
        return 1 if problems else 0
    if not args.addresses:
        parser.error("check: name addresses or --lab")
    found, note = survey(args.addresses)
    if note:
        print(f"note: {note}")
    for address, entry in found.items():
        if entry["route"] != "link":
            who = {"local": "this PC", "routed": "not in a network of this PC"}[entry["route"]]
        elif entry["mac"] is None:
            who = "free"
        elif entry["mac"] == "?":
            who = "no clear answer"
        elif entry["board"]:
            who = f"{entry['mac']}  board {entry['board']}"
        else:
            who = f"{entry['mac']}  " + ("a board that does not announce itself" if entry["mac"].startswith(EDGEIST_MAC_PREFIX) else "another device")
        print(f"{address:<16} {who}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
