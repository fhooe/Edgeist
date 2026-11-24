#!/usr/bin/env python3
"""Console of the Sipeed M0S Dock: the firmware's own USB serial port (CDC ACM, USB 1209:0001).

Prints what the board writes, optionally after a restart, until a time is up or a line matches a
pattern, and can keep a log:

    python3 boards/sipeed-m0s-dock/tools/console.py --reset --until "Edgeist: (done|stopped)"
    python3 boards/sipeed-m0s-dock/tools/console.py --time 30 --log build/m0s.log

The port is found by its USB ID (or --port). The firmware keeps what it writes while no host has the
port open (16 KiB), so nothing of a start is lost while the port is being opened. --reset restarts the
chip first: the port is set to 2400 baud and closed, which the firmware takes as the request to restart
(board/usb_console.c); the USB device leaves the bus and comes back, and the port is opened again.
Exit status 0 if --until matched (or no --until was given), 1 if the time ran out first. Standard
library only (termios)."""

from __future__ import annotations

import argparse
import glob
import os
import re
import select
import sys
import time

EDGEIST_IDS = ("1209", "0001")


def usb_ids(tty: str) -> tuple[str, str] | None:
    device = os.path.realpath(f"/sys/class/tty/{os.path.basename(tty)}/device")
    for _ in range(4):
        device = os.path.dirname(device)
        try:
            with open(os.path.join(device, "idVendor")) as vendor, open(os.path.join(device, "idProduct")) as product:
                return vendor.read().strip(), product.read().strip()
        except OSError:
            continue
    return None


def find_port() -> str | None:
    for tty in sorted(glob.glob("/dev/ttyACM*")):
        if usb_ids(tty) == EDGEIST_IDS:
            return tty
    return None


def open_port(path: str, baud: int) -> int:
    import termios  # pylint: disable=import-outside-toplevel

    descriptor = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    attributes = termios.tcgetattr(descriptor)
    attributes[0] = 0
    attributes[1] = 0
    # HUPCL: closing drops DTR, which the firmware reads as the end of the session (and, at 1200 or
    # 2400 baud, as a request to restart).
    attributes[2] = (attributes[2] & ~(termios.PARENB | termios.CSTOPB | termios.CSIZE)) | termios.CS8 | termios.CREAD | termios.CLOCAL | termios.HUPCL
    attributes[3] = 0
    speed = getattr(termios, f"B{baud}")
    attributes[4] = attributes[5] = speed
    termios.tcsetattr(descriptor, termios.TCSANOW, attributes)
    return descriptor


def wait_for_port(explicit: str | None, deadline: float) -> str | None:
    while time.monotonic() < deadline:
        port = explicit if explicit and os.path.exists(explicit) else (None if explicit else find_port())
        if port and os.access(port, os.R_OK | os.W_OK):
            return port
        time.sleep(0.1)
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Console of the Sipeed M0S Dock (its USB serial port).")
    parser.add_argument("--port", help="serial port (default: the one with USB ID 1209:0001)")
    parser.add_argument("--reset", action="store_true", help="restart the board first")
    parser.add_argument("--time", type=float, default=60.0, help="seconds to listen at most")
    parser.add_argument("--until", help="stop after the first line that matches this regular expression")
    parser.add_argument("--log", help="also write everything to this file")
    args = parser.parse_args(argv)
    deadline = time.monotonic() + args.time
    pattern = re.compile(args.until) if args.until else None
    log = open(args.log, "w", encoding="utf-8", errors="replace") if args.log else None

    port = wait_for_port(args.port, deadline)
    if port is None:
        print("console.py: no Edgeist M0S Dock console on USB (1209:0001)", file=sys.stderr)
        return 1
    if args.reset:
        try:
            os.close(open_port(port, 2400))  # the firmware restarts
        except OSError:
            pass
        time.sleep(1.0)  # the device leaves the bus
    descriptor = None
    pending = b""
    while time.monotonic() < deadline:
        if descriptor is None:
            port = wait_for_port(args.port, deadline)
            if port is None:
                break
            try:
                descriptor = open_port(port, 115200)
            except OSError:
                time.sleep(0.2)
                continue
        ready, _, _ = select.select([descriptor], [], [], 0.2)
        if not ready:
            continue
        try:
            chunk = os.read(descriptor, 4096)
        except OSError:
            chunk = b""
        if not chunk:  # the device left the bus (a restart): open it again when it is back
            os.close(descriptor)
            descriptor = None
            time.sleep(0.3)
            continue
        pending += chunk
        *lines, pending = pending.split(b"\n")
        for raw in lines:
            line = raw.decode("utf-8", errors="replace").rstrip("\r")
            print(line, flush=True)
            if log:
                log.write(line + "\n")
                log.flush()
            if pattern and pattern.search(line):
                return 0
    if descriptor is not None:
        os.close(descriptor)
    return 1 if pattern else 0


if __name__ == "__main__":
    sys.exit(main())
