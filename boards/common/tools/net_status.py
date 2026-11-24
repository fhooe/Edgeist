#!/usr/bin/env python3
"""Sends test status lines to the boards (UDP port 7010, EDGEIST_BOARD_STATUS_PORT).

Every board with network listens there; the MCBSTM32F200 shows the lines on its display, as a
log of the tests that run in the network. Lines containing "PASS" are shown in green, lines
with "FAIL" or "Fehler" in red, lines that start with "Test " or "== " in yellow.

    python3 boards/common/tools/net_status.py "Test 3/6: MobileNetV2 verteilt"
    python3 boards/common/tools/net_status.py --to 10.42.1.39 "nur an das MCB"

As a module: ``send_status(text, to=None, port=7010)``. Text is UTF-8; at most 120 bytes of a
line are used by the boards.
"""
import argparse
import socket
import sys

DEFAULT_PORT = 7010
MAX_BYTES = 120


def send_status(text, to=None, port=DEFAULT_PORT):
    """Sends one line (broadcast unless ``to`` names an address). Never raises on network errors."""
    data = text.encode("utf-8")[:MAX_BYTES]
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.sendto(data, (to or "255.255.255.255", port))
        return True
    except OSError as error:
        print(f"net_status: {error}", file=sys.stderr)
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("text", nargs="+", help="the line (several arguments are joined with blanks)")
    parser.add_argument("--to", help="address of one board instead of a broadcast")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    return 0 if send_status(" ".join(args.text), args.to, args.port) else 1


if __name__ == "__main__":
    sys.exit(main())
