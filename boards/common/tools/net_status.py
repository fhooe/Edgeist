#!/usr/bin/env python3
"""Sends status lines and results to the boards (UDP port 7010, EDGEIST_BOARD_STATUS_PORT).

Every board with network listens there. A **status line** says what a test or an application is
doing: the boards print it on their console (those that have one for it), the dashboards list it.
A **result** is the class a model recognised: the boards with a display (MCBSTM32F200, Heltec WiFi
Kit 8) show the newest result of every stream, and nothing else. A board that runs a model sends
its results itself (edgeist_net_result() of boards/common/include/edgeist_net.h); from here one
can be sent to try a display.

    python3 boards/common/tools/net_status.py "Test 3/6: MobileNetV2 verteilt"
    python3 boards/common/tools/net_status.py --to 10.42.1.39 "nur an das MCB"
    python3 boards/common/tools/net_status.py --result 93 Kippen              # a display shows "Kippen", "93 %"
    python3 boards/common/tools/net_status.py --result 93 --stream c6 Kippen  # "c6: Kippen 93 %"

A display forgets a result it did not hear of for 10 seconds; --keep 30 repeats it every two
seconds for half a minute.

As a module: ``send_status(text, to=None, port=7010)``, ``send_result(label, per_cent, stream="")``,
``parse_result(line)`` and ``display_rows(results)``. Text is UTF-8; at most 120 bytes of a status
line are used by the boards. A result is the line ``class<TAB>stream<TAB>label<TAB>per cent``
(boards/common/include/edgeist_results.h): a stream's name has up to 11 bytes, a label up to 27.

A build of a display board with ``-DEDGEIST_BOARD_DISPLAY=status`` shows the status lines instead,
as a log (lines with "PASS" in green, with "FAIL" or "Fehler" in red, lines that start with
"Test " or "== " in yellow on the MCBSTM32F200), and no results.
"""
import argparse
import socket
import sys
import time

DEFAULT_PORT = 7010
MAX_BYTES = 120
RESULT_PREFIX = "class\t"
RESULT_STREAM_BYTES = 11
RESULT_LABEL_BYTES = 27
RESULT_REPEAT_SECONDS = 2.0
RESULT_TIMEOUT_SECONDS = 10.0


def _send(data, to, port):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.sendto(data, (to or "255.255.255.255", port))
        return True
    except OSError as error:
        print(f"net_status: {error}", file=sys.stderr)
        return False


def send_status(text, to=None, port=DEFAULT_PORT):
    """Sends one status line (broadcast unless ``to`` names an address). Never raises on network errors."""
    return _send(text.encode("utf-8")[:MAX_BYTES], to, port)


def _cut(text, limit):
    """`text` without control characters, cut to `limit` bytes of UTF-8 between two characters."""
    clean = "".join(" " if ord(char) < 0x20 else char for char in text)
    return clean.encode("utf-8")[:limit].decode("utf-8", "ignore")


def result_line(label, per_cent, stream=""):
    """The line of a result, as edgeist_result_format() of the firmware writes it."""
    return f"{RESULT_PREFIX}{_cut(stream, RESULT_STREAM_BYTES)}\t{_cut(label, RESULT_LABEL_BYTES)}\t{max(0, min(100, int(per_cent)))}"


def send_result(label, per_cent, stream="", to=None, port=DEFAULT_PORT):
    """Sends a result: the displays of the network show the class and its probability."""
    return _send(result_line(label, per_cent, stream).encode("utf-8"), to, port)


def parse_result(line):
    """{"stream", "label", "per_cent"} of a result line, or None: the line is a status line."""
    if not line.startswith(RESULT_PREFIX):
        return None
    parts = line[len(RESULT_PREFIX):].rstrip("\r\n").split("\t")
    if len(parts) != 3 or not parts[1] or not parts[2].isascii() or not parts[2].isdigit() or int(parts[2]) > 100:
        return None
    if len(parts[0].encode("utf-8")) > RESULT_STREAM_BYTES or len(parts[1].encode("utf-8")) > RESULT_LABEL_BYTES:
        return None
    return {"stream": parts[0], "label": parts[1], "per_cent": int(parts[2])}


def display_rows(results):
    """The rows a display shows for these results (in their order), as edgeist_results_rows() of the firmware
    gives them: one result of a stream without a name is two rows, the label and its probability."""
    results = list(results)[:4]
    if len(results) == 1 and not results[0]["stream"]:
        return [results[0]["label"], f"{results[0]['per_cent']} %"]
    return [(f"{result['stream']}: " if result["stream"] else "") + f"{result['label']} {result['per_cent']} %" for result in results]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("text", nargs="+", help="the status line, or with --result the name of the class (several arguments are joined with blanks)")
    parser.add_argument("--to", help="address of one board instead of a broadcast")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--result", type=int, metavar="PER_CENT", help="send a result instead: the class named by the text, with this probability (0 to 100)")
    parser.add_argument("--stream", default="", help="with --result: the stream whose result it is (default: a stream without a name)")
    parser.add_argument("--keep", type=float, default=0.0, metavar="SECONDS", help="with --result: repeat it every two seconds for this long")
    args = parser.parse_args()
    text = " ".join(args.text)
    if args.result is None:
        return 0 if send_status(text, args.to, args.port) else 1
    if not 0 <= args.result <= 100:
        parser.error("--result takes a probability from 0 to 100 per cent")
    end = time.monotonic() + args.keep
    while True:
        if not send_result(text, args.result, args.stream, args.to, args.port):
            return 1
        if time.monotonic() + RESULT_REPEAT_SECONDS > end:
            return 0
        time.sleep(RESULT_REPEAT_SECONDS)


if __name__ == "__main__":
    sys.exit(main())
