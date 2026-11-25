#!/usr/bin/env python3
"""Talks to the sensor application (EDGEIST_BOARD_APP=sensors) or the camera application
(EDGEIST_BOARD_APP=camera) of a board over UDP: watch its predictions, teach it classes with the live
sensor data or camera frames, save what it learned, record sensor data, take a snapshot of what the
camera sees.

    python3 boards/common/tools/sensor_teach.py 192.168.178.96 info
    python3 boards/common/tools/sensor_teach.py 192.168.178.96 watch --time 20
    python3 boards/common/tools/sensor_teach.py 192.168.178.96 label 1 --time 15   # teach class 1 for 15 s
    python3 boards/common/tools/sensor_teach.py 192.168.178.96 measured            # what the board counted of that class
    python3 boards/common/tools/sensor_teach.py 192.168.178.96 save                # new checkpoint generation
    python3 boards/common/tools/sensor_teach.py 192.168.178.96 forget              # factory weights again
    python3 boards/common/tools/sensor_teach.py 192.168.178.96 record --time 30 --out data.csv
    python3 boards/common/tools/sensor_teach.py edgeist-pi0w.local snapshot          # camera: the model input as PPM on the board

The board listens on UDP port 7012 (EDGEIST_BOARD_COMMAND_PORT) and answers to the port the
command came from. While a class is taught, every window of the sensor samples trains the model
on the board with that class, together with a kept window of each class taught before; move the
board (or cover the light sensor) as the class should be recognised, then teach the next class,
then `save`. (examples/gestures/run.py leads through such a session.) `watch` and `label` print the predictions and
the training losses as they come. `measured` prints what the board counted of the class it was taught
last: its length, its samples, its windows, then the mean, the deviation, the smallest and the largest
sample of every channel (the demo dashboard keeps a book of these). `record` writes one line per sample: the time in ms on the
board, then the values of the channels (the units `info` lists). The camera application answers
between two classifications, which take seconds on a Raspberry Pi Zero W: --wait is how long a
command waits for its answer (default 10 s; it returns as soon as the answer is there).
"""
import argparse
import os
import socket
import sys
import time


def open_socket(timeout):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("", 0))
    sock.settimeout(timeout)
    return sock


def command(sock, board, port, text, wait=2.0):
    """Sends one command; returns the first answer line that is not a stream line, or None."""
    sock.sendto(text.encode("utf-8"), (board, port))
    end = time.monotonic() + wait
    while time.monotonic() < end:
        try:
            data, _ = sock.recvfrom(2048)
        except socket.timeout:
            continue  # the camera application answers between two classifications: wait on
        line = data.decode("utf-8", "replace").strip()
        if line.startswith(("ok", "error", "info", "measured")):
            return line
    return None


def stream(sock, seconds, out=None, show=True):
    """Prints (or writes) the lines the board sends for `seconds`."""
    end = time.monotonic() + seconds
    count = 0
    while time.monotonic() < end:
        try:
            data, _ = sock.recvfrom(2048)
        except socket.timeout:
            continue
        for line in data.decode("utf-8", "replace").splitlines():
            if out is not None and line.startswith("s "):
                fields = line.split()
                out.write(",".join(fields[1:]) + "\n")
                count += 1
            elif show:
                print(line, flush=True)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("board", help="address of the board (net_discover.py lists them)")
    parser.add_argument("action", choices=["info", "watch", "label", "measured", "save", "forget", "record", "snapshot"])
    parser.add_argument("value", nargs="?", help="label: the class to teach (0, 1, ...)")
    parser.add_argument("--time", type=float, default=10.0, help="seconds for watch, label and record")
    parser.add_argument("--out", help="record: CSV file to write")
    parser.add_argument("--port", type=int, default=7012)
    parser.add_argument("--wait", type=float, default=10.0, help="seconds a command waits for its answer")
    args = parser.parse_args()
    wait = args.wait

    sock = open_socket(0.5)
    if args.action in ("info", "snapshot"):
        answer = command(sock, args.board, args.port, args.action, wait=wait)
        if answer is None:
            print(f"no answer from {args.board}:{args.port} (is the sensor or camera application running?)")
            return 1
        print(answer)
        return 0 if not answer.startswith("error") else 1
    if args.action == "measured":
        answer = command(sock, args.board, args.port, "measured", wait=wait)
        print(answer or f"no answer from {args.board}:{args.port}")
        if not answer or not answer.startswith("measured ") or " class=" not in answer:
            return 0 if answer == "measured id=0" else 1  # nothing taught yet is an answer; an older firmware does not know the command
        for statistic in ("mean", "dev", "min", "max"):  # of the first stream that was taught
            print(command(sock, args.board, args.port, f"measured {statistic}", wait=wait) or "no answer")
        return 0
    if args.action in ("save", "forget"):
        answer = command(sock, args.board, args.port, args.action, wait=max(wait, 5.0))
        print(answer or "no answer")
        return 0 if answer and answer.startswith("ok") else 1
    if args.action == "watch":
        print(command(sock, args.board, args.port, "watch on", wait=wait) or "no answer")
        try:
            stream(sock, args.time)
        finally:
            print(command(sock, args.board, args.port, "watch off", wait=wait) or "no answer")
        return 0
    if args.action == "label":
        if args.value is None:
            parser.error("label needs the class: label 0, label 1, ...")
        print(command(sock, args.board, args.port, "watch on", wait=wait) or "no answer")
        answer = command(sock, args.board, args.port, f"label {args.value}", wait=wait)
        print(answer or "no answer")
        if not answer or not answer.startswith("ok"):
            command(sock, args.board, args.port, "watch off", wait=wait)
            return 1
        try:
            stream(sock, args.time)
        finally:
            print(command(sock, args.board, args.port, "label off", wait=wait) or "no answer")
            print(command(sock, args.board, args.port, "watch off", wait=wait) or "no answer")
        return 0
    if args.action == "record":
        if not args.out:
            parser.error("record needs --out <file.csv>")
        info = command(sock, args.board, args.port, "info") or ""
        channels = next((f.split("=", 1)[1] for f in info.split() if f.startswith("channels=")), "")
        names = [c.split(":")[0] for c in channels.split(",") if c]
        with open(args.out, "w", encoding="utf-8") as out:
            out.write(",".join(["ms"] + names) + "\n")
            print(command(sock, args.board, args.port, "record on") or "no answer")
            try:
                count = stream(sock, args.time, out=out, show=False)
            finally:
                print(command(sock, args.board, args.port, "record off") or "no answer")
        print(f"{count} samples written to {args.out}")
        return 0 if count > 0 else 1
    return 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BrokenPipeError:
        # The output went into a pipe that closed early (| head): stop quietly. The `finally`
        # blocks above have told the board to stop sending before the print failed.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(1)
