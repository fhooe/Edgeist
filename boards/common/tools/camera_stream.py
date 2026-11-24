#!/usr/bin/env python3
"""Receives the frames of a board's camera (EDGEIST_BOARD_APP=camera) over TCP: every frame the board
classified, as its model saw it, with the best classes. Saves each frame as a PNG file and shows the
newest in a window on request (--show).

    python3 boards/common/tools/camera_stream.py                        # the board that announces a camera
    python3 boards/common/tools/camera_stream.py edgeist-pi0w.local --count 5
    python3 boards/common/tools/camera_stream.py 192.168.178.30 --show  # a window with the newest frame

The board listens on TCP port 7013 (EDGEIST_BOARD_STREAM_PORT) and names the port in its address
announcement (UDP 7007, net_discover.py) as stream=camera:7013; without an address this program takes
the first board that announces it. Each frame is one line of JSON and then the pixels:

    {"stream":"camera","board":"RPI-ZERO-W","camera":"ov5647","frame":812,"classified":160,
     "time_ms":231500,"inference_ms":1312,"width":224,"height":224,"format":"rgb8","bytes":150528,
     "top":[{"class":818,"name":"spotlight","p":0.2254},...],"label":-1,"generation":0}
    <150528 bytes: R, G, B of each pixel, row after row from the top>

("label": the class the board trains with these frames, -1: none.) A client gets the newest frame
when it connects and then each new one. Up to four clients receive at once; one that reads slowly
skips frames and holds up neither the others nor the board.

Files (in --out, default build/camera-frames): frame-<number>.png for every frame (not with
--latest-only) and latest.png, replaced by each new frame (an image viewer that reloads a changed
file shows the camera).
"""
import argparse
import base64
import json
import os
import queue
import socket
import struct
import sys
import threading
import time
import zlib

STREAM = "camera"
DEFAULT_PORT = 7013
ANNOUNCE_PORT = 7007


def png(width, height, rgb):
    """A PNG file (8 bits per channel, RGB) of width * height pixels, rows from the top."""
    row = width * 3
    raw = b"".join(b"\x00" + rgb[y * row:(y + 1) * row] for y in range(height))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def read_frames(stream):
    """Yields (header, pixels) from a file object of the connection until the connection ends."""
    while True:
        line = stream.readline(65536)
        if not line:
            return
        if not line.endswith(b"\n"):
            raise ValueError("a frame header without a line end")
        header = json.loads(line)
        length = int(header["bytes"])
        pixels = stream.read(length)
        if len(pixels) < length:
            return  # the connection ended within the frame
        if header.get("format") != "rgb8" or length != int(header["width"]) * int(header["height"]) * 3:
            raise ValueError("a frame of another kind: " + line.decode("utf-8", "replace").strip())
        yield header, pixels


def discover(seconds):
    """(address, port, board) of the first board that announces a camera stream, or None."""
    sys.dont_write_bytecode = True  # no __pycache__ in the sources
    from net_discover import parse  # next to this file

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("", ANNOUNCE_PORT))
    sock.settimeout(0.5)
    end = time.monotonic() + seconds
    try:
        while time.monotonic() < end:
            try:
                data, sender = sock.recvfrom(512)
            except socket.timeout:
                continue
            info = parse(data.decode("ascii", "replace")) or {}
            name, _, port = info.get("stream", "").partition(":")
            if name == STREAM and port.isdigit():
                return info.get("ip", sender[0]), int(port), info.get("board", "?")
    finally:
        sock.close()
    return None


def describe(header):
    best = ", ".join(f"{entry['name']} {entry['p']:.3f}" for entry in header.get("top", []))
    label = header.get("label", -1)
    teaching = f", trains class {label}" if isinstance(label, int) and label >= 0 else ""
    return f"frame {header['frame']}: {best} ({header.get('inference_ms', '?')} ms{teaching})"


def save(directory, header, pixels, every):
    """Writes the frame; returns (path written, PNG bytes)."""
    data = png(int(header["width"]), int(header["height"]), pixels)
    path = os.path.join(directory, "latest.png")
    if every:
        path = os.path.join(directory, f"frame-{int(header['frame']):06d}.png")
        with open(path, "wb") as file:
            file.write(data)
    latest = os.path.join(directory, "latest.png")
    with open(latest + ".tmp", "wb") as file:
        file.write(data)
    os.replace(latest + ".tmp", latest)
    return path, data


def receive(args, address, port, on_frame):
    """Connects and calls on_frame(header, path, png bytes) for each frame; returns the number of frames."""
    frames = 0
    end = time.monotonic() + args.time if args.time > 0 else None
    with socket.create_connection((address, port), timeout=args.timeout) as sock:
        for header, pixels in read_frames(sock.makefile("rb")):
            path, data = save(args.out, header, pixels, not args.latest_only)
            frames += 1
            on_frame(header, path, data)
            if (args.count and frames >= args.count) or (end is not None and time.monotonic() >= end):
                break
    return frames


def problem(error, address, port, timeout):
    if isinstance(error, ConnectionRefusedError):
        return f"no stream at {address}:{port} (does the board run the camera application?)"
    if isinstance(error, (socket.timeout, TimeoutError)):
        return f"no frame from {address}:{port} for {timeout:.0f} s"
    return f"{address}:{port}: {error}"


def show(args, address, port):
    """A window with the newest frame (twice its size) and its classes; receives in a thread."""
    import tkinter

    root = tkinter.Tk()
    root.title(f"Edgeist camera {address}")
    picture = tkinter.Label(root)
    picture.pack()
    caption = tkinter.Label(root, anchor="w", justify="left", text=f"waiting for {address}:{port} ...")
    caption.pack(fill="x", padx=6, pady=4)
    arrivals = queue.Queue()
    outcome = {"frames": 0}

    def run():
        try:
            outcome["frames"] = receive(args, address, port, lambda header, path, data: arrivals.put((header, data)))
            outcome["end"] = f"{outcome['frames']} frames received" if outcome["frames"] else "the board closed the connection"
        except (OSError, ValueError) as error:
            outcome["end"] = problem(error, address, port, args.timeout)
        arrivals.put(None)

    def poll():
        try:
            while True:
                item = arrivals.get_nowait()
                if item is None:
                    caption.configure(text=caption.cget("text") + f"\n{outcome['end']}")
                    return
                header, data = item
                image = tkinter.PhotoImage(data=base64.b64encode(data)).zoom(2, 2)
                picture.configure(image=image)
                picture.image = image  # Tk shows it only while Python holds it
                caption.configure(text=describe(header))
        except queue.Empty:
            pass
        root.after(100, poll)

    threading.Thread(target=run, daemon=True).start()
    root.after(100, poll)
    try:
        root.mainloop()
    except KeyboardInterrupt:
        pass
    return 0 if outcome["frames"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("board", nargs="?", help="address of the board; without: the first one that announces a camera stream")
    parser.add_argument("--port", type=int, help=f"TCP port of the stream (default: from the announcement, else {DEFAULT_PORT})")
    parser.add_argument("--out", default=os.path.join("build", "camera-frames"), help="directory of the PNG files")
    parser.add_argument("--latest-only", action="store_true", help="write latest.png only")
    parser.add_argument("--count", type=int, default=0, help="stop after this many frames (0: until Ctrl-C)")
    parser.add_argument("--time", type=float, default=0.0, help="stop after this many seconds (0: no limit)")
    parser.add_argument("--timeout", type=float, default=30.0, help="seconds without a frame that end the program with an error")
    parser.add_argument("--discover", type=float, default=12.0, help="seconds to wait for the announcement (without an address)")
    parser.add_argument("--show", action="store_true", help="show the newest frame in a window (tkinter) until it is closed")
    args = parser.parse_args()

    address, port = args.board, args.port
    if address is None:
        found = discover(args.discover)
        if found is None:
            print(f"no board announced a camera stream on UDP port {ANNOUNCE_PORT} within {args.discover:.0f} s", file=sys.stderr)
            return 1
        address, announced, board = found
        port = port or announced
        print(f"{board} at {address}: camera stream on TCP port {port}", flush=True)
    port = port or DEFAULT_PORT
    os.makedirs(args.out, exist_ok=True)
    if args.show:
        return show(args, address, port)

    try:
        frames = receive(args, address, port, lambda header, path, data: print(f"{describe(header)} -> {path}", flush=True))
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError) as error:
        print(problem(error, address, port, args.timeout), file=sys.stderr)
        return 1
    if frames == 0:
        print(f"{address}:{port} closed the connection without a frame (at most four clients at once)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
