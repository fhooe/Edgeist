#!/usr/bin/env python3
"""Stands in for rpicam-vid in tests on the PC (EDGEIST_CAMERA_PROGRAM, camera_rpicam.c).

Takes rpicam-vid's arguments (--width, --height, --framerate; the others are ignored) and writes what
rpicam-vid writes with --codec yuv420 --output -: raw YUV 4:2:0 frames one after the other, in the
colour space sYCC (BT.601, full range, what rpicam-vid gives on the Raspberry Pi Zero W) or the one of
EDGEIST_FAKE_CAMERA_COLOURSPACE (Smpte170m, Rec709: limited range). The frames show one image:
EDGEIST_FAKE_CAMERA_IMAGE (a binary PPM, scaled to the frame size by nearest neighbour), else a colour
gradient. On its error output it logs the lines of libcamera that name the sensor ("fake") and the
colour space of the stream. EDGEIST_FAKE_CAMERA_FRAMES=<n> stops sending after n frames (and then
waits to be stopped), EDGEIST_FAKE_CAMERA_EXIT=1 ends the program after them instead.

Needs numpy.
"""
import argparse
import os
import sys
import time

import numpy as np


def read_ppm(path):
    with open(path, "rb") as file:
        data = file.read()
    fields = []
    position = 0
    while len(fields) < 4:
        while data[position:position + 1].isspace():
            position += 1
        if data[position:position + 1] == b"#":
            position = data.index(b"\n", position) + 1
            continue
        end = position
        while not data[end:end + 1].isspace():
            end += 1
        fields.append(data[position:end])
        position = end
    position += 1
    width, height = int(fields[1]), int(fields[2])
    return np.frombuffer(data[position:position + width * height * 3], dtype=np.uint8).reshape(height, width, 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--framerate", type=float, default=5.0)
    args, _ = parser.parse_known_args()
    width, height = args.width, args.height
    path = os.environ.get("EDGEIST_FAKE_CAMERA_IMAGE")
    if path:
        image = read_ppm(path)
        rows = np.arange(height) * image.shape[0] // height
        cols = np.arange(width) * image.shape[1] // width
        rgb = image[rows][:, cols].astype(np.float64)
    else:
        y, x = np.mgrid[0:height, 0:width]
        rgb = np.stack([255.0 * x / max(width - 1, 1), 255.0 * y / max(height - 1, 1), np.full((height, width), 128.0)], axis=2)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    space = os.environ.get("EDGEIST_FAKE_CAMERA_COLOURSPACE", "sYCC")
    if space == "Smpte170m":  # BT.601, limited range
        luma = 16.0 + (65.481 * r + 128.553 * g + 24.966 * b) / 255.0
        cb = 128.0 + (-37.797 * r - 74.203 * g + 112.0 * b) / 255.0
        cr = 128.0 + (112.0 * r - 93.786 * g - 18.214 * b) / 255.0
    elif space == "Rec709":  # BT.709, limited range
        luma = 16.0 + (46.559 * r + 156.629 * g + 15.812 * b) / 255.0
        cb = 128.0 + (-25.664 * r - 86.336 * g + 112.0 * b) / 255.0
        cr = 128.0 + (112.0 * r - 101.730 * g - 10.270 * b) / 255.0
    else:  # sYCC: BT.601, full range
        luma = 0.299 * r + 0.587 * g + 0.114 * b
        cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    half = lambda plane: plane.reshape(height // 2, 2, width // 2, 2).mean(axis=(1, 3))  # noqa: E731
    frame = np.concatenate([np.rint(luma).ravel(), np.rint(half(cb)).ravel(), np.rint(half(cr)).ravel()])
    frame = np.clip(frame, 0, 255).astype(np.uint8).tobytes()
    print("[0:00:00.000000000] [1]  INFO RPI vc4.cpp:1 Registered camera /base/soc/i2c0mux/i2c@1/fake@10 to Unicam device /dev/media0 and ISP device /dev/media1",
          file=sys.stderr, flush=True)
    print(f"[0:00:00.100000000] [1]  INFO Camera camera.cpp:1 configuring streams: (0) {width}x{height}-YUV420/{space} (1) 640x480-SGBRG10_CSI2P/RAW",
          file=sys.stderr, flush=True)
    limit = int(os.environ.get("EDGEIST_FAKE_CAMERA_FRAMES", "0"))
    sent = 0
    out = sys.stdout.buffer
    try:
        while limit == 0 or sent < limit:
            out.write(frame)
            out.flush()
            sent += 1
            time.sleep(1.0 / args.framerate)
        if os.environ.get("EDGEIST_FAKE_CAMERA_EXIT") == "1":
            return 0
        while True:
            time.sleep(1.0)
    except (BrokenPipeError, KeyboardInterrupt):
        return 0


if __name__ == "__main__":
    sys.exit(main())
