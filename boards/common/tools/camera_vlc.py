#!/usr/bin/env python3
"""The camera of a board with its predictions as a video for VLC or a browser.

Receives the frames the camera application classified (its stream, TCP 7013, the format of
camera_stream.py), draws each one larger with the best classes, their probabilities as bars and
the frame number below it, and serves the result as MJPEG over HTTP, a video that VLC plays.

All in one with the Raspberry Pi Zero W: the camera application on the Pi, the video and VLC;
closing VLC (or Ctrl-C) stops all of it again:

    python3 boards/common/tools/camera_vlc.py --pi --vlc

Step by step, when the camera application runs on a board already:

    python3 boards/common/tools/camera_vlc.py                      # finds the board by its announcement
    vlc http://localhost:8090/camera.mjpg                           # in a second terminal

--pi copies the camera application of build/raspberry-pi-zero-w-camera (cmake --preset
raspberry-pi-zero-w-camera) to ~/edgeist-camera on the Pi (board_ssh.sh: EDGEIST_RPI_HOST) and runs
it there with a checkpoint file of its own; the default firmware in ~/edgeist stays. The video is
there at once: until the first frame and while the board is away its picture says what it waits
for, and the program connects again when the board is back. VLC gets the video at every address of
this server, also with a typo after /camera.mjpg; a browser shows http://<this PC>:8090/,
/latest.jpg is the newest picture, /latest.json its predictions. Every client gets the newest
picture --fps times a second, so VLC sees a steady video although the board classifies only every
second or so. Needs Pillow (Debian: python3-pil) for the pictures.
"""
import argparse
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.dont_write_bytecode = True  # no __pycache__ in the sources
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import camera_stream  # noqa: E402  (read_frames, discover, describe, problem, DEFAULT_PORT)

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # pragma: no cover - reported in main()
    Image = None

BOUNDARY = "edgeistframe"
FONT_FILES = ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf", "Arial.ttf")
BOLD_FILES = ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "DejaVuSans-Bold.ttf", "Arial Bold.ttf")
BAR_COLOURS = ((46, 160, 67), (31, 111, 235), (130, 80, 223))
PI_TOOLS = os.path.join(ROOT, "boards", "raspberry-pi-zero-w", "tools")
PI_CAMERA = os.path.join(ROOT, "build", "raspberry-pi-zero-w-camera", "boards", "raspberry-pi-zero-w", "edgeist-raspberry-pi-zero-w")


def font(files, size):
    for name in files:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


class Painter:
    """Draws a frame of the board, or a waiting picture, as a JPEG."""

    def __init__(self, scale, quality):
        self.scale = scale
        self.quality = quality
        self.text = font(FONT_FILES, 9 * scale)
        self.small = font(FONT_FILES, 7 * scale)
        self.bold = font(BOLD_FILES, 11 * scale)

    def canvas(self, width, height):
        # The picture, and below it room for three classes and a line of facts.
        line = 14 * self.scale
        return Image.new("RGB", (width * self.scale, height * self.scale + 4 * line + 6 * self.scale), (24, 24, 24)), line

    def frame(self, header, pixels):
        width, height = int(header["width"]), int(header["height"])
        picture = Image.frombytes("RGB", (width, height), pixels).resize((width * self.scale, height * self.scale), Image.BILINEAR)
        image, line = self.canvas(width, height)
        image.paste(picture, (0, 0))
        draw = ImageDraw.Draw(image)
        top = height * self.scale + 3 * self.scale
        full = image.width - 8 * self.scale
        for rank, entry in enumerate(header.get("top", [])[:3]):
            y = top + rank * line
            share = max(0.0, min(1.0, float(entry.get("p", 0.0))))
            draw.rectangle((4 * self.scale, y + 2, 4 * self.scale + int(full * share), y + line - 2), fill=BAR_COLOURS[rank % 3])
            label = f"{entry.get('name', '?')}  {100.0 * share:.1f} %"
            draw.text((6 * self.scale, y + 1), label, fill=(255, 255, 255), font=self.bold if rank == 0 else self.text)
        facts = f"frame {header.get('frame', '?')}  ·  {header.get('inference_ms', '?')} ms  ·  {header.get('board', '?')}"
        label = header.get("label", -1)
        if isinstance(label, int) and label >= 0:
            facts += f"  ·  training class {label}"
        draw.text((6 * self.scale, top + 3 * line + self.scale), facts, fill=(200, 200, 200), font=self.small)
        return self.jpeg(image)

    def waiting(self, *lines, width=224, height=224):
        image, line = self.canvas(width, height)
        draw = ImageDraw.Draw(image)
        y = height * self.scale // 2 - line
        for text in lines:
            draw.text((6 * self.scale, y), text, fill=(230, 230, 230), font=self.text)
            y += line
        return self.jpeg(image)

    def jpeg(self, image):
        out = io.BytesIO()
        image.save(out, "JPEG", quality=self.quality)
        return out.getvalue()


class Latest:
    """The newest picture for every HTTP client; a new one wakes them."""

    def __init__(self, jpeg):
        self.lock = threading.Condition()
        self.jpeg = jpeg
        self.header = {}
        self.number = 0

    def put(self, jpeg, header=None):
        with self.lock:
            self.jpeg = jpeg
            if header is not None:
                self.header = header
            self.number += 1
            self.lock.notify_all()

    def wait(self, number, seconds):
        with self.lock:
            self.lock.wait_for(lambda: self.number != number, timeout=seconds)
            return self.number, self.jpeg


# --- The camera application on the Raspberry Pi (--pi) -----------------------------------------------


def on_pi(command, timeout=60):
    return subprocess.run([os.path.join(PI_TOOLS, "pi.sh"), "ssh", command], cwd=ROOT, capture_output=True, text=True, timeout=timeout)


def resolve(host, seconds):
    """The address of `host`; right after a boot the Pi's name may take a while to answer (mDNS)."""
    end = time.monotonic() + seconds
    while True:
        try:
            return socket.gethostbyname(host)
        except OSError:
            if time.monotonic() > end:
                raise
            time.sleep(2.0)


def stream_open(address, port):
    try:
        with socket.create_connection((address, port), timeout=3):
            return True
    except OSError:
        return False


def start_pi_camera(port):
    """Runs the camera application on the Pi unless it runs already; returns its address and how to stop it."""
    if not os.path.exists(PI_CAMERA):
        raise RuntimeError(f"{os.path.relpath(PI_CAMERA, ROOT)} is missing: cmake --preset raspberry-pi-zero-w-camera && "
                           "cmake --build --preset raspberry-pi-zero-w-camera")
    host = os.environ.get("EDGEIST_RPI_HOST", "edgeist-pi0w.local")
    print(f"Raspberry Pi {host}: looking for it", flush=True)
    try:
        address = resolve(host, 90)
    except OSError as error:
        raise RuntimeError(f"{host} does not answer ({error}); is the Pi on? EDGEIST_RPI_HOST=<address> names it") from error
    if stream_open(address, port):
        print(f"Raspberry Pi {address}: its camera application runs already", flush=True)
        return address, None
    result = on_pi("mkdir -p ~/edgeist-camera && pgrep -x edgeist-raspber; true")
    if result.returncode != 0:
        raise RuntimeError(f"no SSH to {host}: {result.stderr.strip()}")
    if result.stdout.strip():
        print(f"Raspberry Pi: another Edgeist firmware runs there (pid {result.stdout.split()[0]}); the camera application shares "
              "the network ports with it (its stream on 7013 is its own)", flush=True)
    copied = subprocess.run([os.path.join(PI_TOOLS, "pi.sh"), "copy", PI_CAMERA, "edgeist-camera"], cwd=ROOT, capture_output=True, text=True,
                            timeout=300)
    if copied.returncode != 0:
        raise RuntimeError(f"copying the camera application to the Pi failed: {copied.stderr.strip()}")
    on_pi("cd ~/edgeist-camera && (EDGEIST_STORAGE_FILE=$HOME/.local/state/edgeist/camera.bin "
          "nohup ./edgeist-raspberry-pi-zero-w > camera.log 2>&1 & echo $! > camera.pid)")
    print(f"Raspberry Pi {address}: camera application started (~/edgeist-camera; its log: camera.log), loading its model ...", flush=True)
    end = time.monotonic() + 90
    while not stream_open(address, port) and time.monotonic() < end:
        time.sleep(1.0)

    def stop():
        on_pi("kill $(cat ~/edgeist-camera/camera.pid) 2>/dev/null; true", timeout=30)
        print("Raspberry Pi: camera application stopped", flush=True)

    return address, stop


# --- Receiving ------------------------------------------------------------------------------------------


def find_board(args, painter, latest, stop):
    """Listens for a board that announces a camera stream until one does (or `stop`)."""
    while not stop.is_set():
        found = camera_stream.discover(args.discover)
        if found is not None:
            address, port, board = found
            print(f"{board} at {address}: camera stream on TCP port {port}", flush=True)
            return address, args.stream_port or port
        print("no board announces a camera stream yet; still listening", flush=True)
        latest.put(painter.waiting("waiting for a camera:", "no board announces one yet.", "Start the camera application",
                                   "(or this program with --pi)."))
    return None, None


def receive(args, address, port, painter, latest, stop):
    """Takes the board's frames into `latest`; connects again after an error until `stop`."""
    if address is None:
        address, port = find_board(args, painter, latest, stop)
        if address is None:
            return
    while not stop.is_set():
        try:
            with socket.create_connection((address, port), timeout=args.timeout) as sock:
                print(f"connected to {address}:{port}", flush=True)
                for header, pixels in camera_stream.read_frames(sock.makefile("rb")):
                    latest.put(painter.frame(header, pixels), header)
                    if args.verbose:
                        print(camera_stream.describe(header), flush=True)
                    if stop.is_set():
                        return
            reason = "the board closed the stream"
        except (OSError, ValueError) as error:
            reason = camera_stream.problem(error, address, port, args.timeout)
        print(f"{reason}; trying again in 3 s", flush=True)
        latest.put(painter.waiting(f"{address}:{port}:", reason, "trying again ..."))
        stop.wait(3.0)


# --- The video ---------------------------------------------------------------------------------------------


def handler_for(latest, fps):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, pattern, *values):  # one line per video client, not per request
            pass

        def send_bytes(self, kind, body):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 (the name http.server calls)
            path = self.path.split("?", 1)[0]
            agent = self.headers.get("User-Agent", "")
            if path == "/latest.jpg":
                self.send_bytes("image/jpeg", latest.wait(-1, 0)[1])
            elif path == "/latest.json":
                with latest.lock:
                    header = dict(latest.header)
                self.send_bytes("application/json", json.dumps(header).encode())
            elif path.startswith("/camera") or "VLC" in agent:
                self.stream()  # VLC gets the video at every address, also with a typo
            elif path == "/":
                page = ("<!doctype html><html><head><meta charset=utf-8><title>Edgeist camera</title></head>"
                        "<body style='background:#181818;margin:0'><img src='camera.mjpg' style='display:block;margin:auto;max-height:100vh'>"
                        "</body></html>")
                self.send_bytes("text/html; charset=utf-8", page.encode())
            else:
                self.send_error(404, "the video is /camera.mjpg (also /, /latest.jpg, /latest.json)")

        def stream(self):
            print(f"{self.client_address[0]}: video started ({self.headers.get('User-Agent', '?').split()[0]})", flush=True)
            self.send_response(200)
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            number = -1
            try:
                while True:
                    number, jpeg = latest.wait(number, 1.0 / fps)
                    self.wfile.write(f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n\r\n".encode() + jpeg + b"\r\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError):
                print(f"{self.client_address[0]}: video ended", flush=True)

    return Handler


def start_vlc(url):
    program = shutil.which("vlc")
    if program is None:
        print(f"VLC is not installed (Debian: apt install vlc); a browser shows {url.rsplit('/', 1)[0]}/", flush=True)
        return None
    print(f"VLC: {url}", flush=True)
    return subprocess.Popen([program, url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def interrupted(signum, frame):
    raise KeyboardInterrupt


def main():
    # Ctrl-C, kill and a closed terminal all end the program the same way: the camera application it
    # started on the Pi is stopped too. SIGINT also when a shell started this program in the background.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("board", nargs="?", help="address of the board; without: the first one that announces a camera stream")
    parser.add_argument("--pi", action="store_true", help="start the camera application on the Raspberry Pi and stop it at the end")
    parser.add_argument("--vlc", action="store_true", help="open the video in VLC; closing VLC ends this program")
    parser.add_argument("--stream-port", type=int, help=f"the board's stream (default: from the announcement, else {camera_stream.DEFAULT_PORT})")
    parser.add_argument("--http-port", type=int, default=8090, help="port of the video (default 8090)")
    parser.add_argument("--bind", default="0.0.0.0", help="address the video listens on (default: all; 127.0.0.1: this PC only)")
    parser.add_argument("--scale", type=int, default=2, help="enlargement of the 224 x 224 picture (default 2)")
    parser.add_argument("--fps", type=float, default=4.0, help="pictures per second to each client (default 4)")
    parser.add_argument("--quality", type=int, default=85, help="JPEG quality (default 85)")
    parser.add_argument("--timeout", type=float, default=30.0, help="seconds without a frame before connecting again")
    parser.add_argument("--discover", type=float, default=12.0, help="seconds per round of listening for the announcement")
    parser.add_argument("--verbose", action="store_true", help="print every frame's classes")
    args = parser.parse_args()
    if Image is None:
        print("camera_vlc.py needs Pillow: pip install pillow, or apt install python3-pil", file=sys.stderr)
        return 2

    painter = Painter(max(1, args.scale), args.quality)
    latest = Latest(painter.waiting("waiting for the camera ..."))
    try:
        server = ThreadingHTTPServer((args.bind, args.http_port), handler_for(latest, max(0.5, args.fps)))
    except OSError as error:
        print(f"port {args.http_port}: {error} (another camera_vlc.py running? --http-port 8091)", file=sys.stderr)
        return 1
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    shown = "localhost" if args.bind in ("0.0.0.0", "127.0.0.1") else args.bind
    url = f"http://{shown}:{args.http_port}/camera.mjpg"
    print(f"video: vlc {url}   (browser: http://{shown}:{args.http_port}/)", flush=True)

    stop = threading.Event()
    stop_pi = None
    viewer = None
    try:
        address, port = args.board, args.stream_port or camera_stream.DEFAULT_PORT
        if args.pi:
            latest.put(painter.waiting("starting the camera application", "on the Raspberry Pi ..."))
            address, stop_pi = start_pi_camera(port)
        threading.Thread(target=receive, args=(args, address, port, painter, latest, stop), daemon=True).start()
        if args.vlc:
            viewer = start_vlc(url)
        while viewer is None or viewer.poll() is None:  # until VLC is closed, or Ctrl-C
            time.sleep(0.5)
        print("VLC closed", flush=True)
    except KeyboardInterrupt:
        pass
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    finally:
        stop.set()
        server.shutdown()
        server.server_close()
        if viewer is not None and viewer.poll() is None:
            viewer.terminate()
        if stop_pi is not None:
            stop_pi()
    return 0


if __name__ == "__main__":
    sys.exit(main())
