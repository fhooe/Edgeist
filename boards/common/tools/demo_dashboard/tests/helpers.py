"""What the tests of the demo dashboard share: the paths, the planner, and a stand-in for a board.

``FakeNode`` answers on a UDP port of the loopback interface as the sensor application does
(boards/common/app/app_sensors.cpp): `info` in the form of its job (alone, head, worker, source),
`weights`, `sources`, `watch`, `label`, `save`, `forget` and `measured`. While `watch` is on it
sends a `pred` line per window, and while a class is taught a `train` line per micro batch, its
weights change, and it counts the measurement, as a board does. The tests of the firmware itself
are on the boards; this stand-in pins what the dashboard does with the answers.
"""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
import zlib

# The lab files as the repository has them: not with the probe serials and addresses that a
# lab.local.json of this PC lays over them (boards/common/tools/lab_file.py).
os.environ["EDGEIST_LAB_LOCAL"] = ""

HERE = os.path.dirname(os.path.abspath(__file__))
DASHBOARD = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(DASHBOARD, "..", "..", "..", ".."))
sys.path.insert(0, DASHBOARD)
sys.path.insert(0, os.path.join(os.path.dirname(DASHBOARD), "control_dashboard"))

HOST_BUILD = os.path.join(ROOT, "build", "host-release")
LAB = os.path.join(ROOT, "examples", "train_compare", "lab_mixed.json")
EXAMPLES = os.path.join(ROOT, "examples", "gestures", "profiles")


def planner():
    """edgeist-plan-model of the host build, or None when the host build is missing (the tests that need it are skipped)."""
    import control_dashboard as control

    if not os.path.exists(os.path.join(HOST_BUILD, "runtime", "libedgeist_runtime.a")):
        return None
    made = control.Planner(HOST_BUILD, os.path.join(ROOT, "build", "control_dashboard", "bin"))
    try:
        made.ensure()
    except control.PlannerError:
        return None
    return made


def have_exporter() -> bool:
    try:
        import numpy  # noqa: F401
    except ImportError:
        return False
    return os.path.isdir(os.path.join(ROOT, "nmcm", "common", "nmcm_common"))


class FakeNode:
    """A board of the sensor application on 127.0.0.1: its command port, its weights, its stream."""

    def __init__(self, role: str = "alone", node: int = 0, nodes: int = 1, first: int = 0, last: int = 4, model: str = "e11100cf",
                 factory: bytes = bytes(range(256)) * 4, blocks: list[tuple[int, int]] | None = None, classes: tuple[str, ...] = ("Ruhe", "Kippen", "Schütteln"),
                 streams: tuple[tuple[str, int], ...] = (("c6", 8),), persistent: bool = True, window_seconds: float = 0.03,
                 counts: bool = True, local: bool = False) -> None:
        self.role, self.node, self.nodes, self.first, self.last, self.model = role, node, nodes, first, last, model
        self.factory = bytes(factory)
        self.weights = bytearray(factory)
        self.blocks = blocks if blocks is not None else [(0, len(factory))]  # (offset, bytes) of the parameters this node trains
        self.classes, self.streams, self.persistent = classes, streams, persistent
        self.window_seconds = window_seconds
        self.generation = 0
        self.updates = 0
        self.windows = 0
        self.label: int | None = None
        self.label_stream: str | None = None
        self.watch = False
        self.watcher: tuple[str, int] | None = None
        self.kept = [0] * len(classes)
        self.counts = counts  # False: a firmware that does not count measurements (it does not know `measured`)
        self.local = local  # True: its first source are its own sensors, which `info` lists as "local"
        self.measurement: dict | None = None  # the one that is open, or the one that was closed last
        self.measurements = 0
        self.commands: list[str] = []
        self.silent = False  # True: the board does not answer (pulled plug)
        self.changing = False  # True: its weights change with every `weights` command (it is being taught)
        self.cluster = "up"
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.settimeout(0.01)
        self.port = self.sock.getsockname()[1]
        self.running = True
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.running = False
        self.thread.join(timeout=2)
        self.sock.close()

    def crc(self) -> tuple[int, int]:
        crc, total = 0, 0
        for offset, size in self.blocks:
            crc = zlib.crc32(bytes(self.weights[offset: offset + size]), crc)
            total += size
        return crc & 0xFFFFFFFF, total

    def info(self) -> str:
        if self.role == "source":
            return "info board=FAKE role=source name=c6 channels=accel_x:m/s2,accel_y:m/s2 rate=25 target=10.0.0.1:7014 sent=100 failed=2 read_errors=0"
        crc, own = self.crc()
        line = (f"info board=FAKE role={self.role} node={self.node}/{self.nodes} layers={self.first}-{self.last} model={self.model} "
                f"trainable={len(self.weights)} own={own} crc={crc:08x} generation={self.generation} persistent={1 if self.persistent else 0} "
                f"capacity=65456 training=1")
        if self.role == "worker":
            return line
        # The channels of its own sensors by name, those of a source that sends its samples by number, as a head has them.
        channels = ",".join([f"ch{index}:u" for index in range(self.streams[0][1])]
                            + [f"{name}.{index}:?" for name, count in self.streams[1:] for index in range(count)])
        return (line + f" channels={channels} rate=25 steps=25 hop=12 classes={len(self.classes)} updates={self.updates} input=statistics rehearsal=32 "
                f"kept={','.join(str(count) for count in self.kept)} fusion={'separate' if len(self.streams) > 1 else 'fused'} "
                f"streams={','.join(f'{name}:{channels_}' for name, channels_ in self.streams)} "
                f"sources={','.join(('local:%d:sensors' % channels_) if self.local and index == 0 else f'{name}:{channels_}:alive' for index, (name, channels_) in enumerate(self.streams))} "
                f"cluster={self.cluster} "
                f"labels={','.join(name.replace(' ', '_') for name in self.classes)}")

    HOP = 12  # samples between two windows, as `info` says (hop=12)

    def end_measurement(self) -> None:
        if self.measurement is not None and self.measurement["open"]:
            self.measurement.update(open=False, seconds=time.monotonic() - self.measurement["started"])

    def begin_measurement(self) -> None:
        current = self.measurement
        if current is not None and current["open"] and (current["class"], current["only"]) == (self.label, self.label_stream):
            return  # the same command again
        self.end_measurement()
        self.measurements += 1
        self.measurement = {"id": self.measurements, "class": self.label, "only": self.label_stream, "open": True, "started": time.monotonic(), "seconds": 0.0,
                            "windows": 0, "rehearsed": 0,
                            "samples": {name: 0 for name, _ in self.streams if self.label_stream in (None, name)}}

    @staticmethod
    def channel_statistic(statistic: str, klass: int, channel: int) -> float:
        """What the stand-in says of a channel: its mean tells the class and the channel, the rest is fixed."""
        mean = klass + 0.1 * channel
        return {"mean": mean, "dev": 0.5, "min": mean - 1.0, "max": mean + 1.0}[statistic]

    def measured(self, line: str) -> str:
        current = self.measurement
        if current is None:
            return "measured id=0"
        parts = line.split()
        if len(parts) == 1:
            seconds = time.monotonic() - current["started"] if current["open"] else current["seconds"]
            streams = ",".join(f"{name}:{channels}:{current['samples'][name]}" for name, channels in self.streams if name in current["samples"])
            return (f"measured id={current['id']} class={current['class']} open={1 if current['open'] else 0} ms={int(seconds * 1000)} "
                    f"windows={current['windows']} rehearsed={current['rehearsed']} rate=25 streams={streams}")
        if parts[1] not in ("mean", "dev", "min", "max"):
            return "error measured takes mean, dev, min or max, and may name one stream of the measurement"
        stream = parts[2] if len(parts) > 2 else next(iter(current["samples"]))
        if stream not in current["samples"]:
            return "error measured names a stream that was not taught in this measurement (`measured` lists them as streams=)"
        values = ",".join(f"{self.channel_statistic(parts[1], current['class'], channel):.5f}" for channel in range(dict(self.streams)[stream]))
        return f"measured id={current['id']} stat={parts[1]} stream={stream} samples={current['samples'][stream]} values={values}"

    def answer(self, line: str) -> str:
        if line == "info":
            return self.info()
        if line.startswith("weights "):
            parts = line.split()
            offset, count = int(parts[1]), int(parts[2])
            if count < 1 or count > 448 or offset + count > len(self.weights):
                return "error weights needs <offset> <bytes> inside the trainable image, at most 448 bytes at a time"
            data = bytes(self.weights[offset: offset + count]).hex()
            if self.changing:
                self.weights[offset] ^= 0xFF
            return f"weights {offset} {count} {data}"
        if self.role in ("worker", "source"):
            return "error unknown command (info, weights <offset> <bytes>): this board is a worker, the head of its cluster takes the other commands"
        if line == "sources":
            return "sources strangers=0 " + " ".join(f"{name}:{channels}:alive:received=100:lost=1:late=0:repeated=2:skipped=0:mismatched=0" for name, channels in self.streams)
        if line in ("watch on", "watch off"):
            self.watch = line.endswith("on")
            return f"ok {line}"
        if line == "label off":
            self.end_measurement()
            self.label, self.label_stream = None, None
            return "ok label off"
        if line.startswith("label "):
            parts = line.split()
            if not parts[1].isdigit() or int(parts[1]) >= len(self.classes):
                return "error label needs a class 0 .. classes-1 (or off), and may name one stream"
            if len(parts) > 2 and parts[2] not in [name for name, _ in self.streams]:
                return "error label names a stream this board does not have (info lists them as streams=)"
            self.label = int(parts[1])
            self.label_stream = parts[2] if len(parts) > 2 else None
            self.begin_measurement()
            return f"ok label {self.label} ({self.classes[self.label]})"
        if line == "save":
            if not self.persistent:
                return "error a node of the cluster cannot keep the weights: its checkpoint region is too small (read them with `weights`)"
            self.generation += 1
            return f"ok saved generation {self.generation}"
        if line == "forget":
            self.weights = bytearray(self.factory)
            self.end_measurement()
            self.label = None
            self.kept = [0] * len(self.classes)
            return "ok factory weights"
        if self.counts and (line == "measured" or line.startswith("measured ")):
            return self.measured(line)
        return ("error unknown command (info, weights <offset> <bytes>, sources, watch on|off, label <k> [<stream>]|off, save, forget, "
                + ("measured [mean|dev|min|max [<stream>]], " if self.counts else "") + "record on|off)")

    def run(self) -> None:
        next_window = time.monotonic()
        while self.running:
            try:
                data, sender = self.sock.recvfrom(2048)
            except OSError:
                data = None
            if data is not None and not self.silent:
                line = data.decode("utf-8", "replace").strip()
                self.commands.append(line)
                self.watcher = sender
                self.sock.sendto((self.answer(line) + "\n").encode("utf-8"), sender)
            if time.monotonic() >= next_window:
                next_window += self.window_seconds
                self.window()

    def window(self) -> None:
        """One window of every stream: the class that is taught once it was taught a little, else class 0."""
        if self.role in ("worker", "source") or self.silent:
            return
        for name, _channels in self.streams:
            self.windows += 1
            taught = self.label is not None and self.label_stream in (None, name)
            best = self.label if taught and self.kept[self.label] >= 2 else max(range(len(self.classes)), key=lambda k: self.kept[k]) if any(self.kept) else 0
            if taught:
                if self.measurement is not None and self.measurement["open"]:
                    self.measurement["windows"] += 1
                    self.measurement["rehearsed"] += sum(1 for k, count in enumerate(self.kept) if k != self.label and count)
                    self.measurement["samples"][name] += self.HOP
                self.kept[self.label] = min(32, self.kept[self.label] + 1)
                self.weights[self.blocks[0][0]] = (self.weights[self.blocks[0][0]] + 1) % 256
                if self.windows % 5 == 0:
                    self.updates += 1
            if not self.watch or self.watcher is None:
                continue
            scores = ",".join("0.800" if k == best else f"{0.2 / (len(self.classes) - 1):.3f}" for k in range(len(self.classes)))
            line = f"pred class={best} p=0.800 scores={scores} window={self.windows} us=950"
            if len(self.streams) > 1:
                line += f" stream={name}"
            if taught:
                line += f" label={self.label}"
            self.sock.sendto((line + "\n").encode("utf-8"), self.watcher)
            if taught and self.windows % 5 == 0:
                self.sock.sendto(f"train class={self.label} loss={1.0 / (1 + self.updates):.3f} windows=5 updates={self.updates}\n".encode("utf-8"), self.watcher)
