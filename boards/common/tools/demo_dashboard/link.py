"""Talking to the boards of a profile: their command port, the weights of the nodes, a teaching session.

Every board that runs the sensor application answers on UDP port 7012 (EDGEIST_BOARD_COMMAND_PORT,
boards/common/app/app_sensors.cpp): a source and a worker `info` (a worker also `weights`), the
head (or the board that runs the model alone) every command. This module is what the dashboard
does with that port; it computes nothing of the model: the boards infer and train, this PC only
tells them the class of the movement that is shown, asks, and keeps what they answer.

* ``Link``: one board's command port: a command and its answer, and the lines the board streams.
* ``collect_weights()``: reads from every node the parameters it trains and puts the trainable
  image of the model together from them.
* ``Session``: the head of a profile, in a thread of its own: what it recognises now, and the
  steps of a teaching session (countdown, teaching a class, checking a class, saving).
"""

from __future__ import annotations

import socket
import threading
import time
import zlib
from typing import Any, Callable

COMMAND_PORT = 7012  # EDGEIST_BOARD_COMMAND_PORT
STATUS_PORT = 7010  # EDGEIST_BOARD_STATUS_PORT
WEIGHTS_CHUNK = 448  # bytes of the trainable image in one answer (app_sensors.cpp: kWeightsChunk)
#: The first word of an answer to a command (everything else on the socket is the board's stream).
ANSWERS = ("ok", "error", "info", "weights", "sources")


class LinkError(RuntimeError):
    """A board did not answer, or answered something a command cannot go on with."""


def fields(line: str) -> dict[str, str]:
    """The key=value fields of a line ("pred class=1 p=0.816" -> {"class": "1", "p": "0.816"})."""
    return dict(field.split("=", 1) for field in line.split()[1:] if "=" in field)


def parse_info(line: str | None) -> dict | None:
    """The answer to `info` of any board of the sensor application, or None when it is not one."""
    if not line or not line.startswith("info "):
        return None
    found = fields(line)

    def number(key: str, default: int = 0) -> int:
        try:
            return int(found.get(key, default))
        except ValueError:
            return default

    info: dict[str, Any] = {"board": found.get("board", "?"), "role": found.get("role", "alone"), "raw": line}
    if info["role"] == "source":
        info.update({"name": found.get("name", ""), "rate": number("rate"), "target": found.get("target", ""), "sent": number("sent"),
                     "failed": number("failed"), "read_errors": number("read_errors"),
                     "channels": [channel.split(":")[0] for channel in found.get("channels", "").split(",") if channel]})
        return info
    node, _, count = found.get("node", "0/1").partition("/")
    first, _, last = found.get("layers", "0-0").partition("-")
    try:
        info.update({"node": int(node), "nodes": int(count or 1), "first": int(first), "last": int(last or 0)})
    except ValueError:
        return None
    info.update({"model": found.get("model", ""), "trainable": number("trainable"), "own": number("own"), "crc": found.get("crc", ""),
                 "generation": number("generation"), "persistent": found.get("persistent", "1") == "1", "capacity": number("capacity"),
                 "training": found.get("training", "1") == "1"})
    if "classes" not in found:
        return info  # a worker
    classes = number("classes")
    names = found.get("labels", "").split(",") if found.get("labels") else []
    info.update({
        "classes": classes,
        "labels": [names[k].replace("_", " ") if k < len(names) and names[k] and not names[k].isdigit() else f"Klasse {k}" for k in range(classes)],
        "channels": [channel.split(":")[0] for channel in found.get("channels", "").split(",") if channel],
        "rate": number("rate"), "steps": number("steps"), "hop": number("hop", 1), "updates": number("updates"),
        "input": found.get("input", "samples"), "rehearsal": number("rehearsal"), "fusion": found.get("fusion", "fused"),
        "kept": [int(value) for value in found.get("kept", "").split(",") if value.isdigit()],
        "streams": [{"name": part.split(":")[0], "channels": int(part.split(":")[1])} for part in found.get("streams", "").split(",")
                    if part.count(":") == 1 and part.split(":")[1].isdigit()],
        "sources": [{"name": part.split(":")[0], "channels": int(part.split(":")[1]), "state": part.split(":")[2]}
                    for part in found.get("sources", "").split(",") if part.count(":") == 2 and part.split(":")[1].isdigit()],
        "cluster": found.get("cluster", "up"),
    })
    return info


def parse_sources(line: str | None) -> list[dict]:
    """The answer to `sources`: what arrived of every source of the head."""
    if not line or not line.startswith("sources"):
        return []
    out = []
    for part in line.split()[1:]:
        pieces = part.split(":")
        if len(pieces) < 3 or not pieces[1].isdigit():
            continue
        entry: dict[str, Any] = {"name": pieces[0], "channels": int(pieces[1]), "state": pieces[2]}
        for piece in pieces[3:]:
            key, _, value = piece.partition("=")
            if value.isdigit():
                entry[key] = int(value)
        out.append(entry)
    return out


def parse_prediction(line: str) -> dict | None:
    """A `pred` line: the class, its probability, every probability, the stream and the class that is taught."""
    if not line.startswith("pred "):
        return None
    found = fields(line)
    try:
        prediction = {"class": int(found["class"]), "p": float(found["p"]), "scores": [float(value) for value in found.get("scores", "").split(",") if value],
                      "stream": found.get("stream", ""), "window": int(found.get("window", 0)), "us": int(found.get("us", 0))}
    except (KeyError, ValueError):
        return None
    prediction["label"] = int(found["label"]) if found.get("label", "").isdigit() else None
    return prediction


def parse_training(line: str) -> dict | None:
    """A `train` line: one micro batch (its class, its mean loss, its windows, the optimizer steps so far)."""
    if not line.startswith("train "):
        return None
    found = fields(line)
    try:
        return {"class": int(found["class"]), "loss": float(found["loss"]), "windows": int(found.get("windows", 0)), "updates": int(found.get("updates", 0))}
    except (KeyError, ValueError):
        return None


class Link:
    """The command port of one board: commands with their answers, and the lines it streams (while `watch` is on)."""

    def __init__(self, address: str, port: int | None = None, wait: float = 1.0, tries: int = 3) -> None:
        self.address, self.port, self.wait, self.tries = address, port or COMMAND_PORT, wait, tries
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("", 0))
        self.sock.settimeout(0.05)
        self.pending: list[str] = []  # stream lines that arrived while a command waited for its answer

    def close(self) -> None:
        self.sock.close()

    def __enter__(self) -> "Link":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _receive(self) -> list[str]:
        try:
            data, _ = self.sock.recvfrom(4096)
        except OSError:  # a timeout, or the socket was closed
            return []
        return [line.strip() for line in data.decode("utf-8", "replace").splitlines() if line.strip()]

    def command(self, text: str, wait: float | None = None, tries: int | None = None, expect: tuple[str, ...] = ANSWERS) -> str:
        """Sends a command and returns its answer. A WLAN loses a datagram now and then: the command is sent
        again when no answer comes. LinkError when the board stays silent."""
        for _ in range(tries or self.tries):
            try:
                self.sock.sendto(text.encode("utf-8"), (self.address, self.port))
            except OSError as error:
                raise LinkError(f"{self.address}:{self.port} cannot be reached: {error}") from error
            end = time.monotonic() + (wait or self.wait)
            while time.monotonic() < end:
                for line in self._receive():
                    if line.split(" ", 1)[0] in expect:
                        return line
                    self.pending.append(line)
        raise LinkError(f"no answer from {self.address}:{self.port} to \"{text}\"")

    def ok(self, text: str, wait: float | None = None, tries: int | None = None) -> str:
        answer = self.command(text, wait, tries, ("ok", "error"))
        if not answer.startswith("ok"):
            raise LinkError(f"{self.address} answered \"{answer}\" to \"{text}\"")
        return answer

    def info(self, wait: float | None = None, tries: int | None = None) -> dict:
        info = parse_info(self.command("info", wait, tries, ("info", "error")))
        if info is None:
            raise LinkError(f"{self.address} does not answer `info` as the sensor application does")
        return info

    def take(self) -> list[str]:
        """The stream lines that have arrived, without waiting for more (a board may send faster than this reads)."""
        lines, self.pending = self.pending, []
        self.sock.setblocking(False)
        try:
            for _ in range(256):
                more = self._receive()
                if not more:
                    break
                lines += more
        finally:
            self.sock.settimeout(0.05)
        return lines

    def weights(self, offset: int, count: int) -> bytes:
        """`count` bytes of the board's trainable image from `offset`, read in chunks."""
        data = bytearray()
        while len(data) < count:
            chunk = min(WEIGHTS_CHUNK, count - len(data))
            answer = self.command(f"weights {offset + len(data)} {chunk}", expect=("weights", "error"))
            parts = answer.split(" ")
            if len(parts) != 4 or parts[0] != "weights" or parts[1] != str(offset + len(data)) or parts[2] != str(chunk) or len(parts[3]) != 2 * chunk:
                raise LinkError(f"{self.address} answered \"{answer[:80]}\" to `weights {offset + len(data)} {chunk}`")
            try:
                data += bytes.fromhex(parts[3])
            except ValueError as error:
                raise LinkError(f"{self.address}: the answer to `weights` is not hex") from error
        return bytes(data)


def send_status(text: str, port: int = STATUS_PORT) -> None:
    """One status line as a broadcast (boards/common/tools/net_status.py): the dashboards list it. The displays
    of the boards do not show status lines; they show the class the head recognises."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.sendto(text.encode("utf-8")[:120], ("255.255.255.255", port))
    except OSError:
        pass  # no network: the session still runs


def collect_weights(nodes: list[dict], blocks: list[dict], factory: bytes, connect: Callable[[str], Link] = Link) -> dict:
    """Reads from every node the parameters it trains and puts the trainable image together.

    ``nodes``: [{"board", "address", "first", "last"}] in node order; ``blocks``: the blocks of the trainable
    image as edgeist-plan-model lists them ([{layer, offset, bytes}]); ``factory``: the trainable image the
    nodes were flashed with, which gives the bytes no node trains. Every node is asked for the blocks of
    its own layers, and the CRC-32 it reports over them (`info`: crc=) is compared with what arrived.
    Returns {"image": bytes, "nodes": [what each node reported and delivered]}. LinkError when a node does
    not answer, runs other layers than the profile says, or changed its weights while they were read.
    """
    image = bytearray(factory)
    report = []
    for node in nodes:
        with connect(node["address"]) as link:
            before = link.info()
            if before.get("role") == "source" or (before.get("first"), before.get("last")) != (node["first"], node["last"]):
                raise LinkError(f"{node['board']} at {node['address']} runs layers {before.get('first')} to {before.get('last')} "
                                f"({before.get('role')}), the profile gives it {node['first']} to {node['last']}: deploy the profile first")
            if before.get("trainable") != len(factory):
                raise LinkError(f"{node['board']} holds a trainable image of {before.get('trainable')} bytes, the profile's model has {len(factory)}")
            own = [block for block in blocks if node["first"] <= block["layer"] < node["last"]]
            crc = 0
            total = 0
            for block in own:
                data = link.weights(block["offset"], block["bytes"])
                image[block["offset"]: block["offset"] + block["bytes"]] = data
                crc = zlib.crc32(data, crc)
                total += block["bytes"]
            after = link.info()
            if after.get("crc") != before.get("crc"):
                raise LinkError(f"{node['board']} changed its weights while they were read: stop teaching (label off) and collect again")
            if total != before.get("own") or f"{crc & 0xFFFFFFFF:08x}" != before.get("crc"):
                raise LinkError(f"{node['board']}: {total} bytes with CRC {crc & 0xFFFFFFFF:08x} arrived, the board reports {before.get('own')} bytes "
                                f"with CRC {before.get('crc')}")
            report.append({"board": node["board"], "address": node["address"], "first": node["first"], "last": node["last"], "bytes": total,
                           "crc": before.get("crc"), "generation": before.get("generation"), "persistent": before.get("persistent"),
                           "blocks": own})
    return {"image": bytes(image), "nodes": report}


class Session:
    """The head of a profile: what it recognises, and a teaching session, step by step.

    A thread owns the head's command port. The page reads ``state()`` and queues ``steps`` (a
    countdown, teaching a class, checking a class, saving); the thread sends the commands when their
    time has come and keeps what the head answers and streams. Nothing here computes with the model.
    """

    HISTORY = 240  # predictions kept per stream
    LOSSES = 120

    def __init__(self, address: str, classes: list[str], status: Callable[[str], None] = send_status, connect: Callable[[str], Link] = Link,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.address = address
        self.classes = list(classes)
        self.status = status
        self.clock = clock
        self.link = connect(address)
        self.lock = threading.Lock()
        self.running = True
        self.error: str | None = None
        self.info: dict | None = None
        self.sources: list[dict] = []
        self.streams: dict[str, dict] = {}
        self.losses: list[dict] = []
        self.log: list[dict] = []
        self.steps: list[dict] = []  # waiting
        self.step: dict | None = None  # running
        self.results: list[dict] = []  # of the steps that ended
        self.requests: list[tuple[str, threading.Event, dict]] = []
        self.last_info = 0.0
        self.silent_since: float | None = None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    # --- For the page (any thread) ---------------------------------------------------------------------

    def close(self) -> None:
        self.running = False
        self.thread.join(timeout=3)
        try:
            self.link.command("watch off", wait=0.3, tries=1)
        except LinkError:
            pass
        self.link.close()

    def name(self, k: int | None) -> str:
        return self.classes[k] if k is not None and 0 <= k < len(self.classes) else f"Klasse {k}"

    def note(self, text: str) -> None:
        self.log.append({"time": time.time(), "text": text})
        del self.log[:-80]

    def state(self) -> dict:
        with self.lock:
            now = self.clock()
            step = None
            if self.step:
                step = {key: value for key, value in self.step.items() if key not in ("tally", "until", "counting_from")}
                step["remaining"] = max(0.0, min(self.step["until"] - now, float(self.step.get("seconds", 0))))
            return {"address": self.address, "error": self.error, "info": self.info, "sources": list(self.sources),
                    "streams": {name: {**stream, "age": now - stream["at"], "history": stream["history"][-60:]} for name, stream in self.streams.items()},
                    "losses": self.losses[-self.LOSSES:], "log": self.log[-40:], "step": step,
                    "waiting": [dict(waiting) for waiting in self.steps], "results": self.results[-40:],
                    "busy": bool(self.step or self.steps)}

    def request(self, command: str, wait: float = 6.0) -> dict:
        """A command the session's thread sends between two reads of the stream; returns {"answer"} or {"error"}."""
        done = threading.Event()
        box: dict = {}
        with self.lock:
            self.requests.append((command, done, box))
        if not done.wait(wait + 2.0):
            return {"error": f"the session did not get to \"{command}\""}
        return box

    def queue(self, steps: list[dict]) -> None:
        """Adds steps: {"kind": "countdown"|"teach"|"check"|"save"|"forget", "class": k, "seconds": s, "stream": name}."""
        with self.lock:
            self.steps += [dict(step) for step in steps]

    def stop_steps(self) -> None:
        with self.lock:
            self.steps.clear()
            if self.step:
                self.step["until"] = self.clock()
                self.step["stopped"] = True

    # --- The thread ---------------------------------------------------------------------------------------

    def run(self) -> None:
        while self.running:
            try:
                self.pass_once()
            except LinkError as error:
                with self.lock:
                    self.error = str(error)
                    if self.silent_since is None:
                        self.silent_since = self.clock()
                        self.note(f"The head does not answer: {error}")
                    self.abandon("the head did not answer")
                time.sleep(1.0)

    def abandon(self, why: str) -> None:
        """Ends the running step and drops the waiting ones (lock held)."""
        if self.step:
            self.results.append({**{key: value for key, value in self.step.items() if key not in ("tally", "until", "counting_from")},
                                 "ended": time.time(), "failed": why})
            self.step = None
        self.steps.clear()

    def pass_once(self) -> None:
        now = self.clock()
        if now - self.last_info > 2.0 or self.info is None:
            info = self.link.info(wait=0.8, tries=2)
            sources = parse_sources(self.link.command("sources", wait=0.8, tries=2, expect=("sources", "error"))) if info.get("classes") else []
            if self.info is None or self.error:
                self.link.command("watch on", wait=0.8, tries=2, expect=("ok", "error"))
            with self.lock:
                self.info, self.sources, self.error, self.silent_since = info, sources, None, None
            self.last_info = now
        with self.lock:
            requests, self.requests = self.requests, []
        for command, done, box in requests:
            try:
                box["answer"] = self.link.command(command, wait=6.0 if command in ("save", "forget") else 1.5,
                                                  tries=1 if command in ("save", "forget") else 3)
                with self.lock:
                    self.note(f"{command}: {box['answer']}")
            except LinkError as error:
                box["error"] = str(error)
            done.set()
            self.last_info = 0.0  # what `info` says may have changed
        self.advance()
        lines = self.link.take()
        if not lines:
            time.sleep(0.02)
        with self.lock:
            for line in lines:
                self.take_line(line)

    def take_line(self, line: str) -> None:
        now = self.clock()
        prediction = parse_prediction(line)
        if prediction is not None:
            name = prediction["stream"] or "all"
            stream = self.streams.setdefault(name, {"history": []})
            stream.update({"class": prediction["class"], "p": prediction["p"], "scores": prediction["scores"], "label": prediction["label"], "at": now,
                           "us": prediction["us"]})
            stream["history"].append({"class": prediction["class"], "p": prediction["p"], "label": prediction["label"], "time": time.time()})
            del stream["history"][:-self.HISTORY]
            step = self.step
            if step and step["kind"] == "check" and now >= step["counting_from"] and step.get("stream") in (None, "", name):
                tally = step["tally"].setdefault(name, {"windows": 0, "right": 0})
                tally["windows"] += 1
                tally["right"] += 1 if prediction["class"] == step["class"] else 0
            if step and step["kind"] == "teach" and prediction["label"] == step["class"]:
                step["windows"] = step.get("windows", 0) + 1
            return
        training = parse_training(line)
        if training is not None:
            self.losses.append({**training, "time": time.time()})
            del self.losses[:-4 * self.LOSSES]
            if self.step and self.step["kind"] == "teach":
                self.step.setdefault("losses", []).append(training["loss"])

    def advance(self) -> None:
        """Ends the step whose time is up and starts the next one."""
        now = self.clock()
        with self.lock:
            step = self.step
            if step is not None and now < step["until"]:
                return
        if step is not None:
            self.finish(step)
        with self.lock:
            if self.step is not None or not self.steps:
                return
            step = self.steps.pop(0)
            # It is the running step from now on, also while its first command waits for an answer.
            step.update({"until": float("inf"), "name": self.name(step.get("class")) if step.get("class") is not None else ""})
            self.step = step
        self.start(step)

    def start(self, step: dict) -> None:
        kind = step["kind"]
        k = step.get("class")
        seconds = float(step.get("seconds", 0))
        step.update({"started": time.time(), "until": self.clock() + seconds, "name": self.name(k) if k is not None else ""})
        suffix = f" {step['stream']}" if step.get("stream") else ""
        try:
            if kind == "countdown":
                self.status(f"Gleich: {step['name']}")
            elif kind == "teach":
                self.link.ok(f"label {k}{suffix}")
                self.status(f"Anlernen: {step['name']}")
            elif kind == "check":
                # The first windows after the cue still hold samples of what was done before.
                info = self.info or {}
                lead = (info.get("steps", 25) / max(1, info.get("rate", 25))) + 0.5
                step["counting_from"] = self.clock() + min(lead, seconds / 2.0)
                step["tally"] = {}
                self.status(f"Prüfen: {step['name']}")
            elif kind == "save":
                answer = self.link.command("save", wait=8.0, tries=1, expect=("ok", "error"))
                step["answer"] = answer
                self.status("Gespeichert" if answer.startswith("ok") else "Nicht gespeichert")
                self.last_info = 0.0
            elif kind == "forget":
                step["answer"] = self.link.command("forget", wait=8.0, tries=1, expect=("ok", "error"))
                self.status("Werksgewichte")
                self.last_info = 0.0
        except LinkError as error:
            step["failed"] = str(error)
            step["until"] = self.clock()
        with self.lock:
            self.step = step
            self.note({"countdown": f"Next: {step['name']}", "teach": f"Teaching {step['name']} for {seconds:g} s",
                       "check": f"Checking {step['name']} for {seconds:g} s", "save": f"save: {step.get('answer', step.get('failed', ''))}",
                       "forget": f"forget: {step.get('answer', step.get('failed', ''))}"}[kind])

    def finish(self, step: dict) -> None:
        if step["kind"] == "teach" and not step.get("failed"):
            try:
                self.link.ok("label off")
            except LinkError as error:
                step["failed"] = str(error)
            self.last_info = 0.0
        result = {key: value for key, value in step.items() if key not in ("tally", "until", "counting_from")}
        result["ended"] = time.time()
        if step["kind"] == "check":
            result["streams"] = step.get("tally", {})
            windows = sum(tally["windows"] for tally in result["streams"].values())
            right = sum(tally["right"] for tally in result["streams"].values())
            result.update({"windows": windows, "right": right})
        with self.lock:
            self.results.append(result)
            self.step = None
            if step["kind"] == "check":
                self.note(f"{step['name']}: recognised in {result['right']} of {result['windows']} windows")
            if step.get("failed"):
                self.note(f"{step['kind']} failed: {step['failed']}")
                self.steps.clear()


def guided_steps(classes: list[str], teach: float, check: float, countdown: float, save: bool = True) -> list[dict]:
    """The steps of a whole session: every class taught one after the other, every class checked, the weights saved."""
    steps: list[dict] = []
    for kind, seconds in (("teach", teach), ("check", check)):
        for k in range(len(classes)):
            if countdown > 0:
                steps.append({"kind": "countdown", "class": k, "seconds": countdown})
            steps.append({"kind": kind, "class": k, "seconds": seconds})
    if save:
        steps.append({"kind": "save", "seconds": 0})
    return steps
