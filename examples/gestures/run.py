#!/usr/bin/env python3
"""Showcase: a board learns three movements, the displays in the network show what it recognises.

Leads through one session with a board that runs the sensor application as examples/gestures
builds it (prepare.py): every class is taught for some seconds while you do its movement, then
every class is checked, then the board saves what it learned and the script watches.

    python3 examples/gestures/run.py                    # finds the board in the network
    python3 examples/gestures/run.py --board 10.42.1.9  # this one
    python3 examples/gestures/run.py --teach 10 --check 6 --watch 60
    python3 examples/gestures/run.py --classes 0,2      # only these, in this order
    python3 examples/gestures/run.py --step             # waits for Enter before every movement

For every class the script counts down, says "now", and you do the movement until "stop". While a
class is taught the board trains itself: micro batches of its windows, and with every new window
one kept window of each class taught before (README.md). In the check a class counts as recognised
when at least --require of its windows got it (0.8). The steps also go as status lines into the
network (UDP 7010): the dashboards list them (boards/common/tools/edgeist_dashboard.py). The
displays of the MCBSTM32F200 and the Heltec WiFi Kit 8 show the class the board recognises, which
the board sends itself as a result, and nothing else: no steps, no status lines. The result of the
session, with its times, goes to build/gestures/run-<time>.json (--log).

Exit status: 0 when every class was recognised, 1 when not, 2 when the board did not answer.
"""
import argparse
import datetime
import json
import os
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "boards", "common", "tools"))
from net_discover import parse as parse_announcement  # noqa: E402
from net_status import send_status  # noqa: E402

COMMAND_PORT = 7012  # EDGEIST_BOARD_COMMAND_PORT
ANNOUNCE_PORT = 7007  # EDGEIST_BOARD_ANNOUNCE_PORT
DISPLAY_BOARDS = ("MCBSTM32F200", "HELTEC-WIFI-KIT-8")
# Predictions left out after "now": the windows that still hold samples from before the movement
# (a window is one second long and a prediction comes every half second).
MIXED_WINDOWS = 2


class ShowcaseError(RuntimeError):
    """The board did not answer, or answered with an error."""


# --- The lines of the sensor application ------------------------------------------------------------


def fields(line):
    """The key=value fields of a line ("pred class=1 p=0.816" -> {"class": "1", "p": "0.816"})."""
    return dict(field.split("=", 1) for field in line.split()[1:] if "=" in field)


def parse_info(line):
    """The answer to `info` as a dictionary, or None when it is not one of the sensor application."""
    if not line or not line.startswith("info ") or "channels=" not in line:
        return None
    found = fields(line)
    try:
        classes = int(found["classes"])
        info = {
            "board": found.get("board", "?"),
            "channels": [channel.split(":")[0] for channel in found["channels"].split(",") if channel],
            "rate": int(found.get("rate", 0)),
            "steps": int(found.get("steps", 0)),
            "classes": classes,
            "generation": int(found.get("generation", 0)),
            "training": found.get("training", "1") == "1",
            # Firmware from before 2026-11-24 says neither: it takes the samples and keeps nothing.
            "input": found.get("input", "samples"),
            "rehearsal": int(found.get("rehearsal", 0)),
        }
    except (KeyError, ValueError):
        return None
    names = found.get("labels", "").split(",") if found.get("labels") else []
    info["labels"] = [names[k] if k < len(names) and names[k] and not names[k].isdigit() else f"Klasse {k}" for k in range(classes)]
    return info


def parse_prediction(line):
    """(class, probability) of a `pred` line, else None."""
    if not line.startswith("pred "):
        return None
    found = fields(line)
    try:
        return int(found["class"]), float(found["p"])
    except (KeyError, ValueError):
        return None


def parse_training(line):
    """The loss of a `train` line (one micro batch), else None."""
    if not line.startswith("train "):
        return None
    try:
        return float(fields(line)["loss"])
    except (KeyError, ValueError):
        return None


# --- The board ------------------------------------------------------------------------------------------


class Board:
    """The command port of the sensor application: commands with their answers, and the lines it streams."""

    def __init__(self, address, port=COMMAND_PORT, wait=1.5, tries=3):
        self.address, self.port, self.wait, self.tries = address, port, wait, tries
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("", 0))
        self.sock.settimeout(0.1)
        self.pending = []  # stream lines that arrived while a command waited for its answer

    def close(self):
        self.sock.close()

    def _receive(self):
        try:
            data, _ = self.sock.recvfrom(2048)
        except (socket.timeout, BlockingIOError):
            return []
        except OSError:
            return []
        return [line.strip() for line in data.decode("utf-8", "replace").splitlines() if line.strip()]

    def command(self, text, wait=None, tries=None):
        """Sends a command and returns its answer (a line that starts with ok, error or info). A WLAN
        loses a datagram now and then: the command is sent again when no answer comes."""
        for _ in range(tries or self.tries):
            self.sock.sendto(text.encode("utf-8"), (self.address, self.port))
            end = time.monotonic() + (wait or self.wait)
            while time.monotonic() < end:
                for line in self._receive():
                    if line.startswith(("ok", "error", "info")):
                        return line
                    self.pending.append(line)
        raise ShowcaseError(f"no answer from {self.address}:{self.port} to \"{text}\"")

    def expect_ok(self, text, wait=None, tries=None):
        answer = self.command(text, wait, tries)
        if not answer.startswith("ok"):
            raise ShowcaseError(f"{self.address} answered \"{answer}\" to \"{text}\"")
        return answer

    def drain(self):
        """Throws away what has arrived so far (without waiting for more: a board may send faster than this reads)."""
        self.pending.clear()
        self.sock.setblocking(False)
        try:
            while self._receive():
                pass
        finally:
            self.sock.settimeout(0.1)

    def stream(self, seconds):
        """The lines the board sends within `seconds` (pred and train lines while watch is on)."""
        lines, self.pending = self.pending, []
        yield from lines
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            yield from self._receive()


def discover(seconds, port=ANNOUNCE_PORT):
    """The boards that announce themselves within `seconds`: address -> announcement."""
    found = {}
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)  # the dashboard listens there too
        sock.bind(("", port))
        sock.settimeout(0.25)
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                data, sender = sock.recvfrom(1024)
            except socket.timeout:
                continue
            announcement = parse_announcement(data.decode("utf-8", "replace"))
            if announcement:
                found[announcement.get("ip", sender[0])] = announcement
    finally:
        sock.close()
    return found


def sensor_boards(addresses, port=COMMAND_PORT, wait=1.0, tries=2):
    """Of these addresses, those whose board runs the sensor application: [(address, info)]. All are
    asked at once (`info`), and those without an answer once more."""
    found = {}
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind(("", 0))
        sock.settimeout(0.1)
        for _ in range(tries):
            asked = [address for address in addresses if address not in found]
            if not asked:
                break
            for address in asked:
                try:
                    sock.sendto(b"info", (address, port))
                except OSError:
                    pass  # no route to this one
            end = time.monotonic() + wait
            while time.monotonic() < end and any(address not in found for address in asked):
                try:
                    data, sender = sock.recvfrom(2048)
                except (socket.timeout, OSError):
                    continue
                info = parse_info(data.decode("utf-8", "replace").strip())
                if info and sender[0] in asked:
                    found[sender[0]] = info
    finally:
        sock.close()
    return [(address, found[address]) for address in addresses if address in found]


# --- The session ----------------------------------------------------------------------------------------


class Showcase:
    """One session with a board. `out` prints, `status` sends a status line into the network,
    `sleep` waits; `presenter(k)` is called at "now" of class k (None: a person reads the screen)."""

    def __init__(self, board, info, options, out=print, status=send_status, sleep=time.sleep, presenter=None):
        self.board, self.info, self.options = board, info, options
        self.out, self.status, self.sleep, self.presenter = out, status, sleep, presenter
        self.width = max(len(label) for label in info["labels"])

    def name(self, k):
        return self.info["labels"][k] if 0 <= k < len(self.info["labels"]) else f"Klasse {k}"

    def say(self, text):
        if self.options.status:
            self.status(text)

    def cue(self, k):
        """Counts down to the movement of class k and waits until the windows hold nothing else."""
        if self.options.step:
            input(f"  {self.name(k)}: Enter when ready ")
        for second in range(self.options.countdown, 0, -1):
            self.out(f"  {self.name(k):<{self.width}}  in {second} ...")
            self.sleep(1.0)
        self.out(f"  {self.name(k):<{self.width}}  NOW")
        if self.presenter:
            self.presenter(k)
        self.sleep(self.options.lead)

    def teach(self, k):
        self.say(f"Anlernen: {self.name(k)}")
        self.cue(k)
        started = time.monotonic()
        self.board.drain()
        self.board.expect_ok(f"label {k}")
        losses, windows = [], 0
        try:
            for line in self.board.stream(self.options.teach):
                loss = parse_training(line)
                if loss is not None:
                    losses.append(loss)
                elif parse_prediction(line):
                    windows += 1
        finally:
            self.board.expect_ok("label off")
        # `label off` closes the open micro batch: its line came just before the answer.
        losses += [loss for loss in map(parse_training, self.board.pending) if loss is not None]
        seconds = time.monotonic() - started
        if losses:
            self.out(f"  {self.name(k):<{self.width}}  stop: {windows} windows, loss of the micro batches {losses[0]:.3f} -> {losses[-1]:.3f}")
        else:
            self.out(f"  {self.name(k):<{self.width}}  stop: {windows} windows, no training line arrived")
        return {"class": k, "name": self.name(k), "seconds": round(seconds, 2), "windows": windows, "batches": len(losses),
                "first_loss": losses[0] if losses else None, "last_loss": losses[-1] if losses else None}

    def check(self, k):
        self.say(f"Prüfen: {self.name(k)}")
        self.cue(k)
        self.board.drain()
        predictions = [found[0] for found in map(parse_prediction, self.board.stream(self.options.check)) if found][MIXED_WINDOWS:]
        right = sum(1 for predicted in predictions if predicted == k)
        others = {}
        for predicted in predictions:
            if predicted != k:
                others[self.name(predicted)] = others.get(self.name(predicted), 0) + 1
        share = right / len(predictions) if predictions else 0.0
        mistaken = f" ({', '.join(f'{count} {name}' for name, count in sorted(others.items()))})" if others else ""
        self.out(f"  {self.name(k):<{self.width}}  {right} of {len(predictions)} windows{mistaken}")
        return {"class": k, "name": self.name(k), "windows": len(predictions), "right": right, "share": round(share, 3), "others": others}

    def watch(self, seconds):
        """Prints every change of class for `seconds` (None: until Ctrl-C)."""
        last = None
        end = None if seconds is None else time.monotonic() + seconds
        while end is None or time.monotonic() < end:
            for line in self.board.stream(0.5):
                found = parse_prediction(line)
                if found and found[0] != last:
                    last = found[0]
                    self.out(f"  {datetime.datetime.now().strftime('%H:%M:%S')}  {self.name(last)} {round(found[1] * 100)} %")

    def run(self):
        options, info = self.options, self.info
        classes = options.classes if options.classes is not None else list(range(info["classes"]))
        result = {"board": info["board"], "address": self.board.address, "info": info, "started": datetime.datetime.now().isoformat(timespec="seconds"),
                  "teach_seconds": options.teach, "check_seconds": options.check, "taught": [], "checked": [], "generation": None}
        if not options.keep:
            self.board.expect_ok("forget")
            self.out("The board starts from its factory weights.")
        self.board.expect_ok("watch on")
        try:
            self.say("Showcase: Gesten lernen")
            self.out(f"Teaching, {options.teach:g} s each. Do the movement from NOW until stop.")
            for k in classes:
                result["taught"].append(self.teach(k))
            self.out(f"Checking, {options.check:g} s each.")
            for k in classes:
                result["checked"].append(self.check(k))
            if options.save:
                started = time.monotonic()
                answer = self.board.expect_ok("save", wait=15.0, tries=1)
                result["generation"] = int(answer.split()[-1]) if answer.split()[-1].isdigit() else None
                result["save_seconds"] = round(time.monotonic() - started, 2)
                self.out(f"Saved as checkpoint generation {result['generation']}: a reset or a power cycle keeps what the board learned.")
                self.say(f"Gespeichert: Gen. {result['generation']}")
            recognised = [entry for entry in result["checked"] if entry["windows"] > 0 and entry["share"] >= options.require]
            result["recognised"] = len(recognised)
            result["passed"] = len(recognised) == len(classes)
            self.out(f"Result: {len(recognised)} of {len(classes)} classes recognised in at least {options.require:.0%} of their windows.")
            if options.watch != 0:
                self.out("Watching" + (" (Ctrl-C ends)" if options.watch < 0 else f" for {options.watch:g} s") + ": the displays follow.")
                try:
                    self.watch(None if options.watch < 0 else options.watch)
                except KeyboardInterrupt:
                    self.out("")
        finally:
            try:
                self.board.command("label off")
                self.board.command("watch off")
            except ShowcaseError:
                pass
        return result


def describe(address, info, displays=None, out=print):
    """Prints what the board is and warns when its firmware is not the showcase's. `displays`: the
    boards with a display seen in the network, [(address, name)]; None: nobody looked."""
    statistics = info["input"] == "statistics"
    out(f"Sensor board: {info['board']} at {address}: {len(info['channels'])} channels at {info['rate']} Hz, "
        + (f"the statistics of {info['steps']} samples" if statistics else f"windows of {info['steps']} samples") + " as model input, "
        + (f"rehearsal with {info['rehearsal']} windows per class" if info["rehearsal"] else "no rehearsal")
        + f", checkpoint generation {info['generation']}")
    out("Classes: " + ", ".join(f"{k} {label}" for k, label in enumerate(info["labels"])))
    if displays:
        out("Displays in the network: " + ", ".join(f"{name} ({address})" for address, name in displays))
    elif displays is not None:
        out("No board with a display announces itself (MCBSTM32F200, Heltec WiFi Kit 8): the board still sends its class into the network.")
    if not info["training"]:
        raise ShowcaseError("this firmware was built without training (EDGEIST_ENABLE_TRAINING)")
    if not statistics or not info["rehearsal"]:
        out("Note: this firmware was not built for the showcase (examples/gestures/prepare.py): "
            + ("with the samples as model input a movement such as shaking is not learned in seconds" if not statistics else "")
            + ("; " if not statistics and not info["rehearsal"] else "")
            + ("without rehearsal the class taught last wins" if not info["rehearsal"] else "") + ".")


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--board", help="address of the sensor board (default: the one that announces itself and answers `info`)")
    parser.add_argument("--port", type=int, default=COMMAND_PORT, help="its command port (EDGEIST_BOARD_COMMAND_PORT)")
    parser.add_argument("--teach", type=float, default=15.0, help="seconds a class is taught (default 15)")
    parser.add_argument("--check", type=float, default=8.0, help="seconds a class is checked (default 8)")
    parser.add_argument("--classes", help="classes to teach, in this order (default: all, 0,1,2,...)")
    parser.add_argument("--countdown", type=int, default=3, help="seconds counted down before a movement (default 3)")
    parser.add_argument("--lead", type=float, default=1.5, help="seconds between NOW and the first window that counts (default 1.5)")
    parser.add_argument("--step", action="store_true", help="wait for Enter before every movement")
    parser.add_argument("--keep", action="store_true", help="do not start from the factory weights (continue with what the board knows)")
    parser.add_argument("--no-save", dest="save", action="store_false", help="do not save a checkpoint at the end")
    parser.add_argument("--no-status", dest="status", action="store_false", help="send no status lines into the network")
    parser.add_argument("--watch", type=float, default=None,
                        help="afterwards print the changes of class for this many seconds; -1: until Ctrl-C (the default at a terminal), 0: not")
    parser.add_argument("--require", type=float, default=0.8, help="share of its windows a class needs to count as recognised (default 0.8)")
    parser.add_argument("--discover", type=float, default=7.0, help="seconds to listen for the boards' announcements (default 7)")
    parser.add_argument("--log", help="file for the result (default build/gestures/run-<time>.json; '-': none)")
    options = parser.parse_args(argv)
    if options.classes is not None:
        try:
            options.classes = [int(k) for k in options.classes.split(",") if k != ""]
        except ValueError:
            parser.error("--classes: a list of class numbers such as 0,1,2")
    if options.watch is None:
        options.watch = -1.0 if sys.stdin.isatty() else 0.0
    return options


def main(argv=None):
    options = parse_arguments(argv)
    try:
        announcements = discover(options.discover) if options.discover > 0 else {}
        displays = sorted((address, found.get("board", "?")) for address, found in announcements.items() if found.get("board") in DISPLAY_BOARDS)
        if options.discover <= 0:
            displays = None  # nobody looked
        if options.board:
            candidates = sensor_boards([options.board], options.port)
            if not candidates:
                raise ShowcaseError(f"{options.board}:{options.port} does not answer `info` (is the sensor application running there?)")
        else:
            candidates = sensor_boards(sorted(announcements), options.port)
            if not candidates:
                raise ShowcaseError("no board in the network runs the sensor application (boards seen: "
                                    + (", ".join(f"{found.get('board', '?')} {address}" for address, found in sorted(announcements.items())) or "none") + ")")
            if len(candidates) > 1:
                raise ShowcaseError("several boards run the sensor application, name one with --board: "
                                    + ", ".join(f"{info['board']} {address}" for address, info in candidates))
        address, info = candidates[0]
        describe(address, info, displays)
        if options.classes is not None and any(k < 0 or k >= info["classes"] for k in options.classes):
            raise ShowcaseError(f"--classes: the model has the classes 0 to {info['classes'] - 1}")
        board = Board(address, options.port)
        try:
            result = Showcase(board, info, options).run()
        finally:
            board.close()
    except ShowcaseError as error:
        print(f"run.py: {error}", file=sys.stderr)
        return 2
    result["displays"] = [name for _, name in displays or []]
    if options.log != "-":
        path = options.log or os.path.join(ROOT, "build", "gestures", f"run-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.json")
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        print(f"Result written to {os.path.relpath(path)}")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
