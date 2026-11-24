#!/usr/bin/env python3
"""Captures the log of the board from its serial port (Linux, macOS; standard library only).

    python3 examples/train_compare/capture_log.py --list
    python3 examples/train_compare/capture_log.py --port /dev/ttyACM0 --out build/train_compare/mobilenet/board.log

Start it, then press the black RESET button of the board (or flash the firmware, which
resets it). The script writes every line it receives to the file and stops by itself when a
complete run of the device program has arrived: an ``@tc begin`` line and, after it, an
``@tc end`` line. Ctrl+C stops it earlier. ``compare.py --device <file>`` reads the result.

The port is the virtual COM port of the board's ST-LINK: ``/dev/ttyACM<n>`` on Linux,
``/dev/cu.usbmodem<n>`` on macOS. ``--list`` shows the ports that look like one; without
``--port`` the script uses the port if there is exactly one. It is opened with 115200 baud,
8 data bits, no parity, 1 stop bit, the setting of the NUCLEO-H563ZI firmware. On Windows,
log the port to a file with a terminal program instead; ``compare.py`` reads such a file as
well.

Exit status: 0 = a complete run was captured, 1 = the port could not be opened, no
complete run arrived within ``--timeout`` seconds, or the capture was stopped.

This script has been tested against a pseudo-terminal that plays the board, not with a
board.
"""

from __future__ import annotations

import argparse
import glob
import os
import select
import sys
import time
from dataclasses import dataclass

PREFIX = b"@tc "
#: Lines of these kinds are counted instead of shown: there are hundreds of them.
QUIET_TAGS = (b"out", b"p", b"step")
#: Seconds after which the count of such lines is shown although no other line arrived.
PROGRESS_SECONDS = 5.0
#: Where the virtual COM port of an ST-LINK appears: Linux (by the name of the adapter, then
#: by number), macOS.
PORT_PATTERNS = ("/dev/serial/by-id/*STLINK*", "/dev/serial/by-id/*STMicroelectronics*", "/dev/ttyACM*", "/dev/cu.usbmodem*")


def candidate_ports(patterns: tuple[str, ...] | None = None) -> list[str]:
    """Serial ports that can be the ST-LINK of a board; a port that two patterns find is listed once."""
    found: list[str] = []
    seen: set[str] = set()
    for pattern in PORT_PATTERNS if patterns is None else patterns:
        for path in sorted(glob.glob(pattern)):
            real = os.path.realpath(path)
            if real not in seen:
                seen.add(real)
                found.append(path)
    return found


def open_port(path: str, baud: int) -> int:
    """Opens a serial port in raw mode with 8N1 and the given speed; returns the file descriptor."""
    import termios  # pylint: disable=import-outside-toplevel  (not available on Windows)

    speed = getattr(termios, f"B{baud}", None)
    if speed is None:
        raise OSError(f"{baud} baud is not a speed this system knows")
    descriptor = os.open(path, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        attributes = termios.tcgetattr(descriptor)
        attributes[0] = 0  # input: no translation of CR, no flow control
        attributes[1] = 0  # output: nothing
        attributes[2] = (attributes[2] & ~(termios.PARENB | termios.CSTOPB | termios.CSIZE)) | termios.CS8 | termios.CREAD | termios.CLOCAL
        attributes[3] = 0  # local: no echo, no line editing, no signals
        attributes[4] = speed
        attributes[5] = speed
        termios.tcsetattr(descriptor, termios.TCSANOW, attributes)
    except termios.error as error:  # not an OSError: a file or a device that is no terminal
        os.close(descriptor)
        raise OSError(f"it is not a serial port ({error.args[-1]})") from error
    except Exception:
        os.close(descriptor)
        raise
    return descriptor


@dataclass
class Progress:
    """What a capture received; :func:`capture` updates it while it runs."""

    complete: bool = False
    received_bytes: int = 0
    lines: int = 0
    #: Lines of the device log (``@tc ...``).
    log_lines: int = 0
    #: An ``@tc begin`` line was seen.
    began: bool = False

    def what_is_missing(self, port: str, timeout: float) -> str:
        """Why there is no complete run after ``timeout`` seconds, and what to do about it."""
        if self.received_bytes == 0:
            return (
                f"nothing was received from {port}. Check that this is the port of the board (--list), that the board "
                "runs the train_compare firmware and was reset after the capture started (black RESET button), and "
                "that no other program reads the port"
            )
        if self.log_lines == 0:
            return (
                f"{self.received_bytes} bytes arrived, but no line of the log ('@tc ...'): the board runs another "
                "firmware, or the speed of the port is not that of the firmware (115200 baud)"
            )
        if not self.began:
            return "the capture started in the middle of a run; start it again and reset the board afterwards"
        return f"the run began but did not end: it is still running (pass a larger --timeout than {timeout:g}) or the board stopped"


def capture(descriptor: int, out, timeout: float, show=None, progress: Progress | None = None) -> Progress:
    """Copies lines from ``descriptor`` to ``out`` until a complete run has passed or ``timeout`` seconds are over.

    ``show`` is called with a text for the console: the lines that are not part of long
    lists, and a count of the others. ``progress`` is updated while the capture runs, so
    that a caller who interrupts it knows what arrived.
    """
    progress = progress if progress is not None else Progress()
    deadline = time.monotonic() + timeout
    pending = b""
    hidden = 0
    last_shown = time.monotonic()

    def show_hidden() -> None:
        nonlocal hidden, last_shown
        if hidden and show is not None:
            show(f"... {hidden} lines (out, p, step)")
        hidden = 0
        last_shown = time.monotonic()

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return progress
        readable, _, _ = select.select([descriptor], [], [], min(remaining, 1.0))
        if not readable:
            continue
        try:
            data = os.read(descriptor, 4096)
        except BlockingIOError:
            continue
        if not data:  # the other side closed the port
            time.sleep(0.05)
            continue
        progress.received_bytes += len(data)
        pending += data
        while b"\n" in pending:
            line, pending = pending.split(b"\n", 1)
            out.write(line.rstrip(b"\r") + b"\n")
            out.flush()
            progress.lines += 1
            text = line.strip()
            start = text.find(PREFIX)
            tag = text[start + len(PREFIX) :].split(b" ", 1)[0] if start >= 0 else b""
            progress.log_lines += 1 if start >= 0 else 0
            if tag in QUIET_TAGS:
                hidden += 1
                if time.monotonic() - last_shown >= PROGRESS_SECONDS:
                    show_hidden()  # a sign of life during a long training
            elif show is not None:
                show_hidden()
                show(text.decode("latin-1"))
            if tag == b"begin":
                progress.began = True
            elif tag == b"end":
                if progress.began:
                    progress.complete = True
                    return progress
                if show is not None:
                    show("(the end of a run whose beginning was not captured: reset the board to run it again)")


def choose_port(candidates: list[str]) -> tuple[str | None, str]:
    """The port to use when none was named, or ``None`` and the reason."""
    if len(candidates) == 1:
        return candidates[0], ""
    if not candidates:
        return None, (
            "no serial port of an ST-LINK was found (looked for " + ", ".join(PORT_PATTERNS) + "). Connect the ST-LINK USB "
            "port of the board, or name the port with --port"
        )
    return None, "several serial ports were found, name one with --port: " + ", ".join(candidates)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Capture the train_compare log of the board from its serial port.")
    parser.add_argument("--port", help="serial port of the ST-LINK, e.g. /dev/ttyACM0 or /dev/cu.usbmodem1103 (default: the only one found)")
    parser.add_argument("--out", help="file to write the captured lines to")
    parser.add_argument("--list", action="store_true", help="list the serial ports that can be an ST-LINK and stop")
    parser.add_argument("--baud", type=int, default=115200, help="speed of the port (default 115200)")
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds to wait for a complete run (default 600)")
    parser.add_argument("--quiet", action="store_true", help="do not show the received lines")
    args = parser.parse_args(argv)
    if args.list:
        candidates = candidate_ports()
        print("\n".join(candidates) if candidates else choose_port(candidates)[1])
        return 0 if candidates else 1
    if args.out is None:
        parser.error("--out is required")
    port = args.port
    if port is None:
        port, reason = choose_port(candidate_ports())
        if port is None:
            print(f"error: {reason}", file=sys.stderr)
            return 1
    try:
        descriptor = open_port(port, args.baud)
    except ImportError:
        print("error: this script needs the termios module (Linux, macOS); log the port with a terminal program instead", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"error: cannot open {port}: {error}", file=sys.stderr)
        return 1
    progress = Progress()
    try:
        with open(args.out, "wb") as out:
            print(f"Capturing {port} at {args.baud} baud into {args.out}", flush=True)
            print("Press the black RESET button of the board now. The capture stops by itself after the run; Ctrl+C stops it earlier.", flush=True)
            capture(descriptor, out, args.timeout, None if args.quiet else lambda text: print(text, flush=True), progress)
    except KeyboardInterrupt:
        print(f"error: stopped before a complete run arrived; the {progress.lines} lines received so far are in {args.out}", file=sys.stderr)
        return 1
    except OSError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    finally:
        os.close(descriptor)
    if not progress.complete:
        print(
            f"error: no complete run within {args.timeout:g} s (no '@tc begin' line followed by '@tc end'): "
            f"{progress.what_is_missing(port, args.timeout)}. What arrived is in {args.out}",
            file=sys.stderr,
        )
        return 1
    print(f"A complete run was captured in {args.out} ({progress.lines} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
