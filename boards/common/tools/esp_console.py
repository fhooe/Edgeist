#!/usr/bin/env python3
"""Console of an ESP32 board over its USB connection (115200 8N1 on a USB-UART bridge, or the
USB-Serial/JTAG unit of chips such as the ESP32-C6).

Prints what the board writes, optionally after a reset, until a time is up or a line matches a
pattern. The idf.py monitor needs a terminal; this one also works in scripts and keeps a log:

    boards/common/tools/esp_console.py --port /dev/ttyUSB0 --reset --time 20          # Thing Plus (CH340C)
    boards/common/tools/esp_console.py --port /dev/ttyACM0 --reset --until "Network: address"   # CodeCell C6
    boards/common/tools/esp_console.py --reset --until "Edgeist: (done|stopped)" --log run.log

The port is opened with DTR and RTS both asserted, as the operating system opens it: on a
USB-UART bridge with the usual auto-reset circuit and on the USB-Serial/JTAG unit of an ESP32-C6
alike, that is the idle state, so opening and closing the port leave the board running. (Opening
with both released, pyserial passes through DTR low with RTS high, which is the reset signal of
both.) The reset drops DTR with RTS asserted for 0.2 s, then releases RTS: EN low with GPIO 0 high
on the bridge, the reset of esptool on the USB-Serial/JTAG unit; the chip then starts its
firmware, not its ROM loader. Should the port go away during the reset (re-enumeration), it is
opened again as soon as it is back. Needs pyserial (in ESP-IDF's
Python environment, or pip install pyserial). Exit status 0 if --until matched (or no --until was
given), 1 if the time ran out first.
"""
import argparse
import os
import re
import sys
import time

try:
    import serial
except ImportError:  # pragma: no cover
    sys.exit("pyserial is missing: run this with ESP-IDF's Python or pip install pyserial")


def open_port(name, baud, deadline):
    """Opens `name` with DTR and RTS asserted (idle); waits for it to (re)appear until `deadline`."""
    while True:
        try:
            port = serial.Serial()
            port.port = name
            port.baudrate = baud
            port.timeout = 0.2
            port.dtr = True
            port.rts = True
            port.open()
            return port
        except (serial.SerialException, OSError):
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default=os.environ.get("ESP_PORT", "/dev/ttyUSB0"), help="serial port (default $ESP_PORT or /dev/ttyUSB0)")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--reset", action="store_true", help="reset the board first")
    parser.add_argument("--time", type=float, default=60.0, help="seconds to listen at most")
    parser.add_argument("--until", help="stop after the first line that matches this regular expression")
    parser.add_argument("--log", help="also write everything to this file")
    args = parser.parse_args()

    pattern = re.compile(args.until) if args.until else None
    log = open(args.log, "w", encoding="utf-8") if args.log else None
    end = time.monotonic() + args.time
    port = open_port(args.port, args.baud, time.monotonic() + 5.0)
    if args.reset:
        port.dtr = False  # with RTS asserted: reset
        time.sleep(0.2)
        port.rts = False  # released with DTR low: the firmware starts
    pending = b""

    def emit(raw):
        line = raw.decode("utf-8", "replace").rstrip("\r\n")
        print(line, flush=True)
        if log:
            log.write(line + "\n")
            log.flush()  # line by line: another program may follow the log while it is written
        return pattern is not None and pattern.search(line) is not None

    try:
        while time.monotonic() < end:
            try:
                pending += port.read(4096)
            except (serial.SerialException, OSError):
                # The USB device went away (a reset of a chip with USB-Serial/JTAG can re-enumerate).
                port.close()
                port = open_port(args.port, args.baud, min(end, time.monotonic() + 10.0))
                continue
            while b"\n" in pending:
                raw, pending = pending.split(b"\n", 1)
                if emit(raw):
                    return 0
    finally:
        if pending:
            emit(pending)
        port.close()
        if log:
            log.close()
    return 1 if pattern is not None else 0


if __name__ == "__main__":
    sys.exit(main())
