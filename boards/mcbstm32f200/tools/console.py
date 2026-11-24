#!/usr/bin/env python3
"""Console of the Keil MCBSTM32F200: reads the firmware's RTT buffer through OpenOCD.

The board has no serial connection; the firmware writes its console into an RTT buffer in RAM
(boards/mcbstm32f200/board/rtt_console.c). This script starts OpenOCD with an RTT server and
prints what arrives, optionally into a file as well.

    python3 boards/mcbstm32f200/tools/console.py                 # attach to the running firmware
    python3 boards/mcbstm32f200/tools/console.py --reset         # reset first: the whole run
    python3 boards/mcbstm32f200/tools/console.py --reset --out run.log --until "Edgeist: done"

Without a reader the firmware keeps the first 1.5 KiB after a reset and drops the rest, so use
--reset to see a run from its start. Stop with Ctrl+C. OPENOCD selects the OpenOCD executable
(default: openocd), MCB_PROBE the adapter's serial number.
"""
import argparse
import os
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reset", action="store_true", help="reset the board first and show the run from its start")
    parser.add_argument("--out", help="also write the console into this file")
    parser.add_argument("--until", help="stop when a line contains this text")
    parser.add_argument("--timeout", type=float, default=0.0, help="stop after this many seconds (0: never)")
    parser.add_argument("--port", type=int, default=19021, help="TCP port of OpenOCD's RTT server")
    args = parser.parse_args()

    commands = ["init"]
    if args.reset:
        commands.append("reset run")
        commands.append("sleep 100")  # board_init() sets up the RTT block in the first milliseconds
    commands += ['rtt setup 0x20000000 0x20000 "SEGGER RTT"', "rtt polling_interval 10", "rtt start",
                 f"rtt server start {args.port} 0"]
    openocd = [os.environ.get("OPENOCD", "openocd"), "-f", os.path.join(HERE, "mcbstm32f200.cfg")]
    for command in commands:
        openocd += ["-c", command]
    server = subprocess.Popen(openocd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    out = open(args.out, "w") if args.out else None
    start = time.monotonic()
    try:
        sock = None
        for _ in range(100):
            try:
                sock = socket.create_connection(("127.0.0.1", args.port), timeout=0.5)
                break
            except OSError:
                if server.poll() is not None:
                    sys.exit("OpenOCD stopped:\n" + server.stderr.read())
                time.sleep(0.1)
        if sock is None:
            sys.exit("no connection to OpenOCD's RTT server")
        sock.settimeout(0.5)
        pending = ""
        while True:
            if args.timeout and time.monotonic() - start > args.timeout:
                break
            try:
                data = sock.recv(4096)
            except socket.timeout:
                continue
            if not data:
                break
            text = data.decode("ascii", "replace").replace("\r", "")
            sys.stdout.write(text)
            sys.stdout.flush()
            if out:
                out.write(text)
                out.flush()
            pending += text
            if args.until and args.until in pending:
                break
            pending = pending[-200:]
    except KeyboardInterrupt:
        pass
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()
        if out:
            out.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
