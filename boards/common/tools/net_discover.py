#!/usr/bin/env python3
"""Lists the Edgeist boards on the laptop's networks (Ethernet and WLAN) from their address announcements.

Every board firmware with network broadcasts one line every 5 s (and at once when its
address changes) to UDP port 7007 (EDGEIST_BOARD_ANNOUNCE_PORT):

    edgeist board=NUCLEO-F767ZI ip=10.42.1.7 mac=02:ed:00:00:f7:67 via=dhcp link=ethernet echo=7 uptime=42
    edgeist board=ESP32-THING-PLUS ip=192.168.178.76 mac=b8:d6:1a:00:00:0c via=dhcp link=wlan rssi=-53 echo=7 uptime=99

A board with a stream (edgeist_net_stream_open()) names it, such as the camera application with
stream=camera:7013 (camera_stream.py receives its frames); the table then gets a column "stream".

    python3 boards/common/tools/net_discover.py              # list for 6 s, then print the table
    python3 boards/common/tools/net_discover.py --follow     # print every announcement
    python3 boards/common/tools/net_discover.py --echo       # then check the echo service of each

A WLAN sends broadcasts without acknowledgement and does not repeat a lost one: on a WLAN, listen
for two or three announcements (--time 12). A firewall on the laptop must let UDP port 7007 in. A
board with a link-local address
(via=link-local, 169.254.x.x) is reachable only if the laptop also has a 169.254.x.x address
on that interface (for NetworkManager: ipv4.method link-local).
"""
import argparse
import os
import socket
import subprocess
import sys
import time


def parse(line):
    fields = line.strip().split()
    if not fields or fields[0] != "edgeist":
        return None
    return dict(field.split("=", 1) for field in fields[1:] if "=" in field)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=7007)
    parser.add_argument("--time", type=float, default=6.0, help="seconds to listen")
    parser.add_argument("--follow", action="store_true", help="print every announcement until Ctrl-C")
    parser.add_argument("--echo", action="store_true", help="run net_echo.py against every board found")
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("", args.port))
    sock.settimeout(0.5)
    boards = {}
    end = time.monotonic() + args.time
    try:
        while args.follow or time.monotonic() < end:
            try:
                data, sender = sock.recvfrom(512)
            except socket.timeout:
                continue
            info = parse(data.decode("ascii", "replace"))
            if info is None:
                continue
            if args.follow:
                print(f"{time.strftime('%H:%M:%S')} from {sender[0]}: {data.decode().strip()}", flush=True)
            boards[info.get("mac", sender[0])] = info
    except KeyboardInterrupt:
        pass

    if not boards:
        print(f"no board announced itself on UDP port {args.port} within {args.time:.0f} s")
        return 1
    streams = any("stream" in info for info in boards.values())
    print(f"{'board':<18} {'address':<16} {'via':<11} {'link':<14} {'mac':<18} echo  " + (f"{'stream':<14} " if streams else "") + "uptime")
    for info in sorted(boards.values(), key=lambda i: i.get("board", "")):
        # link=: the medium of the interface (boards before the abstract network layer sent none:
        # Ethernet); rssi=: the signal of a WLAN interface; stream=: <name>:<TCP port>.
        link = info.get("link", "ethernet")
        if "rssi" in info:
            link += f" {info['rssi']}dBm"
        stream = f"{info.get('stream', '-'):<14} " if streams else ""
        print(f"{info.get('board', '?'):<18} {info.get('ip', '?'):<16} {info.get('via', '?'):<11} {link:<14} "
              f"{info.get('mac', '?'):<18} {info.get('echo', '-'):<5} {stream}{info.get('uptime', '?')} s")

    ok = True
    if args.echo:
        here = os.path.dirname(os.path.abspath(__file__))
        for info in sorted(boards.values(), key=lambda i: i.get("board", "")):
            if info.get("echo", "0") == "0":
                continue
            # flush: net_echo.py writes to the same terminal, after this heading
            print(f"\n{info.get('board')} {info.get('ip')}:", flush=True)
            result = subprocess.run([sys.executable, os.path.join(here, "net_echo.py"), info["ip"], "--port", info["echo"]])
            ok &= result.returncode == 0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
