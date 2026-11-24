#!/usr/bin/env python3
"""Checks the echo service of a board (boards/common/network/lwip/edgeist_net_echo.c).

Sends random data to <address> over UDP and TCP and compares what comes back.

    python3 boards/common/tools/net_echo.py 192.168.31.250
    python3 boards/common/tools/net_echo.py 192.168.31.250 --port 7 --udp 200 --tcp-bytes 1000000

Exit status 0 when every check passed.
"""
import argparse
import os
import socket
import sys
import time


def check_udp(address, port, count, size, timeout):
    lost = wrong = 0
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.settimeout(timeout)
        start = time.monotonic()
        for i in range(count):
            payload = i.to_bytes(4, "big") + os.urandom(size - 4)
            sock.sendto(payload, (address, port))
            try:
                answer, _ = sock.recvfrom(65535)
            except socket.timeout:
                lost += 1
                continue
            if answer != payload:
                wrong += 1
        elapsed = time.monotonic() - start
    ok = lost == 0 and wrong == 0
    print(f"UDP: {count} datagrams of {size} bytes, {lost} lost, {wrong} wrong, "
          f"{elapsed / count * 1000:.2f} ms per round trip: {'PASS' if ok else 'FAIL'}")
    return ok


def check_tcp(address, port, total, timeout):
    payload = os.urandom(total)
    received = bytearray()
    with socket.create_connection((address, port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        start = time.monotonic()
        sent = 0
        # Send and receive interleaved so neither side's buffers fill up.
        while len(received) < total:
            if sent < total:
                chunk = payload[sent:sent + 4096]
                sock.sendall(chunk)
                sent += len(chunk)
            try:
                data = sock.recv(65536)
            except socket.timeout:
                break
            if not data:
                break
            received += data
        elapsed = time.monotonic() - start
    ok = bytes(received) == payload
    rate = len(received) / elapsed / 1024 if elapsed > 0 else 0.0
    print(f"TCP: {total} bytes sent, {len(received)} received, {rate:.0f} KiB/s: {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("address")
    parser.add_argument("--port", type=int, default=7)
    parser.add_argument("--udp", type=int, default=100, help="number of UDP datagrams (0: skip)")
    parser.add_argument("--udp-size", type=int, default=1024, help="bytes per datagram, 4..1472")
    parser.add_argument("--tcp-bytes", type=int, default=262144, help="bytes sent over TCP (0: skip)")
    parser.add_argument("--timeout", type=float, default=2.0)
    args = parser.parse_args()
    ok = True
    if args.udp > 0:
        ok &= check_udp(args.address, args.port, args.udp, max(4, min(args.udp_size, 1472)), args.timeout)
    if args.tcp_bytes > 0:
        ok &= check_tcp(args.address, args.port, args.tcp_bytes, args.timeout)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
