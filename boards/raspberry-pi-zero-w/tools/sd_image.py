#!/usr/bin/env python3
"""Prepares the SD card of the Raspberry Pi Zero W: a copy of Raspberry Pi OS Lite (32-bit) whose first
start sets up the user, the WLAN and SSH for Edgeist (cloud-init, which the image runs at its first boot).

    python3 boards/raspberry-pi-zero-w/tools/sd_image.py --image 2026-10-06-raspios-trixie-armhf-lite.img.xz \\
        --out edgeist-pi0w.img
    lsblk                                   # which device is the card (here /dev/mmcblk0)?
    sudo dd if=edgeist-pi0w.img of=/dev/mmcblk0 bs=4M conv=fsync status=progress

Writes into the boot partition (FAT) of the copy:

    user-data       the user (--user, default Edgeist) with the password this script asks for (it is
                    stored as a SHA-512 crypt hash only), sudo without a password as Raspberry Pi OS gives
                    its first user, the public SSH key (--key) and password log-in over SSH, the host name
                    (--hostname), the time zone and the keyboard layout;
    network-config  the WLAN of boards/common/wlan_credentials.cmake (or --ssid, whose password it asks
                    for), with the regulatory domain (--country); applied at the first boot only;
    ssh             switches the SSH server on (sshswitch.service of Raspberry Pi OS).

The image keeps the WLAN password in plain text in network-config, as the files Raspberry Pi Imager
writes do: keep the image and the card to yourself. Needs udisksctl (attaching and mounting the image
without root, through udisks2) and openssl; nothing of this script needs root. Writing the card does:
the dd above, run by yourself.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))


def run(*command: str, input_text: str | None = None) -> str:
    result = subprocess.run(command, input=input_text, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise SystemExit(f"{' '.join(command[:3])}: {result.stderr.strip() or result.stdout.strip()}")
    return result.stdout


def wlan_from_credentials(path: str) -> tuple[str, str]:
    text = open(path, encoding="utf-8").read()
    ssid = re.search(r'set\(EDGEIST_BOARD_WLAN_SSID\s+"((?:[^"\\]|\\.)*)"', text)
    psk = re.search(r'set\(EDGEIST_BOARD_WLAN_PASSWORD\s+"((?:[^"\\]|\\.)*)"', text)
    if not ssid or not psk:
        raise SystemExit(f"{path}: no EDGEIST_BOARD_WLAN_SSID and EDGEIST_BOARD_WLAN_PASSWORD")
    return ssid.group(1), psk.group(1)


def user_data(args: argparse.Namespace, password_hash: str, key: str | None) -> str:
    lines = [
        "#cloud-config",
        "# Edgeist on the Raspberry Pi Zero W (boards/raspberry-pi-zero-w/README.md): user, SSH, time zone.",
        f"hostname: {args.hostname}",
        "manage_etc_hosts: true",
        f"timezone: {args.timezone}",
        "keyboard:",
        "  model: pc105",
        f"  layout: {args.keyboard}",
        "users:",
        f"- name: {json.dumps(args.user)}",
        f"  gecos: {json.dumps(args.user)}",
        "  groups: [adm, dialout, cdrom, audio, users, sudo, video, games, plugdev, input, gpio, spi, i2c, netdev, render]",
        "  shell: /bin/bash",
        "  lock_passwd: false",
        f"  passwd: {json.dumps(password_hash)}",
        '  sudo: "ALL=(ALL) NOPASSWD:ALL"',
    ]
    if key:
        lines += ["  ssh_authorized_keys:", f"  - {json.dumps(key)}"]
    lines.append("ssh_pwauth: true")
    return "\n".join(lines) + "\n"


def network_config(ssid: str, psk: str, country: str) -> str:
    return "\n".join([
        "# Edgeist on the Raspberry Pi Zero W: the WLAN (applied on the first boot only).",
        "network:",
        "  version: 2",
        "  wifis:",
        "    wlan0:",
        "      dhcp4: true",
        "      optional: true",
        f"      regulatory-domain: {country}",
        "      access-points:",
        f"        {json.dumps(ssid)}:",
        f"          password: {json.dumps(psk)}",
    ]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--image", required=True, help="Raspberry Pi OS Lite (32-bit), .img or .img.xz")
    parser.add_argument("--out", required=True, help="the prepared copy (.img) to write to the card")
    parser.add_argument("--user", default="Edgeist")
    parser.add_argument("--hostname", default="edgeist-pi0w")
    parser.add_argument("--key", default=os.path.expanduser("~/.ssh/edgeist_pi_ed25519.pub"), help="public SSH key of the user ('' for none)")
    parser.add_argument("--credentials", default=os.path.join(ROOT, "boards", "common", "wlan_credentials.cmake"))
    parser.add_argument("--ssid", default=None, help="another WLAN than the one of --credentials (its password is asked for)")
    parser.add_argument("--country", default="AT", help="WLAN regulatory domain (two letters)")
    parser.add_argument("--timezone", default="Europe/Vienna")
    parser.add_argument("--keyboard", default="de")
    args = parser.parse_args()

    if args.ssid:
        ssid, psk = args.ssid, getpass.getpass(f"Password of the WLAN {args.ssid}: ")
    else:
        ssid, psk = wlan_from_credentials(args.credentials)
    key = open(args.key, encoding="ascii").read().strip() if args.key else None
    password = getpass.getpass(f"Password of the user {args.user} on the board: ")
    if not password or password != getpass.getpass("Again: "):
        raise SystemExit("the passwords differ (or are empty)")
    password_hash = run("openssl", "passwd", "-6", "-stdin", input_text=password + "\n").strip()

    if args.image.endswith(".xz"):
        with open(args.out, "wb") as out:
            subprocess.run(["xz", "-dc", args.image], stdout=out, check=True)
    else:
        shutil.copyfile(args.image, args.out)
    loop = re.search(r"as (/dev/loop\d+)", run("udisksctl", "loop-setup", "--no-user-interaction", "-f", args.out)).group(1)
    try:
        partition = loop + "p1"
        for _ in range(50):
            if os.path.exists(partition):
                break
            time.sleep(0.1)
        mount = re.search(r" at (.+?)\.?$", run("udisksctl", "mount", "--no-user-interaction", "-b", partition).strip()).group(1)
        try:
            if not os.path.exists(os.path.join(mount, "cmdline.txt")) or not os.path.exists(os.path.join(mount, "user-data")):
                raise SystemExit("the first partition is not the boot partition of a Raspberry Pi OS with cloud-init")
            files = {
                "user-data": user_data(args, password_hash, key),
                "network-config": network_config(ssid, psk, args.country),
                "ssh": "",
            }
            for name, content in files.items():
                with open(os.path.join(mount, name), "w", encoding="utf-8", newline="\n") as file:
                    file.write(content)
        finally:
            run("udisksctl", "unmount", "--no-user-interaction", "-b", partition)
    finally:
        run("udisksctl", "loop-delete", "--no-user-interaction", "-b", loop)
    print(f"{args.out}: user {args.user}, host {args.hostname}, WLAN of {len(ssid)} characters' name, SSH on")
    print(f"write it to the card (check the device with lsblk first):\n  sudo dd if={args.out} of=/dev/mmcblk0 bs=4M conv=fsync status=progress")


if __name__ == "__main__":
    sys.exit(main())
