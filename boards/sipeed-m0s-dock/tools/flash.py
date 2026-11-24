#!/usr/bin/env python3
"""Flashes the Sipeed M0S Dock through the BL616's boot ROM on the USB-C connector.

    python3 boards/sipeed-m0s-dock/tools/flash.py build/sipeed-m0s-dock-release/boards/sipeed-m0s-dock/edgeist-sipeed-m0s-dock.flash.bin
    python3 boards/sipeed-m0s-dock/tools/flash.py --backup build/sipeed-m0s-dock-factory-flash.bin
    python3 boards/sipeed-m0s-dock/tools/flash.py --rom          # only: into the ROM's download mode

The image is the one of tools/fw_image.py (boot header + firmware, for flash offset 0); it is
written at 0x0, checked by the ROM's SHA-256 of what it wrote, and the chip restarts into it.

How the script reaches the boot ROM:
  * the ROM's download mode is already running (USB 349b:6160, "Bouffalo CDC"): it is used;
  * the Edgeist firmware runs (its USB serial port 1209:0001): the port is opened and closed at
    1200 baud, the firmware erases its boot header and restarts; the ROM, finding no image, waits in its
    download mode (board/usb_console.c, board_reset() in board/board.c);
  * otherwise (another firmware, the factory one): hold the BOOT key, plug the USB cable in again,
    release BOOT; the script waits for the ROM.

The flash protocol of the ROM is Bouffalo's; this script drives it through bflb-mcu-tool 1.10.0
(PyPI, MIT licence; its eflash loader). Its Python is BFLB_MCU_TOOL_PYTHON or
~/bouffalo/venv-bflb/bin/python. --backup reads the whole 4 MiB flash into a file first (before the
first write: the factory firmware). Standard library only (the serial port by termios)."""

from __future__ import annotations

import argparse
import configparser
import glob
import os
import subprocess
import sys
import time

ROM_IDS = ("349b", "6160")
EDGEIST_IDS = ("1209", "0001")
FLASH_BYTES = 0x400000
DEFAULT_TOOL_PYTHON = os.path.expanduser("~/bouffalo/venv-bflb/bin/python")
LOADER = (
    "import sys, bflb_mcu_tool\n"
    "from libs import bflb_eflash_loader\n"
    "sys.argv = ['bflb_eflash_loader'] + sys.argv[1:]\n"
    "bflb_eflash_loader.run()\n"
)


def usb_ids(tty: str) -> tuple[str, str] | None:
    """Vendor and product ID of the USB device behind /dev/ttyACM<n> (from sysfs)."""
    device = os.path.realpath(f"/sys/class/tty/{os.path.basename(tty)}/device")
    for _ in range(4):
        device = os.path.dirname(device)
        try:
            with open(os.path.join(device, "idVendor")) as vendor, open(os.path.join(device, "idProduct")) as product:
                return vendor.read().strip(), product.read().strip()
        except OSError:
            continue
    return None


def find_port(ids: tuple[str, str]) -> str | None:
    for tty in sorted(glob.glob("/dev/ttyACM*")):
        if usb_ids(tty) == ids:
            return tty
    return None


def touch_1200(port: str) -> None:
    """Opens and closes the Edgeist console at 1200 baud: the firmware restarts into the ROM's download mode."""
    import termios  # pylint: disable=import-outside-toplevel

    descriptor = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        attributes = termios.tcgetattr(descriptor)
        attributes[2] |= termios.HUPCL  # closing drops DTR: the firmware acts on that
        attributes[4] = attributes[5] = termios.B1200
        termios.tcsetattr(descriptor, termios.TCSANOW, attributes)
        time.sleep(0.2)
    finally:
        try:
            os.close(descriptor)
        except OSError:
            pass  # the device left the bus


def wait_for_rom(timeout: float) -> str | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        port = find_port(ROM_IDS)
        if port and os.access(port, os.R_OK | os.W_OK):
            time.sleep(0.5)  # let the ROM's USB device settle
            return port
        time.sleep(0.2)
    return None


def reach_rom(explicit: str | None, wait: float) -> str:
    if explicit:
        return explicit
    port = find_port(ROM_IDS)
    if port:
        return port
    edgeist = find_port(EDGEIST_IDS)
    if edgeist:
        print(f"flash.py: Edgeist firmware on {edgeist}: restarting it into the boot ROM")
        touch_1200(edgeist)
        port = wait_for_rom(10.0)
        if port:
            return port
        print("flash.py: the firmware did not restart into the ROM", file=sys.stderr)
    print("flash.py: no BL616 boot ROM on USB. Hold the BOOT key of the M0S Dock, plug the USB cable in again, release BOOT.")
    port = wait_for_rom(wait)
    if not port:
        raise SystemExit("flash.py: no boot ROM appeared (USB 349b:6160)")
    return port


def loader_config(work_dir: str, tool_python: str, reset_after: bool) -> str:
    """The eflash loader's configuration for the BL616, with or without a restart after writing."""
    package = subprocess.run([tool_python, "-c", "import bflb_mcu_tool, os; print(os.path.dirname(bflb_mcu_tool.__file__))"],
                             check=True, capture_output=True, text=True).stdout.strip()
    config = configparser.ConfigParser(interpolation=None)
    config.optionxform = str
    config.read(os.path.join(package, "chips", "bl616", "eflash_loader", "eflash_loader_cfg.conf"))
    config["LOAD_CFG"]["cpu_reset_after_load"] = "true" if reset_after else "false"
    os.makedirs(work_dir, exist_ok=True)
    path = os.path.join(work_dir, "eflash_loader_cfg.ini")
    with open(path, "w") as handle:
        config.write(handle)
    return path


def run_loader(tool_python: str, work_dir: str, args: list[str]) -> None:
    # The loader writes its log and files to the current directory: the work directory.
    result = subprocess.run([tool_python, "-c", LOADER] + args, cwd=work_dir, capture_output=True, text=True)
    output = result.stdout + result.stderr
    failed = result.returncode != 0 or any(marker in output for marker in ("[31m", "Error", "error code", "fail", "Fail"))
    if failed or os.environ.get("FLASH_PY_VERBOSE"):
        print(output)
    if failed:
        raise SystemExit("flash.py: the eflash loader failed (its output above)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Flash the Sipeed M0S Dock (BL616) through its boot ROM on USB.")
    parser.add_argument("image", nargs="?", help="image for flash offset 0 (edgeist-sipeed-m0s-dock.flash.bin)")
    parser.add_argument("--backup", help="read the whole flash (4 MiB) into this file first")
    parser.add_argument("--rom", action="store_true", help="only bring the chip into the ROM's download mode")
    parser.add_argument("--port", help="serial port of the boot ROM (default: found by its USB ID)")
    parser.add_argument("--wait", type=float, default=120.0, help="seconds to wait for the BOOT key (default 120)")
    parser.add_argument("--work-dir", default=os.path.join("build", "sipeed-m0s-dock-flash"), help="directory of the loader's files")
    args = parser.parse_args(argv)
    if not args.image and not args.backup and not args.rom:
        parser.error("nothing to do: give an image, --backup or --rom")
    tool_python = os.environ.get("BFLB_MCU_TOOL_PYTHON", DEFAULT_TOOL_PYTHON)
    work_dir = os.path.abspath(args.work_dir)
    image = os.path.abspath(args.image) if args.image else None
    if image and not os.path.isfile(image):
        raise SystemExit(f"flash.py: {image} does not exist")

    port = reach_rom(args.port, args.wait)
    print(f"flash.py: boot ROM on {port}")
    if args.rom:
        return 0
    common = ["--chipname", "bl616", "--interface", "uart", "--port", port, "--baudrate", "2000000"]
    if args.backup:
        backup = os.path.abspath(args.backup)
        config = loader_config(work_dir, tool_python, reset_after=False)
        started = time.monotonic()
        run_loader(tool_python, work_dir, common + ["--config", config, "--read", "--flash", "--start", "0x0",
                                                    "--end", f"0x{FLASH_BYTES - 1:x}", "--file", backup])
        size = os.path.getsize(backup) if os.path.exists(backup) else 0
        print(f"flash.py: {backup}: {size} bytes read in {time.monotonic() - started:.1f} s")
        if size != FLASH_BYTES:
            raise SystemExit("flash.py: the backup is incomplete")
    if image:
        config = loader_config(work_dir, tool_python, reset_after=True)
        started = time.monotonic()
        run_loader(tool_python, work_dir, common + ["--config", config, "--write", "--flash", "--addr", "0x0", "--file", image])
        print(f"flash.py: {os.path.getsize(image)} bytes written at 0x0 in {time.monotonic() - started:.1f} s; the chip restarts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
