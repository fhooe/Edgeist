#!/usr/bin/env python3
"""Completes the boot header of a Sipeed M0S Dock (BL616) firmware: the image for flash offset 0.

    python3 boards/sipeed-m0s-dock/tools/fw_image.py <firmware.bin> <firmware.flash.bin>

<firmware.bin> is objcopy's binary of the ELF: the 256-byte boot header (startup/fw_header.c) at
offset 0, padded to 4 KiB, then the firmware (flash offset 0x1000, mapped at 0xA0000000). The build
cannot know four fields of the header; this script fills them in, as Bouffalo's closed post-processing
tool (bflb_fw_post_proc) does in the SDK's flow, after the layout of bflb-mcu-tool 1.10.0
(libs/bl616/img_create_do.py, libs/bflb_efuse_boothd_create.py):

  * the CRC-32 of the flash configuration (84 bytes at offset 12) at offset 96,
  * the CRC-32 of the clock configuration (12 bytes at offset 104) at offset 116,
  * the length of the firmware at offset 132 and its SHA-256 at offset 136 (the ROM checks it),
  * the CRC-32 of the first 252 bytes at offset 252.

CRC-32 is zlib's. The firmware is padded to a multiple of 16 bytes with 0xFF (the erased flash).
Writes nothing but the output file. Standard library only."""

from __future__ import annotations

import argparse
import hashlib
import struct
import sys
import zlib

HEADER_BYTES = 256
IMAGE_OFFSET = 0x1000
MAGIC = b"BFNP"
FLASH_CFG = (12, 84, 96)  # data offset, length, CRC offset
CLOCK_CFG = (104, 12, 116)
BASIC_CFG = 120
LENGTH_OFFSET = 132
HASH_OFFSET = 136
HEADER_CRC_OFFSET = 252


def complete(binary: bytes) -> bytes:
    if len(binary) <= IMAGE_OFFSET or binary[0:4] != MAGIC:
        raise ValueError("not a firmware with a BL616 boot header in front (no 'BFNP' at offset 0)")
    group_offset = struct.unpack_from("<I", binary, BASIC_CFG + 4)[0]
    if group_offset != IMAGE_OFFSET:
        raise ValueError(f"the header puts the firmware at 0x{group_offset:x}, the image has it at 0x{IMAGE_OFFSET:x}")
    header = bytearray(binary[:HEADER_BYTES])
    firmware = bytearray(binary[IMAGE_OFFSET:])
    if len(firmware) % 16:
        firmware += b"\xff" * (16 - len(firmware) % 16)
    for start, length, crc_offset in (FLASH_CFG, CLOCK_CFG):
        struct.pack_into("<I", header, crc_offset, zlib.crc32(header[start : start + length]))
    struct.pack_into("<I", header, LENGTH_OFFSET, len(firmware))
    header[HASH_OFFSET : HASH_OFFSET + 32] = hashlib.sha256(firmware).digest()
    struct.pack_into("<I", header, HEADER_CRC_OFFSET, zlib.crc32(header[:HEADER_CRC_OFFSET]))
    padding = b"\xff" * (IMAGE_OFFSET - HEADER_BYTES)
    return bytes(header) + padding + bytes(firmware)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Complete the boot header of a BL616 firmware image.")
    parser.add_argument("binary", help="objcopy -O binary of the firmware ELF")
    parser.add_argument("output", help="image for flash offset 0")
    args = parser.parse_args(argv)
    try:
        with open(args.binary, "rb") as source:
            image = complete(source.read())
    except (OSError, ValueError) as error:
        print(f"fw_image.py: {error}", file=sys.stderr)
        return 1
    with open(args.output, "wb") as target:
        target.write(image)
    firmware_bytes = len(image) - IMAGE_OFFSET
    print(f"fw_image.py: {args.output}: boot header + {firmware_bytes} bytes of firmware "
          f"(SHA-256 {hashlib.sha256(image[IMAGE_OFFSET:]).hexdigest()[:16]}...)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
