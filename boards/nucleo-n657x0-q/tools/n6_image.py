#!/usr/bin/env python3
"""Wraps a firmware binary for the NUCLEO-N657X0-Q boot loader (loader/loader.c).

    n6_image.py <firmware.bin> <out.img>

The image is a 16-byte header (magic "EDGA", size, CRC-32 of the binary, load address
0x34000000; little endian) followed by the binary. tools/n6_flash.sh writes it to the
external flash at 0x70100000, where the loader looks for it. Standard library only.
"""
import struct
import sys
import zlib

MAGIC = 0x41474445  # "EDGA"
LOAD_ADDRESS = 0x34000000
LOAD_LIMIT = 1024 * 1024


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    with open(sys.argv[1], "rb") as source:
        binary = source.read()
    if not binary or len(binary) > LOAD_LIMIT:
        print(f"error: {sys.argv[1]}: {len(binary)} bytes, expected 1 .. {LOAD_LIMIT}", file=sys.stderr)
        return 1
    header = struct.pack("<IIII", MAGIC, len(binary), zlib.crc32(binary) & 0xFFFFFFFF, LOAD_ADDRESS)
    with open(sys.argv[2], "wb") as out:
        out.write(header + binary)
    print(f"{sys.argv[2]}: {len(binary)} bytes, CRC-32 {zlib.crc32(binary) & 0xFFFFFFFF:#010x}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
