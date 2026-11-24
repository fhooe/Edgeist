#!/usr/bin/env python3
"""Turns the NVRAM text of a WLAN module (key=value per line, e.g. Infineon's
wifi-resources/nvram/.../cyw55500-sdio-mur-2FY.txt) into the image the WLAN driver downloads into
the radio: every entry followed by a NUL byte, the end marked by further NUL bytes.

    nvram_image.py <nvram.txt> <nvram.bin>
"""
import sys


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    entries = []
    with open(sys.argv[1], encoding="ascii") as text:
        for line in text:
            line = line.split("#", 1)[0].strip()
            if line:
                if "=" not in line:
                    print(f"{sys.argv[1]}: not key=value: {line!r}", file=sys.stderr)
                    return 1
                entries.append(line.encode("ascii"))
    image = b"".join(entry + b"\0" for entry in entries) + b"\0\0\0"
    with open(sys.argv[2], "wb") as out:
        out.write(image)
    return 0


if __name__ == "__main__":
    sys.exit(main())
