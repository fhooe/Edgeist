#!/usr/bin/env python3
"""A lab file, and what only one lab knows about its hardware.

A lab file (examples/train_compare/lab_5boards.json, lab_mixed.json) names the boards of a lab:
which board, its address in the cluster, how it is flashed, where its console is. Some of its
fields identify one piece of hardware and nothing else:

    "serial"    the serial number of a board's debug probe (which probe to flash through)
    "mac"       the address of an ESP board (its serial port and its announcements are told
                from those of another board of the same kind by it)
    "usb_path"  the USB port a board is plugged into
    "console"   a serial port, whose name under /dev/serial/by-id carries a serial number

The lab files of the repository carry placeholders in these fields. The values of the lab on
the desk are kept beside the lab file, in `lab.local.json`, which Git ignores:

    {
      "boards": {
        "h563": {"serial": "0123456789ABCDEF01234567",
                 "console": "/dev/serial/by-id/usb-STMicroelectronics_STLINK-V3_0123456789ABCDEF01234567-if02"},
        "c6":   {"mac": "cc:ba:97:12:34:56"}
      },
      "tools": {"openocd": "/opt/openocd/bin/openocd"}
    }

load() reads a lab file and lays these fields over the entries of the same name ("boards") and
over the paths of the tools ("tools"). A board that the lab file does not have is left out: one
lab.local.json serves every lab file of its directory. Every tool that takes a lab file reads it
through load(), so a lab works as before once its lab.local.json is there
(lab.local.json.example beside the lab files is a start).

The environment variable EDGEIST_LAB_LOCAL names another file, and set to nothing it turns the
local file off: the tests do that, so that they see the lab files as the repository has them.

    python3 boards/common/tools/lab_file.py examples/train_compare/lab_mixed.json    # what a tool reads
"""

from __future__ import annotations

import json
import os
import sys

LOCAL_NAME = "lab.local.json"
ENVIRONMENT = "EDGEIST_LAB_LOCAL"


def local_path(lab_path: str) -> str | None:
    """Where the local values of a lab file are looked for, or None when they are turned off."""
    named = os.environ.get(ENVIRONMENT)
    if named is not None:
        return os.path.abspath(named) if named else None
    return os.path.join(os.path.dirname(os.path.abspath(lab_path)), LOCAL_NAME)


def files(lab_path: str) -> list[str]:
    """The files a lab is read from: the lab file and, where there is one, its local file. A program
    that reads a lab again when it changed watches these."""
    local = local_path(lab_path)
    return [lab_path] + ([local] if local and os.path.isfile(local) else [])


def read_local(path: str) -> dict:
    """The content of a local file, checked: {"boards": {name: {field: value}}, "tools": {name: path}}."""
    with open(path, encoding="utf-8") as handle:
        try:
            local = json.load(handle)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
    if not isinstance(local, dict):
        raise ValueError(f"{path}: an object with \"boards\" and \"tools\" is expected")
    boards = local.get("boards", {})
    if not isinstance(boards, dict) or not all(isinstance(fields, dict) for fields in boards.values()):
        raise ValueError(f"{path}: \"boards\" is an object of board name -> fields (not a list, as in a lab file)")
    tools = local.get("tools", {})
    if not isinstance(tools, dict):
        raise ValueError(f"{path}: \"tools\" is an object of tool name -> path")
    unknown = sorted(set(local) - {"boards", "tools", "description"})
    if unknown:
        raise ValueError(f"{path}: unknown entr{'y' if len(unknown) == 1 else 'ies'} {', '.join(unknown)}")
    return {"boards": boards, "tools": tools}


def apply(lab: dict, local: dict) -> dict:
    """The lab with the local fields laid over its boards and its tools (the lab is changed and returned)."""
    boards = local.get("boards", {})
    for entry in lab.get("boards", []):
        if isinstance(entry, dict) and entry.get("name") in boards:
            entry.update(boards[entry["name"]])
    if local.get("tools"):
        lab["tools"] = {**lab.get("tools", {}), **local["tools"]}
    return lab


def load(path: str) -> dict:
    """A lab file as the tools use it: its content with the fields of its local file laid over it.
    Raises OSError when the lab file cannot be read and ValueError when one of the two is not valid."""
    with open(path, encoding="utf-8") as handle:
        try:
            lab = json.load(handle)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
    local = local_path(path)
    if local and os.path.isfile(local) and isinstance(lab, dict):
        apply(lab, read_local(local))
    return lab


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) != 1 or arguments[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if arguments else 2
    try:
        lab = load(arguments[0])
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    local = local_path(arguments[0])
    print(f"# {arguments[0]}" + (f" with {local}" if local and os.path.isfile(local) else " (no local file)"), file=sys.stderr)
    json.dump(lab, sys.stdout, indent=2, ensure_ascii=False)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
