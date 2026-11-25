"""What every board of the lab has: memory in total, and what a node of a test may use of it.

Two kinds of numbers, each with the place it comes from (``source``: a file of this repository
and the line, found again every time the dashboard starts):

* **Total memory** of the board: the memory regions of the linker script its firmware is built
  with (``boards/<board>/startup/*.ld``), read from the script itself; for the boards without a
  linker script of their own (ESP-IDF, the ESP8266 SDK, Linux) the memory of the chip as the
  board's README states it.
* **What a node may use** (its *budget*): the numbers of ``examples/train_compare/cluster_test.py``,
  imported from there, so that the dashboard decides as the test runner does:
  ``RAM_BUDGETS`` (RAM for a node's arena, its trainable image and the heap of the runtime's
  tables, measured from the linked node firmware), ``PEER_RAM_BYTES`` (RAM a node holds for
  every other node of its cluster), ``CASE_BUDGETS`` (flash for the files of a test) and
  ``MAX_NODES``. A board of a lab file may give its own ``ram_budget`` and ``case_budget``.

Nothing here is estimated by the dashboard; README.md (next to this file) lists every source.
"""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
TOOLS = os.path.dirname(HERE)
TRAIN_COMPARE = os.path.join(ROOT, "examples", "train_compare")
for path in (TOOLS, TRAIN_COMPARE):
    if path not in sys.path:
        sys.path.insert(0, path)

import cluster_test  # noqa: E402  (examples/train_compare: budgets and the rules of the test runner)
from train_compare import nodes  # noqa: E402  (the memory rule of a node: RangePlans.ram)

KIB = 1024
MIB = 1024 * 1024


@dataclass
class Source:
    """A file of the repository and the line in it that states a number."""

    path: str
    line: int | None
    text: str

    def as_dict(self) -> dict:
        return {"path": self.path, "line": self.line, "text": self.text}


def find_line(path: str, phrase: str) -> Source:
    """The first line of ``path`` (relative to the repository) that contains ``phrase``."""
    full = os.path.join(ROOT, path)
    try:
        with open(full, encoding="utf-8", errors="replace") as handle:
            for number, line in enumerate(handle, start=1):
                if phrase in line:
                    return Source(path, number, line.strip())
    except OSError:
        pass
    return Source(path, None, f"not found: {phrase!r}")


@dataclass
class Region:
    """A memory region: its name, its size and where the size comes from."""

    name: str
    bytes: int
    kind: str  # "ram" (counts into the total RAM), "code" (RAM that holds the program), "external", "flash", "checkpoint"
    source: Source

    def as_dict(self) -> dict:
        return {"name": self.name, "bytes": self.bytes, "kind": self.kind, "source": self.source.as_dict()}


LINKER_REGION = re.compile(r"^\s*(\w+)\s*\(([a-z]+)\)\s*:\s*ORIGIN\s*=\s*[^,]+,\s*LENGTH\s*=\s*([0-9A-Fa-fxKM+\- ]+)")
LINKER_TERM = re.compile(r"([+-]?)\s*(0x[0-9A-Fa-f]+|\d+)\s*([KM]?)")


def linker_length(expression: str) -> int:
    """A LENGTH of a MEMORY block: a number, or a sum and difference of them (320K - 1K, 0x300000 - 0x1000)."""
    total = 0
    for sign, number, unit in LINKER_TERM.findall(expression):
        value = int(number, 0) * {"": 1, "K": KIB, "M": MIB}[unit]
        total += -value if sign == "-" else value
    return total


def linker_regions(path: str, kinds: dict[str, str]) -> list[Region]:
    """The regions of the MEMORY block of a linker script that ``kinds`` names, in the order of the script."""
    regions = []
    full = os.path.join(ROOT, path)
    with open(full, encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            match = LINKER_REGION.match(line)
            if not match or match.group(1) not in kinds:
                continue
            length = linker_length(match.group(3))
            regions.append(Region(match.group(1), length, kinds[match.group(1)], Source(path, number, line.strip())))
    return regions


@dataclass
class Board:
    """A kind of board (its directory under boards/) and its memory."""

    directory: str
    title: str
    chip: str
    core: str
    link: str
    regions: list[Region] = field(default_factory=list)
    note: str = ""

    def ram_total(self) -> int:
        return sum(region.bytes for region in self.regions if region.kind == "ram")

    def flash_total(self) -> int:
        """Flash for program, model and checkpoints; a board that runs its node from RAM (NUCLEO-N657X0-Q): its CODE region and checkpoints."""
        kinds = ("flash", "checkpoint") if any(region.kind == "flash" for region in self.regions) else ("code", "checkpoint")
        return sum(region.bytes for region in self.regions if region.kind in kinds)


def _stated(directory: str, readme_phrase: str, name: str, size: int, kind: str, path: str | None = None) -> Region:
    return Region(name, size, kind, find_line(path or f"boards/{directory}/README.md", readme_phrase))


def _boards() -> dict[str, Board]:
    """Every kind of board of the lab files; title, chip, core and link as boards/README.md lists them."""
    linker = {
        "nucleo-h563zi": ("boards/nucleo-h563zi/startup/STM32H563xx_FLASH.ld", {"RAM": "ram", "FLASH": "flash", "CHECKPOINT": "checkpoint"}),
        "nucleo-f767zi": ("boards/nucleo-f767zi/startup/STM32F767ZI_FLASH.ld", {"RAM": "ram", "DMA_RAM": "ram", "FLASH": "flash", "CHECKPOINT": "checkpoint"}),
        "nucleo-n657x0-q": ("boards/nucleo-n657x0-q/startup/STM32N657X0_RAM.ld", {"CODE": "code", "RAM": "ram", "DMA_RAM": "ram", "CHECKPOINT": "checkpoint"}),
        "frdm-mcxn947": ("boards/frdm-mcxn947/startup/MCXN947_flash.ld", {"STACK": "ram", "RAM": "ram", "FLASH": "flash", "CHECKPOINT": "checkpoint"}),
        "mcbstm32f200": ("boards/mcbstm32f200/startup/STM32F207IG_FLASH.ld", {"RAM": "ram", "FLASH": "flash", "CHECKPOINT": "checkpoint"}),
        "psoc-edge-e84-ai": ("boards/psoc-edge-e84-ai/startup/psoc_edge_e84_ai.ld",
                             {"SOCMEM": "ram", "DTCM": "ram", "HYPERRAM": "external", "FLASH": "flash", "CHECKPOINT": "checkpoint"}),
        # RAM_NOCACHE is the OCRAM again (its uncached alias): not counted twice.
        "sipeed-m0s-dock": ("boards/sipeed-m0s-dock/startup/sipeed_m0s_dock.ld",
                            {"RAM": "ram", "WIFI_RAM": "ram", "FLASH": "flash", "CHECKPOINT": "checkpoint"}),
    }
    boards = {
        "nucleo-h563zi": Board("nucleo-h563zi", "NUCLEO-H563ZI", "STM32H563ZI", "Cortex-M33, 250 MHz", "ethernet"),
        "nucleo-f767zi": Board("nucleo-f767zi", "NUCLEO-F767ZI", "STM32F767ZI", "Cortex-M7, 216 MHz", "ethernet"),
        "nucleo-n657x0-q": Board("nucleo-n657x0-q", "NUCLEO-N657X0-Q", "STM32N657X0", "Cortex-M55, 800 MHz", "ethernet",
                                 note="A node runs from RAM in development boot: CODE holds the program, RAM and DMA_RAM the data."),
        "frdm-mcxn947": Board("frdm-mcxn947", "FRDM-MCXN947", "NXP MCXN947", "Cortex-M33 (core 0), 150 MHz", "ethernet"),
        "mcbstm32f200": Board("mcbstm32f200", "MCBSTM32F200", "STM32F207IG", "Cortex-M3 without FPU, 120 MHz", "ethernet",
                              note="Display: shows the class a model reports (UDP 7010)."),
        "psoc-edge-e84-ai": Board("psoc-edge-e84-ai", "PSOC Edge E84 AI Kit", "Infineon PSE846GPS2DBZC4A", "Cortex-M55 with Helium, 400 MHz", "wlan",
                                  note="The heap spills into the 16 MiB HyperRAM when the SoCMEM is full."),
        "esp32-thing-plus": Board("esp32-thing-plus", "ESP32 Thing Plus", "ESP32-D0WD-V3", "2 x Xtensa LX6, 240 MHz", "wlan", [
            _stated("esp32-thing-plus", "520 KiB SRAM", "SRAM", 520 * KIB, "ram"),
            _stated("esp32-thing-plus", "16 MiB flash", "flash", 16 * MIB, "flash")],
            note="Static SRAM (.bss, .data) is limited to 176.5 KiB by the ESP32's memory map; the WLAN takes its part of the heap."),
        "wemos-lolin32": Board("wemos-lolin32", "Wemos LOLIN32", "ESP32-D0WDQ6 v1.0", "2 x Xtensa LX6, 240 MHz", "wlan", [
            _stated("wemos-lolin32", "520 KiB SRAM", "SRAM", 520 * KIB, "ram"),
            _stated("wemos-lolin32", "4 MiB flash, MAC", "flash", 4 * MIB, "flash")]),
        "d1-mini-esp32": Board("d1-mini-esp32", "D1 Mini ESP32", "ESP32-D0WDQ6 v1.0", "2 x Xtensa LX6, 240 MHz", "wlan", [
            _stated("d1-mini-esp32", "520 KiB SRAM", "SRAM", 520 * KIB, "ram"),
            _stated("d1-mini-esp32", "4 MiB flash, MAC", "flash", 4 * MIB, "flash")]),
        "codecell-c6": Board("codecell-c6", "CodeCell C6", "ESP32-C6FH8", "RISC-V, 160 MHz, no FPU", "wlan", [
            _stated("codecell-c6", "512 KiB SRAM", "SRAM", 512 * KIB, "ram"),
            _stated("codecell-c6", "8 MiB flash in the package", "flash", 8 * MIB, "flash")]),
        "heltec-wifi-kit-8": Board("heltec-wifi-kit-8", "Heltec WiFi Kit 8", "ESP8266EX", "Xtensa L106, 160 MHz, no FPU", "wlan", [
            _stated("heltec-wifi-kit-8", "96 KiB of data RAM, 48 KiB of instruction RAM", "data RAM", 96 * KIB, "ram"),
            _stated("heltec-wifi-kit-8", "4 MiB SPI flash", "flash", 4 * MIB, "flash")],
            note="Display: shows the class a model reports (UDP 7010). About 12 KB of data RAM are free while the default application runs."),
        "sipeed-m0s-dock": Board("sipeed-m0s-dock", "Sipeed M0S Dock", "Bouffalo BL616", "RISC-V E907 with FPU, 320 MHz", "wlan",
                                 note="The OCRAM (RAM) holds code, data, stacks and the heap; the WRAM (WIFI_RAM) the WLAN's buffers and lwIP's heap "
                                      "and pools. Console and flashing over the chip's own USB (no probe); not a coordinator."),
        "raspberry-pi-zero-w": Board("raspberry-pi-zero-w", "Raspberry Pi Zero W", "BCM2835", "ARM1176JZF-S, 1 GHz, Linux", "wlan", [
            _stated("raspberry-pi-zero-w", "512 MiB SDRAM", "SDRAM", 512 * MIB, "ram"),
            _stated("raspberry-pi-zero-w", "micro-SD card (here a SanDisk 8 GB)", "SD card", 8_000_000_000, "flash")],
            note="Linux: 426 MiB of the 512 MiB for the system, the node is a program; its budgets are limits of cluster_test.py."),
    }
    for directory, (path, kinds) in linker.items():
        boards[directory].regions = linker_regions(path, kinds)
    return boards


BOARDS = _boards()


def budget_sources() -> dict[str, Source]:
    """Where the budgets of cluster_test.py are defined and explained."""
    path = os.path.relpath(cluster_test.__file__, ROOT)
    return {
        "ram_budget": find_line(path, "RAM_BUDGETS = {"),
        "peer_ram": find_line(path, "PEER_RAM_BYTES = {"),
        "case_budget": find_line(path, "CASE_BUDGETS = {"),
        "max_nodes": find_line(path, "MAX_NODES = {"),
        "ram_rule": find_line(os.path.relpath(nodes.__file__, ROOT), "def ram(self, first: int, last: int)"),
        "firmware_arena": find_line(os.path.relpath(nodes.__file__, ROOT), "def firmware_arena(peak: int)"),
        "heap": find_line(os.path.relpath(nodes.__file__, ROOT), "HEAP_BYTES_PER_LAYER ="),
    }


def lab_entry_budgets(entry: dict, node_count: int) -> dict:
    """The budgets of a board of a lab file in a test of ``node_count`` nodes, as cluster_test.py computes them."""
    directory = cluster_test.board_dir(entry)
    alone = entry.get("ram_budget", cluster_test.RAM_BUDGETS.get(directory, 0))
    return {
        "ram_alone": alone,
        "ram": cluster_test.ram_budget(entry, max(1, node_count)),
        "peer_ram": 0 if "ram_budget" in entry else cluster_test.PEER_RAM_BYTES.get(directory, 0),
        "case": cluster_test.case_budget(entry),
        "max_nodes": cluster_test.max_nodes(entry),
        "from_lab_file": sorted(key for key in ("ram_budget", "case_budget", "max_nodes") if key in entry),
    }


def describe_board(entry: dict) -> dict:
    """What the page shows of a board of a lab file before it is part of a test."""
    directory = cluster_test.board_dir(entry)
    board = BOARDS.get(directory)
    budgets = lab_entry_budgets(entry, 1)
    out = {
        "name": entry["name"],
        "board": directory,
        "known": board is not None and budgets["ram_alone"] > 0,
        "budgets": budgets,
        "flash_method": entry.get("flash"),
        "monitor": bool(entry.get("monitor")),
    }
    if board:
        out.update(title=board.title, chip=board.chip, core=board.core, link=board.link, note=board.note,
                   ram_total=board.ram_total(), flash_total=board.flash_total(), regions=[region.as_dict() for region in board.regions])
    return out


def pc_memory() -> dict:
    """This PC's memory from /proc/meminfo (MemTotal, MemAvailable)."""
    values = {}
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            for line in handle:
                key, _, rest = line.partition(":")
                if key in ("MemTotal", "MemAvailable"):
                    values[key] = int(rest.split()[0]) * KIB
    except (OSError, ValueError, IndexError):
        pass
    return {"total": values.get("MemTotal"), "available": values.get("MemAvailable"), "source": "/proc/meminfo"}
