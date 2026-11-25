"""The sensor hardware of the boards: what a profile can choose as a data source.

A board with sensors implements edgeist_sensors.h in ``boards/<board>/board/sensors.c``. That file
holds a table of channels for every sensor, as ::

    static const edgeist_sensor_channel_t k_motion_channels[6] = {
        { "accel_x", "m/s2", 9.81F },
        ...

and this module reads the tables from the file itself, so that the dashboard shows the channels the
firmware has: their names (which a build takes in EDGEIST_BOARD_SENSOR_CHANNELS), their units and
the typical magnitude the firmware divides by. What the file does not say is the part behind a
table; ``PARTS`` names it, and ``tests/test_catalog.py`` checks that every table has a part and
every part a table.

The order of the tables in the file is the order the firmware lists the sensors in. A sensor that
does not answer on the board is left out there; `info` of a board that runs the sensor application
says which channels it has.
"""

from __future__ import annotations

import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))

#: board directory -> table of its sensors.c -> (part, what it measures)
PARTS = {
    "codecell-c6": {
        "motion": ("BNO085", "acceleration and rotation"),
        "light": ("VCNL4040", "light and proximity"),
    },
    "psoc-edge-e84-ai": {
        "motion": ("BMI270", "acceleration and rotation"),
        "magnetic": ("BMM350", "magnetic field"),
        "pressure": ("DPS368", "air pressure"),
        "climate": ("SHT4x", "temperature and humidity"),
        "sound": ("two PDM microphones", "sound level"),
        "radar": ("BGT60TR13C", "distance and motion by radar"),
    },
    "frdm-mcxn947": {
        "temperature": ("P3T1755DP", "temperature"),
        "touch": ("touch pad (TSI)", "a finger on the pad"),
    },
}

#: At most this many channels per board (EDGEIST_SENSOR_MAX_CHANNELS) and sources per node (kMaxSources).
MAX_CHANNELS = 16
MAX_SOURCES = 4
#: Longest name a source sends its samples under (kSourceNameBytes).
MAX_NAME = 8

TABLE = re.compile(r"static const edgeist_sensor_channel_t k_(\w+?)_channels?(?:\[[^\]]*\])?\s*=\s*\{(.*?)\};", re.DOTALL)
CHANNEL = re.compile(r'\{?\s*"([^"]+)"\s*,\s*"([^"]*)"\s*,\s*([A-Za-z0-9_.]+)\s*\}?')
DEFINE = re.compile(r"^#define\s+(\w+)\s+([0-9.]+)F?\b", re.MULTILINE)


def sensors_file(board_directory: str) -> str:
    return os.path.join(ROOT, "boards", board_directory, "board", "sensors.c")


def read_sensors(path: str) -> list[dict]:
    """The sensor tables of a sensors.c, in the order of the file: [{table, channels: [{name, unit, scale}]}]."""
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    defines = {name: float(value) for name, value in DEFINE.findall(text)}
    sensors = []
    for table, body in TABLE.findall(text):
        channels = []
        for name, unit, scale in CHANNEL.findall(body):
            number = defines.get(scale)
            if number is None:
                number = float(scale.rstrip("Ff"))
            channels.append({"name": name, "unit": unit, "scale": number})
        if channels:
            line = text[: text.index(f"k_{table}_channel")].count("\n") + 1
            sensors.append({"table": table, "channels": channels, "line": line})
    return sensors


def board_sensors(board_directory: str) -> list[dict]:
    """The sensors of a board, [] for a board without any: [{id, part, measures, channels, source}]."""
    path = sensors_file(board_directory)
    if not os.path.exists(path):
        return []
    parts = PARTS.get(board_directory, {})
    sensors = []
    for sensor in read_sensors(path):
        part, measures = parts.get(sensor["table"], (sensor["table"], ""))
        sensors.append({"id": sensor["table"], "part": part, "measures": measures, "channels": sensor["channels"],
                        "source": {"path": os.path.relpath(path, ROOT), "line": sensor["line"]}})
    return sensors


def all_boards() -> dict[str, list[dict]]:
    """board directory -> its sensors, for every board that has a sensors.c."""
    found = {}
    for directory in sorted(os.listdir(os.path.join(ROOT, "boards"))):
        sensors = board_sensors(directory)
        if sensors:
            found[directory] = sensors
    return found


def channel_names(board_directory: str) -> list[str]:
    return [channel["name"] for sensor in board_sensors(board_directory) for channel in sensor["channels"]]


def in_board_order(board_directory: str, names: list[str]) -> list[str]:
    """The chosen channels in the order the firmware has them, whatever the order they were chosen in."""
    return [name for name in channel_names(board_directory) if name in names]
