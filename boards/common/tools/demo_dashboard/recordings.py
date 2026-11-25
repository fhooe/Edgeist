"""The book of a training: what the nodes of a profile were taught, measurement by measurement.

The boards learn, and nothing of their samples reaches this PC. A **measurement** is what the head
took while one class was shown to it: from the moment the page says "now: Kippen" (`label <k>`) to
the moment it says "enough" (`label off`). The head counts it itself (boards/common/app/
app_sensors.cpp, the command `measured`): how long it was, how many samples of its sensors it
has, how many windows the model was trained with, and of every channel the mean, the standard
deviation, the smallest and the largest sample. The dashboard asks for these numbers after every
class it had taught and writes them down here. A head with a firmware that does not know
`measured` gets its measurements counted by this PC (the time between the two commands, the
windows it reported), without the channels.

One book per head and model, ``<data>/recordings/<head board>-<model image>.json``: it describes
what the weights on the nodes have seen, whatever profile was open when it was taught. So the book
is emptied when the nodes take their factory weights again (*Forget*, a deploy that does not keep
the weights), and measurements that were not saved go when the head starts again: what it had
learned from them went with its RAM.

``summary()`` is what the page draws: the totals, the longest and the shortest measurement, every
class with its measurements, and the channels over all samples of a class (the measurements
pooled: the mean weighted by their samples, the deviation from their deviations and the distances
of their means).
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time

FORMAT = "edgeist-demo-recordings"
VERSION = 1
DIRECTORY = "recordings"
MAX_MEASUREMENTS = 2000  # of one book: the oldest go first
STATISTICS = ("mean", "dev", "min", "max")
_LOCK = threading.Lock()  # the server's threads; another process (deploy.py) writes whole files atomically
_SUMMARIES: dict[str, tuple[tuple[int, int] | None, dict]] = {}  # path -> (what the file was, its summary): the page asks every second


def model_image(identifier: str) -> str:
    """The part of a model's id that names its image (the layers), without the weights it started with."""
    return str(identifier or "").split("-")[0]


def path_of(data: str, head: str, model: str) -> str:
    """The book of a head board (its name in the lab) and a model (its id, or the image part of it)."""
    head, model = (re.sub(r"[^A-Za-z0-9_]+", "_", part) or "_" for part in (str(head), model_image(model)))
    return os.path.join(data, DIRECTORY, f"{head}-{model}.json")


def _empty(head: str, model: str) -> dict:
    return {"format": FORMAT, "version": VERSION, "head": head, "model": model_image(model), "updates": None, "next": 1, "measurements": [],
            "notes": []}


def _read(path: str, head: str, model: str) -> dict:
    try:
        with open(path, encoding="utf-8") as handle:
            book = json.load(handle)
    except (OSError, ValueError):
        return _empty(head, model)
    if not isinstance(book, dict) or book.get("format") != FORMAT or not isinstance(book.get("measurements"), list):
        return _empty(head, model)
    book.setdefault("notes", [])
    book.setdefault("next", len(book["measurements"]) + 1)
    book.setdefault("updates", None)
    return book


def _write(path: str, book: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.{os.getpid()}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(book, handle, ensure_ascii=False, indent=1)
        handle.write("\n")
    os.replace(temporary, path)


def _note(book: dict, text: str) -> None:
    book["notes"].append({"time": time.time(), "text": text})
    del book["notes"][:-8]


def clear(data: str, head: str, model: str, why: str) -> int:
    """Empties the book of a head and a model (the nodes hold nothing of it any more). Returns how many measurements went."""
    path = path_of(data, head, model)
    with _LOCK:
        book = _read(path, head, model)
        gone = len(book["measurements"])
        if not gone and not os.path.exists(path):
            return 0
        fresh = _empty(head, model)
        fresh["notes"] = book["notes"]
        if gone:
            _note(fresh, f"{gone} measurement{'s' if gone != 1 else ''} taken out of the book: {why}")
        _write(path, fresh)
        return gone


class Recordings:
    """The book of one head and one model. Every call reads the file and writes it when something changed:
    a deploy (another process) may empty it in between."""

    def __init__(self, data: str, head: str, model: str) -> None:
        self.data, self.head, self.model = data, head, model_image(model)
        self.path = path_of(data, head, model)

    def add(self, measurement: dict, updates: int | None = None) -> dict:
        """Writes a measurement down; returns it with its number. ``updates``: the optimizer steps of the head so far."""
        with _LOCK:
            book = _read(self.path, self.head, self.model)
            entry = dict(measurement)
            entry["number"] = book["next"]
            entry.setdefault("saved", False)
            book["next"] += 1
            book["measurements"].append(entry)
            del book["measurements"][:-MAX_MEASUREMENTS]
            if updates is not None:
                book["updates"] = updates
            _write(self.path, book)
            return entry

    def saved(self, generation: int | None) -> int:
        """The nodes wrote a checkpoint: what was taught until now survives a reset. Returns how many measurements that covers."""
        with _LOCK:
            book = _read(self.path, self.head, self.model)
            fresh = [entry for entry in book["measurements"] if not entry.get("saved")]
            for entry in fresh:
                entry["saved"] = True
                entry["saved_generation"] = generation
            if fresh:
                _write(self.path, book)
            return len(fresh)

    def forget(self, why: str) -> int:
        """The nodes took their factory weights again: nothing of the book is in their weights any more."""
        return clear(self.data, self.head, self.model, why)

    def seen(self, updates: int | None, persistent: bool = True) -> int:
        """What the head says of itself now (`info`: its optimizer steps since it started). A head that counts
        fewer steps than the book knows has started again: what it was taught and did not save went with its RAM.
        Returns how many measurements were taken out of the book for that."""
        if updates is None:
            return 0
        with _LOCK:
            book = _read(self.path, self.head, self.model)
            known = book.get("updates")
            if known is None or updates >= known:
                return 0
            lost = [entry for entry in book["measurements"] if not entry.get("saved") or not persistent]
            book["measurements"] = [entry for entry in book["measurements"] if entry.get("saved") and persistent]
            book["updates"] = updates
            if lost:
                _note(book, f"{len(lost)} measurement{'s' if len(lost) != 1 else ''} taken out of the book: the head started again before "
                            f"{'it was' if len(lost) == 1 else 'they were'} saved, so what it had learned from {'it' if len(lost) == 1 else 'them'} is gone")
            _write(self.path, book)
            return len(lost)

    def summary(self) -> dict:
        try:
            status = os.stat(self.path)
            stamp: tuple[int, int] | None = (status.st_mtime_ns, status.st_size)
        except OSError:
            stamp = None
        with _LOCK:
            cached = _SUMMARIES.get(self.path)
            if cached is not None and cached[0] == stamp:
                return cached[1]
            book = _read(self.path, self.head, self.model)
            summary = summarise(book) | {"head": self.head, "model": self.model, "file": os.path.basename(self.path)}
            _SUMMARIES[self.path] = (stamp, summary)
            return summary


def pooled(parts: list[dict]) -> dict | None:
    """One channel over several measurements: [{"samples", "mean", "dev", "min", "max"}] -> the same over all their samples."""
    parts = [part for part in parts if part.get("samples")]
    total = sum(part["samples"] for part in parts)
    if not total:
        return None
    mean = sum(part["samples"] * part["mean"] for part in parts) / total
    variance = sum(part["samples"] * (part["dev"] ** 2 + (part["mean"] - mean) ** 2) for part in parts) / total
    return {"samples": total, "mean": mean, "dev": math.sqrt(max(0.0, variance)), "min": min(part["min"] for part in parts),
            "max": max(part["max"] for part in parts)}


def _channels(measurements: list[dict]) -> list[dict]:
    """The channels of some measurements, pooled: in the order in which they first appear."""
    order: list[tuple[str, str]] = []
    parts: dict[tuple[str, str], list[dict]] = {}
    units: dict[tuple[str, str], str] = {}
    for measurement in measurements:
        for channel in measurement.get("channels") or []:
            key = (channel.get("stream", ""), channel.get("name", "?"))
            if key not in parts:
                order.append(key)
                parts[key] = []
            parts[key].append(channel)
            units[key] = channel.get("unit") or units.get(key, "")
    out = []
    for key in order:
        together = pooled(parts[key])
        if together is not None:
            out.append({"stream": key[0], "name": key[1], "unit": units.get(key, ""), "measurements": len([part for part in parts[key] if part.get("samples")]),
                        **together})
    return out


def _spread(values: list[float]) -> dict:
    if not values:
        return {"mean": 0.0, "dev": 0.0}
    mean = sum(values) / len(values)
    return {"mean": mean, "dev": math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))}


def summarise(book: dict) -> dict:
    """What the page draws of a book."""
    measurements = book.get("measurements") or []
    listed = [{key: entry.get(key) for key in ("number", "class", "name", "stream", "started", "seconds", "samples", "windows", "rehearsed", "saved",
                                               "counted", "loss_first", "loss_last", "generation")} for entry in measurements]
    classes: dict[int, dict] = {}
    for entry in measurements:
        k = entry.get("class")
        one = classes.setdefault(k, {"class": k, "name": entry.get("name", ""), "measurements": 0, "samples": 0, "windows": 0, "rehearsed": 0, "seconds": 0.0,
                                     "unsaved": 0, "lengths": []})
        one["name"] = entry.get("name", one["name"])  # the name it had when it was taught last
        one["measurements"] += 1
        one["samples"] += entry.get("samples") or 0
        one["windows"] += entry.get("windows") or 0
        one["rehearsed"] += entry.get("rehearsed") or 0
        one["seconds"] += entry.get("seconds") or 0.0
        one["unsaved"] += 0 if entry.get("saved") else 1
        one["lengths"].append(entry.get("seconds") or 0.0)
    per_class = []
    for k in sorted(classes, key=lambda value: (value is None, value)):
        one = classes[k]
        lengths = one.pop("lengths")
        one.update({"longest": max(lengths), "shortest": min(lengths), "mean_seconds": _spread(lengths)["mean"],
                    "channels": _channels([entry for entry in measurements if entry.get("class") == k])})
        per_class.append(one)
    lengths = [entry.get("seconds") or 0.0 for entry in measurements]
    longest = max(listed, key=lambda entry: entry.get("seconds") or 0.0, default=None)
    shortest = min(listed, key=lambda entry: entry.get("seconds") or 0.0, default=None)
    spread = _spread(lengths)
    return {
        "measurements": len(measurements),
        "samples": sum(entry.get("samples") or 0 for entry in measurements),
        "windows": sum(entry.get("windows") or 0 for entry in measurements),
        "rehearsed": sum(entry.get("rehearsed") or 0 for entry in measurements),
        "seconds": sum(lengths),
        "unsaved": sum(1 for entry in measurements if not entry.get("saved")),
        "estimated": sum(1 for entry in measurements if entry.get("counted") != "head"),
        "longest": longest, "shortest": shortest, "mean_seconds": spread["mean"], "dev_seconds": spread["dev"],
        "classes": per_class,
        "channels": _channels(measurements),
        "list": listed[-200:],
        "notes": (book.get("notes") or [])[-3:],
    }


def summary_of(data: str, head: str | None, model: str | None) -> dict | None:
    """The summary of the book of a head and a model, or None when the profile names neither."""
    if not head or not model:
        return None
    return Recordings(data, head, model).summary()
