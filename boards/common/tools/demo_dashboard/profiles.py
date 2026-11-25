"""Profiles of demo applications: their format, and the files they are kept in.

A profile says where the data of a demonstration comes from, where it is processed and where the
result is shown::

    data sources  ->  processing nodes  ->  data sinks
    (boards with      (one model, its       (boards with a display, which show the
    sensors)          layers divided        status lines of the network; this
                      among them)           dashboard is always one)

    {
      "format": "edgeist-demo-profile", "version": 1,
      "name": "S1: gestures on the CodeCell C6", "notes": "",
      "application": "sensors",                 # the kind of demonstration; "sensors" is the only one
      "sources": [                              # in the order their channels have in the model input
        {"board": "c6", "kind": "codecell-c6", "channels": ["accel_x", ...]}
      ],
      "fusion": "fused",                        # several sources: "fused" (side by side, one class)
                                                # or "separate" (each classified by the same model)
      "input": {"kind": "statistics",           # what the model gets of a window: "statistics" or "samples"
                "window": 25, "rate_hz": 25},   # samples per window, samples per second
      "classes": ["Ruhe", "Kippen", "Schütteln"],
      "model": {"id": "1a2b3c4d-5e6f7a8b"},     # a model of the dashboard's store; in a shipped profile
                                                # "path": a directory of the repository with its two files
      "nodes": [                                # in node order; node 0 is the head
        {"board": "c6", "kind": "codecell-c6", "first": 0, "last": 4}
      ],
      "training": {"mode": "full",              # inference, full, last_layer, frozen_prefix
                   "frozen_prefix": 0, "optimizer": "sgd", "learning_rate": 0.2, "batch": 5,
                   "bptt_window": 0, "clip_norm": 0.0, "rehearsal": true},
      "sinks": [{"board": "mcb", "kind": "mcbstm32f200"}],
      "session": {"teach_seconds": 15, "check_seconds": 8, "countdown_seconds": 3},
      "saved": "2026-11-25T14:02:11+0100"
    }

Boards are named as in the lab files (``examples/train_compare/lab_mixed.json``); ``kind`` is their
directory under ``boards/``. A source whose board is node 0 is read by the head itself; every other
source runs the sensor application as a source and sends its samples to the head. A board has one
job: a worker and a sink cannot be sources.

    <data>/profiles/<file>.json   a saved profile
    <data>/trash/                 deleted profiles (moved there, not removed)
    examples/gestures/profiles/   the profiles the repository ships; they are opened, changed and
                                  saved under <data>, never written back
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
EXAMPLES = os.path.join(ROOT, "examples", "gestures", "profiles")

FORMAT = "edgeist-demo-profile"
VERSION = 1
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\.json$")
MODEL_ID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{8}$")
BOARD_NAME = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
CHANNEL_NAME = re.compile(r"^[A-Za-z0-9_]{1,24}$")

APPLICATIONS = ("sensors",)
FUSIONS = ("fused", "separate")
INPUTS = ("statistics", "samples")
MODES = ("inference", "full", "last_layer", "frozen_prefix")
OPTIMIZERS = ("sgd", "momentum", "adam")
MAX_CLASSES = 64
MAX_SOURCES = 4
MAX_NODES = 16
MAX_WINDOW = 256

DEFAULT_TRAINING = {"mode": "full", "frozen_prefix": 0, "optimizer": "sgd", "learning_rate": 0.2, "batch": 5, "bptt_window": 0, "clip_norm": 0.0,
                    "rehearsal": True}
DEFAULT_SESSION = {"teach_seconds": 15, "check_seconds": 8, "countdown_seconds": 3}
DEFAULT_INPUT = {"kind": "statistics", "window": 25, "rate_hz": 25}


class ProfileError(ValueError):
    """A profile, a file name or a stored document that cannot be used."""


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def slug(name: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip()).strip("._-")
    return (text or "profile")[:60]


def write_atomically(path: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".tmp-")
    with os.fdopen(handle, "wb") as out:
        out.write(data)
    os.replace(temporary, path)


def empty_profile() -> dict:
    return {"format": FORMAT, "version": VERSION, "name": "New profile", "notes": "", "application": "sensors", "sources": [], "fusion": "fused",
            "input": dict(DEFAULT_INPUT), "classes": ["Klasse 0", "Klasse 1"], "model": {}, "nodes": [], "training": dict(DEFAULT_TRAINING),
            "sinks": [], "session": dict(DEFAULT_SESSION)}


def _number(value: Any, what: str, lowest: float, highest: float, whole: bool = True) -> float | int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (whole and int(value) != value) or not lowest <= value <= highest:
        raise ProfileError(f"{what}: expected a{' whole' if whole else ''} number from {lowest:g} to {highest:g}")
    return int(value) if whole else float(value)


def _board(entry: Any, what: str) -> dict:
    if not isinstance(entry, dict) or not isinstance(entry.get("board"), str) or not BOARD_NAME.match(entry["board"]):
        raise ProfileError(f"{what}: expected a board of the lab files by its name")
    kind = entry.get("kind", "")
    if not isinstance(kind, str) or not re.match(r"^[a-z0-9-]{0,40}$", kind):
        raise ProfileError(f"{what}: 'kind' is the board's directory under boards/")
    return {"board": entry["board"], "kind": kind}


def validate(document: Any) -> dict:
    """The profile in its normal form (every field present, nothing else kept). ProfileError says what is wrong
    with its *form*; whether it fits the boards and the model is the business of profile_checks."""
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        raise ProfileError(f"not a profile of this dashboard (\"format\": \"{FORMAT}\")")
    if document.get("version") != VERSION:
        raise ProfileError(f"profile version {document.get('version')!r}: this dashboard reads version {VERSION}")
    name = document.get("name")
    if not isinstance(name, str) or not name.strip() or len(name) > 120:
        raise ProfileError("a profile needs a name of 1 to 120 characters")
    notes = document.get("notes", "")
    if not isinstance(notes, str) or len(notes) > 4000:
        raise ProfileError("'notes' is text of up to 4000 characters")
    application = document.get("application", "sensors")
    if application not in APPLICATIONS:
        raise ProfileError(f"application {application!r}: expected one of {', '.join(APPLICATIONS)}")

    sources = []
    for index, entry in enumerate(document.get("sources") or []):
        source = _board(entry, f"source {index + 1}")
        channels = entry.get("channels")
        if not isinstance(channels, list) or any(not isinstance(name_, str) or not CHANNEL_NAME.match(name_) for name_ in channels):
            raise ProfileError(f"source {index + 1} ({source['board']}): 'channels' lists the names of the channels that are used")
        if len(set(channels)) != len(channels):
            raise ProfileError(f"source {index + 1} ({source['board']}): a channel is named twice")
        source["channels"] = list(channels)
        sources.append(source)
    if len(sources) > MAX_SOURCES:
        raise ProfileError(f"{len(sources)} sources: a node takes the samples of at most {MAX_SOURCES}")
    fusion = document.get("fusion", "fused")
    if fusion not in FUSIONS:
        raise ProfileError(f"fusion {fusion!r}: expected 'fused' or 'separate'")

    given = document.get("input") or {}
    if not isinstance(given, dict) or given.get("kind", "statistics") not in INPUTS:
        raise ProfileError("input.kind: expected 'statistics' or 'samples'")
    model_input = {"kind": given.get("kind", "statistics"), "window": _number(given.get("window", 25), "input.window", 2, MAX_WINDOW),
                   "rate_hz": _number(given.get("rate_hz", 25), "input.rate_hz", 1, 200)}

    classes = document.get("classes") or []
    if not isinstance(classes, list) or not 2 <= len(classes) <= MAX_CLASSES:
        raise ProfileError(f"'classes' names 2 to {MAX_CLASSES} classes")
    for label in classes:
        if not isinstance(label, str) or not label.strip() or len(label) > 40 or "\n" in label or "\r" in label:
            raise ProfileError("a class name is one line of 1 to 40 characters")
    classes = [label.strip() for label in classes]

    given = document.get("model") or {}
    if not isinstance(given, dict):
        raise ProfileError("'model' names the model by its id (or, in a shipped profile, by its path)")
    model: dict = {}
    if given.get("id"):
        if not isinstance(given["id"], str) or not MODEL_ID.match(given["id"]):
            raise ProfileError("model.id is not an id of the model store")
        model["id"] = given["id"]
    if given.get("path"):
        path = given["path"]
        if not isinstance(path, str) or os.path.isabs(path) or ".." in path.split("/"):
            raise ProfileError("model.path is a directory of the repository, relative to its root")
        model["path"] = path
    for key in ("name", "definition"):
        if key in given and isinstance(given[key], (str, dict)):
            model[key] = given[key]

    nodes = []
    for index, entry in enumerate(document.get("nodes") or []):
        node = _board(entry, f"node {index}")
        node["first"] = _number(entry.get("first", 0), f"node {index}: first layer", 0, 100000)
        node["last"] = _number(entry.get("last", 0), f"node {index}: last layer", 0, 100000)
        nodes.append(node)
    if len(nodes) > MAX_NODES:
        raise ProfileError(f"{len(nodes)} nodes: a cluster has at most {MAX_NODES}")

    given = document.get("training") or {}
    if not isinstance(given, dict):
        raise ProfileError("'training' holds the settings of the training on the boards")
    training = dict(DEFAULT_TRAINING)
    if given.get("mode", "full") not in MODES:
        raise ProfileError(f"training.mode: expected one of {', '.join(MODES)}")
    if given.get("optimizer", "sgd") not in OPTIMIZERS:
        raise ProfileError(f"training.optimizer: expected one of {', '.join(OPTIMIZERS)}")
    training.update({
        "mode": given.get("mode", "full"),
        "frozen_prefix": _number(given.get("frozen_prefix", 0), "training.frozen_prefix", 0, 100000),
        "optimizer": given.get("optimizer", "sgd"),
        "learning_rate": _number(given.get("learning_rate", 0.2), "training.learning_rate", 1e-6, 10.0, whole=False),
        "batch": _number(given.get("batch", 5), "training.batch", 1, 64),
        "bptt_window": _number(given.get("bptt_window", 0), "training.bptt_window", 0, MAX_WINDOW),
        "clip_norm": _number(given.get("clip_norm", 0.0), "training.clip_norm", 0.0, 1000.0, whole=False),
        "rehearsal": bool(given.get("rehearsal", True)),
    })

    sinks = [_board(entry, f"sink {index + 1}") for index, entry in enumerate(document.get("sinks") or [])]
    given = document.get("session") or {}
    if not isinstance(given, dict):
        raise ProfileError("'session' holds the times of a teaching session")
    session = {"teach_seconds": _number(given.get("teach_seconds", 15), "session.teach_seconds", 1, 600, whole=False),
               "check_seconds": _number(given.get("check_seconds", 8), "session.check_seconds", 1, 600, whole=False),
               "countdown_seconds": _number(given.get("countdown_seconds", 3), "session.countdown_seconds", 0, 30)}

    profile = {"format": FORMAT, "version": VERSION, "name": name.strip(), "notes": notes, "application": application, "sources": sources,
               "fusion": fusion, "input": model_input, "classes": classes, "model": model, "nodes": nodes, "training": training, "sinks": sinks,
               "session": session}
    if isinstance(document.get("lab"), str):
        profile["lab"] = document["lab"]
    if isinstance(document.get("saved"), str):
        profile["saved"] = document["saved"]
    return profile


# --- What a profile means ---------------------------------------------------------------------------------


def head(profile: dict) -> str | None:
    """The board of node 0: it takes the samples and leads the others."""
    return profile["nodes"][0]["board"] if profile.get("nodes") else None


def is_local(profile: dict, source: dict) -> bool:
    """Whether the head reads this source's sensors itself (they are its own)."""
    return source["board"] == head(profile)


def remote_sources(profile: dict) -> list[dict]:
    return [source for source in profile.get("sources") or [] if not is_local(profile, source)]


def stream_channels(profile: dict) -> int | None:
    """Channels of one window: of all sources side by side (fused), or of each source (separate; None when they differ)."""
    counts = [len(source["channels"]) for source in profile.get("sources") or []]
    if not counts:
        return 0
    if profile.get("fusion") == "separate":
        return counts[0] if len(set(counts)) == 1 else None
    return sum(counts)


def model_inputs(profile: dict) -> int | None:
    """The number of inputs a model needs for the sources and the input of this profile."""
    channels = stream_channels(profile)
    if channels is None:
        return None
    return 2 * channels if profile["input"]["kind"] == "statistics" else profile["input"]["window"] * channels


def source_name(source: dict) -> str:
    """The name a source sends its samples under: its lab name, cut to the 8 characters a datagram holds."""
    return re.sub(r"[^A-Za-z0-9_-]", "", source["board"])[:8]


def board_jobs(profile: dict) -> dict[str, list[str]]:
    """board -> its jobs in this profile ("head", "worker", "source", "sink"), for the page and the checks."""
    jobs: dict[str, list[str]] = {}
    for index, node in enumerate(profile.get("nodes") or []):
        jobs.setdefault(node["board"], []).append("head" if index == 0 else "worker")
    for source in profile.get("sources") or []:
        jobs.setdefault(source["board"], []).append("source")
    for sink in profile.get("sinks") or []:
        jobs.setdefault(sink["board"], []).append("sink")
    return jobs


# --- The files -----------------------------------------------------------------------------------------------


class Profiles:
    def __init__(self, data: str, examples: str = EXAMPLES) -> None:
        self.data = os.path.abspath(data)
        self.directory = os.path.join(self.data, "profiles")
        self.trash = os.path.join(self.data, "trash")
        self.examples = examples
        os.makedirs(self.directory, exist_ok=True)

    def _path(self, file: str, example: bool = False) -> str:
        if not isinstance(file, str) or not NAME.match(file):
            raise ProfileError(f"'{file}' is not a profile file name (letters, digits, '.', '_' and '-', ending in .json)")
        return os.path.join(self.examples if example else self.directory, file)

    def _listing(self, directory: str, example: bool) -> list[dict]:
        found = []
        for file in sorted(os.listdir(directory)) if os.path.isdir(directory) else []:
            if not NAME.match(file):
                continue
            entry = {"file": file, "example": example, "name": file, "error": None}
            try:
                with open(os.path.join(directory, file), encoding="utf-8") as handle:
                    profile = validate(json.load(handle))
                entry.update({"name": profile["name"], "saved": profile.get("saved"), "notes": profile["notes"],
                              "boards": sorted(board_jobs(profile))})
            except (OSError, ValueError) as error:
                entry["error"] = str(error)
            found.append(entry)
        return found

    def list(self) -> dict:
        return {"examples": self._listing(self.examples, True), "saved": self._listing(self.directory, False)}

    def load(self, file: str, example: bool = False) -> dict:
        path = self._path(file, example)
        try:
            with open(path, encoding="utf-8") as handle:
                return validate(json.load(handle))
        except FileNotFoundError as error:
            raise ProfileError(f"no profile {file}") from error
        except json.JSONDecodeError as error:
            raise ProfileError(f"{file} is not JSON: {error}") from error

    def path(self, file: str) -> str:
        return self._path(file)

    def save(self, document: Any, file: str | None = None, overwrite: bool = True) -> dict:
        """Stores a profile under <data>/profiles; without `file` under a name made from the profile's name."""
        profile = validate(document)
        profile["saved"] = now_iso()
        file = file or slug(profile["name"]) + ".json"
        path = self._path(file)
        if not overwrite and os.path.exists(path):
            raise ProfileError(f"{file} exists already")
        write_atomically(path, (json.dumps(profile, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        return {"file": file, "profile": profile}

    def keep(self, document: Any, file: str | None = None) -> dict:
        """Stores the profile a deploy takes: in its file when it has one; a profile that was never saved under
        a name made from its name that no other profile has (the same profile, saved before, is found again)."""
        profile = validate(document)
        if file:
            return self.save(profile, file)
        base = slug(profile["name"])
        for number in range(1, 1000):
            candidate = f"{base}.json" if number == 1 else f"{base[:56]}_{number}.json"
            path = self._path(candidate)
            if not os.path.exists(path):
                return self.save(profile, candidate)
            try:
                stored = self.load(candidate)
            except ProfileError:
                continue
            if {key: value for key, value in stored.items() if key != "saved"} == {key: value for key, value in profile.items() if key != "saved"}:
                return {"file": candidate, "profile": stored}
        raise ProfileError("no free file name for this profile: save it under another name")

    def delete(self, file: str) -> str:
        path = self._path(file)
        if not os.path.exists(path):
            raise ProfileError(f"no profile {file}")
        os.makedirs(self.trash, exist_ok=True)
        target = os.path.join(self.trash, f"{time.strftime('%Y%m%d-%H%M%S')}-{file}")
        os.replace(path, target)
        return target
