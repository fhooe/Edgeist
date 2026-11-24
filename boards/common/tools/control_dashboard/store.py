"""The files of the dashboard on this PC: saved tests and the models given to it.

    <data>/tests/<file>.json            a saved test (format below)
    <data>/models/<id>/model.hex        a model given to the page, with its trainable image
    <data>/models/<id>/model_trainable.hex
    <data>/models/<id>/meta.json        its name, when it came, what edgeist-plan-model describes
    <data>/trash/                       deleted tests (a test is moved there, not removed)

``<data>`` is build/control_dashboard unless control_dashboard.py --data names another folder.
A model's id is the CRC-32 of the model image and of the trainable image
(``1a2b3c4d-5e6f7a8b``): the same files given twice are one model.

A saved test (``"format": "edgeist-control-test"``, ``"version": 1``)::

    {
      "format": "edgeist-control-test", "version": 1,
      "name": "MLP over five boards", "notes": "",
      "scope": "network",                       # "single": one controller, "network": a cluster
      "model": {"id": "...", "name": "mlp", "model_bytes": 255, "trainable_bytes": 52008, "layers": 6},
      "training": {"mode": "full",              # inference, full, last_layer, frozen_prefix
                   "frozen_prefix": 0, "optimizer": "sgd", "bptt_window": 0},
      "lab": "examples/train_compare/lab_5boards.json",
      "nodes": [{"board": "h563", "kind": "nucleo-h563zi", "first": 0, "last": 1}, ...],
      "saved": "2026-11-23T14:02:11+01:00"
    }

``nodes`` lists the boards in node order (node 0 is the coordinator) by their name in the lab
files, each with its layers [first, last).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import zlib
from typing import Any

FORMAT = "edgeist-control-test"
VERSION = 1
MAX_MODEL_BYTES = 128 * 1024 * 1024
NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\.json$")
MODEL_ID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{8}$")


class StoreError(ValueError):
    """A request the store refuses: a malformed test, a name that is not allowed, a missing file."""


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def slug(name: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "-", name.strip()).strip("-.").lower()
    return (text or "test")[:70]


def write_atomically(path: str, data: bytes) -> None:
    temporary = f"{path}.tmp{os.getpid()}"
    with open(temporary, "wb") as handle:
        handle.write(data)
    os.replace(temporary, path)


def validate_test(document: Any) -> dict:
    """The test as it is stored: checks its structure (not whether it fits the boards: checks.py does that)."""
    if not isinstance(document, dict):
        raise StoreError("a test is a JSON object")
    if document.get("format", FORMAT) != FORMAT or document.get("version", VERSION) != VERSION:
        raise StoreError(f"not a test of this dashboard (format {FORMAT}, version {VERSION})")
    name = document.get("name")
    if not isinstance(name, str) or not name.strip():
        raise StoreError("a test needs a name")
    if document.get("scope") not in ("single", "network"):
        raise StoreError("scope must be 'single' or 'network'")
    training = document.get("training", {})
    if not isinstance(training, dict):
        raise StoreError("training must be an object")
    model = document.get("model")
    if model is not None and (not isinstance(model, dict) or not MODEL_ID.match(str(model.get("id", "")))):
        raise StoreError("model must name a model of the store by its id")
    entries = document.get("nodes", [])
    if not isinstance(entries, list) or not all(isinstance(entry, dict) and isinstance(entry.get("board"), str) for entry in entries):
        raise StoreError("nodes must be a list of {\"board\": <name in the lab file>, \"first\": n, \"last\": n}")
    for entry in entries:
        for key in ("first", "last"):
            if key in entry and (isinstance(entry[key], bool) or not isinstance(entry[key], int)):
                raise StoreError(f"nodes: {key} must be a layer index")
    clean = {
        "format": FORMAT,
        "version": VERSION,
        "name": name.strip(),
        "notes": str(document.get("notes", "")),
        "scope": document["scope"],
        "model": model,
        "training": {
            "mode": str(training.get("mode", "inference")),
            "frozen_prefix": int(training.get("frozen_prefix", 0) or 0),
            "optimizer": str(training.get("optimizer", "sgd")),
            "bptt_window": int(training.get("bptt_window", 0) or 0),
        },
        "lab": str(document.get("lab", "")),
        "nodes": [{key: entry[key] for key in ("board", "kind", "first", "last") if key in entry} for entry in entries],
    }
    return clean


class Store:
    def __init__(self, data: str) -> None:
        self.data = os.path.abspath(data)
        self.tests = os.path.join(self.data, "tests")
        self.models = os.path.join(self.data, "models")
        self.trash = os.path.join(self.data, "trash")
        for folder in (self.tests, self.models, self.trash):
            os.makedirs(folder, exist_ok=True)

    # --- Tests -----------------------------------------------------------------------------

    def _test_path(self, file: str) -> str:
        if not NAME.match(file):
            raise StoreError(f"not a file name of a test: {file!r}")
        return os.path.join(self.tests, file)

    def list_tests(self) -> list[dict]:
        out = []
        for file in sorted(os.listdir(self.tests)):
            if not NAME.match(file):
                continue
            try:
                with open(os.path.join(self.tests, file), encoding="utf-8") as handle:
                    document = json.load(handle)
                out.append({"file": file, "name": document.get("name", file), "scope": document.get("scope"), "saved": document.get("saved"),
                            "nodes": [entry.get("board") for entry in document.get("nodes", [])],
                            "model": (document.get("model") or {}).get("name"), "mode": (document.get("training") or {}).get("mode")})
            except (OSError, ValueError) as error:
                out.append({"file": file, "name": file, "error": str(error)})
        out.sort(key=lambda item: item.get("saved") or "", reverse=True)
        return out

    def load_test(self, file: str) -> dict:
        path = self._test_path(file)
        if not os.path.exists(path):
            raise StoreError(f"there is no saved test {file}")
        with open(path, encoding="utf-8") as handle:
            document = json.load(handle)
        document = validate_test(document) | {"saved": document.get("saved")}
        return document

    def save_test(self, document: Any, file: str | None = None, overwrite: bool = True) -> dict:
        """Saves a test; without ``file`` under a file name made from its name. Returns {file, saved}."""
        clean = validate_test(document)
        file = file or f"{slug(clean['name'])}.json"
        path = self._test_path(file)
        if not overwrite and os.path.exists(path):
            raise StoreError(f"a test named {file} exists already")
        clean["saved"] = now_iso()
        write_atomically(path, (json.dumps(clean, indent=2) + "\n").encode("utf-8"))
        return {"file": file, "saved": clean["saved"]}

    def delete_test(self, file: str) -> str:
        """Moves a saved test into the trash folder; returns where it went."""
        path = self._test_path(file)
        if not os.path.exists(path):
            raise StoreError(f"there is no saved test {file}")
        target = os.path.join(self.trash, f"{file[:-5]}.{time.strftime('%Y%m%d-%H%M%S')}.json")
        shutil.move(path, target)
        return target

    # --- Models ----------------------------------------------------------------------------

    @staticmethod
    def model_id(model: bytes, trainable: bytes) -> str:
        return f"{zlib.crc32(model):08x}-{zlib.crc32(trainable):08x}"

    def model_dir(self, model_id: str) -> str:
        if not MODEL_ID.match(model_id):
            raise StoreError(f"not a model id: {model_id!r}")
        return os.path.join(self.models, model_id)

    def model_files(self, model_id: str) -> tuple[str, str]:
        folder = self.model_dir(model_id)
        model, trainable = os.path.join(folder, "model.hex"), os.path.join(folder, "model_trainable.hex")
        if not (os.path.exists(model) and os.path.exists(trainable)):
            raise StoreError(f"the model {model_id} is not in the store (give it to the page again)")
        return model, trainable

    def add_model(self, name: str, model: bytes, trainable: bytes, describe) -> dict:
        """Stores a model (if new) and its description; ``describe(model_path, trainable_path)`` is edgeist-plan-model describe."""
        if not model or len(model) + len(trainable) > MAX_MODEL_BYTES:
            raise StoreError(f"a model and its trainable image together must have 1 to {MAX_MODEL_BYTES} bytes")
        model_id = self.model_id(model, trainable)
        folder = self.model_dir(model_id)
        meta_path = os.path.join(folder, "meta.json")
        if os.path.exists(meta_path):
            return self.model_meta(model_id)
        staging = f"{folder}.new{os.getpid()}"
        os.makedirs(staging, exist_ok=True)
        try:
            write_atomically(os.path.join(staging, "model.hex"), model)
            write_atomically(os.path.join(staging, "model_trainable.hex"), trainable)
            description = describe(os.path.join(staging, "model.hex"), os.path.join(staging, "model_trainable.hex"))
            meta = {"id": model_id, "name": name.strip() or model_id, "added": now_iso(), "model_bytes": len(model), "trainable_bytes": len(trainable),
                    "description": description}
            write_atomically(os.path.join(staging, "meta.json"), (json.dumps(meta, indent=1) + "\n").encode("utf-8"))
            if os.path.exists(folder):
                shutil.rmtree(folder)
            os.replace(staging, folder)
        finally:
            if os.path.exists(staging):
                shutil.rmtree(staging)
        return meta

    def model_meta(self, model_id: str) -> dict:
        path = os.path.join(self.model_dir(model_id), "meta.json")
        try:
            with open(path, encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, ValueError) as error:
            raise StoreError(f"the model {model_id} is not in the store") from error

    def list_models(self) -> list[dict]:
        out = []
        for model_id in sorted(os.listdir(self.models)):
            if not MODEL_ID.match(model_id):
                continue
            try:
                meta = self.model_meta(model_id)
            except StoreError:
                continue
            description = meta.get("description", {})
            out.append({"id": model_id, "name": meta.get("name"), "added": meta.get("added"), "model_bytes": meta.get("model_bytes"),
                        "trainable_bytes": meta.get("trainable_bytes"), "layers": len(description.get("layers", []))})
        out.sort(key=lambda item: item.get("added") or "", reverse=True)
        return out
