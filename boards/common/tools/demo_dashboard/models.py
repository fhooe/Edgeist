"""The models of the demo dashboard: defining one, loading one, keeping the trained ones.

    <data>/models/<id>/model.hex             the model image
    <data>/models/<id>/model_trainable.hex   its trainable image: the weights and biases
    <data>/models/<id>/meta.json             its name, where it came from, what edgeist-plan-model reads in it

A model's id is the CRC-32 of the model image and of the trainable image (``1a2b3c4d-5e6f7a8b``),
as in the control dashboard: the same files are one model, and the same model with other weights
(after a training on the boards) is another one whose id differs in its second half.

A model comes into the store in four ways (``origin`` in its meta.json):

* ``defined``: made here from a definition and the input a profile gives it (``define()``);
* ``uploaded``: its two files given to the page;
* ``repository``: its two files in a directory of the repository (the models of examples/);
* ``collected``: the weights read from the nodes of a profile after a training, with the model
  image they belong to (session.collect_weights()).

A definition, for a window of ``steps`` samples of ``channels`` channels and ``classes`` classes::

    {"kind": "mlp", "hidden": [16], "seed": 1}
        Linear and ReLU layers, then Linear and Softmax. Takes the statistics of a window
        (2 x channels inputs) or its samples (steps x channels inputs).
    {"kind": "conv", "filters": 8, "kernel": 5, "stride": 2, "seed": 1}
        A convolution over time across all channels (filters x 1 x kernel x channels), ReLU, the
        mean over time, Linear, Softmax. Takes the samples.
    {"kind": "gru", "hidden_size": 12, "seed": 1}     and "lstm"
        One recurrent layer over the steps of the window, Linear on its last state, Softmax.
        Takes the samples; training needs a BPTT window.

The files are written by the exporter's graph builder (nmcm_common, doc/exporter.md) with NumPy;
PyTorch is not needed. The weights are random, drawn like PyTorch's defaults (uniform in
+-1/sqrt(fan in), a recurrent layer in +-1/sqrt(hidden size)) from numpy's generator with the
seed, so the same definition gives the same files.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import zlib
from typing import Any, Callable

import profiles
from profiles import ROOT, ProfileError, now_iso, write_atomically

MAX_MODEL_BYTES = 64 * 1024 * 1024
KINDS = ("mlp", "conv", "gru", "lstm")

#: How each kind of model was taught best in tests/test_sensor_teaching.cpp's simulated sessions
#: (README.md has the numbers): what the page proposes when a model of the kind is defined.
SUGGESTED_TRAINING = {
    ("mlp", "statistics"): {"optimizer": "sgd", "learning_rate": 0.2, "clip_norm": 0.0, "bptt_window": 0},
    ("mlp", "samples"): {"optimizer": "sgd", "learning_rate": 0.05, "clip_norm": 0.0, "bptt_window": 0},
    ("conv", "samples"): {"optimizer": "sgd", "learning_rate": 0.2, "clip_norm": 1.0, "bptt_window": 0},
    ("gru", "samples"): {"optimizer": "adam", "learning_rate": 0.05, "clip_norm": 1.0, "bptt_window": None},  # None: the window
    ("lstm", "samples"): {"optimizer": "sgd", "learning_rate": 0.5, "clip_norm": 1.0, "bptt_window": None},
}


def model_id(model: bytes, trainable: bytes) -> str:
    return f"{zlib.crc32(model) & 0xFFFFFFFF:08x}-{zlib.crc32(trainable) & 0xFFFFFFFF:08x}"


def _whole(value: Any, what: str, lowest: int, highest: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or int(value) != value or not lowest <= value <= highest:
        raise ProfileError(f"{what}: expected a whole number from {lowest} to {highest}")
    return int(value)


def normal_definition(definition: Any) -> dict:
    """The definition with every field of its kind, nothing else. ProfileError says what is wrong."""
    if not isinstance(definition, dict) or definition.get("kind") not in KINDS:
        raise ProfileError(f"a model definition needs \"kind\": one of {', '.join(KINDS)}")
    kind = definition["kind"]
    seed = _whole(definition.get("seed", 1), "seed", 0, 2**31 - 1)
    if kind == "mlp":
        hidden = definition.get("hidden", [16])
        if not isinstance(hidden, list) or len(hidden) > 8:
            raise ProfileError("mlp: 'hidden' lists the widths of up to 8 hidden layers (it may be empty)")
        return {"kind": kind, "hidden": [_whole(width, "mlp: a hidden width", 1, 4096) for width in hidden], "seed": seed}
    if kind == "conv":
        return {"kind": kind, "filters": _whole(definition.get("filters", 8), "conv: filters", 1, 256),
                "kernel": _whole(definition.get("kernel", 5), "conv: kernel (samples)", 1, 256),
                "stride": _whole(definition.get("stride", 2), "conv: stride", 1, 64), "seed": seed}
    return {"kind": kind, "hidden_size": _whole(definition.get("hidden_size", 12), f"{kind}: hidden_size", 1, 512), "seed": seed}


def describe_definition(definition: dict, input_kind: str, steps: int, channels: int, classes: int) -> str:
    """One line that names the layers, as the page and the READMEs show a model."""
    kind = definition["kind"]
    if kind == "mlp":
        widths = [2 * channels if input_kind == "statistics" else steps * channels, *definition["hidden"], classes]
        layers = []
        for index in range(len(widths) - 1):
            layers.append(f"Linear({widths[index]}, {widths[index + 1]})")
            if index + 2 < len(widths):
                layers.append("ReLU")
        return ", ".join(layers + ["Softmax"])
    if kind == "conv":
        return (f"Conv2d(1, {definition['filters']}, kernel {definition['kernel']} x {channels}, stride {definition['stride']}), ReLU, "
                f"mean over time, Linear({definition['filters']}, {classes}), Softmax")
    return f"{kind.upper()}({channels}, {definition['hidden_size']}) over {steps} steps, Linear({definition['hidden_size']}, {classes}), Softmax"


def build(definition: dict, input_kind: str, steps: int, channels: int, classes: int, out_dir: str) -> None:
    """Writes model.hex and model_trainable.hex of a definition into `out_dir`. ProfileError when the definition
    does not fit the input (a convolution or a recurrent layer on the statistics, a kernel longer than the window)."""
    definition = normal_definition(definition)
    if channels < 1 or classes < 2 or steps < 2:
        raise ProfileError("a model needs at least one channel, a window of two samples and two classes")
    kind = definition["kind"]
    if kind != "mlp" and input_kind != "samples":
        raise ProfileError(f"a {kind} model reads the samples of a window in their order: set the model input to 'samples'")
    if kind == "conv" and definition["kernel"] > steps:
        raise ProfileError(f"conv: a kernel of {definition['kernel']} samples is longer than the window of {steps}")

    sys.path.insert(0, os.path.join(ROOT, "nmcm", "common"))
    try:
        import numpy as np
        from nmcm_common.export import ExportOptions, export_graph, write_outputs
        from nmcm_common.ir import MODEL_INPUT, Graph
    except ImportError as error:
        raise ProfileError(f"defining a model needs NumPy and the exporter of this repository (nmcm/common): {error}") from error
    finally:
        sys.path.pop(0)

    rng = np.random.default_rng(definition["seed"])

    def uniform(shape, fan):
        bound = 1.0 / float(np.sqrt(fan))
        return rng.uniform(-bound, bound, shape).astype(np.float32)

    if kind == "mlp":
        width = 2 * channels if input_kind == "statistics" else steps * channels
        graph = Graph((width,))
        index = MODEL_INPUT
        for hidden in definition["hidden"]:
            index = graph.linear(index, uniform((hidden, width), width), uniform((hidden,), width))
            index = graph.activation("ReLU", index)
            width = hidden
        index = graph.linear(index, uniform((classes, width), width), uniform((classes,), width))
    elif kind == "conv":
        filters, kernel = definition["filters"], definition["kernel"]
        # The window as the firmware lays it out: the samples one after the other, the channels of a
        # sample side by side. As an image of one plane: height = time, width = channels.
        graph = Graph((1, steps, channels))
        fan = kernel * channels
        index = graph.conv2d(MODEL_INPUT, uniform((filters, 1, kernel, channels), fan), uniform((filters,), fan), stride=(definition["stride"], 1))
        index = graph.activation("ReLU", index)
        index = graph.flatten(graph.adaptive_avg_pool2d(index, 1))
        index = graph.linear(index, uniform((classes, filters), filters), uniform((classes,), filters))
    else:
        hidden = definition["hidden_size"]
        gates = 3 if kind == "gru" else 4
        graph = Graph((steps, channels))
        weights = [uniform((gates * hidden, channels), hidden), uniform((gates * hidden, hidden), hidden), uniform((gates * hidden,), hidden),
                   uniform((gates * hidden,), hidden)]
        index = graph.recurrent(kind.upper(), MODEL_INPUT, weights, hidden)
        index = graph.linear(index, uniform((classes, hidden), hidden), uniform((classes,), hidden))
    graph.softmax(index)
    try:
        write_outputs(export_graph(graph, ExportOptions()), out_dir, header_out_dir=None)
    except Exception as error:  # noqa: BLE001  (the exporter's own errors: a graph it cannot write)
        raise ProfileError(f"the exporter did not write this model: {error}") from error


class Models:
    """The model store. `describe(model_path, trainable_path)` is edgeist-plan-model's description of two files."""

    def __init__(self, data: str, describe: Callable[[str, str], dict]) -> None:
        self.directory = os.path.join(os.path.abspath(data), "models")
        self.describe = describe
        os.makedirs(self.directory, exist_ok=True)

    def model_dir(self, identifier: str) -> str:
        if not isinstance(identifier, str) or not profiles.MODEL_ID.match(identifier):
            raise ProfileError(f"'{identifier}' is not a model id")
        return os.path.join(self.directory, identifier)

    def files(self, identifier: str) -> tuple[str, str]:
        directory = self.model_dir(identifier)
        paths = os.path.join(directory, "model.hex"), os.path.join(directory, "model_trainable.hex")
        if not all(os.path.exists(path) for path in paths):
            raise ProfileError(f"the model {identifier} is not in the store of this dashboard: give it to the page again")
        return paths

    def meta(self, identifier: str) -> dict:
        self.files(identifier)
        with open(os.path.join(self.model_dir(identifier), "meta.json"), encoding="utf-8") as handle:
            return json.load(handle)

    def list(self) -> list[dict]:
        found = []
        for identifier in sorted(os.listdir(self.directory)):
            try:
                found.append(self.meta(identifier))
            except (ProfileError, OSError, ValueError):
                continue
        return sorted(found, key=lambda meta: meta.get("added", ""), reverse=True)

    def add(self, name: str, model: bytes, trainable: bytes, origin: dict, definition: dict | None = None, parent: str | None = None) -> dict:
        """Stores two files as a model (or finds them stored already) and returns its meta.json."""
        if not model or not trainable or len(model) + len(trainable) > MAX_MODEL_BYTES:
            raise ProfileError("a model is two files, the model image and the trainable image, of up to 64 MiB together")
        identifier = model_id(model, trainable)
        directory = self.model_dir(identifier)
        meta_path = os.path.join(directory, "meta.json")
        if os.path.exists(meta_path):
            return self.meta(identifier)
        staging = tempfile.mkdtemp(dir=self.directory, prefix=".new-")
        try:
            with open(os.path.join(staging, "model.hex"), "wb") as handle:
                handle.write(model)
            with open(os.path.join(staging, "model_trainable.hex"), "wb") as handle:
                handle.write(trainable)
            try:
                description = self.describe(os.path.join(staging, "model.hex"), os.path.join(staging, "model_trainable.hex"))
            except Exception as error:  # noqa: BLE001  (the planner's error: not a model the runtime reads)
                raise ProfileError(f"these two files are not a model the runtime reads: {error}") from error
            meta = {"id": identifier, "name": (name or identifier).strip()[:120], "added": now_iso(), "origin": origin, "description": description}
            if definition is not None:
                meta["definition"] = definition
            if parent:
                meta["parent"] = parent
            write_atomically(os.path.join(staging, "meta.json"), (json.dumps(meta, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
            if os.path.isdir(directory):
                shutil.rmtree(directory)
            os.replace(staging, directory)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
        return meta

    def define(self, definition: Any, input_kind: str, steps: int, channels: int, classes: int, name: str = "") -> dict:
        """Makes the model of a definition for this input and stores it."""
        definition = normal_definition(definition)
        work = tempfile.mkdtemp(dir=self.directory, prefix=".define-")
        try:
            build(definition, input_kind, steps, channels, classes, work)
            with open(os.path.join(work, "model.hex"), "rb") as handle:
                model = handle.read()
            with open(os.path.join(work, "model_trainable.hex"), "rb") as handle:
                trainable = handle.read()
        finally:
            shutil.rmtree(work, ignore_errors=True)
        layers = describe_definition(definition, input_kind, steps, channels, classes)
        origin = {"kind": "defined", "input": input_kind, "steps": steps, "channels": channels, "classes": classes, "layers": layers}
        meta = self.add(name or layers, model, trainable, origin, definition)
        suggested = dict(SUGGESTED_TRAINING.get((definition["kind"], input_kind), {}))
        if suggested.get("bptt_window", 0) is None:
            suggested["bptt_window"] = steps
        return {"model": meta, "suggested_training": suggested}

    def import_directory(self, relative: str) -> dict:
        """A model of the repository: a directory with model.hex and model_trainable.hex."""
        directory = os.path.normpath(os.path.join(ROOT, relative))
        if os.path.isabs(relative) or not directory.startswith(ROOT + os.sep):
            raise ProfileError("a model path is a directory inside the repository")
        try:
            with open(os.path.join(directory, "model.hex"), "rb") as handle:
                model = handle.read()
            with open(os.path.join(directory, "model_trainable.hex"), "rb") as handle:
                trainable = handle.read()
        except OSError as error:
            raise ProfileError(f"{relative}: no model.hex and model_trainable.hex there ({error.strerror})") from error
        return self.add(relative, model, trainable, {"kind": "repository", "path": relative})

    def resolve(self, model: dict) -> dict | None:
        """The meta.json of the model a profile names: by its id, else by its path (a shipped profile). None: it names none."""
        if model.get("id"):
            try:
                return self.meta(model["id"])
            except ProfileError:
                if not model.get("path"):
                    raise
        if model.get("path"):
            return self.import_directory(model["path"])
        return None


def layer_blocks(description: dict) -> list[dict]:
    """The blocks of the trainable image, as edgeist-plan-model lists them: [{layer, offset, bytes}]."""
    return list(description.get("blocks") or [])


def blocks_of_layers(description: dict, first: int, last: int) -> list[dict]:
    """The blocks a node with the layers [first, last) trains."""
    return [block for block in layer_blocks(description) if first <= block["layer"] < last]
