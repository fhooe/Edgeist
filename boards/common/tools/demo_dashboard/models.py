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

A definition, for a window of ``steps`` samples of ``channels`` channels and ``classes`` classes,
is a list of layers, each with its own settings::

    {"kind": "layers", "seed": 1, "layers": [
        {"type": "Linear", "units": 16},
        {"type": "ReLU"},
        {"type": "Linear", "units": 3},
        {"type": "Softmax"}]}

    Linear             units                          a vector in, `units` values out
    ReLU, ReLU6, Sigmoid, Tanh, HardSigmoid, HardSwish
    Conv2d             filters, kernel_time,          over the window as an image (planes, time, channels):
                       kernel_channels (0: all),      `filters` kernels of kernel_time samples x kernel_channels
                       stride                         channels, moved by `stride` samples
    AdaptiveAvgPool2d                                 the mean of every plane (over time)
    Flatten                                           what comes in as a vector
    Dropout            rate
    GRU, LSTM          units, sequences               over the samples of the window; its last state, or with
                                                      "sequences" the state after every sample (for a recurrent
                                                      layer behind it)
    Softmax                                           the last layer: the probabilities of the classes

(The runtime also has MaxPool2d, BatchNorm, Add and Mul. They are not offered here: the model format
stores one kernel size for a pooling layer, so it cannot pool over time alone; a BatchNorm layer
needs the statistics of a training; Add and Mul join two branches, and this is a chain.)

The first layer decides how the model reads the window: a Conv2d or pooling layer as an image
(1, steps, channels), a GRU or LSTM as a sequence (steps, channels), anything else as a vector
(the statistics: 2 x channels values; the samples: steps x channels values). The last layer is
Softmax, and the layer in front of it gives as many values as the profile has classes.

Four short forms are kept from the first version of this module; ``layers_of()`` gives their layers::

    {"kind": "mlp", "hidden": [16], "seed": 1}
        Linear and ReLU layers, then Linear and Softmax.
    {"kind": "conv", "filters": 8, "kernel": 5, "stride": 2, "seed": 1}
        Conv2d across all channels, ReLU, the mean over time, Flatten, Linear, Softmax.
    {"kind": "gru", "hidden_size": 12, "seed": 1}     and "lstm"
        One recurrent layer, Linear on its last state, Softmax.

The files are written by the exporter's graph builder (nmcm_common, doc/exporter.md) with NumPy;
PyTorch is not needed. The weights are random, drawn like PyTorch's defaults (uniform in
+-1/sqrt(fan in), a recurrent layer in +-1/sqrt(hidden size)) from numpy's generator with the
seed, layer by layer, so the same definition gives the same files. Nothing is trained here: the
boards do that.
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
KINDS = ("layers", "mlp", "conv", "gru", "lstm")
ACTIVATIONS = ("ReLU", "ReLU6", "Sigmoid", "Tanh", "HardSigmoid", "HardSwish")
IMAGE_TYPES = ("Conv2d", "AdaptiveAvgPool2d")
RECURRENT_TYPES = ("GRU", "LSTM")
LAYER_TYPES = ("Linear", *ACTIVATIONS, "Conv2d", "AdaptiveAvgPool2d", "Flatten", "Dropout", *RECURRENT_TYPES, "Softmax")
MAX_LAYERS = 32
#: The largest model this module makes: float32 values of all its layers (16 MiB of weights).
MAX_PARAMETERS = 4 * 1024 * 1024

#: How each family of models was taught best in tests/test_sensor_teaching.cpp's simulated sessions
#: (README.md has the numbers): what the page proposes when a model of another family is made.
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


def normal_layer(entry: Any, index: int) -> dict:
    """One layer of a definition with every setting of its type, nothing else."""
    if not isinstance(entry, dict) or entry.get("type") not in LAYER_TYPES:
        raise ProfileError(f"layer {index}: \"type\" is one of {', '.join(LAYER_TYPES)}")
    kind = entry["type"]
    what = f"layer {index} ({kind})"
    if kind == "Linear":
        return {"type": kind, "units": _whole(entry.get("units", 16), f"{what}: units", 1, 4096)}
    if kind == "Conv2d":
        return {"type": kind, "filters": _whole(entry.get("filters", 8), f"{what}: filters", 1, 256),
                "kernel_time": _whole(entry.get("kernel_time", 5), f"{what}: kernel_time (samples)", 1, 256),
                "kernel_channels": _whole(entry.get("kernel_channels", 0), f"{what}: kernel_channels (0: all)", 0, 64),
                "stride": _whole(entry.get("stride", 1), f"{what}: stride", 1, 64)}
    if kind == "Dropout":
        rate = entry.get("rate", 0.2)
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0.0 <= rate <= 0.9:
            raise ProfileError(f"{what}: rate is a number from 0 to 0.9")
        return {"type": kind, "rate": float(rate)}
    if kind in RECURRENT_TYPES:
        return {"type": kind, "units": _whole(entry.get("units", 12), f"{what}: units", 1, 512), "sequences": bool(entry.get("sequences", False))}
    return {"type": kind}


def normal_definition(definition: Any) -> dict:
    """The definition with every field of its kind, nothing else. ProfileError says what is wrong."""
    if not isinstance(definition, dict) or definition.get("kind") not in KINDS:
        raise ProfileError(f"a model definition needs \"kind\": one of {', '.join(KINDS)}")
    kind = definition["kind"]
    seed = _whole(definition.get("seed", 1), "seed", 0, 2**31 - 1)
    if kind == "layers":
        layers = definition.get("layers")
        if not isinstance(layers, list) or not 1 <= len(layers) <= MAX_LAYERS:
            raise ProfileError(f"'layers' lists 1 to {MAX_LAYERS} layers")
        return {"kind": kind, "layers": [normal_layer(entry, index) for index, entry in enumerate(layers)], "seed": seed}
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


def layers_of(definition: dict, classes: int) -> list[dict]:
    """The layers of a definition (normal_definition()): its own, or those its short form stands for."""
    kind = definition["kind"]
    if kind == "layers":
        return [dict(layer) for layer in definition["layers"]]
    if kind == "mlp":
        layers: list[dict] = []
        for width in definition["hidden"]:
            layers += [{"type": "Linear", "units": width}, {"type": "ReLU"}]
    elif kind == "conv":
        layers = [{"type": "Conv2d", "filters": definition["filters"], "kernel_time": definition["kernel"], "kernel_channels": 0,
                   "stride": definition["stride"]}, {"type": "ReLU"}, {"type": "AdaptiveAvgPool2d"}, {"type": "Flatten"}]
    else:
        layers = [{"type": kind.upper(), "units": definition["hidden_size"], "sequences": False}]
    return [*layers, {"type": "Linear", "units": classes}, {"type": "Softmax"}]


def family_of(layers: list[dict]) -> str:
    """What a model is taught like: "lstm", "gru", "conv" or "mlp", by the layers it has."""
    types = {layer["type"] for layer in layers}
    return "lstm" if "LSTM" in types else "gru" if "GRU" in types else "conv" if "Conv2d" in types else "mlp"


def input_shape(layers: list[dict], input_kind: str, steps: int, channels: int) -> tuple[int, ...]:
    """How the model reads a window: its first layer that reads a particular shape decides."""
    if input_kind == "statistics":
        return (2 * channels,)
    for layer in layers:
        if layer["type"] in IMAGE_TYPES:
            return (1, steps, channels)
        if layer["type"] in RECURRENT_TYPES:
            return (steps, channels)
        if layer["type"] in ("Linear", "Flatten", "Softmax"):
            break
    return (steps * channels,)


def _exporter():
    sys.path.insert(0, os.path.join(ROOT, "nmcm", "common"))
    try:
        import numpy as np
        from nmcm_common import export, ir
    except ImportError as error:
        raise ProfileError(f"defining a model needs NumPy and the exporter of this repository (nmcm/common): {error}") from error
    finally:
        sys.path.pop(0)
    return np, export, ir


def _shape_text(shape: tuple[int, ...]) -> str:
    return " x ".join(str(size) for size in shape)


def make_graph(layers: list[dict], input_kind: str, steps: int, channels: int, classes: int, weights: Callable | None = None) -> dict:
    """Puts the layers into a graph of the exporter, one after the other, and says what each of them gives.

    Returns {"graph", "input", "layers": [{"type", "output", "parameters", "text"}], "errors": [{"layer", "message"}]}.
    The rows end at the first layer that does not fit what comes in: the layers behind it have no input. ``weights(shape,
    fan)`` gives the values of a parameter (the default: zeros, for looking at the shapes only)."""
    np, _export, ir = _exporter()
    if weights is None:
        def weights(shape, _fan):
            return np.zeros(shape, dtype=np.float32)
    shape = input_shape(layers, input_kind, steps, channels)
    graph = ir.Graph(shape)
    rows: list[dict] = []
    errors: list[dict] = []
    total = 0

    def parameters(count: int) -> int:
        if total + count > MAX_PARAMETERS:
            raise ProfileError(f"the model would have more than {MAX_PARAMETERS:,} parameters: too large to define here")
        return count

    index = ir.MODEL_INPUT
    for position, layer in enumerate(layers):
        kind = layer["type"]
        came = graph.shape_of(index)
        count = 0
        try:
            if kind in IMAGE_TYPES + RECURRENT_TYPES and input_kind == "statistics":
                raise ProfileError("reads the samples of a window in their order: set the model input to \"samples\"")
            if kind == "Linear":
                if len(came) != 1:
                    raise ProfileError(f"reads a vector, the layer in front of it gives {_shape_text(came)}: put a Flatten layer in front of it")
                count = parameters(layer["units"] * came[0] + layer["units"])
                index = graph.linear(index, weights((layer["units"], came[0]), came[0]), weights((layer["units"],), came[0]))
                text = f"Linear({came[0]}, {layer['units']})"
            elif kind in ACTIVATIONS:
                index = graph.activation(kind, index)
                text = kind
            elif kind == "Conv2d":
                if len(came) != 3:
                    raise ProfileError(f"reads the window as an image (planes x samples x channels), the layer in front of it gives {_shape_text(came)}")
                planes, height, width = came
                across = layer["kernel_channels"] or width
                if layer["kernel_time"] > height or across > width:
                    raise ProfileError(f"has a kernel of {layer['kernel_time']} samples x {across} channels, larger than what comes in "
                                       f"({height} samples x {width} channels)")
                fan = planes * layer["kernel_time"] * across
                count = parameters(layer["filters"] * fan + layer["filters"])
                index = graph.conv2d(index, weights((layer["filters"], planes, layer["kernel_time"], across), fan), weights((layer["filters"],), fan),
                                     stride=(layer["stride"], 1))
                text = f"Conv2d({planes}, {layer['filters']}, kernel {layer['kernel_time']} x {across}, stride {layer['stride']})"
            elif kind == "AdaptiveAvgPool2d":
                if len(came) != 3:
                    raise ProfileError(f"reads an image (planes x samples x channels), the layer in front of it gives {_shape_text(came)}")
                index = graph.adaptive_avg_pool2d(index, 1)
                text = "mean over time"
            elif kind == "Flatten":
                index = graph.flatten(index)
                text = "Flatten"
            elif kind == "Dropout":
                index = graph.dropout(index, layer["rate"])
                text = f"Dropout({layer['rate']:g})"
            elif kind in RECURRENT_TYPES:
                if len(came) != 2:
                    raise ProfileError(f"reads a sequence (samples x values), the layer in front of it gives {_shape_text(came)}"
                                       + (": let the recurrent layer in front of it give its state after every sample (sequences)"
                                          if position > 0 and layers[position - 1]["type"] in RECURRENT_TYPES else ""))
                gates = ir.RECURRENT_GATES[kind]
                hidden, features = layer["units"], came[1]
                count = parameters(gates * hidden * (features + hidden + 2))
                index = graph.recurrent(kind, index, [weights((gates * hidden, features), hidden), weights((gates * hidden, hidden), hidden),
                                                      weights((gates * hidden,), hidden), weights((gates * hidden,), hidden)], hidden,
                                        return_sequences=layer["sequences"])
                text = f"{kind}({features}, {hidden})" + (" over" if not layer["sequences"] else ", every state, over") + f" {came[0]} steps"
            else:
                if len(came) != 1:
                    raise ProfileError(f"reads a vector, the layer in front of it gives {_shape_text(came)}")
                if position + 1 != len(layers):
                    raise ProfileError("is the last layer of a model: it gives the probabilities of the classes")
                index = graph.softmax(index)
                text = "Softmax"
        except ProfileError as error:
            errors.append({"layer": position, "message": f"{kind} {error}" if not str(error).startswith("the model") else str(error)})
            break
        except (ir.GraphError, ir.UnsupportedError) as error:
            # "layer 2 (Linear): ...": the page names the layer itself.
            errors.append({"layer": position, "message": f"{kind}: " + str(error).split(": ", 1)[-1]})
            break
        total += count
        rows.append({"type": kind, "output": list(graph.shape_of(index)), "parameters": count, "text": text})

    if not errors:
        last = len(layers) - 1
        if layers[last]["type"] != "Softmax":
            errors.append({"layer": last, "message": "The last layer must be Softmax: the boards train with the cross entropy of the classes' probabilities."})
        else:
            outputs = rows[last]["output"]
            if outputs != [classes]:
                errors.append({"layer": max(0, last - 1), "message": f"The model ends in {_shape_text(tuple(outputs))} value(s), the profile has {classes} "
                               f"classes: the layer in front of Softmax must give {classes}."})
    return {"graph": graph, "input": list(shape), "layers": rows, "errors": errors, "parameters": total}


def describe_layers(rows: list[dict]) -> str:
    """One line that names the layers, as the page and the READMEs show a model."""
    return ", ".join(row["text"] for row in rows)


def describe_definition(definition: dict, input_kind: str, steps: int, channels: int, classes: int) -> str:
    """One line that names the layers of a definition for this input."""
    kind = definition["kind"]
    if kind == "conv":  # the short forms keep the names their models were stored under
        return (f"Conv2d(1, {definition['filters']}, kernel {definition['kernel']} x {channels}, stride {definition['stride']}), ReLU, "
                f"mean over time, Linear({definition['filters']}, {classes}), Softmax")
    if kind in ("gru", "lstm"):
        return f"{kind.upper()}({channels}, {definition['hidden_size']}) over {steps} steps, Linear({definition['hidden_size']}, {classes}), Softmax"
    return describe_layers(make_graph(layers_of(definition, classes), input_kind, steps, channels, classes)["layers"])


def preview(definition: Any, input_kind: str, steps: int, channels: int, classes: int) -> dict:
    """What a definition would give for this input, without writing a model: every layer with its output and its
    parameters, and what does not fit."""
    definition = normal_definition(definition)
    layers = layers_of(definition, classes)
    made = make_graph(layers, input_kind, steps, channels, classes)
    family = family_of(layers)
    return {"definition": definition, "input": made["input"], "inputs": int(_product(made["input"])), "layers": made["layers"], "errors": made["errors"],
            "parameters": made["parameters"], "bytes": 4 * made["parameters"], "name": describe_layers(made["layers"]), "family": f"{family}/{input_kind}",
            "types": list(LAYER_TYPES)}


def _product(values) -> int:
    result = 1
    for value in values:
        result *= int(value)
    return result


def build(definition: dict, input_kind: str, steps: int, channels: int, classes: int, out_dir: str) -> None:
    """Writes model.hex and model_trainable.hex of a definition into `out_dir`. ProfileError when the definition
    does not fit the input (a convolution or a recurrent layer on the statistics, a kernel longer than the window)."""
    definition = normal_definition(definition)
    if channels < 1 or classes < 2 or steps < 2:
        raise ProfileError("a model needs at least one channel, a window of two samples and two classes")
    np, export, _ir = _exporter()
    rng = np.random.default_rng(definition["seed"])

    def uniform(shape, fan):
        bound = 1.0 / float(np.sqrt(fan))
        return rng.uniform(-bound, bound, shape).astype(np.float32)

    layers = layers_of(definition, classes)
    made = make_graph(layers, input_kind, steps, channels, classes, uniform)
    if made["errors"]:
        error = made["errors"][0]
        raise ProfileError(f"layer {error['layer']}: {error['message']}")
    try:
        export.write_outputs(export.export_graph(made["graph"], export.ExportOptions()), out_dir, header_out_dir=None)
    except Exception as error:  # noqa: BLE001  (the exporter's own errors: a graph it cannot write)
        raise ProfileError(f"the exporter did not write this model: {error}") from error


def editable_layers(meta: dict) -> list[dict] | None:
    """The layers of a stored model as a definition lists them, for changing them: those of its definition, or
    what its description tells (Linear layers, activations, Flatten and Softmax). None when a layer's settings
    cannot be read back from the description (a convolution's kernel, a recurrent layer)."""
    description = meta.get("description") or {}
    if meta.get("definition"):
        try:
            return layers_of(normal_definition(meta["definition"]), int(description.get("outputs") or 2))
        except ProfileError:
            return None
    layers = []
    for layer in description.get("layers") or []:
        kind = layer.get("kind")
        if kind == "Linear":
            layers.append({"type": "Linear", "units": int(layer["output"][-1])})
        elif kind in ACTIVATIONS or kind in ("Flatten", "Softmax"):
            layers.append({"type": kind})
        else:
            return None
    return layers or None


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
        family = family_of(layers_of(definition, classes))
        origin = {"kind": "defined", "input": input_kind, "steps": steps, "channels": channels, "classes": classes, "layers": layers,
                  "family": f"{family}/{input_kind}"}
        meta = self.add(name or layers, model, trainable, origin, definition)
        suggested = dict(SUGGESTED_TRAINING.get((family, input_kind), {}))
        if suggested.get("bptt_window", 0) is None:
            suggested["bptt_window"] = steps
        return {"model": meta, "suggested_training": suggested, "family": f"{family}/{input_kind}"}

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
