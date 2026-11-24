"""Export of a *case*: everything the PC training and the device need, in one directory.

==========================  ====================================================================
``model.hex``               model image (NMCF layout 3) for the device; it holds the parameters
                            that the recipe does not train (the feature extractor of a
                            MobileNet, the recurrent layer in head training), which the runtime
                            reads in place from flash
``model_trainable.hex``     trainable image: the parameters the recipe trains, with the values
                            training starts from; the device copies it to SRAM
``model.json``              the exporter's description of what it wrote (without the values)
``weights.npz``             the same weights as a state dictionary; the PC training starts here
``dataset.bin``             train and evaluation split (``dataset.py``)
``recipe.json``             the training recipe (``recipe.py``)
``recipe.bin``              the recipe and the sample order in packed form, for the device
``manifest.json``           what the case is: architecture, files with sizes and checksums, the
                            exported layers, which exported layer holds which parameters, the
                            verification results of the exporter and, when the host device
                            program is given, the memory plan
==========================  ====================================================================

An int8 case (a recipe with the data type ``int8``, MobileNet only) is the same model
quantised by the exporter: int8 tensors with a scale and a zero point each, int8 weights
with one scale per output channel, float32 biases, and the ``inference_u8`` convention for
its 8-bit input. See :func:`quantized_export` for where the scales of the classifier come
from. ``weights.npz`` holds the float weights in every case.

The model is built by one of two backends, which produce the same files:

- ``numpy``: the exporter graph is built directly from the architecture plan (``arch.py``).
- ``torch``: the ``torch.nn`` module of ``torch_models.py`` is traced with the exporter's
  ``torch.fx`` front end and compared with PyTorch. The export then also builds the graph the
  numpy way from the module's weights and stops if the two do not give identical images.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import zlib
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from train_compare import arch, dataset, numpy_backend, recipe
from train_compare.arch import DENSE, HEAD, PRE_HEAD, RNN, ArchConfig
from nmcm_common.executor.quantized import run_quantized_u8
from nmcm_common.export import ExportOptions, ExportResult, export_graph, write_outputs
from nmcm_common.ir import Graph, Param
from nmcm_common.nmcf import WriterOptions, read_model, to_graph, write_model
from nmcm_common.numeric import round_half_away
from nmcm_common.passes import U8Input, compare_outputs

MANIFEST_FORMAT = "edgeist-train-compare-case"
MANIFEST_VERSION = 1

BACKENDS = ("numpy", "torch")
#: Where new weights come from: the seeded numpy initialisation of ``arch.py``, or PyTorch's own.
INITS = ("numpy", "torch")
#: Samples of the train split used to set the BatchNorm statistics of a new MobileNet.
CALIBRATION_SAMPLES = 64
#: Evaluation samples the exporter verifies its passes and the written files with.
VERIFICATION_SAMPLES = 8

#: Default sizes of the splits: (train, eval).
DEFAULT_COUNTS = {"mobilenet": (128, 64), "lstm": (256, 128), "gru": (256, 128)}

#: NUCLEO-H563ZI, from doc/stm32h563zi.md and boards/nucleo-h563zi/startup/STM32H563xx_FLASH.ld.
BOARD = {
    "name": "NUCLEO-H563ZI",
    "flash_bytes": 2 * 1024 * 1024,
    "firmware_region_bytes": 1856 * 1024,
    "ram_bytes": 640 * 1024,
}
#: The firmware rounds the arena of a case up to a multiple of this (boards/common/cmake/EdgeistFirmware.cmake).
ARENA_STEP_BYTES = 1024

FILES = ("model.hex", "model_trainable.hex", "dataset.bin", "recipe.bin")


class CaseError(RuntimeError):
    """A case that cannot be exported or read."""


def export_options(config: ArchConfig) -> ExportOptions:
    """How a model of this architecture is exported.

    A MobileNet with folded BatchNorm and fused ReLU6. Every model with its untrained
    parameters in the model image (``frozen_placement``): the runtime executes them from
    flash, and the trainable image, which is copied to SRAM, holds the trained ones alone.
    """
    if config.is_recurrent:
        return ExportOptions(frozen_placement="model")
    return ExportOptions(fold_batchnorm=True, fuse_activations=True, frozen_placement="model")


def initial_state(config: ArchConfig, data: dataset.Dataset, init: str = "numpy") -> dict[str, np.ndarray]:
    """Seeded initial weights; the BatchNorm statistics of a MobileNet are set from the train split.

    ``init`` is ``numpy`` (``arch.init_state``) or ``torch`` (the initialisation PyTorch
    gives the ``torch.nn`` module; needs PyTorch).
    """
    if init == "numpy":
        state = arch.init_state(config)
    elif init == "torch":
        from train_compare import torch_models  # pylint: disable=import-outside-toplevel

        state = torch_models.torch_initial_state(config)
    else:
        raise CaseError(f"unknown initialisation '{init}', expected one of {', '.join(INITS)}")
    if config.is_recurrent:
        return state
    samples = data.samples_float("train", config.input_shape)[:CALIBRATION_SAMPLES]
    return arch.calibrate_batchnorm(config, state, samples)


def quantized_export(
    graph_of: Callable[[dict[str, np.ndarray]], Graph],
    config: ArchConfig,
    state: dict[str, np.ndarray],
    plan: recipe.Recipe,
    data: dataset.Dataset,
    order: np.ndarray,
) -> tuple[ExportResult, dict[str, Any]]:
    """Exports the model of an int8 case; returns the result and a description of its quantisation.

    The exporter calibrates a model as it is: the scale of a tensor covers the values seen on
    the calibration samples, the scale of a weight tensor its largest weight. That is right
    for the feature extractor, which does not change. It is wrong for a classifier that is
    still to be trained: the runtime never adapts a scale, so weights could not grow beyond
    their initial range and outputs not beyond the range of the untrained model, and the
    training would stall (the default case then reaches 20 of 64 correct instead of 49).

    The ranges of the classifier are therefore taken from a *rehearsal*: the recipe is
    trained once in fp32 on the PC (the numpy backend), and the exporter calibrates the model
    with the classifier this training ends with. The quantised model keeps these scales, and
    its classifier is set back to the initial weights, rounded to the weight scale, with the
    initial float32 bias. Everything else is the exporter's ``--quantize --inference_u8``:
    BatchNorm folded, ReLU6 fused, one weight scale per output channel of a convolution,
    ``inputScale`` = the scale of the 8-bit samples, ``inputZeroPoint`` = -128, and the
    untrained parameters in the model image.

    ``graph_of`` builds the exporter graph for a state dictionary (the float model).
    """
    if data.encoding != dataset.ENCODING_U8:
        raise CaseError("an int8 case needs 8-bit samples")
    shape = (-1,) + tuple(config.input_shape)
    pixels = data.train_samples.reshape(shape)[:CALIBRATION_SAMPLES]
    weight_name, bias_name = f"{HEAD}.weight", f"{HEAD}.bias"

    floating = dataclasses.replace(plan, inference_data_type="fp32", training_data_type="fp32")
    try:
        rehearsal = numpy_backend.train(config, state, data, floating, order)
    except numpy_backend.TrainingError as error:
        raise CaseError(f"the rehearsal of the recipe in fp32 on the PC, which gives the classifier its scales, failed: {error}") from None
    rehearsed = dict(state)
    rehearsed[weight_name], rehearsed[bias_name] = rehearsal.state[weight_name], rehearsal.state[bias_name]

    options = dataclasses.replace(export_options(config), quantize=True, u8_input=U8Input(scale=data.scale))
    calibrated = export_graph(graph_of(rehearsed), options, pixels)

    graph = calibrated.graph.copy()
    head = graph.nodes[-1]
    if head.kind != "Linear" or head.name != HEAD or head.weight_scales is None or np.asarray(head.weight_scales).size != 1:
        raise CaseError("the exporter did not quantise the classifier as a Linear layer with one weight scale")
    scale = float(np.asarray(head.weight_scales, dtype=np.float32).reshape(-1)[0])
    # As the exporter rounds weights (passes.quantize.quantize_weights): halves away from zero, within +-127.
    codes = np.clip(round_half_away(state[weight_name].astype(np.float64) / scale), -127, 127).astype(np.int8)
    head.params["weight"] = Param(codes, True)
    head.params["bias"] = Param(np.array(state[bias_name], dtype=np.float32), True)
    graph.validate()

    images = write_model(graph, WriterOptions(frozen_placement=options.frozen_placement))
    decoded = to_graph(read_model(images.model, images.trainable))
    read_back = compare_outputs(
        "written images decoded and simulated in int8",
        run_quantized_u8(graph, pixels),
        run_quantized_u8(decoded, pixels),
        0.0,
        0.0,
        int(pixels.shape[0]),
    )
    # The checks of the calibrated export hold for the model with the rehearsed classifier;
    # its own read-back is replaced by that of the images that are written.
    checks = [
        dataclasses.replace(check, what=f"{check.what}, with the rehearsed classifier")
        for check in calibrated.verifications
        if not check.what.startswith("written images")
    ]
    source = graph.nodes[head.inputs[0]]
    low = (-128 - head.output_zero_point) * head.output_scale
    high = (127 - head.output_zero_point) * head.output_scale
    outputs = rehearsal.after.outputs
    quantization = {
        "input_scale": float(graph.input_scale),
        "input_zero_point": int(graph.input_zero_point),
        "conv_weight_scales": options.conv_weight_scales,
        "calibration_samples": int(pixels.shape[0]),
        "gradient_scale": 1.0 / 64.0,
        "classifier": {
            "input_scale": float(source.output_scale),
            "input_zero_point": int(source.output_zero_point),
            "weight_scale": scale,
            "weight_limit": 127.0 * scale,
            "output_scale": float(head.output_scale),
            "output_zero_point": int(head.output_zero_point),
            "output_range": [low, high],
            "initial_codes": [int(codes.min()), int(codes.max())],
            "ranges_from": "rehearsal: the recipe trained in fp32 on the PC (numpy backend)",
            "rehearsal": {
                "steps": plan.steps,
                "max_abs_weight": float(np.abs(rehearsal.state[weight_name]).max()),
                "eval_output_range": [float(outputs.min()), float(outputs.max())],
                "correct_after": rehearsal.after.correct,
                "loss_after": rehearsal.after.loss,
            },
        },
    }
    log = list(calibrated.log)
    log.append(
        f"classifier: scales of the rehearsed classifier kept (weight scale {scale:.9g}, output scale "
        f"{head.output_scale:.9g}, zero point {head.output_zero_point}); weights set to the initial ones, "
        f"int8 codes {int(codes.min())}..{int(codes.max())}, and the initial float32 bias"
    )
    log.extend(images.notes)
    log.append(
        f"wrote layout {images.layout} (version {images.version}): {len(graph.nodes)} layers, "
        f"model image {len(images.model)} bytes, trainable image {len(images.trainable)} bytes"
    )
    return ExportResult(graph, images, log, checks + [read_back]), quantization


def parameter_map(graph: Graph) -> list[dict[str, Any]]:
    """For every exported layer with parameters: which state-dictionary tensors its two blocks hold.

    ``weights`` and ``bias`` list the tensors in the order in which they are stored in the
    block. A convolution with a folded BatchNorm holds values that exist in no tensor of
    the PyTorch model; it is marked ``folded`` and has no names. ``image`` says where the
    blocks of the layer are stored: ``trainable`` (the trainable image) or ``model`` (frozen,
    in the model image).
    """
    entries = []
    for index, node in enumerate(graph.nodes):
        if not node.params:
            continue
        placement = {param.trainable for param in node.params.values()}
        if len(placement) != 1:
            raise CaseError(f"layer {index} ({node.kind}) has trainable and frozen parameters; a case stores a layer in one image")
        entry: dict[str, Any] = {
            "layer": index,
            "kind": node.kind,
            "name": node.name,
            "image": "trainable" if placement.pop() else "model",
        }
        if "weight" in node.params and node.params["weight"].data.dtype == np.int8:
            entry["weight_encoding"] = "int8"
        if node.kind == "Linear" and node.name == HEAD:
            entry.update(weights=[f"{HEAD}.weight"], bias=[f"{HEAD}.bias"])
        elif node.kind in ("LSTM", "GRU") and (node.name == RNN or node.name.startswith(RNN + ".l")):
            # A stack is exported as one layer per level, named rnn.l0, rnn.l1, ...
            level = 0 if node.name == RNN else int(node.name[len(RNN) + 2 :])
            entry.update(
                weights=[f"{RNN}.weight_ih_l{level}", f"{RNN}.weight_hh_l{level}"],
                bias=[f"{RNN}.bias_ih_l{level}", f"{RNN}.bias_hh_l{level}"],
            )
        elif node.kind == "Linear" and (node.name.startswith(DENSE + ".") or node.name == PRE_HEAD):
            entry.update(weights=[f"{node.name}.weight"], bias=[f"{node.name}.bias"])
        elif node.kind == "Conv2d" and node.name.endswith((".fc1", ".fc2")):
            # The 1x1 convolutions of a squeeze-and-excitation have a bias and no BatchNorm.
            entry.update(weights=[f"{node.name}.weight"], bias=[f"{node.name}.bias"])
        else:
            entry.update(folded=True)
        entries.append(entry)
    return entries


def _layers(graph: Graph) -> list[dict[str, Any]]:
    layers = []
    for index, node in enumerate(graph.nodes):
        layers.append(
            {
                "layer": index,
                "kind": node.kind,
                "name": node.name,
                "inputs": ["input" if source < 0 else source for source in node.inputs],
                "activation": node.activation,
                "output_shape": list(node.output_shape),
                "parameters": int(sum(param.data.size for param in node.params.values())),
            }
        )
    return layers


def _crc(data: bytes) -> str:
    return f"{zlib.crc32(data):08x}"


@dataclass
class BuiltModel:
    """The exported model of a case and what the backend had to say about it."""

    result: ExportResult
    #: The graph as built by the numpy backend (node names are PyTorch module paths).
    graph: Graph
    notes: list[str]
    #: The quantisation of an int8 case (:func:`quantized_export`), ``None`` for an fp32 case.
    quantization: dict[str, Any] | None = None


def build_model(
    config: ArchConfig,
    state: dict[str, np.ndarray],
    backend: str,
    inputs: np.ndarray,
    trained: list[str] | None = None,
    quantize: tuple[recipe.Recipe, dataset.Dataset, np.ndarray] | None = None,
) -> BuiltModel:
    """Exports the model with the chosen backend. ``inputs`` verify the passes and the written files.

    ``trained`` are the parameters the recipe trains (default: all that can be trained);
    the others are stored in the model image. ``quantize`` (the recipe, the data set and the
    sample order) makes it an int8 case.
    """

    def export(graph_of: Callable[[dict[str, np.ndarray]], Graph]) -> tuple[ExportResult, dict[str, Any] | None]:
        if quantize is not None:
            return quantized_export(graph_of, config, state, *quantize)
        return export_graph(graph_of(state), export_options(config), inputs), None

    numpy_result, quantization = export(lambda weights: arch.build_graph(config, weights, trained=trained))
    if backend == "numpy":
        return BuiltModel(numpy_result, numpy_result.graph, ["model graph built from the architecture plan (numpy)"], quantization)

    # PyTorch is imported only here.
    from train_compare import torch_models  # pylint: disable=import-outside-toplevel

    # The module with the weights of the case is compared with PyTorch; an int8 case also
    # traces the module with the rehearsed classifier.
    check = torch_models.trace(torch_models.build_module(config, state, trained), config)[1]
    torch_result, _ = export(lambda weights: torch_models.trace(torch_models.build_module(config, weights, trained), config)[0])
    if torch_result.images.model != numpy_result.images.model or torch_result.images.trainable != numpy_result.images.trainable:
        raise CaseError(
            "the model traced from the PyTorch module and the model built from the architecture plan are "
            "exported to different images; torch_models.py and arch.py no longer describe the same network"
        )
    notes = [
        "model graph traced from the torch.nn module (torch.fx front end)",
        check,
        "images identical to those of the numpy backend",
    ]
    return BuiltModel(torch_result, numpy_result.graph, notes, quantization)


def plan_memory(planner: str, directory: str) -> dict[str, Any]:
    """Runs ``edgeist-train-compare --plan-only`` on the case and returns its ``memory`` and ``needs`` lines."""
    from train_compare.device_log import parse_fields  # pylint: disable=import-outside-toplevel

    completed = subprocess.run(
        [planner, "--case", directory, "--plan-only"], capture_output=True, text=True, check=False
    )
    plan: dict[str, Any] = {"planner": os.path.basename(planner)}
    for line in completed.stdout.splitlines():
        tag, fields = parse_fields(line)
        if tag in ("memory", "needs", "memory_recurrent"):
            plan[tag] = {key: int(value) for key, value in fields.items()}
        elif tag == "error":
            plan["error"] = f"{fields.get('code', '')}: {fields.get('message', '')}"
        elif tag == "begin":
            plan["training"] = fields.get("training", "")
    if completed.returncode != 0 and "error" not in plan:
        raise CaseError(f"{planner} --plan-only failed: {completed.stderr.strip() or completed.stdout.strip()}")
    return plan


def board_check(sizes: dict[str, int], plan: dict[str, Any] | None) -> dict[str, Any]:
    """The case against the memory of the NUCLEO-H563ZI. Firmware code and other data are not included.

    ``arena_needed_bytes`` is what the device program asks for; the firmware sizes its arena
    for the case from this number (``firmware_arena_bytes``, rounded up to a kilobyte).
    ``fits_ram`` only says that arena and working copy together are not more than the RAM
    of the board; the rest of the firmware needs RAM as well (README.md, section 8).
    """
    flash = sum(sizes[name] for name in FILES)
    check: dict[str, Any] = dict(BOARD)
    check["case_flash_bytes"] = flash
    check["weights_sram_bytes"] = sizes["model_trainable.hex"]
    if plan is not None and "needs" in plan:
        arena = plan["needs"]["arena"]
        check["arena_needed_bytes"] = arena
        check["firmware_arena_bytes"] = -(-arena // ARENA_STEP_BYTES) * ARENA_STEP_BYTES
        check["fits_ram"] = check["firmware_arena_bytes"] + check["weights_sram_bytes"] <= BOARD["ram_bytes"]
    return check


def export_case(
    directory: str,
    config: ArchConfig,
    recipe_overrides: dict[str, Any] | None = None,
    backend: str = "numpy",
    train_count: int | None = None,
    eval_count: int | None = None,
    data_seed: int = 0,
    weights: str | None = None,
    planner: str | None = None,
    init: str = "numpy",
) -> dict[str, Any]:
    """Writes a case directory and returns its manifest.

    The weights are those of the file ``weights`` (a state dictionary, ``.npz``) or, without
    one, new weights from the initialisation ``init``.
    """
    if backend not in BACKENDS:
        raise CaseError(f"unknown backend '{backend}', expected one of {', '.join(BACKENDS)}")
    default_train, default_eval = DEFAULT_COUNTS[config.arch]
    data = dataset.generate(config, train_count or default_train, eval_count or default_eval, data_seed)
    state = arch.check_state(config, arch.load_state(weights)) if weights else initial_state(config, data, init)
    plan = recipe.make(config, recipe_overrides)
    order = recipe.sample_order(plan, data.train_count)
    inputs = data.samples_float("eval", config.input_shape)[:VERIFICATION_SAMPLES]
    trained = recipe.trained_names(plan, config)
    built = build_model(config, state, backend, inputs, trained, (plan, data, order) if plan.quantized else None)

    os.makedirs(directory, exist_ok=True)
    write_outputs(built.result, directory, header_out_dir=None, write_json=True, json_data=False)
    arch.save_state(os.path.join(directory, "weights.npz"), state)
    dataset.save(os.path.join(directory, "dataset.bin"), data)
    with open(os.path.join(directory, "recipe.json"), "w", encoding="utf-8") as handle:
        handle.write(plan.to_json())
    with open(os.path.join(directory, "recipe.bin"), "wb") as handle:
        handle.write(recipe.encode(plan, data.train_count, order))

    sizes, checksums = {}, {}
    for name in FILES + ("weights.npz", "recipe.json", "model.json"):
        with open(os.path.join(directory, name), "rb") as handle:
            content = handle.read()
        sizes[name] = len(content)
        checksums[name] = _crc(content)
    memory = plan_memory(planner, directory) if planner else None
    manifest: dict[str, Any] = {
        "format": MANIFEST_FORMAT,
        "version": MANIFEST_VERSION,
        "backend": backend,
        "weights": "file" if weights else f"{init} initialisation, seed {config.seed}",
        "arch": config.to_dict(),
        "description": arch.describe(config),
        "parameters": arch.parameter_count(config),
        "recipe": plan.to_dict(),
        "data_type": plan.inference_data_type,
        "quantization": built.quantization,
        "trained_parameters": trained,
        "dataset": {
            "kind": "sequences" if config.is_recurrent else "images",
            "dims": list(data.dims),
            "classes": data.classes,
            "encoding": "u8" if data.encoding == dataset.ENCODING_U8 else "float32",
            "scale": data.scale,
            "train_count": data.train_count,
            "eval_count": data.eval_count,
            "seed": data_seed,
        },
        "files": {name: {"bytes": sizes[name], "crc32": checksums[name]} for name in sizes},
        "layers": _layers(built.graph),
        "parameter_map": parameter_map(built.graph),
        "export": {
            "options": {
                "fold_batchnorm": export_options(config).fold_batchnorm,
                "fuse_activations": export_options(config).fuse_activations,
                "frozen_placement": export_options(config).frozen_placement,
            },
            "notes": built.notes,
            "log": built.result.log,
            "verification": [check.line() for check in built.result.verifications],
        },
        "memory_plan": memory,
        "board": board_check(sizes, memory),
    }
    with open(os.path.join(directory, "manifest.json"), "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    return manifest


# --- reading a case ---------------------------------------------------------------------------------


@dataclass
class Case:
    """A case directory as the PC training and the comparison read it."""

    directory: str
    manifest: dict[str, Any]
    config: ArchConfig
    state: dict[str, np.ndarray]
    data: dataset.Dataset
    packed: recipe.PackedRecipe
    #: crc32 of the files of the case, as eight hexadecimal digits.
    checksums: dict[str, str]
    #: What the device program logs about its four files, see :func:`identity`.
    identity: dict[str, str]


def identity(directory: str) -> dict[str, str]:
    """The four checksums by which a device log names its files (eight hexadecimal digits each).

    ``model`` and ``trainable`` are the crc32 of ``model.hex`` and ``model_trainable.hex``
    (the log's ``fingerprint`` and ``trainable_crc``); ``dataset`` and ``recipe`` are the
    checksum fields in the headers of ``dataset.bin`` and ``recipe.bin``.
    """

    def content(name: str) -> bytes:
        with open(os.path.join(directory, name), "rb") as handle:
            return handle.read()

    return {
        "model": _crc(content("model.hex")),
        "trainable": _crc(content("model_trainable.hex")),
        "dataset": f"{int.from_bytes(content('dataset.bin')[44:48], 'little'):08x}",
        "recipe": f"{int.from_bytes(content('recipe.bin')[60:64], 'little'):08x}",
    }


def load_case(directory: str) -> Case:
    """Reads a case directory and checks that its files still belong together."""
    path = os.path.join(directory, "manifest.json")
    if not os.path.isfile(path):
        raise CaseError(f"'{directory}' is not a case directory: manifest.json is missing (run export_case.py first)")
    with open(path, encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("format") != MANIFEST_FORMAT or manifest.get("version") != MANIFEST_VERSION:
        raise CaseError(f"{path}: not a case manifest of version {MANIFEST_VERSION}")
    checksums = {}
    for name in FILES + ("weights.npz",):
        with open(os.path.join(directory, name), "rb") as handle:
            checksums[name] = _crc(handle.read())
        if checksums[name] != manifest["files"][name]["crc32"]:
            raise CaseError(f"{os.path.join(directory, name)} was changed after the export; export the case again")
    config = ArchConfig.from_dict(manifest["arch"])
    state = arch.check_state(config, arch.load_state(os.path.join(directory, "weights.npz")))
    data = dataset.load(os.path.join(directory, "dataset.bin"))
    packed = recipe.load_packed(os.path.join(directory, "recipe.bin"))
    if packed.train_count != data.train_count:
        raise CaseError("recipe.bin was written for a train split of another size")
    recipe.check_for_arch(packed.recipe, config)
    return Case(directory, manifest, config, state, data, packed, checksums, identity(directory))


def summary(manifest: dict[str, Any], directory: str) -> str:
    """What was exported, for the console."""
    files, data, plan = manifest["files"], manifest["dataset"], manifest["recipe"]
    lines = [
        f"Case: {manifest['description']} ({manifest['parameters']} parameters), backend {manifest['backend']}",
        f"Model: {len(manifest['layers'])} layers, model.hex {files['model.hex']['bytes']} bytes"
        + (" (with the parameters that are not trained)" if any(e["image"] == "model" for e in manifest["parameter_map"]) else "")
        + f", model_trainable.hex {files['model_trainable.hex']['bytes']} bytes",
    ]
    lines += [f"  {note}" for note in manifest["export"]["notes"]]
    lines += [f"  verified: {check}" for check in manifest["export"]["verification"]]
    quantization = manifest.get("quantization")
    if quantization:
        head = quantization["classifier"]
        rehearsal = head["rehearsal"]
        lines.append(
            f"Quantisation: int8 with the scales in the model, {quantization['conv_weight_scales']} weight scales, float32 bias, "
            f"8-bit input (inference_u8: scale {quantization['input_scale']:.9g} per pixel step, zero point {quantization['input_zero_point']})"
        )
        lines.append(
            f"  classifier: weights within +-{head['weight_limit']:.6g} (scale {head['weight_scale']:.9g}), outputs within "
            f"[{head['output_range'][0]:.6g}, {head['output_range'][1]:.6g}] (scale {head['output_scale']:.9g}, zero point {head['output_zero_point']})"
        )
        lines.append(
            f"  these ranges are from a rehearsal of the recipe in fp32 on the PC: largest weight {rehearsal['max_abs_weight']:.6g}, "
            f"outputs in [{rehearsal['eval_output_range'][0]:.6g}, {rehearsal['eval_output_range'][1]:.6g}], "
            f"{rehearsal['correct_after']} of {data['eval_count']} correct"
        )
    lines.append(
        f"Data set: {data['train_count']} train and {data['eval_count']} evaluation samples of "
        f"{'x'.join(str(dim) for dim in data['dims'])} ({data['encoding']}), {data['classes']} classes, "
        f"dataset.bin {files['dataset.bin']['bytes']} bytes"
    )
    lines.append(
        f"Recipe: mode {plan['mode']}, {plan['loss']}, {plan['optimizer']} with learning rate {plan['learning_rate']:g}, "
        f"{plan['steps']} steps of {plan['micro_batch_size']} samples ({plan['sample_order']})"
        + (f", BPTT window {plan['bptt_window']}" if plan["bptt_window"] else "")
        + (f", gradient clip norm {plan['gradient_clip_norm']:g}" if plan["gradient_clip_norm"] else "")
        + (", inference and training in int8" if plan["inference_data_type"] == "int8" else "")
    )
    lines.append(f"Trained parameters: {', '.join(manifest['trained_parameters'])}")
    board = manifest["board"]
    memory = manifest.get("memory_plan")
    if memory is None:
        lines.append("Memory plan: not computed (pass --planner <path of edgeist-train-compare>)")
    elif "error" in memory:
        lines.append(f"Memory plan: the device program cannot run this case: {memory['error']}")
    else:
        ram = "" if board["fits_ram"] else f"; that is MORE than the {board['ram_bytes']} bytes of RAM of the {board['name']}"
        lines.append(
            f"Memory plan: runtime buffers {memory['memory']['peak']} bytes, arena needed {board['arena_needed_bytes']} bytes, "
            f"SRAM copy of the trained parameters {board['weights_sram_bytes']} bytes{ram}"
        )
    lines.append(
        f"Flash: model, weights, data set and recipe together {board['case_flash_bytes']} bytes "
        f"(firmware region of the {board['name']}: {board['firmware_region_bytes']} bytes, shared with the code)"
    )
    lines.append(f"Written to {directory}")
    return "\n".join(lines)
