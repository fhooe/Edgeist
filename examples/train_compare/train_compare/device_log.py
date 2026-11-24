"""Parser of the device program's text log (``device/include/train_compare/text.hpp``).

A log is a sequence of lines ``@tc <tag> key=value ...``. Everything else in a capture
(other output of the firmware, empty lines) is ignored, and line ends may be ``\\n`` or
``\\r\\n``. A capture may hold several runs, for example after a reset of the board: the
last run that reached its ``@tc end`` line is used.

Lines of a run, in order (``<x>_bits`` is the IEEE-754 bit pattern of the float32 ``<x>``):

=====================  =====================================================================
``begin``              ``format`` (1), ``training`` (``enabled`` or ``compiled_out``)
``recipe``             ``mode loss optimizer micro_batch_size steps bptt_window state_mode
                       inference_data_type training_data_type train_count crc``
``rates``              ``learning_rate momentum gradient_clip_norm`` (each with ``_bits``)
``adam``               ``beta1 beta2 epsilon`` (each with ``_bits``)
``quantization``       int8 cases only: ``input_scale`` (with ``_bits``), ``input_zero_point``,
                       ``gradient_scale`` (with ``_bits``)
``model``              ``layers model_bytes trainable_bytes inputs outputs fingerprint
                       trainable_crc``: always of the complete model, also from a
                       coordinator that holds a partition image
``partition_image``    only from a device with a partition image (``doc/file_format.md``
                       section 3.3): ``first last model_bytes trainable_bytes
                       trainable_offset crc`` of its own images
``trained``            one per trained layer: ``layer kind weights bias``
``dataset``            ``classes dims encoding scale scale_bits train eval crc``
``memory``             the runtime's memory plan in bytes: ``model_flash trainable
                       trainable_sram persistent activations gradients optimizer temporaries
                       activation_hold gradient_hold peak``
``memory_recurrent``   ``state bptt_cache``: state and BPTT cache of LSTM and GRU layers in
                       bytes (0 for other models); the state is also part of ``persistent``
``needs``              ``arena sample_buffers weights flash arena_capacity``
``out``                ``phase index label predicted offset bits``: outputs of one evaluation
                       sample, at most 16 values per line
``time``               ``phase samples micros``: time spent in the calls of the runtime for
                       ``eval_before``, ``train`` or ``eval_after`` (only with a clock: on the
                       board, or with ``--timing`` on the host)
``eval``               ``phase correct total loss loss_bits``
``step``               ``index loss loss_bits``
``params``             ``layer kind weights bias bytes encoding bias_encoding``: header of the
                       parameters of a layer; ``encoding`` is that of the weights block,
                       ``float32`` or ``int8`` (one byte per weight)
``p``                  ``layer offset hex``: at most 32 bytes of the weights block followed
                       by the bias block
``params_end``         ``layer crc``: crc32 of these bytes
``trainable``          ``crc``: crc32 of the whole trainable image after training
``training``           ``status=compiled_out`` in a build without training support
``arena``              ``peak capacity``
``error``              ``code message``; ``message`` runs to the end of the line
``end``                ``status`` (``ok`` or ``failed``), ``lines``, ``crc``: number and crc32
                       of all lines before it, each followed by ``\\n``
=====================  =====================================================================
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np

PREFIX = "@tc "
LOG_FORMAT = 1


class LogError(ValueError):
    """The capture holds no complete, undamaged run."""


def parse_fields(line: str) -> tuple[str, dict[str, str]]:
    """Tag and fields of a log line; ``("", {})`` for a line that is not part of the log."""
    line = line.rstrip("\r\n")
    if not line.startswith(PREFIX):
        return "", {}
    tag, _, rest = line[len(PREFIX) :].partition(" ")
    fields: dict[str, str] = {}
    while rest:
        key, separator, rest = rest.partition("=")
        if not separator:
            break
        if tag == "error" and key == "message":
            fields[key] = rest
            break
        value, _, rest = rest.partition(" ")
        fields[key] = value
    return tag, fields


def bits_to_float(text: str) -> np.float32:
    return np.array([int(text, 16)], dtype=np.uint32).view(np.float32)[0]


def _floats(text: str) -> np.ndarray:
    values = [int(item, 16) for item in text.split(",") if item]
    return np.array(values, dtype=np.uint32).view(np.float32)


@dataclass
class Evaluation:
    correct: int
    total: int
    loss: np.float32
    #: ``(samples, outputs)``; empty when the log holds no ``out`` lines.
    outputs: np.ndarray
    labels: np.ndarray
    predicted: np.ndarray


@dataclass
class LayerParameters:
    layer: int
    kind: str
    weights: int
    bias: int
    #: ``float32`` or ``int8``: how the weights block is stored.
    encoding: str
    #: The weights block (float32 values, or int8 codes) and the bias block (float32);
    #: ``None`` when the log holds only the checksum.
    weight_values: np.ndarray | None
    bias_values: np.ndarray | None
    crc: int


@dataclass
class DeviceLog:
    """One run of the device program."""

    training: str
    status: str
    error: str | None
    recipe: dict[str, str] = field(default_factory=dict)
    #: learning_rate, momentum, gradient_clip_norm, beta1, beta2, epsilon as float32.
    rates: dict[str, np.float32] = field(default_factory=dict)
    #: int8 cases: input_scale and gradient_scale as float32, input_zero_point as int.
    quantization: dict[str, Any] = field(default_factory=dict)
    model: dict[str, str] = field(default_factory=dict)
    #: The ``partition_image`` line: what a coordinator with a partition image holds itself; empty otherwise.
    partition_image: dict[str, Any] = field(default_factory=dict)
    dataset: dict[str, str] = field(default_factory=dict)
    memory: dict[str, int] = field(default_factory=dict)
    needs: dict[str, int] = field(default_factory=dict)
    trained_layers: list[dict[str, Any]] = field(default_factory=list)
    evaluations: dict[str, Evaluation] = field(default_factory=dict)
    step_loss: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    parameters: dict[int, LayerParameters] = field(default_factory=dict)
    trainable_crc: int | None = None
    arena: dict[str, int] = field(default_factory=dict)
    times: list[dict[str, str]] = field(default_factory=list)
    lines: int = 0


def _runs(text: str) -> list[list[str]]:
    """The log lines of every run that has a ``begin`` and an ``end`` line."""
    runs: list[list[str]] = []
    current: list[str] | None = None
    for raw in text.splitlines():
        line = raw.rstrip("\r\n")
        start = line.find(PREFIX)
        if start < 0:
            continue
        line = line[start:]  # a capture may put a timestamp in front of every line
        tag, _ = parse_fields(line)
        if tag == "begin":
            current = [line]
        elif current is not None:
            current.append(line)
            if tag == "end":
                runs.append(current)
                current = None
    return runs


def parse_log(text: str) -> DeviceLog:
    """Parses the last complete run of a capture and verifies its checksums."""
    try:
        return _parse(text)
    except (KeyError, IndexError) as error:
        # The checksums were right, so this is a log of another version of the device program.
        raise LogError(f"a line of the log lacks a field this parser expects ({error})") from None
    except ValueError as error:
        if isinstance(error, LogError):
            raise
        raise LogError(f"a line of the log holds a value this parser cannot read ({error})") from None


def _parse(text: str) -> DeviceLog:
    runs = _runs(text)
    if not runs:
        raise LogError(
            "the log holds no complete run: no '@tc begin' line followed by an '@tc end' line "
            "(was the capture started before the reset and stopped after 'end'?)"
        )
    lines = runs[-1]
    _, end = parse_fields(lines[-1])
    crc = 0
    for line in lines[:-1]:
        crc = zlib.crc32(line.encode("latin-1", "replace") + b"\n", crc)
    if int(end.get("lines", "-1")) != len(lines) - 1 or int(end.get("crc", "0"), 16) != crc:
        raise LogError(
            f"the log is damaged: its last line announces {end.get('lines')} lines with checksum {end.get('crc')}, "
            f"the capture holds {len(lines) - 1} lines with checksum {crc:08x} (lost or changed characters)"
        )

    _, begin = parse_fields(lines[0])
    if int(begin.get("format", "0")) != LOG_FORMAT:
        raise LogError(f"unknown log format {begin.get('format')!r}; this parser reads format {LOG_FORMAT}")
    log = DeviceLog(begin.get("training", ""), end.get("status", ""), None, lines=len(lines))
    outputs: dict[str, dict[int, list[np.ndarray]]] = {}
    sample_info: dict[str, dict[int, tuple[int, int]]] = {}
    evals: dict[str, dict[str, str]] = {}
    steps: dict[int, np.float32] = {}
    chunks: dict[int, dict[int, bytes]] = {}
    headers: dict[int, dict[str, str]] = {}
    checksums: dict[int, int] = {}
    for line in lines[1:-1]:
        tag, fields = parse_fields(line)
        if tag == "recipe":
            log.recipe = fields
        elif tag in ("rates", "adam"):
            for key, value in fields.items():
                if key.endswith("_bits"):
                    log.rates[key[: -len("_bits")]] = bits_to_float(value)
        elif tag == "quantization":
            for key, value in fields.items():
                if key.endswith("_bits"):
                    log.quantization[key[: -len("_bits")]] = bits_to_float(value)
            log.quantization["input_zero_point"] = int(fields["input_zero_point"])
        elif tag == "model":
            log.model = fields
        elif tag == "partition_image":
            log.partition_image = {key: (value if key == "crc" else int(value)) for key, value in fields.items()}
        elif tag == "dataset":
            log.dataset = fields
        elif tag in ("memory", "memory_recurrent"):
            log.memory.update({(key if tag == "memory" else f"recurrent_{key}"): int(value) for key, value in fields.items()})
        elif tag == "needs":
            log.needs = {key: int(value) for key, value in fields.items()}
        elif tag == "trained":
            log.trained_layers.append(
                {"layer": int(fields["layer"]), "kind": fields["kind"], "weights": int(fields["weights"]), "bias": int(fields["bias"])}
            )
        elif tag == "out":
            index = int(fields["index"])
            outputs.setdefault(fields["phase"], {}).setdefault(index, []).append(_floats(fields["bits"]))
            sample_info.setdefault(fields["phase"], {})[index] = (int(fields["label"]), int(fields["predicted"]))
        elif tag == "eval":
            evals[fields["phase"]] = fields
        elif tag == "step":
            steps[int(fields["index"])] = bits_to_float(fields["loss_bits"])
        elif tag == "params":
            headers[int(fields["layer"])] = fields
        elif tag == "p":
            chunks.setdefault(int(fields["layer"]), {})[int(fields["offset"])] = bytes.fromhex(fields["hex"])
        elif tag == "params_end":
            checksums[int(fields["layer"])] = int(fields["crc"], 16)
        elif tag == "trainable":
            log.trainable_crc = int(fields["crc"], 16)
        elif tag == "arena":
            log.arena = {key: int(value) for key, value in fields.items()}
        elif tag == "time":
            log.times.append(fields)
        elif tag == "error":
            log.error = f"{fields.get('code', '')}: {fields.get('message', '')}"

    if steps:
        if sorted(steps) != list(range(len(steps))):
            raise LogError("the log does not hold the loss of every step from 0 on")
        log.step_loss = np.array([steps[index] for index in range(len(steps))], dtype=np.float32)
    for phase, fields in evals.items():
        total = int(fields["total"])
        per_sample = outputs.get(phase, {})
        if per_sample and sorted(per_sample) != list(range(total)):
            raise LogError(f"the log does not hold the outputs of every evaluation sample ({phase} training)")
        values = np.stack([np.concatenate(per_sample[index]) for index in range(total)]) if per_sample else np.zeros((0, 0), np.float32)
        info = sample_info.get(phase, {})
        log.evaluations[phase] = Evaluation(
            int(fields["correct"]),
            total,
            bits_to_float(fields["loss_bits"]),
            values.astype(np.float32),
            np.array([info[index][0] for index in sorted(info)], dtype=np.int64),
            np.array([info[index][1] for index in sorted(info)], dtype=np.int64),
        )
    for layer, header in headers.items():
        if layer not in checksums:
            raise LogError(f"the parameters of layer {layer} have no 'params_end' line")
        weights, bias = int(header["weights"]), int(header["bias"])
        encoding = header.get("encoding", "float32")
        if encoding not in ("float32", "int8") or header.get("bias_encoding", "float32") != "float32":
            raise LogError(f"the parameters of layer {layer} are stored in an encoding this parser does not read")
        weight_bytes = weights * (1 if encoding == "int8" else 4)
        if int(header["bytes"]) != weight_bytes + 4 * bias:
            raise LogError(f"the parameter header of layer {layer} names sizes that do not belong together")
        weight_values = bias_values = None
        if layer in chunks:
            data = b"".join(chunks[layer][offset] for offset in sorted(chunks[layer]))
            if len(data) != int(header["bytes"]) or zlib.crc32(data) != checksums[layer]:
                raise LogError(f"the parameters of layer {layer} are incomplete or their checksum is wrong")
            weight_values = np.frombuffer(data[:weight_bytes], dtype=np.int8 if encoding == "int8" else "<f4").copy()
            bias_values = np.frombuffer(data[weight_bytes:], dtype="<f4").astype(np.float32)
        log.parameters[layer] = LayerParameters(layer, header["kind"], weights, bias, encoding, weight_values, bias_values, checksums[layer])
    return log


def load_log(path: str) -> DeviceLog:
    with open(path, "rb") as handle:
        return parse_log(handle.read().decode("latin-1"))
