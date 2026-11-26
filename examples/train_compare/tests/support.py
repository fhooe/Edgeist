"""Shared helpers of the Python tests of examples/train_compare.

Importing this module puts the example directory on ``sys.path``. ``make_log`` writes a
device log from Python data, following the description of the format in
``device/include/train_compare/text.hpp`` and ``train_compare/device_log.py``; the tests of
the parser and of the comparison use it, so they need no compiled device program. (That the
device program writes what the parser reads is tested by ``run_flow.py``.)
"""

from __future__ import annotations

import os
import struct
import sys
import zlib

# The lab files as the repository has them: not with the probe serials and addresses that a
# lab.local.json of this PC lays over them (boards/common/tools/lab_file.py).
os.environ["EDGEIST_LAB_LOCAL"] = ""

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
EXAMPLE_DIR = os.path.dirname(TESTS_DIR)
if EXAMPLE_DIR not in sys.path:
    sys.path.insert(0, EXAMPLE_DIR)

import numpy as np  # noqa: E402
from train_compare import arch  # noqa: E402


def tiny_config(name: str, **overrides):
    """A model small enough for unit tests."""
    if name in ("lstm", "gru"):
        values = dict(hidden_size=5, seq_len=6, features=3, classes=3)
    else:
        values = dict(width=0.125, input_size=16, classes=4)
    values.update(overrides)
    return arch.default_config(name, **values)


def bits(value) -> str:
    return struct.pack("<f", float(np.float32(value)))[::-1].hex()


def real(key: str, value) -> str:
    return f"{key}={float(np.float32(value)):.6e} {key}_bits={bits(value)}"


def finish_log(lines: list[str], status: str = "ok") -> str:
    """Appends the ``end`` line with the count and the checksum of ``lines``."""
    crc = 0
    for line in lines:
        crc = zlib.crc32(line.encode() + b"\n", crc)
    return "\n".join(lines + [f"@tc end status={status} lines={len(lines)} crc={crc:08x}"]) + "\n"


def make_log(
    identity: dict[str, str],
    step_loss,
    evaluations: dict,
    parameters: dict | None = None,
    training: str = "enabled",
    with_outputs: bool = True,
    with_values: bool = True,
    quantization: dict | None = None,
) -> str:
    """A device log.

    ``evaluations`` maps ``before``/``after`` to ``(outputs, labels, loss)`` with outputs
    ``(samples, classes)``; ``parameters`` maps a layer number to ``(kind, weights, bias)``
    with the two blocks: float32 values, or int8 weights (an ``int8`` array) with a float32
    bias. ``identity`` holds the four checksums of the case. ``with_outputs=False`` and
    ``with_values=False`` leave the ``out`` and the ``p`` lines out, as the device program
    does with ``--no-outputs`` and ``--no-parameters``. ``quantization`` (``input_scale``,
    ``input_zero_point``, ``gradient_scale``) makes it the log of an int8 case.
    """
    data_type = "int8" if quantization is not None else "fp32"
    lines = [f"@tc begin format=1 training={training}"]
    lines.append(
        f"@tc recipe mode=full loss=softmax_cross_entropy optimizer=sgd inference_data_type={data_type} "
        f"training_data_type={data_type} crc={identity['recipe']}"
    )
    if quantization is not None:
        lines.append(
            f"@tc quantization {real('input_scale', quantization['input_scale'])} input_zero_point={quantization['input_zero_point']} "
            f"{real('gradient_scale', quantization['gradient_scale'])}"
        )
    lines.append(f"@tc model layers=2 fingerprint={identity['model']} trainable_crc={identity['trainable']}")
    lines.append(f"@tc dataset classes=3 crc={identity['dataset']}")
    phases = [("before", [])] + ([("after", step_loss)] if training == "enabled" else [])
    for phase, losses in phases:
        for index, loss in enumerate(losses):
            lines.append(f"@tc step index={index} {real('loss', loss)}")
        outputs, labels, loss = evaluations[phase]
        outputs = np.asarray(outputs, dtype=np.float32)
        predicted = np.argmax(outputs, axis=1)
        for index in range(outputs.shape[0] if with_outputs else 0):
            for offset in range(0, outputs.shape[1], 16):
                values = ",".join(bits(value) for value in outputs[index, offset : offset + 16])
                lines.append(
                    f"@tc out phase={phase} index={index} label={int(labels[index])} predicted={int(predicted[index])} "
                    f"offset={offset} bits={values}"
                )
        correct = int(np.sum(predicted == np.asarray(labels)))
        lines.append(f"@tc eval phase={phase} correct={correct} total={outputs.shape[0]} {real('loss', loss)}")
    for layer, (kind, weights, bias) in (parameters or {}).items():
        int8_weights = np.asarray(weights).dtype == np.int8
        blocks = [np.asarray(weights, dtype=np.int8 if int8_weights else "<f4").tobytes(), np.asarray(bias, dtype="<f4").tobytes()]
        size = len(blocks[0]) + len(blocks[1])
        lines.append(
            f"@tc params layer={layer} kind={kind} weights={len(blocks[0]) // (1 if int8_weights else 4)} bias={len(blocks[1]) // 4} "
            f"bytes={size} encoding={'int8' if int8_weights else 'float32'} bias_encoding=float32"
        )
        offset = 0
        for block in blocks:
            for at in range(0, len(block) if with_values else 0, 32):
                lines.append(f"@tc p layer={layer} offset={offset + at} hex={block[at : at + 32].hex()}")
            offset += len(block)
        lines.append(f"@tc params_end layer={layer} crc={zlib.crc32(blocks[0] + blocks[1]):08x}")
    return finish_log(lines)
