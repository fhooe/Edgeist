#!/usr/bin/env python3
"""Write the layout-2 models of the legacy parity test.

    python3 tools/make_legacy_models.py --out <directory>

The models are NMCF images in model-format layout 2, the layout of the
runtime published as commit c31c625 ("before" the 2.1.0 work), written byte
by byte with `struct` from the description in doc/file_format.md. Nothing of
the C++ code base is used, so the same files can be given to the runtime of
any version: tests/legacy_parity_probe.cpp executes them and prints digests
of what it computed, and tests/legacy_parity_digests.txt holds the digests
that the runtime of c31c625 printed (doc/testing.md says how they were
recorded). Together the models use all eleven layer types of that runtime.

For every model and every parameter encoding (fp32, fp16, int8) the directory
gets `<model>_<encoding>.model` and `<model>_<encoding>.trainable`, and a
`manifest.txt` with one line per pair:

    <model>_<encoding> <encoding> <input elements> <output elements> <frozen prefix> <flags>

`frozen prefix` is the value of TrainingConfig::frozen_prefix_layers that the
probe uses for FrozenLayerTraining. Flags are for the reader (comma separated,
`-` for none):

    softmax   the model ends in Softmax, which is what the default loss expects
    dropout   the model has Dropout layers (the mask generator takes part)

Parameters are small multiples of 1/64, so that fp16 and int8 (with the scale
1/64 of the default QuantizationConfig) hold exactly the same numbers as
fp32. Only the standard library is used.
"""

from __future__ import annotations

import argparse
import pathlib
import struct

MAGIC = 0x46434D4E
VERSION = b"02.00.00"

LINEAR, FLATTEN, CONV2D, DROPOUT, MAXPOOL2D, RELU, SOFTMAX, AAP1D, AAP2D, BN1D, BN2D = range(1, 12)
ENCODINGS = {"fp32": 0, "fp16": 1, "int8": 5}


def exact_params(count: int, seed: int) -> list[float]:
    """exact_params() of tests/test_support.hpp and tools/python_golden_model.py."""
    return [float(((i * 37 + seed * 11 + 7) % 41) - 20) / 64.0 for i in range(count)]


def encode(values: list[float], encoding: str) -> bytes:
    if encoding == "fp32":
        return struct.pack(f"<{len(values)}f", *values)
    if encoding == "fp16":
        return struct.pack(f"<{len(values)}e", *values)
    quantised = [int(round(v * 64.0)) for v in values]
    if any(abs(q * (1.0 / 64.0) - v) > 0.0 or not -128 <= q <= 127 for q, v in zip(quantised, values)):
        raise SystemExit("make_legacy_models: a parameter is not a multiple of 1/64 in the int8 range")
    return struct.pack(f"<{len(values)}b", *quantised)


# --- Layer descriptions --------------------------------------------------------------------
#
# Every function returns a dict with the header fields, the number of input and output
# elements, and (for layers with parameters) the sizes of the weight and bias block.

def linear(n_in: int, n_out: int) -> dict:
    return {"id": LINEAR, "in": n_in, "out": n_out, "weights": n_in * n_out, "bias": n_out}


def unary(layer_id: int, n: int) -> dict:
    return {"id": layer_id, "in": n, "out": n}


def dropout(n: int, rate: float) -> dict:
    return {"id": DROPOUT, "in": n, "out": n, "rate": rate}


def conv2d(c_in: int, c_out: int, h: int, w: int, kernel: tuple[int, int], padding: tuple[int, int] = (0, 0),
           stride: tuple[int, int] = (1, 1), dilation: tuple[int, int] = (1, 1), groups: int = 1) -> dict:
    out_h = (h + 2 * padding[0] - dilation[0] * (kernel[0] - 1) - 1) // stride[0] + 1
    out_w = (w + 2 * padding[1] - dilation[1] * (kernel[1] - 1) - 1) // stride[1] + 1
    return {"id": CONV2D, "c_in": c_in, "c_out": c_out, "h": h, "w": w, "out_h": out_h, "out_w": out_w, "kernel": kernel,
            "padding": padding, "stride": stride, "dilation": dilation, "groups": groups, "in": c_in * h * w,
            "out": c_out * out_h * out_w, "weights": c_out * (c_in // groups) * kernel[0] * kernel[1], "bias": c_out}


def maxpool2d(channels: int, h: int, w: int, kernel: int, stride: int, padding: int = 0) -> dict:
    out_h = (h + 2 * padding - kernel) // stride + 1
    out_w = (w + 2 * padding - kernel) // stride + 1
    return {"id": MAXPOOL2D, "channels": channels, "h": h, "w": w, "out_h": out_h, "out_w": out_w, "kernel": kernel, "stride": stride,
            "padding": padding, "in": channels * h * w, "out": channels * out_h * out_w}


def adaptive_avgpool1d(channels: int, n_in: int, n_out: int) -> dict:
    return {"id": AAP1D, "channels": channels, "w": n_in, "out_w": n_out, "in": channels * n_in, "out": channels * n_out}


def adaptive_avgpool2d(channels: int, h: int, w: int, out_h: int, out_w: int) -> dict:
    return {"id": AAP2D, "channels": channels, "h": h, "w": w, "out_h": out_h, "out_w": out_w, "in": channels * h * w,
            "out": channels * out_h * out_w}


def batchnorm1d(n: int) -> dict:
    return {"id": BN1D, "in": n, "out": n, "weights": 2 * n, "bias": 2 * n, "bn_channels": n}


def batchnorm2d(channels: int, per_channel: int) -> dict:
    n = channels * per_channel
    return {"id": BN2D, "channels": channels, "in": n, "out": n, "weights": 2 * channels, "bias": 2 * channels, "bn_channels": channels}


# name -> (layers, input shape (channels, height, width), frozen prefix of the FrozenLayerTraining case)
MODELS: dict[str, tuple[list[dict], tuple[int, int, int], int]] = {
    # Linear, ReLU, Softmax.
    "mlp": ([linear(6, 8), unary(RELU, 8), linear(8, 6), unary(RELU, 6), linear(6, 4), unary(SOFTMAX, 4)], (1, 1, 6), 2),
    # Conv2d, MaxPool2d, Flatten.
    "conv": ([conv2d(1, 2, 6, 6, (3, 3)), unary(RELU, 32), maxpool2d(2, 4, 4, 2, 2), unary(FLATTEN, 8), linear(8, 3), unary(SOFTMAX, 3)],
             (1, 6, 6), 4),
    # Padding, stride, groups; BatchNorm2d, AdaptiveAvgPool2d, Dropout.
    "conv_bn": ([conv2d(4, 4, 8, 8, (3, 3), (1, 1), (2, 2), (1, 1), 2), batchnorm2d(4, 16), unary(RELU, 64),
                 adaptive_avgpool2d(4, 4, 4, 2, 2), unary(FLATTEN, 16), dropout(16, 0.25), linear(16, 5), unary(SOFTMAX, 5)],
                (4, 8, 8), 1),
    # BatchNorm1d, AdaptiveAvgPool1d, Dropout.
    "bn_mlp": ([linear(5, 12), batchnorm1d(12), unary(RELU, 12), adaptive_avgpool1d(3, 4, 2), dropout(6, 0.5), linear(6, 3),
                unary(SOFTMAX, 3)], (1, 1, 5), 1),
    # Depthwise 3x3 and pointwise 1x1 convolution (the parameter combinations that have their own
    # loops since 2.1.0), a dilated convolution, a kernel that is not square, a pool with padding.
    "separable": ([conv2d(3, 3, 6, 6, (3, 3), (1, 1), (1, 1), (1, 1), 3), unary(RELU, 108), conv2d(3, 6, 6, 6, (1, 1)), unary(RELU, 216),
                   conv2d(6, 4, 6, 6, (3, 3), (2, 2), (1, 1), (2, 2)), unary(RELU, 144), conv2d(4, 4, 6, 6, (3, 1), (1, 0), (2, 1)),
                   maxpool2d(4, 3, 6, 3, 2, 1), unary(FLATTEN, 24), linear(24, 4), unary(SOFTMAX, 4)], (3, 6, 6), 6),
    # No final Softmax. The runtime of c31c625 trains it with its one loss, the cross-entropy on the
    # model output; since the loss can be chosen, ModelRuntime::init turns the default loss down here.
    "logits": ([linear(6, 8), unary(RELU, 8), linear(8, 3)], (1, 1, 6), 0),
    # A Softmax in the middle of the model.
    "softmax_mid": ([linear(5, 4), unary(SOFTMAX, 4), linear(4, 3), unary(SOFTMAX, 3)], (1, 1, 5), 2),
}
# The same network as "mlp" with the predecessor tables that the exporter writes ({i - 1}; {0} for layer 0).
TABLES = {"mlp_tables": "mlp"}


def layer_header(layer: dict, index: int, predecessors: int, encoding: str, blocks: dict) -> bytes:
    prefix = struct.pack("<BBB", layer["id"], index, predecessors)
    params = b""
    if "weights" in layer:
        # dataEncoding, weightsAmountFrozen, weightsAmountTrainable, biasAmountFrozen (u16), biasAmountTrainable, ParamOffsets:
        # pruningMask, weightsMask, weightsTrainable, weightsFrozen, biasMask, biasTrainable, biasFrozen.
        params = struct.pack("<BIIHI7I", ENCODINGS[encoding], 0, layer["weights"], 0, layer["bias"], 0, 0, blocks["weights_offset"], 0, 0,
                             blocks["bias_offset"], 0)
    kind = layer["id"]
    if kind == LINEAR or kind == BN1D:
        return prefix + struct.pack("<II", layer["in"], layer["out"]) + params
    if kind in (RELU, SOFTMAX, FLATTEN):
        return prefix + struct.pack("<II", layer["in"], layer["out"])
    if kind == DROPOUT:
        return prefix + struct.pack("<IIf", layer["in"], layer["out"], layer["rate"])
    if kind == CONV2D:
        return (prefix + struct.pack("<IIIIHH", layer["w"], layer["h"], layer["out_w"], layer["out_h"], layer["c_in"], layer["c_out"])
                + struct.pack("<8BB", *layer["kernel"], *layer["padding"], *layer["stride"], *layer["dilation"], layer["groups"]) + params)
    if kind == MAXPOOL2D:
        return prefix + struct.pack("<IIIIHH4B", layer["w"], layer["h"], layer["out_w"], layer["out_h"], layer["channels"], layer["channels"],
                                    layer["kernel"], layer["padding"], layer["stride"], 1)
    if kind == BN2D:
        return prefix + struct.pack("<IIHH", layer["in"], layer["out"], layer["channels"], layer["channels"]) + params
    if kind == AAP1D:
        return prefix + struct.pack("<IIHH", layer["w"], layer["out_w"], layer["channels"], layer["channels"])
    if kind == AAP2D:
        return prefix + struct.pack("<IIIIHH", layer["w"], layer["h"], layer["out_w"], layer["out_h"], layer["channels"], layer["channels"])
    raise SystemExit(f"make_legacy_models: unknown layer id {kind}")


def build(layers: list[dict], input_shape: tuple[int, int, int], encoding: str, tables: bool) -> tuple[bytes, bytes]:
    for before, after in zip(layers, layers[1:]):
        if before["out"] != after["in"]:
            raise SystemExit("make_legacy_models: adjacent layers do not fit")
    if input_shape[0] * input_shape[1] * input_shape[2] != layers[0]["in"]:
        raise SystemExit("make_legacy_models: the input shape does not fit the first layer")
    trainable = b""
    bodies: list[bytes] = []
    seed = 1
    for index, layer in enumerate(layers):
        blocks: dict = {}
        if "weights" in layer:
            weights = exact_params(layer["weights"], seed)
            bias = exact_params(layer["bias"], seed + 1)
            seed += 2
            if "bn_channels" in layer:
                # weights: gamma, running mean; bias: beta, running variance (positive).
                n = layer["bn_channels"]
                bias = bias[:n] + [abs(v) + 0.5 for v in bias[n:]]
            blocks["weights_offset"] = len(trainable)
            trainable += encode(weights, encoding)
            blocks["bias_offset"] = len(trainable)
            trainable += encode(bias, encoding)
        table = struct.pack("<H", index - 1 if index else 0) if tables else b""
        bodies.append(layer_header(layer, index, 1 if tables else 0, encoding, blocks) + table)
    # headerSize, magic, version, layerNrs, channelsIn, dimensionInputX, dimensionInputY, channelsOut, dimensionOutputX, dimensionOutputY
    header_size = struct.calcsize("<HI8sHHIIHII") + 4 * len(layers)
    header = struct.pack("<HI8sHHIIHII", header_size, MAGIC, VERSION, len(layers), input_shape[0], input_shape[2], input_shape[1], 1,
                         layers[-1]["out"], 1)
    offsets = b""
    position = header_size
    for body in bodies:
        offsets += struct.pack("<I", position)
        position += len(body)
    return header + offsets + b"".join(bodies), trainable


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", required=True, type=pathlib.Path, help="directory for the model files and manifest.txt")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest: list[str] = []
    entries = [(name, name, False) for name in MODELS] + [(name, source, True) for name, source in TABLES.items()]
    for name, source, tables in entries:
        layers, input_shape, frozen_prefix = MODELS[source]
        flags = []
        if layers[-1]["id"] == SOFTMAX:
            flags.append("softmax")
        if any(layer["id"] == DROPOUT for layer in layers):
            flags.append("dropout")
        for encoding in ENCODINGS:
            model, trainable = build(layers, input_shape, encoding, tables)
            stem = f"{name}_{encoding}"
            (args.out / f"{stem}.model").write_bytes(model)
            (args.out / f"{stem}.trainable").write_bytes(trainable)
            manifest.append(f"{stem} {encoding} {layers[0]['in']} {layers[-1]['out']} {frozen_prefix} {','.join(flags) or '-'}")
    (args.out / "manifest.txt").write_text("\n".join(manifest) + "\n", encoding="ascii")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
