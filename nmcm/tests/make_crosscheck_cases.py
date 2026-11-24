#!/usr/bin/env python3
"""Writes the models and expected results of the exporter / C++ runtime cross-check.

For every case this script exports a small model with the binary writer of the
exporter and stores, next to the two images, what was written (one record per
layer, derived from the graph, see ``written.py``), input samples and what the
numpy reference executor computes for them. ``tests/test_exporter_crosscheck.cpp``
loads the images with the C++ reader, compares every field of the parsed
``LayerInfo`` with the record, and, for the cases the runtime can execute, runs
the inference in the C++ runtime and compares every layer output with the
numpy values.

    make_crosscheck_cases.py --out <directory> [--layout 2|3] [--features a=run,b=validate,...]

``--layout`` selects the layout all models are written in. The base cases are
plain chains of the layers 1 to 11 and exist in both layouts. ``--features``
adds cases for what came with layout 3; every feature has a mode:

- ``run``: the C++ reader validates the model, every parsed header field is
  compared, the runtime executes it and every layer output is compared.
- ``validate``: the runtime cannot execute the model yet; reader validation and
  the comparison of every parsed header field, of the weight scales and of the
  parameter blocks only.
- ``off``: no cases of this feature. (A bare feature name means ``run``.)

==============  ========  ==================================================================
feature         layouts   cases
==============  ========  ==================================================================
activations     2, 3      standalone ReLU6, Sigmoid, Tanh, HardSigmoid, HardSwish (ids 12-16)
fused           3         BatchNorm folded and activations fused into Conv2d/Linear
groups16        3         depthwise convolution with more than 255 groups
add             3         MobileNetV2-like models with residual Add layers, a fused Add
recurrent       3         LSTM and GRU classifiers (stacked layers split)
int8            3         int8 models with scales from calibration (float inputs)
inference_u8    3         int8 model for 8-bit pixel inputs (input scale and zero point -128)
==============  ========  ==================================================================

With ``--layout 2`` the features that need layout 3 are left out; the manifest
says so.

Files in the output directory (all numbers little endian)::

    manifest.txt          what the C++ test iterates over (see generate)
    <case>.model          model image
    <case>.trainable      trainable image
    <case>.blocks         the parameter blocks as a model stores them (from the graph), layer by layer:
                          weights block, bias block
    <case>.scales         float32: the weight scales, layer by layer
    <case>.inputs         float32[samples][input elements] (inference_u8: the pixel values 0..255)
    <case>.inputs_u8      uint8[samples][input elements], only for inference_u8
    <case>.expected       float32[samples][sum of the output elements of all layers], layer by layer
    <case>.reference      float32[samples][output elements]: output of the model before any pass
    format_<name>.model   images of format_cases.py: valid ones and ones that break one rule of
    format_<name>.trainable  doc/file_format.md; the C++ reader has to accept and reject them
    rounding_fp16.values  float32[n]: probes for the float16 conversion, many of them exact halves
    rounding_fp16.bits    uint16[n]: what the exporter converts them to
    rounding_int8.values  float32[n], rounding_int8.scales float32[n]: probes for the int8 quantisation
    rounding_int8.q       int8[n]: what the exporter quantises them to (zero point 0)

The runtime rounds exact halves away from zero (``std::round``,
``float32_to_float16_bits``); numpy rounds them to even. The two ``rounding_*``
tables let the C++ test check that the exporter's conversions
(``nmcm_common.numeric``, ``nmcm_common.executor.quantize``) give the results
of ``float32_to_float16_bits`` and ``quantize_int8`` value by value.
"""

from __future__ import annotations

import argparse
import os
import sys
import zlib
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import format_cases  # noqa: E402
import numpy as np  # noqa: E402
import support  # noqa: E402
import written  # noqa: E402
from nmcm_common.executor import (  # noqa: E402
    dequantize,
    quantize,
    run_float16,
    run_graph,
    run_quantized,
    run_quantized_u8,
)
from nmcm_common.export import ExportOptions, export_graph  # noqa: E402
from nmcm_common.ir import MODEL_INPUT, Graph, tensor_shape  # noqa: E402
from nmcm_common.nmcf import (  # noqa: E402
    PARAM_OFFSETS,
    TENSOR_QUANT,
    layer_header_fields,
    layer_prefix_fields,
    model_header_fields,
    struct_size,
)
from nmcm_common.numeric import float32_to_float16_bits  # noqa: E402
from nmcm_common.passes import U8Input, normalize_input  # noqa: E402

FEATURES = ("activations", "fused", "groups16", "add", "recurrent", "int8", "inference_u8")
LAYOUT3_FEATURES = ("fused", "groups16", "add", "recurrent", "int8", "inference_u8")
MODES = ("run", "validate", "off")
MANIFEST_VERSION = 2

#: Relative tolerance of float32 results: the runtime sums in a different order than numpy.
FLOAT32_TOLERANCE = 1.0e-4
#: Relative tolerance of the layer outputs with float16 inference. The expectation simulates the
#: runtime's rounding (halves away from zero), so the values normally agree exactly; a last-bit
#: difference of a float32 sum can still move a stored value by one float16 step (2**-11 relative),
#: which later layers amplify.
FLOAT16_LAYER_TOLERANCE = 2.0e-3
#: Relative tolerance of a float16 model output against the float32 model it was exported from.
FLOAT16_TOLERANCE = 1.0e-2

#: C++ structures (``model_format.hpp``) per layout and the layer kind whose header they are.
STRUCTS = (
    ("LinearHeader", "Linear"),
    ("Conv2dHeader", "Conv2d"),
    ("MaxPool2dHeader", "MaxPool2d"),
    ("UnaryHeader", "ReLU"),
    ("BatchNorm1dHeader", "BatchNorm1d"),
    ("BatchNorm2dHeader", "BatchNorm2d"),
    ("AdaptiveAvgPool1dHeader", "AdaptiveAvgPool1d"),
    ("AdaptiveAvgPool2dHeader", "AdaptiveAvgPool2d"),
    ("DropoutHeader", "Dropout"),
)
LAYOUT3_STRUCTS = tuple((name + "V3", kind) for name, kind in STRUCTS) + (
    ("BinaryHeaderV3", "Add"),
    ("RecurrentHeaderV3", "LSTM"),
)


@dataclass
class Case:
    """One model of the cross-check."""

    name: str
    graph: Graph
    #: Export settings (layout is filled in by the generator).
    options: ExportOptions = field(default_factory=ExportOptions)
    #: ``run``: validate, compare the headers and run inference; ``validate``: the runtime cannot execute it yet.
    mode: str = "run"
    #: Data type of the inference in the runtime: ``fp32``, ``fp16``, ``int8`` or ``u8`` (``inference_u8``).
    dtype: str = "fp32"
    samples: int = 3


def float16_probes() -> np.ndarray:
    """float32 values for the float16 conversion, with both signs.

    Exact halves between neighbouring float16 values, their float32 neighbours,
    the subnormal range, the range limits, special values and random numbers.
    """
    rng = support.make_rng(500)
    patterns = np.unique(np.concatenate([np.arange(0, 1100), np.arange(0, 0x7BFF, 5), np.arange(0x7BC0, 0x7BFF)]))
    lower = patterns.astype(np.uint16).view(np.float16).astype(np.float64)
    upper = (patterns + 1).astype(np.uint16).view(np.float16).astype(np.float64)
    halves = ((lower + upper) / 2).astype(np.float32)  # exactly representable in float32
    near = np.concatenate(
        [np.nextafter(halves[::3], np.float32(np.inf)), np.nextafter(halves[::3], np.float32(-np.inf))]
    )
    special = np.array(
        [0.0, np.inf, np.nan, 65504.0, 65519.0, 65519.996, 65520.0, 65536.0, 1e30, 2.0**-24, 2.0**-25,
         np.nextafter(np.float32(2.0**-25), np.float32(0)), 2.0**-26, 1e-45, 1.0, 0.1],
        dtype=np.float32,
    )  # fmt: skip
    random = np.concatenate(
        [rng.standard_normal(3000), rng.standard_normal(1000) * 1e-6, rng.standard_normal(1000) * 3e4]
    ).astype(np.float32)
    positive = np.concatenate([halves, near, special, random])
    return np.concatenate([positive, -positive])


def int8_probes() -> tuple[np.ndarray, np.ndarray]:
    """Values and scales for the int8 quantisation: exact halves, the clamping range, special values, random."""
    rng = support.make_rng(501)
    values, scales = [], []
    steps = np.arange(-131, 131) + 0.5
    for scale in (1.0 / 64.0, 0.5, 2.0, 0.1, 0.0235294122, 1.0e-3, 37.0):
        scale = np.float32(scale)
        probes = np.concatenate(
            [
                (steps * np.float64(scale)).astype(np.float32),  # exact halves for the power-of-two scales
                (rng.uniform(-140, 140, 300) * np.float64(scale)).astype(np.float32),
                np.array([0.0, -0.0, 1e9, -1e9, np.inf, -np.inf, np.nan], dtype=np.float32),
            ]
        )
        values.append(probes)
        scales.append(np.full(probes.shape, scale, dtype=np.float32))
    return np.concatenate(values), np.concatenate(scales)


def write_rounding_tables(out_dir: str) -> list[str]:
    """Writes the probes with the exporter's results; returns the manifest lines."""
    probes = float16_probes()
    probes.astype("<f4").tofile(os.path.join(out_dir, "rounding_fp16.values"))
    float32_to_float16_bits(probes).astype("<u2").tofile(os.path.join(out_dir, "rounding_fp16.bits"))
    values, scales = int8_probes()
    values.astype("<f4").tofile(os.path.join(out_dir, "rounding_int8.values"))
    scales.astype("<f4").tofile(os.path.join(out_dir, "rounding_int8.scales"))
    result = np.empty(values.shape, dtype=np.int8)
    for scale in np.unique(scales):
        selected = scales == scale
        result[selected] = quantize(values[selected], float(scale), 0)
    result.tofile(os.path.join(out_dir, "rounding_int8.q"))
    return [f"rounding fp16 {probes.size}", f"rounding int8 {values.size}"]


def base_cases() -> list[Case]:
    """Chains of the layers 1 to 11: executable by the runtime in layout 2 and in layout 3."""
    rng = support.make_rng(200)
    cases = [Case("mlp", support.mlp()), Case("cnn", support.small_cnn())]

    # MobileNetV1-like with standalone BatchNorm2d (eps is not the runtime's 1e-5), depthwise convolutions,
    # global pooling and Dropout; once as it is and once with BatchNorm folded by the exporter.
    v1 = support.mobilenet_v1_like(activation="ReLU", eps=1.0e-3)
    cases.append(Case("mobilenet_v1_batchnorm", v1))
    cases.append(Case("mobilenet_v1_folded", v1, ExportOptions(fold_batchnorm=True)))

    bn1d = Graph((6,))
    index = bn1d.linear(MODEL_INPUT, support.weights(rng, 7, 6), support.bias(rng, 7))
    index = bn1d.batch_norm(index, *support.batch_norm_params(rng, 7))
    index = bn1d.activation("ReLU", index)
    bn1d.linear(index, support.weights(rng, 3, 7), support.bias(rng, 3))
    cases.append(Case("batchnorm1d", bn1d))

    # Everything that distinguishes height from width: H != W, non-square kernel, stride, padding and dilation.
    nonsquare = Graph((4, 9, 7))
    index = nonsquare.conv2d(
        MODEL_INPUT, support.weights(rng, 6, 2, 3, 2), support.bias(rng, 6),
        stride=(2, 1), padding=(1, 0), dilation=(1, 2), groups=2,
    )  # fmt: skip
    index = nonsquare.activation("ReLU", index)
    index = nonsquare.max_pool2d(index, 2, 1)
    index = nonsquare.adaptive_avg_pool2d(index, (2, 3))
    index = nonsquare.flatten(index)
    nonsquare.linear(index, support.weights(rng, 4, 36), support.bias(rng, 4))
    cases.append(Case("nonsquare", nonsquare))

    # Max pooling with padding and with dilation (padded positions never win).
    pooling = Graph((2, 9, 9))
    index = pooling.conv2d(MODEL_INPUT, support.weights(rng, 3, 2, 3, 3), support.bias(rng, 3), padding=1)
    index = pooling.max_pool2d(index, 3, 2, 1)
    index = pooling.max_pool2d(index, 3, 1, 1, 2)
    index = pooling.flatten(index)
    pooling.linear(index, support.weights(rng, 3, 27), support.bias(rng, 3))
    cases.append(Case("max_pool_padding_dilation", pooling))

    pool1d = Graph((3, 10))
    index = pool1d.adaptive_avg_pool1d(MODEL_INPUT, 4)
    index = pool1d.flatten(index)
    pool1d.linear(index, support.weights(rng, 2, 12), support.bias(rng, 2))
    cases.append(Case("adaptive_avg_pool1d", pool1d))

    cases.append(Case("cnn_float16", support.small_cnn(), ExportOptions(param_encoding="float16"), dtype="fp16"))

    # Frozen blocks in the model image: the runtime reads them in place (doc/quantisation.md, section 5).
    frozen = support.mlp()
    for node in frozen.nodes:
        for param in node.params.values():
            param.trainable = False
    cases.append(Case("mlp_frozen_blocks", frozen, ExportOptions(frozen_placement="model")))
    return cases


def feature_cases(features: dict[str, str]) -> list[Case]:
    """The cases of the enabled features; ``features`` maps a feature to ``run`` or ``validate``."""
    rng = support.make_rng(300)
    cases: list[Case] = []

    def add(feature: str, name: str, graph: Graph, options: ExportOptions | None = None, **settings) -> None:
        cases.append(Case(name, graph, options or ExportOptions(), mode=features[feature], **settings))

    if "activations" in features:
        graph = Graph((2, 5, 5))
        index = graph.conv2d(MODEL_INPUT, 3.0 * support.weights(rng, 3, 2, 3, 3), support.bias(rng, 3), padding=1)
        for kind in ("ReLU6", "Sigmoid", "Tanh", "HardSigmoid", "HardSwish"):
            index = graph.activation(kind, index)
            index = graph.conv2d(index, 3.0 * support.weights(rng, 3, 3, 1, 1), support.bias(rng, 3))
        graph.flatten(index)
        add("activations", "standalone_activations", graph)
    if "fused" in features:
        options = ExportOptions(fold_batchnorm=True, fuse_activations=True)
        add("fused", "mobilenet_v1_fused", support.mobilenet_v1_like(), options)
        graph = Graph((5,))
        index = graph.linear(MODEL_INPUT, 2.0 * support.weights(rng, 6, 5), support.bias(rng, 6))
        for kind in ("Tanh", "Sigmoid", "HardSigmoid", "ReLU6", "ReLU"):
            index = graph.activation(kind, index)
            index = graph.linear(index, 2.0 * support.weights(rng, 6, 6), support.bias(rng, 6))
        add("fused", "linear_fused", graph, ExportOptions(fuse_activations=True))
        # HardSwish is fused only into layers that no gradient passes through: a frozen model.
        graph = Graph((2, 6, 6))
        index = graph.conv2d(MODEL_INPUT, 3.0 * support.weights(rng, 4, 2, 3, 3), support.bias(rng, 4), padding=1)
        index = graph.activation("HardSwish", index)
        index = graph.conv2d(index, 3.0 * support.weights(rng, 4, 1, 3, 3), support.bias(rng, 4), groups=4)
        index = graph.flatten(graph.activation("HardSwish", index))
        index = graph.linear(index, 2.0 * support.weights(rng, 5, 64), support.bias(rng, 5))
        graph.linear(graph.activation("HardSwish", index), support.weights(rng, 3, 5), support.bias(rng, 3))
        add("fused", "hardswish_fused", graph, ExportOptions(fuse_activations=True, freeze_all=True))
    if "groups16" in features:
        graph = Graph((3, 4, 4))
        index = graph.conv2d(MODEL_INPUT, support.weights(rng, 300, 3, 1, 1), support.bias(rng, 300))
        index = graph.activation("ReLU", index)
        index = graph.conv2d(index, support.weights(rng, 300, 1, 3, 3), support.bias(rng, 300), padding=1, groups=300)
        index = graph.flatten(graph.adaptive_avg_pool2d(index, 1))
        graph.linear(index, support.weights(rng, 3, 300), support.bias(rng, 3))
        add("groups16", "depthwise_300_groups", graph)
    if "add" in features:
        add("add", "mobilenet_v2", support.mobilenet_v2_like())
        options = ExportOptions(fold_batchnorm=True, fuse_activations=True)
        add("add", "mobilenet_v2_fused", support.mobilenet_v2_like(), options)
        # An activation behind an Add is fused into the Add; one Add reads the same layer twice.
        graph = Graph((6,))
        stem = graph.linear(MODEL_INPUT, support.weights(rng, 6, 6), support.bias(rng, 6))
        index = graph.activation("ReLU6", graph.add(stem, graph.linear(stem, support.weights(rng, 6, 6))))
        index = graph.activation("Tanh", graph.add(index, index))
        graph.linear(index, support.weights(rng, 3, 6), support.bias(rng, 3))
        add("add", "add_fused_activation", graph, ExportOptions(fuse_activations=True))
    if "recurrent" in features:
        for kind in ("LSTM", "GRU"):
            add("recurrent", f"{kind.lower()}_classifier", support.recurrent_classifier(kind))
            stacked = support.recurrent_classifier(kind, layers=2, dropout=0.1)
            add("recurrent", f"{kind.lower()}_stacked", stacked)
    if "int8" in features:
        for mode in ("per-channel", "per-layer"):
            options = ExportOptions(
                fold_batchnorm=True, fuse_activations=True, freeze_all=True, quantize=True, conv_weight_scales=mode
            )
            name = "mobilenet_v1_int8_" + mode.replace("-", "_")
            add("int8", name, support.mobilenet_v1_like(), options, dtype="int8", samples=8)
    if "inference_u8" in features:
        # Pixels 0..255; the mean/std normalisation of the original model is folded into the first layer.
        options = ExportOptions(
            fuse_activations=True, freeze_all=True, quantize=True, u8_input=U8Input(mean=(0.0,), std=(0.25,))
        )
        graph = Graph((1, 12, 12))
        index = graph.conv2d(MODEL_INPUT, support.weights(rng, 4, 1, 3, 3), support.bias(rng, 4), stride=2)
        index = graph.flatten(graph.max_pool2d(graph.activation("ReLU", index), 2, 2))
        graph.linear(index, support.weights(rng, 5, 16), support.bias(rng, 5))
        add("inference_u8", "cnn_inference_u8", graph, options, dtype="u8", samples=8)
    return cases


def write_format_cases(out_dir: str) -> list[str]:
    """Writes the images of ``format_cases.py``; returns the manifest lines."""
    lines = []
    for case in format_cases.format_cases():
        base = os.path.join(out_dir, "format_" + case.name)
        with open(base + ".model", "wb") as handle:
            handle.write(case.model)
        with open(base + ".trainable", "wb") as handle:
            handle.write(case.trainable)
        lines.append(f"format {case.name} {'valid' if case.valid else 'invalid'}")
    return lines


def struct_size_lines() -> list[str]:
    """Sizes of the C++ structures as the exporter's tables give them, for a ``sizeof()`` comparison."""
    lines = [
        f"size ModelHeaderPrefix {struct_size(model_header_fields(2))}",
        f"size ModelHeaderV3 {struct_size(model_header_fields(3))}",
        f"size LayerPrefixV3 {struct_size(layer_prefix_fields(3))}",
        f"size ParamOffsets {struct_size(PARAM_OFFSETS)}",
        f"size TensorQuant {struct_size(TENSOR_QUANT)}",
    ]
    lines += [f"size {name} {struct_size(layer_header_fields(kind, 2))}" for name, kind in STRUCTS]
    lines += [f"size {name} {struct_size(layer_header_fields(kind, 3))}" for name, kind in LAYOUT3_STRUCTS]
    return lines


def generate(out_dir: str, layout: int, features: dict[str, str] | set[str]) -> list[str]:
    """Writes all files; returns the manifest lines.

    ``features`` maps the enabled features to ``run`` or ``validate`` (a set of
    names enables them with ``run``). Lines of the manifest::

        edgeist-exporter-crosscheck 2
        layout <2|3>
        size <C++ structure> <bytes>
        rounding <fp16|int8> <probes>
        feature <name> <run|validate|off|needs-layout-3>
        case <name> <mode> <dtype> <layers> <input c h w> <output c h w> <input scale bits>
             <input zero point> <samples> <reference tolerance>
        layer <the integers of written.LayerRecord.manifest_fields()> <tolerance>     (one per layer)
        format <name> <valid|invalid>
        end
    """
    if not isinstance(features, dict):
        features = {name: "run" for name in features}
    os.makedirs(out_dir, exist_ok=True)
    lines = [f"edgeist-exporter-crosscheck {MANIFEST_VERSION}", f"layout {layout}"]
    lines += struct_size_lines()
    lines += write_rounding_tables(out_dir)
    for name in FEATURES:
        unavailable = layout == 2 and name in LAYOUT3_FEATURES
        lines.append(f"feature {name} {'needs-layout-3' if unavailable else features.get(name, 'off')}")

    for case in base_cases() + feature_cases(features):
        case.options.layout = layout
        seed = 400 + zlib.crc32(case.name.encode("ascii")) % 1000
        u8 = case.options.u8_input
        if u8 is not None:
            # 8-bit pixels; the model before the passes expects (pixel * scale - mean) / std.
            shape = (case.samples,) + case.graph.input_shape
            inputs = support.make_rng(seed).integers(0, 256, shape).astype(np.float32)
            reference_inputs = normalize_input(inputs.astype(np.float64) * float(u8.scale), u8.mean, u8.std)
        else:
            inputs = support.inputs_for(case.graph, case.samples, seed=seed)
            reference_inputs = inputs
        # Quantised cases are calibrated on (and verified with) the samples they are checked with.
        calibration = inputs if case.options.quantize else None
        result = export_graph(case.graph, case.options, calibration)
        exported = result.graph
        reference = run_graph(case.graph, reference_inputs, np.float32)
        scale = max(1.0, float(np.max(np.abs(reference))))
        if case.dtype == "fp16":
            outputs = run_float16(exported, inputs, return_all=True)
            tolerances = [FLOAT16_LAYER_TOLERANCE * max(1.0, float(np.max(np.abs(out)))) for out in outputs]
            reference_tolerance = FLOAT16_TOLERANCE * scale
        elif case.dtype in ("int8", "u8"):
            execute = run_quantized_u8 if case.dtype == "u8" else run_quantized
            tensors = execute(exported, inputs, return_all=True)
            outputs = [
                dequantize(tensor, node.output_scale, node.output_zero_point)
                for tensor, node in zip(tensors, exported.nodes)
            ]
            # One quantisation step: a tie in the float rescale may round the other way in the runtime.
            tolerances = [1.01 * node.output_scale for node in exported.nodes]
            reference_tolerance = case.options.quantization_tolerance * float(reference.max() - reference.min())
        else:
            outputs = run_graph(exported, inputs, np.float32, return_all=True)
            tolerances = [FLOAT32_TOLERANCE * max(1.0, float(np.max(np.abs(out)))) for out in outputs]
            reference_tolerance = FLOAT32_TOLERANCE * scale

        base = os.path.join(out_dir, case.name)
        with open(base + ".model", "wb") as handle:
            handle.write(result.images.model)
        with open(base + ".trainable", "wb") as handle:
            handle.write(result.images.trainable)
        inputs.astype("<f4").tofile(base + ".inputs")
        if case.dtype == "u8":
            inputs.astype(np.uint8).tofile(base + ".inputs_u8")
        expected = np.concatenate([out.reshape(case.samples, -1) for out in outputs], axis=1)
        expected.astype("<f4").tofile(base + ".expected")
        reference.reshape(case.samples, -1).astype("<f4").tofile(base + ".reference")

        # What was written, from the graph: one record per layer, the weight scales, the parameter blocks.
        records = written.layer_records(exported, layout, case.options.param_encoding, case.options.frozen_placement)
        scales = [value for record in records for value in record.weight_scales]
        np.asarray(scales, dtype="<f4").tofile(base + ".scales")
        with open(base + ".blocks", "wb") as handle:
            for node in exported.nodes:
                handle.write(written.stored_parameters(node, case.options.param_encoding))

        input_shape, output_shape = tensor_shape(exported.input_shape), tensor_shape(exported.output_shape)
        input_scale = written.float_bits(exported.input_scale if layout == 3 else 0.0)
        lines.append(
            f"case {case.name} {case.mode} {case.dtype} {len(exported.nodes)} "
            f"{' '.join(str(value) for value in input_shape + output_shape)} "
            f"{input_scale} {exported.input_zero_point if layout == 3 else 0} {case.samples} {reference_tolerance:.9g}"
        )
        for record, tolerance in zip(records, tolerances):
            lines.append(f"layer {' '.join(str(value) for value in record.manifest_fields())} {tolerance:.9g}")
    lines += write_format_cases(out_dir)
    lines.append("end")
    with open(os.path.join(out_dir, "manifest.txt"), "w") as handle:
        handle.write("\n".join(lines) + "\n")
    return lines


def parse_features(text: str, layout: int) -> dict[str, str]:
    """``"a=run,b=validate,c=off,d"`` as a dictionary of the enabled features (``d`` alone means ``run``).

    Features that are ``off`` and, with layout 2, features that need layout 3 are left out.
    """
    features: dict[str, str] = {}
    for item in text.replace(";", ",").split(","):
        if not item.strip():
            continue
        name, _, mode = item.strip().partition("=")
        name, mode = name.strip(), mode.strip() or "run"
        if name not in FEATURES:
            raise SystemExit(f"unknown feature '{name}'; known: {', '.join(FEATURES)}")
        if mode not in MODES:
            raise SystemExit(f"feature '{name}': unknown mode '{mode}'; known: {', '.join(MODES)}")
        if mode != "off" and not (layout == 2 and name in LAYOUT3_FEATURES):
            features[name] = mode
    return features


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="directory to write the cases to")
    parser.add_argument("--layout", type=int, choices=(2, 3), default=3, help="layout of the model images")
    parser.add_argument(
        "--features",
        default="",
        help="comma or semicolon separated list of feature=mode with mode run, validate or off; features: "
        + ", ".join(FEATURES),
    )
    args = parser.parse_args(argv)
    lines = generate(args.out, args.layout, parse_features(args.features, args.layout))
    cases = [line.split() for line in lines if line.startswith("case ")]
    executed = sum(1 for fields in cases if fields[2] == "run")
    formats = sum(1 for line in lines if line.startswith("format "))
    print(
        f"wrote {len(cases)} cross-check models in layout {args.layout} to {args.out}: {executed} to execute, "
        f"{len(cases) - executed} to validate only; {formats} format cases"
    )
    for line in lines:
        if line.startswith("feature "):
            print("  " + line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
