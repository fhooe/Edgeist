"""Golden cases for quantisation from the model and for frozen parameter blocks.

Loaded by python_golden_model.py (see load_extension_cases there); the C++
counterparts are tests/test_quantisation.cpp and tests/test_frozen_blocks.cpp,
and doc/quantisation.md describes the semantics.

int8 with quantisation parameters from the model
------------------------------------------------

Every tensor has a scale and a zero point: an element q stands for the real
number (q - zero_point) * scale. Weights have a scale per layer or per output
channel and no zero point; the bias of such a layer is float32.

- Linear and Conv2d accumulate (x_q - zero_point) * w_q over their taps as
  integers (a padded position is the real number 0: no tap). The float32 value
  acc * input_scale * weight_scale + bias gets the fused activation and is
  quantised with the scale and zero point of the output.
- Every other layer decodes its input, computes in float32 in the order of the
  runtime, and quantises its result.
- Quantising is clamp(round(value / scale) + zero_point, -128, 127): the
  division in float32, an exact half rounded away from zero, the zero point
  added after the rounding.

This module is written independently of the runtime: plain loops over Python
integers, and float32 arithmetic emulated with correctly rounded float64
operations (f32()). A sum, product, quotient or square root of float32 values
computed in float64 and rounded to float32 is the float32 result, so every
number of a layer without exp() or tanh() is exact and the C++ tests compare
the int8 values bit for bit. Where exp() or tanh() enter (Softmax, Sigmoid,
Tanh), this module takes the correctly rounded value and the runtime its own
functions (edgeist/runtime/math.hpp), which round otherwise in a small share of
cases; a value next to a rounding boundary would make the comparison depend on
that last bit, such a value raises Fragile, and the cases use data without one.
Adam's bias correction is formed as the runtime forms it (one_minus_power).

The models are described once, here: a case prints the quantisation parameters
it used (`quant`: input scale and zero point, then output scale and zero point
of every layer; `wscales`: for every layer with weight scales their number and
values), and the C++ tests put exactly these numbers into the model they build.
Parameters come from exact_params() with the seeds of the C++ test builder.

Frozen blocks do not change what a model computes; the frozen cases give the
results of models whose front layers are not trained, in fp32 (computed with
the base model, the frozen layers getting no gradients) and in int8.

Only the standard library is used, like in the base file.
"""

from __future__ import annotations

import functools
import math
import struct
from typing import Iterable

import python_golden_model as pgm

_FLOAT32 = struct.Struct("<f")

PARAM_SCALE = 1.0 / 64.0  # kTestParamScale: int8 parameters without weight scales
GRAD_SCALE = 1.0 / 64.0  # QuantizationConfig::gradient_scale
DEFAULT_ACT = (1.0 / 64.0, 0)  # QuantizationConfig::activation_scale, zero point 0
BN_EPS = 1.0e-5


class Fragile(Exception):
    """A value whose rounding could depend on the last bit of a C library function."""


def f32(value: float) -> float:
    """`value` rounded to float32 (round to nearest even), as a Python float."""
    return _FLOAT32.unpack(_FLOAT32.pack(value))[0]


def round_half_away(value: float) -> float:
    """std::round of a float32 value: |value| + 0.5 is exact in float64."""
    return math.copysign(math.floor(abs(value) + 0.5), value)


def quantize(value: float, scale: float, zero_point: int = 0, robust: bool = False) -> int:
    """clamp(round(value / scale) + zero_point, -128, 127), the division in float32.

    With `robust`, a quotient within 1e-3 of a half raises Fragile.
    """
    if not math.isfinite(value):
        return max(-128, min(127, zero_point))
    quotient = f32(value / scale)
    if robust and abs(abs(quotient) - math.floor(abs(quotient)) - 0.5) < 1.0e-3:
        raise Fragile(f"{value} / {scale} is next to a rounding boundary")
    return int(max(-128.0, min(127.0, round_half_away(quotient) + zero_point)))


def dequantize(q: int, scale: float, zero_point: int = 0) -> float:
    return f32((q - zero_point) * scale)


# --- Float32 versions of the activation functions (runtime/src/activations.cpp) ----------------


def relu6_f32(x: float) -> float:
    return (x if x < 6.0 else 6.0) if x > 0.0 else 0.0


def activation_f32(kind: str | None, x: float) -> tuple[float, bool]:
    """Value of an activation in float32 and whether the C library computed it."""
    if kind is None:
        return x, False
    if kind == "relu":
        return (x if x > 0.0 else 0.0), False
    if kind == "relu6":
        return relu6_f32(x), False
    if kind == "hard_sigmoid":
        return f32(relu6_f32(f32(x + 3.0)) / 6.0), False
    if kind == "hard_swish":
        return f32(f32(x * relu6_f32(f32(x + 3.0))) / 6.0), False
    if kind == "sigmoid":
        if x >= 0.0:
            return f32(1.0 / f32(1.0 + f32(math.exp(-x)))), True
        e = f32(math.exp(x))
        return f32(e / f32(1.0 + e)), True
    if kind == "tanh":
        return f32(math.tanh(x)), True
    raise ValueError(kind)


ACTIVATION_KINDS = ("relu", "relu6", "sigmoid", "tanh", "hard_sigmoid", "hard_swish")

# --- Model description ---------------------------------------------------------------------------
#
# A layer is a dict made by one of the functions below. Options of every layer:
#
#   out=(scale, zero_point)   quantisation of its output tensor (default: DEFAULT_ACT)
#   after=[...]               the layers it reads (default: the layer before it; add() names two)
#
# and of linear() and conv():
#
#   act="relu6"               fused activation
#   wscales=[...]             weight scales, one or one per output channel; the bias is then float32
#   frozen=True               the parameter blocks lie in the model image (does not change any result)


def linear(n_in: int, n_out: int, **options) -> dict:
    return dict(type="linear", **{"in": n_in}, out_features=n_out, **options)


def conv(cin: int, cout: int, h: int, w: int, k: int, pad: int, stride: int, **options) -> dict:
    return dict(type="conv2d", cin=cin, cout=cout, h=h, w_in=w, k=k, pad=pad, stride=stride, **options)


def maxpool(c: int, h: int, w: int, k: int, stride: int, pad: int = 0, **options) -> dict:
    return dict(type="maxpool2d", c=c, h=h, w_in=w, k=k, stride=stride, pad=pad, **options)


def avgpool2d(c: int, h: int, w: int, oh: int, ow: int, **options) -> dict:
    return dict(type="avgpool2d", c=c, h=h, w_in=w, oh=oh, ow=ow, **options)


def avgpool1d(c: int, n_in: int, n_out: int, **options) -> dict:
    return dict(type="avgpool1d", c=c, n_in=n_in, n_out=n_out, **options)


def unary(kind: str, n: int, **options) -> dict:
    """relu, relu6, sigmoid, tanh, hard_sigmoid, hard_swish, flatten, softmax, dropout (inference)."""
    return dict(type=kind, n=n, **options)


def batchnorm(channels: int, per_channel: int = 1, **options) -> dict:
    return dict(type="batchnorm", c=channels, per=per_channel, **options)


def add(n: int, first: int, second: int, **options) -> dict:
    return dict(type="add", n=n, after=[first, second], **options)


def conv_out(size: int, layer: dict) -> int:
    dilation = layer.get("dilation", 1)
    return (size + 2 * layer["pad"] - dilation * (layer["k"] - 1) - 1) // layer["stride"] + 1


def output_elements(layer: dict) -> int:
    kind = layer["type"]
    if kind == "linear":
        return layer["out_features"]
    if kind == "conv2d":
        return layer["cout"] * conv_out(layer["h"], layer) * conv_out(layer["w_in"], layer)
    if kind == "maxpool2d":
        return layer["c"] * pool_out(layer["h"], layer) * pool_out(layer["w_in"], layer)
    if kind == "avgpool2d":
        return layer["c"] * layer["oh"] * layer["ow"]
    if kind == "avgpool1d":
        return layer["c"] * layer["n_out"]
    if kind == "batchnorm":
        return layer["c"] * layer["per"]
    return layer["n"]


def input_elements(layer: dict) -> int:
    kind = layer["type"]
    if kind == "linear":
        return layer["in"]
    if kind == "conv2d":
        return layer["cin"] * layer["h"] * layer["w_in"]
    if kind == "maxpool2d" or kind == "avgpool2d":
        return layer["c"] * layer["h"] * layer["w_in"]
    if kind == "avgpool1d":
        return layer["c"] * layer["n_in"]
    if kind == "batchnorm":
        return layer["c"] * layer["per"]
    return layer["n"]


def pool_out(size: int, layer: dict) -> int:
    return (size + 2 * layer["pad"] - layer["k"]) // layer["stride"] + 1


def make_model(spec: list[dict], input_quant: tuple[float, int] | None = None) -> dict:
    """Layers with parameters, quantisation parameters as float32 values, and resolved inputs.

    Parameter blocks get the seeds of the C++ test builder: two per layer with parameters, in
    layer order. Real-valued parameters are exact_params(); "wq" holds the int8 weights as the
    builder stores them (quantised with the weight scale of their row, or with PARAM_SCALE).
    """
    layers: list[dict] = []
    seed = 1
    for index, item in enumerate(spec):
        layer = dict(item)
        scale, zero_point = layer.get("out", DEFAULT_ACT)
        layer["out"] = (f32(scale), zero_point)
        layer["inputs"] = list(layer.get("after", [index - 1]))
        kind = layer["type"]
        if kind in ("linear", "conv2d"):
            rows = layer["out_features"] if kind == "linear" else layer["cout"]
            groups = layer.get("groups", 1)
            per_row = layer["in"] if kind == "linear" else (layer["cin"] // groups) * layer["k"] * layer["k"]
            layer["w"] = pgm.exact_params(rows * per_row, seed)
            layer["b"] = pgm.exact_params(rows, seed + 1)
            seed += 2
            scales = [f32(s) for s in layer.get("wscales", [])]
            if len(scales) not in (0, 1, rows):
                raise SystemExit("golden_quant: weight scales must be one value or one per output channel")
            layer["wscales"] = scales
            row_scale = [(scales[0] if len(scales) == 1 else scales[r]) if scales else PARAM_SCALE for r in range(rows)]
            layer["row_scale"] = row_scale
            layer["wq"] = [quantize(v, row_scale[i // per_row]) for i, v in enumerate(layer["w"])]
            layer["per_row"] = per_row
        elif kind == "batchnorm":
            c = layer["c"]
            layer["w"] = pgm.exact_params(2 * c, seed)  # gamma, running mean
            bias = pgm.exact_params(2 * c, seed + 1)  # beta, running variance
            layer["b"] = bias[:c] + [abs(v) + 0.5 for v in bias[c:]]
            seed += 2
        layers.append(layer)
    scale, zero_point = input_quant if input_quant is not None else DEFAULT_ACT
    return {"layers": layers, "input": (f32(scale), zero_point), "input_given": input_quant is not None}


def quant_values(model: dict) -> dict[str, list[float]]:
    """What the C++ tests put into the model: `quant` and `wscales` (see the module text)."""
    quant = [model["input"][0] if model["input_given"] else 0.0, float(model["input"][1])]
    wscales: list[float] = []
    for index, layer in enumerate(model["layers"]):
        given = "out" in model["spec"][index] if "spec" in model else True
        quant += [layer["out"][0] if given else 0.0, float(layer["out"][1])]
        if layer["type"] in ("linear", "conv2d"):
            wscales += [float(len(layer["wscales"]))] + layer["wscales"]
    return {"quant": quant, "wscales": wscales}


def model_from(spec: list[dict], input_quant: tuple[float, int] | None = None) -> dict:
    model = make_model(spec, input_quant)
    model["spec"] = spec
    return model


# --- int8 execution --------------------------------------------------------------------------------


def bias_value(layer: dict, row: int) -> float:
    """The bias of a row as the runtime reads it: float32, or int8 with the bias scale."""
    if layer["wscales"] or layer.get("float_bias"):
        return f32(layer["b"][row])
    return dequantize(quantize(layer["b"][row], PARAM_SCALE), PARAM_SCALE)


def weighted_output(layer: dict, row: int, acc_q: int, in_scale: float, out: tuple[float, int]) -> int:
    """The one conversion of an integer accumulator into an output value."""
    value = f32(f32(f32(f32(float(acc_q)) * in_scale) * layer["row_scale"][row]) + bias_value(layer, row))
    value, library = activation_f32(layer.get("act"), value)
    return quantize(value, out[0], out[1], robust=library)


def layer_int8(layer: dict, inputs: list[tuple[list[int], tuple[float, int]]]) -> list[int]:
    """One layer on int8 tensors; `inputs` holds (values, (scale, zero point)) per input."""
    kind = layer["type"]
    x, (in_scale, in_zero) = inputs[0]
    out = layer["out"]
    if len(x) != input_elements(layer):
        raise SystemExit(f"golden_quant: a {kind} layer got {len(x)} elements instead of {input_elements(layer)}")
    if kind == "linear":
        n_in = layer["in"]
        result = []
        for row in range(layer["out_features"]):
            acc = sum((x[i] - in_zero) * layer["wq"][row * n_in + i] for i in range(n_in))
            result.append(weighted_output(layer, row, acc, in_scale, out))
        return result
    if kind == "conv2d":
        cin, cout, h, w, k = layer["cin"], layer["cout"], layer["h"], layer["w_in"], layer["k"]
        pad, stride = layer["pad"], layer["stride"]
        groups, dilation = layer.get("groups", 1), layer.get("dilation", 1)
        cin_g, cout_g = cin // groups, cout // groups
        oh, ow = conv_out(h, layer), conv_out(w, layer)
        result = []
        for oc in range(cout):
            first_ic = (oc // cout_g) * cin_g
            for oy in range(oh):
                for ox in range(ow):
                    acc = 0
                    for icg in range(cin_g):
                        for ky in range(k):
                            iy = oy * stride + ky * dilation - pad
                            if iy < 0 or iy >= h:
                                continue
                            for kx in range(k):
                                ix = ox * stride + kx * dilation - pad
                                if ix < 0 or ix >= w:
                                    continue  # padding is the real number 0: no tap
                                acc += (x[((first_ic + icg) * h + iy) * w + ix] - in_zero) * layer["wq"][((oc * cin_g + icg) * k + ky) * k + kx]
                    result.append(weighted_output(layer, oc, acc, in_scale, out))
        return result

    real = [dequantize(q, in_scale, in_zero) for q in x]
    library = False
    if kind in ACTIVATION_KINDS:
        values = []
        for v in real:
            value, used = activation_f32(kind, v)
            library = library or used
            values.append(value)
    elif kind in ("flatten", "dropout"):
        values = real
    elif kind == "softmax":
        top = max(real)
        exps = [f32(math.exp(f32(v - top))) for v in real]
        total = 0.0
        for e in exps:
            total = f32(total + e)
        values = [f32(e / total) for e in exps]
        library = True
    elif kind == "maxpool2d":
        c, h, w, k, stride, pad = layer["c"], layer["h"], layer["w_in"], layer["k"], layer["stride"], layer["pad"]
        values = []
        for ch in range(c):
            for oy in range(pool_out(h, layer)):
                for ox in range(pool_out(w, layer)):
                    window = [real[(ch * h + iy) * w + ix]
                              for iy in range(oy * stride - pad, oy * stride - pad + k) if 0 <= iy < h
                              for ix in range(ox * stride - pad, ox * stride - pad + k) if 0 <= ix < w]
                    values.append(max(window))  # a padded position never wins
    elif kind == "avgpool2d":
        c, h, w, oh, ow = layer["c"], layer["h"], layer["w_in"], layer["oh"], layer["ow"]
        values = []
        for ch in range(c):
            for oy in range(oh):
                y0, y1 = (oy * h) // oh, -((-(oy + 1) * h) // oh)
                for ox in range(ow):
                    x0, x1 = (ox * w) // ow, -((-(ox + 1) * w) // ow)
                    total = 0.0
                    for iy in range(y0, y1):
                        for ix in range(x0, x1):
                            total = f32(total + real[(ch * h + iy) * w + ix])
                    values.append(f32(total / float((y1 - y0) * (x1 - x0))))
    elif kind == "avgpool1d":
        c, n_in, n_out = layer["c"], layer["n_in"], layer["n_out"]
        values = []
        for ch in range(c):
            for o in range(n_out):
                x0, x1 = (o * n_in) // n_out, -((-(o + 1) * n_in) // n_out)
                total = 0.0
                for i in range(x0, x1):
                    total = f32(total + real[ch * n_in + i])
                values.append(f32(total / float(x1 - x0)))
    elif kind == "batchnorm":
        # int8 parameters with the scales of QuantizationConfig: gamma and mean with the weight
        # scale, beta and variance with the bias scale. (x - mean) * inv * gamma + beta.
        c, per = layer["c"], layer["per"]
        stored = lambda v: dequantize(quantize(v, PARAM_SCALE), PARAM_SCALE)
        values = []
        for ch in range(c):
            gamma, mean = stored(layer["w"][ch]), stored(layer["w"][c + ch])
            beta, variance = stored(layer["b"][ch]), stored(layer["b"][c + ch])
            inv = f32(1.0 / f32(math.sqrt(f32(variance + f32(BN_EPS)))))
            for s in range(per):
                values.append(f32(f32(f32(f32(real[ch * per + s] - mean) * inv) * gamma) + beta))
    elif kind == "add":
        y, (second_scale, second_zero) = inputs[1]
        values = []
        for a, q in zip(real, y):
            value, used = activation_f32(layer.get("act"), f32(a + dequantize(q, second_scale, second_zero)))
            library = library or used
            values.append(value)
    else:
        raise ValueError(kind)
    return [quantize(v, out[0], out[1], robust=library) for v in values]


def run_int8(model: dict, input_q: list[int]) -> list[list[int]]:
    """The int8 output of every layer for an already quantised model input."""
    tensors: list[list[int]] = []
    for layer in model["layers"]:
        sources = [(input_q, model["input"]) if s < 0 else (tensors[s], model["layers"][s]["out"]) for s in layer["inputs"]]
        tensors.append(layer_int8(layer, sources))
    return tensors


def quantize_input(model: dict, x: list[float]) -> list[int]:
    return [quantize(f32(v), model["input"][0], model["input"][1]) for v in x]


def model_output(model: dict, tensors: list[list[int]]) -> list[float]:
    scale, zero_point = model["layers"][-1]["out"]
    return [dequantize(q, scale, zero_point) for q in tensors[-1]]


def inference_case(model: dict, samples: int, input_factor: float = 1.0) -> dict[str, Iterable[float] | float]:
    """`quant`, `wscales`, the int8 trace of `samples` inputs (layer after layer) and the outputs."""
    n_in = input_elements(model["layers"][0])
    out = quant_values(model)
    trace: list[float] = []
    outputs: list[float] = []
    inputs_q: list[float] = []
    for sample in range(samples):
        x = [input_factor * v for v in pgm.exact_inputs(n_in, sample)]
        input_q = quantize_input(model, x)
        tensors = run_int8(model, input_q)
        inputs_q += input_q
        for tensor in tensors:
            trace += tensor
        outputs += model_output(model, tensors)
    out.update({"input_factor": input_factor, "input_q": inputs_q, "trace": trace, "output": outputs})
    return out


# --- The models ---------------------------------------------------------------------------------------

# A MobileNetV1-style stack: 3x3 stem with stride 2, depthwise 3x3, pointwise 1x1, each with a fused
# ReLU6 and scales that reach its upper bound; max pooling with padding, global average pooling,
# Flatten, Dropout, a classifier and Softmax. Per-channel scales on the stem and the depthwise
# layer, one scale on the pointwise layer and the classifier; every tensor has a zero point.
MOBILE_INPUT = (1.0 / 100.0, 7)
MOBILE = [
    conv(2, 4, 7, 6, 3, 1, 2, act="relu6", wscales=[1 / 90, 1 / 120, 1 / 150, 1 / 200], out=(6 / 255, -128)),  # -> 4 x 4 x 3
    conv(4, 4, 4, 3, 3, 1, 1, groups=4, act="relu6", wscales=[1 / 70, 1 / 100, 1 / 130, 1 / 160], out=(6 / 255, -128)),
    conv(4, 6, 4, 3, 1, 0, 1, act="relu6", wscales=[1 / 110], out=(0.02, -128)),  # -> 6 x 4 x 3
    maxpool(6, 4, 3, 3, 2, pad=1, out=(0.02, -128)),  # -> 6 x 2 x 2
    avgpool2d(6, 2, 2, 1, 1, out=(0.015, -100)),
    unary("flatten", 6, out=(0.015, -100)),
    unary("dropout", 6, out=(0.015, -100)),
    linear(6, 3, wscales=[1 / 150], out=(0.03, 11)),
    unary("softmax", 3, out=(1 / 256, -128)),
]

# Every standalone activation, once with the scale and zero point of its input (the integer
# shortcut of ReLU and ReLU6) and once with others; BatchNorm; pooling over a vector; a Flatten
# and a Dropout that convert between two scales.
ACTIVATION_INPUT = (1.0 / 50.0, -3)
ACTIVATIONS = [
    linear(6, 8, wscales=[1 / 80], out=(0.04, 5)),
    unary("relu", 8, out=(0.04, 5)),
    unary("relu6", 8, out=(0.025, -128)),
    linear(8, 8, wscales=[1 / 60, 1 / 75, 1 / 90, 1 / 105, 1 / 120, 1 / 135, 1 / 150, 1 / 165], out=(0.05, -20)),
    unary("relu6", 8, out=(0.05, -20)),
    unary("relu", 8, out=(0.03, -128)),
    batchnorm(8, out=(0.06, 3)),
    unary("hard_swish", 8, out=(0.05, -9)),
    unary("flatten", 8, out=(0.07, 14)),
    linear(8, 6, act="hard_sigmoid", wscales=[1 / 100], out=(1 / 255, -128)),
    unary("dropout", 6, out=(1 / 200, -100)),
    unary("hard_sigmoid", 6, out=(1 / 255, -128)),
    avgpool1d(2, 3, 2, out=(1 / 300, -110)),
    linear(4, 4, wscales=[1 / 64], out=(0.01, 2)),
    unary("tanh", 4, out=(1 / 127, 0)),
    linear(4, 4, wscales=[1 / 64], out=(0.01, -4)),
    unary("sigmoid", 4, out=(1 / 256, -128)),
]

# A residual block of convolutions: the Add reads two tensors with different scales and zero
# points and has a fused ReLU; a second Add reads one tensor with both inputs.
RESIDUAL_INPUT = (1.0 / 90.0, -12)
RESIDUAL = [
    conv(2, 4, 4, 4, 3, 1, 1, wscales=[1 / 100, 1 / 110, 1 / 120, 1 / 130], out=(0.03, 6)),
    conv(4, 8, 4, 4, 1, 0, 1, act="relu6", wscales=[1 / 90], out=(0.025, -128)),
    conv(8, 4, 4, 4, 3, 1, 1, groups=4, wscales=[1 / 140, 1 / 150, 1 / 160, 1 / 170], out=(0.045, -15)),
    add(64, 0, 2, act="relu", out=(0.05, -128)),
    add(64, 3, 3, out=(0.1, -128)),
    unary("flatten", 64, out=(0.1, -128)),
    linear(64, 3, wscales=[1 / 180], out=(0.2, 9)),
]

# Scales given for some tensors and layers only; the rest uses QuantizationConfig. The bias of
# layer 2 is float32 although its weights have no scale of their own.
PARTIAL = [
    linear(5, 6, out=(0.03, 4)),
    unary("relu", 6),
    dict(linear(6, 6, act="relu6"), float_bias=True),
    linear(6, 4, wscales=[1 / 96]),
    unary("relu", 4, out=(0.02, -128)),
    linear(4, 3),
]

# Saturation: large inputs drive the sums of a convolution beyond both ends of the int8 range,
# a standalone ReLU6 to its bound 6 inside the int8 range (once with the scale of its input, the
# integer shortcut, and once with another), an Add and a Linear layer beyond the range, and a
# fused ReLU6 to 6, stored as 127.
SATURATION_INPUT = (1.0 / 10.0, 0)
SATURATION_FACTOR = 8.0
SATURATION = [
    conv(2, 4, 5, 5, 3, 1, 1, wscales=[1 / 100], out=(0.05, -20)),
    unary("relu6", 100, out=(0.05, -20)),
    unary("relu6", 100, after=[0], out=(0.05, -100)),
    add(100, 1, 2, out=(0.05, 0)),
    conv(4, 4, 5, 5, 3, 1, 1, groups=2, act="relu6", wscales=[1 / 90, 1 / 100, 1 / 110, 1 / 120], out=(6 / 255, -128)),
    unary("flatten", 100, out=(6 / 255, -128)),
    linear(100, 4, wscales=[1 / 127], out=(0.01, 0)),
]
SATURATION_REACHED = {0: (127, -128), 1: (100, -20), 2: (20, -100), 3: (127,), 4: (127, -128), 6: (127, -128)}

# For inference_u8: the input scale is the real value of one pixel step, the zero point -128.
U8_INPUT = (1.0 / 255.0, -128)
U8_MODEL = [
    conv(1, 3, 6, 6, 3, 1, 2, act="relu", wscales=[1 / 127, 1 / 100, 1 / 80], out=(0.01, -128)),  # -> 3 x 3 x 3
    maxpool(3, 3, 3, 2, 1, out=(0.01, -128)),  # -> 3 x 2 x 2
    unary("flatten", 12, out=(0.01, -128)),
    linear(12, 4, wscales=[1 / 127], out=(0.02, -5)),
]


def pixels(count: int, sample: int) -> list[int]:
    return [(i * 37 + sample * 101 + 11) % 256 for i in range(count)]


def case_quant_mobilenet() -> dict[str, Iterable[float] | float]:
    out = inference_case(model_from(MOBILE, MOBILE_INPUT), 3)
    # Inputs three times as large drive ReLU6 and the int8 range into saturation.
    wide = inference_case(model_from(MOBILE, MOBILE_INPUT), 2, 3.0)
    out.update({"wide_" + key: value for key, value in wide.items() if key in ("input_factor", "input_q", "trace", "output")})
    return out


def case_quant_saturation() -> dict[str, Iterable[float] | float]:
    model = model_from(SATURATION, SATURATION_INPUT)
    out = inference_case(model, 3, SATURATION_FACTOR)
    sizes = [output_elements(layer) for layer in model["layers"]]
    per_sample = sum(sizes)
    seen = [set() for _ in sizes]
    for sample in range(3):
        offset = sample * per_sample
        for index, size in enumerate(sizes):
            seen[index].update(out["trace"][offset:offset + size])
            offset += size
    for index, values in SATURATION_REACHED.items():
        if not all(value in seen[index] for value in values):
            raise SystemExit(f"golden_quant: layer {index} of the saturation model does not reach {values}")
    if max(seen[1]) != 100 or max(seen[2]) != 20:
        raise SystemExit("golden_quant: a ReLU6 exceeds the stored value of 6")
    return out


def case_quant_activations() -> dict[str, Iterable[float] | float]:
    return inference_case(model_from(ACTIVATIONS, ACTIVATION_INPUT), 3)


def case_quant_residual() -> dict[str, Iterable[float] | float]:
    return inference_case(model_from(RESIDUAL, RESIDUAL_INPUT), 3)


def case_quant_partial() -> dict[str, Iterable[float] | float]:
    return inference_case(model_from(PARTIAL), 3)


def case_quant_inference_u8() -> dict[str, Iterable[float] | float]:
    model = model_from(U8_MODEL, U8_INPUT)
    scale, zero_point = model["input"]
    for pixel in range(256):
        # inference_u8(pixel) is inference(pixel * inputScale): the float input quantises to pixel + zero point.
        if quantize(f32(float(pixel) * scale), scale, zero_point) != max(-128, min(127, pixel + zero_point)):
            raise SystemExit("golden_quant: a pixel does not survive the float input")
    out = quant_values(model)
    trace: list[float] = []
    outputs: list[float] = []
    values: list[float] = []
    for sample in range(3):
        p = pixels(36, sample)
        tensors = run_int8(model, [max(-128, min(127, v + zero_point)) for v in p])
        values += p
        for tensor in tensors:
            trace += tensor
        outputs += model_output(model, tensors)
    out.update({"pixels": values, "trace": trace, "output": outputs})
    return out


# --- Training the head of a quantised model ------------------------------------------------------------
#
# LastLayerTraining with int8 as training data type: the last layer with parameters is a Linear
# layer with int8 weights (one scale, or one per row) and a float32 bias. A step, as the runtime
# does it:
#
#   forward in int8; the loss and its gradient in float32 on the decoded output;
#   every gradient that is stored is rounded to the gradient scale (1/64, clamped like an int8);
#   grad_bias[o] += g[o], grad_weights[o][i] += g[o] * x[i] with x the decoded input of the head;
#   after `batch` samples: w = q * scale, optimizer step in float32 on the mean gradient,
#   q = quantize(w, scale); the bias is updated as a float32 number.


def gradient_precision(values: list[float]) -> list[float]:
    return [dequantize(quantize(v, f32(GRAD_SCALE)), f32(GRAD_SCALE)) for v in values]


def one_minus_power(base: float, n: int) -> float:
    """1 - base^n as edgeist::math::one_minus_power: base^n by repeated squaring in float64 and the
    difference in float64 (Python's floats), for the caller to round once to float32."""
    power, square = 1.0, float(base)
    while n:
        if n & 1:
            power *= square
        n >>= 1
        if n:
            square *= square
    return 1.0 - power


class HeadOptimizer:
    """SGD, Momentum and Adam of ModelRuntime::apply_typed_optimizer in float32."""

    def __init__(self, kind: str, lr: float, count: int) -> None:
        self.kind, self.lr = kind, f32(lr)
        self.momentum, self.beta1, self.beta2, self.eps = f32(0.9), f32(0.9), f32(0.999), f32(1.0e-8)
        self.m = [0.0] * count
        self.v = [0.0] * count
        # Every step is exact float32 arithmetic; Adam's bias correction is formed as the runtime forms
        # it (one_minus_power), no longer with the C library's powf.
        self.fragile = False

    def step(self, index: int, param: float, grad: float, timestep: int) -> float:
        if self.kind == "sgd":
            return f32(param - f32(self.lr * grad))
        if self.kind == "momentum":
            self.m[index] = f32(f32(self.momentum * self.m[index]) + grad)
            return f32(param - f32(self.lr * self.m[index]))
        b1c = f32(one_minus_power(self.beta1, timestep))
        b2c = f32(one_minus_power(self.beta2, timestep))
        self.m[index] = f32(f32(self.beta1 * self.m[index]) + f32(f32(1.0 - self.beta1) * grad))
        self.v[index] = f32(f32(self.beta2 * self.v[index]) + f32(f32(f32(1.0 - self.beta2) * grad) * grad))
        step = f32(f32(self.lr * f32(self.m[index] / b1c)) / f32(f32(math.sqrt(f32(self.v[index] / b2c))) + self.eps))
        return f32(param - step)


def head_training(model: dict, loss: str, optimizer_kind: str, lr: float, batch: int, samples: int,
                  from_pixels: bool = False) -> dict[str, Iterable[float] | float]:
    """Trains the last Linear layer; returns losses, its int8 weights and float32 bias, and the output for sample 0.

    With from_pixels the samples are 8-bit values (train_sample_u8): pixel p enters the input tensor as
    clamp(p + zero point), with no float value in between.
    """
    layers = model["layers"]
    head_index = max(i for i, layer in enumerate(layers) if layer["type"] == "linear")
    head = layers[head_index]
    if not head["wscales"] or any("w" in layer for layer in layers[head_index + 1:]):
        raise SystemExit("golden_quant: the head must be the last layer with parameters and have weight scales")
    if loss == "ce" and (head_index != len(layers) - 2 or layers[-1]["type"] != "softmax"):
        raise SystemExit("golden_quant: cross entropy needs a Softmax behind the head")
    if loss == "mse" and head_index != len(layers) - 1:
        raise SystemExit("golden_quant: the MSE case ends with the head")
    n_in, n_out = head["in"], head["out_features"]
    n_model_in = input_elements(layers[0])
    bias = [f32(v) for v in head["b"]]
    head["b"] = bias  # bias_value() reads the float32 bias from here
    optimizer = HeadOptimizer(optimizer_kind, lr, n_out * n_in + n_out)
    losses: list[float] = []
    timestep = 0  # number of the optimizer step, from 1 (ModelRuntime::apply_updates)
    in_zero = model["input"][1]

    def model_input(sample: int) -> list[int]:
        if from_pixels:
            return [max(-128, min(127, p + in_zero)) for p in pixels(n_model_in, sample)]
        return quantize_input(model, pgm.exact_inputs(n_model_in, sample))

    for start in range(0, samples, batch):
        count = min(batch, samples - start)
        grad_w = [0.0] * (n_out * n_in)
        grad_b = [0.0] * n_out
        for sample in range(start, start + count):
            tensors = run_int8(model, model_input(sample))
            prediction = model_output(model, tensors)
            target = pgm.exact_targets(len(prediction), sample, "one_hot" if loss == "ce" else "regression")
            losses.append(pgm.loss_value(loss, prediction, target))
            if loss == "ce":  # fused with the Softmax: p - t at its input
                g = [f32(p - t) for p, t in zip(prediction, target)]
            else:
                factor = f32(2.0 / float(len(prediction)))
                g = [f32(factor * f32(p - t)) for p, t in zip(prediction, target)]
            g = gradient_precision(g)
            source = head["inputs"][0]
            x_q, (x_scale, x_zero) = (tensors[source], layers[source]["out"])
            x = [dequantize(q, x_scale, x_zero) for q in x_q]
            for o in range(n_out):
                grad_b[o] = f32(grad_b[o] + g[o])
                for i in range(n_in):
                    grad_w[o * n_in + i] = f32(grad_w[o * n_in + i] + f32(g[o] * x[i]))
            grad_w = gradient_precision(grad_w)
            grad_b = gradient_precision(grad_b)
        timestep += 1
        mean = f32(1.0 / float(count))
        for index in range(n_out * n_in):
            scale = head["row_scale"][index // n_in]
            param = optimizer.step(index, f32(float(head["wq"][index]) * scale), f32(grad_w[index] * mean), timestep)
            head["wq"][index] = quantize(param, scale, 0, robust=optimizer.fragile)
        for o in range(n_out):
            bias[o] = optimizer.step(n_out * n_in + o, bias[o], f32(grad_b[o] * mean), timestep)
    tensors = run_int8(model, model_input(0))
    out = quant_values(model)
    out.update({"losses": losses, "head_weights_q": head["wq"], "head_bias": bias, "final_output_q": tensors[-1],
                "final_output": model_output(model, tensors)})
    if from_pixels:
        out["pixels"] = [p for sample in range(samples) for p in pixels(n_model_in, sample)]
    return out


# The feature extractor of the head cases; its parameter blocks are frozen in the frozen cases.
HEAD_INPUT = (1.0 / 100.0, 7)
HEAD_FEATURES = [
    conv(2, 4, 5, 5, 3, 1, 2, act="relu6", wscales=[1 / 90, 1 / 120, 1 / 150, 1 / 200], out=(0.02, -128), frozen=True),  # -> 4 x 3 x 3
    conv(4, 4, 3, 3, 3, 1, 1, groups=4, act="relu6", wscales=[1 / 100], out=(0.02, -128), frozen=True),
    avgpool2d(4, 3, 3, 1, 1, out=(0.01, -128)),
    unary("flatten", 4, out=(0.01, -128)),
]
HEAD_CE = HEAD_FEATURES + [linear(4, 3, wscales=[1 / 127], out=(0.03, 3)), unary("softmax", 3, out=(1 / 256, -128))]
HEAD_MSE = HEAD_FEATURES + [linear(4, 3, wscales=[1 / 100, 1 / 127, 1 / 150], out=(0.02, -6))]
HEAD_SAMPLES = 6
HEAD_BATCH = 2


def head_case(spec: list[dict], loss: str, optimizer: str) -> dict[str, Iterable[float] | float]:
    return head_training(model_from(spec, HEAD_INPUT), loss, optimizer, 0.05 if optimizer != "adam" else 0.02, HEAD_BATCH, HEAD_SAMPLES)


def train_u8_case(optimizer: str) -> dict[str, Iterable[float] | float]:
    """The head trained on 8-bit samples (ModelRuntime::train_sample_u8): the input scale of an image, 1/255 and -128."""
    model = model_from(HEAD_CE, U8_INPUT)
    scale, zero_point = model["input"]
    for pixel in range(256):
        # train_sample_u8(pixel) is train_sample(pixel * inputScale): the float input quantises to pixel + zero point.
        if quantize(f32(float(pixel) * scale), scale, zero_point) != max(-128, min(127, pixel + zero_point)):
            raise SystemExit("golden_quant: a pixel does not survive the float input")
    return head_training(model, "ce", optimizer, 0.05 if optimizer != "adam" else 0.02, HEAD_BATCH, HEAD_SAMPLES, from_pixels=True)


# --- Frozen blocks in fp32 -----------------------------------------------------------------------------
#
# Computed with the base model: a frozen layer gets no parameter gradients (None) and is not
# updated, but passes the gradient on to the layers in front of it.

FROZEN_HEAD = [("conv2d", 1, 2, 6, 6, 3, 0, 1), ("relu", 32), ("maxpool2d", 2, 4, 4, 2, 2), ("flatten", 8), ("linear", 8, 6), ("relu", 6),
               ("linear", 6, 3), ("softmax", 3)]
FROZEN_HEAD_TRAINED = (6,)
FROZEN_MIDDLE = [("linear", 6, 8), ("relu", 8), ("linear", 8, 6, "tanh"), ("linear", 6, 4), ("softmax", 4)]
FROZEN_MIDDLE_TRAINED = (0, 3)
FROZEN_SAMPLES = 6
FROZEN_BATCH = 2


def frozen_training(spec: list[tuple], trained: tuple[int, ...], optimizer_kind: str) -> dict[str, Iterable[float] | float]:
    layers = pgm.make_net(spec)
    n_in = pgm.input_elements(spec)
    n_out = len(pgm.net_forward(layers, [0.0] * n_in)[0])
    samples = [(pgm.exact_inputs(n_in, s), pgm.exact_targets(n_out, s, "one_hot")) for s in range(FROZEN_SAMPLES)]
    optimizer = pgm.Optimizer(optimizer_kind, layers, 0.05 if optimizer_kind == "sgd" else 0.01)
    before = [list(layer["w"]) + list(layer["b"]) for layer in layers if "w" in layer]
    losses: list[float] = []
    input_gradients: list[float] = []
    for start in range(0, len(samples), FROZEN_BATCH):
        grads = [g if i in trained else None for i, g in enumerate(pgm.zero_grads(layers))]
        chunk = samples[start:start + FROZEN_BATCH]
        for x, target in chunk:
            pred, inputs, caches = pgm.net_forward(layers, x)
            losses.append(pgm.loss_value("ce", pred, target))
            g = pgm.loss_gradient("ce", pred, target)
            for li in range(len(layers) - 1, -1, -1):
                g = pgm.layer_backward(layers[li], inputs[li], g, caches[li], grads[li], li == len(layers) - 1)
            input_gradients += g
        optimizer.apply(layers, grads, len(chunk))
    after = [list(layer["w"]) + list(layer["b"]) for layer in layers if "w" in layer]
    with_params = [i for i, layer in enumerate(layers) if "w" in layer]
    for index, old, new in zip(with_params, before, after):
        if (old != new) != (index in trained):
            raise SystemExit("golden_quant: a frozen layer changed or a trained layer did not")
    final_output, _, _ = pgm.net_forward(layers, samples[0][0])
    return {"losses": losses, "final_trainable": [v for i in trained for v in layers[i]["w"] + layers[i]["b"]],
            "final_output": final_output, "input_gradients": input_gradients,
            "inference": [v for s in range(2) for v in pgm.net_forward(pgm.make_net(spec), samples[s][0])[0]]}


CASES = {
    "quant_mobilenet": case_quant_mobilenet,
    "quant_saturation": case_quant_saturation,
    "quant_activations": case_quant_activations,
    "quant_residual": case_quant_residual,
    "quant_partial": case_quant_partial,
    "quant_inference_u8": case_quant_inference_u8,
}
for _optimizer in ("sgd", "momentum", "adam"):
    CASES[f"quant_head_ce_{_optimizer}"] = functools.partial(head_case, HEAD_CE, "ce", _optimizer)
    CASES[f"quant_head_mse_{_optimizer}"] = functools.partial(head_case, HEAD_MSE, "mse", _optimizer)
for _optimizer in ("sgd", "adam"):
    CASES[f"quant_train_u8_{_optimizer}"] = functools.partial(train_u8_case, _optimizer)
    CASES[f"frozen_head_{_optimizer}"] = functools.partial(frozen_training, FROZEN_HEAD, FROZEN_HEAD_TRAINED, _optimizer)
    CASES[f"frozen_middle_{_optimizer}"] = functools.partial(frozen_training, FROZEN_MIDDLE, FROZEN_MIDDLE_TRAINED, _optimizer)
