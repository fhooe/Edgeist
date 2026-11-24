#!/usr/bin/env python3
"""Deterministic Python golden model used by the C++ unit tests.

The script intentionally uses only the standard library so CTest can execute it
inside lightweight devcontainers and embedded CI images. The C++ test executable asks this script for all cases in one process and each
unit test compares its own results against the corresponding Python-generated
golden data. Batching avoids repeated Python process startup in small
devcontainers while preserving Python-in-the-loop validation for every test
case.
"""

from __future__ import annotations

import argparse
import math
import struct
from typing import Iterable

ACT_SCALE = 1.0 / 64.0
WEIGHT_SCALE = 1.0 / 64.0
GRAD_SCALE = 1.0 / 64.0
BIAS_SCALE = 1.0 / 64.0


def fp16(value: float) -> float:
    return float(struct.unpack("<e", struct.pack("<e", float(value)))[0])


def qint8_raw(value: float, scale: float) -> int:
    if not math.isfinite(value) or not math.isfinite(scale) or scale <= 0.0:
        return 0
    q = round(value / scale)
    return int(max(-128, min(127, q)))


def int8(value: float, scale: float) -> float:
    return float(qint8_raw(value, scale)) * scale


def cast(value: float, dtype: str, scale: float) -> float:
    if dtype == "fp32":
        return float(value)
    if dtype == "fp16":
        return fp16(value)
    if dtype == "int8":
        return int8(value, scale)
    raise ValueError(dtype)


def emit(mapping: dict[str, Iterable[float] | float | int], prefix: str = "") -> None:
    for key, value in mapping.items():
        full_key = f"{prefix}{key}"
        if isinstance(value, (float, int)):
            print(f"{full_key}={float(value):.10g}")
        else:
            print(f"{full_key}=" + ",".join(f"{float(v):.10g}" for v in value))


def softmax(values: list[float]) -> list[float]:
    m = max(values)
    exps = [math.exp(v - m) for v in values]
    total = sum(exps)
    return [v / total for v in exps]


def linear(x: list[float], w: list[float], b: list[float], input_size: int, output_size: int, dtype: str = "fp32") -> list[float]:
    if dtype == "int8":
        xq = [qint8_raw(v, ACT_SCALE) for v in x]
        wq = [qint8_raw(v, WEIGHT_SCALE) for v in w]
        bq = [qint8_raw(v, BIAS_SCALE) for v in b]
        out: list[float] = []
        for row in range(output_size):
            acc_q = 0
            for col in range(input_size):
                acc_q += xq[col] * wq[row * input_size + col]
            acc = float(acc_q) * ACT_SCALE * WEIGHT_SCALE + float(bq[row]) * BIAS_SCALE
            out.append(int8(acc, ACT_SCALE))
        return out
    if dtype == "fp16":
        xh = [fp16(v) for v in x]
        wh = [fp16(v) for v in w]
        bh = [fp16(v) for v in b]
        out = []
        for row in range(output_size):
            acc = bh[row]
            for col in range(input_size):
                acc += xh[col] * wh[row * input_size + col]
            out.append(fp16(acc))
        return out
    out = []
    for row in range(output_size):
        acc = b[row]
        for col in range(input_size):
            acc += x[col] * w[row * input_size + col]
        out.append(acc)
    return out


def relu(x: list[float], dtype: str = "fp32") -> list[float]:
    out = [v if v > 0.0 else 0.0 for v in x]
    return [cast(v, dtype, ACT_SCALE) for v in out] if dtype != "fp32" else out


def conv2d() -> tuple[list[float], list[float], list[float], list[float]]:
    inp = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    weights = [1.0, 0.0, 0.0, -1.0]
    bias = [0.5]
    out: list[float] = []
    for oy in range(2):
        for ox in range(2):
            acc = bias[0]
            for ky in range(2):
                for kx in range(2):
                    acc += inp[(oy + ky) * 3 + ox + kx] * weights[ky * 2 + kx]
            out.append(acc)

    grad_out = [1.0, 1.0, 1.0, 1.0]
    grad_input = [0.0] * 9
    grad_weights = [0.0] * 4
    grad_bias = [sum(grad_out)]
    idx = 0
    for oy in range(2):
        for ox in range(2):
            go = grad_out[idx]
            idx += 1
            for ky in range(2):
                for kx in range(2):
                    iidx = (oy + ky) * 3 + ox + kx
                    widx = ky * 2 + kx
                    grad_input[iidx] += weights[widx] * go
                    grad_weights[widx] += inp[iidx] * go
    return out, grad_input, grad_weights, grad_bias


def batchnorm() -> tuple[list[float], list[float], list[float], list[float]]:
    inp = [1.0, 2.0, 3.0, 4.0]
    gamma = [2.0, 3.0]
    beta = [0.5, -0.5]
    mean = [1.5, 3.5]
    variance = [0.25, 0.25]
    eps = 1e-5
    out: list[float] = []
    grad_in: list[float] = []
    grad_gamma = [0.0, 0.0]
    grad_beta = [0.0, 0.0]
    for c in range(2):
        inv = 1.0 / math.sqrt(variance[c] + eps)
        for s in range(2):
            idx = c * 2 + s
            centered = inp[idx] - mean[c]
            out.append(centered * inv * gamma[c] + beta[c])
            grad_gamma[c] += centered * inv
            grad_beta[c] += 1.0
            grad_in.append(gamma[c] * inv)
    return out, grad_in, grad_gamma, grad_beta


NETWORK_INITIAL = [
    0.2, -0.1, -0.3, 0.4, 0.1, 0.2, 0.0, 0.1, -0.1,
    0.3, -0.2, 0.1, -0.4, 0.2, 0.5, 0.0, 0.0,
]
NETWORK_X = [0.6, -0.4]
NETWORK_Y = [1.0, 0.0]
NETWORK_LR = 0.05


def unpack_network(params: list[float]) -> tuple[list[float], list[float], list[float], list[float]]:
    w1 = params[0:6]
    b1 = params[6:9]
    w2 = params[9:15]
    b2 = params[15:17]
    return w1, b1, w2, b2


def network_forward(params: list[float], dtype: str = "fp32") -> tuple[list[float], list[list[float]]]:
    w1, b1, w2, b2 = unpack_network(params)
    z1 = linear(NETWORK_X, w1, b1, 2, 3, dtype)
    a1 = relu(z1, dtype)
    logits = linear(a1, w2, b2, 3, 2, dtype)
    probs = softmax(logits)
    return probs, [z1, a1, logits, probs]


def network_train(params: list[float], steps: int = 3, dtype: str = "fp32") -> tuple[list[float], list[float], list[float]]:
    params = list(params)
    losses: list[float] = []
    for _ in range(steps):
        w1, b1, w2, b2 = unpack_network(params)
        z1 = linear(NETWORK_X, w1, b1, 2, 3, dtype)
        a1 = relu(z1, dtype)
        logits = linear(a1, w2, b2, 3, 2, dtype)
        probs = softmax(logits)
        losses.append(-math.log(max(probs[0], 1e-7)))

        dz2 = [probs[i] - NETWORK_Y[i] for i in range(2)]
        if dtype != "fp32":
            dz2 = [cast(v, dtype, GRAD_SCALE) for v in dz2]
        dw2 = [0.0] * 6
        db2 = dz2[:]
        da1 = [0.0] * 3
        for o in range(2):
            for i in range(3):
                dw2[o * 3 + i] += dz2[o] * a1[i]
                da1[i] += w2[o * 3 + i] * dz2[o]
        dz1 = [da1[i] if z1[i] > 0.0 else 0.0 for i in range(3)]
        if dtype != "fp32":
            dz1 = [cast(v, dtype, GRAD_SCALE) for v in dz1]
        dw1 = [0.0] * 6
        db1 = dz1[:]
        for o in range(3):
            for i in range(2):
                dw1[o * 2 + i] += dz1[o] * NETWORK_X[i]

        grads = dw1 + db1 + dw2 + db2
        params = [p - NETWORK_LR * g for p, g in zip(params, grads)]
    final_output, _ = network_forward(params, dtype)
    return losses, params, final_output



# ---------------------------------------------------------------------------
# Generic reference network used by the loss, partition and distributed cases.
#
# Layers are plain dicts. Parameters and sample data come from small integer
# formulas whose results are exact multiples of 1/64, so the C++ tests can
# rebuild bit-identical float32 inputs without sharing a file.
# ---------------------------------------------------------------------------


def exact_params(count: int, seed: int) -> list[float]:
    return [float(((i * 37 + seed * 11 + 7) % 41) - 20) / 64.0 for i in range(count)]


def exact_inputs(count: int, sample: int) -> list[float]:
    return [float(((i * 29 + sample * 13 + 5) % 33) - 16) / 16.0 for i in range(count)]


def make_net(spec: list[tuple]) -> list[dict]:
    """Build layers from tuples; every parameter block gets its own seed.

    A "linear" or "conv2d" tuple may end with the name of a fused activation
    (a key of ACTIVATIONS), e.g. ("linear", 4, 6, "relu6"): the layer then
    applies that function to its result, like the `activation` field of a
    layout-3 layer header.

    A "conv2d" tuple is ("conv2d", cin, cout, h, w, k, pad, stride) with a
    square kernel and the same padding and stride in both directions. Behind
    that (and behind the fused activation, if there is one) it may carry a dict
    with "groups" and "dilation", e.g. ("conv2d", 8, 8, 5, 5, 3, 1, 1,
    {"groups": 8}) for a depthwise convolution; both default to 1. The weight
    block holds cout x (cin / groups) x k x k values.
    """
    layers: list[dict] = []
    seed = 1
    for item in spec:
        kind = item[0]
        if kind == "linear":
            _, n_in, n_out = item[:3]
            layers.append({"type": kind, "in": n_in, "out": n_out, "act": fused_activation(item, 3),
                           "w": exact_params(n_in * n_out, seed), "b": exact_params(n_out, seed + 1)})
            seed += 2
        elif kind == "conv2d":
            item, groups, dilation = conv2d_options(item)
            _, cin, cout, h, w, k, pad, stride = item[:8]
            oh = conv2d_output_size(h, k, pad, stride, dilation)
            ow = conv2d_output_size(w, k, pad, stride, dilation)
            layers.append({"type": kind, "cin": cin, "cout": cout, "h": h, "w_in": w, "k": k, "pad": pad,
                           "stride": stride, "oh": oh, "ow": ow, "groups": groups, "dilation": dilation,
                           "act": fused_activation(item, 8),
                           "w": exact_params(cout * (cin // groups) * k * k, seed), "b": exact_params(cout, seed + 1)})
            seed += 2
        elif kind == "maxpool2d":
            _, c, h, w, k, stride = item
            layers.append({"type": kind, "c": c, "h": h, "w_in": w, "k": k, "stride": stride,
                           "oh": (h - k) // stride + 1, "ow": (w - k) // stride + 1})
        elif kind == "dropout":
            layers.append({"type": kind, "n": item[1], "rate": item[2]})
        elif kind in ("softmax", "flatten") or kind in ACTIVATIONS:
            layers.append({"type": kind, "n": item[1]})
        else:
            raise ValueError(kind)
    return layers


def conv2d_options(item: tuple) -> tuple[tuple, int, int]:
    """Split the optional {"groups": g, "dilation": d} dict off the end of a "conv2d" tuple."""
    groups, dilation = 1, 1
    if isinstance(item[-1], dict):
        options = item[-1]
        item = item[:-1]
        if set(options) - {"groups", "dilation"}:
            raise ValueError(options)
        groups, dilation = options.get("groups", 1), options.get("dilation", 1)
    cin, cout = item[1], item[2]
    if groups < 1 or dilation < 1 or cin % groups != 0 or cout % groups != 0:
        raise ValueError(item)
    return item, groups, dilation


def conv2d_output_size(size: int, k: int, pad: int, stride: int, dilation: int = 1) -> int:
    """Output rows or columns of a convolution over `size` input rows or columns."""
    return (size + 2 * pad - dilation * (k - 1) - 1) // stride + 1


def fused_activation(item: tuple, position: int) -> str | None:
    """Name of the fused activation at the end of a layer tuple, or None."""
    if len(item) == position:
        return None
    if len(item) != position + 1 or item[position] not in ACTIVATIONS:
        raise ValueError(item)
    return item[position]


def net_trainable(layers: list[dict]) -> list[float]:
    """Trainable image order used by the C++ test builder: weights then bias, per layer."""
    out: list[float] = []
    for layer in layers:
        if "w" in layer:
            out += layer["w"] + layer["b"]
    return out


class DropoutRng:
    """Mirror of the runtime's LCG (dropout_layer.cpp)."""

    def __init__(self, seed: int = 0xC0FFEE) -> None:
        self.state = seed

    def next(self) -> float:
        self.state = (self.state * 1664525 + 1013904223) & 0xFFFFFFFF
        return float(self.state >> 8) * (1.0 / 16777216.0)


# ---------------------------------------------------------------------------
# Activation functions (runtime/include/edgeist/runtime/activations.hpp).
#
# ACTIVATIONS maps a layer kind to (f, f'), both written as functions of the
# input x. The runtime computes most derivatives from the output instead, so the
# two sides reach the same numbers in different ways.
#
# Convention at the kinks, as in the runtime: ReLU (0), ReLU6 (0 and 6) and
# HardSigmoid (-3 and 3) take the derivative of the flat side, 0. HardSwish
# uses its middle branch on the closed interval [-3, 3]: f'(-3) = -1/2 and
# f'(3) = 3/2.
# ---------------------------------------------------------------------------


def sigmoid(z: float) -> float:
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def relu_value(x: float) -> float:
    return x if x > 0.0 else 0.0


def relu6_value(x: float) -> float:
    return min(max(x, 0.0), 6.0)


def hard_sigmoid_value(x: float) -> float:
    return relu6_value(x + 3.0) / 6.0


def hard_swish_value(x: float) -> float:
    return x * relu6_value(x + 3.0) / 6.0


def relu_derivative(x: float) -> float:
    return 1.0 if x > 0.0 else 0.0


def relu6_derivative(x: float) -> float:
    return 1.0 if 0.0 < x < 6.0 else 0.0


def sigmoid_derivative(x: float) -> float:
    s = sigmoid(x)
    return s * (1.0 - s)


def tanh_derivative(x: float) -> float:
    t = math.tanh(x)
    return 1.0 - t * t


def hard_sigmoid_derivative(x: float) -> float:
    return 1.0 / 6.0 if -3.0 < x < 3.0 else 0.0


def hard_swish_derivative(x: float) -> float:
    if x < -3.0:
        return 0.0
    if x <= 3.0:
        return x / 3.0 + 0.5
    return 1.0


ACTIVATIONS = {
    "relu": (relu_value, relu_derivative),
    "relu6": (relu6_value, relu6_derivative),
    "sigmoid": (sigmoid, sigmoid_derivative),
    "tanh": (math.tanh, tanh_derivative),
    "hard_sigmoid": (hard_sigmoid_value, hard_sigmoid_derivative),
    "hard_swish": (hard_swish_value, hard_swish_derivative),
}


def activation_backward(kind: str, x: list[float], g: list[float]) -> list[float]:
    """g * f'(x); a zero derivative gives +0.0 whatever g is, as in the runtime."""
    derivative = ACTIVATIONS[kind][1]
    out: list[float] = []
    for xv, gv in zip(x, g):
        d = derivative(xv)
        out.append(gv * d if d != 0.0 else 0.0)
    return out


def layer_forward(layer: dict, x: list[float], cache: dict, rng: DropoutRng | None) -> list[float]:
    out = layer_forward_plain(layer, x, cache, rng)
    if layer.get("act"):
        # Fused activation: keep the value before it for the backward pass. (The runtime
        # keeps the output instead and computes the derivative from that.)
        cache["pre_activation"] = out
        out = [ACTIVATIONS[layer["act"]][0](v) for v in out]
    return out


def layer_forward_plain(layer: dict, x: list[float], cache: dict, rng: DropoutRng | None) -> list[float]:
    kind = layer["type"]
    if kind == "linear":
        return linear(x, layer["w"], layer["b"], layer["in"], layer["out"])
    if kind in ACTIVATIONS:
        return [ACTIVATIONS[kind][0](v) for v in x]
    if kind == "softmax":
        return softmax(x)
    if kind == "flatten":
        return list(x)
    if kind == "dropout":
        if rng is None:
            return list(x)
        scale = 1.0 / (1.0 - layer["rate"])
        mask = [rng.next() >= layer["rate"] for _ in x]
        cache["mask"] = mask
        return [v * scale if keep else 0.0 for v, keep in zip(x, mask)]
    if kind == "conv2d":
        # Output channel oc belongs to group oc // (cout / groups) and sees the cin / groups
        # input channels of that group, in ascending order (the accumulation order of the runtime).
        cin, cout, h, w, k = layer["cin"], layer["cout"], layer["h"], layer["w_in"], layer["k"]
        pad, stride, oh, ow = layer["pad"], layer["stride"], layer["oh"], layer["ow"]
        groups, dilation = layer.get("groups", 1), layer.get("dilation", 1)
        cin_g, cout_g = cin // groups, cout // groups
        out = [0.0] * (cout * oh * ow)
        for oc in range(cout):
            first_ic = (oc // cout_g) * cin_g
            for oy in range(oh):
                for ox in range(ow):
                    acc = layer["b"][oc]
                    for icg in range(cin_g):
                        ic = first_ic + icg
                        for ky in range(k):
                            for kx in range(k):
                                iy = oy * stride + ky * dilation - pad
                                ix = ox * stride + kx * dilation - pad
                                if iy < 0 or ix < 0 or iy >= h or ix >= w:
                                    continue
                                acc += x[(ic * h + iy) * w + ix] * layer["w"][((oc * cin_g + icg) * k + ky) * k + kx]
                    out[(oc * oh + oy) * ow + ox] = acc
        return out
    if kind == "maxpool2d":
        c, h, w, k, stride, oh, ow = layer["c"], layer["h"], layer["w_in"], layer["k"], layer["stride"], layer["oh"], layer["ow"]
        out = [0.0] * (c * oh * ow)
        argmax = [0] * (c * oh * ow)
        for ch in range(c):
            for oy in range(oh):
                for ox in range(ow):
                    best = -math.inf
                    best_idx = 0
                    for ky in range(k):
                        for kx in range(k):
                            idx = (ch * h + oy * stride + ky) * w + ox * stride + kx
                            if x[idx] > best:
                                best = x[idx]
                                best_idx = idx
                    out[(ch * oh + oy) * ow + ox] = best
                    argmax[(ch * oh + oy) * ow + ox] = best_idx
        cache["argmax"] = argmax
        return out
    raise ValueError(kind)


def layer_backward(layer: dict, x: list[float], g: list[float], cache: dict, grads: dict | None, fused_loss: bool) -> list[float]:
    """Return dL/dx; accumulate parameter gradients into grads when given.

    fused_loss: the layer is the last one and g is already the gradient at the
    input of its final function, because the loss is fused with it ("ce" with a
    Softmax layer, "sigmoid_bce_prob" with a Sigmoid layer or a fused sigmoid).
    """
    kind = layer["type"]
    if layer.get("act") and not (fused_loss and layer["act"] == "sigmoid"):
        g = activation_backward(layer["act"], cache["pre_activation"], g)
    if kind == "linear":
        n_in, n_out = layer["in"], layer["out"]
        gx = [0.0] * n_in
        for o in range(n_out):
            if grads is not None:
                grads["b"][o] += g[o]
            for i in range(n_in):
                if grads is not None:
                    grads["w"][o * n_in + i] += g[o] * x[i]
                gx[i] += g[o] * layer["w"][o * n_in + i]
        return gx
    if kind in ACTIVATIONS:
        if fused_loss and kind == "sigmoid":
            return list(g)
        return activation_backward(kind, x, g)
    if kind == "softmax":
        if fused_loss:
            return list(g)
        y = softmax(x)
        dot = sum(yv * gv for yv, gv in zip(y, g))
        return [yv * (gv - dot) for yv, gv in zip(y, g)]
    if kind == "flatten":
        return list(g)
    if kind == "dropout":
        scale = 1.0 / (1.0 - layer["rate"])
        return [gv * scale if keep else 0.0 for gv, keep in zip(g, cache["mask"])]
    if kind == "conv2d":
        cin, cout, h, w, k = layer["cin"], layer["cout"], layer["h"], layer["w_in"], layer["k"]
        pad, stride, oh, ow = layer["pad"], layer["stride"], layer["oh"], layer["ow"]
        groups, dilation = layer.get("groups", 1), layer.get("dilation", 1)
        cin_g, cout_g = cin // groups, cout // groups
        gx = [0.0] * (cin * h * w)
        for oc in range(cout):
            first_ic = (oc // cout_g) * cin_g
            for oy in range(oh):
                for ox in range(ow):
                    go = g[(oc * oh + oy) * ow + ox]
                    if grads is not None:
                        grads["b"][oc] += go
                    for icg in range(cin_g):
                        ic = first_ic + icg
                        for ky in range(k):
                            for kx in range(k):
                                iy = oy * stride + ky * dilation - pad
                                ix = ox * stride + kx * dilation - pad
                                if iy < 0 or ix < 0 or iy >= h or ix >= w:
                                    continue
                                ii = (ic * h + iy) * w + ix
                                wi = ((oc * cin_g + icg) * k + ky) * k + kx
                                if grads is not None:
                                    grads["w"][wi] += go * x[ii]
                                gx[ii] += go * layer["w"][wi]
        return gx
    if kind == "maxpool2d":
        gx = [0.0] * (layer["c"] * layer["h"] * layer["w_in"])
        for i, idx in enumerate(cache["argmax"]):
            gx[idx] += g[i]
        return gx
    raise ValueError(kind)


def loss_value(kind: str, pred: list[float], target: list[float]) -> float:
    n = len(pred)
    if kind == "ce":
        return -sum(t * math.log(min(max(p, 1e-7), 1.0)) for p, t in zip(pred, target))
    if kind == "softmax_ce":
        m = max(pred)
        log_sum = math.log(sum(math.exp(z - m) for z in pred))
        return -sum(t * ((z - m) - log_sum) for z, t in zip(pred, target))
    if kind == "mse":
        return sum((y - t) ** 2 for y, t in zip(pred, target)) / n
    if kind == "sigmoid_bce":
        return sum(max(z, 0.0) - z * t + math.log1p(math.exp(-abs(z))) for z, t in zip(pred, target)) / n
    if kind == "sigmoid_bce_prob":  # the model ends in a sigmoid: pred holds probabilities
        clamp = lambda v: min(max(v, 1e-7), 1.0)
        return -sum(t * math.log(clamp(p)) + (1.0 - t) * math.log(clamp(1.0 - p)) for p, t in zip(pred, target)) / n
    raise ValueError(kind)


def loss_gradient(kind: str, pred: list[float], target: list[float]) -> list[float]:
    n = len(pred)
    if kind == "ce":  # fused with the final softmax: gradient at its input
        return [p - t for p, t in zip(pred, target)]
    if kind == "softmax_ce":
        return [p - t for p, t in zip(softmax(pred), target)]
    if kind == "mse":
        return [2.0 * (y - t) / n for y, t in zip(pred, target)]
    if kind == "sigmoid_bce":
        return [(sigmoid(z) - t) / n for z, t in zip(pred, target)]
    if kind == "sigmoid_bce_prob":  # fused with the final sigmoid: gradient at its input
        return [(p - t) / n for p, t in zip(pred, target)]
    raise ValueError(kind)


# Losses whose gradient is taken at the input of the model's final Softmax or sigmoid.
FUSED_LOSSES = ("ce", "sigmoid_bce_prob")


def net_forward(layers: list[dict], x: list[float], rng: DropoutRng | None = None) -> tuple[list[float], list[list[float]], list[dict]]:
    inputs: list[list[float]] = []
    caches: list[dict] = []
    for layer in layers:
        inputs.append(x)
        cache: dict = {}
        x = layer_forward(layer, x, cache, rng)
        caches.append(cache)
    return x, inputs, caches


def zero_grads(layers: list[dict]) -> list[dict | None]:
    return [{"w": [0.0] * len(l["w"]), "b": [0.0] * len(l["b"])} if "w" in l else None for l in layers]


class Optimizer:
    def __init__(self, kind: str, layers: list[dict], lr: float, momentum: float = 0.9,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.kind, self.lr, self.momentum, self.beta1, self.beta2, self.eps = kind, lr, momentum, beta1, beta2, eps
        self.m = zero_grads(layers)
        self.v = zero_grads(layers)
        self.steps = 0  # optimizer steps applied so far (RuntimeStats::optimizer_steps)

    def apply(self, layers: list[dict], grads: list[dict | None], batch: int) -> None:
        # Adam's time step is the number of the step, counted from 1, whatever the sizes of
        # the micro batches are (ModelRuntime::apply_updates).
        self.steps += 1
        t = self.steps
        b1c = 1.0 - self.beta1 ** t
        b2c = 1.0 - self.beta2 ** t
        for li, layer in enumerate(layers):
            if grads[li] is None:
                continue
            for key in ("w", "b"):
                for i, g_sum in enumerate(grads[li][key]):
                    g = g_sum / batch
                    if self.kind == "sgd":
                        layer[key][i] -= self.lr * g
                    elif self.kind == "momentum":
                        self.m[li][key][i] = self.momentum * self.m[li][key][i] + g
                        layer[key][i] -= self.lr * self.m[li][key][i]
                    else:
                        self.m[li][key][i] = self.beta1 * self.m[li][key][i] + (1.0 - self.beta1) * g
                        self.v[li][key][i] = self.beta2 * self.v[li][key][i] + (1.0 - self.beta2) * g * g
                        layer[key][i] -= self.lr * (self.m[li][key][i] / b1c) / (math.sqrt(self.v[li][key][i] / b2c) + self.eps)


def net_train(layers: list[dict], samples: list[tuple[list[float], list[float]]], loss_kind: str, optimizer: Optimizer,
              batch: int, rng: DropoutRng | None = None) -> list[float]:
    """Micro-batch training; returns the per-sample losses in presentation order."""
    losses: list[float] = []
    fused = loss_kind in FUSED_LOSSES
    for start in range(0, len(samples), batch):
        grads = zero_grads(layers)
        chunk = samples[start:start + batch]
        for x, target in chunk:
            pred, inputs, caches = net_forward(layers, x, rng)
            losses.append(loss_value(loss_kind, pred, target))
            g = loss_gradient(loss_kind, pred, target)
            for li in range(len(layers) - 1, -1, -1):
                g = layer_backward(layers[li], inputs[li], g, caches[li], grads[li],
                                   fused and li == len(layers) - 1)
        optimizer.apply(layers, grads, len(chunk))
    return losses


def exact_targets(count: int, sample: int, mode: str) -> list[float]:
    if mode == "one_hot":
        return [1.0 if i == sample % count else 0.0 for i in range(count)]
    if mode == "binary":
        return [float((sample + i) % 2) for i in range(count)]
    return [float(((i * 7 + sample * 3) % 9) - 4) / 8.0 for i in range(count)]


def training_case(spec: list[tuple], loss_kind: str, target_mode: str, opt_kind: str, lr: float, batch: int,
                  sample_count: int, dropout: bool = False) -> dict[str, Iterable[float] | float]:
    layers = make_net(spec)
    n_in = len(net_forward(layers, [0.0] * input_elements(spec))[1][0])
    n_out = len(net_forward(layers, [0.0] * n_in)[0])
    samples = [(exact_inputs(n_in, s), exact_targets(n_out, s, target_mode)) for s in range(sample_count)]
    optimizer = Optimizer(opt_kind, layers, lr)
    rng = DropoutRng() if dropout else None
    losses = net_train(layers, samples, loss_kind, optimizer, batch, rng)
    final_output, _, _ = net_forward(layers, samples[0][0])
    return {"losses": losses, "final_trainable": net_trainable(layers), "final_output": final_output}


def input_elements(spec: list[tuple]) -> int:
    first = spec[0]
    if first[0] == "linear":
        return first[1]
    if first[0] == "conv2d":
        return first[1] * first[3] * first[4]
    return first[1]


REGRESSION_MLP = [("linear", 3, 4), ("relu", 4), ("linear", 4, 2)]
BINARY_MLP = [("linear", 3, 4), ("relu", 4), ("linear", 4, 1)]
SOFTMAX_MLP = [("linear", 2, 3), ("relu", 3), ("linear", 3, 2), ("softmax", 2)]


def case_losses() -> dict[str, Iterable[float] | float]:
    logits = [0.5, -1.25, 2.0, 0.25]
    one_hot = [0.0, 0.0, 1.0, 0.0]
    soft = [0.125, 0.25, 0.5, 0.125]
    probs = softmax(logits)
    mse_target = [1.0, 0.0, 0.0, 0.5]
    bce_target = [1.0, 0.0, 1.0, 0.0]
    extreme_logits = [1000.0, 0.0, -1000.0]
    extreme_target = [0.0, 1.0, 0.0]
    extreme_bce_logits = [100.0, -100.0, 40.0, -40.0]
    extreme_bce_target = [0.0, 1.0, 1.0, 0.0]
    return {
        "ce_value": loss_value("ce", probs, one_hot),
        "ce_gradient": loss_gradient("ce", probs, one_hot),
        "softmax_ce_value": loss_value("softmax_ce", logits, one_hot),
        "softmax_ce_gradient": loss_gradient("softmax_ce", logits, one_hot),
        "softmax_ce_soft_value": loss_value("softmax_ce", logits, soft),
        "softmax_ce_soft_gradient": loss_gradient("softmax_ce", logits, soft),
        "softmax_ce_extreme_value": loss_value("softmax_ce", extreme_logits, extreme_target),
        "softmax_ce_extreme_gradient": loss_gradient("softmax_ce", extreme_logits, extreme_target),
        "mse_value": loss_value("mse", logits, mse_target),
        "mse_gradient": loss_gradient("mse", logits, mse_target),
        "sigmoid_bce_value": loss_value("sigmoid_bce", logits, bce_target),
        "sigmoid_bce_gradient": loss_gradient("sigmoid_bce", logits, bce_target),
        "sigmoid_bce_extreme_value": loss_value("sigmoid_bce", extreme_bce_logits, extreme_bce_target),
        "sigmoid_bce_extreme_gradient": loss_gradient("sigmoid_bce", extreme_bce_logits, extreme_bce_target),
    }


def case_softmax_jvp() -> dict[str, Iterable[float] | float]:
    logits = [1.0, 2.0, 3.0]
    grad_out = [0.25, -0.5, 0.75]
    layer = {"type": "softmax", "n": 3}
    return {"grad_input": layer_backward(layer, logits, grad_out, {}, None, False)}


def case_mse_regression_training() -> dict[str, Iterable[float] | float]:
    return training_case(REGRESSION_MLP, "mse", "regression", "sgd", 0.05, 2, 8)


def case_bce_binary_training() -> dict[str, Iterable[float] | float]:
    return training_case(BINARY_MLP, "sigmoid_bce", "binary", "sgd", 0.05, 2, 8)


def case_mse_softmax_training() -> dict[str, Iterable[float] | float]:
    return training_case(SOFTMAX_MLP, "mse", "one_hot", "sgd", 0.05, 2, 8)


def case_softmax_ce_logits_training() -> dict[str, Iterable[float] | float]:
    # Same network as full_training without the Softmax layer: logits + softmax-CE
    # must train exactly like probabilities + fused cross-entropy.
    layers = [
        {"type": "linear", "in": 2, "out": 3, "w": NETWORK_INITIAL[0:6], "b": NETWORK_INITIAL[6:9]},
        {"type": "relu", "n": 3},
        {"type": "linear", "in": 3, "out": 2, "w": NETWORK_INITIAL[9:15], "b": NETWORK_INITIAL[15:17]},
    ]
    layers = [dict(l, **{k: list(v) for k, v in l.items() if isinstance(v, list)}) for l in layers]
    optimizer = Optimizer("sgd", layers, NETWORK_LR)
    losses = net_train(layers, [(NETWORK_X, NETWORK_Y)] * 3, "softmax_ce", optimizer, 1)
    logits, _, _ = net_forward(layers, NETWORK_X)
    return {"losses": losses, "final_trainable": net_trainable(layers), "final_output": logits,
            "final_probabilities": softmax(logits)}



# Networks for the partition / distributed equivalence tests. Splitting a network
# across devices must not change any number, so the reference is the plain
# single-network run; tests/test_partition.cpp and tests/test_distributed.cpp
# split the same layers into 2 and 3 partitions.
DIST_MLP = [("linear", 6, 8), ("relu", 8), ("linear", 8, 6), ("relu", 6), ("linear", 6, 4), ("softmax", 4)]
DIST_CONV = [("conv2d", 1, 2, 6, 6, 3, 0, 1), ("relu", 32), ("maxpool2d", 2, 4, 4, 2, 2), ("flatten", 8),
             ("linear", 8, 3), ("softmax", 3)]
DIST_DROPOUT = [("linear", 6, 8), ("relu", 8), ("dropout", 8, 0.25), ("linear", 8, 6), ("relu", 6),
                ("dropout", 6, 0.5), ("linear", 6, 4), ("softmax", 4)]


def case_dist_mlp_sgd() -> dict[str, Iterable[float] | float]:
    return training_case(DIST_MLP, "ce", "one_hot", "sgd", 0.05, 2, 8)


def case_dist_mlp_adam() -> dict[str, Iterable[float] | float]:
    return training_case(DIST_MLP, "ce", "one_hot", "adam", 0.01, 2, 8)


def case_dist_conv_sgd() -> dict[str, Iterable[float] | float]:
    return training_case(DIST_CONV, "ce", "one_hot", "sgd", 0.05, 2, 8)


def case_dist_conv_adam() -> dict[str, Iterable[float] | float]:
    return training_case(DIST_CONV, "ce", "one_hot", "adam", 0.01, 2, 8)


def case_dist_dropout_sgd() -> dict[str, Iterable[float] | float]:
    return training_case(DIST_DROPOUT, "ce", "one_hot", "sgd", 0.05, 2, 8, dropout=True)

def case_softmax() -> dict[str, Iterable[float] | float]:
    logits = [1.0, 2.0, 3.0]
    probs = softmax(logits)
    target = [0.0, 0.0, 1.0]
    return {
        "probabilities": probs,
        "loss": -math.log(probs[2]),
        "gradient": [p - t for p, t in zip(probs, target)],
    }


def case_linear() -> dict[str, Iterable[float] | float]:
    x = [1.0, 2.0, 3.0]
    w = [0.1, -0.2, 0.3, 0.4, 0.5, -0.6]
    b = [0.01, -0.02]
    grad_out = [0.5, -1.0]
    grad_input = [0.0] * 3
    grad_weights = [0.0] * 6
    grad_bias = grad_out[:]
    for o in range(2):
        for i in range(3):
            grad_weights[o * 3 + i] = grad_out[o] * x[i]
            grad_input[i] += w[o * 3 + i] * grad_out[o]
    sgd_params = [1.0 - 0.1 * 0.2, 2.0 - 0.1 * -0.3]
    return {
        "output": linear(x, w, b, 3, 2),
        "grad_input": grad_input,
        "grad_weights": grad_weights,
        "grad_bias": grad_bias,
        "sgd_params": sgd_params,
        "adam_param": [0.9],
    }


def case_conv2d() -> dict[str, Iterable[float] | float]:
    out, gi, gw, gb = conv2d()
    return {"output": out, "grad_input": gi, "grad_weights": gw, "grad_bias": gb}


def case_relu_pool_batchnorm() -> dict[str, Iterable[float] | float]:
    relu_input = [-1.0, 0.0, 2.0, -3.0]
    pool_output = [5.0, 6.0, 8.0, 9.0]
    pool_grad = [0.0] * 9
    for idx, value in zip([4, 5, 7, 8], [1.0, 2.0, 3.0, 4.0]):
        pool_grad[idx] = value
    bn_out, bn_grad_in, bn_grad_gamma, bn_grad_beta = batchnorm()
    return {
        "relu_output": relu(relu_input),
        "relu_grad": [0.0, 0.0, 1.0, 0.0],
        "pool_output": pool_output,
        "pool_grad_input": pool_grad,
        "batchnorm_output": bn_out,
        "batchnorm_grad_input": bn_grad_in,
        "batchnorm_grad_gamma": bn_grad_gamma,
        "batchnorm_grad_beta": bn_grad_beta,
    }


def case_precision() -> dict[str, Iterable[float] | float]:
    x = [1.0, 2.0, 3.0]
    w = [0.1, -0.2, 0.3, 0.4, 0.5, -0.6]
    b = [0.01, -0.02]
    return {
        "fp16_linear_output": linear(x, w, b, 3, 2, "fp16"),
        "int8_linear_output": linear(x, w, b, 3, 2, "int8"),
        "fp16_cast": [fp16(0.33325195), fp16(-5.75)],
        "int8_cast": [int8(0.333, ACT_SCALE), int8(-9.0, ACT_SCALE)],
    }


def case_network_forward() -> dict[str, Iterable[float] | float]:
    output, activations = network_forward(NETWORK_INITIAL)
    return {
        "output": output,
        "activation_0": activations[0],
        "activation_1": activations[1],
        "activation_2": activations[2],
        "activation_3": activations[3],
    }


def case_full_training() -> dict[str, Iterable[float] | float]:
    losses, params, final_output = network_train(NETWORK_INITIAL, steps=3)
    return {
        "losses": losses,
        "final_trainable": params,
        "final_output": final_output,
    }


def case_memory() -> dict[str, Iterable[float] | float]:
    return {
        "training_has_more_gradient_bytes": [1.0],
        "fp32_bytes": [4.0],
        "fp16_bytes": [2.0],
        "int8_bytes": [1.0],
    }


CASES = {
    "softmax": case_softmax,
    "linear": case_linear,
    "conv2d": case_conv2d,
    "relu_pool_batchnorm": case_relu_pool_batchnorm,
    "precision": case_precision,
    "network_forward": case_network_forward,
    "full_training": case_full_training,
    "memory": case_memory,
    "losses": case_losses,
    "softmax_jvp": case_softmax_jvp,
    "mse_regression_training": case_mse_regression_training,
    "bce_binary_training": case_bce_binary_training,
    "mse_softmax_training": case_mse_softmax_training,
    "softmax_ce_logits_training": case_softmax_ce_logits_training,
    "dist_mlp_sgd": case_dist_mlp_sgd,
    "dist_mlp_adam": case_dist_mlp_adam,
    "dist_conv_sgd": case_dist_conv_sgd,
    "dist_conv_adam": case_dist_conv_adam,
    "dist_dropout_sgd": case_dist_dropout_sgd,
}


def load_extension_cases() -> dict:
    """Golden cases that live next to this file as tools/golden_<topic>.py.

    Each such module exports a CASES dict (case name -> function returning the
    same mapping as the cases above) and may reuse the helpers of this file
    with `import python_golden_model`. Keeping every topic in its own file lets
    several features grow their reference models without touching this one.
    """
    import importlib.util
    import pathlib
    import sys

    here = pathlib.Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    cases: dict = {}
    for path in sorted(here.glob("golden_*.py")):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if spec is None or spec.loader is None:
            raise SystemExit(f"cannot load golden case module {path.name}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[path.stem] = module
        spec.loader.exec_module(module)
        for name, function in module.CASES.items():
            if name in CASES or name in cases:
                raise SystemExit(f"duplicate golden case {name!r} in {path.name}")
            cases[name] = function
    return cases


def main() -> int:
    cases = {**CASES, **load_extension_cases()}
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=sorted(cases) + ["all"], required=True)
    args = parser.parse_args()
    if args.case == "all":
        for name in sorted(cases):
            emit(cases[name](), prefix=f"{name}.")
    else:
        emit(cases[args.case]())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
