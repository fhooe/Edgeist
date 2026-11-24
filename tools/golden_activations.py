"""Golden cases for the activation module and the standalone activation layers.

Loaded by python_golden_model.py (see load_extension_cases there); the C++
counterpart is tests/test_activations.cpp. The functions themselves, their
derivatives and the convention at the kinks live in python_golden_model.py
(ACTIVATIONS), because the generic network helpers need them too.

Only the standard library is used, like in the base file.
"""

from __future__ import annotations

import functools
from typing import Iterable

import python_golden_model as pgm

KINDS = ["relu", "relu6", "sigmoid", "tanh", "hard_sigmoid", "hard_swish"]

# Every value is exactly representable in float32 (and, for the typed list, in fp16 and
# in int8 with a scale of 1/16), so both sides start from identical inputs. The lists
# contain the kinks 0, 6, -3 and 3 and points on both sides of each.
POINTS = [-20.0, -6.5, -6.0, -3.5, -3.0, -2.5, -1.5, -1.0, -0.5, -0.125, 0.0,
          0.125, 0.5, 1.0, 1.5, 2.5, 3.0, 3.5, 5.5, 6.0, 6.5, 20.0]
EXTREME_POINTS = [-1000.0, -100.0, -40.0, 40.0, 100.0, 1000.0]
TYPED_POINTS = [-8.0, -6.0, -3.5, -3.0, -2.5, -1.5, -1.0, -0.5, -0.125, 0.0,
                0.125, 0.5, 1.0, 1.5, 2.5, 3.0, 3.5, 5.5, 6.0, 6.5, 7.9375]
TYPED_INT8_SCALE = 1.0 / 16.0


def grad_pattern(count: int) -> list[float]:
    """Non-zero gradients of both signs, multiples of 1/4."""
    return [(1.0 if i % 2 == 0 else -1.0) * float((i * 5) % 7 + 1) / 4.0 for i in range(count)]


class Fragile(Exception):
    """A value sits so close to an fp16 or int8 rounding boundary that float32 could round the other way."""


def robust_cast(value: float, dtype: str, scale: float, absolute_margin: float = 0.0) -> float:
    """cast() that refuses values near (or exactly on) a rounding boundary.

    The runtime evaluates in float32, this model in float64, and the two round an exact
    half differently (the runtime away from zero, Python to even). Away from the
    boundaries both give the same fp16 or int8 value, so the C++ test can compare with
    a tight tolerance and the expected values do not depend on the tie rule.

    The margin covers a few float32 rounding errors: relative ones for a function value,
    plus `absolute_margin` for a sum. Where the target grid is finer than the margin
    (fp16 close to zero) the two sides differ by less than the grid step, which is
    below the test tolerance; such values pass.
    """
    margin = 5.0e-7 * abs(value) + absolute_margin
    low = pgm.cast(value - margin, dtype, scale)
    high = pgm.cast(value + margin, dtype, scale)
    if abs(high - low) > 7.0e-7:
        raise Fragile(f"{value!r} is too close to a {dtype} rounding boundary")
    return pgm.cast(value, dtype, scale)


LINEAR_SUM_MARGIN = 3.0e-7


def case_act_kernels() -> dict[str, Iterable[float] | float]:
    grad_output = grad_pattern(len(POINTS))
    out: dict[str, Iterable[float] | float] = {"points": POINTS, "grad_output": grad_output, "extreme_points": EXTREME_POINTS}
    for kind in KINDS:
        value, derivative = pgm.ACTIVATIONS[kind]
        out[f"{kind}_value"] = [value(x) for x in POINTS]
        out[f"{kind}_derivative"] = [derivative(x) for x in POINTS]
        out[f"{kind}_grad_input"] = pgm.activation_backward(kind, POINTS, grad_output)
        out[f"{kind}_extreme_value"] = [value(x) for x in EXTREME_POINTS]
        out[f"{kind}_extreme_derivative"] = [derivative(x) for x in EXTREME_POINTS]
    return out


def case_act_typed_kernels() -> dict[str, Iterable[float] | float]:
    """f applied to fp16 and int8 tensors: decode, evaluate, encode."""
    out: dict[str, Iterable[float] | float] = {"points": TYPED_POINTS, "int8_scale": TYPED_INT8_SCALE}
    for kind in KINDS:
        value = pgm.ACTIVATIONS[kind][0]
        for dtype in ("fp16", "int8"):
            decoded = [pgm.cast(x, dtype, TYPED_INT8_SCALE) for x in TYPED_POINTS]
            if decoded != TYPED_POINTS:
                raise SystemExit("golden_activations: typed points must be exactly representable")
            try:
                out[f"{kind}_{dtype}"] = [robust_cast(value(x), dtype, TYPED_INT8_SCALE) for x in decoded]
            except Fragile as error:
                raise SystemExit(f"golden_activations: {kind} {dtype}: {error}; change TYPED_POINTS") from error
    return out


# --- Activation layers inside a network -------------------------------------------------


def typed_linear(x: list[float], layer: dict, dtype: str) -> list[float]:
    """pgm.linear() for fp16/int8 with the rounding-boundary check on every output."""
    n_in, n_out = layer["in"], layer["out"]
    out: list[float] = []
    if dtype == "int8":
        xq = [pgm.qint8_raw(v, pgm.ACT_SCALE) for v in x]
        wq = [pgm.qint8_raw(v, pgm.WEIGHT_SCALE) for v in layer["w"]]
        bq = [pgm.qint8_raw(v, pgm.BIAS_SCALE) for v in layer["b"]]
        for row in range(n_out):
            acc_q = sum(xq[col] * wq[row * n_in + col] for col in range(n_in))
            out.append(robust_cast(float(acc_q) * pgm.ACT_SCALE * pgm.WEIGHT_SCALE + float(bq[row]) * pgm.BIAS_SCALE,
                                   dtype, pgm.ACT_SCALE, LINEAR_SUM_MARGIN))
    else:
        xh = [pgm.fp16(v) for v in x]
        wh = [pgm.fp16(v) for v in layer["w"]]
        bh = [pgm.fp16(v) for v in layer["b"]]
        for row in range(n_out):
            acc = bh[row]
            for col in range(n_in):
                acc += xh[col] * wh[row * n_in + col]
            out.append(robust_cast(acc, dtype, pgm.ACT_SCALE, LINEAR_SUM_MARGIN))
    if out != pgm.linear(x, layer["w"], layer["b"], n_in, n_out, dtype):
        raise SystemExit("golden_activations: typed_linear disagrees with python_golden_model.linear")
    return out


def typed_net_forward(layers: list[dict], x: list[float], dtype: str) -> list[float]:
    """Inference in a lower-precision execution type: every tensor is stored as fp16 or int8.

    Raises Fragile when any intermediate value is unsafe to compare (see robust_cast).
    """
    if dtype == "fp32":
        return pgm.net_forward(layers, x)[0]
    x = [pgm.cast(v, dtype, pgm.ACT_SCALE) for v in x]
    for layer in layers:
        if layer["type"] == "linear":
            x = typed_linear(x, layer, dtype)
        else:
            value = pgm.ACTIVATIONS[layer["type"]][0]
            x = [robust_cast(value(v), dtype, pgm.ACT_SCALE) for v in x]
    return x


LAYER_SAMPLES = 3
LAYER_SAMPLE_CANDIDATES = 33  # exact_inputs() repeats after 33 samples


def layer_net(kind: str) -> list[tuple]:
    """One activation layer between two Linear layers."""
    return [("linear", 4, 6), (kind, 6), ("linear", 6, 3)]


def case_act_layer_inference() -> dict[str, Iterable[float] | float]:
    """Linear -> activation -> Linear for every function and execution type.

    The parameters and inputs are small dyadic numbers, so in fp16 and int8 many sums
    land exactly on a rounding boundary. For every function and type the first
    LAYER_SAMPLES samples without such a value are used; their numbers are part of the
    output so that the C++ test runs the same samples.
    """
    out: dict[str, Iterable[float] | float] = {}
    for kind in KINDS:
        layers = pgm.make_net(layer_net(kind))
        for dtype in ("fp32", "fp16", "int8"):
            samples: list[int] = []
            values: list[float] = []
            for sample in range(LAYER_SAMPLE_CANDIDATES):
                try:
                    result = typed_net_forward(layers, pgm.exact_inputs(4, sample), dtype)
                except Fragile:
                    continue
                samples.append(sample)
                values += result
                if len(samples) == LAYER_SAMPLES:
                    break
            if len(samples) != LAYER_SAMPLES:
                raise SystemExit(f"golden_activations: not enough usable samples for {kind} in {dtype}")
            out[f"{kind}_{dtype}_samples"] = samples
            out[f"{kind}_{dtype}"] = values
    return out


ACT_MLP = [("linear", 4, 6), ("sigmoid", 6), ("linear", 6, 5), ("tanh", 5), ("linear", 5, 4), ("relu6", 4), ("linear", 4, 3)]
ACT_HARD = [("linear", 4, 6), ("hard_sigmoid", 6), ("linear", 6, 5), ("hard_swish", 5), ("linear", 5, 3), ("softmax", 3)]
# An activation layer as the last layer of the model (MSE on a Sigmoid output).
ACT_OUTPUT = [("linear", 4, 5), ("tanh", 5), ("linear", 5, 3), ("sigmoid", 3)]
# The networks above keep every activation input within about +-2. The "wide" cases train
# layer_net() with scaled inputs so that the activation layer sees its saturated regions too.
WIDE_KINDS = ["relu6", "sigmoid", "tanh", "hard_sigmoid", "hard_swish"]
WIDE_INPUT_SCALE = 16.0
WIDE_LEARNING_RATE = 0.005
WIDE_REGIONS = {"relu6": (0.0, 6.0), "hard_sigmoid": (-3.0, 3.0), "hard_swish": (-3.0, 3.0)}


def case_act_trace() -> dict[str, Iterable[float] | float]:
    """Output of every layer of both small networks for sample 0."""
    out: dict[str, Iterable[float] | float] = {}
    for name, spec in (("mlp", ACT_MLP), ("hard", ACT_HARD)):
        layers = pgm.make_net(spec)
        x = pgm.exact_inputs(4, 0)
        for index, layer in enumerate(layers):
            x = pgm.layer_forward(layer, x, {}, None)
            out[f"{name}_activation_{index}"] = x
    return out


def case_act_mlp_sgd() -> dict[str, Iterable[float] | float]:
    return pgm.training_case(ACT_MLP, "mse", "regression", "sgd", 0.05, 2, 8)


def case_act_mlp_adam() -> dict[str, Iterable[float] | float]:
    return pgm.training_case(ACT_MLP, "mse", "regression", "adam", 0.01, 2, 8)


def case_act_hard_sgd() -> dict[str, Iterable[float] | float]:
    return pgm.training_case(ACT_HARD, "ce", "one_hot", "sgd", 0.05, 2, 8)


def case_act_hard_adam() -> dict[str, Iterable[float] | float]:
    return pgm.training_case(ACT_HARD, "ce", "one_hot", "adam", 0.01, 2, 8)


def case_act_output_sgd() -> dict[str, Iterable[float] | float]:
    return pgm.training_case(ACT_OUTPUT, "mse", "binary", "sgd", 0.05, 2, 8)


def wide_case(kind: str) -> dict[str, Iterable[float] | float]:
    layers = pgm.make_net(layer_net(kind))
    samples = [([WIDE_INPUT_SCALE * v for v in pgm.exact_inputs(4, s)], pgm.exact_targets(3, s, "regression")) for s in range(8)]
    if kind in WIDE_REGIONS:
        # The case is only worth its name if the function sees all three of its regions.
        low, high = WIDE_REGIONS[kind]
        seen = [v for x, _ in samples for v in pgm.net_forward(layers, x)[1][1]]
        below = sum(1 for v in seen if v < low)
        inside = sum(1 for v in seen if low < v < high)
        above = sum(1 for v in seen if v > high)
        if min(below, inside, above) == 0:
            raise SystemExit(f"golden_activations: wide {kind} inputs miss a region ({below}, {inside}, {above})")
    optimizer = pgm.Optimizer("sgd", layers, WIDE_LEARNING_RATE)
    losses = pgm.net_train(layers, samples, "mse", optimizer, 2)
    final_output, _, _ = pgm.net_forward(layers, samples[0][0])
    return {"input_scale": WIDE_INPUT_SCALE, "learning_rate": WIDE_LEARNING_RATE, "losses": losses,
            "final_trainable": pgm.net_trainable(layers), "final_output": final_output}


CASES = {
    "act_kernels": case_act_kernels,
    "act_typed_kernels": case_act_typed_kernels,
    "act_layer_inference": case_act_layer_inference,
    "act_trace": case_act_trace,
    "act_mlp_sgd": case_act_mlp_sgd,
    "act_mlp_adam": case_act_mlp_adam,
    "act_hard_sgd": case_act_hard_sgd,
    "act_hard_adam": case_act_hard_adam,
    "act_output_sgd": case_act_output_sgd,
}
for _kind in WIDE_KINDS:
    CASES[f"act_wide_{_kind}_sgd"] = functools.partial(wide_case, _kind)
