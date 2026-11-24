"""Golden cases for the fused activation of Linear and Conv2d layers.

Loaded by python_golden_model.py (see load_extension_cases there); the C++
counterpart is tests/test_fused_activation.cpp.

A fused activation is the `activation` field of a layout-3 layer header: the
function is applied to the float result of the layer before that result is
stored in the tensor's type. In this model a "linear" or "conv2d" tuple ends
with the name of the function, e.g. ("linear", 4, 6, "relu6"); make_net(),
layer_forward() and layer_backward() of python_golden_model.py implement it.

Two properties are checked here before any number is printed:

- In float arithmetic a fused activation is the same as a standalone
  activation layer behind the layer. Every training case is computed for the
  fused network and for its unfused twin, and the two must agree exactly.
- In fp16 and int8 the two are *not* the same, because the unfused network
  rounds the value to the tensor type before the activation. The inference
  case requires that this difference shows up in its own data.

Only the standard library is used, like in the base file.
"""

from __future__ import annotations

import functools
from typing import Iterable

import golden_activations as ga
import python_golden_model as pgm

KINDS = ga.KINDS

# Absolute margin for the float32 sum of a layer, with or without an activation behind it.
# It cannot be larger: robust_cast() in golden_activations.py must still let exact zeros
# pass in fp16, whose grid around zero is finer than any margin.
FUSED_SUM_MARGIN = ga.LINEAR_SUM_MARGIN


def linear_net(kind: str) -> list[tuple]:
    """Two Linear layers with a fused activation in front of a plain Linear layer.

    The second fused layer matters for fp16: the sums of the first layer are small dyadic
    numbers that fp16 stores exactly, so rounding them before the activation changes
    nothing. The sums of the second layer are formed from activation outputs and are not.
    """
    return [("linear", 4, 6, kind), ("linear", 6, 5, kind), ("linear", 5, 3)]


def conv_net(kind: str) -> list[tuple]:
    """Two padded 3x3 convolutions with a fused activation, flattened into a Linear layer."""
    return [("conv2d", 1, 2, 3, 3, 3, 1, 1, kind), ("conv2d", 2, 2, 3, 3, 3, 1, 1, kind), ("flatten", 18), ("linear", 18, 3)]


def wide_net(kind: str) -> list[tuple]:
    """layer_net() of golden_activations.py with the activation fused into the first layer."""
    return [("linear", 4, 6, kind), ("linear", 6, 3)]


def unfused(spec: list[tuple]) -> list[tuple]:
    """The same network with every fused activation as a standalone layer."""
    out: list[tuple] = []
    for item in spec:
        if item[0] == "linear" and len(item) == 4:
            out += [item[:3], (item[3], item[2])]
        elif item[0] == "conv2d" and len(item) == 9:
            _, _, cout, h, w, k, pad, stride, kind = item
            elements = cout * ((h + 2 * pad - k) // stride + 1) * ((w + 2 * pad - k) // stride + 1)
            out += [item[:8], (kind, elements)]
        else:
            out.append(item)
    return out


# --- Inference in a lower-precision execution type -----------------------------------------


def typed_forward(layers: list[dict], x: list[float], dtype: str, fused: bool) -> list[float]:
    """Inference with every tensor stored as fp16 or int8.

    A Linear or Conv2d layer forms its sum from the stored inputs and parameters. With
    `fused`, its activation is applied to that sum and only the result is rounded to the
    tensor type; without, `layers` is an unfused network and each layer rounds its own
    result. Raises ga.Fragile when a value is unsafe to compare (see ga.robust_cast).
    """
    x = [pgm.cast(v, dtype, pgm.ACT_SCALE) for v in x]
    for layer in layers:
        kind = layer["type"]
        if kind == "flatten":
            continue
        if kind in pgm.ACTIVATIONS:
            x = [ga.robust_cast(pgm.ACTIVATIONS[kind][0](v), dtype, pgm.ACT_SCALE) for v in x]
            continue
        stored = dict(layer, act=None,
                      w=[pgm.cast(v, dtype, pgm.WEIGHT_SCALE) for v in layer["w"]],
                      b=[pgm.cast(v, dtype, pgm.BIAS_SCALE) for v in layer["b"]])
        sums = pgm.layer_forward_plain(stored, x, {}, None)
        if layer.get("act") and not fused:
            raise SystemExit("golden_fused_activation: an unfused network has no fused activations")
        function = pgm.ACTIVATIONS[layer["act"]][0] if layer.get("act") else (lambda v: v)
        x = [ga.robust_cast(function(v), dtype, pgm.ACT_SCALE, FUSED_SUM_MARGIN) for v in sums]
    return x


INFERENCE_SAMPLES = 3
INFERENCE_SAMPLE_CANDIDATES = 33  # exact_inputs() repeats after 33 samples
NETWORKS = {"linear": linear_net, "conv": conv_net}


def usable_samples(layers: list[dict], twin: list[dict], n_in: int, dtype: str) -> tuple[list[tuple[int, list[float]]], set[int]]:
    """Samples without a value on a rounding boundary, with their outputs, and those among
    them for which the unfused twin provably computes something else."""
    usable: list[tuple[int, list[float]]] = []
    telling: set[int] = set()
    for sample in range(INFERENCE_SAMPLE_CANDIDATES):
        x = pgm.exact_inputs(n_in, sample)
        try:
            result = typed_forward(layers, x, dtype, fused=True)
        except ga.Fragile:
            continue
        usable.append((sample, result))
        try:
            if typed_forward(twin, x, dtype, fused=False) != result:
                telling.add(sample)
        except ga.Fragile:
            pass
    return usable, telling


def case_fused_inference() -> dict[str, Iterable[float] | float]:
    """Layers with a fused activation for both layer types, every function and execution type.

    As in act_layer_inference, only samples without a value on a rounding boundary are
    used for fp16 and int8, and their numbers are part of the output. Samples that tell a
    fused activation from a standalone layer come first: on them a runtime that rounded
    the value to the tensor type before the activation would miss these numbers.
    """
    out: dict[str, Iterable[float] | float] = {}
    told = {"fp16": 0, "int8": 0}
    for name, make_spec in NETWORKS.items():
        for kind in KINDS:
            spec = make_spec(kind)
            layers = pgm.make_net(spec)
            twin = pgm.make_net(unfused(spec))
            n_in = pgm.input_elements(spec)
            out[f"{name}_{kind}_fp32_samples"] = list(range(INFERENCE_SAMPLES))
            out[f"{name}_{kind}_fp32"] = [v for sample in range(INFERENCE_SAMPLES)
                                          for v in pgm.net_forward(layers, pgm.exact_inputs(n_in, sample))[0]]
            for dtype in ("fp16", "int8"):
                usable, telling = usable_samples(layers, twin, n_in, dtype)
                chosen = [item for item in usable if item[0] in telling][:INFERENCE_SAMPLES - 1]
                chosen += [item for item in usable if item not in chosen][:INFERENCE_SAMPLES - len(chosen)]
                chosen.sort()
                if len(chosen) != INFERENCE_SAMPLES:
                    raise SystemExit(f"golden_fused_activation: not enough usable samples for {name} {kind} in {dtype}")
                told[dtype] += sum(1 for sample, _ in chosen if sample in telling)
                out[f"{name}_{kind}_{dtype}_samples"] = [sample for sample, _ in chosen]
                out[f"{name}_{kind}_{dtype}"] = [v for _, values in chosen for v in values]
    for dtype, count in told.items():
        if count == 0:
            raise SystemExit(f"golden_fused_activation: no {dtype} sample tells a fused activation from a standalone layer")
    return out


# --- Training in fp32 -------------------------------------------------------------------------

# The networks of golden_activations.py with the activation layers fused into the layers before them.
FUSED_MLP = [("linear", 4, 6, "sigmoid"), ("linear", 6, 5, "tanh"), ("linear", 5, 4, "relu6"), ("linear", 4, 3)]
FUSED_HARD = [("linear", 4, 6, "hard_sigmoid"), ("linear", 6, 5, "relu"), ("linear", 5, 3), ("softmax", 3)]
# A fused activation in the last layer of the model (MSE on a sigmoid output).
FUSED_OUTPUT = [("linear", 4, 5, "tanh"), ("linear", 5, 3, "sigmoid")]
# Convolutions with fused activations: one feeds another convolution, one a pooling layer.
FUSED_CONV = [("conv2d", 1, 2, 6, 6, 3, 0, 1, "relu6"), ("conv2d", 2, 2, 4, 4, 3, 1, 1, "tanh"), ("maxpool2d", 2, 4, 4, 2, 2),
              ("flatten", 8), ("linear", 8, 3), ("softmax", 3)]


def checked_training_case(spec: list[tuple], *args, **kwargs) -> dict[str, Iterable[float] | float]:
    """training_case() of the fused network, after checking that its unfused twin trains identically."""
    result = pgm.training_case(spec, *args, **kwargs)
    if result != pgm.training_case(unfused(spec), *args, **kwargs):
        raise SystemExit("golden_fused_activation: fused and standalone activations disagree in the golden model")
    return result


def case_fused_mlp_sgd() -> dict[str, Iterable[float] | float]:
    return checked_training_case(FUSED_MLP, "mse", "regression", "sgd", 0.05, 2, 8)


def case_fused_mlp_adam() -> dict[str, Iterable[float] | float]:
    return checked_training_case(FUSED_MLP, "mse", "regression", "adam", 0.01, 2, 8)


def case_fused_hard_sgd() -> dict[str, Iterable[float] | float]:
    return checked_training_case(FUSED_HARD, "ce", "one_hot", "sgd", 0.05, 2, 8)


def case_fused_hard_adam() -> dict[str, Iterable[float] | float]:
    return checked_training_case(FUSED_HARD, "ce", "one_hot", "adam", 0.01, 2, 8)


def case_fused_output_sgd() -> dict[str, Iterable[float] | float]:
    return checked_training_case(FUSED_OUTPUT, "mse", "binary", "sgd", 0.05, 2, 8)


def case_fused_conv_sgd() -> dict[str, Iterable[float] | float]:
    return checked_training_case(FUSED_CONV, "ce", "one_hot", "sgd", 0.05, 2, 8)


def case_fused_conv_adam() -> dict[str, Iterable[float] | float]:
    return checked_training_case(FUSED_CONV, "ce", "one_hot", "adam", 0.01, 2, 8)


# Inputs scaled by 16 drive the fused activation into its saturated regions, as in the
# act_wide_* cases. HardSwish is missing: a layer with a fused HardSwish cannot be trained.
WIDE_KINDS = ["relu6", "sigmoid", "tanh", "hard_sigmoid"]


def wide_case(kind: str) -> dict[str, Iterable[float] | float]:
    results = []
    for spec in (wide_net(kind), unfused(wide_net(kind))):
        layers = pgm.make_net(spec)
        samples = [([ga.WIDE_INPUT_SCALE * v for v in pgm.exact_inputs(4, s)], pgm.exact_targets(3, s, "regression")) for s in range(8)]
        optimizer = pgm.Optimizer("sgd", layers, ga.WIDE_LEARNING_RATE)
        losses = pgm.net_train(layers, samples, "mse", optimizer, 2)
        final_output, _, _ = pgm.net_forward(layers, samples[0][0])
        results.append({"input_scale": ga.WIDE_INPUT_SCALE, "learning_rate": ga.WIDE_LEARNING_RATE, "losses": losses,
                        "final_trainable": pgm.net_trainable(layers), "final_output": final_output})
    if results[0] != results[1]:
        raise SystemExit("golden_fused_activation: fused and standalone activations disagree in the golden model")
    if kind in ga.WIDE_REGIONS:
        low, high = ga.WIDE_REGIONS[kind]
        layers = pgm.make_net(unfused(wide_net(kind)))
        seen = [v for s in range(8) for v in pgm.net_forward(layers, [ga.WIDE_INPUT_SCALE * v for v in pgm.exact_inputs(4, s)])[1][1]]
        if not (any(v < low for v in seen) and any(low < v < high for v in seen) and any(v > high for v in seen)):
            raise SystemExit(f"golden_fused_activation: wide {kind} inputs miss a region")
    return results[0]


CASES = {
    "fused_inference": case_fused_inference,
    "fused_mlp_sgd": case_fused_mlp_sgd,
    "fused_mlp_adam": case_fused_mlp_adam,
    "fused_hard_sgd": case_fused_hard_sgd,
    "fused_hard_adam": case_fused_hard_adam,
    "fused_output_sgd": case_fused_output_sgd,
    "fused_conv_sgd": case_fused_conv_sgd,
    "fused_conv_adam": case_fused_conv_adam,
}
for _kind in WIDE_KINDS:
    CASES[f"fused_wide_{_kind}_sgd"] = functools.partial(wide_case, _kind)
