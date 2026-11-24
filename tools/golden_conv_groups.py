"""Golden cases for grouped convolution: depthwise, pointwise, grouped, dilated.

Loaded by python_golden_model.py (see load_extension_cases there); the C++
counterpart is tests/test_conv_groups.cpp. The convolution itself, with
`groups` and `dilation`, is implemented by make_net(), layer_forward() and
layer_backward() of python_golden_model.py.

A convolution with `groups` splits its input and output channels into that
many independent convolutions. Depthwise convolution is the case groups = cin
(one input channel per group); cout may be a multiple of cin ("channel
multiplier"). Pointwise convolution is a 1x1 kernel without padding.

Three properties of the model are checked here before any number is printed:

- A grouped convolution equals the independent convolutions of its groups,
  computed with groups = 1 on the channels of each group.
- A dilated convolution equals the convolution with the kernel spread out by
  zeros.
- The shapes cover what they are named after (SHAPES and their checks).

Lower-precision inference (fp16, int8). The runtime rounds an exact half away
from zero, this model to even (see robust_cast in golden_activations.py), so
the data must not contain ties:

- int8: an output is round(acc_q * weight_scale + bias_q) for an integer sum
  acc_q. With the weight scale 1/64 of the other cases that is a tie whenever
  acc_q = 32 mod 64. These cases use the weight scale 1/63 instead: acc_q / 63
  never has the fractional part 1/2, so there are no ties at all.
- fp16: sums of small dyadic numbers are either exact in fp16 or, very often,
  exact ties. The inference cases therefore use the weights k / 63 instead of
  k / 64 (WEIGHT_FACTOR) and the inputs j / 61 instead of j / 64
  (INPUT_FACTOR). Stored as fp16 these are irregular numbers, and their sums
  round properly. (1/61 has a binary period of 60 digits. 1/63 has one of 6,
  which alone would still give many ties.)

The same real-valued model is used for fp32, fp16 and int8: weights k / 63
stored as int8 with the scale 1/63 (and with the scale 1/64 of the test model
builder, which is checked) are the integers k.

The sums of the lower-precision cases are formed in float32 (class F32), with
the operations and in the order of the runtime, so they are the numbers the
runtime has before it rounds to the tensor type. A sample with a value on or
next to a rounding boundary is still left out (robust_cast), and the numbers
of the samples that are used are part of the output.

Only the standard library is used, like in the base file.
"""

from __future__ import annotations

import functools
import struct
from typing import Iterable

import golden_activations as ga
import python_golden_model as pgm

INT8_WEIGHT_SCALE = 1.0 / 63.0
WEIGHT_FACTOR = 64.0 / 63.0  # exact_params() values k / 64 become k / 63
INPUT_FACTOR = 64.0 / 61.0  # exact_inputs() values j / 64 become j / 61

INFERENCE_SAMPLES = 2
SAMPLE_CANDIDATES = 33  # exact_inputs() repeats after 33 samples


def conv(cin: int, cout: int, h: int, w: int, k: int, pad: int, stride: int, groups: int = 1, dilation: int = 1,
         act: str | None = None) -> tuple:
    """A "conv2d" tuple for make_net()."""
    item: tuple = ("conv2d", cin, cout, h, w, k, pad, stride)
    if act is not None:
        item += (act,)
    if groups != 1 or dilation != 1:
        item += ({"groups": groups, "dilation": dilation},)
    return item


# One convolution each. tests/test_conv_groups.cpp has the same table.
SHAPES = {
    # Depthwise 3x3 (one input channel per group), stride 1 and 2, with padding.
    "dw_s1": conv(4, 4, 5, 5, 3, 1, 1, groups=4),
    "dw_s2": conv(4, 4, 5, 5, 3, 1, 2, groups=4),
    "dw_rect": conv(3, 3, 4, 7, 3, 1, 2, groups=3, act="relu6"),
    "dw_valid": conv(3, 3, 5, 4, 3, 0, 1, groups=3),
    # Channel multiplier: groups = cin, cout = 2 * cin.
    "dw_mult": conv(3, 6, 4, 5, 3, 1, 1, groups=3),
    # Pointwise 1x1, also strided and grouped.
    "pw": conv(6, 4, 3, 4, 1, 0, 1),
    "pw_s2": conv(4, 6, 5, 4, 1, 0, 2, act="relu"),
    "pw_g2": conv(6, 4, 3, 3, 1, 0, 1, groups=2),
    # Grouped with 2 and with 4 groups, several input channels per group.
    "g2": conv(4, 6, 5, 5, 3, 1, 1, groups=2),
    "g4": conv(8, 8, 4, 6, 3, 1, 2, groups=4),
    # Dilation combined with groups.
    "dil_g2": conv(4, 4, 7, 6, 3, 2, 1, groups=2, dilation=2),
    "dil_dw": conv(3, 3, 6, 7, 3, 2, 2, groups=3, dilation=2),
    # More than 255 groups (the `groups` field of layout 3 has 16 bits): depthwise, and two channels per group.
    "dw_g300": conv(300, 300, 2, 2, 3, 1, 2, groups=300),
    "g260": conv(520, 260, 2, 2, 3, 1, 2, groups=260),
}


def typed_layers(spec: list[tuple]) -> list[dict]:
    """make_net() with the weights of the inference cases: k / 63 instead of k / 64."""
    layers = pgm.make_net(spec)
    for layer in layers:
        if "w" in layer:
            layer["w"] = [v * WEIGHT_FACTOR for v in layer["w"]]
    return layers


def typed_inputs(count: int, sample: int, input_scale: float = 1.0) -> list[float]:
    return [input_scale * INPUT_FACTOR * v for v in pgm.exact_inputs(count, sample)]


# --- Checks of the model itself --------------------------------------------------------------


def split_groups(layer: dict, x: list[float]) -> list[float]:
    """The convolution of `layer`, one group at a time with groups = 1."""
    groups = layer["groups"]
    cin_g, cout_g = layer["cin"] // groups, layer["cout"] // groups
    plane = layer["h"] * layer["w_in"]
    per_out = cin_g * layer["k"] * layer["k"]
    out: list[float] = []
    for g in range(groups):
        part = dict(layer, cin=cin_g, cout=cout_g, groups=1,
                    w=layer["w"][g * cout_g * per_out:(g + 1) * cout_g * per_out],
                    b=layer["b"][g * cout_g:(g + 1) * cout_g])
        out += pgm.layer_forward_plain(part, x[g * cin_g * plane:(g + 1) * cin_g * plane], {}, None)
    return out


def spread_kernel(layer: dict, x: list[float]) -> list[float]:
    """The convolution of `layer` without dilation, with zeros between the kernel elements."""
    k, d = layer["k"], layer["dilation"]
    wide = d * (k - 1) + 1
    cin_g = layer["cin"] // layer["groups"]
    weights = [0.0] * (layer["cout"] * cin_g * wide * wide)
    for block in range(layer["cout"] * cin_g):
        for ky in range(k):
            for kx in range(k):
                weights[(block * wide + ky * d) * wide + kx * d] = layer["w"][(block * k + ky) * k + kx]
    return pgm.layer_forward_plain(dict(layer, k=wide, dilation=1, w=weights), x, {}, None)


def check_model() -> None:
    for name, spec in SHAPES.items():
        if name in ("dw_g300", "g260"):
            continue  # the same code path as the small shapes; skipped to keep the run short
        layer = pgm.make_net([spec])[0]
        layer["act"] = None
        x = pgm.exact_inputs(pgm.input_elements([spec]), 1)
        out = pgm.layer_forward_plain(layer, x, {}, None)
        if out != split_groups(layer, x):
            raise SystemExit(f"golden_conv_groups: {name}: grouped convolution differs from its groups")
        if layer["dilation"] != 1 and out != spread_kernel(layer, x):
            raise SystemExit(f"golden_conv_groups: {name}: dilated convolution differs from the spread kernel")
    for name, spec in SHAPES.items():
        layer = pgm.make_net([spec])[0]
        cin, cout, groups, k, pad = layer["cin"], layer["cout"], layer["groups"], layer["k"], layer["pad"]
        expected = {
            "dw": groups == cin and k == 3,
            "pw": k == 1 and pad == 0,
            "g": 1 < groups < cin,
            "dil": layer["dilation"] > 1 and groups > 1,
        }[name.split("_")[0].rstrip("0123456789")]
        if not expected:
            raise SystemExit(f"golden_conv_groups: shape {name} is not what its name says")
    if not (SHAPES["dw_mult"][2] == 2 * SHAPES["dw_mult"][1] and min(SHAPES["dw_g300"][-1]["groups"], SHAPES["g260"][-1]["groups"]) > 255):
        raise SystemExit("golden_conv_groups: the channel multiplier or the group counts changed")
    if not any(pgm.make_net([s])[0]["h"] != pgm.make_net([s])[0]["w_in"] for s in SHAPES.values()):
        raise SystemExit("golden_conv_groups: no shape has a non-square input")


# --- Inference in a lower-precision execution type -------------------------------------------

_FLOAT32 = struct.Struct("<f")


class F32:
    """A float32 number with the two operations a layer sum needs.

    layer_forward_plain() of the base file works on anything that can be multiplied and
    added, so with these it forms its sums in float32. A product or a sum of two float32
    values is exact in Python's float64 (for the magnitudes that occur here), and rounding
    it to float32 gives the correctly rounded float32 result.
    """

    __slots__ = ("v",)

    def __init__(self, value: float) -> None:
        self.v = _FLOAT32.unpack(_FLOAT32.pack(value))[0]

    def __add__(self, other: "F32") -> "F32":
        return F32(self.v + other.v)

    def __mul__(self, other: "F32") -> "F32":
        return F32(self.v * other.v)


def bias_index(layer: dict, element: int) -> int:
    """Output channel (conv2d) or output (linear) that an output element belongs to."""
    return element // (layer["oh"] * layer["ow"]) if layer["type"] == "conv2d" else element


def typed_forward(layers: list[dict], x: list[float], dtype: str) -> list[float]:
    """Inference with every tensor stored as fp16 or int8, as the runtime computes it.

    fp16: the float32 sum of the stored inputs and parameters, starting from the bias;
    then the fused activation; then one rounding to fp16. int8: the integer sum of the
    stored integers, converted with the input and weight scales and added to the bias
    in float32; then the fused activation and one rounding to int8. Raises ga.Fragile
    when the rounding of a value depends on how a tie is resolved.
    """
    x = [ga.robust_cast(v, dtype, pgm.ACT_SCALE) for v in x]
    for layer in layers:
        kind = layer["type"]
        if kind == "flatten":
            continue
        if kind not in ("conv2d", "linear"):
            raise SystemExit(f"golden_conv_groups: no typed model of a {kind} layer")
        function = pgm.ACTIVATIONS[layer["act"]][0] if layer.get("act") else (lambda v: v)
        if dtype == "int8":
            wq = [pgm.qint8_raw(v, INT8_WEIGHT_SCALE) for v in layer["w"]]
            if wq != [pgm.qint8_raw(v, pgm.WEIGHT_SCALE) for v in layer["w"]]:
                raise SystemExit("golden_conv_groups: the test builder would store other int8 weights")
            bq = [pgm.qint8_raw(v, pgm.BIAS_SCALE) for v in layer["b"]]
            xq = [float(pgm.qint8_raw(v, pgm.ACT_SCALE)) for v in x]
            integers = dict(layer, act=None, w=[float(q) for q in wq], b=[0.0] * len(bq))
            acc_q = pgm.layer_forward_plain(integers, xq, {}, None)
            if any(a != int(a) or abs(a) >= 2 ** 24 for a in acc_q):
                raise SystemExit("golden_conv_groups: integer sums must be exact in float32")
            rescale = F32(pgm.ACT_SCALE), F32(INT8_WEIGHT_SCALE)
            sums = [(F32(float(bq[bias_index(layer, i)]) * pgm.BIAS_SCALE) + F32(a) * rescale[0] * rescale[1]).v for i, a in enumerate(acc_q)]
        else:
            stored = dict(layer, act=None, w=[F32(ga.robust_cast(v, dtype, 1.0)) for v in layer["w"]],
                          b=[F32(ga.robust_cast(v, dtype, 1.0)) for v in layer["b"]])
            sums = [v.v for v in pgm.layer_forward_plain(stored, [F32(v) for v in x], {}, None)]
        x = [ga.robust_cast(function(v), dtype, pgm.ACT_SCALE) for v in sums]
    return x


def typed_cases(prefix: str, layers: list[dict], n_in: int, input_scale: float = 1.0,
                dtypes: tuple[str, ...] = ("fp16", "int8")) -> dict[str, Iterable[float] | float]:
    """Inference of `layers` in fp32 and in the given lower-precision types.

    fp32 uses the first INFERENCE_SAMPLES samples; the other types use the first ones
    without a value on a rounding boundary and list their numbers.
    """
    out: dict[str, Iterable[float] | float] = {}
    out[f"{prefix}_fp32"] = [v for sample in range(INFERENCE_SAMPLES)
                             for v in pgm.net_forward(layers, typed_inputs(n_in, sample, input_scale))[0]]
    for dtype in dtypes:
        samples: list[int] = []
        values: list[float] = []
        for sample in range(SAMPLE_CANDIDATES):
            x = typed_inputs(n_in, sample, input_scale)
            try:
                result = typed_forward(layers, x, dtype)
            except ga.Fragile:
                continue
            if dtype == "fp16" and max(abs(a - b) for a, b in zip(result, pgm.net_forward(layers, x)[0])) > 0.05:
                raise SystemExit(f"golden_conv_groups: {prefix}: the fp16 model is far from the float model")
            samples.append(sample)
            values += result
            if len(samples) == INFERENCE_SAMPLES:
                break
        if len(samples) != INFERENCE_SAMPLES:
            raise SystemExit(f"golden_conv_groups: not enough usable samples for {prefix} in {dtype}")
        out[f"{prefix}_{dtype}_samples"] = samples
        out[f"{prefix}_{dtype}"] = values
    return out


def case_convg_layers() -> dict[str, Iterable[float] | float]:
    """Every shape of SHAPES as one layer: inference in all execution types and the gradients.

    The gradients are those of the convolution itself for sample 0 and a fixed gradient at
    its output: with respect to the input, the weights and the bias. (A fused activation
    is not part of the backward kernel; the caller applies its derivative first.)
    """
    check_model()
    out: dict[str, Iterable[float] | float] = {}
    for name, spec in SHAPES.items():
        layers = typed_layers([spec])
        n_in = pgm.input_elements([spec])
        out.update(typed_cases(name, layers, n_in))

        layer = dict(layers[0], act=None)
        x = typed_inputs(n_in, 0)
        grad_output = ga.grad_pattern(layer["cout"] * layer["oh"] * layer["ow"])
        grads = {"w": [0.0] * len(layer["w"]), "b": [0.0] * len(layer["b"])}
        out[f"{name}_grad_output"] = grad_output
        out[f"{name}_grad_input"] = pgm.layer_backward(layer, x, grad_output, {}, grads, False)
        out[f"{name}_grad_weights"] = grads["w"]
        out[f"{name}_grad_bias"] = grads["b"]
    return out


# --- Networks ----------------------------------------------------------------------------------

# A MobileNetV1-style stack: a 3x3 stem with stride 2, then twice depthwise 3x3 and pointwise
# 1x1, every convolution with a fused ReLU6.
MOBILE_BLOCKS = [
    conv(2, 4, 7, 6, 3, 1, 2, act="relu6"),            # stem          -> 4 x 4 x 3
    conv(4, 4, 4, 3, 3, 1, 1, groups=4, act="relu6"),  # depthwise     -> 4 x 4 x 3
    conv(4, 6, 4, 3, 1, 0, 1, act="relu6"),            # pointwise     -> 6 x 4 x 3
    conv(6, 6, 4, 3, 3, 1, 2, groups=6, act="relu6"),  # depthwise / 2 -> 6 x 2 x 2
    conv(6, 8, 2, 2, 1, 0, 1, act="relu6"),            # pointwise     -> 8 x 2 x 2
]
MOBILE_NET = MOBILE_BLOCKS + [("flatten", 32), ("linear", 32, 3), ("softmax", 3)]
# Inputs scaled by this factor drive the fused ReLU6 of the blocks into all three of its regions.
MOBILE_WIDE_INPUT_SCALE = 8.0

# Grouped convolutions with standalone activation layers: two groups of two channels, a
# channel multiplier with stride 2, a grouped pointwise convolution.
GROUPED_NET = [
    conv(4, 4, 5, 4, 3, 1, 1, groups=2), ("relu", 80),   # -> 4 x 5 x 4
    conv(4, 8, 5, 4, 3, 1, 2, groups=4), ("tanh", 48),   # -> 8 x 3 x 2
    conv(8, 4, 3, 2, 1, 0, 1, groups=2),                 # -> 4 x 3 x 2
    ("flatten", 24), ("linear", 24, 3), ("softmax", 3),
]

# Dilation combined with groups, trained with a regression loss.
DILATED_NET = [
    conv(2, 4, 5, 5, 3, 2, 1, groups=2, dilation=2, act="tanh"),  # channel multiplier -> 4 x 5 x 5
    conv(4, 4, 5, 5, 3, 2, 2, groups=2, dilation=2),              # two groups, stride 2 -> 4 x 3 x 3
    ("flatten", 36), ("linear", 36, 2),
]


def case_convg_mobile_inference() -> dict[str, Iterable[float] | float]:
    """The MobileNetV1-style blocks in fp32, fp16 and int8, and with inputs that saturate ReLU6."""
    layers = typed_layers(MOBILE_BLOCKS)
    n_in = pgm.input_elements(MOBILE_BLOCKS)
    out = typed_cases("blocks", layers, n_in)
    # int8 activations with the scale 1/64 end at 127/64, below the upper bound of ReLU6.
    out.update(typed_cases("wide", layers, n_in, MOBILE_WIDE_INPUT_SCALE, ("fp16",)))
    out["wide_input_scale"] = MOBILE_WIDE_INPUT_SCALE

    below = inside = above = 0
    for sample in range(INFERENCE_SAMPLES):
        for cache in pgm.net_forward(layers, typed_inputs(n_in, sample, MOBILE_WIDE_INPUT_SCALE))[2]:
            below += sum(1 for v in cache["pre_activation"] if v < 0.0)
            inside += sum(1 for v in cache["pre_activation"] if 0.0 < v < 6.0)
            above += sum(1 for v in cache["pre_activation"] if v > 6.0)
    if min(below, inside, above) == 0:
        raise SystemExit(f"golden_conv_groups: wide inputs miss a region of ReLU6 ({below}, {inside}, {above})")
    return out


TRAINING = {
    "mobile": (MOBILE_NET, "ce", "one_hot"),
    "grouped": (GROUPED_NET, "ce", "one_hot"),
    "dilated": (DILATED_NET, "mse", "regression"),
}
TRAINING_SAMPLES = 6
TRAINING_BATCH = 2


def training(name: str, optimizer: str) -> dict[str, Iterable[float] | float]:
    """A few optimizer steps: the gradients of the weights and the bias of every layer, and
    the input gradients of all layers but the first, enter the trained parameters."""
    spec, loss, targets = TRAINING[name]
    return pgm.training_case(spec, loss, targets, optimizer, 0.05 if optimizer == "sgd" else 0.01, TRAINING_BATCH, TRAINING_SAMPLES)


CASES = {
    "convg_layers": case_convg_layers,
    "convg_mobile_inference": case_convg_mobile_inference,
}
for _name in TRAINING:
    for _optimizer in ("sgd", "adam"):
        CASES[f"convg_{_name}_{_optimizer}"] = functools.partial(training, _name, _optimizer)
