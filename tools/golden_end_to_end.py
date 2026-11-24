"""Golden cases for the end-to-end tests: whole networks that combine the features.

Loaded by python_golden_model.py (see load_extension_cases there); the C++
counterpart is tests/test_end_to_end.cpp, which builds the same networks,
compares what one runtime computes with the numbers printed here, and then
requires partitions, clusters and a device that reboots from a checkpoint to
reproduce the single runtime bit for bit.

Nothing is computed in a new way here. The networks are put together from the
reference code of the topics:

- float32 networks run on the float64 kernels of python_golden_model.py, the
  graph and Add of golden_graph.py and the LSTM/GRU, truncated BPTT and
  gradient clipping of golden_recurrent.py. The one addition is global average
  pooling ("gap"), which a MobileNet needs between its last convolution and
  its classifier; self_check() compares its gradient, inside whole networks,
  with finite differences.
- int8 networks with scales from the model run on the integer model of
  golden_quant.py, which also trains the classifier head.

Networks
--------

    mbv1        MobileNetV1 style: 3x3 stem with stride 2, two depthwise 3x3 /
                pointwise 1x1 pairs (one with stride 2), every convolution with a
                fused ReLU6, global average pooling, Flatten, Linear, Softmax.
    mbv2        MobileNetV2 style: stem, three inverted residual blocks
                (pointwise expansion with ReLU6, depthwise 3x3 with ReLU6, linear
                pointwise projection), the first and the third with an Add over the
                block, the second with stride 2; a last pointwise convolution,
                global average pooling, Flatten, Linear, Softmax.
    lstm_cls    LSTM over 6 steps, the last state into Linear and Softmax.
    gru_cls     GRU over 6 steps, the last state into Linear (logits).
    stack       LSTM that returns its sequence, GRU, Linear, Softmax.
    skip_gru    Linear with a fused Tanh, a GRU over its output as a sequence, an
                Add of the two (x + GRU(x)), Linear, Softmax.

The convolution weights of mbv1 and mbv2 are three times exact_params(): with
the plain values the signal fades from layer to layer and the output hardly
depends on the input. With the factor, about half of the ReLU6 outputs are
non-zero, some reach 6, and the output follows the input; self_check()
verifies it. The C++ test passes the same weights with LayerSpec::with_weights.

In int8 the two MobileNets take 8-bit pixels (input scale 1/255, zero point
-128), have per-channel weight scales on the depthwise layers and the stem,
one scale on the other layers, a zero point on every tensor, and all
convolutions frozen in the model image: the classifier head is trained, from
pixels (ModelRuntime::train_sample_u8).

Only the standard library is used, like in the base file.
"""

from __future__ import annotations

import functools
import math
from typing import Iterable

import golden_graph as gg
import golden_quant as gq
import golden_recurrent as gr
import python_golden_model as pgm

CONV_WEIGHT_FACTOR = 3.0
INPUT_FACTOR = 2.0  # float inputs of the MobileNets: INPUT_FACTOR * exact_inputs()
KINK_MARGIN = 1.0e-6  # a ReLU6 input this close to 0 or 6 (and not on it) could fall on either side in float32


# --- float32 networks: the nodes of golden_recurrent.py plus global average pooling -------------


def gap(channels: int, h: int, w: int) -> dict:
    """Global average pooling over h x w: AdaptiveAvgPool2d with a 1 x 1 output."""
    return gg.layer(("gap", channels, h, w))


def make_net(spec: list) -> list[dict]:
    """gr.make_net() for a spec that may contain gap(); convolution weights get CONV_WEIGHT_FACTOR."""
    nodes_spec = gr.as_nodes(spec)
    plain = [dict(node, item=("flatten", node["item"][1] * node["item"][2] * node["item"][3])) if node["item"][0] == "gap" else node
             for node in nodes_spec]
    nodes = gr.make_net(plain)
    for made, node in zip(nodes, nodes_spec):
        if node["item"][0] == "gap":
            made["layer"] = {"type": "gap", "c": node["item"][1], "n": node["item"][2] * node["item"][3]}
        elif made["layer"]["type"] == "conv2d":
            made["layer"]["w"] = [CONV_WEIGHT_FACTOR * v for v in made["layer"]["w"]]
    return nodes


def input_elements(spec: list) -> int:
    return gr.input_elements(spec)


def forward(nodes: list[dict], x: list[float], states: list[dict | None], check_kinks: bool = False) -> tuple[list[float], list[list[float]], list[dict]]:
    """gr.net_forward() with the gap node."""
    outputs: list[list[float]] = []
    caches: list[dict] = []
    for index, node in enumerate(nodes):
        made = node["layer"]
        inputs = [x if source < 0 else outputs[source] for source in node["inputs"]]
        cache: dict = {}
        if made["type"] == "gap":
            c, n = made["c"], made["n"]
            outputs.append([sum(inputs[0][ch * n:(ch + 1) * n]) / n for ch in range(c)])
        elif made["type"] in gr.GATES:
            outputs.append(gr.recurrent_forward(made, inputs[0], states[index], cache))
        else:
            outputs.append(gg.node_forward(made, inputs, cache, None))
        if check_kinks and made.get("act") == "relu6":
            for value in cache["pre_activation"]:
                if 0.0 < abs(value) < KINK_MARGIN or 0.0 < abs(value - 6.0) < KINK_MARGIN:
                    raise SystemExit("golden_end_to_end: a ReLU6 input lies next to a kink; choose other data")
        caches.append(cache)
    return outputs[-1], outputs, caches


def backward(nodes: list[dict], x: list[float], outputs: list[list[float]], caches: list[dict], g_out: list[float],
             grads: list[dict | None], fused_loss: bool, window: int, stop: int = 0) -> list[float] | None:
    """gr.net_backward() with the gap node: every input of a channel gets 1/n of the channel's gradient."""
    at_output: list[list[float] | None] = [None] * len(nodes)
    at_output[-1] = g_out
    at_input: list[list[float] | None] = [None]

    def give(source: int, g: list[float]) -> None:
        held = at_input if source < 0 else at_output
        slot = 0 if source < 0 else source
        held[slot] = list(g) if held[slot] is None else [a + b for a, b in zip(held[slot], g)]

    for index in range(len(nodes) - 1, stop - 1, -1):
        made, g = nodes[index]["layer"], at_output[index]
        if g is None:
            raise SystemExit(f"golden_end_to_end: node {index} got no gradient")
        last = fused_loss and index == len(nodes) - 1
        if made["type"] == "add":
            if made.get("act") and not (last and made["act"] == "sigmoid"):
                g = pgm.activation_backward(made["act"], caches[index]["pre_activation"], g)
            for source in nodes[index]["inputs"]:
                give(source, g)
            continue
        source = nodes[index]["inputs"][0]
        if made["type"] == "gap":
            give(source, [g[ch] / made["n"] for ch in range(made["c"]) for _ in range(made["n"])])
        elif made["type"] in gr.GATES:
            if grads[index] is None:
                raise SystemExit("golden_end_to_end: a gradient cannot pass a recurrent layer that is not trained")
            give(source, gr.recurrent_backward(made, caches[index], g, grads[index], window))
        else:
            give(source, pgm.layer_backward(made, x if source < 0 else outputs[source], g, caches[index], grads[index], last))
    return at_input[0]


def train(nodes: list[dict], samples: list[tuple[list[float], list[float]]], loss_kind: str, optimizer: pgm.Optimizer, batch: int,
          mode: str = "full", frozen_prefix: int = 0, window: int = 0, clip_norm: float = 0.0) -> tuple[list[float], list[float]]:
    """gr.net_train() on forward() and backward(): the losses and the clip factor of every micro batch."""
    layers = gr.net_layers(nodes)
    trained = gr.trained_nodes(nodes, mode, frozen_prefix)
    stop = trained.index(True)
    fused = loss_kind in pgm.FUSED_LOSSES
    losses: list[float] = []
    factors: list[float] = []
    for start in range(0, len(samples), batch):
        grads = gr.empty_grads(nodes, trained)
        chunk = samples[start:start + batch]
        for x, target in chunk:
            pred, outputs, caches = forward(nodes, x, gr.zero_states(nodes), check_kinks=True)
            losses.append(pgm.loss_value(loss_kind, pred, target))
            backward(nodes, x, outputs, caches, pgm.loss_gradient(loss_kind, pred, target), grads, fused, window, stop)
        factors.append(gr.clip_gradients(grads, len(chunk), clip_norm))
        optimizer.apply(layers, grads, len(chunk))
    return losses, factors


# name -> (spec, loss, target mode, factor of the float inputs)
MBV1 = [
    ("conv2d", 3, 4, 8, 8, 3, 1, 2, "relu6"),  # stem -> 4 x 4 x 4
    ("conv2d", 4, 4, 4, 4, 3, 1, 1, "relu6", {"groups": 4}),  # depthwise
    ("conv2d", 4, 8, 4, 4, 1, 0, 1, "relu6"),  # pointwise -> 8 x 4 x 4
    ("conv2d", 8, 8, 4, 4, 3, 1, 2, "relu6", {"groups": 8}),  # depthwise, stride 2 -> 8 x 2 x 2
    ("conv2d", 8, 8, 2, 2, 1, 0, 1, "relu6"),  # pointwise
    gap(8, 2, 2),
    ("flatten", 8),
    ("linear", 8, 3),
    ("softmax", 3),
]
MBV2 = [
    gg.layer(("conv2d", 3, 4, 8, 8, 3, 1, 2, "relu6")),  # 0: stem -> 4 x 4 x 4
    gg.layer(("conv2d", 4, 8, 4, 4, 1, 0, 1, "relu6")),  # 1: block A, expansion
    gg.layer(("conv2d", 8, 8, 4, 4, 3, 1, 1, "relu6", {"groups": 8})),  # 2: depthwise
    gg.layer(("conv2d", 8, 4, 4, 4, 1, 0, 1)),  # 3: linear projection
    gg.add(64, 0, 3),  # 4: skip over block A
    gg.layer(("conv2d", 4, 8, 4, 4, 1, 0, 1, "relu6")),  # 5: block B, expansion
    gg.layer(("conv2d", 8, 8, 4, 4, 3, 1, 2, "relu6", {"groups": 8})),  # 6: depthwise, stride 2 -> 8 x 2 x 2
    gg.layer(("conv2d", 8, 6, 2, 2, 1, 0, 1)),  # 7: projection -> 6 x 2 x 2
    gg.layer(("conv2d", 6, 12, 2, 2, 1, 0, 1, "relu6")),  # 8: block C, expansion
    gg.layer(("conv2d", 12, 12, 2, 2, 3, 1, 1, "relu6", {"groups": 12})),  # 9: depthwise
    gg.layer(("conv2d", 12, 6, 2, 2, 1, 0, 1)),  # 10: projection
    gg.add(24, 7, 10),  # 11: skip over block C
    gg.layer(("conv2d", 6, 8, 2, 2, 1, 0, 1, "relu6")),  # 12: last convolution
    gap(8, 2, 2),  # 13
    gg.layer(("flatten", 8)),  # 14
    gg.layer(("linear", 8, 3)),  # 15
    gg.layer(("softmax", 3)),  # 16
]
STEPS = 6  # time steps of the recurrent networks
LSTM_CLS = [("lstm", 3, 6, STEPS), ("linear", 6, 3), ("softmax", 3)]
GRU_CLS = [("gru", 3, 6, STEPS), ("linear", 6, 3)]
STACK = [("lstm", 3, 5, STEPS, "seq"), ("gru", 5, 4, STEPS), ("linear", 4, 3), ("softmax", 3)]
SKIP_GRU = [gg.layer(("linear", 2 * STEPS, 2 * STEPS, "tanh")), gg.layer(("gru", 2, 2, STEPS, "seq")), gg.add(2 * STEPS, 0, 1),
            gg.layer(("linear", 2 * STEPS, 3)), gg.layer(("softmax", 3))]

NETWORKS: dict[str, tuple[list, str, str, float]] = {
    "mbv1": (MBV1, "ce", "one_hot", INPUT_FACTOR),
    "mbv2": (MBV2, "ce", "one_hot", INPUT_FACTOR),
    "lstm_cls": (LSTM_CLS, "ce", "one_hot", 1.0),
    "gru_cls": (GRU_CLS, "softmax_ce", "one_hot", 1.0),
    "stack": (STACK, "ce", "one_hot", 1.0),
    "skip_gru": (SKIP_GRU, "ce", "one_hot", 1.0),
}

INFERENCE_SAMPLES = 2
BATCH = 2

# network -> training runs: (key, optimizer, learning rate, samples, options of train()).
# A window of STEPS is back-propagation through the whole sequence; `samples` that is not a
# multiple of BATCH ends with a shorter micro batch.
RUNS: dict[str, list[tuple[str, str, float, int, dict]]] = {
    "mbv1": [("sgd", "sgd", 0.01, 6, {}), ("adam", "adam", 0.005, 6, {})],
    "mbv2": [("sgd", "sgd", 0.01, 6, {}), ("momentum", "momentum", 0.005, 6, {})],
    "lstm_cls": [("head_sgd", "sgd", 0.05, 6, {"mode": "last"}), ("bptt_sgd", "sgd", 0.05, 6, {"window": STEPS}),
                 ("bptt_adam_clip", "adam", 0.01, 6, {"window": STEPS, "clip_norm": 0.05})],
    "gru_cls": [("tbptt_sgd", "sgd", 0.05, 6, {"window": 3}), ("bptt_adam_uneven", "adam", 0.01, 5, {"window": STEPS})],
    "stack": [("bptt_sgd", "sgd", 0.05, 6, {"window": STEPS}), ("prefix_momentum", "momentum", 0.05, 6, {"mode": "prefix", "frozen_prefix": 1, "window": 4})],
    "skip_gru": [("bptt_sgd", "sgd", 0.05, 6, {"window": STEPS}), ("bptt_adam", "adam", 0.01, 6, {"window": STEPS})],
}


def float_samples(name: str, count: int) -> list[tuple[list[float], list[float]]]:
    spec, _, target_mode, factor = NETWORKS[name]
    nodes = make_net(spec)
    n_in = input_elements(spec)
    n_out = len(forward(nodes, [0.0] * n_in, gr.zero_states(nodes))[0])
    return [([factor * v for v in pgm.exact_inputs(n_in, s)], pgm.exact_targets(n_out, s, target_mode)) for s in range(count)]


def float_case(name: str) -> dict[str, Iterable[float] | float]:
    """Inference (every layer output of INFERENCE_SAMPLES samples) and the training runs of a network."""
    spec, loss_kind, _, factor = NETWORKS[name]
    out: dict[str, Iterable[float] | float] = {"input_factor": factor, "conv_weight_factor": CONV_WEIGHT_FACTOR}
    trace: list[float] = []
    outputs: list[float] = []
    nodes = make_net(spec)
    for x, _ in float_samples(name, INFERENCE_SAMPLES):
        result, layer_outputs, _ = forward(nodes, x, gr.zero_states(nodes))
        for values in layer_outputs:
            trace += values
        outputs += result
    out["trace"] = trace
    out["output"] = outputs
    for key, opt_kind, lr, count, options in RUNS[name]:
        nodes = make_net(spec)
        samples = float_samples(name, count)
        optimizer = pgm.Optimizer(opt_kind, gr.net_layers(nodes), lr)
        losses, factors = train(nodes, samples, loss_kind, optimizer, BATCH, **options)
        if options.get("clip_norm") and not any(f < 1.0 for f in factors):
            raise SystemExit(f"golden_end_to_end: {name} {key}: the gradient is never clipped")
        if losses[-1] >= losses[0] and name.startswith("mbv"):
            pass  # six samples of three classes: the loss of single samples need not fall
        out[f"{key}_losses"] = losses
        out[f"{key}_final_trainable"] = pgm.net_trainable(gr.net_layers(nodes))
        out[f"{key}_final_output"] = forward(nodes, samples[0][0], gr.zero_states(nodes))[0]
        out[f"{key}_clip_factors"] = factors
        out[f"{key}_samples"] = float(count)
        out[f"{key}_learning_rate"] = lr
    return out


# --- int8 networks: the integer model of golden_quant.py ---------------------------------------------

PIXELS = gq.U8_INPUT  # scale 1/255, zero point -128: a pixel p is the int8 value p - 128
RELU6_OUT = (6.0 / 255.0, -128)  # the whole int8 range for [0, 6]

MBV1_INT8 = [
    gq.conv(3, 4, 8, 8, 3, 1, 2, act="relu6", wscales=[1 / 100, 1 / 110, 1 / 120, 1 / 130], out=RELU6_OUT, frozen=True),
    gq.conv(4, 4, 4, 4, 3, 1, 1, groups=4, act="relu6", wscales=[1 / 105, 1 / 115, 1 / 125, 1 / 135], out=RELU6_OUT, frozen=True),
    gq.conv(4, 8, 4, 4, 1, 0, 1, act="relu6", wscales=[1 / 120], out=RELU6_OUT, frozen=True),
    gq.conv(8, 8, 4, 4, 3, 1, 2, groups=8, act="relu6", wscales=[1 / 100, 1 / 104, 1 / 108, 1 / 112, 1 / 116, 1 / 120, 1 / 124, 1 / 128],
            out=RELU6_OUT, frozen=True),
    gq.conv(8, 8, 2, 2, 1, 0, 1, act="relu6", wscales=[1 / 110], out=(0.02, -128), frozen=True),
    gq.avgpool2d(8, 2, 2, 1, 1, out=(0.016, -128)),
    gq.unary("flatten", 8, out=(0.016, -128)),
    gq.linear(8, 3, wscales=[1 / 150], out=(0.03, 4)),
    gq.unary("softmax", 3, out=(1 / 256, -128)),
]
MBV2_INT8 = [
    gq.conv(3, 4, 8, 8, 3, 1, 2, act="relu6", wscales=[1 / 100, 1 / 110, 1 / 120, 1 / 130], out=RELU6_OUT, frozen=True),  # 0
    gq.conv(4, 8, 4, 4, 1, 0, 1, act="relu6", wscales=[1 / 120], out=RELU6_OUT, frozen=True),  # 1
    gq.conv(8, 8, 4, 4, 3, 1, 1, groups=8, act="relu6", wscales=[1 / 100, 1 / 104, 1 / 108, 1 / 112, 1 / 116, 1 / 120, 1 / 124, 1 / 128],
            out=RELU6_OUT, frozen=True),  # 2
    gq.conv(8, 4, 4, 4, 1, 0, 1, wscales=[1 / 115], out=(0.09, 10), frozen=True),  # 3: projection, both signs
    gq.add(64, 0, 3, out=(0.1, -8)),  # 4: two inputs with different scales and zero points
    gq.conv(4, 8, 4, 4, 1, 0, 1, act="relu6", wscales=[1 / 125], out=RELU6_OUT, frozen=True),  # 5
    gq.conv(8, 8, 4, 4, 3, 1, 2, groups=8, act="relu6", wscales=[1 / 101, 1 / 105, 1 / 109, 1 / 113, 1 / 117, 1 / 121, 1 / 125, 1 / 129],
            out=RELU6_OUT, frozen=True),  # 6
    gq.conv(8, 6, 2, 2, 1, 0, 1, wscales=[1 / 118], out=(0.08, -12), frozen=True),  # 7
    gq.conv(6, 12, 2, 2, 1, 0, 1, act="relu6", wscales=[1 / 122], out=RELU6_OUT, frozen=True),  # 8
    gq.conv(12, 12, 2, 2, 3, 1, 1, groups=12, act="relu6",
            wscales=[1 / 100, 1 / 103, 1 / 106, 1 / 109, 1 / 112, 1 / 115, 1 / 118, 1 / 121, 1 / 124, 1 / 127, 1 / 130, 1 / 133], out=RELU6_OUT,
            frozen=True),  # 9
    gq.conv(12, 6, 2, 2, 1, 0, 1, wscales=[1 / 119], out=(0.1, 6), frozen=True),  # 10
    gq.add(24, 7, 10, out=(0.12, 3)),  # 11
    gq.conv(6, 8, 2, 2, 1, 0, 1, act="relu6", wscales=[1 / 117], out=RELU6_OUT, frozen=True),  # 12
    gq.avgpool2d(8, 2, 2, 1, 1, out=(0.02, -128)),  # 13
    gq.unary("flatten", 8, out=(0.02, -128)),  # 14
    gq.linear(8, 3, wscales=[1 / 150], out=(0.03, -2)),  # 15
    gq.unary("softmax", 3, out=(1 / 256, -128)),  # 16
]
INT8_NETWORKS = {"mbv1": MBV1_INT8, "mbv2": MBV2_INT8}
INT8_SAMPLES = 6
INT8_INFERENCE_SAMPLES = 3
# network -> head training runs: (key, optimizer, learning rate)
INT8_RUNS = {"mbv1": [("sgd", "sgd", 0.05), ("adam", "adam", 0.02)], "mbv2": [("sgd", "sgd", 0.05), ("momentum", "momentum", 0.05)]}


def int8_model(name: str) -> dict:
    """The model of golden_quant.py with the convolution weights of the float network."""
    model = gq.model_from(INT8_NETWORKS[name], PIXELS)
    for layer in model["layers"]:
        if layer["type"] == "conv2d":
            layer["w"] = [CONV_WEIGHT_FACTOR * v for v in layer["w"]]
            layer["wq"] = [gq.quantize(v, layer["row_scale"][i // layer["per_row"]]) for i, v in enumerate(layer["w"])]
            if any(abs(q) >= 127 for q in layer["wq"]):
                raise SystemExit("golden_end_to_end: a weight scale is too fine for the weights")
    return model


def pixel_input(model: dict, sample: int) -> list[int]:
    n = gq.input_elements(model["layers"][0])
    zero_point = model["input"][1]
    return [max(-128, min(127, p + zero_point)) for p in gq.pixels(n, sample)]


def int8_case(name: str) -> dict[str, Iterable[float] | float]:
    """The int8 trace of INT8_INFERENCE_SAMPLES pixel samples and the head training runs."""
    model = int8_model(name)
    n = gq.input_elements(model["layers"][0])
    out = gq.quant_values(model)
    out["conv_weight_factor"] = CONV_WEIGHT_FACTOR
    out["pixels"] = [float(p) for sample in range(INT8_SAMPLES) for p in gq.pixels(n, sample)]
    trace: list[float] = []
    outputs: list[float] = []
    for sample in range(INT8_INFERENCE_SAMPLES):
        tensors = gq.run_int8(model, pixel_input(model, sample))
        for tensor in tensors:
            trace += tensor
        outputs += gq.model_output(model, tensors)
    out["trace"] = trace
    out["output"] = outputs
    for key, opt_kind, lr in INT8_RUNS[name]:
        run = gq.head_training(int8_model(name), "ce", opt_kind, lr, BATCH, INT8_SAMPLES, from_pixels=True)
        for field in ("losses", "head_weights_q", "head_bias", "final_output_q", "final_output"):
            out[f"{key}_{field}"] = run[field]
        out[f"{key}_learning_rate"] = lr
    out["samples"] = float(INT8_SAMPLES)
    return out


# --- Self-checks -----------------------------------------------------------------------------------------
#
# python3 tools/golden_end_to_end.py runs them (CTest: edgeist_golden_end_to_end_check). They
# are kept out of the cases, which every test binary computes.


def check_networks_are_alive() -> None:
    """In every MobileNet the ReLU6 layers are neither dead nor always saturated, and the output follows the input."""
    for name in ("mbv1", "mbv2"):
        spec = NETWORKS[name][0]
        nodes = make_net(spec)
        results = []
        saturated = 0
        for x, _ in float_samples(name, 3):
            result, outputs, _ = forward(nodes, x, gr.zero_states(nodes))
            results.append(result)
            for node, values in zip(nodes, outputs):
                if node["layer"].get("act") == "relu6":
                    active = sum(1 for v in values if 0.0 < v) / len(values)
                    saturated += sum(1 for v in values if v == 6.0)
                    if not 0.25 <= active <= 0.9:
                        raise SystemExit(f"golden_end_to_end: {name}: a ReLU6 layer has {active:.0%} active outputs")
        if saturated == 0:
            raise SystemExit(f"golden_end_to_end: {name}: no ReLU6 output reaches 6")
        if max(abs(a - b) for a, b in zip(results[0], results[1])) < 0.02:
            raise SystemExit(f"golden_end_to_end: {name}: the output does not depend on the input")
        model = int8_model(name)
        seen: list[set] = [set() for _ in model["layers"]]
        for sample in range(INT8_INFERENCE_SAMPLES):
            for values, tensor in zip(seen, gq.run_int8(model, pixel_input(model, sample))):
                values.update(tensor)
        for index, (layer, values) in enumerate(zip(model["layers"], seen)):
            if layer["type"] != "softmax" and len(values) < 4:
                raise SystemExit(f"golden_end_to_end: {name} int8: layer {index} takes only the values {sorted(values)}")
            if layer.get("act") == "relu6" and -128 not in values:
                raise SystemExit(f"golden_end_to_end: {name} int8: the ReLU6 of layer {index} never clips at 0")


def check_gradients() -> None:
    """Every gradient of the two MobileNets against central differences of the loss (some elements per block)."""
    for name in ("mbv1", "mbv2"):
        spec, loss_kind, _, _ = NETWORKS[name]
        nodes = make_net(spec)
        # Parameters and input off the exact grid, so that no ReLU6 input sits on a kink.
        for index, node in enumerate(nodes):
            made = node["layer"]
            if "w" in made:
                made["w"] = [v + 1.0e-3 * math.sin(1.0 + i + index) for i, v in enumerate(made["w"])]
                made["b"] = [v + 1.0e-3 * math.cos(2.0 + i + index) for i, v in enumerate(made["b"])]
        x, target = float_samples(name, 2)[1]
        x = [v + 1.0e-3 * math.cos(1.0 + i) for i, v in enumerate(x)]
        trained = gr.trained_nodes(nodes, "full")
        fused = loss_kind in pgm.FUSED_LOSSES

        def loss(inputs: list[float]) -> float:
            return pgm.loss_value(loss_kind, forward(nodes, inputs, gr.zero_states(nodes))[0], target)

        pred, outputs, caches = forward(nodes, x, gr.zero_states(nodes), check_kinks=True)
        grads = gr.empty_grads(nodes, trained)
        g_input = backward(nodes, x, outputs, caches, pgm.loss_gradient(loss_kind, pred, target), grads, fused, 0)
        h = 1.0e-5
        worst = 0.0
        checked = 0
        for index, node in enumerate(nodes):
            made = node["layer"]
            if "w" not in made:
                continue
            for key in ("w", "b"):
                block = made[key]
                for position in sorted({0, len(block) // 3, len(block) // 2, len(block) - 1}):
                    kept = block[position]
                    block[position] = kept + h
                    up = loss(x)
                    block[position] = kept - h
                    down = loss(x)
                    block[position] = kept
                    numeric = (up - down) / (2.0 * h)
                    worst = max(worst, abs(numeric - grads[index][key][position]))
                    checked += 1
        for position in range(0, len(x), 17):
            shifted = list(x)
            shifted[position] = x[position] + h
            up = loss(shifted)
            shifted[position] = x[position] - h
            down = loss(shifted)
            worst = max(worst, abs((up - down) / (2.0 * h) - g_input[position]))
            checked += 1
        if worst > 1.0e-6:
            raise SystemExit(f"golden_end_to_end: {name}: gradients differ from finite differences by {worst:.3g}")
        if checked < 20:
            raise SystemExit("golden_end_to_end: too few gradients were checked")


def check_reuse() -> None:
    """Without gap, forward() and train() are those of golden_recurrent.py: the same numbers."""
    for name in ("lstm_cls", "gru_cls", "stack", "skip_gru"):
        spec, loss_kind, target_mode, _ = NETWORKS[name]
        key, opt_kind, lr, count, options = RUNS[name][-1]
        nodes = make_net(spec)
        reference = gr.make_net(spec)
        samples = float_samples(name, count)
        if samples != gr.net_samples(spec, target_mode, count):
            raise SystemExit("golden_end_to_end: the samples differ from golden_recurrent.py")
        ours = train(nodes, samples, loss_kind, pgm.Optimizer(opt_kind, gr.net_layers(nodes), lr), BATCH, **options)
        theirs = gr.net_train(reference, samples, loss_kind, pgm.Optimizer(opt_kind, gr.net_layers(reference), lr), BATCH, **options)
        if ours != theirs or pgm.net_trainable(gr.net_layers(nodes)) != pgm.net_trainable(gr.net_layers(reference)):
            raise SystemExit(f"golden_end_to_end: {name} {key} differs from golden_recurrent.py")


def self_check() -> None:
    check_networks_are_alive()
    check_gradients()
    check_reuse()


CASES = {}
for _name in NETWORKS:
    CASES[f"e2e_{_name}_fp32"] = functools.partial(float_case, _name)
for _name in INT8_NETWORKS:
    CASES[f"e2e_{_name}_int8"] = functools.partial(int8_case, _name)


if __name__ == "__main__":
    self_check()
    print("golden_end_to_end: self-checks passed")
