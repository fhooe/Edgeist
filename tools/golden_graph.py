"""Golden cases for graph execution: Add and Mul layers, skip connections, gradients summed at forks.

Loaded by python_golden_model.py (see load_extension_cases there); the C++
counterpart is tests/test_graph.cpp, and doc/graph_execution.md describes what
the runtime does.

A graph is a list of nodes in execution order. A node is made with layer() or
add():

    layer(("linear", 4, 8), act="relu")      a layer of make_net() in
                                             python_golden_model.py; it reads
                                             the node before it
    layer(("linear", 8, 6), after=0)         the same, reading node 0 instead
    add(8, 0, 2, act="relu")                 element-wise sum of the outputs of
                                             nodes 0 and 2, with a fused ReLU
    mul(8, 0, 1)                             element-wise product of the outputs
                                             of nodes 0 and 1 (8 elements each)
    mul(8, 0, 1, channels=2)                 the same with one value of node 1
                                             per channel of node 0 (2 channels
                                             of 4 elements): the scaling of a
                                             squeeze-and-excitation block

Node 0 reads the model input; no other node can. The output of the last node
is the model output. A node may be read by any number of later nodes, and the
gradient at its output is then the sum of what its readers pass back. The sum
is formed reader by reader from the last one to the first, an Add giving to
its first input before its second: the order in which the runtime adds the
float32 values.

This module executes such graphs on top of the per-layer helpers of
python_golden_model.py (layer_forward, layer_backward, the losses, Optimizer),
so a chain written as a graph is computed by exactly the same code; the
self-checks at the end of this file verify that, compare every gradient of
every network below with finite differences, and are run before a case prints
anything.

Only the standard library is used, like in the base file.
"""

from __future__ import annotations

import functools
import math
from typing import Iterable

import golden_activations as ga
import golden_fused_activation as gf
import python_golden_model as pgm


# --- Graph description -----------------------------------------------------------------------


def layer(item: tuple, after: int | None = None, act: str | None = None) -> dict:
    """A layer of make_net(); `after` is the node it reads (default: the previous node),
    `act` a fused activation (Linear and Conv2d only)."""
    return {"item": item, "after": after, "act": act}


def add(elements: int, first: int, second: int, act: str | None = None) -> dict:
    """Element-wise sum of the outputs of nodes `first` and `second`, with an optional fused activation."""
    return {"item": ("add", elements), "inputs": (first, second), "act": act}


def mul(elements: int, first: int, second: int, channels: int = 1, act: str | None = None) -> dict:
    """Element-wise product of the outputs of nodes `first` and `second`, with an optional fused
    activation. `first` has `elements` values in `channels` channels; `second` has as many values
    or one per channel, which then scales every element of its channel."""
    return {"item": ("mul", elements, channels), "inputs": (first, second), "act": act}


BINARY = ("add", "mul")


def make_graph(spec: list[dict]) -> list[dict]:
    """Nodes {"layer": layer dict, "inputs": [node numbers]}; input -1 is the model input.

    The layers come from make_net(), so every parameter block gets the seed that the C++
    test builder gives it: two seeds per layer with parameters, in node order.
    """
    plain = iter(pgm.make_net([node["item"] for node in spec if node["item"][0] not in BINARY]))
    nodes: list[dict] = []
    for index, node in enumerate(spec):
        if node["item"][0] == "add":
            made = {"type": "add", "n": node["item"][1], "act": node["act"]}
            inputs = list(node["inputs"])
        elif node["item"][0] == "mul":
            made = {"type": "mul", "n": node["item"][1], "channels": node["item"][2], "act": node["act"]}
            if made["n"] % made["channels"] != 0:
                raise SystemExit("golden_graph: the channels of a mul must divide its elements")
            inputs = list(node["inputs"])
        else:
            made = next(plain)
            if node["act"]:
                if made["type"] not in ("linear", "conv2d"):
                    raise SystemExit(f"golden_graph: a {made['type']} layer has no fused activation")
                made["act"] = node["act"]
            inputs = [index - 1 if node["after"] is None else node["after"]]
        if index == 0 and inputs != [-1]:
            raise SystemExit("golden_graph: node 0 reads the model input")
        if index > 0 and not all(0 <= source < index for source in inputs):
            raise SystemExit(f"golden_graph: node {index} must read earlier nodes")
        nodes.append({"layer": made, "inputs": inputs})
    for index in range(len(nodes) - 1):
        if not any(index in node["inputs"] for node in nodes[index + 1:]):
            raise SystemExit(f"golden_graph: the output of node {index} is not read")
    return nodes


def graph_layers(nodes: list[dict]) -> list[dict]:
    return [node["layer"] for node in nodes]


# --- Execution -----------------------------------------------------------------------------------


def mul_run(made: dict, second: list[float]) -> int:
    """Consecutive elements of the first input of a mul that share one value of the second."""
    if len(second) not in (made["n"], made["channels"]):
        raise SystemExit("golden_graph: the second input of a mul has the elements of the first or one value per channel")
    return made["n"] // len(second)


def node_forward(made: dict, inputs: list[list[float]], cache: dict, rng: pgm.DropoutRng | None) -> list[float]:
    if made["type"] not in BINARY:
        return pgm.layer_forward(made, inputs[0], cache, rng)
    if made["type"] == "add":
        if len(inputs[0]) != made["n"] or len(inputs[1]) != made["n"]:
            raise SystemExit("golden_graph: add needs two inputs of its element count")
        out = [a + b for a, b in zip(inputs[0], inputs[1])]
    else:
        if len(inputs[0]) != made["n"]:
            raise SystemExit("golden_graph: the first input of a mul has its element count")
        run = mul_run(made, inputs[1])
        out = [a * inputs[1][i // run] for i, a in enumerate(inputs[0])]
    if made.get("act"):
        cache["pre_activation"] = out  # the runtime keeps the output instead, as for Linear and Conv2d
        out = [pgm.ACTIVATIONS[made["act"]][0](v) for v in out]
    return out


def graph_forward(nodes: list[dict], x: list[float], rng: pgm.DropoutRng | None = None) -> tuple[list[float], list[list[float]], list[dict]]:
    """Returns the model output, the output of every node and the caches of the layers."""
    outputs: list[list[float]] = []
    caches: list[dict] = []
    for node in nodes:
        cache: dict = {}
        outputs.append(node_forward(node["layer"], [x if source < 0 else outputs[source] for source in node["inputs"]], cache, rng))
        caches.append(cache)
    return outputs[-1], outputs, caches


def graph_backward(nodes: list[dict], x: list[float], outputs: list[list[float]], caches: list[dict], g_out: list[float],
                   grads: list[dict | None], fused_loss: bool) -> list[float]:
    """Back-propagates g_out (gradient at the model output, or at the input of its final
    function when the loss is fused with it); accumulates parameter gradients into grads
    and returns the gradient at the model input."""
    at_output: list[list[float] | None] = [None] * len(nodes)  # gradient at the output of every node
    at_output[-1] = g_out
    at_input: list[list[float] | None] = [None]

    def give(source: int, g: list[float]) -> None:
        held = at_input if source < 0 else at_output
        slot = 0 if source < 0 else source
        held[slot] = list(g) if held[slot] is None else [a + b for a, b in zip(held[slot], g)]

    for index in range(len(nodes) - 1, -1, -1):
        made, g = nodes[index]["layer"], at_output[index]
        if g is None:
            raise SystemExit(f"golden_graph: node {index} got no gradient")
        last = fused_loss and index == len(nodes) - 1
        if made["type"] in BINARY:
            if made.get("act") and not (last and made["act"] == "sigmoid"):
                g = pgm.activation_backward(made["act"], caches[index]["pre_activation"], g)
            if made["type"] == "add":
                for source in nodes[index]["inputs"]:
                    give(source, g)
            else:
                # d(a*b)/da = b and d(a*b)/db = a; a value of the second input that scales a
                # whole channel collects the products of that channel, in element order.
                first, second = nodes[index]["inputs"]
                a = x if first < 0 else outputs[first]
                b = x if second < 0 else outputs[second]
                run = mul_run(made, b)
                give(first, [gv * b[i // run] for i, gv in enumerate(g)])
                g_b = [0.0] * len(b)
                for i, gv in enumerate(g):
                    g_b[i // run] += gv * a[i]
                give(second, g_b)
        else:
            source = nodes[index]["inputs"][0]
            give(source, pgm.layer_backward(made, x if source < 0 else outputs[source], g, caches[index], grads[index], last))
    return at_input[0]


def graph_train(nodes: list[dict], samples: list[tuple[list[float], list[float]]], loss_kind: str, optimizer: pgm.Optimizer,
                batch: int, rng: pgm.DropoutRng | None = None) -> list[float]:
    """net_train() of python_golden_model.py for a graph: micro batches, per-sample losses."""
    layers = graph_layers(nodes)
    losses: list[float] = []
    fused = loss_kind in pgm.FUSED_LOSSES
    for start in range(0, len(samples), batch):
        grads = pgm.zero_grads(layers)
        chunk = samples[start:start + batch]
        for x, target in chunk:
            pred, outputs, caches = graph_forward(nodes, x, rng)
            losses.append(pgm.loss_value(loss_kind, pred, target))
            graph_backward(nodes, x, outputs, caches, pgm.loss_gradient(loss_kind, pred, target), grads, fused)
        optimizer.apply(layers, grads, len(chunk))
    return losses


def graph_input_elements(spec: list[dict]) -> int:
    return pgm.input_elements([spec[0]["item"]])


def graph_samples(spec: list[dict], target_mode: str, count: int) -> list[tuple[list[float], list[float]]]:
    n_in = graph_input_elements(spec)
    n_out = len(graph_forward(make_graph(spec), [0.0] * n_in)[0])
    return [(pgm.exact_inputs(n_in, s), pgm.exact_targets(n_out, s, target_mode)) for s in range(count)]


def training_case(spec: list[dict], loss_kind: str, target_mode: str, opt_kind: str, lr: float, batch: int,
                  sample_count: int) -> dict[str, Iterable[float] | float]:
    """training_case() of python_golden_model.py for a graph."""
    nodes = make_graph(spec)
    samples = graph_samples(spec, target_mode, sample_count)
    optimizer = pgm.Optimizer(opt_kind, graph_layers(nodes), lr)
    losses = graph_train(nodes, samples, loss_kind, optimizer, batch)
    final_output, _, _ = graph_forward(nodes, samples[0][0])
    return {"losses": losses, "final_trainable": pgm.net_trainable(graph_layers(nodes)), "final_output": final_output}


# --- Networks ------------------------------------------------------------------------------------
#
# name -> (spec, loss, target mode). tests/test_graph.cpp builds the same networks.

NETWORKS: dict[str, tuple[list[dict], str, str]] = {
    # A residual block of Linear layers: x + f(x).
    "res_linear": ([
        layer(("linear", 4, 8), act="relu"),
        layer(("linear", 8, 8), act="relu"),
        layer(("linear", 8, 8)),
        add(8, 0, 2),
        layer(("linear", 8, 3)),
    ], "softmax_ce", "one_hot"),
    # A convolutional residual block as in MobileNetV2, with groups = 1: expand 1x1,
    # 3x3, project 1x1 without activation, Add. Node 0 is the stem that produces x.
    # The images are 2x2 so that some samples pass the tie check of the int8 reference.
    "res_conv": ([
        layer(("conv2d", 1, 2, 2, 2, 3, 1, 1)),
        layer(("conv2d", 2, 4, 2, 2, 1, 0, 1), act="relu6"),
        layer(("conv2d", 4, 4, 2, 2, 3, 1, 1), act="relu6"),
        layer(("conv2d", 4, 2, 2, 2, 1, 0, 1)),
        add(8, 0, 3),
        layer(("flatten", 8)),
        layer(("linear", 8, 3)),
    ], "mse", "regression"),
    # Two residual blocks in a row: the Add of the first is the skip source of the second.
    # The second Add names the skip as its second input, the first one as its first.
    "res_double": ([
        layer(("linear", 4, 8), act="relu"),
        layer(("linear", 8, 8), act="tanh"),
        layer(("linear", 8, 8)),
        add(8, 0, 2),
        layer(("linear", 8, 8), act="relu"),
        layer(("linear", 8, 8)),
        add(8, 5, 3),
        layer(("linear", 8, 3)),
        layer(("softmax", 3)),
    ], "ce", "one_hot"),
    # A block whose Add has a fused ReLU.
    "add_relu": ([
        layer(("linear", 4, 8)),
        layer(("linear", 8, 8), act="tanh"),
        layer(("linear", 8, 8)),
        add(8, 0, 2, act="relu"),
        layer(("linear", 8, 3)),
    ], "mse", "regression"),
    # The output of node 0 has three readers: nodes 1, 2 and 4.
    "three_readers": ([
        layer(("linear", 4, 8), act="relu"),
        layer(("linear", 8, 8), act="tanh"),
        add(8, 0, 1),
        layer(("linear", 8, 8)),
        add(8, 0, 3),
        layer(("linear", 8, 3)),
    ], "mse", "regression"),
    # Two branches that both start at node 0; node 1 is read by the Add only, two nodes later.
    "branches": ([
        layer(("linear", 4, 8), act="relu"),
        layer(("linear", 8, 6), act="tanh"),
        layer(("linear", 8, 6), after=0),
        add(6, 1, 2),
        layer(("linear", 6, 3)),
    ], "mse", "regression"),
    # Node 2 reads the output of node 0 with both inputs, and node 1 reads it as well.
    "read_twice": ([
        layer(("linear", 4, 8), act="relu"),
        layer(("linear", 8, 8), act="tanh"),
        add(8, 0, 0),
        add(8, 1, 2),
        layer(("linear", 8, 3)),
    ], "mse", "regression"),
    # The Add is the last layer; its fused Sigmoid meets the binary cross-entropy.
    "add_output": ([
        layer(("linear", 4, 3)),
        layer(("linear", 3, 3), act="tanh"),
        add(3, 0, 1, act="sigmoid"),
    ], "sigmoid_bce_prob", "binary"),
    # An excitation of Linear layers: x * hard_sigmoid(W x + b). The first input of the Mul
    # is held (two readers), the second is the output of the layer directly in front of it.
    "se_linear": ([
        layer(("linear", 4, 8), act="relu"),
        layer(("linear", 8, 8), act="hard_sigmoid"),
        mul(8, 0, 1),
        layer(("linear", 8, 3)),
    ], "mse", "regression"),
    # The other way round: the gate (node 0) is held, the first input comes from the layer in
    # front of the Mul; the Mul has a fused Tanh.
    "gate_first": ([
        layer(("linear", 4, 8), act="sigmoid"),
        layer(("linear", 8, 8), act="relu"),
        mul(8, 1, 0, act="tanh"),
        layer(("linear", 8, 3)),
    ], "mse", "regression"),
    # A squeeze-and-excitation block as in MobileNetV3: x has 2 channels of 2x2, a 2x2
    # convolution over the whole map gives one value per channel (MobileNetV3 pools and then
    # applies 1x1 convolutions; the golden model has no pooling layer), and its fused
    # HardSigmoid scales the channels of x.
    "se_conv": ([
        layer(("conv2d", 1, 2, 2, 2, 3, 1, 1), act="relu"),
        layer(("conv2d", 2, 2, 2, 2, 2, 0, 1), act="hard_sigmoid"),
        mul(8, 0, 1, channels=2),
        layer(("flatten", 8)),
        layer(("linear", 8, 3)),
    ], "softmax_ce", "one_hot"),
    # The per-channel scale is held and the scaled tensor comes from the layer in front of
    # the Mul; a residual Add around the block.
    "se_residual": ([
        layer(("conv2d", 1, 2, 2, 2, 3, 1, 1), act="relu6"),
        layer(("conv2d", 2, 2, 2, 2, 2, 0, 1), act="hard_sigmoid"),
        layer(("conv2d", 2, 2, 2, 2, 3, 1, 1), after=0),
        mul(8, 2, 1, channels=2),
        add(8, 0, 3),
        layer(("flatten", 8)),
        layer(("linear", 8, 3)),
    ], "mse", "regression"),
    # A tensor multiplied with itself, once directly behind its producer and once as a held
    # tensor that another layer reads as well.
    "square": ([
        layer(("linear", 4, 8), act="tanh"),
        mul(8, 0, 0),
        layer(("linear", 8, 8), act="relu"),
        mul(8, 1, 1),
        add(8, 2, 3),
        layer(("linear", 8, 3)),
    ], "mse", "regression"),
}

TRAINING = {"sgd": 0.05, "adam": 0.01}  # optimizer -> learning rate
TRAINING_BATCH = 2
TRAINING_SAMPLES = 8


def case_training(name: str, opt_kind: str) -> dict[str, Iterable[float] | float]:
    self_check()
    spec, loss_kind, target_mode = NETWORKS[name]
    return training_case(spec, loss_kind, target_mode, opt_kind, TRAINING[opt_kind], TRAINING_BATCH, TRAINING_SAMPLES)


# --- Inference: fp32, and fp16 / int8 without rounding ties ----------------------------------------


def typed_graph_forward(nodes: list[dict], x: list[float], dtype: str) -> list[float]:
    """Inference with every tensor stored as fp16 or int8.

    An Add (a Mul) forms the float sum (product) of its stored inputs, applies its fused
    activation to it and rounds the result to the tensor type once; the other layers are those of
    golden_fused_activation.typed_forward(). Raises ga.Fragile when a value is so close to a
    rounding boundary that float32 (the runtime) and float64 (this model) could round it
    differently; see ga.robust_cast.
    """
    x = [pgm.cast(v, dtype, pgm.ACT_SCALE) for v in x]
    outputs: list[list[float]] = []
    for node in nodes:
        made = node["layer"]
        inputs = [x if source < 0 else outputs[source] for source in node["inputs"]]
        if made["type"] == "add":
            function = pgm.ACTIVATIONS[made["act"]][0] if made.get("act") else (lambda v: v)
            outputs.append([ga.robust_cast(function(a + b), dtype, pgm.ACT_SCALE) for a, b in zip(inputs[0], inputs[1])])
        elif made["type"] == "mul":
            function = pgm.ACTIVATIONS[made["act"]][0] if made.get("act") else (lambda v: v)
            run = mul_run(made, inputs[1])
            outputs.append([ga.robust_cast(function(a * inputs[1][i // run]), dtype, pgm.ACT_SCALE) for i, a in enumerate(inputs[0])])
        elif made["type"] in ("linear", "conv2d", "flatten") or made["type"] in pgm.ACTIVATIONS:
            outputs.append(gf.typed_forward([made], inputs[0], dtype, fused=True))
        else:
            raise SystemExit(f"golden_graph: no typed reference for a {made['type']} layer")
    return outputs[-1]


INFERENCE_SAMPLES = 3
INFERENCE_SAMPLE_CANDIDATES = 33  # exact_inputs() repeats after 33 samples
# Execution types below fp32 for which typed_graph_forward() is a reference. It has no
# Softmax. In fp16 the sums of a convolution behind another one land on a rounding tie so
# often (exact_params() and exact_inputs() are small dyadic numbers) that no sample of
# res_conv passes the check; its fp16 execution is compared with the fp32 results and
# across partitions in tests/test_graph.cpp instead.
TYPED_NETWORKS = {name: ("fp16", "int8") for name, (spec, _, _) in NETWORKS.items() if all(node["item"][0] != "softmax" for node in spec)}
TYPED_NETWORKS["res_conv"] = ("int8",)


def case_graph_inference() -> dict[str, Iterable[float] | float]:
    """Outputs of every network for three samples in fp32, and in fp16 and int8 for the
    first three samples without a value on a rounding boundary (their numbers are part of
    the output). `<name>_trace` holds the output of every layer for sample 0, one after
    the other."""
    self_check()
    out: dict[str, Iterable[float] | float] = {}
    for name, (spec, _, _) in NETWORKS.items():
        nodes = make_graph(spec)
        n_in = graph_input_elements(spec)
        out[f"{name}_fp32"] = [v for sample in range(INFERENCE_SAMPLES) for v in graph_forward(nodes, pgm.exact_inputs(n_in, sample))[0]]
        out[f"{name}_trace"] = [v for values in graph_forward(nodes, pgm.exact_inputs(n_in, 0))[1] for v in values]
        for dtype in TYPED_NETWORKS.get(name, ()):
            chosen: list[tuple[int, list[float]]] = []
            for sample in range(INFERENCE_SAMPLE_CANDIDATES):
                try:
                    chosen.append((sample, typed_graph_forward(nodes, pgm.exact_inputs(n_in, sample), dtype)))
                except ga.Fragile:
                    continue
                if len(chosen) == INFERENCE_SAMPLES:
                    break
            if len(chosen) != INFERENCE_SAMPLES:
                raise SystemExit(f"golden_graph: not enough usable samples for {name} in {dtype}")
            out[f"{name}_{dtype}_samples"] = [sample for sample, _ in chosen]
            out[f"{name}_{dtype}"] = [v for _, values in chosen for v in values]
    return out


# --- Self-checks ---------------------------------------------------------------------------------


def check_chain_equals_base_model() -> None:
    """A chain written as a graph is computed like the chain of python_golden_model.py."""
    for spec, loss_kind, target_mode in ((pgm.DIST_MLP, "ce", "one_hot"), (pgm.DIST_CONV, "ce", "one_hot"),
                                         (gf.FUSED_MLP, "mse", "regression")):
        as_graph = [layer(item[:-1], act=item[-1]) if isinstance(item[-1], str) else layer(item) for item in spec]
        for opt_kind, lr in TRAINING.items():
            if training_case(as_graph, loss_kind, target_mode, opt_kind, lr, 2, 4) != pgm.training_case(spec, loss_kind, target_mode, opt_kind, lr, 2, 4):
                raise SystemExit("golden_graph: a chain executed as a graph differs from the base model")


def check_add_of_one_tensor_doubles() -> None:
    """Add(x, x) is 2x: the same numbers as the chain whose first layer has doubled parameters.
    Its gradients are twice those of the chain where the chain rule says so."""
    spec = [layer(("linear", 4, 8), act="relu"), add(8, 0, 0), layer(("linear", 8, 3))]
    nodes = make_graph(spec)
    chain = pgm.make_net([("linear", 4, 8, "relu"), ("linear", 8, 3)])
    chain[0]["w"] = [2.0 * v for v in chain[0]["w"]]
    chain[0]["b"] = [2.0 * v for v in chain[0]["b"]]
    for sample in range(4):
        x = pgm.exact_inputs(4, sample)
        target = pgm.exact_targets(3, sample, "regression")
        pred, outputs, caches = graph_forward(nodes, x)
        chain_pred, chain_inputs, chain_caches = pgm.net_forward(chain, x)
        if pred != chain_pred:
            raise SystemExit("golden_graph: Add(x, x) is not 2x")
        grads = pgm.zero_grads(graph_layers(nodes))
        g_input = graph_backward(nodes, x, outputs, caches, pgm.loss_gradient("mse", pred, target), grads, False)
        chain_grads = pgm.zero_grads(chain)
        g = pgm.loss_gradient("mse", chain_pred, target)
        for li in (1, 0):
            g = pgm.layer_backward(chain[li], chain_inputs[li], g, chain_caches[li], chain_grads[li], False)
        # d/dW of f(2(Wx + b)) is twice d/dW' of f(W'x + b') at W' = 2W; the input gradient is the same.
        if grads[0]["w"] != [2.0 * v for v in chain_grads[0]["w"]] or grads[2] != chain_grads[1] or g_input != g:
            raise SystemExit("golden_graph: the gradients of Add(x, x) are not those of 2x")


def check_gradients_by_finite_differences() -> None:
    """Every parameter gradient and the input gradient of every network against central
    differences of the loss. The parameters are moved off the exact_params() grid first, so
    that no value sits exactly on the kink of a ReLU, where a difference quotient is not
    the derivative."""
    step = 1.0e-6
    for name, (spec, loss_kind, target_mode) in NETWORKS.items():
        nodes = make_graph(spec)
        layers = graph_layers(nodes)
        count = 0
        for made in layers:
            for key in ("w", "b"):
                for i in range(len(made.get(key, []))):
                    made[key][i] += 1.0e-3 * math.sin(1.0 + count)
                    count += 1
        x, target = graph_samples(spec, target_mode, 2)[1]
        x = [v + 1.0e-3 * math.cos(1.0 + i) for i, v in enumerate(x)]

        def loss(inputs: list[float]) -> float:
            return pgm.loss_value(loss_kind, graph_forward(nodes, inputs)[0], target)

        pred, outputs, caches = graph_forward(nodes, x)
        grads = pgm.zero_grads(layers)
        g_input = graph_backward(nodes, x, outputs, caches, pgm.loss_gradient(loss_kind, pred, target), grads, loss_kind in pgm.FUSED_LOSSES)
        pairs: list[tuple[float, float]] = []
        for i in range(len(x)):
            moved = list(x)
            moved[i] = x[i] + step
            up = loss(moved)
            moved[i] = x[i] - step
            pairs.append((g_input[i], (up - loss(moved)) / (2.0 * step)))
        for made, grad in zip(layers, grads):
            if grad is None:
                continue
            for key in ("w", "b"):
                for i in range(0, len(made[key]), max(1, len(made[key]) // 7)):  # a sample of every block
                    original = made[key][i]
                    made[key][i] = original + step
                    up = loss(x)
                    made[key][i] = original - step
                    down = loss(x)
                    made[key][i] = original
                    pairs.append((grad[key][i], (up - down) / (2.0 * step)))
        if not any(abs(analytic) > 1.0e-3 for analytic, _ in pairs):
            raise SystemExit(f"golden_graph: the gradients of {name} are all zero")
        for analytic, numeric in pairs:
            if abs(analytic - numeric) > 1.0e-6 + 1.0e-5 * abs(numeric):
                raise SystemExit(f"golden_graph: gradient of {name} is {analytic!r}, finite differences give {numeric!r}")


def check_networks_use_their_skips() -> None:
    """Every Add and every Mul changes the result: without its second input the output is another one."""
    for name, (spec, _, _) in NETWORKS.items():
        nodes = make_graph(spec)
        x = pgm.exact_inputs(graph_input_elements(spec), 1)
        reference = graph_forward(nodes, x)[0]
        for index, node in enumerate(nodes):
            if node["layer"]["type"] not in BINARY:
                continue
            if node["layer"]["type"] == "mul" and node["layer"]["channels"] > 1:
                # A per-channel scale cannot be replaced by the first input; check that it is not all ones.
                scale = graph_forward(nodes, x)[1][node["inputs"][1]]
                if all(v == 1.0 for v in scale):
                    raise SystemExit(f"golden_graph: the scale of node {index} of {name} does not matter")
                continue
            cut = [dict(n) for n in nodes]
            cut[index] = {"layer": dict(node["layer"]), "inputs": [node["inputs"][0], node["inputs"][0]]}
            if node["inputs"][0] != node["inputs"][1] and graph_forward(cut, x)[0] == reference:
                raise SystemExit(f"golden_graph: the second input of node {index} of {name} does not matter")


@functools.lru_cache(maxsize=None)
def self_check() -> None:
    check_chain_equals_base_model()
    check_add_of_one_tensor_doubles()
    check_gradients_by_finite_differences()
    check_networks_use_their_skips()


CASES = {"graph_inference": case_graph_inference}
for _name in NETWORKS:
    for _opt_kind in TRAINING:
        CASES[f"graph_{_name}_{_opt_kind}"] = functools.partial(case_training, _name, _opt_kind)
