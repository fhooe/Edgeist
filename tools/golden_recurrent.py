"""Golden cases for the recurrent layers (LSTM, GRU), truncated BPTT and gradient clipping.

Loaded by python_golden_model.py (see load_extension_cases there); the C++
counterpart is tests/test_recurrent.cpp, and doc/recurrent_layers.md describes
what the runtime does.

Layers. A network is a list of nodes like in golden_graph.py. Besides the
tuples of make_net() in python_golden_model.py a node can be

    ("lstm", I, H, T)            an LSTM over T steps of I features with H hidden
    ("lstm", I, H, T, "seq")     units; the output is the hidden state after the
    ("gru", I, H, T[, "seq"])    last step, or with "seq" the T states in a row

and, made with golden_graph.add(), an element-wise sum of two earlier nodes. A
sequence is a flat list, time major: element (t, i) is number t * I + i.

Parameters follow PyTorch (doc/next_version_plan.md, section 3.2): the weight
block is W_ih (G*H rows of I values) followed by W_hh (G*H rows of H values),
the bias block b_ih (G*H) followed by b_hh (G*H); G = 4 with the gate order
i, f, g, o for an LSTM and 3 with r, z, n for a GRU. Every parameter block gets
the seed that the C++ test builder gives it: two seeds per layer with
parameters, in node order.

    LSTM   a = W_ih x + b_ih + W_hh h + b_hh
           i, f, o = sigmoid(a_i), sigmoid(a_f), sigmoid(a_o);  g = tanh(a_g)
           c' = f * c + i * g;  h' = o * tanh(c')
    GRU    r = sigmoid(W_ir x + b_ir + W_hr h + b_hr);  z likewise
           n = tanh(W_in x + b_in + r * (W_hn h + b_hn))
           h' = (1 - z) * n + z * h

State. A layer keeps h (and c). A call starts from zero ("reset") or from the
state the call before left ("keep").

Training. Back-propagation through time with a window of K steps: the backward
pass of a recurrent layer covers the last min(K, T) steps of the sequence. The
parameter gradients are summed over these steps, the gradient at the input is
zero for the steps before them, and nothing is passed to the state the first
of these steps started from. With K >= T this is ordinary back-propagation
through time. With "keep" the state a call starts from is a constant. The
backward pass of a network ends at its first trained layer; a recurrent layer
in front of it is frozen and needs no window.

Gradient clipping. Before the optimizer step the averaged gradient of a micro
batch (sum over the samples / number of samples, all trained layers together)
is multiplied by min(1, clip / (norm + 1e-6)), where norm is its L2 norm.

Before any number is printed the module checks itself (self_check):

- one step from a zero state equals the closed form written with linear() of
  the base model;
- a sequence in one call equals the same steps in single-step calls that carry
  the state, and two calls that carry the state equal one call over both
  sequences;
- every gradient of every network (full window) agrees with finite differences
  of the loss;
- a window of K >= T steps gives exactly the gradients of the full window, and
  a shorter window gives the derivative of the loss in which everything before
  the window is held constant (again by finite differences);
- clipping leaves a gradient with the promised norm, and a clip value above
  every norm changes nothing.

Only the standard library is used, like in the base file.
"""

from __future__ import annotations

import functools
import math
from typing import Iterable

import golden_activations as ga
import golden_graph as gg
import python_golden_model as pgm

GATES = {"lstm": 4, "gru": 3}  # gates per hidden unit


# --- Networks ---------------------------------------------------------------------------------


def as_nodes(spec: list) -> list[dict]:
    """A plain list of layer tuples is a chain; nodes made with gg.layer() and gg.add() are kept."""
    return [gg.layer(item) if isinstance(item, tuple) else item for item in spec]


def make_net(spec: list) -> list[dict]:
    """Nodes {"layer": layer dict, "inputs": [node numbers]}; input -1 is the model input."""
    nodes: list[dict] = []
    seed = 1
    for index, node in enumerate(as_nodes(spec)):
        item = node["item"]
        kind = item[0]
        if kind == "add":
            made = {"type": "add", "n": item[1], "act": node["act"]}
            inputs = list(node["inputs"])
        else:
            if kind in GATES:
                n_in, hidden, steps = item[1:4]
                if len(item) > 5 or (len(item) == 5 and item[4] != "seq"):
                    raise SystemExit(f"golden_recurrent: unknown recurrent layer {item!r}")
                rows = GATES[kind] * hidden
                made = {"type": kind, "in": n_in, "hidden": hidden, "steps": steps, "seq": len(item) == 5,
                        "w": pgm.exact_params(rows * (n_in + hidden), seed), "b": pgm.exact_params(2 * rows, seed + 1)}
                seed += 2
            else:
                made = pgm.make_net([item])[0]
                if "w" in made:
                    made["w"] = pgm.exact_params(len(made["w"]), seed)
                    made["b"] = pgm.exact_params(len(made["b"]), seed + 1)
                    seed += 2
                if node["act"]:
                    made["act"] = node["act"]
            inputs = [index - 1 if node["after"] is None else node["after"]]
        if (inputs != [-1]) if index == 0 else not all(0 <= source < index for source in inputs):
            raise SystemExit(f"golden_recurrent: node {index} must read earlier nodes, and only node 0 the model input")
        nodes.append({"layer": made, "inputs": inputs})
    return nodes


def net_layers(nodes: list[dict]) -> list[dict]:
    return [node["layer"] for node in nodes]


def input_elements(spec: list) -> int:
    item = as_nodes(spec)[0]["item"]
    return item[3] * item[1] if item[0] in GATES else pgm.input_elements([item])


def zero_states(nodes: list[dict]) -> list[dict | None]:
    """The state of every recurrent node: h, and c for an LSTM."""
    states: list[dict | None] = []
    for node in nodes:
        made = node["layer"]
        states.append({"h": [0.0] * made["hidden"], "c": [0.0] * made["hidden"]} if made["type"] in GATES else None)
    return states


# --- One layer --------------------------------------------------------------------------------


def gate_sums(layer: dict, x: list[float], h: list[float], rows: range, with_state: bool = True) -> list[float]:
    """((b_ih + W_ih x) + W_hh h) + b_hh for the given rows; without the state only b_ih + W_ih x."""
    n_in, hidden = layer["in"], layer["hidden"]
    total = GATES[layer["type"]] * hidden
    out: list[float] = []
    for r in rows:
        acc = layer["b"][r]
        for k in range(n_in):
            acc += x[k] * layer["w"][r * n_in + k]
        if with_state:
            for k in range(hidden):
                acc += h[k] * layer["w"][total * n_in + r * hidden + k]
            acc += layer["b"][total + r]
        out.append(acc)
    return out


def state_sums(layer: dict, h: list[float], rows: range) -> list[float]:
    """b_hh + W_hh h for the given rows (the n gate of a GRU keeps this part apart)."""
    n_in, hidden = layer["in"], layer["hidden"]
    total = GATES[layer["type"]] * hidden
    out: list[float] = []
    for r in rows:
        acc = layer["b"][total + r]
        for k in range(hidden):
            acc += h[k] * layer["w"][total * n_in + r * hidden + k]
        out.append(acc)
    return out


def recurrent_step(layer: dict, x: list[float], state: dict) -> dict:
    """One time step: updates `state` and returns what the backward pass of the step needs."""
    hidden = layer["hidden"]
    h, c = state["h"], state["c"]
    if layer["type"] == "lstm":
        a = gate_sums(layer, x, h, range(4 * hidden))
        i = [pgm.sigmoid(v) for v in a[0:hidden]]
        f = [pgm.sigmoid(v) for v in a[hidden:2 * hidden]]
        g = [math.tanh(v) for v in a[2 * hidden:3 * hidden]]
        o = [pgm.sigmoid(v) for v in a[3 * hidden:4 * hidden]]
        state["c"] = [f[j] * c[j] + i[j] * g[j] for j in range(hidden)]
        state["h"] = [o[j] * math.tanh(state["c"][j]) for j in range(hidden)]
        return {"x": x, "h": h, "c": c, "i": i, "f": f, "g": g, "o": o, "c_new": state["c"]}
    a = gate_sums(layer, x, h, range(2 * hidden))
    r = [pgm.sigmoid(v) for v in a[0:hidden]]
    z = [pgm.sigmoid(v) for v in a[hidden:2 * hidden]]
    gi = gate_sums(layer, x, h, range(2 * hidden, 3 * hidden), with_state=False)
    gh = state_sums(layer, h, range(2 * hidden, 3 * hidden))
    n = [math.tanh(gi[j] + r[j] * gh[j]) for j in range(hidden)]
    state["h"] = [(1.0 - z[j]) * n[j] + z[j] * h[j] for j in range(hidden)]
    return {"x": x, "h": h, "r": r, "z": z, "n": n, "gh": gh}


def recurrent_forward(layer: dict, x: list[float], state: dict, cache: dict) -> list[float]:
    """The layer over its T steps, starting from `state` (which is updated)."""
    n_in, hidden, steps = layer["in"], layer["hidden"], layer["steps"]
    if len(x) != steps * n_in:
        raise SystemExit("golden_recurrent: a recurrent layer got an input of the wrong size")
    cache["steps"] = []
    rows: list[float] = []
    for t in range(steps):
        cache["steps"].append(recurrent_step(layer, x[t * n_in:(t + 1) * n_in], state))
        rows += state["h"]
    return rows if layer["seq"] else rows[-hidden:]


def times_slope(gradient: float, slope: float) -> float:
    """gradient * slope, and +0 where the slope is zero: the convention of the activation kernels."""
    return gradient * slope if slope != 0.0 else 0.0


def recurrent_backward(layer: dict, cache: dict, g_out: list[float], grads: dict, window: int) -> list[float]:
    """Truncated BPTT over the last min(window, T) steps; returns the gradient at the input."""
    n_in, hidden, steps = layer["in"], layer["hidden"], layer["steps"]
    if window < 1:
        raise SystemExit("golden_recurrent: back-propagation through a recurrent layer needs a window")
    total = GATES[layer["type"]] * hidden
    w_ih = layer["w"][:total * n_in]
    w_hh = layer["w"][total * n_in:]
    first = steps - min(window, steps)
    gx = [0.0] * (steps * n_in)
    dh = [0.0] * hidden
    dc = [0.0] * hidden
    for t in range(steps - 1, first - 1, -1):
        step = cache["steps"][t]
        if layer["seq"]:
            dh = [dh[j] + g_out[t * hidden + j] for j in range(hidden)]
        elif t == steps - 1:
            dh = [dh[j] + g_out[j] for j in range(hidden)]
        if layer["type"] == "lstm":
            i, f, g, o = step["i"], step["f"], step["g"], step["o"]
            tanh_c = [math.tanh(v) for v in step["c_new"]]
            dc = [dc[j] + (dh[j] * o[j]) * (1.0 - tanh_c[j] * tanh_c[j]) for j in range(hidden)]
            d_in = ([times_slope(dc[j] * g[j], i[j] * (1.0 - i[j])) for j in range(hidden)]
                    + [times_slope(dc[j] * step["c"][j], f[j] * (1.0 - f[j])) for j in range(hidden)]
                    + [times_slope(dc[j] * i[j], 1.0 - g[j] * g[j]) for j in range(hidden)]
                    + [times_slope(dh[j] * tanh_c[j], o[j] * (1.0 - o[j])) for j in range(hidden)])
            d_state = d_in
            dc = [dc[j] * f[j] for j in range(hidden)]
            direct = [0.0] * hidden
        else:
            r, z, n, gh = step["r"], step["z"], step["n"], step["gh"]
            dn = [times_slope(dh[j] * (1.0 - z[j]), 1.0 - n[j] * n[j]) for j in range(hidden)]
            dz = [times_slope(dh[j] * (step["h"][j] - n[j]), z[j] * (1.0 - z[j])) for j in range(hidden)]
            dr = [times_slope(dn[j] * gh[j], r[j] * (1.0 - r[j])) for j in range(hidden)]
            d_in = dr + dz + dn
            d_state = dr + dz + [dn[j] * r[j] for j in range(hidden)]
            direct = [dh[j] * z[j] for j in range(hidden)]
        for row in range(total):
            grads["b"][row] += d_in[row]
            grads["b"][total + row] += d_state[row]
            for k in range(n_in):
                grads["w"][row * n_in + k] += d_in[row] * step["x"][k]
                gx[t * n_in + k] += d_in[row] * w_ih[row * n_in + k]
            for k in range(hidden):
                grads["w"][total * n_in + row * hidden + k] += d_state[row] * step["h"][k]
        # The gradient at the state the step started from. Behind the first step of the
        # window it is dropped.
        dh = [direct[k] + sum(d_state[row] * w_hh[row * hidden + k] for row in range(total)) for k in range(hidden)]
    return gx


# --- Whole networks ----------------------------------------------------------------------------


def net_forward(nodes: list[dict], x: list[float], states: list[dict | None]) -> tuple[list[float], list[list[float]], list[dict]]:
    """Returns the model output, the output of every node and the caches; updates `states`."""
    outputs: list[list[float]] = []
    caches: list[dict] = []
    for index, node in enumerate(nodes):
        made = node["layer"]
        inputs = [x if source < 0 else outputs[source] for source in node["inputs"]]
        cache: dict = {}
        if made["type"] in GATES:
            outputs.append(recurrent_forward(made, inputs[0], states[index], cache))
        else:
            outputs.append(gg.node_forward(made, inputs, cache, None))
        caches.append(cache)
    return outputs[-1], outputs, caches


def net_backward(nodes: list[dict], x: list[float], outputs: list[list[float]], caches: list[dict], g_out: list[float],
                 grads: list[dict | None], fused_loss: bool, window: int, stop: int = 0) -> list[float] | None:
    """Back-propagates g_out through the nodes from the last one down to node `stop`.

    Gradients of a tensor with several readers are summed reader by reader from the last
    to the first, like in golden_graph.graph_backward(). Returns the gradient at the model
    input, or None when the pass ends before it gets there.
    """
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
            raise SystemExit(f"golden_recurrent: node {index} got no gradient")
        last = fused_loss and index == len(nodes) - 1
        if made["type"] == "add":
            if made.get("act") and not (last and made["act"] == "sigmoid"):
                g = pgm.activation_backward(made["act"], caches[index]["pre_activation"], g)
            for source in nodes[index]["inputs"]:
                give(source, g)
            continue
        source = nodes[index]["inputs"][0]
        if made["type"] in GATES:
            if grads[index] is None:
                raise SystemExit("golden_recurrent: a gradient cannot pass a recurrent layer that is not trained")
            give(source, recurrent_backward(made, caches[index], g, grads[index], window))
        else:
            give(source, pgm.layer_backward(made, x if source < 0 else outputs[source], g, caches[index], grads[index], last))
    return at_input[0]


def trained_nodes(nodes: list[dict], mode: str, frozen_prefix: int = 0) -> list[bool]:
    """Which nodes a training mode trains: "full", "last" (the last node with parameters) or "prefix"."""
    has_params = ["w" in node["layer"] for node in nodes]
    if mode == "full":
        return has_params
    if mode == "prefix":
        return [has and index >= frozen_prefix for index, has in enumerate(has_params)]
    if mode == "last":
        last = max(index for index, has in enumerate(has_params) if has)
        return [index == last for index in range(len(nodes))]
    raise ValueError(mode)


def empty_grads(nodes: list[dict], trained: list[bool]) -> list[dict | None]:
    return [{"w": [0.0] * len(node["layer"]["w"]), "b": [0.0] * len(node["layer"]["b"])} if is_trained else None
            for node, is_trained in zip(nodes, trained)]


def clip_gradients(grads: list[dict | None], batch: int, clip_norm: float) -> float:
    """Scales the gradient sums of a micro batch in place; returns the factor (1.0: not clipped)."""
    if clip_norm <= 0.0:
        return 1.0
    square_sum = 0.0
    for grad in grads:
        if grad is not None:
            for key in ("w", "b"):
                for value in grad[key]:
                    square_sum += (value / batch) * (value / batch)
    factor = min(1.0, clip_norm / (math.sqrt(square_sum) + 1.0e-6))
    for grad in grads:
        if grad is not None:
            for key in ("w", "b"):
                grad[key] = [value * factor for value in grad[key]]
    return factor


def net_train(nodes: list[dict], samples: list[tuple[list[float], list[float]]], loss_kind: str, optimizer: pgm.Optimizer, batch: int,
              mode: str = "full", frozen_prefix: int = 0, window: int = 0, clip_norm: float = 0.0,
              keep_state: bool = False) -> tuple[list[float], list[float]]:
    """Micro-batch training; returns the per-sample losses and the clip factor of every micro batch."""
    layers = net_layers(nodes)
    trained = trained_nodes(nodes, mode, frozen_prefix)
    stop = trained.index(True)
    fused = loss_kind in pgm.FUSED_LOSSES
    states = zero_states(nodes)
    losses: list[float] = []
    factors: list[float] = []
    for start in range(0, len(samples), batch):
        grads = empty_grads(nodes, trained)
        chunk = samples[start:start + batch]
        for x, target in chunk:
            if not keep_state:
                states = zero_states(nodes)
            pred, outputs, caches = net_forward(nodes, x, states)
            losses.append(pgm.loss_value(loss_kind, pred, target))
            net_backward(nodes, x, outputs, caches, pgm.loss_gradient(loss_kind, pred, target), grads, fused, window, stop)
        factors.append(clip_gradients(grads, len(chunk), clip_norm))
        optimizer.apply(layers, grads, len(chunk))
    return losses, factors


def net_samples(spec: list, target_mode: str, count: int) -> list[tuple[list[float], list[float]]]:
    nodes = make_net(spec)
    n_in = input_elements(spec)
    n_out = len(net_forward(nodes, [0.0] * n_in, zero_states(nodes))[0])
    return [(pgm.exact_inputs(n_in, s), pgm.exact_targets(n_out, s, target_mode)) for s in range(count)]


# name -> (spec, loss, target mode). tests/test_recurrent.cpp builds the same networks.
NETWORKS: dict[str, tuple[list, str, str]] = {
    # The last hidden state into a classifier.
    "lstm_cls": ([("lstm", 3, 4, 5), ("linear", 4, 3), ("softmax", 3)], "ce", "one_hot"),
    "gru_cls": ([("gru", 3, 4, 5), ("linear", 4, 3)], "softmax_ce", "one_hot"),
    # One time step.
    "lstm_step": ([("lstm", 3, 4, 1), ("linear", 4, 2)], "mse", "regression"),
    "gru_step": ([("gru", 3, 4, 1)], "mse", "regression"),
    # The whole sequence into a Linear layer, and a recurrent layer as the last layer.
    "lstm_seq": ([("lstm", 2, 3, 4, "seq"), ("linear", 12, 2)], "mse", "regression"),
    "gru_seq": ([("gru", 2, 3, 4, "seq")], "mse", "regression"),
    # Stacked layers: all but the last return the sequence.
    "lstm_stack": ([("lstm", 2, 3, 4, "seq"), ("lstm", 3, 2, 4), ("linear", 2, 2)], "mse", "regression"),
    "mixed_stack": ([("gru", 2, 4, 5, "seq"), ("lstm", 4, 3, 5, "seq"), ("gru", 3, 2, 5), ("linear", 2, 3), ("softmax", 3)], "ce", "one_hot"),
    # A trained layer in front of a recurrent layer: it gets its gradient through the window.
    "front_gru": ([("linear", 6, 6, "tanh"), ("gru", 2, 3, 3), ("linear", 3, 2)], "mse", "regression"),
    "front_lstm": ([("linear", 4, 8), ("lstm", 2, 3, 4, "seq"), ("linear", 12, 1)], "sigmoid_bce", "binary"),
    # A recurrent layer inside a skip connection: x + GRU(x) over the sequence.
    "skip_gru": ([gg.layer(("linear", 4, 6)), gg.layer(("gru", 2, 2, 3, "seq")), gg.add(6, 0, 1), gg.layer(("linear", 6, 2))],
                 "mse", "regression"),
}


def steps_of(spec: list) -> int:
    """The longest sequence of a network."""
    return max(node["item"][3] for node in as_nodes(spec) if node["item"][0] in GATES)


# --- Inference: fp32, and fp16 / int8 without rounding ties ----------------------------------------

# A hidden state is a float32 number in the runtime and a float64 number here. The two were
# found to differ by less than 1e-7 for the sizes used here; robust_cast() refuses a value
# that is closer than this margin to a rounding boundary of the tensor type. It is the margin
# of a Linear sum, and like that one it cannot be larger: fp16 values close to zero, whose grid
# is finer than any margin, must still pass.
STATE_MARGIN = ga.LINEAR_SUM_MARGIN


def typed_forward(nodes: list[dict], x: list[float], dtype: str) -> list[float]:
    """Inference with every tensor stored as fp16 or int8.

    A recurrent layer reads its input in the tensor type, computes in float (parameters,
    state and gates are not rounded: exact_params() values are exact in every encoding)
    and rounds the hidden state once where it is written into the output tensor. Raises
    ga.Fragile when a value is too close to a rounding boundary to be compared.
    """
    x = [pgm.cast(v, dtype, pgm.ACT_SCALE) for v in x]
    states = zero_states(nodes)
    outputs: list[list[float]] = []
    for index, node in enumerate(nodes):
        made = node["layer"]
        inputs = [x if source < 0 else outputs[source] for source in node["inputs"]]
        if made["type"] in GATES:
            outputs.append([ga.robust_cast(v, dtype, pgm.ACT_SCALE, STATE_MARGIN) for v in recurrent_forward(made, inputs[0], states[index], {})])
        elif made["type"] == "add":
            function = pgm.ACTIVATIONS[made["act"]][0] if made.get("act") else (lambda v: v)
            outputs.append([ga.robust_cast(function(a + b), dtype, pgm.ACT_SCALE, STATE_MARGIN) for a, b in zip(inputs[0], inputs[1])])
        elif made["type"] == "linear" and not made.get("act"):
            outputs.append(ga.typed_linear(inputs[0], made, dtype))
        else:
            raise SystemExit(f"golden_recurrent: no typed reference for a {made['type']} layer")
    return outputs[-1]


INFERENCE_SAMPLES = 3
SAMPLE_CANDIDATES = 33  # exact_inputs() repeats after 33 samples
# Networks with a typed reference: recurrent layers, plain Linear layers and Add.
TYPED_NETWORKS = ("gru_cls", "lstm_step", "gru_step", "lstm_seq", "gru_seq", "lstm_stack", "skip_gru")


def typed_samples(nodes: list[dict], n_in: int, dtype: str, what: str) -> tuple[list[int], list[float]]:
    """The first INFERENCE_SAMPLES samples without a value on a rounding boundary, and their outputs."""
    samples: list[int] = []
    values: list[float] = []
    for sample in range(SAMPLE_CANDIDATES):
        try:
            result = typed_forward(nodes, pgm.exact_inputs(n_in, sample), dtype)
        except ga.Fragile:
            continue
        samples.append(sample)
        values += result
        if len(samples) == INFERENCE_SAMPLES:
            return samples, values
    raise SystemExit(f"golden_recurrent: not enough usable samples for {what} in {dtype}")


def case_rnn_inference() -> dict[str, Iterable[float] | float]:
    """Outputs of every network for three samples in fp32, the output of every layer for
    sample 0 (`<name>_trace`), and fp16 and int8 outputs for the first three samples
    without a value on a rounding boundary (their numbers are part of the output)."""
    self_check()
    out: dict[str, Iterable[float] | float] = {}
    for name, (spec, _, _) in NETWORKS.items():
        nodes = make_net(spec)
        n_in = input_elements(spec)
        out[f"{name}_fp32"] = [v for sample in range(INFERENCE_SAMPLES)
                               for v in net_forward(nodes, pgm.exact_inputs(n_in, sample), zero_states(nodes))[0]]
        out[f"{name}_trace"] = [v for values in net_forward(nodes, pgm.exact_inputs(n_in, 0), zero_states(nodes))[1] for v in values]
        if name in TYPED_NETWORKS:
            for dtype in ("fp16", "int8"):
                samples, values = typed_samples(nodes, n_in, dtype, name)
                out[f"{name}_{dtype}_samples"] = samples
                out[f"{name}_{dtype}"] = values
    return out


# --- The kernels: one layer, forward and backward ------------------------------------------------

KERNEL_SHAPES = {"step": (3, 4, 1), "seq": (3, 4, 5)}  # name -> I, H, T
KERNEL_WINDOWS = (1, 2, 5, 8)


def kernel_layer(kind: str, shape: str, seq: bool) -> dict:
    n_in, hidden, steps = KERNEL_SHAPES[shape]
    return make_net([(kind, n_in, hidden, steps) + (("seq",) if seq else ())])[0]["layer"]


def case_rnn_kernels() -> dict[str, Iterable[float] | float]:
    """One LSTM and one GRU layer with the parameters exact_params(.., 1) and exact_params(.., 2).

    `<kind>_<shape>_all` and `_last` are the outputs for the input exact_inputs(T * I, 0)
    from a zero state, with and without the whole sequence; `_state` is the state after
    that call (h, then c for an LSTM). `_next_last` and `_next_state` are the output and the
    state of a second call that continues from that state with exact_inputs(T * I, 1).

    For the sequence shape, `_k<K>_all_*` and `_k<K>_last_*` are the gradients of the first
    call for a window of K steps and the gradient ga.grad_pattern() at the output: at the
    input, the weights and the bias. `_fp16` and `_int8` are the outputs with the whole
    sequence when input and output are stored in that type (samples listed in `_samples`).
    """
    self_check()
    out: dict[str, Iterable[float] | float] = {}
    for kind in GATES:
        for shape, (n_in, hidden, steps) in KERNEL_SHAPES.items():
            prefix = f"{kind}_{shape}"
            layer = kernel_layer(kind, shape, True)
            state = {"h": [0.0] * hidden, "c": [0.0] * hidden}
            rows = recurrent_forward(layer, pgm.exact_inputs(steps * n_in, 0), state, {})
            out[f"{prefix}_all"] = rows
            out[f"{prefix}_last"] = rows[-hidden:]
            out[f"{prefix}_state"] = state["h"] + (state["c"] if kind == "lstm" else [])
            rows = recurrent_forward(layer, pgm.exact_inputs(steps * n_in, 1), state, {})
            out[f"{prefix}_next_last"] = rows[-hidden:]
            out[f"{prefix}_next_state"] = state["h"] + (state["c"] if kind == "lstm" else [])
        n_in, hidden, steps = KERNEL_SHAPES["seq"]
        for seq in (True, False):
            layer = kernel_layer(kind, "seq", seq)
            cache: dict = {}
            recurrent_forward(layer, pgm.exact_inputs(steps * n_in, 0), {"h": [0.0] * hidden, "c": [0.0] * hidden}, cache)
            g_out = ga.grad_pattern(steps * hidden if seq else hidden)
            for window in KERNEL_WINDOWS:
                grads = {"w": [0.0] * len(layer["w"]), "b": [0.0] * len(layer["b"])}
                prefix = f"{kind}_seq_k{window}_{'all' if seq else 'last'}"
                out[f"{prefix}_grad_input"] = recurrent_backward(layer, cache, g_out, grads, window)
                out[f"{prefix}_grad_weights"] = grads["w"]
                out[f"{prefix}_grad_bias"] = grads["b"]
        nodes = make_net([(kind, n_in, hidden, steps, "seq")])
        for dtype in ("fp16", "int8"):
            samples, values = typed_samples(nodes, steps * n_in, dtype, f"the {kind} kernel")
            out[f"{kind}_seq_{dtype}_samples"] = samples
            out[f"{kind}_seq_{dtype}"] = values
    return out


# --- State: reset per call, kept across calls ---------------------------------------------------

# name -> (network of T steps, the same network with 2 T steps)
STATE_NETWORKS = {
    "lstm": ([("lstm", 2, 3, 3), ("linear", 3, 2)], [("lstm", 2, 3, 6), ("linear", 3, 2)]),
    "gru": ([("gru", 2, 3, 3, "seq")], [("gru", 2, 3, 6, "seq")]),
    "stack": ([("gru", 2, 3, 3, "seq"), ("lstm", 3, 2, 3, "seq")], [("gru", 2, 3, 6, "seq"), ("lstm", 3, 2, 6, "seq")]),
}
STATE_CALLS = 4


def state_runs(name: str) -> dict[str, list[float]]:
    short, long = STATE_NETWORKS[name]
    nodes = make_net(short)
    n_in = input_elements(short)
    inputs = [pgm.exact_inputs(n_in, call) for call in range(STATE_CALLS)]
    states = zero_states(nodes)
    keep = [net_forward(nodes, x, states)[0] for x in inputs]
    reset = [net_forward(nodes, x, zero_states(nodes))[0] for x in inputs]
    long_nodes = make_net(long)
    pairs = [net_forward(long_nodes, inputs[call] + inputs[call + 1], zero_states(long_nodes))[0] for call in (0, 2)]
    return {"keep": [v for values in keep for v in values], "reset": [v for values in reset for v in values],
            "long": [v for values in pairs for v in values]}


def case_rnn_state() -> dict[str, Iterable[float] | float]:
    """Four calls with the inputs exact_inputs(.., 0 .. 3).

    `<name>_reset`: every call from a zero state. `<name>_keep`: every call from the state
    the call before left. `<name>_long`: the network with twice the steps, called from a
    zero state with the inputs of calls 0 and 1 in a row, then with those of calls 2 and 3.
    """
    self_check()
    out: dict[str, Iterable[float] | float] = {}
    for name in STATE_NETWORKS:
        for key, values in state_runs(name).items():
            out[f"{name}_{key}"] = values
    return out


# --- Training ------------------------------------------------------------------------------------

TRAINING_BATCH = 2
TRAINING_SAMPLES = 6
LEARNING_RATES = {"sgd": 0.05, "adam": 0.01}  # the optimizers every network is trained with
MOMENTUM_RATE = 0.05  # a few cases use SGD with momentum


def training_run(spec: list, loss_kind: str, target_mode: str, opt_kind: str, mode: str = "full", frozen_prefix: int = 0, window: int = 0,
                 clip_norm: float = 0.0, keep_state: bool = False, samples: int = TRAINING_SAMPLES) -> dict[str, Iterable[float] | float]:
    nodes = make_net(spec)
    data = net_samples(spec, target_mode, samples)
    optimizer = pgm.Optimizer(opt_kind, net_layers(nodes), MOMENTUM_RATE if opt_kind == "momentum" else LEARNING_RATES[opt_kind])
    losses, factors = net_train(nodes, data, loss_kind, optimizer, TRAINING_BATCH, mode, frozen_prefix, window, clip_norm, keep_state)
    final_output = net_forward(nodes, data[0][0], zero_states(nodes))[0]
    return {"losses": losses, "final_trainable": pgm.net_trainable(net_layers(nodes)), "final_output": final_output, "clip_factors": factors}


def network_run(name: str, opt_kind: str, **options) -> dict[str, Iterable[float] | float]:
    spec, loss_kind, target_mode = NETWORKS[name]
    return training_run(spec, loss_kind, target_mode, opt_kind, **options)


# A plain network for gradient clipping: it applies to every model.
CLIP_MLP = (pgm.DIST_MLP, "ce", "one_hot")
# Clip values. The gradient norms of the training cases lie between them, so that "on"
# clips every micro batch, "mixed" some of them and "off" none.
CLIP_ON = 0.05
CLIP_OFF = 100.0

# case name -> (network, optimizer, options of training_run)
TRAINING_CASES: dict[str, tuple[str, str, dict]] = {
    # Stage 1: the recurrent layers are frozen (no window), the layers behind them are trained.
    "rnn_head_lstm_cls_last_sgd": ("lstm_cls", "sgd", {"mode": "last"}),
    "rnn_head_gru_cls_last_adam": ("gru_cls", "adam", {"mode": "last"}),
    "rnn_head_lstm_seq_prefix_sgd": ("lstm_seq", "sgd", {"mode": "prefix", "frozen_prefix": 1}),
    "rnn_head_mixed_stack_prefix_adam": ("mixed_stack", "adam", {"mode": "prefix", "frozen_prefix": 3}),
    "rnn_head_lstm_stack_last_sgd": ("lstm_stack", "sgd", {"mode": "last"}),
    "rnn_head_lstm_cls_last_momentum": ("lstm_cls", "momentum", {"mode": "last"}),
    # Stage 2: a window of 8 steps covers every sequence, so this is full BPTT.
    **{f"rnn_bptt_{name}_{opt}": (name, opt, {"window": 8}) for name in NETWORKS for opt in LEARNING_RATES},
    # Truncated BPTT with several windows.
    "rnn_tbptt_lstm_cls_k1_sgd": ("lstm_cls", "sgd", {"window": 1}),
    "rnn_tbptt_lstm_cls_k3_adam": ("lstm_cls", "adam", {"window": 3}),
    "rnn_tbptt_gru_cls_k2_sgd": ("gru_cls", "sgd", {"window": 2}),
    "rnn_tbptt_gru_seq_k2_adam": ("gru_seq", "adam", {"window": 2}),
    "rnn_tbptt_lstm_seq_k3_sgd": ("lstm_seq", "sgd", {"window": 3}),
    "rnn_tbptt_mixed_stack_k2_sgd": ("mixed_stack", "sgd", {"window": 2}),
    "rnn_tbptt_mixed_stack_k4_adam": ("mixed_stack", "adam", {"window": 4}),
    "rnn_tbptt_front_gru_k1_sgd": ("front_gru", "sgd", {"window": 1}),
    "rnn_tbptt_front_lstm_k2_adam": ("front_lstm", "adam", {"window": 2}),
    "rnn_tbptt_skip_gru_k2_sgd": ("skip_gru", "sgd", {"window": 2}),
    "rnn_tbptt_gru_cls_k3_momentum": ("gru_cls", "momentum", {"window": 3}),
    # A frozen prefix that ends between two recurrent layers: the second one is trained through its window.
    "rnn_tbptt_mixed_stack_prefix_k3_sgd": ("mixed_stack", "sgd", {"mode": "prefix", "frozen_prefix": 1, "window": 3}),
    # The state is kept from one training call to the next: it carries over, the gradient does not.
    "rnn_keep_lstm_cls_sgd": ("lstm_cls", "sgd", {"window": 8, "keep_state": True}),
    "rnn_keep_gru_seq_k2_adam": ("gru_seq", "adam", {"window": 2, "keep_state": True}),
    "rnn_keep_head_lstm_stack_sgd": ("lstm_stack", "sgd", {"mode": "last", "keep_state": True}),
    # Gradient clipping.
    "rnn_clip_lstm_cls_sgd": ("lstm_cls", "sgd", {"window": 8, "clip_norm": CLIP_ON}),
    "rnn_clip_gru_seq_adam": ("gru_seq", "adam", {"window": 8, "clip_norm": CLIP_ON}),
    "rnn_clip_mixed_front_gru_sgd": ("front_gru", "sgd", {"window": 2, "clip_norm": 0.3}),
    "rnn_clip_off_lstm_cls_sgd": ("lstm_cls", "sgd", {"window": 8, "clip_norm": CLIP_OFF}),
    "rnn_clip_head_gru_cls_sgd": ("gru_cls", "sgd", {"mode": "last", "clip_norm": CLIP_ON}),
}
CLIP_MLP_CASES = {"clip_mlp_sgd": ("sgd", CLIP_ON), "clip_mlp_adam": ("adam", CLIP_ON), "clip_mlp_mixed_sgd": ("sgd", 0.62),
                  "clip_mlp_off_sgd": ("sgd", CLIP_OFF)}


def case_training(name: str) -> dict[str, Iterable[float] | float]:
    self_check()
    network, opt_kind, options = TRAINING_CASES[name]
    return network_run(network, opt_kind, **options)


def case_clip_mlp(name: str) -> dict[str, Iterable[float] | float]:
    self_check()
    opt_kind, clip_norm = CLIP_MLP_CASES[name]
    spec, loss_kind, target_mode = CLIP_MLP
    return training_run(list(spec), loss_kind, target_mode, opt_kind, clip_norm=clip_norm, samples=8)


# --- Self-checks ---------------------------------------------------------------------------------


def close(a: Iterable[float], b: Iterable[float], tolerance: float = 1.0e-12) -> bool:
    a, b = list(a), list(b)
    return len(a) == len(b) and all(abs(x - y) <= tolerance for x, y in zip(a, b))


def check_single_step_closed_form() -> None:
    """One step from a zero state, written down once more with linear() of the base model."""
    n_in, hidden = 3, 4
    x = pgm.exact_inputs(n_in, 2)
    for kind in GATES:
        layer = kernel_layer(kind, "step", False)
        rows = GATES[kind] * hidden
        from_input = pgm.linear(x, layer["w"][:rows * n_in], layer["b"][:rows], n_in, rows)
        b_hh = layer["b"][rows:]
        if kind == "lstm":
            a = [u + v for u, v in zip(from_input, b_hh)]
            i, g, o = a[0:hidden], a[2 * hidden:3 * hidden], a[3 * hidden:]
            expected = [pgm.sigmoid(o[j]) * math.tanh(pgm.sigmoid(i[j]) * math.tanh(g[j])) for j in range(hidden)]
        else:
            r = [pgm.sigmoid(from_input[j] + b_hh[j]) for j in range(hidden)]
            z = [pgm.sigmoid(from_input[hidden + j] + b_hh[hidden + j]) for j in range(hidden)]
            n = [math.tanh(from_input[2 * hidden + j] + r[j] * b_hh[2 * hidden + j]) for j in range(hidden)]
            expected = [(1.0 - z[j]) * n[j] for j in range(hidden)]
        state = {"h": [0.0] * hidden, "c": [0.0] * hidden}
        if not close(recurrent_forward(layer, x, state, {}), expected):
            raise SystemExit(f"golden_recurrent: one {kind} step differs from its closed form")


def check_state_is_carried() -> None:
    """A sequence equals its steps in single-step calls that carry the state; the last row of a
    sequence output is the output without "seq"; two calls that carry the state equal one
    call over both sequences."""
    for kind in GATES:
        n_in, hidden, steps = KERNEL_SHAPES["seq"]
        x = pgm.exact_inputs(steps * n_in, 3)
        whole = kernel_layer(kind, "seq", True)
        rows = recurrent_forward(whole, x, {"h": [0.0] * hidden, "c": [0.0] * hidden}, {})
        single = kernel_layer(kind, "step", False)
        state = {"h": [0.0] * hidden, "c": [0.0] * hidden}
        stepwise = [v for t in range(steps) for v in recurrent_forward(single, x[t * n_in:(t + 1) * n_in], state, {})]
        last = recurrent_forward(kernel_layer(kind, "seq", False), x, {"h": [0.0] * hidden, "c": [0.0] * hidden}, {})
        if rows != stepwise or rows[-hidden:] != last:
            raise SystemExit(f"golden_recurrent: a {kind} sequence differs from its steps")
    for name, (short, _) in STATE_NETWORKS.items():
        runs = state_runs(name)
        out = len(runs["keep"]) // STATE_CALLS
        keep = [runs["keep"][call * out:(call + 1) * out] for call in range(STATE_CALLS)]
        reset = [runs["reset"][call * out:(call + 1) * out] for call in range(STATE_CALLS)]
        long = [runs["long"][pair * len(runs["long"]) // 2:(pair + 1) * len(runs["long"]) // 2] for pair in (0, 1)]
        seq = as_nodes(short)[-1]["item"][-1] == "seq"
        # Calls 0 and 1 with the state kept are the first long call; so are calls 2 and 3 when
        # the state is set to zero in front of call 2, which then equals the call from zero.
        if long[0] != (keep[0] + keep[1] if seq else keep[1]):
            raise SystemExit(f"golden_recurrent: {name}: two calls that keep the state differ from one long call")
        if seq and long[1][:out] != reset[2]:
            raise SystemExit(f"golden_recurrent: {name}: a long call does not start like a call from a zero state")
        if keep[0] != reset[0] or any(keep[call] == reset[call] for call in range(1, STATE_CALLS)):
            raise SystemExit(f"golden_recurrent: {name}: the state modes must agree on the first call only")


def perturbed(spec: list) -> list[dict]:
    """The network with its parameters moved off the exact_params() grid."""
    nodes = make_net(spec)
    count = 0
    for made in net_layers(nodes):
        for key in ("w", "b"):
            for i in range(len(made.get(key, []))):
                made[key][i] += 1.0e-3 * math.sin(1.0 + count)
                count += 1
    return nodes


def detached_forward(nodes: list[dict], constant: list[dict], x: list[float], x_constant: list[float], constant_outputs: list[list[float]],
                     window: int) -> list[float]:
    """The network in which everything before the window of every recurrent layer is a constant.

    `constant` is a second set of nodes (and x_constant a second input) that stays fixed
    while the parameters of `nodes` or the input x are varied; constant_outputs are the
    outputs of its nodes for x_constant. A recurrent layer runs its steps before the window
    with the constant parameters on the constant input rows, and its last min(window, T)
    steps with its own parameters on its own input rows, starting from the state the
    constant steps left. The derivative of the loss of this network with respect to `nodes`
    and x is what truncated BPTT computes.
    """
    outputs: list[list[float]] = []
    for index, node in enumerate(nodes):
        made = node["layer"]
        inputs = [x if source < 0 else outputs[source] for source in node["inputs"]]
        if made["type"] not in GATES:
            outputs.append(gg.node_forward(made, inputs, {}, None))
            continue
        source = node["inputs"][0]
        fixed_input = x_constant if source < 0 else constant_outputs[source]
        n_in, hidden, steps = made["in"], made["hidden"], made["steps"]
        first = steps - min(window, steps)
        state = {"h": [0.0] * hidden, "c": [0.0] * hidden}
        rows: list[float] = []
        for t in range(steps):
            if t < first:
                recurrent_step(constant[index]["layer"], fixed_input[t * n_in:(t + 1) * n_in], state)
            else:
                recurrent_step(made, inputs[0][t * n_in:(t + 1) * n_in], state)
            rows += state["h"]
        outputs.append(rows if made["seq"] else rows[-hidden:])
    return outputs[-1]


def finite_difference_pairs(nodes: list[dict], x: list[float], grads: list[dict | None], g_input: list[float] | None,
                            loss, per_block: int) -> list[tuple[float, float]]:
    """(analytic, numeric) for the input gradient and for about `per_block` gradients of every
    parameter block. `loss(x)` evaluates the loss with the current parameters of `nodes`."""
    step = 1.0e-6
    pairs: list[tuple[float, float]] = []
    if g_input is not None:
        for i in range(len(x)):
            moved = list(x)
            moved[i] = x[i] + step
            up = loss(moved)
            moved[i] = x[i] - step
            pairs.append((g_input[i], (up - loss(moved)) / (2.0 * step)))
    for made, grad in zip(net_layers(nodes), grads):
        if grad is None:
            continue
        for key in ("w", "b"):
            for i in range(0, len(made[key]), max(1, len(made[key]) // per_block)):
                original = made[key][i]
                made[key][i] = original + step
                up = loss(x)
                made[key][i] = original - step
                down = loss(x)
                made[key][i] = original
                pairs.append((grad[key][i], (up - down) / (2.0 * step)))
    return pairs


def require_pairs_agree(pairs: list[tuple[float, float]], what: str) -> None:
    if not any(abs(analytic) > 1.0e-4 for analytic, _ in pairs):
        raise SystemExit(f"golden_recurrent: the gradients of {what} are all zero")
    for analytic, numeric in pairs:
        if abs(analytic - numeric) > 2.0e-7 + 1.0e-5 * abs(numeric):
            raise SystemExit(f"golden_recurrent: gradient of {what} is {analytic!r}, finite differences give {numeric!r}")


def check_gradients() -> None:
    """Full window: every gradient against finite differences of the loss, from a zero state
    and from a state that an earlier call left (a constant). Shorter windows: against finite
    differences of the loss of detached_forward(); and a window of T or more steps gives
    exactly the gradients of the full window."""
    for name, (spec, loss_kind, target_mode) in NETWORKS.items():
        nodes = perturbed(spec)
        constant = perturbed(spec)
        trained = trained_nodes(nodes, "full")
        fused = loss_kind in pgm.FUSED_LOSSES
        samples = net_samples(spec, target_mode, 3)
        x, target = samples[1]
        x = [v + 1.0e-3 * math.cos(1.0 + i) for i, v in enumerate(x)]
        steps = steps_of(spec)

        def analytic(window: int, start: list[dict | None]) -> tuple[list[dict | None], list[float] | None]:
            states = [dict(s) if s is not None else None for s in start]
            pred, outputs, caches = net_forward(nodes, x, states)
            grads = empty_grads(nodes, trained)
            g_input = net_backward(nodes, x, outputs, caches, pgm.loss_gradient(loss_kind, pred, target), grads, fused, window)
            return grads, g_input

        # Full window, from zero and from a carried state.
        carried = zero_states(nodes)
        net_forward(nodes, samples[0][0], carried)
        for start, per_block, what in ((zero_states(nodes), 9, "from zero"), (carried, 3, "from a kept state")):
            def loss(inputs: list[float], start=start) -> float:
                states = [dict(s) if s is not None else None for s in start]
                return pgm.loss_value(loss_kind, net_forward(nodes, inputs, states)[0], target)

            grads, g_input = analytic(steps, start)
            require_pairs_agree(finite_difference_pairs(nodes, x, grads, g_input, loss, per_block), f"{name} ({what})")

        # K >= T is the full window, exactly.
        full = analytic(steps, zero_states(nodes))
        for window in (steps + 1, steps + 7, 10 ** 6):
            if analytic(window, zero_states(nodes)) != full:
                raise SystemExit(f"golden_recurrent: {name}: a window of {window} steps differs from the full window")

        # Shorter windows (the shortest and the longest): the derivative of the detached network.
        constant_outputs = net_forward(constant, x, zero_states(constant))[1]
        for window in sorted(w for w in {1, steps - 1} if 0 < w < steps):
            def detached_loss(inputs: list[float], window=window) -> float:
                return pgm.loss_value(loss_kind, detached_forward(nodes, constant, inputs, x, constant_outputs, window), target)

            for node, fixed in zip(net_layers(nodes), net_layers(constant)):
                if "w" in node and (node["w"] != fixed["w"] or node["b"] != fixed["b"]):
                    raise SystemExit("golden_recurrent: the constant network must start as a copy")
            grads, g_input = analytic(window, zero_states(nodes))
            if grads == full[0]:
                raise SystemExit(f"golden_recurrent: {name}: a window of {window} steps changes nothing")
            require_pairs_agree(finite_difference_pairs(nodes, x, grads, g_input, detached_loss, 4), f"{name} (window {window})")
            # A recurrent first layer gets no gradient at the input rows in front of its window.
            first = net_layers(nodes)[0]
            if first["type"] in GATES:
                early = (first["steps"] - min(window, first["steps"])) * first["in"]
                if any(v != 0.0 for v in g_input[:early]) or not any(v != 0.0 for v in g_input[early:]):
                    raise SystemExit(f"golden_recurrent: {name}: the input gradient does not follow the window")


def check_clipping() -> None:
    """The clipped gradient has the norm clip * norm / (norm + 1e-6); the cases named "on"
    clip every micro batch, "mixed" some, "off" none, and "off" trains like no clipping."""
    grads: list[dict | None] = [{"w": [3.0, -4.0], "b": [12.0]}, None, {"w": [0.0], "b": [-84.0]}]
    factor = clip_gradients(grads, 2, 4.25)  # averaged: (1.5, -2, 6, 0, -42), norm 42.5
    norm = math.sqrt(sum((v / 2.0) ** 2 for grad in grads if grad is not None for key in ("w", "b") for v in grad[key]))
    if abs(factor - 4.25 / (42.5 + 1.0e-6)) > 1.0e-15 or abs(norm - 42.5 * factor) > 1.0e-12 or norm > 4.25:
        raise SystemExit("golden_recurrent: clipping does not produce the promised norm")
    if clip_gradients(grads, 2, 0.0) != 1.0 or clip_gradients(grads, 2, 1000.0) != 1.0:
        raise SystemExit("golden_recurrent: clipping must leave a small gradient alone")

    def factors_of(name: str) -> list[float]:
        if name in CLIP_MLP_CASES:
            opt_kind, clip_norm = CLIP_MLP_CASES[name]
            return list(training_run(list(CLIP_MLP[0]), CLIP_MLP[1], CLIP_MLP[2], opt_kind, clip_norm=clip_norm, samples=8)["clip_factors"])
        network, opt_kind, options = TRAINING_CASES[name]
        return list(network_run(network, opt_kind, **options)["clip_factors"])

    for name in list(TRAINING_CASES) + list(CLIP_MLP_CASES):
        if "clip" not in name:
            continue
        factors = factors_of(name)
        clipped = sum(1 for f in factors if f < 1.0)
        expected = "none" if "_off_" in name else ("some" if "_mixed_" in name else "all")
        if {"none": clipped != 0, "some": clipped in (0, len(factors)), "all": clipped != len(factors)}[expected]:
            raise SystemExit(f"golden_recurrent: {name} should clip {expected} of its micro batches, factors {factors}")
    network, opt_kind, options = TRAINING_CASES["rnn_clip_off_lstm_cls_sgd"]
    unclipped = network_run(network, opt_kind, **dict(options, clip_norm=0.0))
    if {k: v for k, v in network_run(network, opt_kind, **options).items() if k != "clip_factors"} \
            != {k: v for k, v in unclipped.items() if k != "clip_factors"}:
        raise SystemExit("golden_recurrent: a clip value above every norm must not change the training")


def check_training_cases() -> None:
    """Every case trains what its name says, and the windows and state modes make a difference."""
    for name, (network, _, options) in TRAINING_CASES.items():
        spec = NETWORKS[network][0]
        nodes = make_net(spec)
        trained = trained_nodes(nodes, options.get("mode", "full"), options.get("frozen_prefix", 0))
        recurrent_trained = any(is_trained and node["layer"]["type"] in GATES for node, is_trained in zip(nodes, trained))
        passes_recurrent = any(node["layer"]["type"] in GATES for node in nodes[trained.index(True):])
        if name.startswith("rnn_head_") and (recurrent_trained or passes_recurrent or options.get("window", 0) != 0):
            raise SystemExit(f"golden_recurrent: {name} must leave the recurrent layers frozen")
        if ("bptt" in name) and not recurrent_trained:
            raise SystemExit(f"golden_recurrent: {name} must train a recurrent layer")
        if "_tbptt_" in name and options["window"] >= steps_of(spec):
            raise SystemExit(f"golden_recurrent: the window of {name} is not shorter than the sequence")
        if "_bptt_" in name and options["window"] < steps_of(spec):
            raise SystemExit(f"golden_recurrent: the window of {name} does not cover the sequence")
    different = [("rnn_tbptt_lstm_cls_k1_sgd", "rnn_bptt_lstm_cls_sgd"), ("rnn_keep_lstm_cls_sgd", "rnn_bptt_lstm_cls_sgd"),
                 ("rnn_tbptt_gru_cls_k2_sgd", "rnn_bptt_gru_cls_sgd")]
    for one, other in different:
        a, b = (network_run(TRAINING_CASES[n][0], TRAINING_CASES[n][1], **TRAINING_CASES[n][2]) for n in (one, other))
        if a["final_trainable"] == b["final_trainable"]:
            raise SystemExit(f"golden_recurrent: {one} trains like {other}")


@functools.lru_cache(maxsize=None)
def self_check() -> None:
    check_single_step_closed_form()
    check_state_is_carried()
    check_gradients()
    check_clipping()
    check_training_cases()


CASES = {
    "rnn_kernels": case_rnn_kernels,
    "rnn_inference": case_rnn_inference,
    "rnn_state": case_rnn_state,
}
for _name in TRAINING_CASES:
    CASES[_name] = functools.partial(case_training, _name)
for _name in CLIP_MLP_CASES:
    CASES[_name] = functools.partial(case_clip_mlp, _name)
