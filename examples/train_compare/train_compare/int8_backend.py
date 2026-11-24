"""The PC counterpart of an int8 case: a numpy simulation of the device's quantised training.

An int8 case is a MobileNet whose model image carries its own quantisation (``case.py``):
int8 tensors with a scale and a zero point each, int8 weights with a scale per output
channel, float32 biases, and the ``inference_u8`` input convention. The feature extractor
is frozen in the model image; the device trains the classifier with
``ModelRuntime::train_sample_u8`` on the 8-bit samples and evaluates with
``ModelRuntime::inference_u8``.

There is no floating-point model that computes the same numbers, and PyTorch has no
counterpart of this update rule. What can be compared with the device exactly is a
simulation of its arithmetic, and that is what this module is. It reads the model the
device runs (``model.hex`` and ``model_trainable.hex``, decoded with the exporter's reader)
and computes, as ``doc/quantisation.md`` specifies and ``tools/golden_quant.py`` does for
the runtime's own tests:

**Features.** The int8 tensor that the classifier reads, for every sample, with the
exporter's simulation of the quantised forward pass
(``nmcm_common.executor.quantized.run_quantized_u8``). It does not change during training.

**One training sample** (``x_q``: these features, ``w_q``: int8 weights, ``b``: float32 bias)::

    acc[o]   = sum_i (x_q[i] - zero_in) * w_q[o][i]                     integers
    value[o] = float32(acc[o]) * scale_in * weight_scale[o] + b[o]      float32, in this order
    y_q[o]   = clamp(round(value[o] / scale_out) + zero_out, -128, 127)
    z[o]     = (y_q[o] - zero_out) * scale_out                          the model output
    loss, g  = loss and its gradient at z, in float32 (numpy_backend.loss_and_gradient)
    g        = P(g)
    x[i]     = (x_q[i] - zero_in) * scale_in
    grad_b[o]    = P(grad_b[o] + g[o])
    grad_w[o][i] = P(grad_w[o][i] + g[o] * x[i])

``P`` rounds a gradient to the grid of ``QuantizationConfig::gradient_scale`` (1/64) and
clamps it like an int8 value, to [-2, 127/64]: every gradient the runtime stores in an int8
training has this precision. Rounding is to the nearest value, exact halves away from zero.

**One optimizer step**, after ``micro_batch_size`` samples, with ``mean = 1 / micro_batch_size``::

    gradient = grad * mean, then gradient clipping as in numpy_backend.clip_gradients
    w        = float32(w_q) * weight_scale[o]
    w        = optimizer step in float32 (numpy_backend module documentation)
    w_q      = clamp(round(w / weight_scale[o]), -128, 127)
    b        = optimizer step in float32; the bias is not rounded

A step that moves a weight by less than half its scale leaves it where it is, a weight
cannot leave ``+-127 * weight_scale``, and an output cannot leave the range of its scale.

**How exact the simulation is.** Every operation above is an integer operation or a single
float32 operation with a defined rounding, performed in the order of the runtime, except the
``exp`` and ``log`` of the losses ``softmax_cross_entropy`` and ``sigmoid_bce``, where numpy's
functions and the runtime's own (``edgeist/runtime/math.hpp``) can differ in the last bit.
Such a difference changes a loss value in its last digits. It changes a weight only if it
moves a gradient across a rounding boundary of ``P``; :func:`train` reports how close the
closest such decision was (``closest_rounding``). Adam's bias correction is formed as the
runtime forms it (:func:`one_minus_power`). With the loss ``mse`` nothing depends on a
library function, and the device is expected to agree with the simulation in every bit.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from train_compare.arch import HEAD
from train_compare.case import Case
from train_compare.numpy_backend import Evaluation, TrainingError, TrainingRun, evaluate, one_minus_power
from train_compare.recipe import Recipe, trained_names
from nmcm_common.executor.quantized import dequantize, quantize, run_quantized_u8
from nmcm_common.ir import Graph
from nmcm_common.nmcf import read_model, to_graph

F32 = np.float32
#: ``QuantizationConfig::gradient_scale`` of the runtime, which the device program does not change.
GRADIENT_SCALE = F32(1.0 / 64.0)


class QuantizedModelError(ValueError):
    """A model that is not an int8 case of this workflow."""


def load_graph(directory: str) -> Graph:
    """The model of a case as the device has it: the two images, decoded with the exporter's reader."""
    with open(os.path.join(directory, "model.hex"), "rb") as model, open(os.path.join(directory, "model_trainable.hex"), "rb") as trainable:
        return to_graph(read_model(model.read(), trainable.read()))


def gradient_precision(values: np.ndarray) -> np.ndarray:
    """``P``: float32 values on the grid of the gradient scale, clamped like int8 values."""
    return dequantize(quantize(values, GRADIENT_SCALE, 0), GRADIENT_SCALE, 0)


def sequential_sum(values: np.ndarray) -> np.float32:
    """The float32 sum of ``values`` taken one after the other, as a loop in C adds them."""
    flat = np.asarray(values, dtype=F32).reshape(-1)
    return F32(np.cumsum(flat, dtype=F32)[-1]) if flat.size else F32(0.0)


def sample_loss(kind: str, z: np.ndarray, target: np.ndarray) -> tuple[np.float32, np.ndarray]:
    """Loss of one sample and its gradient at the outputs, in float32 and in the order of ``runtime/src/losses.cpp``."""
    count = F32(z.size)
    if kind == "softmax_cross_entropy":
        shifted = z - z.max()
        log_sum = np.log(sequential_sum(np.exp(shifted)))
        log_probabilities = shifted - log_sum
        return F32(-sequential_sum(target * log_probabilities)), (np.exp(log_probabilities) - target).astype(F32)
    if kind == "mse":
        difference = z - target
        return F32(sequential_sum(difference * difference) / count), (F32(2.0) / count) * difference
    if kind == "sigmoid_bce":
        e = np.exp(-np.abs(z))
        values = np.maximum(z, F32(0.0)) - z * target + np.log1p(e)
        # activations::sigmoid: 1 / (1 + exp(-z)) for z >= 0, exp(z) / (1 + exp(z)) otherwise.
        sigmoid = np.where(z >= 0, F32(1.0) / (F32(1.0) + e), e / (F32(1.0) + e)).astype(F32)
        return F32(sequential_sum(values) / count), (F32(1.0) / count) * (sigmoid - target)
    raise ValueError(f"unknown loss '{kind}'")


@dataclass
class Head:
    """The classifier of a quantised model: a ``Linear`` layer with int8 weights and a float32 bias."""

    #: int8 weights ``(outputs, inputs)``.
    codes: np.ndarray
    #: float32 weight scale of every output row.
    weight_scales: np.ndarray
    #: float32 bias.
    bias: np.ndarray
    input_scale: np.float32
    input_zero_point: int
    output_scale: np.float32
    output_zero_point: int

    def decoded_weights(self) -> np.ndarray:
        """The weights as the runtime reads them: ``float32(q) * weight_scale[o]``."""
        return self.codes.astype(F32) * self.weight_scales[:, None]

    def decode_input(self, features: np.ndarray) -> np.ndarray:
        """The real values of the int8 features, ``(q - zero point) * scale``."""
        return dequantize(features, self.input_scale, self.input_zero_point)

    def output_codes(self, features: np.ndarray) -> np.ndarray:
        """The int8 output of the layer for int8 features ``(..., inputs)``."""
        acc = (features.astype(np.int64) - self.input_zero_point) @ self.codes.astype(np.int64).T
        value = acc.astype(F32) * self.input_scale * self.weight_scales + self.bias
        return quantize(value, self.output_scale, self.output_zero_point)

    def outputs(self, features: np.ndarray) -> np.ndarray:
        """The model output: the decoded int8 output."""
        return dequantize(self.output_codes(features), self.output_scale, self.output_zero_point)


@dataclass
class QuantizedModel:
    """An int8 case as the device runs it."""

    graph: Graph
    #: Index of the classifier, and of the tensor it reads (a layer index).
    head_index: int
    features_index: int
    head: Head

    def features(self, pixels: np.ndarray) -> np.ndarray:
        """The int8 features of 8-bit samples ``(count,) + input shape``."""
        return run_quantized_u8(self.graph, pixels, return_all=True)[self.features_index]

    def description(self) -> dict[str, Any]:
        """The quantisation parameters the training depends on, for the result file and the comparison."""
        head = self.head
        return {
            "input_scale": float(self.graph.input_scale),
            "input_zero_point": int(self.graph.input_zero_point),
            "gradient_scale": float(GRADIENT_SCALE),
            "head_input_scale": float(head.input_scale),
            "head_input_zero_point": head.input_zero_point,
            "head_weight_scale": [float(scale) for scale in np.unique(head.weight_scales)],
            "head_output_scale": float(head.output_scale),
            "head_output_zero_point": head.output_zero_point,
        }


def quantized_model(graph: Graph) -> QuantizedModel:
    """Finds the classifier of a quantised graph and checks that the graph is an int8 case."""
    if not graph.is_quantized() or not graph.input_scale > 0.0:
        raise QuantizedModelError("the model carries no quantisation: it is not an int8 case")
    head_index = len(graph.nodes) - 1
    node = graph.nodes[head_index]
    weight = node.params.get("weight")
    if node.kind != "Linear" or node.weight_scales is None or weight is None or weight.data.dtype != np.int8 or "bias" not in node.params:
        raise QuantizedModelError("the last layer of an int8 case is a Linear layer with int8 weights, weight scales and a float32 bias")
    if node.activation != "None" or len(node.inputs) != 1 or node.inputs[0] < 0:
        raise QuantizedModelError("the classifier of an int8 case reads one layer output and has no fused activation")
    trainable = [index for index, other in enumerate(graph.nodes) if other.has_trainable_params()]
    if trainable != [head_index]:
        raise QuantizedModelError("in an int8 case the classifier is the only layer with trainable parameters")
    source = graph.nodes[node.inputs[0]]
    scales = np.asarray(node.weight_scales, dtype=F32).reshape(-1)
    if scales.size == 1:
        scales = np.full(weight.data.shape[0], scales[0], dtype=F32)
    head = Head(
        np.array(weight.data, dtype=np.int8),
        scales,
        np.array(node.params["bias"].data, dtype=F32),
        F32(source.output_scale),
        int(source.output_zero_point),
        F32(node.output_scale),
        int(node.output_zero_point),
    )
    return QuantizedModel(graph, head_index, node.inputs[0], head)


@dataclass
class Int8Run:
    """What the simulation reports beside a :class:`~train_compare.numpy_backend.TrainingRun`."""

    #: Final int8 weights of the trained tensors, by state-dictionary name.
    codes: dict[str, np.ndarray]
    #: The quantisation parameters (:meth:`QuantizedModel.description`).
    quantization: dict[str, Any]
    #: Distance of the closest rounding of a loss gradient to its rounding boundary, in steps
    #: of the gradient grid (0.5 is as far as it gets), and the optimizer step it occurred in.
    #: ``None`` for a loss without ``exp`` and ``log``.
    closest_rounding: float | None = None
    closest_rounding_step: int | None = None
    #: Number of gradient values that reached the limits of the gradient grid, and of
    #: weights at +-127 or -128 after training.
    clamped_gradients: int = 0
    saturated_weights: int = 0
    notes: list[str] = field(default_factory=list)


class _Optimizer:
    """SGD, momentum and Adam of ``ModelRuntime::apply_typed_optimizer``, operation by operation in float32."""

    def __init__(self, recipe: Recipe, shapes: dict[str, tuple[int, ...]]) -> None:
        self.recipe = recipe
        self.first = {name: np.zeros(shape, dtype=F32) for name, shape in shapes.items()}
        self.second = {name: np.zeros(shape, dtype=F32) for name, shape in shapes.items()}

    def step(self, name: str, param: np.ndarray, gradient: np.ndarray, timestep: int) -> np.ndarray:
        recipe = self.recipe
        lr = F32(recipe.learning_rate)
        if recipe.optimizer == "sgd":
            return param - lr * gradient
        if recipe.optimizer == "momentum":
            self.first[name] = F32(recipe.momentum) * self.first[name] + gradient
            return param - lr * self.first[name]
        beta1, beta2 = F32(recipe.beta1), F32(recipe.beta2)
        correction1 = F32(one_minus_power(beta1, timestep))
        correction2 = F32(one_minus_power(beta2, timestep))
        self.first[name] = beta1 * self.first[name] + (F32(1.0) - beta1) * gradient
        self.second[name] = beta2 * self.second[name] + (F32(1.0) - beta2) * gradient * gradient
        return param - lr * (self.first[name] / correction1) / (np.sqrt(self.second[name] / correction2) + F32(recipe.epsilon))


def _rounding_distance(gradient: np.ndarray) -> float:
    """How far the values are from a rounding boundary of the gradient grid, at least (0 to 0.5 steps)."""
    steps = np.abs(gradient.astype(F32) / GRADIENT_SCALE)
    inside = steps[steps < F32(127.0)]  # beyond that the clamp decides, not the rounding
    if inside.size == 0:
        return 0.5
    return float(np.min(np.abs(inside - np.floor(inside) - F32(0.5))))


def _clamped(sums: np.ndarray) -> int:
    """Number of accumulated gradients that lie beyond the gradient grid and are cut off by ``P``."""
    steps = sums.astype(F32) / GRADIENT_SCALE
    return int(np.sum((steps >= F32(127.5)) | (steps <= F32(-128.5))))


def train(case: Case) -> tuple[TrainingRun, Int8Run]:
    """Evaluates, trains the classifier as the device does, evaluates again."""
    config, recipe, data = case.config, case.packed.recipe, case.data
    if not recipe.quantized:
        raise QuantizedModelError("the case is an fp32 case; the int8 backend simulates int8 cases (export_case.py --data-type int8)")
    if data.train_samples.dtype != np.uint8:
        raise QuantizedModelError("an int8 case has 8-bit samples")
    model = quantized_model(load_graph(case.directory))
    head = model.head
    if F32(model.graph.input_scale) != F32(data.scale):
        raise QuantizedModelError("the input scale of the model is not the scale of the 8-bit samples")
    names = trained_names(recipe, config)
    weight_name, bias_name = f"{HEAD}.weight", f"{HEAD}.bias"
    if names != [weight_name, bias_name]:
        raise QuantizedModelError("an int8 case trains the classifier")

    shape = (-1,) + tuple(config.input_shape)
    train_features = model.features(data.train_samples.reshape(shape))
    eval_features = model.features(data.eval_samples.reshape(shape))
    train_targets = data.targets("train").astype(F32)
    eval_labels, eval_targets = data.labels("eval"), data.targets("eval").astype(F32)

    def evaluation() -> Evaluation:
        return evaluate(head.outputs(eval_features), eval_labels, eval_targets, recipe.loss)

    before = evaluation()
    optimizer = _Optimizer(recipe, {weight_name: head.codes.shape, bias_name: head.bias.shape})
    batch = recipe.micro_batch_size
    mean = F32(1.0) / F32(batch)
    fragile = recipe.loss != "mse"
    extras = Int8Run({}, model.description(), 0.5 if fragile else None, 0 if fragile else None)
    step_loss = np.zeros(recipe.steps, dtype=F32)
    norms = np.zeros(recipe.steps, dtype=F32)
    order = case.packed.order
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for step in range(recipe.steps):
            grad_w = np.zeros(head.codes.shape, dtype=F32)
            grad_b = np.zeros(head.bias.shape, dtype=F32)
            loss_sum = F32(0.0)
            for index in order[step * batch : (step + 1) * batch].astype(np.int64):
                features = train_features[index]
                loss, gradient = sample_loss(recipe.loss, head.outputs(features), train_targets[index])
                loss_sum = F32(loss_sum + loss)
                if fragile:
                    distance = _rounding_distance(gradient)
                    if distance < extras.closest_rounding:
                        extras.closest_rounding, extras.closest_rounding_step = distance, step
                gradient = gradient_precision(gradient)
                sums_b = grad_b + gradient
                sums_w = grad_w + gradient[:, None] * head.decode_input(features)[None, :]
                grad_b, grad_w = gradient_precision(sums_b), gradient_precision(sums_w)
                extras.clamped_gradients += _clamped(sums_b) + _clamped(sums_w)
            step_loss[step] = loss_sum / F32(batch)
            if not np.isfinite(step_loss[step]):
                raise TrainingError(f"the loss of step {step} is not finite; lower the learning rate")
            mean_w, mean_b = grad_w * mean, grad_b * mean
            # ModelRuntime::gradient_square_sum: the blocks in the order weights, bias, value by value.
            squares = sequential_sum(np.concatenate([(mean_w * mean_w).reshape(-1), mean_b * mean_b]))
            norms[step] = np.sqrt(squares)
            if recipe.gradient_clip_norm > 0.0:
                factor = F32(recipe.gradient_clip_norm) / (np.sqrt(squares) + F32(1.0e-6))
                if factor < F32(1.0):
                    mean_w, mean_b = mean_w * factor, mean_b * factor
            weights = optimizer.step(weight_name, head.decoded_weights(), mean_w, step + 1)
            head.codes = np.stack([quantize(weights[row], head.weight_scales[row], 0) for row in range(weights.shape[0])])
            head.bias = optimizer.step(bias_name, head.bias, mean_b, step + 1).astype(F32)
    after = evaluation()
    extras.codes = {weight_name: head.codes.copy()}
    extras.saturated_weights = int(np.sum((head.codes == 127) | (head.codes == -128)))
    state = {name: np.array(value, dtype=F32) for name, value in case.state.items()}
    state[weight_name] = head.decoded_weights()
    state[bias_name] = head.bias.copy()
    return TrainingRun(step_loss, before, after, state, names, norms), extras
