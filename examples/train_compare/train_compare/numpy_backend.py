"""PC training in plain numpy: the reference that runs without PyTorch.

This is an independent, straightforward implementation of what the recipe describes. It
shares no code with the C++ runtime and computes in float32 (``dtype`` can be set to float64
for the finite-difference tests):

- **mobilenet**: the feature extractor is frozen, so its output for every sample is computed
  once, with the exporter's reference executor on the model as defined (BatchNorm layers and
  ReLU6 as separate layers, not the folded model the device runs). The classifier is trained
  on these features: forward, loss, gradient, update.
- **lstm**, **gru**: forward pass and backpropagation through time over the last
  ``bptt_window`` steps, with PyTorch's equations and gate order (LSTM: i, f, g, o; GRU:
  r, z, n with ``n = tanh(W_in x + b_in + r * (W_hn h + b_hn))``, ``h' = (1 - z) * n + z * h``).

Conventions shared with the device (``doc/on_device_training.md``):

- loss per sample: ``softmax_cross_entropy`` = ``-sum_i t_i log_softmax(z)_i``; ``mse`` =
  ``mean_i (z_i - t_i)^2``; ``sigmoid_bce`` = ``mean_i max(z_i, 0) - z_i t_i + log1p(exp(-|z_i|))``;
- the gradient of a step is the sum of the gradients of its samples times ``1 / micro_batch_size``;
- gradient clipping multiplies that mean gradient by ``min(1, clip / (norm + 1e-6))``, with
  ``norm`` its global L2 norm over all trained parameters: the rule of
  ``ModelRuntime::apply_updates`` and of ``torch.nn.utils.clip_grad_norm_``;
- optimizers, with ``g`` the (clipped) mean gradient and ``t`` the step number from 1::

      sgd        p -= lr * g
      momentum   v = momentum * v + g;  p -= lr * v
      adam       m = beta1 * m + (1 - beta1) * g;  v = beta2 * v + (1 - beta2) * g * g
                 p -= lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + epsilon)

  with ``1 - beta^t`` formed as the runtime forms it (``edgeist::math::one_minus_power``):
  ``beta^t`` by repeated squaring in float64, the difference rounded once to the parameters' type.

  These are the update rules of ``ModelRuntime::apply_updates`` and of ``torch.optim.SGD``
  (``dampening=0``, ``nesterov=False``, ``weight_decay=0``) and ``torch.optim.Adam``
  (``amsgrad=False``, ``weight_decay=0``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from train_compare.arch import DENSE, HEAD, RNN, ArchConfig, build_graph, check_state
from train_compare.dataset import Dataset
from train_compare.recipe import Recipe, trained_names
from nmcm_common.executor import run_graph


class TrainingError(RuntimeError):
    """Training produced a value that is not finite."""


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Logistic function without overflow, in the type of ``x``."""
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1 / (1 + e), e / (1 + e)).astype(x.dtype, copy=False)


def loss_and_gradient(kind: str, outputs: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Loss of every sample and its gradient with respect to the model outputs.

    ``outputs`` and ``targets`` are ``(batch, classes)``. Neither result is averaged over the
    batch.
    """
    count = outputs.shape[1]
    if kind == "softmax_cross_entropy":
        shifted = outputs - outputs.max(axis=1, keepdims=True)
        log_probabilities = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        return -(targets * log_probabilities).sum(axis=1), np.exp(log_probabilities) - targets
    if kind == "mse":
        difference = outputs - targets
        return (difference * difference).sum(axis=1) / count, 2 * difference / count
    if kind == "sigmoid_bce":
        values = np.maximum(outputs, 0) - outputs * targets + np.log1p(np.exp(-np.abs(outputs)))
        return values.sum(axis=1) / count, (sigmoid(outputs) - targets) / count
    raise ValueError(f"unknown loss '{kind}'")


# --- models -----------------------------------------------------------------------------------------


class Model:
    """A model with a frozen part (``prepare``) and a trained part (``outputs``, ``gradients``).

    ``prepare`` maps model inputs to what the trained part reads. It is computed once per
    data split, because nothing in it changes during training.
    """

    def __init__(self, config: ArchConfig, state: dict[str, np.ndarray], recipe: Recipe, dtype: Any) -> None:
        self.config = config
        self.recipe = recipe
        self.dtype = dtype
        #: All parameters in the computation type; the trained ones change during training.
        self.params = {name: value.astype(dtype) for name, value in check_state(config, state).items()}
        self.trained = trained_names(recipe, config)

    def prepare(self, inputs: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def outputs(self, prepared: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def gradients(self, prepared: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """Losses of the samples and the *sum* over the samples of the gradients of the trained parameters."""
        raise NotImplementedError

    def _head(self, features: np.ndarray) -> np.ndarray:
        return features @ self.params[f"{HEAD}.weight"].T + self.params[f"{HEAD}.bias"]

    def _head_gradients(
        self, features: np.ndarray, targets: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        losses, d_outputs = loss_and_gradient(self.recipe.loss, self._head(features), targets)
        return losses, d_outputs, {f"{HEAD}.weight": d_outputs.T @ features, f"{HEAD}.bias": d_outputs.sum(axis=0)}


class HeadOnFrozenFeatures(Model):
    """``mobilenet``, and a recurrent model in mode ``last_layer``: a linear classifier on frozen features."""

    def prepare(self, inputs: np.ndarray) -> np.ndarray:
        if self.config.is_recurrent:
            return RecurrentClassifier.features(self.config, self.params, inputs.astype(self.dtype))
        features = build_graph(self.config, {k: np.asarray(v, np.float32) for k, v in self.params.items()}, False)
        return np.ascontiguousarray(run_graph(features, inputs, self.dtype), dtype=self.dtype)

    def outputs(self, prepared: np.ndarray) -> np.ndarray:
        return self._head(prepared)

    def gradients(self, prepared: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        losses, _, gradients = self._head_gradients(prepared, targets)
        return losses, gradients


class RecurrentClassifier(Model):
    """``lstm`` and ``gru`` in mode ``full``: backpropagation through time.

    The stack of ``num_layers`` recurrent layers runs one layer after the other over the whole
    sequence; the gradient at the hidden states of a layer is the gradient at the input of the
    layer above (only the last step of the top layer feeds the hidden Linear + ReLU layers and
    the classifier).
    """

    def prepare(self, inputs: np.ndarray) -> np.ndarray:
        return inputs.astype(self.dtype)

    @staticmethod
    def run_layer(config: ArchConfig, params: dict[str, np.ndarray], layer: int, x: np.ndarray) -> tuple[list[np.ndarray], list[Any]]:
        """One recurrent layer over ``x`` = ``(batch, T, I)`` from a zero state: hidden states and what BPTT needs."""
        w_ih, w_hh = params[f"{RNN}.weight_ih_l{layer}"], params[f"{RNN}.weight_hh_l{layer}"]
        b_ih, b_hh = params[f"{RNN}.bias_ih_l{layer}"], params[f"{RNN}.bias_hh_l{layer}"]
        hidden = config.hidden_size
        h = np.zeros((x.shape[0], hidden), dtype=x.dtype)
        c = np.zeros_like(h)
        states, cache = [], []
        for step in range(x.shape[1]):
            from_input = x[:, step, :] @ w_ih.T + b_ih
            from_state = h @ w_hh.T + b_hh
            if config.arch == "lstm":
                gates = from_input + from_state
                i = sigmoid(gates[:, :hidden])
                f = sigmoid(gates[:, hidden : 2 * hidden])
                g = np.tanh(gates[:, 2 * hidden : 3 * hidden])
                o = sigmoid(gates[:, 3 * hidden :])
                c_next = f * c + i * g
                tanh_c = np.tanh(c_next)
                cache.append((h, c, i, f, g, o, tanh_c))
                h, c = o * tanh_c, c_next
            else:
                r = sigmoid(from_input[:, :hidden] + from_state[:, :hidden])
                z = sigmoid(from_input[:, hidden : 2 * hidden] + from_state[:, hidden : 2 * hidden])
                state_n = from_state[:, 2 * hidden :]
                n = np.tanh(from_input[:, 2 * hidden :] + r * state_n)
                cache.append((h, r, z, n, state_n))
                h = (1 - z) * n + z * h
            states.append(h)
        return states, cache

    @staticmethod
    def run(config: ArchConfig, params: dict[str, np.ndarray], x: np.ndarray) -> list[tuple[np.ndarray, list[np.ndarray], list[Any]]]:
        """The stack over ``x``: for every layer its input sequence, its hidden states and its cache."""
        layers = []
        current = x
        for layer in range(config.num_layers):
            states, cache = RecurrentClassifier.run_layer(config, params, layer, current)
            layers.append((current, states, cache))
            current = np.stack(states, axis=1)
        return layers

    @staticmethod
    def dense(config: ArchConfig, params: dict[str, np.ndarray], features: np.ndarray) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        """The hidden Linear + ReLU layers: their output and, per layer, its input and pre-activation."""
        trace = []
        for index in range(config.dense_layers):
            z = features @ params[f"{DENSE}.{index}.weight"].T + params[f"{DENSE}.{index}.bias"]
            trace.append((features, z))
            features = np.maximum(z, 0).astype(z.dtype, copy=False)
        return features, trace

    @staticmethod
    def features(config: ArchConfig, params: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
        """What the classifier reads: the hidden layers on the last state of the top recurrent layer."""
        return RecurrentClassifier.dense(config, params, RecurrentClassifier.run(config, params, x)[-1][1][-1])[0]

    def outputs(self, prepared: np.ndarray) -> np.ndarray:
        return self._head(self.features(self.config, self.params, prepared))

    def _bptt(self, layer: int, x: np.ndarray, cache: list[Any], d_states: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Gradients of one recurrent layer from the gradients at its hidden states, and the gradient at its input."""
        w_ih = self.params[f"{RNN}.weight_ih_l{layer}"]
        w_hh = self.params[f"{RNN}.weight_hh_l{layer}"]
        d_w_ih = np.zeros_like(w_ih)
        d_w_hh = np.zeros_like(w_hh)
        d_b_ih = np.zeros_like(self.params[f"{RNN}.bias_ih_l{layer}"])
        d_b_hh = np.zeros_like(d_b_ih)
        d_x = np.zeros_like(x)
        steps = x.shape[1]
        d_h = np.zeros_like(d_states[:, 0, :])
        d_c = np.zeros_like(d_h)
        first = max(0, steps - self.recipe.bptt_window)
        for step in range(steps - 1, first - 1, -1):
            d_h = d_h + d_states[:, step, :]
            if self.config.arch == "lstm":
                h_prev, c_prev, i, f, g, o, tanh_c = cache[step]
                d_c = d_c + d_h * o * (1 - tanh_c * tanh_c)
                d_gates = np.concatenate(
                    [
                        d_c * g * i * (1 - i),
                        d_c * c_prev * f * (1 - f),
                        d_c * i * (1 - g * g),
                        d_h * tanh_c * o * (1 - o),
                    ],
                    axis=1,
                )
                d_from_input = d_from_state = d_gates
                d_c = d_c * f
                d_h = d_gates @ w_hh
            else:
                h_prev, r, z, n, state_n = cache[step]
                d_n = d_h * (1 - z) * (1 - n * n)
                d_z = d_h * (h_prev - n) * z * (1 - z)
                d_r = d_n * state_n * r * (1 - r)
                d_from_input = np.concatenate([d_r, d_z, d_n], axis=1)
                d_from_state = np.concatenate([d_r, d_z, d_n * r], axis=1)
                d_h = d_h * z + d_from_state @ w_hh
            d_w_ih += d_from_input.T @ x[:, step, :]
            d_w_hh += d_from_state.T @ h_prev
            d_b_ih += d_from_input.sum(axis=0)
            d_b_hh += d_from_state.sum(axis=0)
            if layer > 0:
                d_x[:, step, :] = d_from_input @ w_ih
        names = {f"{RNN}.weight_ih_l{layer}": d_w_ih, f"{RNN}.weight_hh_l{layer}": d_w_hh, f"{RNN}.bias_ih_l{layer}": d_b_ih, f"{RNN}.bias_hh_l{layer}": d_b_hh}
        return names, d_x

    def gradients(self, prepared: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        x = prepared
        layers = self.run(self.config, self.params, x)
        top, trace = self.dense(self.config, self.params, layers[-1][1][-1])
        losses, d_outputs, gradients = self._head_gradients(top, targets)
        d_features = d_outputs @ self.params[f"{HEAD}.weight"]
        dense_gradients: dict[str, np.ndarray] = {}
        for index in reversed(range(self.config.dense_layers)):
            inputs, z = trace[index]
            d_z = d_features * (z > 0)
            dense_gradients[f"{DENSE}.{index}.weight"] = d_z.T @ inputs
            dense_gradients[f"{DENSE}.{index}.bias"] = d_z.sum(axis=0)
            d_features = d_z @ self.params[f"{DENSE}.{index}.weight"]
        for index in range(self.config.dense_layers):
            gradients[f"{DENSE}.{index}.weight"] = dense_gradients[f"{DENSE}.{index}.weight"]
            gradients[f"{DENSE}.{index}.bias"] = dense_gradients[f"{DENSE}.{index}.bias"]
        d_states = np.zeros((x.shape[0], x.shape[1], self.config.hidden_size), dtype=x.dtype)
        d_states[:, -1, :] = d_features
        recurrent: dict[str, np.ndarray] = {}
        for layer in reversed(range(self.config.num_layers)):
            layer_input, _, cache = layers[layer]
            names, d_states = self._bptt(layer, layer_input, cache, d_states)
            recurrent.update(names)
        for layer in range(self.config.num_layers):
            for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"):
                key = f"{RNN}.{name}_l{layer}"
                gradients[key] = recurrent[key]
        return losses, gradients


def make_model(config: ArchConfig, state: dict[str, np.ndarray], recipe: Recipe, dtype: Any = np.float32) -> Model:
    if config.is_recurrent and recipe.mode == "full":
        return RecurrentClassifier(config, state, recipe, dtype)
    return HeadOnFrozenFeatures(config, state, recipe, dtype)


# --- optimizer ----------------------------------------------------------------------------------------


def clip_gradients(gradients: dict[str, np.ndarray], clip_norm: float) -> float:
    """Gradient clipping as the runtime and ``torch.nn.utils.clip_grad_norm_`` do it; returns the norm.

    ``norm`` is the L2 norm over all gradients together, computed in their type in the
    order of the dictionary (the order of the layers). With ``clip_norm > 0`` the gradients
    are multiplied in place by ``min(1, clip_norm / (norm + 1e-6))``.
    """
    kind = next(iter(gradients.values())).dtype.type
    total = kind(0)
    for value in gradients.values():
        total += np.sum(value * value, dtype=kind)
    norm = np.sqrt(total)
    if clip_norm > 0.0:
        factor = kind(clip_norm) / (norm + kind(1.0e-6))
        if factor < 1:
            for value in gradients.values():
                value *= factor
    return float(norm)


def one_minus_power(base: float, n: int) -> float:
    """1 - base^n as ``edgeist::math::one_minus_power``: base^n by repeated squaring in float64 and the
    difference in float64 (Python's floats); the caller rounds it once."""
    power, square = 1.0, float(base)
    while n:
        if n & 1:
            power *= square
        n >>= 1
        if n:
            square *= square
    return 1.0 - power


class Optimizer:
    """SGD, momentum and Adam as written in the module documentation, in the type of the parameters."""

    def __init__(self, recipe: Recipe, params: dict[str, np.ndarray], names: list[str]) -> None:
        self.recipe = recipe
        self.step_number = 0
        self.first = {name: np.zeros_like(params[name]) for name in names}
        self.second = {name: np.zeros_like(params[name]) for name in names}

    def step(self, params: dict[str, np.ndarray], gradients: dict[str, np.ndarray]) -> None:
        recipe = self.recipe
        self.step_number += 1
        for name, gradient in gradients.items():
            kind = gradient.dtype.type
            lr = kind(recipe.learning_rate)
            if recipe.optimizer == "sgd":
                params[name] -= lr * gradient
            elif recipe.optimizer == "momentum":
                self.first[name] = kind(recipe.momentum) * self.first[name] + gradient
                params[name] -= lr * self.first[name]
            else:
                beta1, beta2 = kind(recipe.beta1), kind(recipe.beta2)
                self.first[name] = beta1 * self.first[name] + (kind(1) - beta1) * gradient
                self.second[name] = beta2 * self.second[name] + (kind(1) - beta2) * gradient * gradient
                correction1 = kind(one_minus_power(beta1, self.step_number))
                correction2 = kind(one_minus_power(beta2, self.step_number))
                params[name] -= (
                    lr * (self.first[name] / correction1) / (np.sqrt(self.second[name] / correction2) + kind(recipe.epsilon))
                )


# --- training -----------------------------------------------------------------------------------------


@dataclass
class Evaluation:
    """Model outputs for the evaluation split and what follows from them."""

    outputs: np.ndarray
    correct: int
    loss: float


@dataclass
class TrainingRun:
    """Everything a backend reports; ``result.py`` stores it."""

    step_loss: np.ndarray
    before: Evaluation
    after: Evaluation
    #: Final values of all parameters (float32), trained or not, by state-dictionary name.
    state: dict[str, np.ndarray]
    #: Names of the parameters that were trained.
    trained: list[str]
    #: Global L2 norm of the mean gradient of every step, before clipping.
    gradient_norm: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))


def evaluate(outputs: np.ndarray, labels: np.ndarray, targets: np.ndarray, loss: str) -> Evaluation:
    """Accuracy (first maximum wins, as ``std::max_element``) and mean loss of the evaluation split."""
    losses, _ = loss_and_gradient(loss, outputs, targets)
    correct = int(np.sum(np.argmax(outputs, axis=1) == labels))
    return Evaluation(np.asarray(outputs, dtype=np.float32), correct, float(np.mean(losses, dtype=np.float64)))


def train(
    config: ArchConfig,
    state: dict[str, np.ndarray],
    dataset: Dataset,
    recipe: Recipe,
    order: np.ndarray,
    dtype: Any = np.float32,
) -> TrainingRun:
    """Evaluates, trains as the recipe says, evaluates again."""
    model = make_model(config, state, recipe, dtype)
    train_inputs = model.prepare(dataset.samples_float("train", config.input_shape))
    train_targets = dataset.targets("train").astype(dtype)
    eval_inputs = model.prepare(dataset.samples_float("eval", config.input_shape))
    eval_labels, eval_targets = dataset.labels("eval"), dataset.targets("eval").astype(dtype)

    before = evaluate(model.outputs(eval_inputs), eval_labels, eval_targets, recipe.loss)
    optimizer = Optimizer(recipe, model.params, model.trained)
    batch = recipe.micro_batch_size
    scale = np.dtype(dtype).type(1.0 / batch)
    step_loss = np.zeros(recipe.steps, dtype=np.float32)
    norms = np.zeros(recipe.steps, dtype=np.float32)
    for step in range(recipe.steps):
        indices = order[step * batch : (step + 1) * batch].astype(np.int64)
        # A diverging run overflows; it is reported below instead of by numpy warnings.
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            losses, sums = model.gradients(train_inputs[indices], train_targets[indices])
            gradients = {name: sums[name] * scale for name in model.trained}
            norms[step] = clip_gradients(gradients, recipe.gradient_clip_norm)
            optimizer.step(model.params, gradients)
            step_loss[step] = np.sum(losses, dtype=dtype) * scale
        if not np.isfinite(step_loss[step]):
            raise TrainingError(f"the loss of step {step} is not finite; lower the learning rate")
    after = evaluate(model.outputs(eval_inputs), eval_labels, eval_targets, recipe.loss)
    final = {name: np.asarray(value, dtype=np.float32) for name, value in model.params.items()}
    return TrainingRun(step_loss, before, after, final, list(model.trained), norms)


@dataclass
class Sensitivity:
    """How far repetitions of a training run with a minimally changed start end from that run."""

    #: Name of the tensor of which one element was changed, and the number of repetitions.
    tensor: str
    trials: int
    #: Largest absolute differences over all repetitions.
    loss: float
    loss_step: int
    outputs: float
    parameters: float


def rounding_sensitivity(
    config: ArchConfig,
    state: dict[str, np.ndarray],
    dataset: Dataset,
    recipe: Recipe,
    order: np.ndarray,
    reference: TrainingRun,
    trials: int = 8,
    seed: int = 0,
) -> Sensitivity:
    """Repeats the float32 training with one weight changed by one unit in the last place.

    Two correct float32 implementations of a recipe round differently somewhere (the order of
    a sum, the last bit of ``tanh``), which is a change of this size. A training run can
    amplify it: where the gradient is large and changes quickly, the next step turns a small
    difference of the parameters into a larger one. The differences returned here are
    therefore a lower limit for how closely any two implementations of this recipe, such
    as the PC and the device, can be expected to agree. Each repetition changes another
    element (chosen from ``seed``) of the first trained tensor.
    """
    tensor = reference.trained[0]
    generator = np.random.default_rng(seed)
    candidates = np.flatnonzero(state[tensor])
    found = Sensitivity(tensor, trials, 0.0, 0, 0.0, 0.0)
    for _ in range(trials):
        changed = {name: np.array(value, dtype=np.float32) for name, value in state.items()}
        flat = changed[tensor].reshape(-1)
        index = int(candidates[generator.integers(candidates.size)])
        flat[index] = np.nextafter(flat[index], np.float32(np.inf), dtype=np.float32)
        run = train(config, changed, dataset, recipe, order)
        loss = np.abs(run.step_loss.astype(np.float64) - reference.step_loss.astype(np.float64))
        step = int(np.argmax(loss))
        if loss[step] > found.loss:
            found.loss, found.loss_step = float(loss[step]), step
        found.outputs = max(found.outputs, float(np.abs(run.after.outputs.astype(np.float64) - reference.after.outputs).max()))
        for name in reference.trained:
            found.parameters = max(found.parameters, float(np.abs(run.state[name].astype(np.float64) - reference.state[name]).max()))
    return found
