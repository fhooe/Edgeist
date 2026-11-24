"""Golden cases for the optimizer step count with micro batches of unequal size.

Loaded by python_golden_model.py (see load_extension_cases there); the C++
counterpart is tests/test_optimizer_steps.cpp.

Adam corrects the bias of its moments with 1 - beta^t, where t is the number of
the optimizer step, counted from 1. ModelRuntime::apply_updates() counts its
steps (RuntimeStats::optimizer_steps). Before version 2.1.0 the runtime derived
t as max(1, trained_samples // accumulated_samples) instead, which is the step
number only while every micro batch has the same size: with micro batches of
4, 4 and 2 samples the third step got t = 10 // 2 = 5 instead of 3. A shorter
last batch of an epoch is the common case (examples/desktop, the default
firmware application), so every Adam run over a data set whose size is not a
multiple of the batch size was affected, from the first shorter batch on.

The cases train small networks with micro batches of unequal size and print
what the counted step gives. Each of them also prints the parameters that the
old derivation would give ("..._sample_ratio"), so that the C++ test can show
that the runtime follows the count and not the ratio. Before any number is
printed the module checks that

- the loop below is the loop of training_case() in python_golden_model.py
  (equal batches give exactly its numbers),
- for equal batches the count and the ratio are the same step number, so
  nothing changes for them,
- for the unequal batches of the cases the two differ visibly (far more than
  the tolerance of the C++ comparison),
- SGD and Momentum do not depend on the step number at all.

Only the standard library is used, like in the base file.
"""

from __future__ import annotations

from typing import Iterable

import python_golden_model as pgm

# The C++ tests compare with a tolerance of 1e-5; the two step numbers must differ by much more.
VISIBLE = 1.0e-4


class SampleRatioOptimizer(pgm.Optimizer):
    """The optimizer of versions before 2.1.0: t = max(1, trained samples // samples of this batch)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.trained_samples = 0

    def apply(self, layers: list[dict], grads: list[dict | None], batch: int) -> None:
        self.trained_samples += batch
        self.steps = max(1, self.trained_samples // batch) - 1  # apply() of the base class adds 1
        super().apply(layers, grads, batch)


def train(spec: list[tuple], loss_kind: str, target_mode: str, opt_kind: str, lr: float, sizes: list[int], sample_count: int,
          optimizer_class: type = pgm.Optimizer) -> dict[str, Iterable[float] | float]:
    """training_case() of python_golden_model.py with one micro batch per entry of `sizes`.

    The samples are presented in order and start again at sample 0 after
    `sample_count` samples, as in a training over several epochs.
    """
    layers = pgm.make_net(spec)
    n_in = len(pgm.net_forward(layers, [0.0] * pgm.input_elements(spec))[1][0])
    n_out = len(pgm.net_forward(layers, [0.0] * n_in)[0])
    optimizer = optimizer_class(opt_kind, layers, lr)
    fused = loss_kind in pgm.FUSED_LOSSES
    losses: list[float] = []
    position = 0
    for size in sizes:
        grads = pgm.zero_grads(layers)
        for _ in range(size):
            sample = position % sample_count
            position += 1
            x = pgm.exact_inputs(n_in, sample)
            target = pgm.exact_targets(n_out, sample, target_mode)
            pred, inputs, caches = pgm.net_forward(layers, x)
            losses.append(pgm.loss_value(loss_kind, pred, target))
            g = pgm.loss_gradient(loss_kind, pred, target)
            for li in range(len(layers) - 1, -1, -1):
                g = pgm.layer_backward(layers[li], inputs[li], g, caches[li], grads[li], fused and li == len(layers) - 1)
        optimizer.apply(layers, grads, size)
    final_output, _, _ = pgm.net_forward(layers, pgm.exact_inputs(n_in, 0))
    return {"losses": losses, "final_trainable": pgm.net_trainable(layers), "final_output": final_output}


def max_difference(a: Iterable[float], b: Iterable[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b))


def steps_case(spec: list[tuple], opt_kind: str, lr: float, sizes: list[int], sample_count: int) -> dict[str, Iterable[float] | float]:
    result = train(spec, "ce", "one_hot", opt_kind, lr, sizes, sample_count)
    ratio = train(spec, "ce", "one_hot", opt_kind, lr, sizes, sample_count, SampleRatioOptimizer)
    difference = max_difference(result["final_trainable"], ratio["final_trainable"])
    if opt_kind == "adam":
        if difference < VISIBLE:
            raise SystemExit("golden_optimizer_steps: the case cannot tell the counted step from the sample ratio")
    elif difference != 0.0:
        raise SystemExit("golden_optimizer_steps: SGD and Momentum must not depend on the step number")
    result["batch_sizes"] = [float(size) for size in sizes]
    result["sample_count"] = float(sample_count)
    result["final_trainable_sample_ratio"] = ratio["final_trainable"]
    result["losses_sample_ratio"] = ratio["losses"]
    return result


def check_equal_batches() -> None:
    for spec in (pgm.DIST_MLP, pgm.DIST_CONV):
        for opt_kind, lr in (("sgd", 0.05), ("momentum", 0.05), ("adam", 0.01)):
            reference = pgm.training_case(spec, "ce", "one_hot", opt_kind, lr, 2, 8)
            if train(spec, "ce", "one_hot", opt_kind, lr, [2, 2, 2, 2], 8) != reference:
                raise SystemExit("golden_optimizer_steps: the loop differs from training_case() of python_golden_model.py")
            if train(spec, "ce", "one_hot", opt_kind, lr, [2, 2, 2, 2], 8, SampleRatioOptimizer) != reference:
                raise SystemExit("golden_optimizer_steps: equal batches must give the same step number either way")


check_equal_batches()


def case_adam_steps_mlp() -> dict[str, Iterable[float] | float]:
    # The reproduction: apply_updates(4), apply_updates(4), apply_updates(2).
    return steps_case(pgm.DIST_MLP, "adam", 0.01, [4, 4, 2], 10)


def case_adam_steps_conv_epochs() -> dict[str, Iterable[float] | float]:
    # Two epochs over eight samples with a batch size of three: the last batch of each epoch is shorter.
    return steps_case(pgm.DIST_CONV, "adam", 0.01, [3, 3, 2, 3, 3, 2], 8)


def case_adam_steps_growing() -> dict[str, Iterable[float] | float]:
    # Batches that grow: the ratio stays behind the count (1, 1, 2, 2 instead of 1, 2, 3, 4).
    return steps_case(pgm.DIST_MLP, "adam", 0.01, [1, 2, 3, 4], 10)


def case_momentum_steps_mlp() -> dict[str, Iterable[float] | float]:
    return steps_case(pgm.DIST_MLP, "momentum", 0.05, [4, 4, 2], 10)


def case_sgd_steps_mlp() -> dict[str, Iterable[float] | float]:
    return steps_case(pgm.DIST_MLP, "sgd", 0.05, [4, 4, 2], 10)


CASES = {
    "adam_steps_mlp": case_adam_steps_mlp,
    "adam_steps_conv_epochs": case_adam_steps_conv_epochs,
    "adam_steps_growing": case_adam_steps_growing,
    "momentum_steps_mlp": case_momentum_steps_mlp,
    "sgd_steps_mlp": case_sgd_steps_mlp,
}
