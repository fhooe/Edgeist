#!/usr/bin/env python3
"""Regression: a small network that computes one quantity from four sensor readings.

    python3 examples/own_model/regression.py             # writes build/own_model/regression/

The quantity is a smooth function of four values between -1 and 1 (made up here: think of a flow
computed from two pressures, a temperature and the position of a valve). The network is trained on
the PC with readings as they should be. The sensors of the device have aged: the first one has lost
a third of its gain and gained an offset. The device corrects that itself, by retraining with a
few readings whose true value is known.
"""

import os

import numpy as np
import torch
from torch import nn

import common


def quantity(values: np.ndarray) -> np.ndarray:
    """What is to be computed, from the true values (one row per sample)."""
    return (0.8 * values[:, 0] - 0.5 * values[:, 1] * values[:, 2] + 0.3 * np.sin(3.0 * values[:, 3]))[:, None].astype(np.float32)


def readings(rng: np.random.Generator, count: int, aged: bool = False):
    """`count` samples: what the four sensors read, and the quantity that belongs to it."""
    true_values = rng.uniform(-1.0, 1.0, (count, 4))
    read = true_values.copy()
    if aged:
        read[:, 0] = 0.67 * true_values[:, 0] + 0.2  # the first sensor: less gain, an offset
    read += rng.normal(0.0, 0.01, read.shape)
    return read.astype(np.float32), quantity(true_values)


def main() -> None:
    args = common.arguments("regression")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    print("1. Train on the PC (sensors as they should be)")
    inputs, targets = readings(rng, 1000)
    # A model that is a chain of standard layers needs no class of its own. Its output is the
    # quantity itself, no activation behind it: the loss is the mean squared error.
    model = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 1))
    common.train_on_the_pc(model, inputs, targets, nn.MSELoss(), epochs=150, learning_rate=0.01, seed=args.seed)

    print("2. Save the PyTorch model")
    os.makedirs(args.out, exist_ok=True)
    torch.save(model, os.path.join(args.out, "model.pth"))

    print("3. Export it for Edgeist")
    exported = common.export(model, (4,), args.out)

    print("4. Samples for the device (aged sensors)")
    retrain_inputs, retrain_targets = readings(rng, 160, aged=True)
    test_inputs, test_targets = readings(rng, 80, aged=True)
    test_outputs = common.outputs_on_the_pc(exported, test_inputs)
    print(f"  the PC's network on these readings: mean absolute error {np.mean(np.abs(test_outputs - test_targets)):.4f}")
    common.write_samples(os.path.join(args.out, "samples.bin"),
                         train_inputs=retrain_inputs, train_targets=retrain_targets,
                         test_inputs=test_inputs, test_targets=test_targets, test_outputs=test_outputs,
                         task="regression", loss="mean_squared_error",
                         mode="full_training", epochs=60, micro_batch=8, learning_rate=0.05)


if __name__ == "__main__":
    main()
