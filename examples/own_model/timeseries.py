#!/usr/bin/env python3
"""Time series: a GRU that tells three movements apart by a second of accelerometer values.

    python3 examples/own_model/timeseries.py             # writes build/own_model/timeseries/

A window is 24 samples of three axes (25 per second): the board lies still, it swings slowly, or
it is shaken. The windows are made here. The network is trained on the PC with the sensor lying
flat (gravity on z, the movement on x). In the device the sensor sits on its side: gravity is on x
and the movement on z. The network confuses the movements until the device has retrained it, all
layers, through the 24 steps of the sequence.
"""

import os

import numpy as np
import torch
from torch import nn

import common

CLASSES = ("still", "swing", "shake")
STEPS, AXES, RATE = 24, 3, 25.0


def windows(rng: np.random.Generator, count: int, on_its_side: bool = False):
    """`count` windows of shape (24, 3) and the class of each."""
    labels = rng.integers(0, len(CLASSES), count)
    time = np.arange(STEPS) / RATE
    data = rng.normal(0.0, 0.08, (count, STEPS, AXES)).astype(np.float32)
    for window, label in zip(data, labels):
        movement = np.zeros(STEPS)
        if label == 1:
            movement = rng.uniform(0.8, 1.2) * np.sin(2 * np.pi * 1.0 * time + rng.uniform(0, 2 * np.pi))
        elif label == 2:
            movement = rng.uniform(0.5, 0.8) * np.sin(2 * np.pi * 6.0 * time + rng.uniform(0, 2 * np.pi))
        moving_axis, gravity_axis = (2, 0) if on_its_side else (0, 2)
        window[:, moving_axis] += movement
        window[:, gravity_axis] += 1.0
    return data, labels


class GruClassifier(nn.Module):
    """A GRU over the 24 steps and a classifier on its last state. Its output are logits."""

    def __init__(self) -> None:
        super().__init__()
        self.gru = nn.GRU(input_size=AXES, hidden_size=12, batch_first=True)
        self.classifier = nn.Linear(12, len(CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        states, _ = self.gru(x)
        return self.classifier(states[:, -1, :])  # the state after the last step


def main() -> None:
    args = common.arguments("timeseries")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    print("1. Train on the PC (sensor lying flat)")
    data, labels = windows(rng, 600)
    model = GruClassifier()
    common.train_on_the_pc(model, data, labels, nn.CrossEntropyLoss(), epochs=40, learning_rate=0.01, seed=args.seed)

    print("2. Save the PyTorch model")
    os.makedirs(args.out, exist_ok=True)
    torch.save(model, os.path.join(args.out, "model.pth"))

    print("3. Export it for Edgeist")
    # nn.GRU and the indexing in forward() need the fx front end; a sequence has the shape (steps, values).
    exported = common.export(model, (STEPS, AXES), args.out, frontend="fx")

    print("4. Samples for the device (sensor on its side)")
    retrain_data, retrain_labels = windows(rng, 96, on_its_side=True)
    test_data, test_labels = windows(rng, 60, on_its_side=True)
    test_outputs = common.outputs_on_the_pc(exported, test_data)
    print(f"  the PC's network on these windows: {np.mean(test_outputs.argmax(1) == test_labels):.0%} right")
    common.write_samples(os.path.join(args.out, "samples.bin"),
                         train_inputs=retrain_data, train_targets=common.one_hot(retrain_labels, len(CLASSES)),
                         test_inputs=test_data, test_targets=common.one_hot(test_labels, len(CLASSES)), test_outputs=test_outputs,
                         task="classification", loss="softmax_cross_entropy",
                         mode="full_training", optimizer="adam",
                         bptt_window=STEPS,  # the backward pass goes through all 24 steps
                         gradient_clip_norm=1.0, epochs=30, micro_batch=8, learning_rate=0.01)


if __name__ == "__main__":
    main()
