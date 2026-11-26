#!/usr/bin/env python3
"""Vision: a small convolutional network that tells three shapes apart, from PyTorch to Edgeist.

    python3 examples/own_model/vision.py                 # writes build/own_model/vision/

The pictures are made here (12 x 12 grey values, a bright bar that is horizontal, vertical or
diagonal), so nothing has to be downloaded. The network is trained on the PC. On the device the
camera is mounted turned by a quarter: every bar it sees lies the other way, and the network gets
most of them wrong, until the device has retrained its last layer with a few labelled pictures.
"""

import os

import numpy as np
import torch
from torch import nn

import common

CLASSES = ("horizontal", "vertical", "diagonal")


def pictures(rng: np.random.Generator, count: int, camera_turned: bool = False):
    """`count` pictures of shape (1, 12, 12) and the class of each."""
    labels = rng.integers(0, len(CLASSES), count)
    images = np.zeros((count, 1, 12, 12), dtype=np.float32)
    for image, label in zip(images[:, 0], labels):
        if label == 0:
            row = rng.integers(2, 9)
            image[row:row + 2, :] = 1.0
        elif label == 1:
            column = rng.integers(2, 9)
            image[:, column:column + 2] = 1.0
        else:
            shift = rng.integers(-3, 4)
            for row in range(12):
                image[row, max(0, row + shift):max(0, row + shift + 2)] = 1.0
        if camera_turned:
            image[:] = np.rot90(image)
    images += rng.normal(0.0, 0.1, images.shape).astype(np.float32)
    return images, labels


class SmallCnn(nn.Module):
    """Two convolutions, pooled to 16 numbers, and a classifier on them. Its output are logits:
    the device trains with LossKind::SoftmaxCrossEntropy, PyTorch with nn.CrossEntropyLoss."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.classifier = nn.Linear(16, len(CLASSES))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def main() -> None:
    args = common.arguments("vision")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    print("1. Train on the PC (camera upright)")
    images, labels = pictures(rng, 600)
    model = SmallCnn()
    common.train_on_the_pc(model, images, labels, nn.CrossEntropyLoss(), epochs=30, learning_rate=0.01, seed=args.seed)

    print("2. Save the PyTorch model")
    os.makedirs(args.out, exist_ok=True)
    torch.save(model, os.path.join(args.out, "model.pth"))

    print("3. Export it for Edgeist")
    exported = common.export(model, (1, 12, 12), args.out)

    print("4. Samples for the device (camera turned by a quarter)")
    retrain_images, retrain_labels = pictures(rng, 60, camera_turned=True)
    test_images, test_labels = pictures(rng, 45, camera_turned=True)
    test_outputs = common.outputs_on_the_pc(exported, test_images)
    print(f"  the PC's network on the turned pictures: {np.mean(test_outputs.argmax(1) == test_labels):.0%} right")
    common.write_samples(os.path.join(args.out, "samples.bin"),
                         train_inputs=retrain_images, train_targets=common.one_hot(retrain_labels, len(CLASSES)),
                         test_inputs=test_images, test_targets=common.one_hot(test_labels, len(CLASSES)), test_outputs=test_outputs,
                         task="classification", loss="softmax_cross_entropy",
                         mode="last_layer_training",  # the convolutions stay as they are: little RAM, and enough here
                         epochs=20, micro_batch=8, learning_rate=0.05)


if __name__ == "__main__":
    main()
