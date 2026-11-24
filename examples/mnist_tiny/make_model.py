#!/usr/bin/env python3
"""Writes the small MNIST model of this directory: model.hex and model_trainable.hex.

    python3 examples/mnist_tiny/make_model.py [--out <directory>]
    python3 examples/mnist_tiny/make_model.py --hidden 16 --seed 1 --out <directory>
    python3 examples/mnist_tiny/make_model.py --conv --seed 1 --out <directory>

    input 1 x 28 x 28 ──► AdaptiveAvgPool2d(7 x 7) ──► Flatten (49) ──► Linear(49 -> 10) ──► Softmax

With --hidden N the classifier gets a hidden layer: ... Flatten (49) ──► Linear(49 -> N) ──► ReLU ──►
Linear(N -> 10) ──► Softmax, with random parameters drawn as PyTorch draws them for a new
nn.Linear (uniform in +-1/sqrt(inputs), --seed). That is a model to split over a cluster: six
layers, of which a board with little RAM can compute the second half.

With --conv it is a small convolutional network instead, for measuring Conv2d on a board (the
forward pass of Conv2d is shared out to the cores of a board with two, edgeist/runtime/parallel.hpp):

    input 1 x 28 x 28 ──► Conv2d(1 -> 8, 3 x 3, stride 2, padding 1) ──► ReLU ──► Conv2d(8 -> 16,
    3 x 3, stride 2, padding 1) ──► ReLU ──► AdaptiveAvgPool2d(1 x 1) ──► Flatten (16) ──►
    Linear(16 -> 10) ──► Softmax

1 418 parameters (5 672 bytes), drawn as PyTorch draws them for new layers (--seed); a forward
pass is 70 560 multiply-adds in the two convolutions and 160 in the classifier.

The average over 4 x 4 pixels makes 49 inputs of the 784 of an MNIST image, so the classifier has
500 parameters (2 000 bytes) instead of the 7 850 (31 400 bytes) of examples/mnist_training: a
model for boards with little RAM (the ESP8266 of the Heltec WiFi Kit 8), where the trainable
parameters, their gradients and the activations of a training step must fit next to the WLAN
stack. It takes the same samples (784 float32 pixels and a label, the record format of
examples/mnist_training), so the default application of the boards runs it unchanged. The
parameters start at zero, as in examples/mnist_training: the first loss is ln 10 = 2.3026.

Needs numpy and the nmcm_common package of this repository (nmcm/common).
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "nmcm", "common"))

from nmcm_common.ir.graph import Graph  # noqa: E402
from nmcm_common.ir.ops import MODEL_INPUT  # noqa: E402
from nmcm_common.nmcf.writer import write_model  # noqa: E402

CLASSES = 10
POOLED = 7


def uniform(rng: np.random.Generator, shape: tuple[int, ...], fan_in: int) -> np.ndarray:
    bound = 1.0 / np.sqrt(fan_in)
    return rng.uniform(-bound, bound, size=shape).astype(np.float32)


CONV_CHANNELS = (8, 16)


def build_conv(seed: int = 1) -> Graph:
    rng = np.random.default_rng(seed)
    graph = Graph((1, 28, 28))
    x = MODEL_INPUT
    channels = 1
    for number, out_channels in enumerate(CONV_CHANNELS, start=1):
        fan_in = channels * 3 * 3
        weights = uniform(rng, (out_channels, channels, 3, 3), fan_in)
        x = graph.conv2d(x, weights, uniform(rng, (out_channels,), fan_in), stride=2, padding=1, name=f"conv{number}")
        x = graph.activation("ReLU", x, name=f"relu{number}")
        channels = out_channels
    pooled = graph.adaptive_avg_pool2d(x, (1, 1), name="pool")
    features = graph.flatten(pooled, name="flatten")
    logits = graph.linear(
        features, uniform(rng, (CLASSES, channels), channels), uniform(rng, (CLASSES,), channels), name="classifier"
    )
    graph.softmax(logits, name="softmax")
    return graph


def build(hidden: int = 0, seed: int = 1) -> Graph:
    graph = Graph((1, 28, 28))
    pooled = graph.adaptive_avg_pool2d(MODEL_INPUT, (POOLED, POOLED), name="pool")
    features = graph.flatten(pooled, name="flatten")
    inputs = POOLED * POOLED
    if hidden > 0:
        rng = np.random.default_rng(seed)
        hidden_out = graph.linear(
            features, uniform(rng, (hidden, inputs), inputs), uniform(rng, (hidden,), inputs), name="hidden"
        )
        features = graph.activation("ReLU", hidden_out, name="relu")
        weights, bias = uniform(rng, (CLASSES, hidden), hidden), uniform(rng, (CLASSES,), hidden)
    else:
        weights, bias = np.zeros((CLASSES, inputs), dtype=np.float32), np.zeros(CLASSES, dtype=np.float32)
    logits = graph.linear(features, weights, bias, name="classifier")
    graph.softmax(logits, name="softmax")
    return graph


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=HERE, help="directory for model.hex and model_trainable.hex (default: this one)")
    parser.add_argument("--hidden", type=int, default=0, help="size of a hidden layer (default: none)")
    parser.add_argument("--seed", type=int, default=1, help="random parameters of a model with --hidden or --conv")
    parser.add_argument("--conv", action="store_true", help="the small convolutional network instead (see above)")
    args = parser.parse_args()
    if args.conv and args.hidden > 0:
        parser.error("--conv and --hidden are two different models")
    images = write_model(build_conv(args.seed) if args.conv else build(args.hidden, args.seed))
    for note in images.notes:
        print(f"note: {note}")
    os.makedirs(args.out, exist_ok=True)
    for name, data in (("model.hex", images.model), ("model_trainable.hex", images.trainable)):
        path = os.path.join(args.out, name)
        with open(path, "wb") as handle:
            handle.write(data)
        print(f"{path}: {len(data)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
