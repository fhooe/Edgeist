#!/usr/bin/env python3
"""Clustering: clusters found on the PC with k-means, and a model that assigns a point to its
cluster on the device.

    python3 examples/own_model/clustering.py             # writes build/own_model/clustering/

Edgeist runs and trains neural networks; it has no clustering algorithm. The clusters are found
on the PC (k-means, twenty lines of numpy below). What the device needs is the assignment, and
that is a network of one layer: the nearest centre c is the one with the largest
2 c.x - |c|^2, a Linear layer with the weights 2 c and the bias -|c|^2. A Softmax behind it turns
the three values into the share of each cluster.

On the device one cluster has moved (a machine that runs at another operating point). Its points
now fall into the wrong cluster, until the device has retrained the layer with some points whose
cluster is known.
"""

import os

import numpy as np
import torch
from torch import nn

import common

CENTRES = np.array([[-1.0, -1.0], [1.0, -1.0], [0.0, 1.2]])
MOVED = np.array([[-1.0, -1.0], [1.0, -1.0], [1.3, 0.3]])  # the third cluster, later
SPREAD = 0.25


def points(rng: np.random.Generator, count: int, centres: np.ndarray):
    """`count` points in the plane around the centres, and the centre each one belongs to."""
    which = rng.integers(0, len(centres), count)
    return (centres[which] + rng.normal(0.0, SPREAD, (count, 2))).astype(np.float32), which


def k_means(data: np.ndarray, clusters: int, rng: np.random.Generator, rounds: int = 50) -> np.ndarray:
    """The centres of `clusters` clusters (Lloyd's algorithm, the best of ten starts)."""
    best, best_cost = None, np.inf
    for _ in range(10):
        centres = data[rng.choice(len(data), clusters, replace=False)]
        for _ in range(rounds):
            nearest = ((data[:, None, :] - centres[None, :, :]) ** 2).sum(2).argmin(1)
            centres = np.array([data[nearest == k].mean(0) if np.any(nearest == k) else centres[k] for k in range(clusters)])
        cost = ((data[:, None, :] - centres[None, :, :]) ** 2).sum(2).min(1).sum()
        if cost < best_cost:
            best, best_cost = centres, cost
    return best


def main() -> None:
    args = common.arguments("clustering")
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    print("1. Find the clusters on the PC")
    data, came_from = points(rng, 600, CENTRES)
    centres = k_means(data, len(CENTRES), rng)
    # k-means numbers its clusters as it finds them: put them in the order of the generator, so
    # that "cluster 2" means the same before and after.
    centres = centres[[int(((centres - centre) ** 2).sum(1).argmin()) for centre in CENTRES]]
    nearest = ((data[:, None, :] - centres[None, :, :]) ** 2).sum(2).argmin(1)
    spread = float(np.mean((data - centres[nearest]) ** 2))  # variance of a coordinate inside a cluster
    print("  centres:", ", ".join(f"({x:.2f}, {y:.2f})" for x, y in centres), f"; {np.mean(nearest == came_from):.0%} of the points in the cluster they came from")

    print("2. The assignment as a model")
    model = nn.Sequential(nn.Linear(2, len(centres)), nn.Softmax(dim=1))
    with torch.no_grad():
        # Divided by twice the variance, the Softmax gives the probability of each cluster for
        # round clusters of this spread. The largest output is the nearest centre either way.
        model[0].weight.copy_(torch.from_numpy(2.0 * centres / (2.0 * spread)).float())
        model[0].bias.copy_(torch.from_numpy(-(centres ** 2).sum(1) / (2.0 * spread)).float())
    with torch.no_grad():
        same = (model(torch.from_numpy(data)).argmax(1).numpy() == nearest).mean()
    print(f"  the model assigns {same:.0%} of the points as k-means does")
    os.makedirs(args.out, exist_ok=True)
    torch.save(model, os.path.join(args.out, "model.pth"))

    print("3. Export it for Edgeist")
    exported = common.export(model, (2,), args.out)

    print("4. Samples for the device (the third cluster has moved)")
    retrain_points, retrain_clusters = points(rng, 120, MOVED)
    test_points, test_clusters = points(rng, 90, MOVED)
    test_outputs = common.outputs_on_the_pc(exported, test_points)
    print(f"  the PC's model on these points: {np.mean(test_outputs.argmax(1) == test_clusters):.0%} in the right cluster")
    common.write_samples(os.path.join(args.out, "samples.bin"),
                         train_inputs=retrain_points, train_targets=common.one_hot(retrain_clusters, len(centres)),
                         test_inputs=test_points, test_targets=common.one_hot(test_clusters, len(centres)), test_outputs=test_outputs,
                         task="classification", loss="cross_entropy",  # the model ends in Softmax: its outputs are probabilities
                         mode="full_training", epochs=30, micro_batch=8, learning_rate=0.2)


if __name__ == "__main__":
    main()
