#!/usr/bin/env python3
"""Showcase, step 1 of 2: train a network on the PC, freeze its backbone, export it for the boards.

    .venv/bin/python examples/showcase/prepare.py --digits <path to digits.csv.gz>
    .venv/bin/python examples/showcase/prepare.py --digits <...> --known 6 --out build/showcase

The data are the handwritten digits of scikit-learn (the UCI "Optical Recognition of Handwritten
Digits" set: 1,797 images of 8 x 8 pixels, 0 to 16), scaled to 28 x 28 pixels in [0, 1], the
record format of examples/mnist_training (784 little-endian float32 and a label byte), so that
every Edgeist program that reads MNIST records reads them. The file comes with scikit-learn
(sklearn/datasets/data/digits.csv.gz); --digits names it, else the script looks for an
installed scikit-learn.

The story of the showcase:

1. The PC trains the whole network (PyTorch, all layers) on the digits 0 to --known - 1 only.
   It recognizes those and nothing else: the other digits never occurred.
2. The network is exported with its backbone (the convolutions) frozen, stored in the model
   image (flash), and only its head (two Linear layers) trainable, in the trainable image (RAM).
3. run.py divides it over a cluster: this PC as coordinator, boards for the backbone, which
   only run forward passes, and one board with enough RAM for the head, which retrains it with a
   few examples of all ten digits, the new ones included (FrozenLayerTraining).

The network (28 x 28 input, 11 layers, 14,354 parameters with --hidden 16):

    conv1 Conv2d(1->8, 3x3, stride 2) ReLU  conv2 Conv2d(8->16) ReLU  conv3 Conv2d(16->32) ReLU
    flatten (512)                                                     frozen backbone: layers 0-6
    fc1 Linear(512->16) ReLU  fc2 Linear(16->10)  softmax            trainable head: layers 7-10

The head is small on purpose: the default application of a board keeps the whole trainable
image in each of its two checkpoint slots, and those hold 64 KiB on the NUCLEO-H563ZI, the
FRDM-MCXN947 and the NUCLEO-N657X0-Q (--hidden 16: 33,512 bytes; 32 would be 66,984).

Files in --out (default build/showcase):

    model.hex, model_trainable.hex   the network for Edgeist (backbone frozen, head trainable)
    pc_train.bin                     what the PC trained on (digits below --known)
    device_train.bin                 what the cluster retrains the head with (--per-class of every digit)
    test.bin                         held-out test set, all ten digits
    showcase.json                    layers, the frozen prefix, accuracies, the files (read by run.py
                                     and by boards/common/tools/edgeist_dashboard.py)

Needs PyTorch (the .venv of this repository has it) and numpy; the export uses nmcm_common of
this repository.
"""
from __future__ import annotations

import argparse
import glob
import gzip
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "nmcm", "common"))

from nmcm_common.ir.graph import Graph  # noqa: E402
from nmcm_common.ir.ops import MODEL_INPUT  # noqa: E402
from nmcm_common.nmcf.writer import WriterOptions, write_model  # noqa: E402

CLASSES = 10
SIDE = 28
#: The layers of the exported network, in order; the head starts at FROZEN_PREFIX.
LAYERS = ["conv1", "relu1", "conv2", "relu2", "conv3", "relu3", "flatten", "fc1", "relu4", "fc2", "softmax"]
FROZEN_PREFIX = LAYERS.index("fc1")


def find_digits(path: str | None) -> str:
    """digits.csv.gz: --digits, else the copy of an installed scikit-learn."""
    if path:
        return path
    spec = importlib.util.find_spec("sklearn")
    if spec and spec.origin:
        candidate = os.path.join(os.path.dirname(spec.origin), "datasets", "data", "digits.csv.gz")
        if os.path.exists(candidate):
            return candidate
    for candidate in glob.glob(os.path.join(sys.prefix, "lib", "python3*", "site-packages", "sklearn", "datasets", "data", "digits.csv.gz")):
        return candidate
    raise SystemExit("digits.csv.gz not found: pass --digits <path> (it comes with scikit-learn: sklearn/datasets/data/digits.csv.gz)")


def load_digits(path: str):
    """The 1,797 digits as float32 images of 1 x 28 x 28 in [0, 1] and their labels."""
    import torch
    import torch.nn.functional as F

    with gzip.open(path, "rt") as handle:
        rows = np.loadtxt(handle, delimiter=",", dtype=np.float32)
    if rows.ndim != 2 or rows.shape[1] != 65:
        raise SystemExit(f"{path}: expected rows of 64 pixels and a label")
    small = torch.from_numpy(rows[:, :64].reshape(-1, 1, 8, 8) / 16.0)
    images = F.interpolate(small, size=(SIDE, SIDE), mode="bilinear", align_corners=False).clamp(0.0, 1.0)
    return images.numpy().astype(np.float32), rows[:, 64].astype(np.int64)


def write_records(path: str, images: np.ndarray, labels: np.ndarray) -> None:
    """784 little-endian float32 and one label byte per record (examples/mnist_training)."""
    with open(path, "wb") as handle:
        for image, label in zip(images, labels):
            handle.write(image.reshape(-1).astype("<f4").tobytes())
            handle.write(bytes([int(label)]))


def split(images: np.ndarray, labels: np.ndarray, known: int, per_class: int, test_count: int, seed: int):
    order = np.random.default_rng(seed).permutation(len(labels))
    images, labels = images[order], labels[order]
    test = (images[:test_count], labels[:test_count])
    rest_images, rest_labels = images[test_count:], labels[test_count:]
    pc = rest_labels < known
    device_index = np.concatenate([np.nonzero(rest_labels == digit)[0][:per_class] for digit in range(CLASSES)])
    device_index = device_index[np.random.default_rng(seed + 1).permutation(len(device_index))]
    return (rest_images[pc], rest_labels[pc]), (rest_images[device_index], rest_labels[device_index]), test


def make_network(hidden: int):
    import torch.nn as nn

    class Network(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(1, 8, 3, stride=2, padding=1)
            self.conv2 = nn.Conv2d(8, 16, 3, stride=2, padding=1)
            self.conv3 = nn.Conv2d(16, 32, 3, stride=2, padding=1)
            self.fc1 = nn.Linear(512, hidden)
            self.fc2 = nn.Linear(hidden, CLASSES)

        def forward(self, x):
            import torch
            import torch.nn.functional as F

            x = F.relu(self.conv3(F.relu(self.conv2(F.relu(self.conv1(x))))))
            return self.fc2(F.relu(self.fc1(torch.flatten(x, 1))))

    return Network()


def train_on_pc(network, images: np.ndarray, labels: np.ndarray, epochs: int, seed: int) -> list[float]:
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    x, y = torch.from_numpy(images), torch.from_numpy(labels)
    optimizer = torch.optim.Adam(network.parameters(), lr=3e-3)
    losses = []
    for _ in range(epochs):
        order = torch.randperm(len(y))
        total = 0.0
        for start in range(0, len(order), 32):
            batch = order[start : start + 32]
            optimizer.zero_grad()
            loss = F.cross_entropy(network(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        losses.append(total / len(y))
    return losses


def accuracy(network, images: np.ndarray, labels: np.ndarray, known: int) -> dict[str, float]:
    import torch

    with torch.no_grad():
        predicted = network(torch.from_numpy(images)).argmax(1).numpy()
    right = predicted == labels
    return {"all": float(right.mean()), "known": float(right[labels < known].mean()), "new": float(right[labels >= known].mean())}


def to_graph(network) -> Graph:
    """The trained network as an Edgeist graph: the backbone frozen, the head trainable."""
    weights = {name: value.detach().numpy().astype(np.float32) for name, value in network.state_dict().items()}
    graph = Graph((1, SIDE, SIDE))
    x = MODEL_INPUT
    for number in (1, 2, 3):
        x = graph.conv2d(x, weights[f"conv{number}.weight"], weights[f"conv{number}.bias"], stride=2, padding=1, trainable=False, name=f"conv{number}")
        x = graph.activation("ReLU", x, name=f"relu{number}")
    x = graph.flatten(x, name="flatten")
    x = graph.linear(x, weights["fc1.weight"], weights["fc1.bias"], trainable=True, name="fc1")
    x = graph.activation("ReLU", x, name="relu4")
    x = graph.linear(x, weights["fc2.weight"], weights["fc2.bias"], trainable=True, name="fc2")
    graph.softmax(x, name="softmax")
    return graph


def check_on_edgeist(out: str, host_build: str, expected: float) -> float | None:
    """The accuracy of the exported model on the test set, computed by the Edgeist runtime on this PC."""
    program = os.path.join(ROOT, host_build, "examples", "distributed_host", "edgeist-distributed-host")
    if not os.path.exists(program):
        print(f"note: {program} is missing, the export is not checked with the runtime")
        return None
    peers = os.path.join(out, "single_peer.txt")
    with open(peers, "w", encoding="utf-8") as handle:
        handle.write("0 127.0.0.1:47199\n")
    result = subprocess.run([program, "--node", "0", "--peers", peers, "--model", os.path.join(out, "model.hex"), "--trainable",
                             os.path.join(out, "model_trainable.hex"), "--test-images", os.path.join(out, "test.bin"), "--inference-only"],
                            capture_output=True, text=True, timeout=600)
    os.remove(peers)
    for line in result.stdout.splitlines():
        if "ccuracy" in line and "%" in line:
            value = float(line.split("%")[0].split()[-1]) / 100.0
            print(f"Edgeist on this PC: {line.strip()} (PyTorch: {100 * expected:.1f}%)")
            return value
    print(f"note: the runtime check printed no accuracy (exit {result.returncode}):\n{result.stdout[-800:]}{result.stderr[-400:]}")
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--digits", help="digits.csv.gz of scikit-learn (default: the one of an installed scikit-learn)")
    parser.add_argument("--out", default=os.path.join(ROOT, "build", "showcase"))
    parser.add_argument("--known", type=int, default=6, help="the PC trains on the digits 0 to known-1 (default 6)")
    parser.add_argument("--per-class", type=int, default=20, help="examples of every digit for the retraining on the cluster (default 20)")
    parser.add_argument("--test", type=int, default=400, help="held-out test images (default 400)")
    parser.add_argument("--epochs", type=int, default=40, help="epochs of the training on the PC (default 40)")
    parser.add_argument("--hidden", type=int, default=16, help="width of the head's hidden layer (default 16; see above)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--host-build", default=os.path.join("build", "host-release"), help="build with edgeist-distributed-host, for the check")
    args = parser.parse_args()
    if not 1 <= args.known < CLASSES:
        parser.error("--known: between 1 and 9")
    try:
        import torch  # noqa: F401
    except ImportError:
        parser.error("needs PyTorch: run it with the Python of the repository's .venv")

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    images, labels = load_digits(find_digits(args.digits))
    (pc_x, pc_y), (device_x, device_y), (test_x, test_y) = split(images, labels, args.known, args.per_class, args.test, args.seed)
    for name, (x, y) in (("pc_train.bin", (pc_x, pc_y)), ("device_train.bin", (device_x, device_y)), ("test.bin", (test_x, test_y))):
        write_records(os.path.join(out, name), x, y)
    print(f"data: {len(pc_y)} training images of the digits 0-{args.known - 1} for the PC, {len(device_y)} of all digits for the "
          f"cluster, {len(test_y)} for the test")

    network = make_network(args.hidden)
    losses = train_on_pc(network, pc_x, pc_y, args.epochs, args.seed)
    pc_accuracy = accuracy(network, test_x, test_y, args.known)
    print(f"PC training: {args.epochs} epochs, loss {losses[0]:.3f} -> {losses[-1]:.3f}; test accuracy {100 * pc_accuracy['all']:.1f}% "
          f"(digits 0-{args.known - 1}: {100 * pc_accuracy['known']:.1f}%, digits {args.known}-9: {100 * pc_accuracy['new']:.1f}%)")

    graph = to_graph(network)
    images_out = write_model(graph, WriterOptions(frozen_placement="model"))
    for note in images_out.notes:
        print(f"note: {note}")
    for name, data in (("model.hex", images_out.model), ("model_trainable.hex", images_out.trainable)):
        with open(os.path.join(out, name), "wb") as handle:
            handle.write(data)
    print(f"export: model image {len(images_out.model)} bytes (backbone frozen in it), trainable image {len(images_out.trainable)} bytes (the head)")
    edgeist_accuracy = check_on_edgeist(out, args.host_build, pc_accuracy["all"])

    parameters = {name: int(value.numel()) for name, value in network.state_dict().items()}
    layers = []
    for index, name in enumerate(LAYERS):
        count = parameters.get(f"{name}.weight", 0) + parameters.get(f"{name}.bias", 0)
        layers.append({"index": index, "name": name, "parameters": count, "trainable": index >= FROZEN_PREFIX and count > 0,
                       "part": "head" if index >= FROZEN_PREFIX else "backbone"})
    description = {
        "format": "edgeist-showcase",
        "version": 1,
        "title": "Handwritten digits: the PC learns 0-%d, the cluster learns the rest" % (args.known - 1),
        "known_digits": args.known,
        "hidden": args.hidden,
        "frozen_prefix": FROZEN_PREFIX,
        "layers": layers,
        "parameters": sum(parameters.values()),
        "files": {name: name for name in ("model.hex", "model_trainable.hex", "pc_train.bin", "device_train.bin", "test.bin")},
        "data": {"pc_train": len(pc_y), "device_train": len(device_y), "test": len(test_y), "per_class": args.per_class},
        "pc_training": {"epochs": args.epochs, "loss_first": losses[0], "loss_last": losses[-1], "losses": losses,
                        "test_accuracy": pc_accuracy, "edgeist_test_accuracy": edgeist_accuracy},
    }
    with open(os.path.join(out, "showcase.json"), "w", encoding="utf-8") as handle:
        json.dump(description, handle, indent=2)
    print(f"files in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
