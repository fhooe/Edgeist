"""What the four example scripts of this directory share: the export of a PyTorch model into the two
files Edgeist loads, and the file of samples that the device program of this example runs on.

Nothing here is needed to use Edgeist: export() is the six calls of the exporter one after the
other, and write_samples() writes a file format that belongs to this example only. Read them once,
then use them or write your own.
"""

from __future__ import annotations

import argparse
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "nmcm", "common"))  # the exporter, without installing it

from nmcm_common.executor import run_graph  # noqa: E402
from nmcm_common.export import ExportOptions, export_graph, write_outputs  # noqa: E402

# The values of edgeist::LossKind, edgeist::RuntimeMode and edgeist::OptimizerKind
# (runtime/include/edgeist/runtime/training_config.hpp).
LOSS = {"cross_entropy": 0, "softmax_cross_entropy": 1, "mean_squared_error": 2, "sigmoid_binary_cross_entropy": 3}
MODE = {"inference_only": 0, "full_training": 1, "last_layer_training": 2, "frozen_layer_training": 3}
OPTIMIZER = {"sgd": 0, "momentum": 1, "adam": 2}
TASK = {"classification": 0, "regression": 1}


def arguments(name: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=sys.modules["__main__"].__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=os.path.join(ROOT, "build", "own_model", name), help="directory for the files (default: build/own_model/%s)" % name)
    parser.add_argument("--seed", type=int, default=1, help="seed of the data and of the start weights (default 1)")
    return parser.parse_args()


def export(model, input_shape: tuple, out_dir: str, frontend: str = "hooks"):
    """A PyTorch model as the files of Edgeist: model.hex (the structure) and model_trainable.hex
    (weights and biases), with model.json and three C++ headers that describe what was written.

    `input_shape` is the shape of one sample without the batch dimension: (C, H, W) for an image,
    (T, I) for a sequence of T steps with I values each, (N,) for a vector. `frontend`: "hooks" for
    a model that is a chain of layers, "fx" for a model whose forward() does more (nn.GRU, nn.LSTM,
    skip connections, calls of functions).
    """
    from nmcm_common.frontends.torch_verify import verify_against_torch

    if frontend == "fx":
        from nmcm_common.frontends.torch_fx import trace_fx as trace
    else:
        from nmcm_common.frontends.torch_hooks import trace_hooks as trace

    model.eval()
    graph = trace(model, input_shape)  # 1. the model as a graph of layers, read from PyTorch
    print("  " + verify_against_torch(model, graph).line())  # 2. the graph computes what PyTorch computes
    result = export_graph(graph, ExportOptions())  # 3. the passes, each checked with the reference executor
    os.makedirs(out_dir, exist_ok=True)
    written = write_outputs(result, out_dir, header_out_dir=out_dir)  # 4. the files
    print(result.graph.summary())
    for path in written:
        print(f"  wrote {os.path.relpath(path)} ({os.path.getsize(path)} bytes)")
    return result


def outputs_on_the_pc(result, inputs: np.ndarray) -> np.ndarray:
    """What the exported model computes for `inputs` (one sample per row), by the exporter's
    reference executor: the numbers the device has to reproduce."""
    return np.asarray(run_graph(result.graph, inputs.astype(np.float32), np.float32), dtype=np.float32).reshape(len(inputs), -1)


def one_hot(labels: np.ndarray, classes: int) -> np.ndarray:
    target = np.zeros((len(labels), classes), dtype=np.float32)
    target[np.arange(len(labels)), labels] = 1.0
    return target


def write_samples(path: str, *, train_inputs, train_targets, test_inputs, test_targets, test_outputs, task: str, loss: str,
                  mode: str = "full_training", optimizer: str = "sgd", epochs: int = 10, micro_batch: int = 8,
                  learning_rate: float = 0.05, bptt_window: int = 0, gradient_clip_norm: float = 0.0) -> None:
    """The samples and the recipe of the retraining for device/run_model.cpp, little-endian:

        char[8]  "EDGSAMP1"
        uint32   inputs, outputs            elements of one model input and of one model output
        uint32   train_count, test_count
        uint32   task, loss, mode, optimizer
        uint32   epochs, micro_batch, bptt_window
        float32  learning_rate, gradient_clip_norm
        uint32   reserved                   (the header is 64 bytes)
        train_count records:  inputs float32, outputs float32 (the target)
        test_count records:   inputs float32, outputs float32 (the target), outputs float32 (the output on the PC)
    """
    train_inputs = np.asarray(train_inputs, dtype="<f4").reshape(len(train_inputs), -1)
    train_targets = np.asarray(train_targets, dtype="<f4").reshape(len(train_targets), -1)
    test_inputs = np.asarray(test_inputs, dtype="<f4").reshape(len(test_inputs), -1)
    test_targets = np.asarray(test_targets, dtype="<f4").reshape(len(test_targets), -1)
    test_outputs = np.asarray(test_outputs, dtype="<f4").reshape(len(test_outputs), -1)
    inputs, outputs = train_inputs.shape[1], train_targets.shape[1]
    assert test_inputs.shape[1] == inputs and test_targets.shape[1] == outputs and test_outputs.shape == test_targets.shape
    header = struct.pack("<8s11I2fI", b"EDGSAMP1", inputs, outputs, len(train_inputs), len(test_inputs), TASK[task], LOSS[loss], MODE[mode],
                         OPTIMIZER[optimizer], epochs, micro_batch, bptt_window, learning_rate, gradient_clip_norm, 0)
    assert len(header) == 64
    with open(path, "wb") as out:
        out.write(header)
        out.write(np.hstack([train_inputs, train_targets]).tobytes())
        out.write(np.hstack([test_inputs, test_targets, test_outputs]).tobytes())
    print(f"  wrote {os.path.relpath(path)} ({os.path.getsize(path)} bytes: {len(train_inputs)} samples to retrain with, {len(test_inputs)} to test with)")


def train_on_the_pc(model, inputs: np.ndarray, targets, loss_function, epochs: int, learning_rate: float = 0.01, seed: int = 1) -> None:
    """A plain PyTorch training loop (Adam, batches of 32). `targets`: class indices or float targets."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    x = torch.from_numpy(np.asarray(inputs, dtype=np.float32))
    y = torch.from_numpy(np.asarray(targets))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.train()
    for epoch in range(epochs):
        order = torch.randperm(len(x), generator=generator)
        total = 0.0
        for start in range(0, len(x), 32):
            batch = order[start:start + 32]
            optimizer.zero_grad()
            loss = loss_function(model(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        if epoch == 0 or epoch + 1 == epochs:
            print(f"  epoch {epoch + 1:3d}: loss {total / len(x):.4f}")
    model.eval()
