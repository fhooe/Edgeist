"""The weight files of torchvision without PyTorch: nmcm_common.frontends.torch_pickle and .torchvision.

- Both formats of torch.save are read, with storage offsets and strides, from files that the tests
  write the way PyTorch writes them (stand-ins of the PyTorch names, only while writing).
- A file that names anything but a state_dict of tensors is refused, and what it names is not run.
- The MobileNet graphs use every tensor of torchvision's files with the shape it has there
  (torchvision_mobilenet_keys.json: the names and shapes of the two files), and refuse a file of
  another architecture; with random weights they export and run.
"""

from __future__ import annotations

import io
import json
import os
import pickle
import struct
import sys
import tempfile
import types
import unittest
import zipfile
from collections import OrderedDict

import support  # noqa: F401  (puts nmcm on sys.path)
import numpy as np
from nmcm_common.executor import run_graph
from nmcm_common.export import ExportOptions, export_graph
from nmcm_common.frontends.torch_pickle import LEGACY_MAGIC, UnsafeWeightFile, load_state_dict
from nmcm_common.frontends.torchvision import torchvision_graph
from nmcm_common.ir import GraphError
from nmcm_common.passes.quantize import fold_input_normalization

KEYS = json.load(open(os.path.join(os.path.dirname(__file__), "torchvision_mobilenet_keys.json"), encoding="utf-8"))["state_dicts"]


class _FakeTorch:
    """torch, torch._utils and torch.FloatStorage/LongStorage as names for the pickler, while writing."""

    def __enter__(self):
        self.saved = {name: sys.modules.get(name) for name in ("torch", "torch._utils")}
        torch = types.ModuleType("torch")
        utils = types.ModuleType("torch._utils")

        def _rebuild_tensor_v2(*args):  # pragma: no cover - never called, only named
            raise AssertionError

        _rebuild_tensor_v2.__module__ = "torch._utils"
        _rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"
        utils._rebuild_tensor_v2 = _rebuild_tensor_v2
        for name in ("FloatStorage", "LongStorage"):
            storage = type(name, (), {})
            storage.__module__ = "torch"
            setattr(torch, name, storage)
        torch._utils = utils
        sys.modules["torch"] = torch
        sys.modules["torch._utils"] = utils
        self.torch = torch
        return self

    def __exit__(self, *exc):
        for name, module in self.saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


class _Storage:
    def __init__(self, key: str, data: np.ndarray, storage_type) -> None:
        self.key, self.data, self.storage_type = key, data, storage_type


class _Tensor:
    """Pickles as torch.Tensor does: _rebuild_tensor_v2(storage, offset, size, stride, requires_grad, hooks)."""

    def __init__(self, storage: _Storage, offset: int, size: tuple, stride: tuple) -> None:
        self.storage, self.offset, self.size, self.stride = storage, offset, size, stride

    def __reduce_ex__(self, protocol):
        return (sys.modules["torch._utils"]._rebuild_tensor_v2, (self.storage, self.offset, self.size, self.stride, False, OrderedDict()))


class _Pickler(pickle.Pickler):
    def __init__(self, file, legacy: bool) -> None:
        super().__init__(file, protocol=2)
        self.legacy = legacy

    def persistent_id(self, obj):
        if isinstance(obj, _Storage):
            reference = ("storage", obj.storage_type, obj.key, "cpu", int(obj.data.size))
            return reference + (None,) if self.legacy else reference
        return None


def _example(fake: _FakeTorch):
    """A state_dict with a strided view and an offset into a shared storage, and an int64 counter."""
    shared = _Storage("0", np.arange(24, dtype="<f4"), fake.torch.FloatStorage)
    counter = _Storage("1", np.array([7], dtype="<i8"), fake.torch.LongStorage)
    state = OrderedDict()
    state["a.weight"] = _Tensor(shared, 0, (2, 3), (3, 1))
    state["a.transposed"] = _Tensor(shared, 0, (3, 2), (1, 3))
    state["b.bias"] = _Tensor(shared, 20, (4,), (1,))
    state["bn.num_batches_tracked"] = _Tensor(counter, 0, (), ())
    expected = {
        "a.weight": np.arange(6, dtype=np.float32).reshape(2, 3),
        "a.transposed": np.arange(6, dtype=np.float32).reshape(2, 3).T,
        "b.bias": np.arange(20, 24, dtype=np.float32),
        "bn.num_batches_tracked": np.array(7, dtype=np.int64),
    }
    return state, [shared, counter], expected


def _write_zip(path: str) -> dict:
    with _FakeTorch() as fake:
        state, storages, expected = _example(fake)
        buffer = io.BytesIO()
        _Pickler(buffer, legacy=False).dump(state)
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("archive/data.pkl", buffer.getvalue())
        archive.writestr("archive/byteorder", "little")
        for storage in storages:
            archive.writestr(f"archive/data/{storage.key}", storage.data.tobytes())
        archive.writestr("archive/version", "3\n")
    return expected


def _write_legacy(path: str) -> dict:
    with _FakeTorch() as fake:
        state, storages, expected = _example(fake)
        with open(path, "wb") as file:
            for value in (LEGACY_MAGIC, 1001, {"protocol_version": 1001, "little_endian": True, "type_sizes": {"short": 2, "int": 4, "long": 4}}):
                pickle.dump(value, file, protocol=2)
            _Pickler(file, legacy=True).dump(state)
            pickle.dump([storage.key for storage in storages], file, protocol=2)
            for storage in storages:
                file.write(struct.pack("<q", storage.data.size))
                file.write(storage.data.tobytes())
    return expected


def _random_state(arch: str, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    state = {}
    for name, shape, dtype in KEYS[arch]:
        if dtype == "int64":
            state[name] = np.array(1, dtype=np.int64)
        elif name.endswith("running_var"):
            state[name] = rng.uniform(0.5, 1.5, shape).astype(np.float32)
        else:
            fan_in = int(np.prod(shape[1:])) if len(shape) > 1 else 1
            state[name] = (rng.standard_normal(shape) / np.sqrt(fan_in)).astype(np.float32)
    return state


class TorchPickleTest(unittest.TestCase):
    def test_zip_format(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "weights.pth")
            expected = _write_zip(path)
            loaded = load_state_dict(path)
        self.assertEqual(list(loaded), list(expected))
        for name, value in expected.items():
            np.testing.assert_array_equal(loaded[name], value)
            self.assertEqual(loaded[name].dtype, value.dtype)

    def test_legacy_format(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "weights.pth")
            expected = _write_legacy(path)
            loaded = load_state_dict(path)
        self.assertEqual(list(loaded), list(expected))
        for name, value in expected.items():
            np.testing.assert_array_equal(loaded[name], value)

    def test_other_names_are_refused_and_not_run(self):
        with tempfile.TemporaryDirectory() as directory:
            marker = os.path.join(directory, "ran")
            # A pickle that would call os.system to create the marker file.
            payload = (b"\x80\x02cos\nsystem\nq\x00X" + struct.pack("<I", len("touch " + marker)) + ("touch " + marker).encode()
                       + b"q\x01\x85q\x02Rq\x03.")
            path = os.path.join(directory, "evil.pth")
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("archive/data.pkl", payload)
            with self.assertRaises(UnsafeWeightFile):
                load_state_dict(path)
            self.assertFalse(os.path.exists(marker))

    def test_not_a_weight_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "other.pth")
            with open(path, "wb") as file:
                pickle.dump({"a": 1}, file, protocol=2)
            with self.assertRaises(UnsafeWeightFile):
                load_state_dict(path)


class TorchvisionGraphTest(unittest.TestCase):
    def test_every_tensor_of_the_files_is_used(self):
        for arch, nodes in (("mobilenet_v2", 153), ("mobilenet_v3_small", 157)):
            with self.subTest(arch=arch):
                graph = torchvision_graph(arch, _random_state(arch), input_size=(64, 64))
                self.assertEqual(graph.output_shape, (1000,))
                self.assertEqual(len(graph.nodes), nodes)
                trainable = [node.name for node in graph.nodes if any(p.trainable for p in node.params.values())]
                self.assertEqual(trainable, ["classifier.1" if arch == "mobilenet_v2" else "classifier.3"])

    def test_another_architecture_is_refused(self):
        state = _random_state("mobilenet_v2")
        with self.assertRaises(GraphError):
            torchvision_graph("mobilenet_v3_small", state)
        missing = dict(state)
        del missing["features.5.conv.1.0.weight"]
        with self.assertRaises(GraphError):
            torchvision_graph("mobilenet_v2", missing)
        extra = dict(state)
        extra["features.99.weight"] = np.zeros(3, dtype=np.float32)
        with self.assertRaises(GraphError):
            torchvision_graph("mobilenet_v2", extra)
        reshaped = dict(state)
        reshaped["classifier.1.weight"] = np.zeros((10, 1280), dtype=np.float32)
        with self.assertRaises(GraphError):
            torchvision_graph("mobilenet_v2", reshaped)

    def test_own_classes(self):
        graph = torchvision_graph("mobilenet_v3_small", _random_state("mobilenet_v3_small"), input_size=(64, 64), classes=3)
        self.assertEqual(graph.output_shape, (3,))
        head = graph.nodes[-1]
        self.assertFalse(np.any(head.params["weight"].data))

    def test_export_and_run(self):
        # The camera model of make_models.py, small: random weights, 64 x 64 pixels, pixel input.
        graph = torchvision_graph("mobilenet_v3_small", _random_state("mobilenet_v3_small", 1), input_size=(64, 64))
        graph.softmax(graph.output_index)
        folded, _ = fold_input_normalization(graph, [123.675, 116.28, 103.53], [58.395, 57.12, 57.375], allow_border_mismatch=True)
        pixels = np.random.default_rng(2).integers(0, 256, (2, 3, 64, 64)).astype(np.float64)
        result = export_graph(folded, ExportOptions(fold_batchnorm=True, fuse_activations=True, frozen_placement="model"), calibration=pixels)
        probabilities = run_graph(result.graph, pixels, np.float32)
        self.assertEqual(probabilities.shape, (2, 1000))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, rtol=1e-4)
        self.assertGreater(len(result.images.model), len(result.images.trainable))


if __name__ == "__main__":
    unittest.main()
