"""Reads the tensors of a PyTorch weight file (``torch.save`` of a ``state_dict``) without PyTorch.

Both formats of ``torch.save`` are read:

- the zip archive of PyTorch 1.6 and later (``archive/data.pkl`` and one file per storage in
  ``archive/data/``), e.g. the MobileNetV3 weights of torchvision;
- the earlier format, a sequence of pickles followed by the storages (magic number, protocol,
  system info, the object, the keys of the storages, then for each storage its element count as a
  64-bit integer and its bytes), e.g. the MobileNetV2 weights of torchvision.

A weight file is a pickle, and a pickle can call any function it names. This reader does not run
what the file says: its unpickler knows only the names a ``state_dict`` of tensors uses
(``collections.OrderedDict``, ``torch._utils._rebuild_tensor_v2`` and the storage types) and stands
in for each with a function of its own; any other name stops the reading with
:class:`UnsafeWeightFile`. That is what ``torch.load(..., weights_only=True)`` allows as well.

Needs numpy only.
"""

from __future__ import annotations

import io
import pickle
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

#: First pickle of the earlier format (``torch.serialization.MAGIC_NUMBER``).
LEGACY_MAGIC = 0x1950A86A20F9469CFC6C
#: Second pickle of the earlier format.
LEGACY_PROTOCOL = 1001

#: The storage types a state_dict uses and the numpy type of their elements (little endian).
STORAGE_DTYPES = {
    "DoubleStorage": np.dtype("<f8"),
    "FloatStorage": np.dtype("<f4"),
    "HalfStorage": np.dtype("<f2"),
    "BFloat16Storage": np.dtype("<u2"),  # kept as raw 16-bit words; converted below
    "LongStorage": np.dtype("<i8"),
    "IntStorage": np.dtype("<i4"),
    "ShortStorage": np.dtype("<i2"),
    "CharStorage": np.dtype("i1"),
    "ByteStorage": np.dtype("u1"),
    "BoolStorage": np.dtype("?"),
}


class UnsafeWeightFile(pickle.UnpicklingError):
    """The file names something other than tensors and dictionaries of them."""


@dataclass(frozen=True)
class _StorageType:
    name: str

    @property
    def dtype(self) -> np.dtype:
        return STORAGE_DTYPES[self.name]


@dataclass
class _Storage:
    """A storage the object pickle refers to; its data come from the archive or after the pickle."""

    key: str
    storage_type: _StorageType
    numel: int
    data: np.ndarray | None = None


@dataclass
class _Tensor:
    """What ``_rebuild_tensor_v2`` makes: a view on a storage, made into an array once the data are read."""

    storage: _Storage
    offset: int
    size: tuple[int, ...]
    stride: tuple[int, ...]

    def array(self) -> np.ndarray:
        data = self.storage.data
        if data is None:
            raise UnsafeWeightFile(f"storage {self.storage.key} has no data")
        count = int(np.prod(self.size)) if self.size else 1
        if count == 0:
            return np.zeros(self.size, dtype=data.dtype)
        last = self.offset + sum((n - 1) * s for n, s in zip(self.size, self.stride))
        if self.offset < 0 or last >= data.size or any(s < 0 for s in self.stride):
            raise UnsafeWeightFile(f"a tensor reaches beyond its storage {self.storage.key}")
        view = np.lib.stride_tricks.as_strided(
            data[self.offset :],
            shape=self.size,
            strides=tuple(s * data.itemsize for s in self.stride),
            writeable=False,
        )
        result = np.array(view)  # a copy: the views of one storage stay independent
        if self.storage.storage_type.name == "BFloat16Storage":
            result = (result.astype(np.uint32) << 16).view(np.float32)
        return result


class _StateDict(dict):
    """Stands in for ``collections.OrderedDict``; keeps what the pickle sets on it (``_metadata``)."""

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)


def _rebuild_tensor_v2(
    storage: Any, offset: Any, size: Any, stride: Any, requires_grad: Any = False, hooks: Any = None, *rest: Any
) -> _Tensor:
    if not isinstance(storage, _Storage):
        raise UnsafeWeightFile("a tensor is not built on a storage of the file")
    return _Tensor(storage, int(offset), tuple(int(n) for n in size), tuple(int(s) for s in stride))


def _rebuild_parameter(data: Any, requires_grad: Any = False, hooks: Any = None, *rest: Any) -> Any:
    return data


class _Unpickler(pickle.Unpickler):
    """An unpickler that knows the names of a state_dict and nothing else."""

    def __init__(self, file: Any) -> None:
        super().__init__(file)
        self.storages: dict[str, _Storage] = {}

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) == ("collections", "OrderedDict"):
            return _StateDict
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch._utils" and name == "_rebuild_parameter":
            return _rebuild_parameter
        if module == "torch" and name in STORAGE_DTYPES:
            return _StorageType(name)
        raise UnsafeWeightFile(f"the weight file names {module}.{name}, which is not part of a state_dict of tensors")

    def persistent_load(self, saved_id: Any) -> Any:
        if not isinstance(saved_id, tuple) or len(saved_id) < 5:
            raise UnsafeWeightFile("unknown persistent reference")
        kind = saved_id[0].decode("ascii") if isinstance(saved_id[0], bytes) else saved_id[0]
        if kind != "storage" or not isinstance(saved_id[1], _StorageType):
            raise UnsafeWeightFile("a persistent reference that is not a storage")
        storage_type, key, numel = saved_id[1], str(saved_id[2]), int(saved_id[4])
        if len(saved_id) > 5 and saved_id[5] is not None:
            raise UnsafeWeightFile("views of storages (the format of PyTorch before 0.4) are not supported")
        storage = self.storages.get(key)
        if storage is None:
            storage = _Storage(key, storage_type, numel)
            self.storages[key] = storage
        return storage


def _materialise(value: Any) -> Any:
    if isinstance(value, _Tensor):
        return value.array()
    if isinstance(value, dict):
        return {key: _materialise(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_materialise(item) for item in value)
    return value


def _load_zip(path: Path) -> Any:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        pickles = [name for name in names if name.endswith("/data.pkl")]
        if len(pickles) != 1:
            raise UnsafeWeightFile(f"{path}: not a weight file of torch.save (no single data.pkl)")
        root = pickles[0][: -len("data.pkl")]
        byteorder = root + "byteorder"
        if byteorder in names and archive.read(byteorder).strip() != b"little":
            raise UnsafeWeightFile(f"{path}: the tensors are stored big endian")
        unpickler = _Unpickler(io.BytesIO(archive.read(pickles[0])))
        result = unpickler.load()
        for storage in unpickler.storages.values():
            raw = archive.read(f"{root}data/{storage.key}")
            dtype = storage.storage_type.dtype
            if len(raw) < storage.numel * dtype.itemsize:
                raise UnsafeWeightFile(f"{path}: storage {storage.key} is shorter than its tensors")
            storage.data = np.frombuffer(raw, dtype=dtype, count=storage.numel)
    return result


def _load_legacy(path: Path) -> Any:
    with open(path, "rb") as file:
        header = _Unpickler(file)
        if header.load() != LEGACY_MAGIC:
            raise UnsafeWeightFile(f"{path}: neither a zip archive nor the earlier format of torch.save")
        if header.load() != LEGACY_PROTOCOL:
            raise UnsafeWeightFile(f"{path}: unknown protocol version")
        info = header.load()
        if isinstance(info, dict) and not info.get("little_endian", True):
            raise UnsafeWeightFile(f"{path}: the tensors are stored big endian")
        unpickler = _Unpickler(file)
        result = unpickler.load()
        keys = _Unpickler(file).load()
        if not isinstance(keys, list):
            raise UnsafeWeightFile(f"{path}: no list of storages after the object")
        for key in keys:
            storage = unpickler.storages.get(str(key))
            if storage is None:
                raise UnsafeWeightFile(f"{path}: data of a storage that no tensor uses")
            (numel,) = struct.unpack("<q", file.read(8))
            dtype = storage.storage_type.dtype
            raw = file.read(numel * dtype.itemsize)
            if numel < storage.numel or len(raw) != numel * dtype.itemsize:
                raise UnsafeWeightFile(f"{path}: storage {key} is shorter than its tensors")
            storage.data = np.frombuffer(raw, dtype=dtype, count=numel)
    return result


def load_state_dict(path: str | Path) -> dict[str, np.ndarray]:
    """The tensors of a state_dict saved with ``torch.save``, by name, as numpy arrays.

    Raises :class:`UnsafeWeightFile` for a file that is not a state_dict of tensors (or names
    anything else) and for a damaged one.
    """
    path = Path(path)
    loaded = _load_zip(path) if zipfile.is_zipfile(path) else _load_legacy(path)
    if isinstance(loaded, dict) and "state_dict" in loaded and isinstance(loaded["state_dict"], dict):
        loaded = loaded["state_dict"]  # a checkpoint that holds the state_dict under that key
    if not isinstance(loaded, dict):
        raise UnsafeWeightFile(f"{path}: the file holds no state_dict")
    state = _materialise(loaded)
    return {str(name): value for name, value in state.items() if isinstance(value, np.ndarray)}
