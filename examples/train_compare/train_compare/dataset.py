"""Deterministic data sets and the file format (``dataset.bin``) the PC and the device both read.

The data is generated with numpy from a seed; nothing is downloaded.

- **Images** (``mobilenet``): every class has a colour and a stripe pattern (orientation and
  spatial frequency). A sample is that pattern with a random phase, a random brightness and
  pixel noise. Colour and texture survive global average pooling, so a linear classifier on
  the features of a frozen network can learn the classes. Pixels are stored as bytes.
- **Sequences** (``lstm``, ``gru``): every class has a frequency and a set of amplitudes per
  feature. A sample is that oscillation with a random phase and noise. Values are stored as
  float32.

File format, little endian::

    offset  size  type   field
         0     4  char   magic "TCDS"
         4     2  u16    version (1)
         6     2  u16    header_bytes (48)
         8     1  u8     sample_encoding: 0 = u8, 1 = float32
         9     1  u8     reserved (0)
        10     2  u16    classes
        12     4  u32    dims[0]   images: channels   sequences: time steps
        16     4  u32    dims[1]   images: height     sequences: 1
        20     4  u32    dims[2]   images: width      sequences: features per step
        24     4  u32    sample_elements = dims[0] * dims[1] * dims[2]
        28     4  u32    train_count
        32     4  u32    eval_count
        36     4  f32    scale   (u8 samples only; 1.0 for float32 samples)
        40     4  u32    record_bytes = sample_elements * (1 or 4) + 1
        44     4  u32    crc32 (zlib) of the bytes 0..43 followed by all records
        48     -         train_count records, then eval_count records

A record is the sample (``sample_elements`` values in the element order of the runtime:
channel, row, column for images and time step, feature for sequences) followed by one label
byte. Records are not padded, so float32 samples are not aligned in the file.

**Conversion to float32**, the same on both sides: a float32 sample is used as stored; a u8
sample becomes ``float32(byte) * scale`` with the float32 ``scale`` of the header, one float32
multiplication per value. :func:`Dataset.samples_float` is that conversion on the PC,
``Dataset::load`` in ``device/src/dataset.cpp`` on the device. The training target of a sample
is the one-hot vector of its label.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

import numpy as np

from train_compare.arch import ArchConfig

MAGIC = b"TCDS"
VERSION = 1
HEADER = struct.Struct("<4sHHBBHIIIIIIfII")
ENCODING_U8 = 0
ENCODING_F32 = 1
#: Default scale of u8 samples: pixel / 255, as a float32 value.
U8_SCALE = float(np.float32(1.0 / 255.0))


class DatasetError(ValueError):
    """A data set file that cannot be read, or parameters that cannot be generated."""


@dataclass
class Dataset:
    """A train split and an evaluation split of samples with class labels."""

    #: (C, H, W) or (T, 1, I).
    dims: tuple[int, int, int]
    classes: int
    #: ``ENCODING_U8`` or ``ENCODING_F32``.
    encoding: int
    #: float32 scale of u8 samples (1.0 for float32 samples).
    scale: float
    #: Samples as stored: ``(count, elements)``, uint8 or float32.
    train_samples: np.ndarray
    train_labels: np.ndarray
    eval_samples: np.ndarray
    eval_labels: np.ndarray

    @property
    def elements(self) -> int:
        return int(self.dims[0] * self.dims[1] * self.dims[2])

    @property
    def train_count(self) -> int:
        return int(self.train_samples.shape[0])

    @property
    def eval_count(self) -> int:
        return int(self.eval_samples.shape[0])

    def samples_float(self, split: str, input_shape: tuple[int, ...]) -> np.ndarray:
        """The samples of ``split`` (``train`` or ``eval``) as float32 model inputs ``(count,) + input_shape``."""
        stored = self.train_samples if split == "train" else self.eval_samples
        if self.encoding == ENCODING_U8:
            values = stored.astype(np.float32) * np.float32(self.scale)
        else:
            values = stored.astype(np.float32, copy=True)
        if int(np.prod(input_shape)) != self.elements:
            raise DatasetError(f"the model input {input_shape} does not have {self.elements} elements")
        return values.reshape((stored.shape[0],) + tuple(input_shape))

    def labels(self, split: str) -> np.ndarray:
        return (self.train_labels if split == "train" else self.eval_labels).astype(np.int64)

    def targets(self, split: str) -> np.ndarray:
        """One-hot float32 targets of ``split``."""
        labels = self.labels(split)
        targets = np.zeros((labels.shape[0], self.classes), dtype=np.float32)
        targets[np.arange(labels.shape[0]), labels] = 1.0
        return targets


# --- file ---------------------------------------------------------------------------------------


def encode(dataset: Dataset) -> bytes:
    """The file content of a data set."""
    element_bytes = 1 if dataset.encoding == ENCODING_U8 else 4
    dtype = np.uint8 if dataset.encoding == ENCODING_U8 else np.dtype("<f4")
    record_bytes = dataset.elements * element_bytes + 1
    payload = bytearray()
    for samples, labels in (
        (dataset.train_samples, dataset.train_labels),
        (dataset.eval_samples, dataset.eval_labels),
    ):
        samples = np.ascontiguousarray(samples, dtype=dtype)
        if samples.ndim != 2 or samples.shape[1] != dataset.elements or samples.shape[0] != labels.shape[0]:
            raise DatasetError("samples must have the shape (count, elements) and one label each")
        if labels.size and (int(labels.min()) < 0 or int(labels.max()) >= dataset.classes):
            raise DatasetError("a label is outside of the classes")
        records = np.zeros((samples.shape[0], record_bytes), dtype=np.uint8)
        records[:, :-1] = samples.view(np.uint8).reshape(samples.shape[0], -1)
        records[:, -1] = labels.astype(np.uint8)
        payload += records.tobytes()

    def header(crc: int) -> bytes:
        return HEADER.pack(
            MAGIC,
            VERSION,
            HEADER.size,
            dataset.encoding,
            0,
            dataset.classes,
            dataset.dims[0],
            dataset.dims[1],
            dataset.dims[2],
            dataset.elements,
            dataset.train_count,
            dataset.eval_count,
            dataset.scale,
            record_bytes,
            crc,
        )

    crc = zlib.crc32(bytes(payload), zlib.crc32(header(0)[:-4]))
    return header(crc) + bytes(payload)


def decode(data: bytes) -> Dataset:
    """Reads a data set file and checks everything the device program checks."""
    if len(data) < HEADER.size:
        raise DatasetError("the file is shorter than the data set header")
    (
        magic,
        version,
        header_bytes,
        encoding,
        reserved,
        classes,
        dim0,
        dim1,
        dim2,
        elements,
        train_count,
        eval_count,
        scale,
        record_bytes,
        crc,
    ) = HEADER.unpack_from(data)
    if magic != MAGIC or version != VERSION or header_bytes != HEADER.size or reserved != 0:
        raise DatasetError("not a data set file of version 1 (magic, version or header size differ)")
    if encoding not in (ENCODING_U8, ENCODING_F32):
        raise DatasetError(f"unknown sample encoding {encoding}")
    element_bytes = 1 if encoding == ENCODING_U8 else 4
    if elements == 0 or elements != dim0 * dim1 * dim2 or record_bytes != elements * element_bytes + 1:
        raise DatasetError("the sample dimensions and the record size do not agree")
    if not 2 <= classes <= 255:
        raise DatasetError("classes must be between 2 and 255")
    if len(data) != HEADER.size + (train_count + eval_count) * record_bytes:
        raise DatasetError("the file size does not match the number of records")
    if zlib.crc32(data[HEADER.size :], zlib.crc32(data[: HEADER.size - 4])) != crc:
        raise DatasetError("the checksum of the data set file is wrong")
    if not (np.isfinite(scale) and scale > 0.0):
        raise DatasetError("the scale must be a positive finite number")
    records = np.frombuffer(data, dtype=np.uint8, offset=HEADER.size).reshape(train_count + eval_count, record_bytes)
    labels = records[:, -1].copy()
    if labels.size and int(labels.max()) >= classes:
        raise DatasetError("a label is outside of the classes")
    raw = np.ascontiguousarray(records[:, :-1])
    samples = raw.copy() if encoding == ENCODING_U8 else raw.view("<f4").astype(np.float32)
    if encoding == ENCODING_F32 and not np.all(np.isfinite(samples)):
        raise DatasetError("a sample contains NaN or infinite values")
    return Dataset(
        (dim0, dim1, dim2),
        classes,
        encoding,
        float(scale),
        samples[:train_count],
        labels[:train_count],
        samples[train_count:],
        labels[train_count:],
    )


def save(path: str, dataset: Dataset) -> int:
    """Writes the file and returns its size in bytes."""
    data = encode(dataset)
    with open(path, "wb") as handle:
        handle.write(data)
    return len(data)


def load(path: str) -> Dataset:
    with open(path, "rb") as handle:
        return decode(handle.read())


# --- generators -----------------------------------------------------------------------------------


def _balanced_labels(rng: np.random.Generator, count: int, classes: int) -> np.ndarray:
    labels = np.arange(count) % classes
    rng.shuffle(labels)
    return labels.astype(np.uint8)


def _class_colours(classes: int) -> np.ndarray:
    """One RGB colour per class, evenly spaced hues at two brightness levels."""
    hue = np.arange(classes) / classes
    value = np.where(np.arange(classes) % 2 == 0, 0.95, 0.6)
    k = (np.array([5.0, 3.0, 1.0])[None, :] + hue[:, None] * 6.0) % 6.0
    return value[:, None] * (1.0 - 0.75 * np.clip(np.minimum(k, 4.0 - k), 0.0, 1.0))


def _images(rng: np.random.Generator, labels: np.ndarray, config: ArchConfig) -> np.ndarray:
    classes, size, channels = config.classes, config.input_size, config.channels
    palette = _class_colours(classes)
    angle = np.pi * ((np.arange(classes) * 3) % classes) / classes
    cycles = 2.0 + (np.arange(classes) * 2) % 5  # stripes across the image
    y, x = np.mgrid[0:size, 0:size] / float(size)
    count = labels.shape[0]
    phase = rng.uniform(0.0, 2.0 * np.pi, count)
    brightness = rng.uniform(0.8, 1.15, count)
    noise = rng.normal(0.0, 0.06, (count, channels, size, size))
    along = x[None] * np.cos(angle[labels])[:, None, None] + y[None] * np.sin(angle[labels])[:, None, None]
    stripes = 0.5 + 0.5 * np.sin(2.0 * np.pi * cycles[labels][:, None, None] * along + phase[:, None, None])
    colour = palette[labels][:, np.arange(channels) % 3]
    image = colour[:, :, None, None] * (0.45 + 0.55 * stripes[:, None]) * brightness[:, None, None, None] + noise
    pixels = np.clip(np.floor(image * 255.0 + 0.5), 0, 255).astype(np.uint8)
    return pixels.reshape(count, -1)


def _sequences(rng: np.random.Generator, labels: np.ndarray, config: ArchConfig) -> np.ndarray:
    classes, steps, features = config.classes, config.seq_len, config.features
    class_rng = np.random.default_rng(1000 + classes * 7 + features)
    amplitude = class_rng.uniform(0.4, 1.0, (classes, features)) * class_rng.choice([-1.0, 1.0], (classes, features))
    offset = class_rng.uniform(-0.3, 0.3, (classes, features))
    frequency = (1.0 + np.arange(classes)) / (classes + 1.0) * np.pi  # radians per step, below Nyquist
    count = labels.shape[0]
    phase = rng.uniform(0.0, 2.0 * np.pi, count)
    t = np.arange(steps)
    wave = np.sin(frequency[labels][:, None] * t[None, :] + phase[:, None])
    values = wave[:, :, None] * amplitude[labels][:, None, :] + offset[labels][:, None, :]
    values = values + rng.normal(0.0, 0.15, values.shape)
    return values.astype(np.float32).reshape(count, -1)


def generate(config: ArchConfig, train_count: int, eval_count: int, seed: int = 0) -> Dataset:
    """A data set for the architecture: images for ``mobilenet``, sequences for ``lstm`` and ``gru``."""
    if train_count < 1 or eval_count < 1:
        raise DatasetError("both splits need at least one sample")
    rng = np.random.default_rng([seed, 0x7C0DA7A])
    make = _sequences if config.is_recurrent else _images
    splits = []
    for count in (train_count, eval_count):
        labels = _balanced_labels(rng, count, config.classes)
        splits.append((make(rng, labels, config), labels))
    if config.is_recurrent:
        dims, encoding, scale = (config.seq_len, 1, config.features), ENCODING_F32, 1.0
    else:
        dims, encoding, scale = (config.channels, config.input_size, config.input_size), ENCODING_U8, U8_SCALE
    return Dataset(dims, config.classes, encoding, scale, splits[0][0], splits[0][1], splits[1][0], splits[1][1])
