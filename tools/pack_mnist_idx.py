#!/usr/bin/env python3
"""Pack raw MNIST IDX files into the record format read by edgeist-desktop.

This produces the same layout as ``nmcm_packer`` without needing torch or a
download: every record is 784 little-endian float32 pixel values in [0, 1]
(``ToTensor`` scaling, pixel / 255) followed by one uint8 label, 3137 bytes in
total. The record order is shuffled with a fixed seed so runs are repeatable.

Example:
    python3 tools/pack_mnist_idx.py --raw-dir /data/MNIST/raw --out-dir /data/mnist_packed
"""
from __future__ import annotations

import argparse
import gzip
import random
import struct
from array import array
from pathlib import Path

RECORD_PIXELS = 28 * 28


def read_idx(path: Path) -> tuple[tuple[int, ...], bytes]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as handle:
        data = handle.read()
    zero, dtype, ndim = struct.unpack_from(">HBB", data, 0)
    if zero != 0 or dtype != 0x08:
        raise ValueError(f"{path}: not an unsigned-byte IDX file")
    dims = struct.unpack_from(f">{ndim}I", data, 4)
    payload = data[4 + 4 * ndim:]
    expected = 1
    for dim in dims:
        expected *= dim
    if len(payload) != expected:
        raise ValueError(f"{path}: expected {expected} payload bytes, found {len(payload)}")
    return dims, payload


def find(raw_dir: Path, stem: str) -> Path:
    for candidate in (raw_dir / stem, raw_dir / f"{stem}.gz"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"{stem}[.gz] not found in {raw_dir}")


def pack(images_path: Path, labels_path: Path, out_path: Path, seed: int) -> int:
    image_dims, pixels = read_idx(images_path)
    label_dims, labels = read_idx(labels_path)
    count = image_dims[0]
    if image_dims[1] * image_dims[2] != RECORD_PIXELS or label_dims[0] != count:
        raise ValueError("image and label files do not describe the same 28x28 dataset")
    order = list(range(count))
    random.Random(seed).shuffle(order)
    table = array("f", (value / 255.0 for value in range(256)))
    little_endian = struct.pack("=f", 1.0) == struct.pack("<f", 1.0)
    with open(out_path, "wb") as out:
        for index in order:
            record = array("f", (table[b] for b in pixels[index * RECORD_PIXELS:(index + 1) * RECORD_PIXELS]))
            if not little_endian:
                record.byteswap()
            out.write(record.tobytes())
            out.write(bytes([labels[index]]))
    return count


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, required=True, help="directory with the four MNIST IDX files (optionally .gz)")
    parser.add_argument("--out-dir", type=Path, required=True, help="directory for the packed .bin files")
    parser.add_argument("--seed", type=int, default=0, help="shuffle seed (default 0)")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, stem in (("train", "train"), ("test", "t10k")):
        out_path = args.out_dir / f"mnist_{split}_all_random.bin"
        count = pack(find(args.raw_dir, f"{stem}-images-idx3-ubyte"), find(args.raw_dir, f"{stem}-labels-idx1-ubyte"), out_path, args.seed)
        print(f"{out_path}: {count} records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
