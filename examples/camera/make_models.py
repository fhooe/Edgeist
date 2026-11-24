#!/usr/bin/env python3
"""Writes the camera models of Edgeist from torchvision's pretrained MobileNets, without PyTorch.

    python3 examples/camera/make_models.py                       # MobileNetV2 and V3-Small, float32
    python3 examples/camera/make_models.py --variants float32,float16,int8 --images <dir of photos>
    python3 examples/camera/make_models.py --models mobilenet_v2 --teach 3   # 3 own classes, trained on the board

Reads the weight files of torchvision (``mobilenet_v2-b0353104.pth``, ``mobilenet_v3_small-047dcff4.pth``,
by default in build/pretrained/) with nmcm_common.frontends.torch_pickle, which runs nothing of the
file, builds the model graph block by block (nmcm_common.frontends.torchvision) and exports it with
the passes of the exporter (doc/exporter.md): BatchNorm folded into the convolutions, activations
fused, every pass verified with the reference executor. For each model and variant it writes a
directory build/camera/<name>/ with

    model.hex, model_trainable.hex   the images the camera application embeds (EDGEIST_BOARD_MODEL, ..._TRAINABLE)
    labels.txt                       the name of every class, one per line (EDGEIST_BOARD_LABELS)
    model.json                       the decoded model, without the parameter values
    report.txt                       what every pass did, how it was verified, and the classes of the test images

<name> is the architecture, with _fp16 or _int8 for those variants and _teach<K> for --teach.

Every camera model takes the pixels of the camera: 3 x H x W values 0..255, the colour planes R, G
and B. The normalisation of torchvision's models ((pixel / 255 - mean) / std, ImageNet mean and std)
is folded into the first convolution, so a float model takes the pixel values as floats and an int8
model takes the bytes themselves (ModelRuntime::inference_u8, inputZeroPoint -128). The first
convolution pads with 0, which is now black instead of the mean colour: that changes its outputs
along the top and left edge of the image (row 0 and column 0 of 112 x 112), which the report shows
as the deviation of the outputs; the class does not change.

Variants (--variants): float32 (14 MB for MobileNetV2), float16 (the parameters as float16, the
arithmetic float32: half the size) and int8 (weights and activations int8, the scales calibrated on
the images of --images, which int8 needs: photos of what the camera will see, JPEG or PNG). Only the
last Linear layer (the classifier) is trainable, everything else is stored frozen in model.hex, so
the trainable image and a checkpoint hold the classifier alone (5 MB, or K x 1281 values with
--teach); the camera application trains it with LastLayerTraining, and the backward pass ends there.

--teach K replaces the classifier by one with K classes and zero weights, for classes that the board
learns from its camera ("label <k>", examples/camera/README.md). Its labels.txt names them class0 ..
class<K-1>; edit the file before building to give them names.

The test images (--images, else the photos of /usr/share/pixmaps/faces if there are any) are
classified by the reference executor and listed in report.txt with their top classes; for each one
the pixels as given to the model are written to <name>/test/<image>.ppm, which
edgeist-classify (examples/camera/classify.cpp) runs on the PC and on the board.

Needs numpy, Pillow (for the photos) and the nmcm_common package of this repository (nmcm/common).
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "nmcm", "common"))

from nmcm_common.executor import run_graph  # noqa: E402
from nmcm_common.export import ExportOptions, export_graph, write_outputs  # noqa: E402
from nmcm_common.frontends.torch_pickle import load_state_dict  # noqa: E402
from nmcm_common.frontends.torchvision import IMAGENET_MEAN, IMAGENET_STD, torchvision_graph  # noqa: E402
from nmcm_common.passes.quantize import U8Input, fold_input_normalization  # noqa: E402

WEIGHT_FILES = {
    "mobilenet_v2": "mobilenet_v2-b0353104.pth",
    "mobilenet_v3_small": "mobilenet_v3_small-047dcff4.pth",
}
DEFAULT_IMAGES = "/usr/share/pixmaps/faces"


def crop_resize(rgb: np.ndarray, out_height: int, out_width: int) -> np.ndarray:
    """The largest centred rectangle of the output's aspect ratio, scaled bilinearly: what
    edgeist::image::center_crop_resize() computes, in the same integer arithmetic (16.16 fixed
    point, rounded half up), so that the PC, the board and this script see the same pixels.
    ``rgb`` is H x W x 3 uint8; the result is 3 x out_height x out_width uint8."""
    height, width = rgb.shape[:2]
    if width * out_height >= height * out_width:
        crop_h = height
        crop_w = height * out_width // out_height
    else:
        crop_w = width
        crop_h = width * out_height // out_width
    left = (width - crop_w) // 2
    top = (height - crop_h) // 2

    def taps(out: int, crop: int, start: int):
        position = (np.arange(out, dtype=np.int64) * 2 + 1) * crop * 65536 // (2 * out) - 32768
        position = np.maximum(position, 0)
        first = position >> 16
        fraction = position & 0xFFFF
        second = np.minimum(first + 1, crop - 1)
        first = np.minimum(first, crop - 1)
        return first + start, second + start, fraction

    x0, x1, fx = taps(out_width, crop_w, left)
    y0, y1, fy = taps(out_height, crop_h, top)
    image = rgb.astype(np.int64)
    top_row = image[y0][:, x0] * (65536 - fx)[None, :, None] + image[y0][:, x1] * fx[None, :, None]
    bottom_row = image[y1][:, x0] * (65536 - fx)[None, :, None] + image[y1][:, x1] * fx[None, :, None]
    value = (top_row * (65536 - fy)[:, None, None] + bottom_row * fy[:, None, None] + (1 << 31)) >> 32
    return value.astype(np.uint8).transpose(2, 0, 1)


def load_images(directory: str | None, size: int) -> tuple[list[str], np.ndarray]:
    """The photos of a directory, each cut and scaled as the board does, as pixels 3 x size x size."""
    paths: list[str] = []
    if directory:
        for pattern in ("*.jpg", "*.jpeg", "*.png", "*.ppm"):
            paths += glob.glob(os.path.join(directory, pattern))
    if not paths:
        return [], np.zeros((0, 3, size, size), dtype=np.uint8)
    from PIL import Image  # pylint: disable=import-outside-toplevel

    names, pixels = [], []
    for path in sorted(paths):
        names.append(os.path.splitext(os.path.basename(path))[0])
        pixels.append(crop_resize(np.asarray(Image.open(path).convert("RGB")), size, size))
    return names, np.stack(pixels)


def write_ppm(path: str, planes: np.ndarray) -> None:
    channels, height, width = planes.shape
    with open(path, "wb") as file:
        file.write(f"P6\n{width} {height}\n255\n".encode("ascii"))
        file.write(np.ascontiguousarray(planes.transpose(1, 2, 0)).tobytes())


def top_classes(probabilities: np.ndarray, labels: list[str], count: int = 3) -> str:
    order = np.argsort(-probabilities)[:count]
    return ", ".join(f"{labels[k] if k < len(labels) else k} {probabilities[k]:.3f}" for k in order)


def export_model(arch: str, state: dict, variant: str, teach: int | None, size: int, labels: list[str], names: list[str],
                 pixels: np.ndarray, out_dir: str, tolerance: float) -> None:
    name = arch + {"float32": "", "float16": "_fp16", "int8": "_int8"}[variant] + (f"_teach{teach}" if teach else "")
    directory = os.path.join(out_dir, name)
    started = time.time()
    graph = torchvision_graph(arch, state, input_size=(size, size), trainable="classifier", classes=teach)
    graph.softmax(graph.output_index, name="softmax")  # probabilities: the camera application trains with CrossEntropy
    pixel_mean = [255.0 * m for m in IMAGENET_MEAN]
    pixel_std = [255.0 * s for s in IMAGENET_STD]
    options = ExportOptions(fold_batchnorm=True, fuse_activations=True, frozen_placement="model")
    log: list[str] = []
    if variant == "int8":
        if len(names) == 0:
            raise SystemExit("the int8 variant needs photos for its calibration: --images <directory>")
        options.quantize = True
        options.u8_input = U8Input(scale=1.0 / 255.0, mean=IMAGENET_MEAN, std=IMAGENET_STD, allow_border_mismatch=True)
        options.quantization_tolerance = tolerance
        result = export_graph(graph, options, calibration=pixels.astype(np.float64))
    else:
        folded, log = fold_input_normalization(graph, pixel_mean, pixel_std, allow_border_mismatch=True)
        if variant == "float16":
            options.param_encoding = "float16"
        verification = pixels.astype(np.float64) if len(names) else None
        if verification is not None:
            # The fold changes the outputs along the border of the image (see above); how much:
            reference = run_graph(graph, (verification / 255.0 - np.array(IMAGENET_MEAN)[None, :, None, None])
                                  / np.array(IMAGENET_STD)[None, :, None, None], np.float64)
            candidate = run_graph(folded, verification, np.float64)
            log.append(f"border of the folded first layer: largest change of a probability {np.max(np.abs(reference - candidate)):.2e}, "
                       f"top class unchanged for {int(np.sum(reference.argmax(1) == candidate.argmax(1)))} of {len(names)} images")
        result = export_graph(folded, options, calibration=verification)
    write_outputs(result, directory, header_out_dir=None, write_json=True, json_data=False)
    model_labels = labels if not teach else [f"class{k}" for k in range(teach)]
    with open(os.path.join(directory, "labels.txt"), "w", encoding="utf-8") as file:
        file.write("\n".join(model_labels) + "\n")
    lines = [f"{name}: torchvision {arch}, {size} x {size} pixels, variant {variant}" + (f", {teach} classes to teach" if teach else ""),
             f"model.hex {os.path.getsize(os.path.join(directory, 'model.hex'))} bytes, "
             f"model_trainable.hex {os.path.getsize(os.path.join(directory, 'model_trainable.hex'))} bytes"]
    lines += log + result.report().splitlines()
    if len(names) and not teach:
        test_dir = os.path.join(directory, "test")
        os.makedirs(test_dir, exist_ok=True)
        if variant == "int8":
            from nmcm_common.executor.quantized import run_quantized_u8  # pylint: disable=import-outside-toplevel
            probabilities = run_quantized_u8(result.graph, pixels.astype(np.float64))
        elif variant == "float16":
            from nmcm_common.executor.float16 import run_float16  # pylint: disable=import-outside-toplevel
            probabilities = run_float16(result.graph, pixels.astype(np.float64))
        else:
            probabilities = run_graph(result.graph, pixels.astype(np.float64), np.float32)
        lines.append("test images (reference executor):")
        for image_name, planes, row in zip(names, pixels, probabilities):
            write_ppm(os.path.join(test_dir, image_name + ".ppm"), planes)
            lines.append(f"  {image_name}: {top_classes(np.asarray(row, dtype=np.float64), model_labels)}")
        if variant != "float32":
            # How far the smaller variant is from the float32 model on the same images.
            folded, _ = fold_input_normalization(graph, pixel_mean, pixel_std, allow_border_mismatch=True)
            reference = np.asarray(run_graph(folded, pixels.astype(np.float64), np.float32), dtype=np.float64)
            candidate = np.asarray(probabilities, dtype=np.float64)
            same = int(np.sum(reference.argmax(axis=1) == candidate.argmax(axis=1)))
            lines.append(f"against float32: the best class is the same for {same} of {len(names)} images, "
                         f"largest difference of a probability {np.max(np.abs(reference - candidate)):.3f}")
    lines.append(f"written in {time.time() - started:.1f} s")
    with open(os.path.join(directory, "report.txt"), "w", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")
    print("\n".join(lines[:2] + [line for line in lines if line.startswith("against float32")] + lines[-1:]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--weights", default=os.path.join(ROOT, "build", "pretrained"), help="directory of torchvision's weight files")
    parser.add_argument("--labels", default=None, help="the 1000 ImageNet class names, one per line (default: <weights>/imagenet_classes.txt)")
    parser.add_argument("--out", default=os.path.join(ROOT, "build", "camera"), help="directory of the model directories")
    parser.add_argument("--models", default="mobilenet_v2,mobilenet_v3_small", help="architectures: " + ", ".join(WEIGHT_FILES))
    parser.add_argument("--variants", default="float32", help="float32, float16, int8 (comma-separated)")
    parser.add_argument("--size", type=int, default=224, help="height and width of the model input in pixels (default 224)")
    parser.add_argument("--teach", type=int, default=None, metavar="K", help="a new classifier with K classes to train on the board")
    parser.add_argument("--images", default=None, help=f"photos for the test and the int8 calibration (default: {DEFAULT_IMAGES} if it exists)")
    parser.add_argument("--quantization-tolerance", type=float, default=0.25,
                        help="int8: largest accepted difference of an output from the float model, as a fraction of the output range (default 0.25)")
    args = parser.parse_args()

    labels_path = args.labels or os.path.join(args.weights, "imagenet_classes.txt")
    labels = open(labels_path, encoding="utf-8").read().splitlines() if os.path.exists(labels_path) else [str(k) for k in range(1000)]
    if len(labels) != 1000:
        raise SystemExit(f"{labels_path}: {len(labels)} names, expected the 1000 ImageNet classes")
    images = args.images if args.images is not None else (DEFAULT_IMAGES if os.path.isdir(DEFAULT_IMAGES) else None)
    names, pixels = load_images(images, args.size)
    for arch in [item.strip() for item in args.models.split(",") if item.strip()]:
        if arch not in WEIGHT_FILES:
            raise SystemExit(f"unknown model {arch}; known: {', '.join(WEIGHT_FILES)}")
        state = load_state_dict(os.path.join(args.weights, WEIGHT_FILES[arch]))
        for variant in [item.strip() for item in args.variants.split(",") if item.strip()]:
            if variant not in ("float32", "float16", "int8"):
                raise SystemExit(f"unknown variant {variant}")
            export_model(arch, state, variant, args.teach, args.size, labels, names, pixels, args.out, args.quantization_tolerance)


if __name__ == "__main__":
    main()
