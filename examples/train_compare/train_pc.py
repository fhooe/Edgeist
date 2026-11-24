#!/usr/bin/env python3
"""Trains a case on the PC and writes the result file that ``compare.py`` reads.

    python3 examples/train_compare/train_pc.py --case build/train_compare/mobilenet

Backends:

``numpy``   the fp32 reference implementation in plain numpy (default for an fp32 case)
``torch``   the ``torch.nn`` module trained with PyTorch, in fp32
``int8``    for an int8 case: a numpy simulation of the quantised training the device runs

All read the same ``weights.npz``, ``dataset.bin`` and ``recipe.bin`` and write the same kind
of file, ``pc_<backend>.npz``. For an **int8 case** the default is to train twice: with
``int8``, which is what the device is compared with, and with ``numpy``, the fp32 training
of the same model, which shows what the quantisation costs.

``--sensitivity`` (numpy backend) repeats the training eight times, each time with one
weight changed by one unit in the last place, and prints how far these runs end from the
first one. That is how closely two correct float32 implementations of this recipe can be
expected to agree: values near 1e-6 mean that rounding stays small, values far above mean
that the recipe amplifies rounding and that PC and device will differ by about as much.
See README.md, section 10.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_compare import case as case_files  # noqa: E402
from train_compare import int8_backend, numpy_backend, result  # noqa: E402
from train_compare.arch import ArchError  # noqa: E402
from train_compare.dataset import DatasetError  # noqa: E402
from train_compare.recipe import RecipeError  # noqa: E402
from nmcm_common.ir import GraphError  # noqa: E402

BACKENDS = ("numpy", "int8", "torch")


def train(case: case_files.Case, backend: str, path: str, sensitivity: bool) -> str:
    """Trains ``case`` with one backend, writes the result to ``path`` and returns what to print."""
    quantized = None
    versions: dict[str, str] = {}
    if backend == "torch":
        from train_compare import torch_backend  # PyTorch is imported only here

        run, versions = torch_backend.train(case)
    elif backend == "int8":
        run, quantized = int8_backend.train(case)
    else:
        run = numpy_backend.train(case.config, case.state, case.data, case.packed.recipe, case.packed.order)
    stored = result.save(path, case, run, backend, versions, quantized)
    report = result.summary(stored, path)
    if sensitivity:
        found = numpy_backend.rounding_sensitivity(case.config, case.state, case.data, case.packed.recipe, case.packed.order, run)
        report += "\n" + result.sensitivity_summary(found)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a case on the PC as its recipe says.")
    parser.add_argument("--case", required=True, help="case directory written by export_case.py")
    parser.add_argument(
        "--backend",
        choices=BACKENDS,
        default=None,
        help="numpy (fp32; default for an fp32 case), torch (fp32) or int8 (simulation of the device's int8 training); "
        "default for an int8 case: int8 and numpy, one after the other",
    )
    parser.add_argument("--out", default=None, help="result file (default: <case>/pc_<backend>.npz); needs --backend for an int8 case")
    parser.add_argument(
        "--sensitivity",
        action="store_true",
        help="numpy backend: repeat the training with one weight changed by one unit in the last place and print the effect",
    )
    args = parser.parse_args(argv)
    try:
        case = case_files.load_case(args.case)
        quantized = case.packed.recipe.quantized
        backends = [args.backend] if args.backend else (["int8", "numpy"] if quantized else ["numpy"])
        if args.sensitivity and "numpy" not in backends:
            parser.error("--sensitivity is available with --backend numpy only")
        if args.out is not None and len(backends) != 1:
            parser.error("an int8 case is trained with two backends by default: name one with --backend to use --out")
        if "int8" in backends and not quantized:
            parser.error("--backend int8 simulates an int8 case; this case is fp32 (export_case.py --data-type int8)")
        reports = []
        for backend in backends:
            path = args.out or os.path.join(args.case, f"pc_{backend}.npz")
            reports.append(train(case, backend, path, args.sensitivity and backend == "numpy"))
    except ImportError as error:
        print(f"error: the torch backend needs PyTorch ({error}); --backend numpy trains the same case without it", file=sys.stderr)
        return 1
    except (
        case_files.CaseError,
        ArchError,
        DatasetError,
        RecipeError,
        GraphError,
        numpy_backend.TrainingError,
        int8_backend.QuantizedModelError,
        OSError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print("\n\n".join(reports))
    return 0


if __name__ == "__main__":
    sys.exit(main())
