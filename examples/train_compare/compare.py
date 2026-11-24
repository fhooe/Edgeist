#!/usr/bin/env python3
"""Compares the PC training of a case with the log of the device program.

    python3 examples/train_compare/compare.py --case build/train_compare/mobilenet

reads ``<case>/pc_numpy.npz`` and ``<case>/device.log`` (other files with ``--pc`` and
``--device``), prints the loss per step on both sides, the accuracy before and after, the
largest differences of the outputs and of the trained parameters, and a verdict against the
tolerances. The device log may come from ``edgeist-train-compare`` on the host or from a
capture of the board's serial port. Exit status: 0 = within the tolerances, 1 = not,
2 = the inputs cannot be compared. See README.md.

For an int8 case the device is compared with ``<case>/pc_int8.npz``, the simulation of its
quantised training, and int8 weights must be identical. The fp32 training of the same model
(``<case>/pc_numpy.npz`` if it exists, or ``--fp32 <file>``) is printed beside the device:
that is what the quantisation costs. It does not enter the verdict.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_compare import case as case_files  # noqa: E402
from train_compare import comparison, device_log, result  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    defaults = comparison.Tolerances()
    parser = argparse.ArgumentParser(description="Compare the PC training of a case with the device log.")
    parser.add_argument("--case", required=True, help="case directory written by export_case.py")
    parser.add_argument("--pc", default=None, help="PC result file (default: <case>/pc_numpy.npz, for an int8 case <case>/pc_int8.npz)")
    parser.add_argument(
        "--fp32",
        default=None,
        help="int8 case: result of an fp32 training of the same model to show beside the device (default: <case>/pc_numpy.npz if it exists)",
    )
    parser.add_argument("--device", default=None, help="device log (default: <case>/device.log)")
    parser.add_argument("--all-steps", action="store_true", help="print the loss of every step")
    parser.add_argument(
        "--inference-only",
        action="store_true",
        help="accept the log of a device program without training support and compare the evaluation before training",
    )
    limits = parser.add_argument_group("tolerances: a difference may be absolute + relative * (largest absolute PC value)")
    limits.add_argument("--loss-abs", type=float, default=defaults.loss_abs, help=f"default {defaults.loss_abs:g}")
    limits.add_argument("--loss-rel", type=float, default=defaults.loss_rel, help=f"default {defaults.loss_rel:g}")
    limits.add_argument("--value-abs", type=float, default=defaults.value_abs, help=f"outputs and parameters, default {defaults.value_abs:g}")
    limits.add_argument("--value-rel", type=float, default=defaults.value_rel, help=f"outputs and parameters, default {defaults.value_rel:g}")
    args = parser.parse_args(argv)

    log_path = args.device or os.path.join(args.case, "device.log")
    pc_path = fp32_path = None
    try:
        case = case_files.load_case(args.case)
        quantized = case.packed.recipe.quantized
        if args.fp32 is not None and not quantized:
            raise comparison.CompareError("--fp32 belongs to an int8 case; this case is fp32 and --pc names its PC result")
        pc_path = args.pc or os.path.join(args.case, "pc_int8.npz" if quantized else "pc_numpy.npz")
        pc = result.load(pc_path)
        log = device_log.load_log(log_path)
        reference = None
        if quantized:
            fp32_path = args.fp32 or os.path.join(args.case, "pc_numpy.npz")
            if args.fp32 is None and not os.path.isfile(fp32_path):
                fp32_path = None
            reference = result.load(fp32_path) if fp32_path else None
        tolerances = comparison.Tolerances(args.loss_abs, args.loss_rel, args.value_abs, args.value_rel)
        report = comparison.compare(case.manifest, pc, log, tolerances, args.inference_only, case.state, reference)
    except (case_files.CaseError, result.ResultError, device_log.LogError, comparison.CompareError, OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"PC result: {pc_path}")
    if fp32_path:
        print(f"fp32 reference: {fp32_path}")
    print(f"Device log: {log_path}")
    print(comparison.format_report(report, args.all_steps))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
