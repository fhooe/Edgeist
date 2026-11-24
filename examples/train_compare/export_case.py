#!/usr/bin/env python3
"""Exports a case for "train on the PC and on the device, then compare".

    python3 examples/train_compare/export_case.py --arch mobilenet --out build/train_compare/mobilenet

writes the model image, the trainable image, the data set, the recipe and a manifest into the
directory. ``train_pc.py`` trains the case on the PC, ``edgeist-train-compare`` (or the
firmware) on the device, ``compare.py`` compares the two. See README.md.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_compare import arch, case, recipe  # noqa: E402
from train_compare.dataset import DatasetError  # noqa: E402
from nmcm_common.ir import GraphError  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a model, a data set and a training recipe for the PC and for the device."
    )
    parser.add_argument("--arch", choices=arch.ARCHS, required=True, help="architecture")
    parser.add_argument("--out", required=True, help="case directory to write")
    parser.add_argument(
        "--backend",
        choices=case.BACKENDS,
        default="numpy",
        help="how the model is built: 'numpy' (default) from the architecture plan, 'torch' from the torch.nn module",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed of the initial weights (default 0)")
    parser.add_argument("--classes", type=int, default=None, help="number of classes (default: mobilenet 10, lstm and gru 4)")
    parser.add_argument("--weights", default=None, help="state dictionary (.npz) to start from instead of seeded weights")
    parser.add_argument(
        "--init",
        choices=case.INITS,
        default="numpy",
        help="where new weights come from: the seeded numpy initialisation (default), or PyTorch's own "
        "initialisation of the torch.nn module (needs PyTorch)",
    )

    mobilenet = parser.add_argument_group("mobilenet")
    mobilenet.add_argument("--variant", choices=arch.MOBILENET_VARIANTS, default=None, help="v1 (default), v2 or v3 (MobileNetV3-Small)")
    mobilenet.add_argument("--width", type=float, default=None, help="width multiplier (default 0.25)")
    mobilenet.add_argument("--input-size", type=int, default=None, help="height and width of the image (default 32)")

    recurrent = parser.add_argument_group("lstm, gru")
    recurrent.add_argument("--hidden-size", type=int, default=None, help="hidden size (default 16)")
    recurrent.add_argument("--seq-len", type=int, default=None, help="time steps per sample (default 16)")
    recurrent.add_argument("--features", type=int, default=None, help="values per time step (default 4)")
    recurrent.add_argument("--num-layers", type=int, default=None, help="stacked recurrent layers (default 1)")
    recurrent.add_argument("--dense-layers", type=int, default=None, help="hidden Linear + ReLU layers before the classifier (default 0)")

    data = parser.add_argument_group("data set")
    data.add_argument("--train-samples", type=int, default=None, help="size of the train split (default: mobilenet 128, lstm and gru 256)")
    data.add_argument("--eval-samples", type=int, default=None, help="size of the evaluation split (default: mobilenet 64, lstm and gru 128)")
    data.add_argument("--data-seed", type=int, default=0, help="seed of the data set (default 0)")

    plan = parser.add_argument_group("recipe (defaults depend on the architecture, see README.md)")
    plan.add_argument("--recipe", default=None, help="recipe file (JSON); the options below override its fields")
    plan.add_argument("--mode", choices=sorted(recipe.MODES), default=None)
    plan.add_argument("--loss", choices=sorted(recipe.LOSSES), default=None)
    plan.add_argument("--optimizer", choices=sorted(recipe.OPTIMIZERS), default=None)
    plan.add_argument("--learning-rate", type=float, default=None)
    plan.add_argument("--momentum", type=float, default=None)
    plan.add_argument("--micro-batch-size", type=int, default=None)
    plan.add_argument("--steps", type=int, default=None)
    plan.add_argument("--sample-order", choices=recipe.SAMPLE_ORDERS, default=None)
    plan.add_argument("--shuffle-seed", type=int, default=None)
    plan.add_argument("--bptt-window", type=int, default=None)
    plan.add_argument("--gradient-clip-norm", type=float, default=None)
    plan.add_argument(
        "--data-type",
        choices=("fp32", "int8"),
        default=None,
        help="fp32 (default), or int8 for a mobilenet: the model is quantised with scales of its own, the device "
        "evaluates with inference_u8 and trains the classifier with train_sample_u8",
    )

    parser.add_argument(
        "--planner",
        default=None,
        help="path of edgeist-train-compare; its memory plan for the case is added to the manifest",
    )
    return parser


RECIPE_OPTIONS = (
    "mode",
    "loss",
    "optimizer",
    "learning_rate",
    "momentum",
    "micro_batch_size",
    "steps",
    "sample_order",
    "shuffle_seed",
    "bptt_window",
    "gradient_clip_norm",
)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = arch.default_config(
            args.arch,
            seed=args.seed,
            classes=args.classes,
            variant=args.variant,
            width=args.width,
            input_size=args.input_size,
            hidden_size=args.hidden_size,
            seq_len=args.seq_len,
            features=args.features,
            num_layers=args.num_layers,
            dense_layers=args.dense_layers,
        )
        overrides = {}
        if args.recipe is not None:
            with open(args.recipe, encoding="utf-8") as handle:
                overrides = recipe.from_json(handle.read(), config).to_dict()
        overrides.update({name: getattr(args, name) for name in RECIPE_OPTIONS if getattr(args, name) is not None})
        if args.data_type is not None:
            overrides.update(inference_data_type=args.data_type, training_data_type=args.data_type)
        manifest = case.export_case(
            args.out,
            config,
            overrides,
            backend=args.backend,
            train_count=args.train_samples,
            eval_count=args.eval_samples,
            data_seed=args.data_seed,
            weights=args.weights,
            planner=args.planner,
            init=args.init,
        )
    except ImportError as error:
        print(f"error: --backend torch and --init torch need PyTorch ({error}); the defaults export the same case without it", file=sys.stderr)
        return 1
    except (arch.ArchError, recipe.RecipeError, DatasetError, case.CaseError, GraphError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    print(case.summary(manifest, args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
