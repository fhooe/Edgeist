"""
===============================================================================
PyTorch Model Converter Script
-------------------------------------------------------------------------------
Author: Matthias Koehler, David Muttenthaler
Date: 24.06.2025
Python Version: 3.x
Dependencies: numpy, nmcm_common; torch only to read a PyTorch model
-------------------------------------------------------------------------------

Description:
This script converts a PyTorch model into the format of the Neural
MicroController Framework (NMCF) that the Edgeist C++ runtime loads.

    PyTorch model --front end--> model graph --passes--> writer --> files

- model.hex                         model image: headers of all layers, frozen parameters, weight scales
- model_trainable.hex               trainable image: the parameter blocks the runtime loads into RAM
- model_[types | enums | structs].h C++ header files describing the binary layout that was written
- model.json                        JSON description of what was written

Everything behind the front end works on a framework-neutral graph
(nmcm_common.ir) and runs without PyTorch; "--graph" exports such a graph from
an .npz file directly. See doc/exporter.md for the pipeline, all options and
their defaults.

===============================================================================
"""

import os
import sys
from argparse import ArgumentParser, BooleanOptionalAction

import numpy as np
from nmcm_common.export import ExportOptions, export_graph, write_outputs
from nmcm_common.ir import GraphError, load_graph
from nmcm_common.nmcf import (
    DEFAULT_LAYOUT,
    FROZEN_PLACEMENTS,
    LAYOUTS,
    PARAM_ENCODINGS,
    FormatError,
    config_layout,
    verify_config,
)
from nmcm_common.passes import CONV_WEIGHT_SCALE_MODES, HARDSWISH_MODES, U8Input
from nmcm_common.utils import ConfigParser

FRONTENDS = ("hooks", "fx")


def parse_shape(text: str) -> tuple:
    """Converts '(1,28,28)' into a tuple of int."""
    text = str(text).strip()
    if not (text.endswith(")")) or not (text.startswith("(")):
        raise ValueError("Invalid input-size format, expected something like '(1,28,28)'")
    return tuple(int(value, 10) for value in text[1:-1].split(",") if value.strip() != "")


def parse_floats(text: str) -> tuple:
    """Converts '0.485,0.456,0.406' into a tuple of float."""
    return tuple(float(value) for value in str(text).split(",") if value.strip() != "")


def build_argument_parser() -> ArgumentParser:
    parser = ArgumentParser(
        prog="nmcm_parser", description="Generates json-, hex- and header-files from a pytorch model"
    )

    source = parser.add_argument_group("model")
    source.add_argument("--model", type=str, help="path to the pytorch model (saved with torch.save(model, path))")
    source.add_argument(
        "--graph", type=str, help="path to a framework-neutral graph file (.npz) instead of --model; needs no pytorch"
    )
    source.add_argument(
        "--input_size", type=str, help="input-size of the model without the batch dimension", default="(1,28,28)"
    )
    source.add_argument(
        "--frontend",
        choices=FRONTENDS,
        default="hooks",
        help="how the pytorch model is read: 'hooks' (default) for plain sequential models, "
        "'fx' (torch.fx symbolic trace) for models with operations in forward(), skip connections, LSTM or GRU",
    )
    source.add_argument(
        "--batch_dim",
        type=int,
        default=0,
        help="position of the batch dimension in the model input, used to check the front end against "
        "pytorch (default 0; 1 for time-major recurrent models)",
    )
    source.add_argument(
        "--verify_frontend",
        action=BooleanOptionalAction,
        default=True,
        help="compare the graph with the pytorch model on random inputs (default on)",
    )

    fmt = parser.add_argument_group("format")
    fmt.add_argument(
        "--layout", type=int, choices=LAYOUTS, default=None, help=f"model format layout (default {DEFAULT_LAYOUT})"
    )
    fmt.add_argument(
        "--format_version", type=str, default=None, help="content of the version field, MM.mm.pp (default per layout)"
    )
    fmt.add_argument(
        "--config",
        type=str,
        default=None,
        help="optional config-file (.md): selects the format version and is checked against the layout tables",
    )
    fmt.add_argument(
        "--param_encoding", choices=PARAM_ENCODINGS, default="float32", help="encoding of float parameters"
    )
    fmt.add_argument(
        "--frozen_placement",
        choices=FROZEN_PLACEMENTS,
        default="trainable",
        help="where parameters with requires_grad=False are stored: 'trainable' (default) puts them into the "
        "trainable image like all others, and TrainingConfig alone decides on the device what is trained; 'model' "
        "writes them as frozen blocks into the model image, which the runtime reads in place from flash, so that "
        "the trainable image, its SRAM copy and a checkpoint hold the trainable parameters only",
    )

    passes = parser.add_argument_group("passes (each one is verified with the numpy reference executor)")
    passes.add_argument(
        "--fold_batchnorm",
        action=BooleanOptionalAction,
        default=False,
        help="fold BatchNorm into the Conv2d/Linear in front of it (default off; folded BatchNorm parameters "
        "can no longer be trained on the device)",
    )
    passes.add_argument(
        "--fuse_activations",
        action=BooleanOptionalAction,
        default=False,
        help="fuse activations into Conv2d/Linear/Add (default off; needs layout 3)",
    )
    passes.add_argument(
        "--fuse_hardswish",
        choices=HARDSWISH_MODES,
        default="frozen",
        help="'frozen' (default): fuse HardSwish only where no gradient has to pass; 'never'",
    )
    passes.add_argument(
        "--split_recurrent",
        action=BooleanOptionalAction,
        default=True,
        help="split stacked LSTM/GRU into single layers (default on; the format holds single layers only)",
    )
    passes.add_argument(
        "--freeze_all",
        action=BooleanOptionalAction,
        default=False,
        help="treat all parameters as frozen: the model is not trained on the device (default off)",
    )
    passes.add_argument(
        "--quantize",
        action=BooleanOptionalAction,
        default=False,
        help="quantise to int8 from --calibration_data (default off; needs layout 3)",
    )
    passes.add_argument(
        "--calibration_data",
        type=str,
        default=None,
        help=".npy file with inputs of shape (samples,) + input_size: model inputs, or pixel values 0..255 "
        "with --inference_u8; also used to verify the passes",
    )
    passes.add_argument(
        "--conv_weight_scales",
        choices=CONV_WEIGHT_SCALE_MODES,
        default="per-channel",
        help="weight scales of Conv2d (default per-channel); Linear always has one per layer",
    )
    passes.add_argument(
        "--quantization_tolerance",
        type=float,
        default=0.1,
        help="largest accepted int8 error of the model output as a fraction of the output range (default 0.1)",
    )
    passes.add_argument(
        "--inference_u8",
        action=BooleanOptionalAction,
        default=False,
        help="8-bit pixel input (ModelRuntime::inference_u8): input scale in pixel units, zero point -128, "
        "mean/std folded into the first layer (default off; needs --quantize)",
    )
    passes.add_argument("--u8_scale", type=float, default=1.0 / 255.0, help="pixel scale (default 1/255)")
    passes.add_argument(
        "--u8_mean", type=str, default="0", help="mean per channel after scaling, e.g. 0.485,0.456,0.406"
    )
    passes.add_argument("--u8_std", type=str, default="1", help="std per channel after scaling, e.g. 0.229,0.224,0.225")
    passes.add_argument(
        "--u8_allow_border_mismatch",
        action=BooleanOptionalAction,
        default=False,
        help="accept that a zero-padded first convolution with a non-zero mean differs at the image border",
    )
    passes.add_argument(
        "--verify",
        action=BooleanOptionalAction,
        default=True,
        help="verify every pass and the written files with the reference executor (default on)",
    )

    out = parser.add_argument_group("outputs")
    out.add_argument(
        "--header_out_dir", type=str, help="destination directory of generated header-files", default="output"
    )
    out.add_argument(
        "--hex_out_dir", type=str, help="destination directory of generated hex- (+json-) files", default="output"
    )
    out.add_argument("--headers", action=BooleanOptionalAction, default=True, help="write the C++ headers")
    out.add_argument("--json", action=BooleanOptionalAction, default=True, help="write model.json")
    out.add_argument(
        "--json_data", action=BooleanOptionalAction, default=True, help="include parameter values in model.json"
    )
    return parser


def load_model_graph(args):
    """Builds the model graph from --graph or from a pytorch model."""
    if args.graph is not None:
        return load_graph(os.path.abspath(args.graph))

    input_size = parse_shape(args.input_size)
    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            f"reading a pytorch model needs pytorch ({error}); a framework-neutral graph can be exported with --graph"
        ) from None

    # load pytorch model
    try:
        model = torch.load(os.path.abspath(args.model), weights_only=False)
    except (AttributeError, ModuleNotFoundError) as error:
        # torch.save(model, path) stores the class of the model by the name of its module.
        raise RuntimeError(
            f"{args.model} cannot be loaded: {error}. A file written with torch.save(model, path) names the class of "
            "the model by its module, and that module has to be importable here: put its directory on PYTHONPATH. "
            "A class defined in the script that saved the model belongs to '__main__' and cannot be found from "
            "another program: define it in a module of its own, or export from that script with nmcm_common "
            "(doc/exporter.md, section 1; examples/own_model/common.py)"
        ) from None

    if args.frontend == "fx":
        from nmcm_common.frontends.torch_fx import trace_fx

        graph = trace_fx(model, input_size)
    else:
        from nmcm_common.frontends.torch_hooks import trace_hooks

        graph = trace_hooks(model, input_size)

    if args.verify_frontend:
        from nmcm_common.frontends.torch_verify import verify_against_torch

        print("[INFO] " + verify_against_torch(model, graph, batch_dim=args.batch_dim).line())
    return graph


def select_layout(args):
    """Layout and version from --layout, --format_version and --config."""
    layout = args.layout
    version = args.format_version
    if args.config is not None:
        config = ConfigParser(args.config).ReadConfigfile()
        config_layout_nr, config_version = config_layout(config)
        if layout is not None and layout != config_layout_nr:
            raise FormatError(
                f"--layout {layout} contradicts the config-file, whose version '{config_version}' selects "
                f"layout {config_layout_nr}"
            )
        layout = config_layout_nr
        verify_config(config, layout)
        if version is None:
            version = config_version
    return (DEFAULT_LAYOUT if layout is None else layout), version


def main(argv=None) -> int:
    args = build_argument_parser().parse_args(argv)
    if (args.model is None) == (args.graph is None):
        print("[ERROR] exactly one of --model and --graph is required")
        return 2

    try:
        layout, version = select_layout(args)
        graph = load_model_graph(args)
        print("[INFO] Model as read:")
        print(graph.summary())

        calibration = None
        if args.calibration_data is not None:
            calibration = np.load(os.path.abspath(args.calibration_data), allow_pickle=False)

        u8_input = None
        if args.inference_u8:
            u8_input = U8Input(
                scale=args.u8_scale,
                mean=parse_floats(args.u8_mean),
                std=parse_floats(args.u8_std),
                allow_border_mismatch=args.u8_allow_border_mismatch,
            )

        options = ExportOptions(
            layout=layout,
            version=version,
            fold_batchnorm=args.fold_batchnorm,
            fuse_activations=args.fuse_activations,
            fuse_hardswish=args.fuse_hardswish,
            split_stacked_recurrent=args.split_recurrent,
            freeze_all=args.freeze_all,
            quantize=args.quantize,
            conv_weight_scales=args.conv_weight_scales,
            u8_input=u8_input,
            quantization_tolerance=args.quantization_tolerance,
            param_encoding=args.param_encoding,
            frozen_placement=args.frozen_placement,
            verify=args.verify,
        )
        result = export_graph(graph, options, calibration)
        print("[INFO] Model as exported:")
        print(result.graph.summary())
        for line in result.report().splitlines():
            print("[INFO] " + line)

        # generate outputs
        written = write_outputs(
            result, args.hex_out_dir, args.header_out_dir if args.headers else None, args.json, args.json_data
        )
        for path in written:
            print(f"[INFO] wrote {path}")
    except (GraphError, FormatError, RuntimeError, OSError, ValueError) as error:
        # GraphError covers unsupported models and failed verifications.
        print(f"[ERROR] {error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
