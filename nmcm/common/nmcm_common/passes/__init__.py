"""Passes on the framework-neutral model representation.

Every pass returns a new graph and a list of log lines; none of them modifies
its input. :mod:`nmcm_common.passes.verify` checks a pass against the numpy
reference executor.
"""

from nmcm_common.passes.fold_batchnorm import fold_batchnorm
from nmcm_common.passes.fuse_activations import HARDSWISH_MODES, fuse_activations
from nmcm_common.passes.quantize import (
    CONV_WEIGHT_SCALE_MODES,
    SCALE_PRESERVING_KINDS,
    U8_INPUT_ZERO_POINT,
    U8Input,
    affine_parameters,
    calibrate,
    fold_input_normalization,
    normalize_input,
    quantize_weights,
    verify_quantized,
)
from nmcm_common.passes.split_recurrent import split_stacked_recurrent
from nmcm_common.passes.verify import (
    EXACT_RTOL,
    FOLD_ATOL,
    FOLD_RTOL,
    Verification,
    VerificationError,
    compare_outputs,
    default_verification_inputs,
    verify_equivalent,
)

__all__ = [
    "CONV_WEIGHT_SCALE_MODES",
    "EXACT_RTOL",
    "FOLD_ATOL",
    "FOLD_RTOL",
    "HARDSWISH_MODES",
    "SCALE_PRESERVING_KINDS",
    "U8Input",
    "U8_INPUT_ZERO_POINT",
    "Verification",
    "VerificationError",
    "affine_parameters",
    "calibrate",
    "compare_outputs",
    "default_verification_inputs",
    "fold_batchnorm",
    "fold_input_normalization",
    "fuse_activations",
    "normalize_input",
    "quantize_weights",
    "split_stacked_recurrent",
    "verify_equivalent",
    "verify_quantized",
]
