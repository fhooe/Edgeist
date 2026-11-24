"""Checks that a pass did not change what the model computes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from nmcm_common.executor.reference import run_graph
from nmcm_common.ir.graph import Graph, GraphError

#: Tolerance of passes that rewrite parameters (BatchNorm and input-normalisation folding), for a
#: float64 evaluation: ``|difference| <= FOLD_ATOL + FOLD_RTOL * max|reference|``. It covers the
#: rounding of the rewritten parameters to float32.
FOLD_RTOL = 1.0e-5
FOLD_ATOL = 1.0e-6

#: Tolerance of passes that only rewire the graph (activation fusion, recurrent splitting):
#: ``|difference| <= EXACT_RTOL * max|reference|``. They agree exactly.
EXACT_RTOL = 1.0e-12


class VerificationError(GraphError):
    """Outputs before and after a pass differ by more than the stated tolerance."""


@dataclass
class Verification:
    """Result of one comparison."""

    what: str
    max_abs_error: float
    tolerance: float
    samples: int

    def line(self) -> str:
        return (
            f"{self.what}: max |difference| = {self.max_abs_error:.3e} on {self.samples} sample(s), "
            f"tolerance {self.tolerance:.3e}"
        )


def default_verification_inputs(graph: Graph, samples: int = 4, seed: int = 0) -> np.ndarray:
    """Deterministic standard-normal inputs for a graph, used when no calibration data is given."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((samples,) + graph.input_shape).astype(np.float32)


def compare_outputs(what: str, reference: Any, candidate: Any, rtol: float, atol: float, samples: int) -> Verification:
    """Raises :class:`VerificationError` unless ``|candidate - reference| <= atol + rtol * max|reference|``."""
    reference = np.asarray(reference, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)
    if reference.shape != candidate.shape:
        raise VerificationError(f"{what}: output shape changed from {reference.shape} to {candidate.shape}")
    error = float(np.max(np.abs(candidate - reference))) if reference.size else 0.0
    tolerance = float(atol + rtol * (np.max(np.abs(reference)) if reference.size else 0.0))
    result = Verification(what, error, tolerance, samples)
    if not error <= tolerance:
        raise VerificationError(result.line() + " -- the pass changed the model output")
    return result


def verify_equivalent(
    what: str, before: Graph, after: Graph, inputs: Any, rtol: float = FOLD_RTOL, atol: float = FOLD_ATOL
) -> Verification:
    """Runs both graphs in float64 on ``inputs`` and compares the model outputs.

    The default tolerance covers float32 rounding of rewritten parameters
    (BatchNorm folding); pure rewiring passes agree exactly.
    """
    x = np.asarray(inputs, dtype=np.float64)
    reference = run_graph(before, x, np.float64)
    candidate = run_graph(after, x, np.float64)
    samples = 1 if tuple(x.shape) == before.input_shape else int(x.shape[0])
    return compare_outputs(what, reference, candidate, rtol, atol, samples)
