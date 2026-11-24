"""Compares a graph built by a front end with the PyTorch model it came from.

This catches what a front end cannot see or got wrong (for the hook front end:
operations outside of modules). ``torch`` is imported when
:func:`verify_against_torch` is called.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from nmcm_common.executor.reference import run_graph
from nmcm_common.ir.graph import Graph, UnsupportedError
from nmcm_common.passes.verify import Verification, compare_outputs


def verify_against_torch(
    model: Any,
    graph: Graph,
    samples: int = 2,
    seed: int = 0,
    batch_dim: int = 0,
    rtol: float = 1.0e-4,
    atol: float = 1.0e-5,
) -> Verification:
    """Runs ``model`` (evaluation mode) and the numpy reference executor on the same random inputs.

    ``batch_dim`` is the position of the batch dimension in the model input (1
    for time-major recurrent models). Raises
    :class:`~nmcm_common.passes.verify.VerificationError` if the outputs differ
    by more than ``atol + rtol * max|torch output|``.
    """
    import torch  # pylint: disable=import-outside-toplevel

    rng = np.random.default_rng(seed)
    inputs = rng.standard_normal((samples,) + graph.input_shape).astype(np.float32)
    tensor = torch.from_numpy(np.ascontiguousarray(np.moveaxis(inputs, 0, batch_dim)))
    parameter = next(model.parameters(), None)
    if parameter is not None:
        tensor = tensor.to(device=parameter.device, dtype=parameter.dtype)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            result = model(tensor)
    finally:
        model.train(was_training)
    if isinstance(result, (tuple, list)) and len(result) == 1:
        result = result[0]
    if not hasattr(result, "detach"):
        raise UnsupportedError("the model does not return a single tensor")
    expected = result.detach().cpu().numpy().astype(np.float64)
    candidate = run_graph(graph, inputs, np.float32)
    if expected.shape != candidate.shape and batch_dim != 0 and expected.ndim > batch_dim:
        expected = np.moveaxis(expected, batch_dim, 0)
    return compare_outputs("front end against PyTorch", expected, candidate, rtol, atol, samples)
