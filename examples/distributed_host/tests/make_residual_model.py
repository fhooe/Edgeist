#!/usr/bin/env python3
"""Writes a small model with a skip connection for the distributed demo (needs numpy).

    make_residual_model.py <output directory>

    0 Linear(784, 16)   1 Linear(16, 16)   2 ReLU   3 Linear(16, 16)   4 Add(0, 3)
    5 Linear(16, 10)    6 Softmax

The skip from layer 0 to the Add in layer 4 leaves three places where the model can be cut
into partitions: in front of the layers 1, 5 and 6. An even division of the seven layers
among three nodes (boundaries 2 and 4) would cut through the skip.
"""

import os
import sys

REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
for package in ("common", "parser"):
    sys.path.insert(0, os.path.join(REPO_DIR, "nmcm", package))

import numpy as np  # noqa: E402
from nmcm_common.export import export_graph, write_outputs  # noqa: E402
from nmcm_common.ir import MODEL_INPUT, Graph  # noqa: E402


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    rng = np.random.default_rng(1)

    def weights(rows: int, columns: int) -> np.ndarray:
        limit = np.sqrt(6.0 / (rows + columns))
        return rng.uniform(-limit, limit, (rows, columns)).astype(np.float32)

    graph = Graph((784,))
    stem = graph.linear(MODEL_INPUT, weights(16, 784), np.zeros(16))
    index = graph.linear(stem, weights(16, 16), np.zeros(16))
    index = graph.activation("ReLU", index)
    index = graph.linear(index, weights(16, 16), np.zeros(16))
    index = graph.add(stem, index)
    index = graph.linear(index, weights(10, 16), np.zeros(10))
    graph.softmax(index)
    result = export_graph(graph)
    written = write_outputs(result, sys.argv[1], header_out_dir=None, write_json=False)
    print("Wrote " + " and ".join(written))
    return 0


if __name__ == "__main__":
    sys.exit(main())
