"""Train on the PC and on the device, then compare (``examples/train_compare``).

The package holds everything the three command line scripts next to it share:

==================  ==========================================================================
``arch``            the three architectures as data: layer plan, seeded initial weights,
                    exporter graph (numpy only)
``torch_models``    the same architectures as ``torch.nn`` modules (needs PyTorch)
``dataset``         deterministic data sets and their binary file format
``recipe``          the training recipe: JSON for people, a packed file for the device
``numpy_backend``   PC training in plain numpy (float32): linear head, LSTM and GRU with BPTT
``torch_backend``   PC training with PyTorch (thin; needs PyTorch)
``case``            export of a case directory: model, weights, data set, recipe, manifest
``result``          the PC result file
``device_log``      parser of the device program's text log
``comparison``      PC result against device log
==================  ==========================================================================

Importing the package puts the exporter (``nmcm``) of this checkout on ``sys.path`` and never
imports ``torch``. ``README.md`` in the directory above is the reference for the workflow.
"""

from __future__ import annotations

import os
import sys

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
EXAMPLE_DIR = os.path.dirname(PACKAGE_DIR)
REPO_DIR = os.path.dirname(os.path.dirname(EXAMPLE_DIR))

for _package in ("common", "parser", "checker"):
    _path = os.path.join(REPO_DIR, "nmcm", _package)
    if _path not in sys.path:
        sys.path.insert(0, _path)

__all__ = ["EXAMPLE_DIR", "PACKAGE_DIR", "REPO_DIR"]
