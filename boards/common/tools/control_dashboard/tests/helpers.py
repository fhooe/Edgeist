"""What the tests of the control dashboard share: paths, the planner, skipping without a host build."""

from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True

# The lab files as the repository has them: not with the probe serials and addresses that a
# lab.local.json of this PC lays over them (boards/common/tools/lab_file.py).
os.environ["EDGEIST_LAB_LOCAL"] = ""

TESTS = os.path.dirname(os.path.abspath(__file__))
HERE = os.path.dirname(TESTS)
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

HOST_BUILD = os.environ.get("EDGEIST_HOST_BUILD", os.path.join(ROOT, "build", "host-release"))
TRAIN_COMPARE = os.path.join(HOST_BUILD, "examples", "train_compare", "edgeist-train-compare")
MAKE_MLP = os.path.join(HOST_BUILD, "examples", "distributed_host", "edgeist-make-mlp-model")
HAVE_HOST_BUILD = os.path.exists(os.path.join(HOST_BUILD, "runtime", "libedgeist_runtime.a"))
SKIP_REASON = f"no host build in {HOST_BUILD} (cmake --preset host-release && cmake --build --preset host-release)"

#: The tiny MNIST model of examples/mnist_tiny: 4 layers, 3 valid cuts, layout 3.
TINY_MODEL = os.path.join(ROOT, "examples", "mnist_tiny", "model.hex")
TINY_TRAINABLE = os.path.join(ROOT, "examples", "mnist_tiny", "model_trainable.hex")


def planner():
    """The planner of the dashboard, built (when needed) against the host build."""
    import control_dashboard  # noqa: PLC0415

    plan = control_dashboard.Planner(HOST_BUILD, os.path.join(ROOT, "build", "control_dashboard", "bin"))
    plan.ensure()
    return plan


def case_dirs() -> list[str]:
    """The cases of examples/train_compare/cluster_test.py runs in build/ that have a recipe (the known cases)."""
    found = []
    for pattern_root in ("cluster_tests", "cluster_tests_2026-11-23"):
        base = os.path.join(ROOT, "build", pattern_root)
        if not os.path.isdir(base):
            continue
        for scenario in sorted(os.listdir(base)):
            case = os.path.join(base, scenario, "case")
            if all(os.path.exists(os.path.join(case, name)) for name in ("model.hex", "model_trainable.hex", "recipe.json", "recipe.bin")):
                found.append(case)
    return found
