#!/usr/bin/env bash
# Print the legacy parity digests of the runtime of a commit (doc/testing.md).
#
#   tools/record_legacy_parity.sh <commit> [build type] > digests.txt
#
# Checks <commit> out into a temporary git worktree, builds its runtime library and
# tests/legacy_parity_probe.cpp of the current tree against it (tests/legacy_parity), writes
# the layout-2 models with tools/make_legacy_models.py and runs the probe on them and on
# the MNIST example of the current tree. tests/legacy_parity_digests.txt is the output for
# c31c625, the state published before version 2.1.0:
#
#   tools/record_legacy_parity.sh c31c625 > tests/legacy_parity_digests.txt
#
# The build type (default Release) does not change the digests; the test runs in every
# preset. WORK=<dir> keeps the build in <dir> instead of a temporary directory.
set -euo pipefail
commit="${1:?usage: tools/record_legacy_parity.sh <commit> [build type]}"
build_type="${2:-Release}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
work="${WORK:-$(mktemp -d)}"
mkdir -p "$work"
checkout="$work/checkout"
cleanup() {
    git -C "$root" worktree remove --force "$checkout" >/dev/null 2>&1 || true
    if [ -z "${WORK:-}" ]; then rm -rf "$work"; fi
}
trap cleanup EXIT
git -C "$root" worktree add --detach "$checkout" "$commit" >&2
cmake -S "$root/tests/legacy_parity" -B "$work/build" -G Ninja -DEDGEIST_ROOT="$checkout" -DCMAKE_BUILD_TYPE="$build_type" >&2
cmake --build "$work/build" >&2
python3 "$root/tools/make_legacy_models.py" --out "$work/models"
echo "# Legacy parity digests: output of tests/legacy_parity_probe.cpp linked against the runtime of"
echo "# commit $(git -C "$root" rev-parse --short=7 "$commit"), recorded with tools/record_legacy_parity.sh (doc/testing.md)."
echo "# $("${CXX:-c++}" --version | head -1), $build_type, $(uname -m), $(ldd --version 2>/dev/null | head -1)"
"$work/build/legacy_parity_probe" --models "$work/models" --mnist "$root/examples/mnist_training"
