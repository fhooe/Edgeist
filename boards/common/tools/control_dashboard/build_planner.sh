#!/usr/bin/env bash
# Builds edgeist-plan-model (plan_model.cpp) against the host build of this repository: the
# runtime's and the distributed layer's static libraries and the compile flags of that build.
#
#   boards/common/tools/control_dashboard/build_planner.sh            # -> build/control_dashboard/bin/edgeist-plan-model
#   EDGEIST_HOST_BUILD=build/host-debug boards/common/tools/control_dashboard/build_planner.sh
#
# The host build must exist (cmake --preset host-release && cmake --build --preset host-release);
# control_dashboard.py runs this script itself when the program is missing or older than its
# sources or the libraries.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "${here}/../../../.." && pwd)"
host_build="${EDGEIST_HOST_BUILD:-${root}/build/host-release}"
case "${host_build}" in /*) ;; *) host_build="${root}/${host_build}" ;; esac
out_dir="${EDGEIST_PLANNER_DIR:-${root}/build/control_dashboard/bin}"
cxx="${CXX:-c++}"

runtime_lib="${host_build}/runtime/libedgeist_runtime.a"
distributed_lib="${host_build}/distributed/libedgeist_distributed.a"
for lib in "${runtime_lib}" "${distributed_lib}"; do
    if [[ ! -f "${lib}" ]]; then
        echo "build_planner.sh: ${lib} is missing; build the host first: cmake --preset host-release && cmake --build --preset host-release" >&2
        exit 1
    fi
done

# The definitions of the host build (EDGEIST_ENABLE_TRAINING, EDGEIST_DETERMINISTIC_MATH): the
# headers must see what the libraries were compiled with.
cache="${host_build}/CMakeCache.txt"
training=1
deterministic=1
if [[ -f "${cache}" ]]; then
    grep -q '^EDGEIST_ENABLE_TRAINING:BOOL=OFF' "${cache}" && training=0
    grep -q '^EDGEIST_DETERMINISTIC_MATH:BOOL=OFF' "${cache}" && deterministic=0
fi

mkdir -p "${out_dir}"
"${cxx}" -std=c++20 -O2 -Wall -Wextra -ffp-contract=off -fno-fast-math \
    -DEDGEIST_ENABLE_TRAINING="${training}" -DEDGEIST_DETERMINISTIC_MATH="${deterministic}" \
    -I"${root}/runtime/include" -I"${root}/distributed/include" \
    "${here}/plan_model.cpp" "${distributed_lib}" "${runtime_lib}" \
    -o "${out_dir}/edgeist-plan-model.tmp"
mv "${out_dir}/edgeist-plan-model.tmp" "${out_dir}/edgeist-plan-model"
echo "built ${out_dir}/edgeist-plan-model (libraries of ${host_build})"
