#!/usr/bin/env bash
# Configure, build and test every host preset of this checkout and print one
# summary line per preset. Exit status is non-zero if any preset fails to
# build, has a failing test, or (with STRICT_WARNINGS=1) prints a warning.
#
#   tools/run_host_presets.sh                 # all five presets
#   PRESETS="host-debug asan" tools/run_host_presets.sh
#   JOBS=4 tools/run_host_presets.sh
set -u
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root" || exit 1
logs="$root/build/logs"
mkdir -p "$logs"
jobs="${JOBS:-2}"
status=0
for p in ${PRESETS:-host-debug host-release asan ubsan inference-only}; do
    if cmake --preset "$p" >"$logs/configure_$p.log" 2>&1 \
        && cmake --build --preset "$p" --parallel "$jobs" >"$logs/build_$p.log" 2>&1; then
        warnings=$(grep -c 'warning:' "$logs/build_$p.log")
        tests=$(ctest --preset "$p" 2>&1 | tee "$logs/test_$p.log" | grep -E "tests passed|tests failed|No tests" | head -1)
        echo "$p: build OK, warnings=$warnings, $tests"
        grep -q "100% tests passed" "$logs/test_$p.log" || status=1
        if [ "${STRICT_WARNINGS:-0}" = "1" ] && [ "$warnings" != "0" ]; then status=1; fi
    else
        echo "$p: BUILD FAILED (see $logs/build_$p.log)"
        grep -E "error|FAILED" "$logs/build_$p.log" "$logs/configure_$p.log" | head -20
        status=1
    fi
done
exit $status
