#!/usr/bin/env bash
# Runs ESP-IDF's idf.py for one ESP-IDF board: sets up the ESP-IDF environment and passes the
# project (boards/<board>) and the build directory (build/<board> of the repository).
#
#   boards/common/tools/esp_idf.sh <board> build
#   boards/common/tools/esp_idf.sh <board> -p <port> flash
#   boards/common/tools/esp_idf.sh <board> -D EDGEIST_BOARD_APP=train_compare -D EDGEIST_BOARD_CASE_DIR=... build
#
# Every ESP-IDF board has a tools/idf.sh that calls this with its name.
# IDF_PATH: the ESP-IDF to use (default ~/esp/esp-idf-v6.1.1, set up with its install.sh for the
# chip of the board). EDGEIST_ESP_BUILD_DIR: another build directory, e.g. one per cluster node
# (EDGEIST_ESP32_BUILD_DIR, its older name, works as well).
set -euo pipefail
if [ $# -lt 1 ]; then
    echo "usage: $0 <board under boards/> <idf.py arguments>" >&2
    exit 2
fi
board=$1
shift
root=$(cd "$(dirname "$0")/../../.." && pwd)
board_dir=$root/boards/$board
if [ ! -f "$board_dir/sdkconfig.defaults" ]; then
    echo "boards/$board is not an ESP-IDF board (no sdkconfig.defaults)" >&2
    exit 1
fi
IDF_PATH=${IDF_PATH:-$HOME/esp/esp-idf-v6.1.1}
build_dir=${EDGEIST_ESP_BUILD_DIR:-${EDGEIST_ESP32_BUILD_DIR:-$root/build/$board}}
if [ ! -f "$IDF_PATH/export.sh" ]; then
    echo "ESP-IDF not found in $IDF_PATH: set IDF_PATH (see boards/$board/README.md)" >&2
    exit 1
fi
# export.sh reports what it sets up; only its errors matter here.
# shellcheck disable=SC1091
. "$IDF_PATH/export.sh" > /dev/null
# export.sh puts only the tools of the chips chosen with install.sh on the PATH. A compiler that
# was installed on its own (idf_tools.py install riscv32-esp-elf, for the ESP32-C6 without the
# debugger that install.sh esp32c6 adds) is added here, the newest version of each.
tools_root=${IDF_TOOLS_PATH:-$HOME/.espressif}/tools
for compiler in riscv32-esp-elf xtensa-esp-elf; do
    bin=$(ls -d "$tools_root/$compiler"/*/"$compiler"/bin 2>/dev/null | sort -V | tail -n 1 || true)
    if [ -n "$bin" ] && [[ ":$PATH:" != *":$bin:"* ]]; then
        PATH=$PATH:$bin
    fi
done
export PATH
exec idf.py -C "$board_dir" -B "$build_dir" "$@"
