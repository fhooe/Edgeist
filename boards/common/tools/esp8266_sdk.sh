#!/usr/bin/env bash
# Builds and flashes a board on the ESP8266 RTOS SDK (v3.4): what boards/common/tools/esp_idf.sh
# does with idf.py for the ESP-IDF boards. The SDK's own idf.py stops when the Python packages are
# newer than its requirements.txt allows (pyparsing below 2.4, of 2019), although the build runs
# with the newer ones. So this script runs CMake and Ninja itself, with the Python environment of
# ESP-IDF (pyelftools, pyparsing, esptool), and flashes with ESP-IDF's esptool, which still knows
# the ESP8266.
#
#   boards/common/tools/esp8266_sdk.sh <board> [options] [action ...]
#     actions:  build (the default), flash (builds first), size, erase-flash, fullclean
#     options:  -D <VARIABLE>=<value>   CMake cache entry, e.g. -D EDGEIST_BOARD_APP=train_compare
#               -p <port>               serial port for flash and erase-flash (default $ESP_PORT or /dev/ttyUSB0)
#               -b <baud>               baud rate of the download (default 460800)
#
# Every ESP8266 board has a tools/sdk.sh that calls this with its name. Environment:
#   IDF_PATH               the ESP8266 RTOS SDK (default ~/esp/ESP8266_RTOS_SDK-v3.4)
#   EDGEIST_LX106_TOOLCHAIN  directory of its compiler xtensa-lx106-elf (GCC 8.4.0, esp-2020r3;
#                          default ~/esp/xtensa-lx106-elf-gcc8_4_0-esp-2020r3/xtensa-lx106-elf;
#                          not needed when the compiler is on the PATH)
#   EDGEIST_ESP_PYTHON     the Python with the packages above (default: the newest Python
#                          environment of ESP-IDF in ~/.espressif/python_env)
#   EDGEIST_ESP_BUILD_DIR  another build directory (default build/<board> of the repository)
set -euo pipefail
if [ $# -lt 1 ]; then
    echo "usage: $0 <board under boards/> [-D VAR=value] [-p port] [-b baud] [build|flash|size|erase-flash|fullclean ...]" >&2
    exit 2
fi
board=$1
shift
root=$(cd "$(dirname "$0")/../../.." && pwd)
board_dir=$root/boards/$board
if [ ! -f "$board_dir/sdkconfig.defaults" ]; then
    echo "boards/$board is not a board on an Espressif SDK (no sdkconfig.defaults)" >&2
    exit 1
fi
build_dir=${EDGEIST_ESP_BUILD_DIR:-$root/build/$board}

defines=()
actions=()
port=${ESP_PORT:-/dev/ttyUSB0}
baud=460800
while [ $# -gt 0 ]; do
    case $1 in
    -D) defines+=("-D$2"); shift 2 ;;
    -D*) defines+=("$1"); shift ;;
    -p) port=$2; shift 2 ;;
    -b) baud=$2; shift 2 ;;
    build | flash | size | erase-flash | fullclean) actions+=("$1"); shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[ ${#actions[@]} -gt 0 ] || actions=(build)

export IDF_PATH=${IDF_PATH:-$HOME/esp/ESP8266_RTOS_SDK-v3.4}
if [ ! -f "$IDF_PATH/tools/cmake/project.cmake" ] || [ ! -d "$IDF_PATH/components/esp8266" ]; then
    echo "ESP8266 RTOS SDK not found in $IDF_PATH: set IDF_PATH (see boards/$board/README.md)" >&2
    exit 1
fi
toolchain=${EDGEIST_LX106_TOOLCHAIN:-$HOME/esp/xtensa-lx106-elf-gcc8_4_0-esp-2020r3/xtensa-lx106-elf}
if [ -x "$toolchain/bin/xtensa-lx106-elf-gcc" ]; then
    PATH=$toolchain/bin:$PATH
elif ! command -v xtensa-lx106-elf-gcc > /dev/null; then
    echo "xtensa-lx106-elf-gcc not found: set EDGEIST_LX106_TOOLCHAIN (see boards/$board/README.md)" >&2
    exit 1
fi
python=${EDGEIST_ESP_PYTHON:-$(ls -d "${IDF_TOOLS_PATH:-$HOME/.espressif}"/python_env/idf*_env/bin/python 2>/dev/null | sort -V | tail -n 1 || true)}
if [ -z "$python" ] || ! "$python" -c "import elftools, pyparsing, esptool" 2> /dev/null; then
    echo "no Python with pyelftools, pyparsing and esptool: set EDGEIST_ESP_PYTHON (ESP-IDF's Python environment has them)" >&2
    exit 1
fi
# The SDK's CMake files and its bootloader build call "python": the one of this environment.
PATH=$(dirname "$python"):$PATH
export PATH

configure() {
    if [ ! -f "$build_dir/build.ninja" ] || [ ${#defines[@]} -gt 0 ]; then
        cmake -G Ninja -S "$board_dir" -B "$build_dir" -Wno-dev -DPYTHON="$python" -DPYTHON_DEPS_CHECKED=1 -DESP_PLATFORM=1 \
            -DIDF_TARGET=esp8266 "${defines[@]}"
    fi
}

esptool() {
    "$python" -m esptool --chip esp8266 -p "$port" "$@"
}

for action in "${actions[@]}"; do
    case $action in
    build)
        configure
        cmake --build "$build_dir"
        ;;
    flash)
        configure
        cmake --build "$build_dir"
        # The images and their offsets as the build lists them (flasher_args.json).
        mapfile -t flash_args < <("$python" - "$build_dir/flasher_args.json" <<'EOF'
import json, sys
with open(sys.argv[1], encoding="utf-8") as handle:
    args = json.load(handle)
settings = args["flash_settings"]
print("--flash-mode"); print(settings["flash_mode"])
print("--flash-freq"); print(settings["flash_freq"])
print("--flash-size"); print(settings["flash_size"])
for offset, path in sorted(args["flash_files"].items(), key=lambda item: int(item[0], 16)):
    print(offset); print(path)
EOF
        )
        (cd "$build_dir" && esptool -b "$baud" --before default-reset --after hard-reset write-flash "${flash_args[@]}")
        ;;
    size)
        configure
        cmake --build "$build_dir"
        map=$(ls "$build_dir"/*.map | head -n 1)
        "$python" "$IDF_PATH/tools/idf_size.py" "$map"
        ;;
    erase-flash)
        esptool -b "$baud" erase-flash
        ;;
    fullclean)
        if [ -f "$build_dir/CMakeCache.txt" ]; then
            rm -rf "$build_dir"
            echo "removed $build_dir"
        fi
        ;;
    esac
done
