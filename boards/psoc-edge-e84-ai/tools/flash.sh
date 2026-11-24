#!/bin/sh
# Writes images into the QSPI flash of the PSOC Edge E84 AI Kit through its KitProg3:
#   boards/psoc-edge-e84-ai/tools/flash.sh <image.hex> [<image.hex> ...]
#   e.g.  boards/psoc-edge-e84-ai/tools/flash.sh build/psoc-edge-e84-ai-release/boards/psoc-edge-e84-ai/starter/edgeist-psoc-edge-starter.hex \
#                                                build/psoc-edge-e84-ai-release/boards/psoc-edge-e84-ai/edgeist-psoc-edge-e84-ai.hex
# Every .hex carries its own addresses (the starter 0x60100000, the firmware 0x60400000; see
# README.md). Afterwards the chip is reset and runs.
#
# Needs the OpenOCD of Infineon's ModusToolbox Programming Tools (it knows the PSOC Edge and has the
# flash loader of the QSPI flash). MTB_PROGTOOLS selects its directory (default:
# /opt/Tools/ModusToolboxProgtools-1.9). With several KitProg3 connected, KITPROG3_SERIAL selects
# this board's by serial number.
set -e
progtools=${MTB_PROGTOOLS:-/opt/Tools/ModusToolboxProgtools-1.9}
openocd="$progtools/openocd/bin/openocd"
scripts="$progtools/openocd/scripts"
if [ "$#" -eq 0 ]; then
    echo "usage: $0 <image.hex> [<image.hex> ...]" >&2
    exit 2
fi
program=""
for image in "$@"; do
    program="$program program $(realpath "$image") verify;"
done
serial=""
if [ -n "${KITPROG3_SERIAL:-}" ]; then serial="adapter serial $KITPROG3_SERIAL"; fi
# The QSPI flash: 64 MiB at 0x60000000, 256-byte pages, 256 KiB sectors.
"$openocd" -s "$scripts" -f interface/kitprog3.cfg -c "$serial" \
    -c "set SMIF_BANKS {1 {addr 0x60000000 size 0x4000000 psize 0x100 esize 0x40000}}" \
    -f target/infineon/pse84xgxs2.cfg -c "init; reset init;$program reset run; shutdown"
