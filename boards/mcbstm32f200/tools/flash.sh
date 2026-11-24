#!/bin/sh
# Programs the Keil MCBSTM32F200 and starts the firmware.
#
#   boards/mcbstm32f200/tools/flash.sh <firmware.elf>
#   e.g.  boards/mcbstm32f200/tools/flash.sh build/mcbstm32f200-release/boards/mcbstm32f200/edgeist-mcbstm32f200.elf
#
# OPENOCD selects the OpenOCD executable (default: openocd), MCB_PROBE the adapter's serial
# number when several Keil adapters are connected.
set -e
here=$(dirname "$(realpath "$0")")
"${OPENOCD:-openocd}" -f "$here/mcbstm32f200.cfg" -c "program $1 verify reset exit"
