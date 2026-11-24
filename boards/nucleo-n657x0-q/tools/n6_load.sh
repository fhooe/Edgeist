#!/bin/sh
# Loads a firmware image into the AXI SRAM of the NUCLEO-N657X0-Q and starts it (development
# boot: BOOT1 on 2-3, then press RESET once so that the boot ROM waits for the debugger).
#
#   boards/nucleo-n657x0-q/tools/n6_load.sh build/nucleo-n657x0-q-release/boards/nucleo-n657x0-q/edgeist-nucleo-n657x0-q.elf
#
# N6_PROBE selects the STLINK by serial number when several are connected.
# OPENOCD selects the OpenOCD executable (default: openocd); it must be STMicroelectronics'
# OpenOCD (stlink-dap with DAP direct).
set -e
elf=$(realpath "$1")
here=$(dirname "$(realpath "$0")")
"${OPENOCD:-openocd}" -f "$here/n6_ram.cfg" -c "n6_run $elf"
