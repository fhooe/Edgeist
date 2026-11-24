#!/bin/sh
# Writes the NUCLEO-N657X0-Q firmware to the external flash for boot from flash:
#   0x70000000  boot loader (loader/), signed with ST's signing tool (FSBL header)
#   0x70100000  firmware image (tools/n6_image.py)
#
#   boards/nucleo-n657x0-q/tools/n6_flash.sh <build directory of the board>
#   e.g.  boards/nucleo-n657x0-q/tools/n6_flash.sh build/nucleo-n657x0-q-release/boards/nucleo-n657x0-q
#
# 1. Board in development boot (BOOT1 2-3), RESET pressed: then the flash can be written.
# 2. Run this script.
# 3. Boot from flash: BOOT0 1-2 and BOOT1 1-2, then unplug USB and plug it in again. (Not
#    RESET: right after programming, the flash chip is still in the mode the programmer's
#    external loader left, and the boot loader cannot read it until a power cycle. Later RESETs
#    are fine.)
#
# Needs STM32CubeProgrammer (STM32_SigningTool_CLI, STM32_Programmer_CLI and its external
# loader for the NUCLEO-N657X0-Q). CUBEPROG selects its directory
# (default: ~/STMicroelectronics/STM32Cube/STM32CubeProgrammer). Writing the flash only works
# in development boot and with no firmware running: the script first resets the chip into the
# waiting boot ROM with ST's OpenOCD (OPENOCD, default: openocd; tools/n6_ram.cfg).
# With several STLINKs connected, N6_PROBE selects this board's by serial number.
set -e
build=$(realpath "$1")
here=$(dirname "$(realpath "$0")")
cube=${CUBEPROG:-$HOME/STMicroelectronics/STM32Cube/STM32CubeProgrammer}
loader_bin="$build/edgeist-nucleo-n657x0-q-loader.bin"
firmware_bin="$build/edgeist-nucleo-n657x0-q.bin"
signed="$build/edgeist-nucleo-n657x0-q-loader-trusted.bin"
image="$build/edgeist-nucleo-n657x0-q.img"

rm -f "${signed:?}" # the signing tool writes it read-only
"$cube/bin/STM32_SigningTool_CLI" -bin "$loader_bin" -nk -of 0x80000000 -t fsbl -o "$signed" -hv 2.3 -align -s < /dev/null
python3 "$here/n6_image.py" "$firmware_bin" "$image"
"${OPENOCD:-openocd}" -f "$here/n6_ram.cfg" -c "init" -c "n6_reset_to_rom" -c "resume" -c "shutdown"
probe=""
if [ -n "${N6_PROBE:-}" ]; then probe="sn=$N6_PROBE"; fi
# shellcheck disable=SC2086 # $probe is empty or one word
"$cube/bin/STM32_Programmer_CLI" -c port=SWD mode=HOTPLUG $probe -el "$cube/bin/ExternalLoader/MX25UM51245G_STM32N6570-NUCLEO.stldr" \
    -w "$signed" 0x70000000 -w "$image" 0x70100000 -v
