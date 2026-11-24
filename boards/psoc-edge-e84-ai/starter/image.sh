#!/bin/sh
# Turns the starter's binary into the image that the boot firmware of the chip accepts: a MCUboot
# header of 0x400 bytes in front, written for the QSPI flash at 0x60100000. Unsigned, which the
# chip accepts in the DEVELOPMENT lifecycle stage.
#   image.sh <starter.bin> <starter.hex>
set -e
EPT=${EDGEPROTECTTOOLS:-/opt/Tools/ModusToolbox-Edge-Protect-Security-Suite-2.0.0/tools/edgeprotecttools/bin/edgeprotecttools}
"$EPT" image-metadata -i "$1" -o "$2" -H 0x400 -S 0x240000 -R 0xff --hex-addr 0x60100000
