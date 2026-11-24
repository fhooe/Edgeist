#!/usr/bin/env bash
# idf.py for the lab bridge (boards/common/tools/esp_idf.sh), building into build/esp32-poe-iso:
#   boards/esp32-poe-iso/tools/idf.sh build
#   boards/esp32-poe-iso/tools/idf.sh -p /dev/ttyUSB1 flash
exec "$(dirname "$0")/../../common/tools/esp_idf.sh" esp32-poe-iso "$@"
