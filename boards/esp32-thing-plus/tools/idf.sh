#!/usr/bin/env bash
# idf.py for this board (boards/common/tools/esp_idf.sh), building into build/esp32-thing-plus:
#   boards/esp32-thing-plus/tools/idf.sh build
#   boards/esp32-thing-plus/tools/idf.sh -p /dev/ttyUSB0 flash
exec "$(dirname "$0")/../../common/tools/esp_idf.sh" esp32-thing-plus "$@"
