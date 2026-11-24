#!/usr/bin/env bash
# idf.py for this board (boards/common/tools/esp_idf.sh), building into build/d1-mini-esp32:
#   boards/d1-mini-esp32/tools/idf.sh build
#   boards/d1-mini-esp32/tools/idf.sh -p /dev/ttyUSB0 flash
exec "$(dirname "$0")/../../common/tools/esp_idf.sh" d1-mini-esp32 "$@"
