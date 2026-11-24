#!/usr/bin/env bash
# idf.py for this board (boards/common/tools/esp_idf.sh), building into build/wemos-lolin32:
#   boards/wemos-lolin32/tools/idf.sh build
#   boards/wemos-lolin32/tools/idf.sh -p /dev/ttyUSB0 flash
exec "$(dirname "$0")/../../common/tools/esp_idf.sh" wemos-lolin32 "$@"
