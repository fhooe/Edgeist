#!/usr/bin/env bash
# idf.py for this board (boards/common/tools/esp_idf.sh), building into build/codecell-c6:
#   boards/codecell-c6/tools/idf.sh build
#   boards/codecell-c6/tools/idf.sh -p /dev/ttyACM0 flash
exec "$(dirname "$0")/../../common/tools/esp_idf.sh" codecell-c6 "$@"
