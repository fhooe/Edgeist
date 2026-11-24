#!/usr/bin/env bash
# Build and flash of this board with the ESP8266 RTOS SDK (boards/common/tools/esp8266_sdk.sh),
# building into build/heltec-wifi-kit-8:
#   boards/heltec-wifi-kit-8/tools/sdk.sh build
#   boards/heltec-wifi-kit-8/tools/sdk.sh -p /dev/ttyUSB0 flash
exec "$(dirname "$0")/../../common/tools/esp8266_sdk.sh" heltec-wifi-kit-8 "$@"
