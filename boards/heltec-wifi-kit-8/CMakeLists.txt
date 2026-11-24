# Heltec WiFi Kit 8 (HTIT-W8266): ESP8266EX (one Xtensa L106 core at 160 MHz without FPU, 80 KiB
# of data RAM, 4 MiB SPI flash), WLAN 802.11 b/g/n (2.4 GHz); micro-USB on a USB-UART bridge with
# the usual auto-reset circuit; 0.91" OLED of 128 x 32 pixels (SSD1306 on I2C); battery charger.
#
# A project of the ESP8266 RTOS SDK v3.4 (Espressif's SDK of the ESP8266, with the build system of
# ESP-IDF v4.0), built with boards/common/tools/esp8266_sdk.sh:
#   boards/heltec-wifi-kit-8/tools/sdk.sh build
#   boards/heltec-wifi-kit-8/tools/sdk.sh -p /dev/ttyUSB0 flash
#   boards/heltec-wifi-kit-8/tools/console.py --reset               (console, 115200 8N1)
#
# Layout (as in every boards/<name>):
#   board/    board_init(), the OLED as status display (edgeist_board.h); component "board"
#   network/  the network interface: WLAN station (edgeist_netif_wlan.h)
#   edgeist/  which Edgeist platform drivers this chip uses (board_platform.hpp)
#   main/     the shared firmware: boards/common/cmake/EdgeistEspIdf.cmake
#   sdkconfig.defaults, partitions.csv: SDK settings and flash layout
# See README.md and boards/README.md.
cmake_minimum_required(VERSION 3.5)

set(COMPONENTS main)
set(EXTRA_COMPONENT_DIRS ${CMAKE_CURRENT_LIST_DIR}/board)
# The complete sdkconfig goes into the build directory. The SDK takes an SDKCONFIG only if the file
# exists: an empty one is completed from sdkconfig.defaults.
set(SDKCONFIG ${CMAKE_BINARY_DIR}/sdkconfig)
if(NOT EXISTS ${SDKCONFIG})
    file(WRITE ${SDKCONFIG} "")
endif()

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(edgeist-heltec-wifi-kit-8)
