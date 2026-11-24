# D1 Mini ESP32: ESP32-D0WDQ6 (two Xtensa LX6 cores, 240 MHz, 520 KiB SRAM; an early chip revision,
# v1.0) in an ESP32-WROOM-32 module with 4 MiB flash on a board of the size of a Wemos D1 Mini
# (34 x 39 mm, the D1 Mini's pins in the inner rows), with WLAN, a CP2104 USB-UART and a blue LED
# on GPIO 2.
#
# An ESP-IDF project (ESP-IDF v6.1), like boards/wemos-lolin32:
#   boards/d1-mini-esp32/tools/idf.sh build
#   boards/d1-mini-esp32/tools/idf.sh -p /dev/ttyUSB0 flash
#   boards/d1-mini-esp32/tools/console.py --reset          (console over USB)
#
# Layout (as in every boards/<name>):
#   board/    board_init(): console, the LED, clock, storage partition (edgeist_board.h); component "board"
#   network/  the network interfaces: WLAN station, no Ethernet (edgeist_netif_espidf.h)
#   edgeist/  which Edgeist platform drivers this chip uses (board_platform.hpp)
#   main/     the shared firmware: boards/common/cmake/EdgeistEspIdf.cmake
#   sdkconfig.defaults, partitions.csv: ESP-IDF settings and flash layout
# See README.md and boards/README.md.
cmake_minimum_required(VERSION 3.22)

# Build only what the firmware needs, and keep the generated sdkconfig in the build directory.
set(COMPONENTS main)
set(EXTRA_COMPONENT_DIRS ${CMAKE_CURRENT_LIST_DIR}/board)
set(SDKCONFIG ${CMAKE_BINARY_DIR}/sdkconfig)

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(edgeist-d1-mini-esp32)
