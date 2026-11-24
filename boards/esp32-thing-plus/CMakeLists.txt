# SparkFun Thing Plus - ESP32 WROOM (USB-C): ESP32-D0WD-V3 (two Xtensa LX6 cores, 240 MHz,
# 520 KiB SRAM) in an ESP32-WROOM-32E module with 16 MiB flash, WLAN, CH340C USB-UART.
#
# An ESP-IDF project (ESP-IDF v6.1), not a preset of the root CMakeLists.txt:
#   boards/esp32-thing-plus/tools/idf.sh build
#   boards/esp32-thing-plus/tools/idf.sh -p /dev/ttyUSB0 flash
#   boards/esp32-thing-plus/tools/console.py --reset          (console over USB)
# tools/idf.sh sets up ESP-IDF (IDF_PATH, default ~/esp/esp-idf-v6.1.1) and builds into
# build/esp32-thing-plus of the repository. The EDGEIST_BOARD_* settings are those of the other
# boards (-D on the idf.sh command line), the WLAN comes from wlan_credentials.cmake.
#
# Layout (as in every boards/<name>):
#   board/    board_init(): console, LEDs, clock, storage partition (edgeist_board.h); component "board"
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
project(edgeist-esp32-thing-plus)
