# Microbots CodeCell C6: ESP32-C6FH8 (one RISC-V core at 160 MHz without FPU, 512 KiB SRAM, 8 MiB
# flash in the package), WLAN 6 (2.4 GHz), Bluetooth LE, IEEE 802.15.4; USB-C on the chip's
# USB-Serial/JTAG unit; addressable RGB LED, light/proximity sensor VCNL4040 and motion sensor
# BNO085 on I2C.
#
# An ESP-IDF project (ESP-IDF v6.1) like boards/esp32-thing-plus:
#   boards/codecell-c6/tools/idf.sh build
#   boards/codecell-c6/tools/idf.sh -p /dev/ttyACM0 flash
#   boards/codecell-c6/tools/console.py --reset              (console over USB, /dev/ttyACM0)
#
# Layout (as in every boards/<name>):
#   board/    board_init(), the RGB LED and its power switch (edgeist_board.h); component "board"
#   network/  the network interfaces: WLAN station (edgeist_netif_espidf.h)
#   edgeist/  which Edgeist platform drivers this chip uses (board_platform.hpp)
#   main/     the shared firmware: boards/common/cmake/EdgeistEspIdf.cmake
#   sdkconfig.defaults, partitions.csv: ESP-IDF settings and flash layout
# See README.md and boards/README.md.
cmake_minimum_required(VERSION 3.22)

set(COMPONENTS main)
set(EXTRA_COMPONENT_DIRS ${CMAKE_CURRENT_LIST_DIR}/board)
set(SDKCONFIG ${CMAKE_BINARY_DIR}/sdkconfig)

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(edgeist-codecell-c6)
