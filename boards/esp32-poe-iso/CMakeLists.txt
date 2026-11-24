# Olimex ESP32-POE-ISO (Rev. D): the lab's bridge between the Ethernet and the WLAN. Not an
# Edgeist node: its firmware joins the Ethernet port (LAN8710A) and a WLAN access point of the
# ESP32 into one layer-2 network, so that WLAN boards are in the network of the Ethernet boards.
# A stand-in for a WLAN router in the lab; see README.md.
#
# An ESP-IDF project (ESP-IDF v6.1):
#   boards/esp32-poe-iso/tools/idf.sh build
#   boards/esp32-poe-iso/tools/idf.sh -p /dev/ttyUSB1 flash
#   boards/common/tools/esp_console.py --port /dev/ttyUSB1 --reset        (console over USB)
# tools/idf.sh sets up ESP-IDF (IDF_PATH, default ~/esp/esp-idf-v6.1.1) and builds into
# build/esp32-poe-iso of the repository. The WLAN of the access point comes from
# bridge_credentials.cmake (local, see bridge_credentials.cmake.example).
#
# Layout:
#   main/        the firmware (bridge_main.c), its settings (Kconfig.projbuild)
#   components/  lan87xx: Espressif's driver of the LAN87xx PHYs, from the ESP Component Registry
#   sdkconfig.defaults: ESP-IDF settings
cmake_minimum_required(VERSION 3.22)

# Build only what the firmware needs, and keep the generated sdkconfig in the build directory.
set(COMPONENTS main)
set(SDKCONFIG ${CMAKE_BINARY_DIR}/sdkconfig)

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(edgeist-esp32-poe-iso-bridge)
