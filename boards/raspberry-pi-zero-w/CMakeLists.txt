# Raspberry Pi Zero W (v1.1): BCM2835, one ARM1176JZF-S core at 1 GHz (ARMv6, VFPv2), 512 MiB RAM,
# WLAN 2.4 GHz, a CSI camera connector. A Linux board: the firmware is a program of Raspberry Pi OS
# (32-bit), cross-compiled on the PC
#
#   cmake --preset raspberry-pi-zero-w-release && cmake --build --preset raspberry-pi-zero-w-release
#   boards/raspberry-pi-zero-w/tools/pi.sh run          (copies it to the board and starts it there)
#
# or built on the board itself (cmake -B build -DEDGEIST_BOARD=raspberry-pi-zero-w) and, for its
# tests, on the PC (the same program for the PC's Linux; the LED and the camera are then absent).
#
# Layout (the same in every boards/<name>, see boards/README.md):
#   board/    board.c: name and LED (edgeist_board.h); the rest is boards/common/drivers/linux_board
#   network/  network.c: the interfaces of the operating system (edgeist_netif_linux.h): wlan0
#   edgeist/  which Edgeist platform drivers this board uses (board_platform.hpp: platform/linux)
#   tools/    SSH to the board, sysroot, set-up, running programs (and the tests) on the board
# There is no startup/ and no drivers/: the operating system starts the program and owns the
# hardware; the camera is boards/common/drivers/rpicam (rpicam-vid of Raspberry Pi OS).
include(${PROJECT_SOURCE_DIR}/boards/common/cmake/EdgeistFirmware.cmake)

set(_board ${CMAKE_CURRENT_SOURCE_DIR})

set(EDGEIST_BOARD_STORAGE_BYTES 16777216 CACHE STRING
    "Size of the storage file of the checkpoints (it stands in for a flash partition), in bytes: two slots of the trainable image and their headers")
if(NOT EDGEIST_BOARD_STORAGE_BYTES MATCHES "^[0-9]+$" OR EDGEIST_BOARD_STORAGE_BYTES LESS 65536)
    message(FATAL_ERROR "EDGEIST_BOARD_STORAGE_BYTES=${EDGEIST_BOARD_STORAGE_BYTES}: expected a number of bytes, at least 65536")
endif()

edgeist_firmware_options(NETWORK linux)

edgeist_linux_firmware(
    TARGET edgeist-raspberry-pi-zero-w
    PLATFORM linux
    BOARD_SOURCES ${_board}/board/board.c
    NETWORK_SOURCES ${_board}/network/network.c
    CAMERA_SOURCES ${PROJECT_SOURCE_DIR}/boards/common/drivers/rpicam/camera_rpicam.c
    BOARD_INCLUDES ${_board}/edgeist
)
target_compile_definitions(edgeist-raspberry-pi-zero-w PRIVATE EDGEIST_BOARD_STORAGE_BYTES=${EDGEIST_BOARD_STORAGE_BYTES}U)
