# The firmware of the CodeCell C6: everything that is the same on every ESP-IDF board (app_main(),
# the Edgeist application, the ESP-IDF network layer, the Edgeist libraries). platform/esp32
# serves the RISC-V ESP32-C6 as it serves the Xtensa ESP32.
include(${CMAKE_CURRENT_LIST_DIR}/../../common/cmake/EdgeistEspIdf.cmake)

edgeist_espidf_firmware(
    PLATFORM esp32
    BOARD_COMPONENT board
    BOARD_DIR ${CMAKE_CURRENT_LIST_DIR}/..
    ARENA_BYTES 65536
)
