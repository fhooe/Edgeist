# The firmware of the SparkFun Thing Plus ESP32: everything that is the same on every ESP32
# board (app_main(), the Edgeist application, the ESP-IDF network layer, the Edgeist libraries).
# The default arena (64 KiB; the default model needs 47 KiB) leaves the WLAN driver and the
# network stack about 85 KiB of heap in the 520 KiB of SRAM.
include(${CMAKE_CURRENT_LIST_DIR}/../../common/cmake/EdgeistEspIdf.cmake)

edgeist_espidf_firmware(
    PLATFORM esp32
    BOARD_COMPONENT board
    BOARD_DIR ${CMAKE_CURRENT_LIST_DIR}/..
    ARENA_BYTES 65536
)
