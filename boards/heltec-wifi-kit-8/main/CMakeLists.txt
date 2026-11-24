# The firmware of the Heltec WiFi Kit 8: everything that is the same on every board on Espressif's
# SDKs (app_main(), the Edgeist application, the network layer, the Edgeist libraries), here on the
# ESP8266 RTOS SDK with the drivers of platform/esp8266.
#
# The ESP8266 has 80 KiB of data RAM for everything: the WLAN driver and the network stack need
# about 30 KiB of heap. The default application therefore runs the small MNIST model of
# examples/mnist_tiny (2 KB of parameters; the same samples) instead of the 31 KB classifier of
# examples/mnist_training. Its training step needs an arena of 18 112 bytes (the memory plan the
# board prints): 18 KiB; the application task gets a stack of 6 KiB (it uses 3 KiB). What the
# network stack takes for its packet buffers must come from the data RAM that is left.
include(${CMAKE_CURRENT_LIST_DIR}/../../common/cmake/EdgeistEspIdf.cmake)

edgeist_espidf_firmware(
    PLATFORM esp8266
    BOARD_COMPONENT board
    BOARD_DIR ${CMAKE_CURRENT_LIST_DIR}/..
    ARENA_BYTES 18432
    MODEL ${CMAKE_CURRENT_LIST_DIR}/../../../examples/mnist_tiny/model.hex
    TRAINABLE ${CMAKE_CURRENT_LIST_DIR}/../../../examples/mnist_tiny/model_trainable.hex
    APP_STACK_BYTES 6144
)
