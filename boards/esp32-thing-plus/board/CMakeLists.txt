# The hardware of the SparkFun Thing Plus ESP32 WROOM (USB-C), on ESP-IDF's drivers:
# edgeist_board.h (board.c and the part shared by every ESP-IDF board) and edgeist_netif_espidf.h
# (../network/network.c). No Edgeist code.
idf_component_register(
    SRCS
        board.c
        ../network/network.c
        ../../common/drivers/ws2812_rmt/ws2812_rmt.c # the RGB LED
        ../../common/drivers/espidf_board/edgeist_board_espidf.c # clock, ID, storage partition, status lines
        ../../common/firmware/sensors_none.c # no sensors (edgeist_sensors.h)
    INCLUDE_DIRS
        ../../common/include # edgeist_board.h, edgeist_net.h, edgeist_netif_espidf.h
    PRIV_INCLUDE_DIRS
        ../../common/drivers/ws2812_rmt
    REQUIRES
        esp_eth # esp_eth_handle_t in edgeist_netif_espidf.h
    PRIV_REQUIRES
        esp_driver_gpio
        esp_driver_rmt
        esp_partition
        esp_timer
        freertos
)
