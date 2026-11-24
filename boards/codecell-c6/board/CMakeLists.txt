# The hardware of the Microbots CodeCell C6, on ESP-IDF's drivers: edgeist_board.h (board.c and the
# part shared by every ESP-IDF board), edgeist_sensors.h (sensors.c with the common drivers of the
# BNO085 and the VCNL4040) and edgeist_netif_espidf.h (../network/network.c). No Edgeist code.
idf_component_register(
    SRCS
        board.c
        sensors.c
        ../network/network.c
        ../../common/drivers/ws2812_rmt/ws2812_rmt.c # the RGB LED
        ../../common/drivers/espidf_board/edgeist_board_espidf.c # clock, ID, storage partition, status lines
        ../../common/drivers/bno085/bno085.c # motion sensor
        ../../common/drivers/vcnl4040/vcnl4040.c # light and proximity sensor
    INCLUDE_DIRS
        ../../common/include # edgeist_board.h, edgeist_sensors.h, edgeist_net.h, edgeist_netif_espidf.h
    PRIV_INCLUDE_DIRS
        ../../common/drivers/ws2812_rmt
        ../../common/drivers/sensor_i2c
        ../../common/drivers/bno085
        ../../common/drivers/vcnl4040
    REQUIRES
        esp_eth # esp_eth_handle_t in edgeist_netif_espidf.h
    PRIV_REQUIRES
        esp_driver_gpio
        esp_driver_i2c
        esp_driver_rmt
        esp_partition
        esp_timer
        freertos
)
