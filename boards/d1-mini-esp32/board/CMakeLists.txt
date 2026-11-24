# The hardware of the D1 Mini ESP32, on ESP-IDF's drivers: edgeist_board.h (board.c and the part
# shared by every ESP-IDF board) and edgeist_netif_espidf.h (../network/network.c). No Edgeist code.
idf_component_register(
    SRCS
        board.c
        ../network/network.c
        ../../common/drivers/espidf_board/edgeist_board_espidf.c # clock, ID, storage partition, status lines
        ../../common/firmware/sensors_none.c # no sensors (edgeist_sensors.h)
    INCLUDE_DIRS
        ../../common/include # edgeist_board.h, edgeist_net.h, edgeist_netif_espidf.h
    REQUIRES
        esp_eth # esp_eth_handle_t in edgeist_netif_espidf.h
    PRIV_REQUIRES
        esp_driver_gpio
        esp_partition
        esp_timer
        freertos
)
