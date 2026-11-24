# The hardware of the Heltec WiFi Kit 8, on the drivers of the ESP8266 RTOS SDK: edgeist_board.h
# (board.c with the OLED as status display, and the part shared by every ESP8266 board) and
# edgeist_netif_wlan.h (../network/network.c). No Edgeist code.
idf_component_register(
    SRCS
        board.c
        display.c
        ../network/network.c
        ../../common/drivers/ssd1306/ssd1306.c # the OLED
        ../../common/drivers/ssd1306/font5x8.c
        ../../common/drivers/esp8266_board/edgeist_board_esp8266.c # clock, ID, storage partition
        ../../common/firmware/sensors_none.c # no sensors (edgeist_sensors.h)
    INCLUDE_DIRS
        ../../common/include # edgeist_board.h, edgeist_net.h, edgeist_netif_wlan.h
    PRIV_INCLUDE_DIRS
        ../../common/drivers/ssd1306
        ../../common/drivers/sensor_i2c
    PRIV_REQUIRES
        esp8266
        freertos
        spi_flash
)
# The OLED has 32 pixel rows: the SSD1306 driver keeps 4 pages of display memory, not 8.
target_compile_definitions(${COMPONENT_LIB} PRIVATE SSD1306_MAX_PAGES=4U)
