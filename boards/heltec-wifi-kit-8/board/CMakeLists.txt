# The hardware of the Heltec WiFi Kit 8, on the drivers of the ESP8266 RTOS SDK: edgeist_board.h
# (board.c with the OLED, and the part shared by every ESP8266 board) and edgeist_netif_wlan.h
# (../network/network.c). No Edgeist code.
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

# What the OLED shows: the classes the models of the network recognise ("results"), or a log of the
# status lines with the board's address ("status", as until November 2026).
set(EDGEIST_BOARD_DISPLAY "results" CACHE STRING "What the board's display shows: 'results' (the classes the models of the network recognise) or 'status' (a log of the status lines)")
if(EDGEIST_BOARD_DISPLAY STREQUAL "status")
    target_compile_definitions(${COMPONENT_LIB} PRIVATE BOARD_DISPLAY_STATUS=1)
elseif(EDGEIST_BOARD_DISPLAY STREQUAL "results")
    target_compile_definitions(${COMPONENT_LIB} PRIVATE BOARD_DISPLAY_STATUS=0)
else()
    message(FATAL_ERROR "EDGEIST_BOARD_DISPLAY=${EDGEIST_BOARD_DISPLAY}: expected 'results' or 'status'")
endif()
