/* Heltec WiFi Kit 8 (HTIT-W8266): edgeist_board.h on the ESP8266 RTOS SDK, the board's own part.
 *
 * ESP8266EX: one Xtensa L106 core at 160 MHz (sdkconfig.defaults) without FPU, 80 KiB of data RAM
 * for the SDK and the application, 4 MiB SPI flash. The micro-USB connector goes to a USB-UART
 * bridge on UART0 (console, 115200 8N1) with the usual auto-reset circuit (DTR/RTS to EN and
 * GPIO 0), through which esptool flashes. Pins: board_pins.h.
 *
 * The SDK's start-up code has set up the clock, the flash cache and the console before app_main();
 * board_init() adds the OLED (display.c). Like the display of the MCBSTM32F200 it shows the classes
 * the models of the network recognise, in large letters, and nothing else (board_display_rows());
 * the status lines of the network go to the console. Clock, millisecond counter, device ID and
 * storage partition are those of every ESP8266 board
 * (boards/common/drivers/esp8266_board/edgeist_board_esp8266.c).
 *
 * LEDs by meaning (edgeist_board.h): the board has no LED for them. The display shows the error
 * BOARD_LED_ERROR, "FEHLER". */
#include <stdio.h>

#include "display.h"
#include "edgeist_board.h"

static int g_error_shown;

void board_init(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    if (display_init() == 0) {
        display_rows(NULL, 0U); /* nothing recognised yet: the idle screen */
    }
}

const char* board_name(void)
{
    return "HELTEC-WIFI-KIT-8";
}

void board_led(board_led_t led, int on)
{
    if (led == BOARD_LED_ERROR && on && !g_error_shown) {
        g_error_shown = 1;
        static const char* const rows[] = { "FEHLER", "gestoppt" };
        display_rows(rows, 2U);
    }
}

/* The status lines of this board and of the network: on the console. */
void board_status_line(const char* text)
{
    printf("Status: %s\r\n", text);
}

/* What the display shows: the rows the firmware passes, the classes that are recognised. */
void board_display_rows(const char* const* rows, size_t count)
{
    display_rows(rows, count);
}
