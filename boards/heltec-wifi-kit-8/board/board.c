/* Heltec WiFi Kit 8 (HTIT-W8266): edgeist_board.h on the ESP8266 RTOS SDK, the board's own part.
 *
 * ESP8266EX: one Xtensa L106 core at 160 MHz (sdkconfig.defaults) without FPU, 80 KiB of data RAM
 * for the SDK and the application, 4 MiB SPI flash. The micro-USB connector goes to a USB-UART
 * bridge on UART0 (console, 115200 8N1) with the usual auto-reset circuit (DTR/RTS to EN and
 * GPIO 0), through which esptool flashes. Pins: board_pins.h.
 *
 * The SDK's start-up code has set up the clock, the flash cache and the console before app_main();
 * board_init() adds the OLED as status display (display.c), which shows the status lines like the
 * display of the MCBSTM32F200: a header with the board's address and the newest lines of the
 * network below it. Clock, millisecond counter, device ID and storage partition are those of every
 * ESP8266 board (boards/common/drivers/esp8266_board/edgeist_board_esp8266.c).
 *
 * LEDs by meaning (edgeist_board.h): the board has no LED for them. The display shows the error:
 * BOARD_LED_ERROR puts a line into its log; the network state is in its header. */
#include <stdio.h>

#include "display.h"
#include "edgeist_board.h"

static int g_error_shown;

void board_init(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    if (display_init() == 0) {
        display_header("Edgeist", "WiFi Kit 8");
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
        display_log("FEHLER: Anwendung gestoppt");
    }
}

/* The status lines of this board and of the network: on the console and on the display. */
void board_status_line(const char* text)
{
    printf("Status: %s\r\n", text);
    display_log(text);
}

void board_status_address(const char* text)
{
    display_header("Edgeist", text[0] != '\0' ? text : "ohne Netz");
}
