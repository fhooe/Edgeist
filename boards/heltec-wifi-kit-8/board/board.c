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
 * the status lines of the network go to the console. A build with EDGEIST_BOARD_DISPLAY=status
 * (BOARD_DISPLAY_STATUS) makes it a status display instead, as it was until November 2026: a header
 * with the board's address and the newest status lines below it. Clock, millisecond counter,
 * device ID and storage partition are those of every ESP8266 board
 * (boards/common/drivers/esp8266_board/edgeist_board_esp8266.c).
 *
 * LEDs by meaning (edgeist_board.h): the board has no LED for them. The display shows the error
 * BOARD_LED_ERROR, "FEHLER" (as a status display: a line in its log; the network state is in its
 * header). */
#include <stdio.h>

#include "display.h"
#include "edgeist_board.h"

static int g_error_shown;

void board_init(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    if (display_init() == 0) {
#if BOARD_DISPLAY_STATUS
        display_header("Edgeist", "WiFi Kit 8");
#else
        display_rows(NULL, 0U); /* nothing recognised yet: the idle screen */
#endif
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
#if BOARD_DISPLAY_STATUS
        display_log("FEHLER: Anwendung gestoppt");
#else
        static const char* const rows[] = { "FEHLER", "gestoppt" };
        display_rows(rows, 2U);
#endif
    }
}

#if BOARD_DISPLAY_STATUS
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
#else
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
#endif
