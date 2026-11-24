/* Heltec WiFi Kit 8 (HTIT-W8266): the pins of the board. The console says at start on which pins
 * the OLED answered (display.c tries both pairs below). */
#ifndef BOARD_PINS_H
#define BOARD_PINS_H

/* The OLED (0.91", 128 x 32, SSD1306 at I2C address 0x3C). */
#define OLED_SDA_GPIO 4
#define OLED_SCL_GPIO 5
#define OLED_RESET_GPIO 16 /* low: reset of the SSD1306 */
#define OLED_HEIGHT 32U
/* 1 if the text stands upside down (the panel the other way round on the board). */
#define OLED_ROTATE_180 0

/* A second pair, tried when nothing answers on the pins above (an OLED wired to other pins, without
 * the reset line). */
#define OLED_ALT_SDA_GPIO 14
#define OLED_ALT_SCL_GPIO 12

/* The PRG button (low when pressed; at reset: ROM loader). */
#define PRG_BUTTON_GPIO 0

#endif
