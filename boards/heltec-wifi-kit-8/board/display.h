/* Heltec WiFi Kit 8: the OLED (128 x 32, SSD1306) as a status display, like the display of the
 * Keil MCBSTM32F200: a header row (inverse) with the board and its network address, and below it a
 * log of the status lines of the network, the newest at the bottom.
 *
 * 25 columns of the 5x8 font (boards/common/drivers/ssd1306), 4 rows: the header and 3 log rows.
 * Long lines wrap, continuation rows indented by two blanks; the oldest rows scroll out. Text comes
 * as UTF-8; characters outside Latin-1 are shown as '?'. The functions may be called from any task. */
#ifndef DISPLAY_H
#define DISPLAY_H

/* Sets up the I2C bus and the SSD1306 and clears the display. 0, or -1 if no SSD1306 answers:
 * then the other functions do nothing. */
int display_init(void);

/* The header row: `left` at the left, `right` at the right edge (either may be ""). */
void display_header(const char* left, const char* right);

/* Appends a line to the log. */
void display_log(const char* text);

#endif
