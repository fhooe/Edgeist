/* Heltec WiFi Kit 8: the OLED (128 x 32, SSD1306), like the display of the Keil MCBSTM32F200.
 *
 * By default it shows rows of text and nothing else (display_rows(): the classes the models of the
 * network recognise): one or two rows of up to 12 characters in double size, else up to four rows
 * of 25 characters of the 5x8 font (boards/common/drivers/ssd1306).
 *
 * For a build with EDGEIST_BOARD_DISPLAY=status it is a status display: a header row (inverse)
 * with the board and its network address (display_header()), and below it a log of the status
 * lines of the network, the newest at the bottom (display_log()): three rows; long lines wrap,
 * continuation rows indented by two blanks; the oldest rows scroll out.
 *
 * Text comes as UTF-8; characters outside Latin-1 are shown as '?'. The functions may be called
 * from any task. */
#ifndef DISPLAY_H
#define DISPLAY_H

#include <stddef.h>

/* Sets up the I2C bus and the SSD1306 and clears the display. 0, or -1 if no SSD1306 answers:
 * then the other functions do nothing. */
int display_init(void);

/* The header row: `left` at the left, `right` at the right edge (either may be ""). */
void display_header(const char* left, const char* right);

/* Appends a line to the log. */
void display_log(const char* text);

/* Shows `count` rows of text over the whole display, in place of everything that was there; 0
 * rows show the idle screen, the name "Edgeist". Do not mix with display_header() and
 * display_log(). */
void display_rows(const char* const* rows, size_t count);

#endif
