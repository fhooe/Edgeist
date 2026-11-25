/* Heltec WiFi Kit 8: the OLED (128 x 32, SSD1306), like the display of the Keil MCBSTM32F200.
 *
 * It shows rows of text and nothing else (display_rows(): the classes the models of the network
 * recognise): one or two rows of up to 12 characters in double size, else up to four rows of 25
 * characters of the 5x8 font (boards/common/drivers/ssd1306).
 *
 * Text comes as UTF-8; characters outside Latin-1 are shown as '?'. The functions may be called
 * from any task. */
#ifndef DISPLAY_H
#define DISPLAY_H

#include <stddef.h>

/* Sets up the I2C bus and the SSD1306 and clears the display. 0, or -1 if no SSD1306 answers:
 * then the other functions do nothing. */
int display_init(void);

/* Shows `count` rows of text over the whole display, in place of everything that was there; 0
 * rows show the idle screen, the name "Edgeist". */
void display_rows(const char* const* rows, size_t count);

#endif
