/* Keil MCBSTM32F200: the colour display (AMPIRE AM240320L8TNQW, 240 x 320, Himax HX8347-D
 * controller) as a text log: a header line and a scrolling log of status lines.
 *
 * The display is on the FSMC (bank 1, NE4 = PG12, 16-bit bus); RS is address line A0 (PF0),
 * so the index register is at 0x6C000000 and the data register at 0x6C000002. Backlight: PC7.
 * Used in landscape, 320 x 240: 40 columns of 8 x 13 pixel characters (font8x13.c), one header
 * line and 17 log lines. */
#ifndef DISPLAY_H
#define DISPLAY_H

#include <stdint.h>

#define DISPLAY_COLUMNS 40
#define DISPLAY_LOG_LINES 17

/* Sets up FSMC, pins and controller and clears the screen. 0, or -1 if no HX8347-D answers
   (the display board is not plugged in): then the other functions do nothing. */
int display_init(void);

/* The header line (Latin-1 or ASCII), e.g. the board and its address. */
void display_header(const char* text);

/* Appends a line to the log (UTF-8; characters outside Latin-1 are shown as '?'). Long lines
   wrap; the oldest lines scroll out. */
void display_log(const char* text);

/* Controller identifier read at start (0x47 for the HX8347-D), 0 without a display. */
extern volatile uint16_t display_controller_id;

#endif
