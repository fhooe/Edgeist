/* Keil MCBSTM32F200: the colour display (AMPIRE AM240320L8TNQW, 240 x 320, Himax HX8347-D
 * controller) for text: a header line, and below it a few rows in large letters
 * (display_rows(): the classes the models of the network recognise).
 *
 * The display is on the FSMC (bank 1, NE4 = PG12, 16-bit bus); RS is address line A0 (PF0),
 * so the index register is at 0x6C000000 and the data register at 0x6C000002. Backlight: PC7.
 * Used in landscape, 320 x 240: the header in the 8 x 13 pixel characters of font8x13.c (40
 * columns); the rows below it three or two times as large (13 or 20 columns), or in the size
 * of the font when they are long. */
#ifndef DISPLAY_H
#define DISPLAY_H

#include <stddef.h>
#include <stdint.h>

#define DISPLAY_COLUMNS 40
#define DISPLAY_ROWS 8 /* rows display_rows() shows at most */

/* Sets up FSMC, pins and controller and clears the screen. 0, or -1 if no HX8347-D answers
   (the display board is not plugged in): then the other functions do nothing. */
int display_init(void);

/* The header line (Latin-1 or ASCII), e.g. the board and its address. */
void display_header(const char* text);

/* Shows `count` rows of text (UTF-8, at most DISPLAY_ROWS; characters outside Latin-1 are shown
   as '?') below the header in place of what was there: three times as large while there are at
   most 5 rows of at most 13 characters, twice as large for up to 7 rows of at most 20
   characters, else in the size of the font (40 columns). Longer rows are cut; 0 rows clear the
   area. */
void display_rows(const char* const* rows, size_t count);

/* Controller identifier read at start (0x47 for the HX8347-D), 0 without a display. */
extern volatile uint16_t display_controller_id;

#endif
