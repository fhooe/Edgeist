/* SSD1306: the controller of the small monochrome OLED displays (128 x 32 or 128 x 64 pixels) on
 * I2C, as a grid of text cells of the 5x8 font (font5x8.c): 25 columns, 4 or 8 rows. A text row
 * is one page (8 pixel rows) of the controller's display memory. The same font twice as large
 * gives 12 columns and half as many rows (ssd1306_text_row2()).
 *
 * The driver keeps a copy of the display memory and sends only the pages that changed. The bus is
 * the board's (sensor_i2c.h): the driver knows the controller, nothing about the I2C driver
 * underneath. Hardware abstraction, no Edgeist code. Not thread-safe: one task at a time. */
#ifndef SSD1306_H
#define SSD1306_H

#include <stdint.h>

#include "sensor_i2c.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SSD1306_I2C_ADDRESS 0x3CU /* SA0 low; 0x3D with SA0 high */
#define SSD1306_WIDTH 128U
/* The tallest display the driver keeps memory for: 8 pages (64 pixel rows); a board with a display of
 * 32 rows saves 512 bytes of RAM with SSD1306_MAX_PAGES=4 (a compile definition). */
#ifndef SSD1306_MAX_PAGES
#define SSD1306_MAX_PAGES 8U
#endif

typedef struct {
    sensor_i2c_t bus;
    unsigned pages; /* pixel rows / 8: 4 (128 x 32) or 8 (128 x 64) */
    uint8_t dirty; /* one bit per page that differs from the display */
    uint8_t frame[SSD1306_MAX_PAGES][SSD1306_WIDTH];
} ssd1306_t;

/* Sets up the controller of a display of 128 x `height` pixels (32 or 64) with its internal charge
 * pump, clears it and turns it on. `rotate180`: the panel is mounted upside down. 0, or -1 if no
 * controller answers on the bus. */
int ssd1306_init(ssd1306_t* display, const sensor_i2c_t* bus, unsigned height, int rotate180);

/* The text grid of the 5x8 font: 25 columns, 4 or 8 rows. */
unsigned ssd1306_text_columns(const ssd1306_t* display);
unsigned ssd1306_text_rows(const ssd1306_t* display);

/* Writes `text` (Latin-1, at most the width of the grid) into text row `row` from its first column
 * and blanks the rest of the row; `inverse`: dark text on a light row. Shown by ssd1306_flush(). */
void ssd1306_text_row(ssd1306_t* display, unsigned row, const char* text, int inverse);

/* The same in double size: every pixel of the 5x8 font as 2 x 2 pixels, 12 columns. `row` counts
 * rows of this size (two pages each: 0 and 1 on a display of 32 pixel rows, 0 to 3 on one of 64). */
void ssd1306_text_row2(ssd1306_t* display, unsigned row, const char* text);

/* Sends the pages that changed. 0, or -1 if the bus failed (they are sent again next time). */
int ssd1306_flush(ssd1306_t* display);

/* Display on or off (the memory is kept). 0, or -1 if the bus failed. */
int ssd1306_power(ssd1306_t* display, int on);

#ifdef __cplusplus
}
#endif

#endif /* SSD1306_H */
