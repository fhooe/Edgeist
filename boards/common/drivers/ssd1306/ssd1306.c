/* SSD1306 OLED controller on I2C as a text grid (ssd1306.h). Written from the SSD1306 data sheet
 * (Solomon Systech, rev. 1.1): the set-up sequence of its application note for a panel with the
 * internal charge pump, horizontal addressing for the page transfers. */
#include "ssd1306.h"

#include <string.h>

#include "font5x8.h"

#define CONTROL_COMMANDS 0x00U /* Co = 0, D/C# = 0: the following bytes are commands */
#define CONTROL_DATA 0x40U /* Co = 0, D/C# = 1: the following bytes go to the display memory */

static int send_commands(ssd1306_t* display, const uint8_t* commands, size_t count)
{
    uint8_t buffer[32];
    if (count + 1U > sizeof(buffer)) {
        return -1;
    }
    buffer[0] = CONTROL_COMMANDS;
    memcpy(&buffer[1], commands, count);
    return display->bus.write(display->bus.context, buffer, count + 1U);
}

/* One page in transfers of PAGE_CHUNK bytes: the controller continues each one where the previous
 * ended. Short transfers keep a bus that is driven in software with the interrupts off (the I2C
 * driver of the ESP8266 RTOS SDK) from holding them off for long. */
#define PAGE_CHUNK 32U

static int send_page(ssd1306_t* display, unsigned page)
{
    const uint8_t window[] = {
        0x21U, 0x00U, (uint8_t)(SSD1306_WIDTH - 1U), /* columns 0 to 127 */
        0x22U, (uint8_t)page, (uint8_t)page, /* this page */
    };
    if (send_commands(display, window, sizeof(window)) != 0) {
        return -1;
    }
    uint8_t buffer[1U + PAGE_CHUNK];
    buffer[0] = CONTROL_DATA;
    for (unsigned column = 0; column < SSD1306_WIDTH; column += PAGE_CHUNK) {
        memcpy(&buffer[1], &display->frame[page][column], PAGE_CHUNK);
        if (display->bus.write(display->bus.context, buffer, sizeof(buffer)) != 0) {
            return -1;
        }
    }
    return 0;
}

int ssd1306_init(ssd1306_t* display, const sensor_i2c_t* bus, unsigned height, int rotate180)
{
    memset(display, 0, sizeof(*display));
    display->bus = *bus;
    display->pages = height >= 64U ? 8U : 4U;
    if (display->pages > SSD1306_MAX_PAGES) {
        return -1; /* built for smaller displays */
    }
    const int tall = display->pages == 8U;
    const uint8_t setup[] = {
        0xAEU, /* display off */
        0xD5U, 0x80U, /* clock: divide ratio 1, oscillator default */
        0xA8U, (uint8_t)(display->pages * 8U - 1U), /* multiplex ratio: the pixel rows of the panel */
        0xD3U, 0x00U, /* no display offset */
        0x40U, /* start line 0 */
        0x8DU, 0x14U, /* charge pump on (no external VCC) */
        0x20U, 0x00U, /* horizontal addressing */
        rotate180 ? 0xA0U : 0xA1U, /* segment remap: column 127 to SEG0, or not */
        rotate180 ? 0xC0U : 0xC8U, /* COM scan direction */
        0xDAU, tall ? 0x12U : 0x02U, /* COM pins: alternative (64 rows) or sequential (32 rows) */
        0x81U, tall ? 0xCFU : 0x8FU, /* contrast */
        0xD9U, 0xF1U, /* pre-charge: phase 1 one clock, phase 2 15 clocks (charge pump) */
        0xDBU, 0x40U, /* VCOMH deselect level */
        0x2EU, /* no scrolling */
        0xA4U, /* show the display memory */
        0xA6U, /* not inverted */
    };
    if (send_commands(display, setup, sizeof(setup)) != 0) {
        return -1;
    }
    display->dirty = (uint8_t)((1U << display->pages) - 1U);
    if (ssd1306_flush(display) != 0) {
        return -1;
    }
    return ssd1306_power(display, 1);
}

unsigned ssd1306_text_columns(const ssd1306_t* display)
{
    (void)display;
    return SSD1306_WIDTH / FONT5X8_WIDTH;
}

unsigned ssd1306_text_rows(const ssd1306_t* display)
{
    return display->pages;
}

void ssd1306_text_row(ssd1306_t* display, unsigned row, const char* text, int inverse)
{
    if (row >= display->pages) {
        return;
    }
    uint8_t line[SSD1306_WIDTH];
    const uint8_t blank = inverse ? 0xFFU : 0x00U;
    memset(line, blank, sizeof(line));
    const unsigned columns = ssd1306_text_columns(display);
    for (unsigned column = 0; column < columns && text[column] != '\0'; ++column) {
        const uint8_t* cell = font5x8_cell((uint8_t)text[column]);
        for (unsigned x = 0; x < FONT5X8_WIDTH; ++x) {
            line[column * FONT5X8_WIDTH + x] = inverse ? (uint8_t)~cell[x] : cell[x];
        }
    }
    if (memcmp(display->frame[row], line, sizeof(line)) != 0) {
        memcpy(display->frame[row], line, sizeof(line));
        display->dirty |= (uint8_t)(1U << row);
    }
}

void ssd1306_text_row2(ssd1306_t* display, unsigned row, const char* text)
{
    const unsigned page = row * 2U;
    if (page + 1U >= display->pages) {
        return;
    }
    uint8_t upper[SSD1306_WIDTH];
    uint8_t lower[SSD1306_WIDTH];
    memset(upper, 0, sizeof(upper));
    memset(lower, 0, sizeof(lower));
    const unsigned columns = SSD1306_WIDTH / (2U * FONT5X8_WIDTH);
    for (unsigned column = 0; column < columns && text[column] != '\0'; ++column) {
        const uint8_t* cell = font5x8_cell((uint8_t)text[column]);
        for (unsigned x = 0; x < FONT5X8_WIDTH; ++x) {
            /* A column of 8 pixels (bit 0 at the top) becomes one of 16: every bit twice. */
            uint16_t tall = 0;
            for (unsigned bit = 0; bit < 8U; ++bit) {
                if ((cell[x] & (1U << bit)) != 0U) {
                    tall |= (uint16_t)(3U << (2U * bit));
                }
            }
            const unsigned at = (column * FONT5X8_WIDTH + x) * 2U;
            upper[at] = (uint8_t)(tall & 0xFFU);
            upper[at + 1U] = upper[at];
            lower[at] = (uint8_t)(tall >> 8);
            lower[at + 1U] = lower[at];
        }
    }
    if (memcmp(display->frame[page], upper, sizeof(upper)) != 0) {
        memcpy(display->frame[page], upper, sizeof(upper));
        display->dirty |= (uint8_t)(1U << page);
    }
    if (memcmp(display->frame[page + 1U], lower, sizeof(lower)) != 0) {
        memcpy(display->frame[page + 1U], lower, sizeof(lower));
        display->dirty |= (uint8_t)(1U << (page + 1U));
    }
}

int ssd1306_flush(ssd1306_t* display)
{
    for (unsigned page = 0; page < display->pages; ++page) {
        if ((display->dirty & (1U << page)) == 0U) {
            continue;
        }
        if (send_page(display, page) != 0) {
            return -1;
        }
        display->dirty &= (uint8_t)~(1U << page);
    }
    return 0;
}

int ssd1306_power(ssd1306_t* display, int on)
{
    const uint8_t command = on ? 0xAFU : 0xAEU;
    return send_commands(display, &command, 1U);
}
