/* Keil MCBSTM32F200: colour display as a text display (display.h). Written for this board, on the
 * registers of the FSMC and of the Himax HX8347-D controller; the power-on sequence of the
 * controller follows the one Keil's board support uses for this panel (AMPIRE
 * AM240320L8TNQW00H). */
#include "display.h"

#include <string.h>

#include "board_hal.h"
#include "font8x13.h"

#define LCD_INDEX (*(volatile uint16_t*)0x6C000000U)
#define LCD_DATA (*(volatile uint16_t*)0x6C000002U)
#define HX8347D_ID 0x0047U

#define WIDTH 320U
#define HEIGHT 240U
#define HEADER_Y 0U
#define LOG_Y 16U /* header, then a 3-pixel gap */

/* RGB565 */
#define BLACK 0x0000U
#define WHITE 0xFFFFU
#define GREEN 0x07E0U
#define RED 0xF800U
#define YELLOW 0xFFE0U
#define HEADER_BACKGROUND 0x0011U /* dark blue */

volatile uint16_t display_controller_id;

static int g_ready;
static char g_lines[DISPLAY_LOG_LINES][DISPLAY_COLUMNS + 1]; /* Latin-1: the log, or the rows of display_rows() */
static uint16_t g_colors[DISPLAY_LOG_LINES];
static unsigned g_used;
static unsigned g_scale; /* of the rows display_rows() drew last; 0: none yet */

/* --- Bus ------------------------------------------------------------------------------------- */

static void write_register(uint8_t reg, uint16_t value)
{
    LCD_INDEX = reg;
    LCD_DATA = value;
}

static uint16_t read_register(uint8_t reg)
{
    LCD_INDEX = reg;
    return LCD_DATA;
}

/* FSMC bank 1, region 4: SRAM-like, 16 bit, asynchronous mode A. */
static void bus_timing(uint32_t address_setup, uint32_t data_setup)
{
    FSMC_Bank1->BTCR[7] = (address_setup & 0xFU) | ((data_setup & 0xFFU) << 8);
    FSMC_Bank1->BTCR[6] = FSMC_BCR4_MBKEN | FSMC_BCR4_MWID_0 | FSMC_BCR4_WREN;
}

static void bus_init(void)
{
    __HAL_RCC_GPIOC_CLK_ENABLE();
    __HAL_RCC_GPIOD_CLK_ENABLE();
    __HAL_RCC_GPIOE_CLK_ENABLE();
    __HAL_RCC_GPIOF_CLK_ENABLE();
    __HAL_RCC_GPIOG_CLK_ENABLE();
    __HAL_RCC_FSMC_CLK_ENABLE();
    GPIO_InitTypeDef pin = { 0 };
    pin.Mode = GPIO_MODE_AF_PP;
    pin.Pull = GPIO_NOPULL;
    pin.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
    pin.Alternate = GPIO_AF12_FSMC;
    /* D2 D3 NOE NWE D13 D14 D15 D0 D1 */
    pin.Pin = GPIO_PIN_0 | GPIO_PIN_1 | GPIO_PIN_4 | GPIO_PIN_5 | GPIO_PIN_8 | GPIO_PIN_9 | GPIO_PIN_10 | GPIO_PIN_14 | GPIO_PIN_15;
    HAL_GPIO_Init(GPIOD, &pin);
    /* D4 .. D12 */
    pin.Pin = GPIO_PIN_7 | GPIO_PIN_8 | GPIO_PIN_9 | GPIO_PIN_10 | GPIO_PIN_11 | GPIO_PIN_12 | GPIO_PIN_13 | GPIO_PIN_14 | GPIO_PIN_15;
    HAL_GPIO_Init(GPIOE, &pin);
    pin.Pin = GPIO_PIN_0; /* A0 = RS */
    HAL_GPIO_Init(GPIOF, &pin);
    pin.Pin = GPIO_PIN_12; /* NE4 = CS */
    HAL_GPIO_Init(GPIOG, &pin);
    /* Backlight on (PC7). */
    pin.Pin = GPIO_PIN_7;
    pin.Mode = GPIO_MODE_OUTPUT_PP;
    pin.Alternate = 0;
    pin.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_WritePin(GPIOC, GPIO_PIN_7, GPIO_PIN_SET);
    HAL_GPIO_Init(GPIOC, &pin);
}

/* --- Controller ------------------------------------------------------------------------------- */

static void controller_init(void)
{
    static const uint8_t sequence[][2] = {
        /* driving ability */
        { 0xEA, 0x00 }, { 0xEB, 0x20 }, { 0xEC, 0x0C }, { 0xED, 0xC7 }, { 0xE8, 0x38 }, { 0xE9, 0x10 }, { 0xF1, 0x01 }, { 0xF2, 0x10 },
        /* gamma */
        { 0x40, 0x01 }, { 0x41, 0x00 }, { 0x42, 0x00 }, { 0x43, 0x10 }, { 0x44, 0x0E }, { 0x45, 0x24 }, { 0x46, 0x04 }, { 0x47, 0x50 },
        { 0x48, 0x02 }, { 0x49, 0x13 }, { 0x4A, 0x19 }, { 0x4B, 0x19 }, { 0x4C, 0x16 }, { 0x50, 0x1B }, { 0x51, 0x31 }, { 0x52, 0x2F },
        { 0x53, 0x3F }, { 0x54, 0x3F }, { 0x55, 0x3E }, { 0x56, 0x2F }, { 0x57, 0x7B }, { 0x58, 0x09 }, { 0x59, 0x06 }, { 0x5A, 0x06 },
        { 0x5B, 0x0C }, { 0x5C, 0x1D }, { 0x5D, 0xCC },
        /* power voltages */
        { 0x1B, 0x1B }, { 0x1A, 0x01 }, { 0x24, 0x2F }, { 0x25, 0x57 }, { 0x23, 0x88 },
        /* oscillator, normal mode */
        { 0x18, 0x36 }, { 0x19, 0x01 }, { 0x01, 0x00 },
    };
    for (unsigned i = 0; i < sizeof(sequence) / sizeof(sequence[0]); ++i) {
        write_register(sequence[i][0], sequence[i][1]);
    }
    /* power on: DDVDH off, step-up 3 x VCI, step-up on, VCOML active */
    write_register(0x1F, 0x88);
    HAL_Delay(20);
    write_register(0x1F, 0x82);
    HAL_Delay(5);
    write_register(0x1F, 0x92);
    HAL_Delay(5);
    write_register(0x1F, 0xD2);
    HAL_Delay(5);
    write_register(0x17, 0x55); /* 16 bits per pixel */
    write_register(0x00, 0x00); /* no scrolling, no standby */
    write_register(0x2F, 0x11); /* 1-line inversion */
    write_register(0x31, 0x00);
    write_register(0x32, 0x00);
    write_register(0x28, 0x38); /* display on, gate output on */
    HAL_Delay(20);
    write_register(0x28, 0x3C);
    write_register(0x16, 0x68); /* landscape (row/column exchange, column order reversed), BGR; 0xA8 shows it upside down */
}

/* Address window; the following data writes fill it row by row. */
static void window(unsigned x, unsigned y, unsigned w, unsigned h)
{
    const unsigned x_end = x + w - 1U;
    const unsigned y_end = y + h - 1U;
    write_register(0x02, (uint16_t)(x >> 8));
    write_register(0x03, (uint16_t)(x & 0xFFU));
    write_register(0x04, (uint16_t)(x_end >> 8));
    write_register(0x05, (uint16_t)(x_end & 0xFFU));
    write_register(0x06, (uint16_t)(y >> 8));
    write_register(0x07, (uint16_t)(y & 0xFFU));
    write_register(0x08, (uint16_t)(y_end >> 8));
    write_register(0x09, (uint16_t)(y_end & 0xFFU));
    LCD_INDEX = 0x22; /* memory write */
}

static void fill(unsigned x, unsigned y, unsigned w, unsigned h, uint16_t color)
{
    window(x, y, w, h);
    for (unsigned i = 0; i < w * h; ++i) {
        LCD_DATA = color;
    }
}

static void draw_cell(unsigned x, unsigned y, uint8_t code, uint16_t foreground, uint16_t background)
{
    const uint8_t* rows = font8x13_cell(code);
    window(x, y, FONT8X13_WIDTH, FONT8X13_HEIGHT);
    for (unsigned row = 0; row < FONT8X13_HEIGHT; ++row) {
        const uint8_t bits = rows[row];
        for (unsigned column = 0; column < FONT8X13_WIDTH; ++column) {
            LCD_DATA = (bits & (0x80U >> column)) != 0U ? foreground : background;
        }
    }
}

/* A character `scale` times as large: every pixel of its cell as a square of scale x scale. */
static void draw_cell_scaled(unsigned x, unsigned y, uint8_t code, unsigned scale, uint16_t foreground, uint16_t background)
{
    const uint8_t* rows = font8x13_cell(code);
    window(x, y, FONT8X13_WIDTH * scale, FONT8X13_HEIGHT * scale);
    for (unsigned row = 0; row < FONT8X13_HEIGHT; ++row) {
        const uint8_t bits = rows[row];
        for (unsigned repeat = 0; repeat < scale; ++repeat) {
            for (unsigned column = 0; column < FONT8X13_WIDTH; ++column) {
                const uint16_t color = (bits & (0x80U >> column)) != 0U ? foreground : background;
                for (unsigned wide = 0; wide < scale; ++wide) {
                    LCD_DATA = color;
                }
            }
        }
    }
}

/* One text row: `text` (Latin-1), padded with blanks to the full width. */
static void draw_row(unsigned y, const char* text, uint16_t foreground, uint16_t background)
{
    unsigned column = 0;
    for (; column < DISPLAY_COLUMNS && text[column] != '\0'; ++column) {
        draw_cell(column * FONT8X13_WIDTH, y, (uint8_t)text[column], foreground, background);
    }
    for (; column < DISPLAY_COLUMNS; ++column) {
        draw_cell(column * FONT8X13_WIDTH, y, ' ', foreground, background);
    }
}

/* --- Text ---------------------------------------------------------------------------------------- */

/* UTF-8 to Latin-1; code points above 0xFF become '?', control characters blanks. */
static void to_latin1(const char* in, char* out, size_t capacity)
{
    size_t used = 0;
    const uint8_t* p = (const uint8_t*)in;
    while (*p != 0U && used + 1U < capacity) {
        uint32_t code = *p++;
        if (code >= 0x80U) {
            unsigned more = code >= 0xF0U ? 3U : code >= 0xE0U ? 2U : code >= 0xC0U ? 1U : 0U;
            code &= more == 3U ? 0x07U : more == 2U ? 0x0FU : 0x1FU;
            for (; more > 0U && (*p & 0xC0U) == 0x80U; --more) {
                code = (code << 6) | (*p++ & 0x3FU);
            }
            if (code > 0xFFU || code < 0xA0U) {
                code = '?';
            }
        } else if (code < 0x20U) {
            code = ' ';
        }
        out[used++] = (char)code;
    }
    out[used] = '\0';
}

static uint16_t color_of(const char* line)
{
    if (strstr(line, "FAIL") != NULL || strstr(line, "Fehler") != NULL) {
        return RED;
    }
    if (strstr(line, "PASS") != NULL) {
        return GREEN;
    }
    if (strstr(line, "Test ") == line || strstr(line, "== ") == line) {
        return YELLOW;
    }
    return WHITE;
}

static void redraw_log(void)
{
    for (unsigned i = 0; i < DISPLAY_LOG_LINES; ++i) {
        draw_row(LOG_Y + i * FONT8X13_HEIGHT, i < g_used ? g_lines[i] : "", i < g_used ? g_colors[i] : WHITE, BLACK);
    }
}

static void append_row(const char* text, uint16_t color)
{
    if (g_used == DISPLAY_LOG_LINES) {
        memmove(g_lines[0], g_lines[1], sizeof(g_lines[0]) * (DISPLAY_LOG_LINES - 1U));
        memmove(&g_colors[0], &g_colors[1], sizeof(g_colors[0]) * (DISPLAY_LOG_LINES - 1U));
        --g_used;
        strncpy(g_lines[g_used], text, DISPLAY_COLUMNS);
        g_lines[g_used][DISPLAY_COLUMNS] = '\0';
        g_colors[g_used] = color;
        ++g_used;
        redraw_log();
        return;
    }
    strncpy(g_lines[g_used], text, DISPLAY_COLUMNS);
    g_lines[g_used][DISPLAY_COLUMNS] = '\0';
    g_colors[g_used] = color;
    draw_row(LOG_Y + g_used * FONT8X13_HEIGHT, g_lines[g_used], color, BLACK);
    ++g_used;
}

/* --- display.h ----------------------------------------------------------------------------------- */

int display_init(void)
{
    bus_init();
    bus_timing(15U, 60U); /* slow enough to read the identifier */
    HAL_Delay(5);
    display_controller_id = read_register(0x00);
    if (display_controller_id != HX8347D_ID) {
        g_ready = 0;
        return -1;
    }
    bus_timing(3U, 10U); /* writes: 14 HCLK = 117 ns per access at 120 MHz */
    controller_init();
    fill(0, 0, WIDTH, HEIGHT, BLACK);
    g_used = 0;
    g_ready = 1;
    return 0;
}

void display_header(const char* text)
{
    if (!g_ready) {
        return;
    }
    char line[DISPLAY_COLUMNS + 1];
    to_latin1(text, line, sizeof(line));
    draw_row(HEADER_Y, line, WHITE, HEADER_BACKGROUND);
}

void display_log(const char* text)
{
    if (!g_ready) {
        return;
    }
    char converted[4U * DISPLAY_COLUMNS + 1U];
    to_latin1(text, converted, sizeof(converted));
    const uint16_t color = color_of(converted);
    const size_t length = strlen(converted);
    char row[DISPLAY_COLUMNS + 1];
    size_t at = 0;
    int first = 1;
    do {
        /* Continuation rows are indented by two blanks. */
        const size_t indent = first ? 0U : 2U;
        const size_t take = length - at < DISPLAY_COLUMNS - indent ? length - at : DISPLAY_COLUMNS - indent;
        memset(row, ' ', indent);
        memcpy(row + indent, converted + at, take);
        row[indent + take] = '\0';
        append_row(row, color);
        at += take;
        first = 0;
    } while (at < length);
}

/* Rows in large letters: where they start below the header, and the gap between two of them. */
#define ROWS_Y (LOG_Y + 6U)
#define ROWS_GAP 4U

void display_rows(const char* const* rows, size_t count)
{
    if (!g_ready) {
        return;
    }
    if (count > DISPLAY_ROWS) {
        count = DISPLAY_ROWS;
    }
    char converted[DISPLAY_ROWS][DISPLAY_COLUMNS + 1];
    size_t longest = 0;
    for (size_t i = 0; i < count; ++i) {
        to_latin1(rows[i], converted[i], sizeof(converted[i]));
        const size_t length = strlen(converted[i]);
        longest = length > longest ? length : longest;
    }
    /* 5 rows of 39 pixels or 7 rows of 26, each with its gap, fit below the header. */
    const unsigned scale = count <= 5U && longest <= DISPLAY_COLUMNS / 3U ? 3U : count <= 7U && longest <= DISPLAY_COLUMNS / 2U ? 2U : 1U;
    if (scale != g_scale) {
        /* Other letters: everything below the header is drawn again. */
        fill(0, LOG_Y, WIDTH, HEIGHT - LOG_Y, BLACK);
        g_scale = scale;
        g_used = 0;
    }
    const unsigned columns = DISPLAY_COLUMNS / scale;
    const unsigned pitch = FONT8X13_HEIGHT * scale + (scale > 1U ? ROWS_GAP : 0U);
    const unsigned top = scale > 1U ? ROWS_Y : LOG_Y;
    for (unsigned i = 0; i < DISPLAY_ROWS; ++i) {
        char text[DISPLAY_COLUMNS + 1]; /* what the row shows: cut at its width */
        strncpy(text, i < count ? converted[i] : "", columns);
        text[columns] = '\0';
        if (i < g_used && strcmp(g_lines[i], text) == 0) {
            continue; /* this row shows it already */
        }
        if (i >= count && i >= g_used) {
            break; /* nothing was here, nothing comes */
        }
        const unsigned y = top + i * pitch;
        unsigned column = 0;
        for (; text[column] != '\0'; ++column) {
            draw_cell_scaled(column * FONT8X13_WIDTH * scale, y, (uint8_t)text[column], scale, WHITE, BLACK);
        }
        /* The rest of the row, where longer text may have been. */
        if (column < columns) {
            fill(column * FONT8X13_WIDTH * scale, y, (columns - column) * FONT8X13_WIDTH * scale, FONT8X13_HEIGHT * scale, BLACK);
        }
        strcpy(g_lines[i], text);
    }
    g_used = (unsigned)count;
}
