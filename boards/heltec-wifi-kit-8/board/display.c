/* Heltec WiFi Kit 8: the OLED (display.h), on the common SSD1306 driver
 * (boards/common/drivers/ssd1306) and the I2C driver of the ESP8266 RTOS SDK, which drives the bus
 * in software. Rows and status lines come from the network's service task and from the
 * application: a mutex keeps them apart. */
#include "display.h"

#include <stdio.h>
#include <string.h>

#include "board_pins.h"
#include "driver/gpio.h"
#include "driver/i2c.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "ssd1306.h"

#define I2C_PORT I2C_NUM_0
#define I2C_TIMEOUT_TICKS pdMS_TO_TICKS(50)
#define MAX_COLUMNS 25U /* 128 / 5 */
#define BIG_COLUMNS 12U /* in double size */
#define TEXT_ROWS 4U /* 32 / 8 */
#define LOG_ROWS 3U /* below the header */

static ssd1306_t g_display;
static SemaphoreHandle_t g_lock;
static int g_ready;
static int g_bus_installed;
static char g_lines[LOG_ROWS][MAX_COLUMNS + 1U]; /* Latin-1 */
static unsigned g_used;

/* --- Bus (sensor_i2c.h) ------------------------------------------------------------------------- */

static int i2c_write(void* context, const uint8_t* data, size_t size)
{
    const uint8_t address = (uint8_t)(uintptr_t)context;
    i2c_cmd_handle_t command = i2c_cmd_link_create();
    if (command == NULL) {
        return -1;
    }
    (void)i2c_master_start(command);
    (void)i2c_master_write_byte(command, (uint8_t)((address << 1) | I2C_MASTER_WRITE), true);
    (void)i2c_master_write(command, (uint8_t*)data, size, true);
    (void)i2c_master_stop(command);
    const esp_err_t error = i2c_master_cmd_begin(I2C_PORT, command, I2C_TIMEOUT_TICKS);
    i2c_cmd_link_delete(command);
    return error == ESP_OK ? 0 : -1;
}

static void bus_stop(void)
{
    if (g_bus_installed) {
        (void)i2c_driver_delete(I2C_PORT);
        g_bus_installed = 0;
    }
}

static int bus_start(int sda, int scl)
{
    bus_stop();
    i2c_config_t config;
    memset(&config, 0, sizeof(config));
    config.mode = I2C_MODE_MASTER;
    config.sda_io_num = (gpio_num_t)sda;
    config.sda_pullup_en = GPIO_PULLUP_ENABLE;
    config.scl_io_num = (gpio_num_t)scl;
    config.scl_pullup_en = GPIO_PULLUP_ENABLE;
    config.clk_stretch_tick = 300U; /* how long a slave may hold the clock low, in CPU loops */
    if (i2c_driver_install(I2C_PORT, I2C_MODE_MASTER) != ESP_OK) {
        return -1;
    }
    g_bus_installed = 1;
    return i2c_param_config(I2C_PORT, &config) == ESP_OK ? 0 : -1;
}

/* The SSD1306 leaves its reset after the reset line went high (the board's RC network or GPIO 16). */
static void controller_reset(void)
{
    const gpio_config_t config = {
        .pin_bit_mask = 1UL << OLED_RESET_GPIO,
        .mode = GPIO_MODE_OUTPUT,
        .pull_up_en = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    (void)gpio_config(&config);
    (void)gpio_set_level((gpio_num_t)OLED_RESET_GPIO, 0U);
    vTaskDelay(pdMS_TO_TICKS(10));
    (void)gpio_set_level((gpio_num_t)OLED_RESET_GPIO, 1U);
    vTaskDelay(pdMS_TO_TICKS(10));
}

/* --- Text ------------------------------------------------------------------------------------------ */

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

static void append_row(const char* text)
{
    if (g_used == LOG_ROWS) {
        memmove(g_lines[0], g_lines[1], sizeof(g_lines[0]) * (LOG_ROWS - 1U));
        --g_used;
    }
    strncpy(g_lines[g_used], text, MAX_COLUMNS);
    g_lines[g_used][MAX_COLUMNS] = '\0';
    ++g_used;
}

static void lock(void)
{
    (void)xSemaphoreTake(g_lock, portMAX_DELAY);
}

static void unlock(void)
{
    (void)xSemaphoreGive(g_lock);
}

/* --- display.h -------------------------------------------------------------------------------------- */

int display_init(void)
{
    g_lock = xSemaphoreCreateMutex();
    controller_reset();
    const int pins[2][2] = { { OLED_SDA_GPIO, OLED_SCL_GPIO }, { OLED_ALT_SDA_GPIO, OLED_ALT_SCL_GPIO } };
    const sensor_i2c_t bus = { i2c_write, NULL, NULL, (void*)(uintptr_t)SSD1306_I2C_ADDRESS };
    for (unsigned k = 0; k < 2U; ++k) {
        if (bus_start(pins[k][0], pins[k][1]) == 0 && ssd1306_init(&g_display, &bus, OLED_HEIGHT, OLED_ROTATE_180) == 0) {
            printf("Display: SSD1306 on SDA GPIO %d, SCL GPIO %d\r\n", pins[k][0], pins[k][1]);
            g_ready = 1;
            return 0;
        }
    }
    bus_stop();
    printf("Display: no SSD1306 answers, the status display stays off\r\n");
    return -1;
}

void display_header(const char* left, const char* right)
{
    if (!g_ready) {
        return;
    }
    char text_left[MAX_COLUMNS + 1U];
    char text_right[MAX_COLUMNS + 1U];
    to_latin1(left, text_left, sizeof(text_left));
    to_latin1(right, text_right, sizeof(text_right));
    char row[MAX_COLUMNS + 1U];
    memset(row, ' ', MAX_COLUMNS);
    row[MAX_COLUMNS] = '\0';
    const size_t left_length = strlen(text_left);
    const size_t right_length = strlen(text_right);
    memcpy(row, text_left, left_length);
    if (right_length < MAX_COLUMNS) {
        /* At the right edge; over the left text when both do not fit. */
        memcpy(row + MAX_COLUMNS - right_length, text_right, right_length);
    }
    lock();
    ssd1306_text_row(&g_display, 0U, row, 1);
    (void)ssd1306_flush(&g_display);
    unlock();
}

void display_log(const char* text)
{
    if (!g_ready) {
        return;
    }
    char converted[4U * MAX_COLUMNS + 1U];
    to_latin1(text, converted, sizeof(converted));
    const size_t length = strlen(converted);
    lock();
    char row[MAX_COLUMNS + 1U];
    size_t at = 0;
    int first = 1;
    do {
        /* Continuation rows are indented by two blanks. */
        const size_t indent = first ? 0U : 2U;
        const size_t take = length - at < MAX_COLUMNS - indent ? length - at : MAX_COLUMNS - indent;
        memset(row, ' ', indent);
        memcpy(row + indent, converted + at, take);
        row[indent + take] = '\0';
        append_row(row);
        at += take;
        first = 0;
    } while (at < length);
    for (unsigned i = 0; i < LOG_ROWS; ++i) {
        ssd1306_text_row(&g_display, 1U + i, i < g_used ? g_lines[i] : "", 0);
    }
    (void)ssd1306_flush(&g_display);
    unlock();
}

void display_rows(const char* const* rows, size_t count)
{
    if (!g_ready) {
        return;
    }
    if (count > TEXT_ROWS) {
        count = TEXT_ROWS;
    }
    static const char* const idle[] = { "Edgeist" };
    if (count == 0U) {
        rows = idle;
        count = 1U;
    }
    char text[TEXT_ROWS][MAX_COLUMNS + 1U];
    size_t longest = 0;
    for (size_t i = 0; i < count; ++i) {
        to_latin1(rows[i], text[i], sizeof(text[i]));
        const size_t length = strlen(text[i]);
        longest = length > longest ? length : longest;
    }
    lock();
    if (count <= TEXT_ROWS / 2U && longest <= BIG_COLUMNS) {
        for (unsigned i = 0; i < TEXT_ROWS / 2U; ++i) {
            ssd1306_text_row2(&g_display, i, i < count ? text[i] : "");
        }
    } else {
        for (unsigned i = 0; i < TEXT_ROWS; ++i) {
            ssd1306_text_row(&g_display, i, i < count ? text[i] : "", 0);
        }
    }
    (void)ssd1306_flush(&g_display);
    unlock();
}
