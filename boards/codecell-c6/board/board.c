/* Microbots CodeCell C6: edgeist_board.h on ESP-IDF, the board's own part.
 *
 * ESP32-C6FH8: one RISC-V core (RV32IMAC, no FPU) at 160 MHz, 512 KiB SRAM, 8 MiB flash in the
 * package. The USB-C connector goes to the chip's USB-Serial/JTAG unit: console and flash
 * download, no USB-UART bridge. Pins (Microbots' CodeCell library, src/CodeCell.h):
 *   GPIO 19  data of the addressable RGB LED (WS2812 protocol, green-red-blue)
 *   GPIO 20  transistor that powers the RGB LED (high: on)
 *   GPIO 18  enable of the sensors' regulator (high: on); off until board_sensors_start() (sensors.c)
 *   GPIO 8/9 I2C SDA/SCL of the VCNL4040 (0x60, light and proximity) and BNO085 (0x4A, motion)
 *   GPIO 0   USB power present, GPIO 4 battery voltage (half, ADC)
 *   GPIO 1, 2, 3, 21, 22, 23 free for the user
 *
 * ESP-IDF's start-up code has set up the clock (sdkconfig.defaults: 160 MHz), the flash cache
 * and the console before app_main(); board_init() adds the LED. Clock, millisecond counter,
 * device ID, storage partition and status lines are those of every ESP-IDF board
 * (boards/common/drivers/espidf_board/edgeist_board_espidf.c).
 *
 * LEDs by meaning (edgeist_board.h): the one RGB LED shows the most important state: red for
 * BOARD_LED_ERROR, otherwise blue while there is no network link (BOARD_LED_NETWORK), otherwise
 * green with BOARD_LED_OK, otherwise off. */
#include <stdio.h>

#include "board_pins.h"
#include "driver/gpio.h"
#include "edgeist_board.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "ws2812_rmt.h" /* boards/common/drivers/ws2812_rmt */

#define RGB_LEVEL 8U /* of 255: the LED is bright, Microbots' library uses 7 */

static SemaphoreHandle_t g_led_lock;
static int g_leds[3];
static ws2812_rmt_t g_rgb;

static void leds_show(void)
{
    if (g_leds[BOARD_LED_ERROR]) {
        ws2812_rmt_set(&g_rgb, RGB_LEVEL, 0U, 0U);
    } else if (g_leds[BOARD_LED_NETWORK]) {
        ws2812_rmt_set(&g_rgb, 0U, 0U, RGB_LEVEL);
    } else if (g_leds[BOARD_LED_OK]) {
        ws2812_rmt_set(&g_rgb, 0U, RGB_LEVEL, 0U);
    } else {
        ws2812_rmt_set(&g_rgb, 0U, 0U, 0U);
    }
}

static void output(gpio_num_t pin, uint32_t level)
{
    const gpio_config_t config = {
        .pin_bit_mask = 1ULL << pin,
        .mode = GPIO_MODE_OUTPUT,
        .pull_up_en = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    (void)gpio_config(&config);
    (void)gpio_set_level(pin, level);
}

void board_init(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    output(SENSOR_POWER_GPIO, 0U); /* powered by board_sensors_start() when an application uses them */
    output(RGB_POWER_GPIO, 1U);
    g_led_lock = xSemaphoreCreateMutex();
    (void)ws2812_rmt_init(&g_rgb, RGB_LED_GPIO);
    leds_show();
}

const char* board_name(void)
{
    return "CODECELL-C6";
}

/* Called from the application and from the network layer's event handlers: one at a time. */
void board_led(board_led_t led, int on)
{
    if ((unsigned)led > (unsigned)BOARD_LED_ERROR) {
        return;
    }
    if (g_led_lock != NULL) {
        (void)xSemaphoreTake(g_led_lock, portMAX_DELAY);
    }
    if (g_leds[led] != (on != 0)) {
        g_leds[led] = on != 0;
        leds_show();
    }
    if (g_led_lock != NULL) {
        (void)xSemaphoreGive(g_led_lock);
    }
}
