/* SparkFun Thing Plus - ESP32 WROOM (USB-C): edgeist_board.h on ESP-IDF, the board's own part.
 *
 * ESP32-D0WD-V3 (two Xtensa LX6 cores, 240 MHz, 520 KiB SRAM) in an ESP32-WROOM-32E module
 * with 16 MiB flash. The CH340C bridge carries the console (UART0, 115200 8N1) and the flash
 * download (esptool resets the chip into its ROM loader with DTR/RTS). LEDs: the blue STAT LED
 * on GPIO 13 and a WS2812 RGB LED on GPIO 2 (SparkFun's hardware overview of the board).
 *
 * ESP-IDF's start-up code has set up the clocks (sdkconfig.defaults: 240 MHz), the flash
 * cache and the console before app_main(); board_init() adds the LEDs. Clock, millisecond
 * counter, device ID, storage partition and status lines are those of every ESP-IDF board
 * (boards/common/drivers/espidf_board/edgeist_board_espidf.c).
 *
 * LEDs by meaning (edgeist_board.h): BOARD_LED_OK is the blue STAT LED. The RGB LED shows the
 * most important state: red for BOARD_LED_ERROR, otherwise blue while there is no network
 * link (BOARD_LED_NETWORK), otherwise green with BOARD_LED_OK, otherwise off. */
#include <stdio.h>

#include "driver/gpio.h"
#include "edgeist_board.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"
#include "ws2812_rmt.h" /* boards/common/drivers/ws2812_rmt */

#define STAT_LED_GPIO GPIO_NUM_13
#define RGB_LED_GPIO GPIO_NUM_2
#define RGB_LEVEL 12U /* of 255: bright enough to see, not to dazzle */

static SemaphoreHandle_t g_led_lock;
static int g_leds[3];
static ws2812_rmt_t g_rgb;

static void leds_show(void)
{
    gpio_set_level(STAT_LED_GPIO, g_leds[BOARD_LED_OK] ? 1U : 0U);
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

void board_init(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    const gpio_config_t stat_led = {
        .pin_bit_mask = 1ULL << STAT_LED_GPIO,
        .mode = GPIO_MODE_OUTPUT,
        .pull_up_en = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    (void)gpio_config(&stat_led);
    g_led_lock = xSemaphoreCreateMutex();
    (void)ws2812_rmt_init(&g_rgb, RGB_LED_GPIO);
    leds_show();
}

const char* board_name(void)
{
    return "ESP32-THING-PLUS";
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
