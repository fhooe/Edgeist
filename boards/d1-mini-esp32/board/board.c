/* D1 Mini ESP32: edgeist_board.h on ESP-IDF, the board's own part.
 *
 * ESP32-D0WDQ6 of revision v1.0 (two Xtensa LX6 cores, 240 MHz, 520 KiB SRAM) in an
 * ESP32-WROOM-32 module with 4 MiB flash, on a board of the size of a Wemos D1 Mini. The CP2104
 * bridge carries the console (UART0, 115200 8N1) and the flash download (esptool resets the chip
 * into its ROM loader with DTR/RTS). One blue LED on GPIO 2, which lights when the pin is high.
 * GPIO 2 is also a strapping pin: it must not be high while the chip starts in its ROM loader,
 * which the LED (towards ground) does not do.
 *
 * ESP-IDF's start-up code has set up the clocks (sdkconfig.defaults: 240 MHz), the flash cache
 * and the console before app_main(); board_init() adds the LED. Clock, millisecond counter,
 * device ID, storage partition and status lines are those of every ESP-IDF board
 * (boards/common/drivers/espidf_board/edgeist_board_espidf.c).
 *
 * LEDs by meaning (edgeist_board.h): the one LED shows the most important state, by a pattern
 * that a timer of 8 Hz steps, as on the Wemos LOLIN32: fast blinking (4 Hz) for BOARD_LED_ERROR,
 * otherwise slow blinking (1 Hz) while there is no network link (BOARD_LED_NETWORK), otherwise
 * lit with BOARD_LED_OK, otherwise dark. */
#include <stdio.h>

#include "driver/gpio.h"
#include "edgeist_board.h"
#include "esp_timer.h"

#define LED_GPIO GPIO_NUM_2
#define LED_ON_LEVEL 1U /* the LED lights when GPIO 2 is high */
#define PATTERN_STEP_US 125000 /* 8 steps per second */

static volatile int g_leds[3];
static volatile unsigned g_step;
static esp_timer_handle_t g_pattern;

static void led_set(int on)
{
    (void)gpio_set_level(LED_GPIO, on ? LED_ON_LEVEL : 1U - LED_ON_LEVEL);
}

/* esp_timer task, every PATTERN_STEP_US. */
static void pattern_step(void* argument)
{
    (void)argument;
    const unsigned step = ++g_step;
    if (g_leds[BOARD_LED_ERROR]) {
        led_set((step & 1U) != 0U); /* 4 Hz */
    } else if (g_leds[BOARD_LED_NETWORK]) {
        led_set((step & 4U) != 0U); /* 1 Hz */
    } else {
        led_set(g_leds[BOARD_LED_OK]);
    }
}

void board_init(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    const gpio_config_t led = {
        .pin_bit_mask = 1ULL << LED_GPIO,
        .mode = GPIO_MODE_OUTPUT,
        .pull_up_en = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    (void)gpio_config(&led);
    led_set(0);
    const esp_timer_create_args_t pattern = {
        .callback = pattern_step,
        .name = "led_pattern",
    };
    if (esp_timer_create(&pattern, &g_pattern) == ESP_OK) {
        (void)esp_timer_start_periodic(g_pattern, PATTERN_STEP_US);
    }
}

const char* board_name(void)
{
    return "D1-MINI-ESP32";
}

/* Only records the state: the pattern timer shows it within 125 ms. */
void board_led(board_led_t led, int on)
{
    if ((unsigned)led > (unsigned)BOARD_LED_ERROR) {
        return;
    }
    g_leds[led] = on != 0;
}
