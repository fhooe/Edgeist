/* One addressable RGB LED of the WS2812 kind (WS2812B, SK6812, the "NeoPixel" of many ESP32
 * boards) on the RMT peripheral of an ESP32 chip, with ESP-IDF's RMT driver.
 *
 * Hardware abstraction for boards/<name>/board of the ESP-IDF boards (SparkFun Thing Plus ESP32,
 * CodeCell C6); no Edgeist code. The RMT runs at 10 MHz: a 0 bit is 0.3 us high and 0.9 us low,
 * a 1 bit 0.9 us high and 0.3 us low, 24 bits in the order green, red, blue (the timing of
 * Espressif's led_strip component). */
#ifndef WS2812_RMT_H
#define WS2812_RMT_H

#include <stdint.h>

#include "driver/gpio.h"
#include "driver/rmt_tx.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    rmt_channel_handle_t channel;
    rmt_encoder_handle_t encoder;
} ws2812_rmt_t;

/* Sets up an RMT TX channel on `gpio`. Returns 0, or -1 if the RMT driver refuses (the LED then
 * stays dark and ws2812_rmt_set() does nothing). */
int ws2812_rmt_init(ws2812_rmt_t* led, gpio_num_t gpio);

/* Shows one colour (0..255 per channel). Waits until the frame is out (about 30 us). */
void ws2812_rmt_set(ws2812_rmt_t* led, uint8_t red, uint8_t green, uint8_t blue);

#ifdef __cplusplus
}
#endif

#endif /* WS2812_RMT_H */
