#include "ws2812_rmt.h"

#include <stddef.h>

#include "soc/soc_caps.h"

int ws2812_rmt_init(ws2812_rmt_t* led, gpio_num_t gpio)
{
    led->channel = NULL;
    led->encoder = NULL;
    const rmt_tx_channel_config_t channel = {
        .gpio_num = gpio,
        .clk_src = RMT_CLK_SRC_DEFAULT,
        .resolution_hz = 10000000U,
        .mem_block_symbols = SOC_RMT_MEM_WORDS_PER_CHANNEL, /* 64 on the ESP32, 48 on the ESP32-C6 */
        .trans_queue_depth = 2U,
    };
    if (rmt_new_tx_channel(&channel, &led->channel) != ESP_OK) {
        led->channel = NULL;
        return -1;
    }
    const rmt_bytes_encoder_config_t encoder = {
        .bit0 = { .level0 = 1, .duration0 = 3, .level1 = 0, .duration1 = 9 },
        .bit1 = { .level0 = 1, .duration0 = 9, .level1 = 0, .duration1 = 3 },
        .flags.msb_first = 1,
    };
    if (rmt_new_bytes_encoder(&encoder, &led->encoder) != ESP_OK || rmt_enable(led->channel) != ESP_OK) {
        led->encoder = NULL;
        return -1;
    }
    return 0;
}

void ws2812_rmt_set(ws2812_rmt_t* led, uint8_t red, uint8_t green, uint8_t blue)
{
    if (led->channel == NULL || led->encoder == NULL) {
        return;
    }
    const uint8_t grb[3] = { green, red, blue };
    const rmt_transmit_config_t transmit = { .loop_count = 0 };
    if (rmt_transmit(led->channel, led->encoder, grb, sizeof(grb), &transmit) == ESP_OK) {
        (void)rmt_tx_wait_all_done(led->channel, 10);
    }
}
