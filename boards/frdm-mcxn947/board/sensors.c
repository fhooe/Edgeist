/* FRDM-MCXN947: edgeist_sensors.h on the board's sensors. Hardware abstraction, no Edgeist code.
 * Written by hand.
 *
 *   P3T1755DP (0x48, I3C1 as I2C bus, board_i3c.c)   temperature (degrees Celsius)
 *   touch pad E1 (TSI0 channel 3, P1_3, touch.c)    touch (counts: how far the TSI counter is below
 *                                                    its untouched baseline; about 25 with a finger)
 *
 * The P3T1755DP converts continuously after power-up (12 bits, 0.0625 degrees per step); a read
 * takes its newest value: register 0, two bytes, the upper 12 bits two's complement. */
#include <stdio.h>

#include "board_i3c.h"
#include "edgeist_sensors.h"
#include "touch.h"

#define P3T1755_ADDRESS 0x48U
#define P3T1755_TEMPERATURE 0x00U
#define TOUCH_SCALE 30.0F /* counts of a finger on the pad: 22 to 31 measured on the board (touch.c) */

static const edgeist_sensor_channel_t k_temperature_channel = { "temperature", "C", 25.0F };
static const edgeist_sensor_channel_t k_touch_channel = { "touch", "counts", TOUCH_SCALE };

static sensor_i2c_t g_temperature_device;
static int g_have_temperature;
static int g_have_touch;
static const edgeist_sensor_channel_t* g_channels[2];
static unsigned g_count;

static int read_temperature(float* celsius)
{
    const uint8_t reg = P3T1755_TEMPERATURE;
    uint8_t data[2] = { 0, 0 };
    if (g_temperature_device.write_read(g_temperature_device.context, &reg, 1U, data, sizeof(data)) != 0) {
        return -1;
    }
    const int16_t raw = (int16_t)(uint16_t)((data[0] << 8U) | data[1]);
    *celsius = (float)raw / 256.0F; /* 12 bits in the upper bits: 0.0625 degrees = 16 / 256 */
    return 0;
}

int board_sensors_start(uint32_t rate_hz)
{
    (void)rate_hz;
    g_count = 0;
    if (board_i3c_init() != 0) {
        printf("Sensors: the I3C bus of the temperature sensor (I3C1) does not start\r\n");
        return -1;
    }
    board_i3c_device(&g_temperature_device, P3T1755_ADDRESS);
    float celsius = 0.0F;
    g_have_temperature = read_temperature(&celsius) == 0;
    if (g_have_temperature) {
        g_channels[g_count++] = &k_temperature_channel;
        const long centi = (long)(celsius * 100.0F + (celsius < 0.0F ? -0.5F : 0.5F));
        const unsigned long magnitude = (unsigned long)(centi < 0 ? -centi : centi);
        printf("Sensors: P3T1755DP temperature sensor (0x%02x on I3C1 as I2C, 100 kHz): %s%lu.%02lu C\r\n", P3T1755_ADDRESS,
            centi < 0 ? "-" : "", magnitude / 100UL, magnitude % 100UL);
    } else {
        printf("Sensors: no P3T1755DP temperature sensor\r\n");
    }

    uint32_t baseline = 0;
    g_have_touch = board_touch_start(&baseline) == 0;
    if (g_have_touch) {
        g_channels[g_count++] = &k_touch_channel;
        printf("Sensors: touch pad E1 (TSI0 channel 3, self-capacitance): baseline %lu counts\r\n", (unsigned long)baseline);
    } else {
        printf("Sensors: the touch pad (TSI0) does not finish its scans\r\n");
    }
    return (int)g_count;
}

unsigned board_sensor_channel_count(void)
{
    return g_count;
}

const edgeist_sensor_channel_t* board_sensor_channel(unsigned index)
{
    return index < g_count ? g_channels[index] : NULL;
}

int board_sensors_read(float* values, unsigned count)
{
    float sample[2] = { 0.0F, 0.0F };
    unsigned n = 0;
    int result = 0;
    if (g_have_temperature) {
        if (read_temperature(&sample[n]) != 0) {
            result = -1;
        }
        ++n;
    }
    if (g_have_touch) {
        int32_t delta = 0;
        if (board_touch_read(&delta) != 0) {
            result = -1;
        }
        sample[n++] = (float)delta;
    }
    for (unsigned i = 0; i < count && i < n; ++i) {
        values[i] = sample[i];
    }
    return result;
}
