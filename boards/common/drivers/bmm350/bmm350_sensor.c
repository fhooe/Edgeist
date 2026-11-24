/* Bosch BMM350: see bmm350_sensor.h. The bus functions Bosch's API calls, on a sensor_i2c_t. */
#include "bmm350_sensor.h"

#include <string.h>

#include "bmm350.h"

#define WRITE_MAX 16U /* the API writes a few bytes at a time */

static struct bmm350_dev g_dev;
static const sensor_i2c_t* g_device;
static void (*g_delay_us)(uint32_t microseconds);

/* Reads `length` bytes from `reg`; the API asks for its two dummy bytes itself. */
static BMM350_INTF_RET_TYPE bus_read(uint8_t reg, uint8_t* data, uint32_t length, void* context)
{
    (void)context;
    return g_device->write_read(g_device->context, &reg, 1U, data, length) == 0 ? 0 : -1;
}

static BMM350_INTF_RET_TYPE bus_write(uint8_t reg, const uint8_t* data, uint32_t length, void* context)
{
    (void)context;
    uint8_t buffer[1U + WRITE_MAX];
    if (length > WRITE_MAX) {
        return -1;
    }
    buffer[0] = reg;
    memcpy(&buffer[1], data, length);
    return g_device->write(g_device->context, buffer, 1U + length) == 0 ? 0 : -1;
}

static void delay(uint32_t microseconds, void* context)
{
    (void)context;
    g_delay_us(microseconds);
}

int bmm350_sensor_init(const sensor_i2c_t* device, uint32_t rate_hz, void (*delay_us)(uint32_t microseconds))
{
    g_device = device;
    g_delay_us = delay_us;
    memset(&g_dev, 0, sizeof(g_dev));
    g_dev.intf_ptr = NULL;
    g_dev.read = bus_read;
    g_dev.write = bus_write;
    g_dev.delay_us = delay;
    if (bmm350_init(&g_dev) != BMM350_OK) {
        return -1;
    }
    /* The highest averaging each output rate allows (datasheet, table of the ODR/AVG combinations). */
    enum bmm350_data_rates odr = BMM350_DATA_RATE_25HZ;
    enum bmm350_performance_parameters averaging = BMM350_AVERAGING_8;
    if (rate_hz > 100U) {
        odr = BMM350_DATA_RATE_200HZ;
        averaging = BMM350_AVERAGING_2;
    } else if (rate_hz > 50U) {
        odr = BMM350_DATA_RATE_100HZ;
        averaging = BMM350_AVERAGING_4;
    } else if (rate_hz > 25U) {
        odr = BMM350_DATA_RATE_50HZ;
        averaging = BMM350_AVERAGING_8;
    }
    if (bmm350_set_odr_performance(odr, averaging, &g_dev) != BMM350_OK
        || bmm350_enable_axes(BMM350_X_EN, BMM350_Y_EN, BMM350_Z_EN, &g_dev) != BMM350_OK
        || bmm350_set_powermode(BMM350_NORMAL_MODE, &g_dev) != BMM350_OK) {
        return -1;
    }
    return 0;
}

int bmm350_sensor_read(float field_ut[3], float* temperature_c)
{
    struct bmm350_mag_temp_data data;
    if (bmm350_get_compensated_mag_xyz_temp_data(&data, &g_dev) != BMM350_OK) {
        return -1;
    }
    field_ut[0] = data.x;
    field_ut[1] = data.y;
    field_ut[2] = data.z;
    *temperature_c = data.temperature;
    return 0;
}
