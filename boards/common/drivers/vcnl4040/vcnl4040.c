#include "vcnl4040.h"

#define REG_ALS_CONF 0x00U /* ALS_CONF (low byte), reserved (high byte) */
#define REG_PS_CONF1_2 0x03U /* PS_CONF1 (low), PS_CONF2 (high) */
#define REG_PS_CONF3_MS 0x04U /* PS_CONF3 (low), PS_MS (high) */
#define REG_PS_DATA 0x08U
#define REG_ALS_DATA 0x09U
#define REG_ID 0x0CU
#define DEVICE_ID 0x0186U

/* ALS on (ALS_SD = 0), integration 80 ms, no interrupt. */
#define ALS_CONF_80MS 0x0000U
/* PS_CONF1: duty 1/40, persistence 1, integration 8T, PS on; PS_CONF2: 16-bit output (PS_HD). */
#define PS_CONF1_2 0x080EU
/* PS_CONF3: defaults; PS_MS: white channel on, normal operation, LED current 100 mA. */
#define PS_CONF3_MS 0x0200U
#define LUX_PER_COUNT_80MS 0.1F

static int write_register(const sensor_i2c_t* device, uint8_t reg, uint16_t value)
{
    const uint8_t data[3] = { reg, (uint8_t)(value & 0xFFU), (uint8_t)(value >> 8) };
    return device->write(device->context, data, sizeof(data));
}

static int read_register(const sensor_i2c_t* device, uint8_t reg, uint16_t* value)
{
    uint8_t data[2] = { 0, 0 };
    if (device->write_read(device->context, &reg, 1U, data, sizeof(data)) != 0) {
        return -1;
    }
    *value = (uint16_t)(data[0] | ((uint16_t)data[1] << 8));
    return 0;
}

int vcnl4040_init(const sensor_i2c_t* device)
{
    uint16_t id = 0;
    if (read_register(device, REG_ID, &id) != 0 || id != DEVICE_ID) {
        return -1;
    }
    if (write_register(device, REG_ALS_CONF, ALS_CONF_80MS) != 0 || write_register(device, REG_PS_CONF1_2, PS_CONF1_2) != 0
        || write_register(device, REG_PS_CONF3_MS, PS_CONF3_MS) != 0) {
        return -1;
    }
    return 0;
}

int vcnl4040_read(const sensor_i2c_t* device, float* lux, float* proximity)
{
    uint16_t als = 0;
    uint16_t ps = 0;
    if (read_register(device, REG_ALS_DATA, &als) != 0 || read_register(device, REG_PS_DATA, &ps) != 0) {
        return -1;
    }
    *lux = (float)als * LUX_PER_COUNT_80MS;
    *proximity = (float)ps;
    return 0;
}
