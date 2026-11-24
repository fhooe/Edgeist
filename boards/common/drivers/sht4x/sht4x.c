/* Sensirion SHT4x: see sht4x.h. Written from the datasheet (SHT4x, version 6.6). */
#include "sht4x.h"

#define COMMAND_MEASURE_HIGH 0xFDU /* high repeatability, 8.3 ms at most */
#define COMMAND_SERIAL 0x89U

static uint8_t crc8(const uint8_t* data, unsigned size)
{
    uint8_t crc = 0xFFU;
    for (unsigned i = 0; i < size; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit) {
            const unsigned shifted = (unsigned)crc << 1U;
            crc = (uint8_t)((crc & 0x80U) != 0U ? shifted ^ 0x31U : shifted);
        }
    }
    return crc;
}

/* Two words with their CRCs: 0, or -1 if a CRC is wrong. */
static int words(const uint8_t raw[6], uint16_t* first, uint16_t* second)
{
    if (crc8(&raw[0], 2U) != raw[2] || crc8(&raw[3], 2U) != raw[5]) {
        return -1;
    }
    *first = (uint16_t)((raw[0] << 8U) | raw[1]);
    *second = (uint16_t)((raw[3] << 8U) | raw[4]);
    return 0;
}

static int start(const sensor_i2c_t* device)
{
    const uint8_t command = COMMAND_MEASURE_HIGH;
    return device->write(device->context, &command, 1U);
}

int sht4x_init(const sensor_i2c_t* device, uint32_t* serial)
{
    const uint8_t command = COMMAND_SERIAL;
    uint8_t raw[6] = { 0 };
    uint16_t high = 0;
    uint16_t low = 0;
    if (device->write(device->context, &command, 1U) != 0) {
        return -1;
    }
    /* The answer is ready within 1 ms; until then the chip does not acknowledge its address. */
    int result = -1;
    for (int attempt = 0; attempt < 1000 && result != 0; ++attempt) {
        result = device->read(device->context, raw, sizeof(raw));
    }
    if (result != 0 || words(raw, &high, &low) != 0) {
        return -1;
    }
    if (serial != NULL) {
        *serial = ((uint32_t)high << 16U) | low;
    }
    return start(device);
}

int sht4x_poll(const sensor_i2c_t* device, float* temperature_c, float* humidity_percent)
{
    uint8_t raw[6] = { 0 };
    if (device->read(device->context, raw, sizeof(raw)) != 0) {
        return 0; /* still measuring: the chip does not acknowledge a read */
    }
    uint16_t temperature = 0;
    uint16_t humidity = 0;
    const int valid = words(raw, &temperature, &humidity) == 0;
    if (start(device) != 0 || !valid) {
        return -1;
    }
    *temperature_c = -45.0F + 175.0F * (float)temperature / 65535.0F;
    float rh = -6.0F + 125.0F * (float)humidity / 65535.0F;
    *humidity_percent = rh < 0.0F ? 0.0F : (rh > 100.0F ? 100.0F : rh);
    return 1;
}
