/* Bosch BMI270: see bmi270.h. Written from the datasheet (BMI270, revision 1.5): the
 * initialization of its section 4.4 (quick start) and the register map of section 5. */
#include "bmi270.h"

#include <string.h>

#define REG_CHIP_ID 0x00U
#define REG_DATA_ACC_X 0x0CU /* accelerometer x y z, then gyroscope x y z: 16 bits each, low byte first */
#define REG_INTERNAL_STATUS 0x21U
#define REG_ACC_CONF 0x40U
#define REG_ACC_RANGE 0x41U
#define REG_GYR_CONF 0x42U
#define REG_GYR_RANGE 0x43U
#define REG_INIT_CTRL 0x59U
#define REG_INIT_ADDR_0 0x5BU
#define REG_INIT_DATA 0x5EU
#define REG_PWR_CONF 0x7CU
#define REG_PWR_CTRL 0x7DU
#define REG_CMD 0x7EU

#define CHIP_ID 0x24U
#define CMD_SOFT_RESET 0xB6U
#define STATUS_INIT_OK 0x01U
#define PWR_CONF_NO_POWER_SAVE 0x00U
#define PWR_CONF_RUNNING 0x02U /* FIFO self wake-up, no advanced power saving */
#define PWR_CTRL_ACC_GYR_TEMP 0x0EU
#define ACC_CONF_100HZ 0xA8U /* filter performance, normal bandwidth, 100 Hz */
#define ACC_RANGE_8G 0x02U
#define GYR_CONF_200HZ 0xA9U /* filter performance, normal bandwidth, 200 Hz */
#define GYR_RANGE_2000DPS 0x00U

#define CHUNK 128U /* bytes of the configuration file per write */
#define GRAVITY 9.80665F
#define ACC_PER_COUNT (8.0F * GRAVITY / 32768.0F)
#define GYR_PER_COUNT (2000.0F / 32768.0F * 3.14159265F / 180.0F)

static int write_register(const sensor_i2c_t* device, uint8_t reg, uint8_t value)
{
    const uint8_t data[2] = { reg, value };
    return device->write(device->context, data, sizeof(data));
}

static int read_register(const sensor_i2c_t* device, uint8_t reg, uint8_t* value)
{
    return device->write_read(device->context, &reg, 1U, value, 1U);
}

/* The configuration file in chunks, each at its word address (INIT_ADDR_0/1). */
static int load_configuration(const sensor_i2c_t* device)
{
    static uint8_t buffer[1U + CHUNK];
    for (uint32_t offset = 0; offset < BMI270_CONFIG_FILE_SIZE; offset += CHUNK) {
        const uint8_t address[3] = { REG_INIT_ADDR_0, (uint8_t)((offset / 2U) & 0x0FU), (uint8_t)((offset / 2U) >> 4U) };
        buffer[0] = REG_INIT_DATA;
        memcpy(&buffer[1], &bmi270_config_file[offset], CHUNK);
        if (device->write(device->context, address, sizeof(address)) != 0 || device->write(device->context, buffer, sizeof(buffer)) != 0) {
            return -1;
        }
    }
    return 0;
}

int bmi270_init(const sensor_i2c_t* device, void (*delay_us)(uint32_t microseconds))
{
    uint8_t id = 0;
    if (read_register(device, REG_CHIP_ID, &id) != 0 || id != CHIP_ID) {
        return -1;
    }
    /* After the reset the chip answers again within a few milliseconds (until then it does not
       acknowledge): the first write is repeated until it does. */
    (void)write_register(device, REG_CMD, CMD_SOFT_RESET);
    int written = -1;
    for (int attempt = 0; attempt < 20 && written != 0; ++attempt) {
        delay_us(2000U);
        written = write_register(device, REG_PWR_CONF, PWR_CONF_NO_POWER_SAVE);
    }
    if (written != 0) {
        return -1;
    }
    delay_us(450U);
    if (write_register(device, REG_INIT_CTRL, 0x00U) != 0 || load_configuration(device) != 0
        || write_register(device, REG_INIT_CTRL, 0x01U) != 0) {
        return -1;
    }
    /* The chip checks the file: done within 20 ms. */
    uint8_t status = 0;
    for (int attempt = 0; attempt < 10 && (status & 0x0FU) != STATUS_INIT_OK; ++attempt) {
        delay_us(10000U);
        if (read_register(device, REG_INTERNAL_STATUS, &status) != 0) {
                return -1;
        }
    }
    if ((status & 0x0FU) != STATUS_INIT_OK) {
        return -2;
    }
    if (write_register(device, REG_PWR_CTRL, PWR_CTRL_ACC_GYR_TEMP) != 0
        || write_register(device, REG_ACC_CONF, ACC_CONF_100HZ) != 0
        || write_register(device, REG_ACC_RANGE, ACC_RANGE_8G) != 0
        || write_register(device, REG_GYR_CONF, GYR_CONF_200HZ) != 0
        || write_register(device, REG_GYR_RANGE, GYR_RANGE_2000DPS) != 0
        || write_register(device, REG_PWR_CONF, PWR_CONF_RUNNING) != 0) {
        return -1;
    }
    return 0;
}

int bmi270_read(const sensor_i2c_t* device, float acceleration[3], float rotation[3])
{
    const uint8_t reg = REG_DATA_ACC_X;
    uint8_t raw[12] = { 0 };
    if (device->write_read(device->context, &reg, 1U, raw, sizeof(raw)) != 0) {
        return -1;
    }
    for (unsigned axis = 0; axis < 3U; ++axis) {
        const int16_t a = (int16_t)(uint16_t)((uint16_t)raw[2U * axis] | ((uint16_t)raw[2U * axis + 1U] << 8U));
        const int16_t g = (int16_t)(uint16_t)((uint16_t)raw[6U + 2U * axis] | ((uint16_t)raw[6U + 2U * axis + 1U] << 8U));
        acceleration[axis] = (float)a * ACC_PER_COUNT;
        rotation[axis] = (float)g * GYR_PER_COUNT;
    }
    return 0;
}
