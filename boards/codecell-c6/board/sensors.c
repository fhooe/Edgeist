/* Microbots CodeCell C6: edgeist_sensors.h on its two sensors. Hardware abstraction, no Edgeist code.
 *
 * The sensors sit behind a regulator (GPIO 18) on one I2C bus (SDA GPIO 8, SCL GPIO 9, 400 kHz):
 *   BNO085 (0x4A)   accelerometer and calibrated gyroscope, reports at twice the sample rate
 *   VCNL4040 (0x60) ambient light (80 ms integration) and proximity
 * The drivers are the common ones of boards/common/drivers; this file powers the sensors, sets up
 * the bus with ESP-IDF's i2c_master driver and lists the channels of the sensors that answered:
 *   accel_x, accel_y, accel_z (m/s2, gravity included), gyro_x, gyro_y, gyro_z (rad/s), light (lux),
 *   proximity (counts). */
#include <stdio.h>

#include "board_pins.h"
#include "bno085.h"
#include "driver/i2c_master.h"
#include "edgeist_sensors.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "vcnl4040.h"

#define I2C_HZ 400000U
#define I2C_TIMEOUT_MS 50
#define I2C_CLOCK_STRETCH_US 10000U /* the BNO085 holds the clock while it prepares data */
#define POWER_UP_MS 150U

static const edgeist_sensor_channel_t k_motion_channels[6] = {
    { "accel_x", "m/s2", 9.81F },
    { "accel_y", "m/s2", 9.81F },
    { "accel_z", "m/s2", 9.81F },
    { "gyro_x", "rad/s", 2.0F },
    { "gyro_y", "rad/s", 2.0F },
    { "gyro_z", "rad/s", 2.0F },
};
static const edgeist_sensor_channel_t k_light_channels[2] = {
    { "light", "lux", 500.0F },
    { "proximity", "counts", 1000.0F },
};

static i2c_master_bus_handle_t g_bus;
static sensor_i2c_t g_light_device;
static sensor_i2c_t g_motion_device;
static bno085_t g_motion;
static int g_have_motion;
static int g_have_light;
static unsigned g_count;

static int bus_write(void* context, const uint8_t* data, size_t size)
{
    return i2c_master_transmit((i2c_master_dev_handle_t)context, data, size, I2C_TIMEOUT_MS) == ESP_OK ? 0 : -1;
}

static int bus_write_read(void* context, const uint8_t* data, size_t write_size, uint8_t* read, size_t read_size)
{
    return i2c_master_transmit_receive((i2c_master_dev_handle_t)context, data, write_size, read, read_size, I2C_TIMEOUT_MS) == ESP_OK ? 0 : -1;
}

static int bus_read(void* context, uint8_t* data, size_t size)
{
    return i2c_master_receive((i2c_master_dev_handle_t)context, data, size, I2C_TIMEOUT_MS) == ESP_OK ? 0 : -1;
}

static uint32_t now_ms(void)
{
    return (uint32_t)(esp_timer_get_time() / 1000);
}

static void sleep_ms(uint32_t milliseconds)
{
    vTaskDelay(pdMS_TO_TICKS(milliseconds));
}

/* Adds the device at `address` to the bus if it answers (a few tries: the BNO085 boots slower). */
static int add_device(uint16_t address, sensor_i2c_t* device)
{
    int answered = 0;
    for (int attempt = 0; attempt < 5 && !answered; ++attempt) {
        answered = i2c_master_probe(g_bus, address, I2C_TIMEOUT_MS) == ESP_OK;
        if (!answered) {
            sleep_ms(50U);
        }
    }
    if (!answered) {
        return -1;
    }
    const i2c_device_config_t config = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address = address,
        .scl_speed_hz = I2C_HZ,
        .scl_wait_us = I2C_CLOCK_STRETCH_US,
    };
    i2c_master_dev_handle_t handle = NULL;
    if (i2c_master_bus_add_device(g_bus, &config, &handle) != ESP_OK) {
        return -1;
    }
    device->write = bus_write;
    device->write_read = bus_write_read;
    device->read = bus_read;
    device->context = handle;
    return 0;
}

int board_sensors_start(uint32_t rate_hz)
{
    if (g_bus != NULL) {
        return (int)g_count;
    }
    (void)gpio_set_level(SENSOR_POWER_GPIO, 1U);
    sleep_ms(POWER_UP_MS);
    const i2c_master_bus_config_t bus = {
        .i2c_port = -1,
        .sda_io_num = SENSOR_SDA_GPIO,
        .scl_io_num = SENSOR_SCL_GPIO,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true,
    };
    if (i2c_new_master_bus(&bus, &g_bus) != ESP_OK) {
        g_bus = NULL;
        printf("Sensors: the I2C bus could not be set up\r\n");
        return -1;
    }
    const uint32_t rate = rate_hz > 0U ? rate_hz : 25U;
    const bno085_clock_t clock = { now_ms, sleep_ms };
    g_have_motion = add_device(BNO085_ADDRESS, &g_motion_device) == 0 && bno085_init(&g_motion, &g_motion_device, 1000000U / (2U * rate), &clock) == 0;
    g_have_light = add_device(VCNL4040_ADDRESS, &g_light_device) == 0 && vcnl4040_init(&g_light_device) == 0;
    g_count = (g_have_motion ? 6U : 0U) + (g_have_light ? 2U : 0U);
    printf("Sensors: motion BNO085 %s, light and proximity VCNL4040 %s: %u channels\r\n", g_have_motion ? "found" : "not found",
        g_have_light ? "found" : "not found", g_count);
    return (int)g_count;
}

unsigned board_sensor_channel_count(void)
{
    return g_count;
}

const edgeist_sensor_channel_t* board_sensor_channel(unsigned index)
{
    if (g_have_motion) {
        if (index < 6U) {
            return &k_motion_channels[index];
        }
        index -= 6U;
    }
    if (g_have_light && index < 2U) {
        return &k_light_channels[index];
    }
    return NULL;
}

int board_sensors_read(float* values, unsigned count)
{
    if (count < g_count) {
        return -1;
    }
    int result = 0;
    unsigned next = 0;
    if (g_have_motion) {
        if (bno085_poll(&g_motion) < 0) {
            result = -1;
        }
        for (unsigned axis = 0; axis < 3U; ++axis) {
            values[next + axis] = g_motion.accel[axis];
            values[next + 3U + axis] = g_motion.gyro[axis];
        }
        next += 6U;
    }
    if (g_have_light) {
        float lux = 0.0F;
        float proximity = 0.0F;
        if (vcnl4040_read(&g_light_device, &lux, &proximity) != 0) {
            result = -1;
        }
        values[next] = lux;
        values[next + 1U] = proximity;
    }
    return result;
}
