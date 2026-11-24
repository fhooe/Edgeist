/* PSOC Edge E84 AI Kit: edgeist_sensors.h on the kit's sensors. Hardware abstraction, no Edgeist
 * code. Written by hand.
 *
 *   BMI270 (0x68, I2C bus of the sensors)   accel_x/y/z (m/s2, gravity included), gyro_x/y/z (rad/s)
 *   BMM350 (0x15, I3C bus, as I2C device)   mag_x/y/z (uT)
 *   DPS368 (0x77, I2C bus of the sensors)   pressure (hPa)
 *   SHT4x  (0x44, I2C bus of the sensors)   temperature (degrees Celsius), humidity (percent)
 *   two PDM microphones (sound.c)            sound_1, sound_2: the level of each since the last
 *                                            sample (dB relative to full scale)
 *   BGT60TR13C radar (radar.c, SPI)          radar_distance (m): the strongest reflection;
 *                                            radar_motion (dB): the change since the last frame
 *
 * The drivers are the common ones of boards/common/drivers; this file sets up the buses
 * (board_i2c.c) and lists the channels of the sensors that answered. */
#include <stdio.h>

#include "FreeRTOS.h"
#include "bmi270.h"
#include "bmm350_sensor.h"
#include "board_i2c.h"
#include "cy_syslib.h"
#include "dps368.h"
#include "edgeist_sensors.h"
#include "sht4x.h"
#include "radar.h"
#include "sound.h"
#include "task.h"

static const edgeist_sensor_channel_t k_motion_channels[6] = {
    { "accel_x", "m/s2", 9.81F },
    { "accel_y", "m/s2", 9.81F },
    { "accel_z", "m/s2", 9.81F },
    { "gyro_x", "rad/s", 2.0F },
    { "gyro_y", "rad/s", 2.0F },
    { "gyro_z", "rad/s", 2.0F },
};
static const edgeist_sensor_channel_t k_magnetic_channels[3] = {
    { "mag_x", "uT", 50.0F },
    { "mag_y", "uT", 50.0F },
    { "mag_z", "uT", 50.0F },
};
static const edgeist_sensor_channel_t k_pressure_channel = { "pressure", "hPa", 1000.0F };
static const edgeist_sensor_channel_t k_climate_channels[2] = {
    { "temperature", "C", 25.0F },
    { "humidity", "%", 50.0F },
};
static const edgeist_sensor_channel_t k_sound_channels[BOARD_SOUND_MICROPHONES] = {
    { "sound_1", "dBFS", 60.0F },
    { "sound_2", "dBFS", 60.0F },
};
static const edgeist_sensor_channel_t k_radar_channels[2] = {
    { "radar_distance", "m", 2.0F },
    { "radar_motion", "dB", 30.0F },
};

static sensor_i2c_t g_motion_device;
static sensor_i2c_t g_magnetic_device;
static sensor_i2c_t g_pressure_device;
static sensor_i2c_t g_climate_device;
static int g_have_motion;
static int g_have_magnetic;
static int g_have_pressure;
static int g_have_climate;
static int g_have_sound;
static int g_have_radar;
static float g_radar_distance; /* a frame every call: its last values */
static float g_radar_motion;
static const edgeist_sensor_channel_t* g_channels[EDGEIST_SENSOR_MAX_CHANNELS];
static unsigned g_count;
static float g_temperature; /* the SHT4x measures between two calls: its last values */
static float g_humidity;

static void delay_us(uint32_t microseconds)
{
    if (microseconds >= 1000U) {
        vTaskDelay(pdMS_TO_TICKS((microseconds + 999U) / 1000U));
    } else {
        Cy_SysLib_DelayUs((uint16_t)microseconds);
    }
}

static void add_channels(const edgeist_sensor_channel_t* channels, unsigned count)
{
    for (unsigned i = 0; i < count && g_count < EDGEIST_SENSOR_MAX_CHANNELS; ++i) {
        g_channels[g_count++] = &channels[i];
    }
}

int board_sensors_start(uint32_t rate_hz)
{
    g_count = 0;
    if (board_i2c_init(BOARD_I2C_SENSORS) != 0) {
        printf("Sensors: the I2C bus of the sensors (SCB0) does not start\r\n");
        return -1;
    }
    const int i3c_bus = board_i2c_init(BOARD_I2C_I3C) == 0;

    board_i2c_device(&g_motion_device, BOARD_I2C_SENSORS, BMI270_ADDRESS);
    const int motion = bmi270_init(&g_motion_device, delay_us);
    g_have_motion = motion == 0;
    if (g_have_motion) {
        add_channels(k_motion_channels, 6U);
        printf("Sensors: BMI270 motion sensor (0x%02x): acceleration 100 Hz +-8 g, rotation 200 Hz +-2000 deg/s\r\n", BMI270_ADDRESS);
    } else {
        printf("Sensors: no BMI270 motion sensor (%s)\r\n", motion == -2 ? "configuration not accepted" : "no answer");
    }

    board_i2c_device(&g_magnetic_device, BOARD_I2C_I3C, BMM350_SENSOR_ADDRESS_HIGH);
    g_have_magnetic = i3c_bus && bmm350_sensor_init(&g_magnetic_device, rate_hz, delay_us) == 0;
    if (g_have_magnetic) {
        add_channels(k_magnetic_channels, 3U);
        printf("Sensors: BMM350 magnetometer (0x%02x on the I3C bus)\r\n", BMM350_SENSOR_ADDRESS_HIGH);
    } else {
        printf("Sensors: no BMM350 magnetometer\r\n");
    }

    board_i2c_device(&g_pressure_device, BOARD_I2C_SENSORS, DPS368_ADDRESS);
    g_have_pressure = dps368_init(&g_pressure_device) == 0;
    if (g_have_pressure) {
        add_channels(&k_pressure_channel, 1U);
        printf("Sensors: DPS368 pressure sensor (0x%02x): 8 per second, 16-fold oversampling\r\n", DPS368_ADDRESS);
    } else {
        printf("Sensors: no DPS368 pressure sensor\r\n");
    }

    board_i2c_device(&g_climate_device, BOARD_I2C_SENSORS, SHT4X_ADDRESS);
    uint32_t serial = 0;
    g_have_climate = sht4x_init(&g_climate_device, &serial) == 0;
    if (g_have_climate) {
        add_channels(k_climate_channels, 2U);
        printf("Sensors: SHT4x humidity sensor (0x%02x, serial %08lx)\r\n", SHT4X_ADDRESS, (unsigned long)serial);
    } else {
        printf("Sensors: no SHT4x humidity sensor\r\n");
    }

    g_have_sound = board_sound_start() == 0;
    if (g_have_sound) {
        float levels[BOARD_SOUND_MICROPHONES];
        (void)board_sound_levels(levels); /* from now on */
        add_channels(k_sound_channels, BOARD_SOUND_MICROPHONES);
        printf("Sensors: two PDM microphones (16.3 kHz, level per sample)\r\n");
    } else {
        printf("Sensors: no PDM microphones (the audio clock CLK_HF7 is off: flash the starter of this build)\r\n");
    }

    g_have_radar = board_radar_start() == 0;
    if (g_have_radar) {
        add_channels(k_radar_channels, 2U);
        printf("Sensors: BGT60TR13C radar (SPI): a frame of 16 chirps x 128 samples per sample, 61.02 to 61.48 GHz\r\n");
    } else {
        printf("Sensors: no BGT60TR13C radar\r\n");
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
    float sample[EDGEIST_SENSOR_MAX_CHANNELS] = { 0 };
    unsigned n = 0;
    int result = 0;
    if (g_have_motion) {
        if (bmi270_read(&g_motion_device, &sample[n], &sample[n + 3U]) != 0) {
            result = -1;
        }
        n += 6U;
    }
    if (g_have_magnetic) {
        float temperature = 0.0F;
        if (bmm350_sensor_read(&sample[n], &temperature) != 0) {
            result = -1;
        }
        n += 3U;
    }
    if (g_have_pressure) {
        float pressure = 0.0F;
        float temperature = 0.0F;
        if (dps368_read(&g_pressure_device, &pressure, &temperature) != 0) {
            result = -1;
        }
        sample[n++] = pressure / 100.0F;
    }
    if (g_have_climate) {
        if (sht4x_poll(&g_climate_device, &g_temperature, &g_humidity) < 0) {
            result = -1;
        }
        sample[n++] = g_temperature;
        sample[n++] = g_humidity;
    }
    if (g_have_sound) {
        (void)board_sound_levels(&sample[n]);
        n += BOARD_SOUND_MICROPHONES;
    }
    if (g_have_radar) {
        if (board_radar_poll(&g_radar_distance, &g_radar_motion) < 0) {
            result = -1;
        }
        sample[n++] = g_radar_distance;
        sample[n++] = g_radar_motion;
    }
    for (unsigned i = 0; i < count && i < n; ++i) {
        values[i] = sample[i];
    }
    return result;
}
