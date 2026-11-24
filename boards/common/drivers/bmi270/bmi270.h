/* Bosch BMI270: 6-axis motion sensor (accelerometer and gyroscope) on I2C (address 0x68, or 0x69
 * with SDO high). Hardware abstraction, no Edgeist code.
 *
 * The chip measures only after it has been given its configuration file (bmi270_config.c, from
 * Bosch's BMI270_SensorAPI). bmi270_init() loads it and starts both sensors: accelerometer at
 * 100 Hz, +-8 g, gyroscope at 200 Hz, +-2000 deg/s, both with their normal filters. */
#ifndef BMI270_H
#define BMI270_H

#include <stdint.h>

#include "sensor_i2c.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BMI270_ADDRESS 0x68U
#define BMI270_CONFIG_FILE_SIZE 8192U

/* The configuration file (bmi270_config.c). */
extern const uint8_t bmi270_config_file[BMI270_CONFIG_FILE_SIZE];

/* Checks the chip ID, resets the chip, loads its configuration file and starts the measurements;
 * delay_us waits the given number of microseconds. 0, or -1 if the chip does not answer, is not a
 * BMI270 or does not accept its configuration (-2). */
int bmi270_init(const sensor_i2c_t* device, void (*delay_us)(uint32_t microseconds));

/* The newest acceleration in m/s2 (gravity included) and rotation rate in rad/s, x y z each.
 * 0, or -1 on a bus error. */
int bmi270_read(const sensor_i2c_t* device, float acceleration[3], float rotation[3]);

#ifdef __cplusplus
}
#endif

#endif /* BMI270_H */
