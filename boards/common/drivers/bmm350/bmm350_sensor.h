/* Bosch BMM350: 3-axis magnetometer on I2C (address 0x14, or 0x15 with ADSEL high) or I3C.
 * Hardware abstraction, no Edgeist code.
 *
 * The chip's raw values need its own calibration (read from its OTP memory) and a compensation
 * for temperature and cross-axis sensitivity; that is Bosch's BMM350_SensorAPI in bosch/
 * (unchanged, BSD-3-Clause). This file connects that API to a sensor_i2c_t device. */
#ifndef BMM350_SENSOR_H
#define BMM350_SENSOR_H

#include <stdint.h>

#include "sensor_i2c.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BMM350_SENSOR_ADDRESS_LOW 0x14U
#define BMM350_SENSOR_ADDRESS_HIGH 0x15U

/* Starts the chip (OTP, magnetic reset) and continuous measurements at the next output rate at or
 * above `rate_hz` (25, 50, 100 or 200 Hz, with as much averaging as that rate allows); delay_us
 * waits the given number of microseconds. The device must stay valid. 0, or -1 if the chip does
 * not answer or is not a BMM350. */
int bmm350_sensor_init(const sensor_i2c_t* device, uint32_t rate_hz, void (*delay_us)(uint32_t microseconds));

/* The newest magnetic field in microtesla (x y z) and the chip's temperature in degrees Celsius.
 * 0, or -1 on a bus error. */
int bmm350_sensor_read(float field_ut[3], float* temperature_c);

#ifdef __cplusplus
}
#endif

#endif /* BMM350_SENSOR_H */
