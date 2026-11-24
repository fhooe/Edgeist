/* Sensirion SHT4x (SHT40, SHT41, SHT45): humidity and temperature sensor on I2C (address 0x44 for
 * the -AD versions). Hardware abstraction, no Edgeist code.
 *
 * The chip measures on command: high repeatability takes up to 8.3 ms. sht4x_poll() therefore
 * reads the result of the measurement it started the time before and starts the next one, so it
 * never waits; called less often than every 10 ms, every call gives new values. Every word the
 * chip sends carries a CRC-8 (polynomial 0x31, start 0xFF), checked here. */
#ifndef SHT4X_H
#define SHT4X_H

#include "sensor_i2c.h"

#ifdef __cplusplus
extern "C" {
#endif

#define SHT4X_ADDRESS 0x44U

/* Reads the serial number (and so checks that the chip answers with valid CRCs) and starts the
 * first measurement. 0, or -1 if the chip does not answer or is not an SHT4x. */
int sht4x_init(const sensor_i2c_t* device, uint32_t* serial);

/* The result of the last measurement, then starts the next one: 1 with new values, 0 if the
 * measurement is not done yet (values unchanged), -1 on a bus or CRC error. Temperature in degrees
 * Celsius, relative humidity in percent (0 .. 100). */
int sht4x_poll(const sensor_i2c_t* device, float* temperature_c, float* humidity_percent);

#ifdef __cplusplus
}
#endif

#endif /* SHT4X_H */
