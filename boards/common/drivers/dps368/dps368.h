/* Infineon XENSIV DPS368 (and DPS310): barometric pressure and temperature sensor on I2C (address
 * 0x77, or 0x76 with SDO low). Hardware abstraction, no Edgeist code.
 *
 * Runs in background mode: 8 pressure measurements per second with 16-fold oversampling (27.6 ms
 * each, 0.5 Pa noise) and 8 temperature measurements with single sampling; dps368_read() gives the
 * newest results, compensated with the calibration coefficients of the chip. */
#ifndef DPS368_H
#define DPS368_H

#include "sensor_i2c.h"

#ifdef __cplusplus
extern "C" {
#endif

#define DPS368_ADDRESS 0x77U

/* Checks the product ID, waits for the coefficients, reads them and starts the measurements.
 * 0, or -1 if the chip does not answer or is not a DPS3xx. */
int dps368_init(const sensor_i2c_t* device);

/* The newest pressure in Pa and temperature in degrees Celsius. 0, or -1 on a bus error. */
int dps368_read(const sensor_i2c_t* device, float* pressure_pa, float* temperature_c);

#ifdef __cplusplus
}
#endif

#endif /* DPS368_H */
