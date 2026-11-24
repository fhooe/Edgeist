/* PSOC Edge E84 AI Kit: the I2C buses of the sensors and of the camera connector, as sensor_i2c_t
 * devices for the drivers of boards/common/drivers. Written by hand on the PDL. Hardware
 * abstraction, no Edgeist code.
 *
 *   BOARD_I2C_SENSORS  SCB0 on P8.0 (SCL) and P8.1 (SDA), 1.8 V, 400 kHz: the motion sensor
 *                      BMI270 (0x68), the pressure sensor DPS368 (0x77), the humidity sensor
 *                      SHT4x (0x44); also the audio codec (0x18)
 *   BOARD_I2C_I3C      the I3C bus on P3.0 (SCL) and P3.1 (SDA): the magnetometer BMM350 (0x15),
 *                      which answers as an I2C device until it gets an I3C address. Its pins have
 *                      no SCB, only the chip's I3C controller, so a software master drives them
 *                      (about 200 kHz, with the pins' internal pull-ups: the bus has none).
 *   BOARD_I2C_CAMERA   SCB5 on P17.0 (SCL) and P17.1 (SDA), 3.3 V, 100 kHz: the control bus (SCCB)
 *                      of a camera at the DVP connector, the OV7675 (0x21); in the BSP the bus of
 *                      the display connector too. */
#ifndef BOARD_I2C_H
#define BOARD_I2C_H

#include <stdint.h>

#include "sensor_i2c.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    BOARD_I2C_SENSORS = 0,
    BOARD_I2C_I3C = 1,
    BOARD_I2C_CAMERA = 2,
} board_i2c_bus_t;

/* Sets up the bus (frees it first if a device holds SDA low). 0, or -1 if it does not start. */
int board_i2c_init(board_i2c_bus_t bus);

/* 1 if a device acknowledges `address` (7 bits), else 0. */
int board_i2c_probe(board_i2c_bus_t bus, uint8_t address);

/* The device at `address` of `bus` as a sensor_i2c_t. */
void board_i2c_device(sensor_i2c_t* device, board_i2c_bus_t bus, uint8_t address);

#ifdef __cplusplus
}
#endif

#endif /* BOARD_I2C_H */
