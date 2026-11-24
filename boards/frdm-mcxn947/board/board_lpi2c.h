/* FRDM-MCXN947: an LP_FLEXCOMM as I2C controller (LPI2C), for the control bus of the camera.
 * Hardware abstraction, no Edgeist code. Written by hand on the register definitions of the SDK
 * device header (PERI_LPI2C.h). */
#ifndef BOARD_LPI2C_H
#define BOARD_LPI2C_H

#include <stdint.h>

#include "board_hal.h"
#include "sensor_i2c.h"

#ifdef __cplusplus
extern "C" {
#endif

/* A device on an LPI2C bus: the bus and the 7-bit address (the context of its sensor_i2c_t). */
typedef struct {
    LPI2C_Type* bus;
    uint8_t address;
} board_lpi2c_device_t;

/* Sets up LP_FLEXCOMM `instance` as LPI2C controller at 100 kHz, clocked by the 12 MHz FRO. The pins
 * are the caller's. 0, or -1 if the LP_FLEXCOMM has no LPI2C. */
int board_lpi2c_init(uint32_t instance, LPI2C_Type* bus);

/* `device` (kept by the caller) as sensor_i2c_t for the drivers of boards/common/drivers. */
void board_lpi2c_device(sensor_i2c_t* i2c, board_lpi2c_device_t* device);

#ifdef __cplusplus
}
#endif

#endif /* BOARD_LPI2C_H */
