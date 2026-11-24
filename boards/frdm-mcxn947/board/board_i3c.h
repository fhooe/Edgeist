/* FRDM-MCXN947: the I3C bus of the on-board temperature sensor P3T1755DP, used as an I2C bus.
 * Hardware abstraction, no Edgeist code. Written by hand on the register definitions of the
 * MCUXpresso SDK device header (PERI_I3C.h); the sequence follows NXP's I3C driver fsl_i3c.c.
 *
 * I3C1 is the controller: SDA P1_16, SCL P1_17, pull-up control I3C1_PUR P1_11 (through R169 and
 * the 1 kOhm R53 to SDA). The P3T1755DP (0x48) is an I3C target that answers legacy I2C messages at
 * its static address until it gets a dynamic one, so the bus runs I2C messages only (100 kHz). */
#ifndef BOARD_I3C_H
#define BOARD_I3C_H

#include <stdint.h>

#include "sensor_i2c.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Clocks, pins and the controller of I3C1. 0, or -1 if the controller does not come up. */
int board_i3c_init(void);

/* The device at the 7-bit `address` on the bus, for the drivers of boards/common/drivers. */
void board_i3c_device(sensor_i2c_t* device, uint8_t address);

#ifdef __cplusplus
}
#endif

#endif /* BOARD_I3C_H */
