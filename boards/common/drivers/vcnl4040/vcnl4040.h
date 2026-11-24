/* Vishay VCNL4040: ambient light and proximity sensor on I2C (address 0x60), 16-bit registers
 * written and read low byte first. Hardware abstraction, no Edgeist code.
 *
 * Configured for continuous measurement: ambient light with 80 ms integration (0.1 lux per
 * count, up to 6553 lux), proximity with 16-bit output, integration time 8T, IR LED at 100 mA
 * with a duty of 1/40. */
#ifndef VCNL4040_H
#define VCNL4040_H

#include "sensor_i2c.h"

#ifdef __cplusplus
extern "C" {
#endif

#define VCNL4040_ADDRESS 0x60U

/* Checks the device ID (0x0186) and starts both measurements. 0, or -1 if the chip does not
 * answer or is not a VCNL4040. */
int vcnl4040_init(const sensor_i2c_t* device);

/* The last results: ambient light in lux and the proximity count (larger: nearer; the offset
 * without an object depends on the board and the cover). 0, or -1 on a bus error. */
int vcnl4040_read(const sensor_i2c_t* device, float* lux, float* proximity);

#ifdef __cplusplus
}
#endif

#endif /* VCNL4040_H */
