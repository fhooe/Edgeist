/* CEVA BNO085: 9-axis motion sensor with its own sensor-fusion processor, on I2C (0x4A or 0x4B).
 * Hardware abstraction, no Edgeist code.
 *
 * The chip speaks SH-2 over SHTP (CEVA's SH-2 Reference Manual and SHTP specification): packets
 * with a 4-byte header (length low byte, length high byte with a continuation bit, channel,
 * sequence number of that channel). This is a minimal client of that protocol, enough to use the
 * chip as a data source:
 *   - it reads what the chip sends after power-on (advertisement, reset message);
 *   - it asks for the product ID, which proves that the SH-2 hub answers;
 *   - it switches on the accelerometer (report 0x01, m/s^2 in Q8, gravity included) and the
 *     calibrated gyroscope (report 0x02, rad/s in Q9) at one report interval;
 *   - it keeps the newest values of the input reports of channel 3; a reset message of the chip
 *     (channel 1) switches both reports on again.
 * Over I2C a packet is read in two transfers: 4 bytes for its header, then the packet, which
 * starts with the header again; a longer packet comes in pieces, each with a header in front.
 * The chip stretches the clock: the bus driver must allow it. */
#ifndef BNO085_H
#define BNO085_H

#include "sensor_i2c.h"

#ifdef __cplusplus
extern "C" {
#endif

#define BNO085_ADDRESS 0x4AU
#define BNO085_BUFFER_BYTES 384U /* the largest packet kept; longer ones are read and dropped beyond it */

typedef struct {
    uint32_t (*now_ms)(void); /* a millisecond clock */
    void (*sleep_ms)(uint32_t milliseconds);
} bno085_clock_t;

typedef struct {
    const sensor_i2c_t* device;
    bno085_clock_t clock;
    uint32_t interval_us;
    uint8_t sequence[6]; /* of the packets this side sends, per channel */
    int started; /* the reports have been switched on */
    int product_seen; /* the product ID response came */
    float accel[3]; /* m/s^2, x y z of the chip */
    float gyro[3]; /* rad/s */
    uint32_t reports; /* input reports received */
    uint32_t resets; /* reset messages of the chip after the start */
    uint8_t buffer[BNO085_BUFFER_BYTES];
} bno085_t;

/* Takes the packets the chip sends after power-on (up to 1 s), checks the product ID and switches
 * on accelerometer and gyroscope with a report every `interval_us` microseconds. 0, or -1 if the
 * chip does not answer as a BNO08x. */
int bno085_init(bno085_t* bno, const sensor_i2c_t* device, uint32_t interval_us, const bno085_clock_t* clock);

/* Reads the packets that wait (at most 8) and keeps the newest values. Returns the number of
 * input reports taken, or -1 on a bus error. Call it at least as often as reports come. */
int bno085_poll(bno085_t* bno);

#ifdef __cplusplus
}
#endif

#endif /* BNO085_H */
