/* Sensors of a board: hardware abstraction, no Edgeist code.
 *
 * A board with sensors implements these functions in boards/<name>/board (the CodeCell C6:
 * motion and light); every other board links boards/common/firmware/sensors_none.c. A sensor
 * delivers one or more channels (one number each, in a physical unit); board_sensors_read() gives
 * the newest value of every channel, so the application samples all of them at its own rate. The
 * sensor application of Edgeist (boards/common/app/app_sensors.cpp, EDGEIST_BOARD_APP=sensors)
 * turns these samples into the inputs of a model. */
#ifndef EDGEIST_SENSORS_H
#define EDGEIST_SENSORS_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* At most this many channels per board. */
#define EDGEIST_SENSOR_MAX_CHANNELS 16U

typedef struct {
    const char* name; /* "accel_x", "light", ... */
    const char* unit; /* "m/s2", "lux", ... */
    float scale; /* a typical magnitude of the channel: the application divides by it, so that the
                    inputs of a model are of the order of 1 whatever the unit */
} edgeist_sensor_channel_t;

/* Powers the sensors and starts them for samples at about `rate_hz` per second. Returns the number
 * of channels of the sensors that answered (0: the board has none, or none answered), -1 if the
 * sensor bus cannot be set up. Prints which sensors were found. */
int board_sensors_start(uint32_t rate_hz);

/* Number of channels (0 before board_sensors_start()). */
unsigned board_sensor_channel_count(void);

/* Description of channel `index`, NULL beyond the last one. */
const edgeist_sensor_channel_t* board_sensor_channel(unsigned index);

/* Writes the newest value of every channel into values[0 .. count - 1] (count is the channel
 * count). 0, or -1 if a sensor could not be read (the values of the others are still written). */
int board_sensors_read(float* values, unsigned count);

#ifdef __cplusplus
}
#endif

#endif /* EDGEIST_SENSORS_H */
