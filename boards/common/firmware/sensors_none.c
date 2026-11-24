/* edgeist_sensors.h for a board without sensors: no channels. Linked by every board that does not
 * bring its own implementation (EdgeistFirmware.cmake: SENSOR_SOURCES; an ESP-IDF board lists one
 * of the two in its board component). */
#include <stddef.h>

#include "edgeist_sensors.h"

int board_sensors_start(uint32_t rate_hz)
{
    (void)rate_hz;
    return 0;
}

unsigned board_sensor_channel_count(void)
{
    return 0U;
}

const edgeist_sensor_channel_t* board_sensor_channel(unsigned index)
{
    (void)index;
    return NULL;
}

int board_sensors_read(float* values, unsigned count)
{
    (void)values;
    (void)count;
    return -1;
}
