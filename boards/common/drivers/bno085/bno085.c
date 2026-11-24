#include "bno085.h"

#include <string.h>

#define CHANNEL_COMMAND 0U
#define CHANNEL_EXECUTABLE 1U
#define CHANNEL_CONTROL 2U
#define CHANNEL_REPORTS 3U
#define CHANNELS 6U

#define REPORT_PRODUCT_ID_RESPONSE 0xF8U
#define REPORT_PRODUCT_ID_REQUEST 0xF9U
#define REPORT_TIMESTAMP_REBASE 0xFAU
#define REPORT_BASE_TIMESTAMP 0xFBU
#define REPORT_SET_FEATURE 0xFDU
#define SENSOR_ACCELEROMETER 0x01U
#define SENSOR_GYROSCOPE 0x02U
#define EXECUTABLE_RESET_COMPLETE 0x01U

#define TIMESTAMP_BYTES 5U
#define VECTOR_REPORT_BYTES 10U /* id, sequence, status, delay, x, y, z (16 bit each) */
#define ACCEL_SCALE (1.0F / 256.0F) /* Q8 */
#define GYRO_SCALE (1.0F / 512.0F) /* Q9 */
#define POLL_PACKETS 8

static int send_packet(bno085_t* bno, uint8_t channel, const uint8_t* payload, size_t size)
{
    uint8_t packet[4U + 17U]; /* the largest payload sent here: set feature */
    const size_t length = size + 4U;
    if (size > sizeof(packet) - 4U || channel >= CHANNELS) {
        return -1;
    }
    packet[0] = (uint8_t)(length & 0xFFU);
    packet[1] = (uint8_t)(length >> 8);
    packet[2] = channel;
    packet[3] = bno->sequence[channel]++;
    memcpy(&packet[4], payload, size);
    return bno->device->write(bno->device->context, packet, length);
}

static int set_feature(bno085_t* bno, uint8_t sensor)
{
    const uint32_t interval = bno->interval_us;
    const uint8_t command[17] = {
        REPORT_SET_FEATURE, sensor,
        0x00U, /* feature flags */
        0x00U, 0x00U, /* change sensitivity */
        (uint8_t)interval, (uint8_t)(interval >> 8), (uint8_t)(interval >> 16), (uint8_t)(interval >> 24), /* report interval, us */
        0x00U, 0x00U, 0x00U, 0x00U, /* batch interval */
        0x00U, 0x00U, 0x00U, 0x00U, /* sensor-specific configuration */
    };
    return send_packet(bno, CHANNEL_CONTROL, command, sizeof(command));
}

static int enable_reports(bno085_t* bno)
{
    if (set_feature(bno, SENSOR_ACCELEROMETER) != 0 || set_feature(bno, SENSOR_GYROSCOPE) != 0) {
        return -1;
    }
    bno->started = 1;
    return 0;
}

static int16_t int16_at(const uint8_t* p)
{
    return (int16_t)(uint16_t)(p[0] | ((uint16_t)p[1] << 8));
}

/* The records of an input-report packet: timestamps and the two vector reports. A report this
 * client did not ask for ends the parse of the packet (its length is not known here). */
static int parse_reports(bno085_t* bno, const uint8_t* p, size_t size)
{
    int taken = 0;
    size_t i = 0;
    while (i < size) {
        const uint8_t id = p[i];
        if (id == REPORT_BASE_TIMESTAMP || id == REPORT_TIMESTAMP_REBASE) {
            i += TIMESTAMP_BYTES;
            continue;
        }
        if ((id != SENSOR_ACCELEROMETER && id != SENSOR_GYROSCOPE) || i + VECTOR_REPORT_BYTES > size) {
            break;
        }
        float* values = id == SENSOR_ACCELEROMETER ? bno->accel : bno->gyro;
        const float scale = id == SENSOR_ACCELEROMETER ? ACCEL_SCALE : GYRO_SCALE;
        for (unsigned axis = 0; axis < 3U; ++axis) {
            values[axis] = (float)int16_at(&p[i + 4U + 2U * axis]) * scale;
        }
        ++bno->reports;
        ++taken;
        i += VECTOR_REPORT_BYTES;
    }
    return taken;
}

/* Reads one packet and acts on it. Returns the number of payload bytes (0: nothing waited), or
 * -1 on a bus error. `reports` counts the input reports in it. */
static int read_packet(bno085_t* bno, int* reports)
{
    uint8_t header[4];
    if (bno->device->read(bno->device->context, header, sizeof(header)) != 0) {
        return -1;
    }
    const size_t length = (size_t)header[0] | ((size_t)(header[1] & 0x7FU) << 8);
    if (length <= 4U) {
        return 0;
    }
    const uint8_t channel = header[2];
    const size_t payload = length - 4U;
    /* The first piece goes into the buffer, header in front; what does not fit is read and dropped. */
    const size_t first = payload < sizeof(bno->buffer) - 4U ? payload : sizeof(bno->buffer) - 4U;
    if (bno->device->read(bno->device->context, bno->buffer, first + 4U) != 0) {
        return -1;
    }
    size_t rest = payload - first;
    while (rest > 0U) {
        uint8_t scrap[4U + 64U];
        const size_t piece = rest < 64U ? rest : 64U;
        if (bno->device->read(bno->device->context, scrap, piece + 4U) != 0) {
            return -1;
        }
        rest -= piece;
    }
    const uint8_t* data = &bno->buffer[4];
    if (channel == CHANNEL_REPORTS) {
        *reports += parse_reports(bno, data, first);
    } else if (channel == CHANNEL_CONTROL && data[0] == REPORT_PRODUCT_ID_RESPONSE) {
        bno->product_seen = 1;
    } else if (channel == CHANNEL_EXECUTABLE && data[0] == EXECUTABLE_RESET_COMPLETE && bno->started) {
        /* The chip started again (brownout, watchdog): it has forgotten the reports. */
        ++bno->resets;
        (void)enable_reports(bno);
    }
    return (int)payload;
}

int bno085_init(bno085_t* bno, const sensor_i2c_t* device, uint32_t interval_us, const bno085_clock_t* clock)
{
    memset(bno, 0, sizeof(*bno));
    bno->device = device;
    bno->clock = *clock;
    bno->interval_us = interval_us;
    int reports = 0;

    /* What the chip sends after power-on: until 100 ms pass without a packet, at most 1 s. */
    const uint32_t start = bno->clock.now_ms();
    uint32_t last = start;
    int seen = 0;
    while (bno->clock.now_ms() - start < 1000U) {
        const int bytes = read_packet(bno, &reports);
        if (bytes < 0) {
            return -1;
        }
        if (bytes > 0) {
            seen = 1;
            last = bno->clock.now_ms();
            continue;
        }
        if (seen && bno->clock.now_ms() - last >= 100U) {
            break;
        }
        bno->clock.sleep_ms(10U);
    }

    const uint8_t request[2] = { REPORT_PRODUCT_ID_REQUEST, 0x00U };
    if (send_packet(bno, CHANNEL_CONTROL, request, sizeof(request)) != 0) {
        return -1;
    }
    const uint32_t asked = bno->clock.now_ms();
    while (!bno->product_seen && bno->clock.now_ms() - asked < 500U) {
        const int bytes = read_packet(bno, &reports);
        if (bytes < 0) {
            return -1;
        }
        if (bytes == 0) {
            bno->clock.sleep_ms(5U);
        }
    }
    if (!bno->product_seen) {
        return -1;
    }
    return enable_reports(bno);
}

int bno085_poll(bno085_t* bno)
{
    int reports = 0;
    for (int packet = 0; packet < POLL_PACKETS; ++packet) {
        const int bytes = read_packet(bno, &reports);
        if (bytes < 0) {
            return -1;
        }
        if (bytes == 0) {
            break;
        }
    }
    return reports;
}
