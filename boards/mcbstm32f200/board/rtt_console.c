/* rtt_console.h: a SEGGER-RTT-compatible control block with one up channel (the console) and
 * one small down channel (not used, some readers expect it). The layout is that of SEGGER's
 * RTT and of OpenOCD's reader: identifier, channel counts, then per channel name, buffer,
 * size, write offset, read offset, flags. The target only writes the write offset, the host
 * only the read offset. */
#include "rtt_console.h"

#include <stdint.h>
#include <string.h>

#include "board_hal.h"

#define RTT_UP_BYTES 1536U
#define RTT_DOWN_BYTES 16U
#define READER_ACTIVE_MS 2000U
#define WAIT_FOR_SPACE_MS 200U
#define WAIT_FOR_READER_MS 3000U

typedef struct {
    const char* name;
    char* buffer;
    uint32_t size;
    volatile uint32_t write_offset;
    volatile uint32_t read_offset;
    uint32_t flags; /* 0: no blocking (the target decides what to do when it is full) */
} rtt_channel_t;

typedef struct {
    char id[16];
    int32_t up_channels;
    int32_t down_channels;
    rtt_channel_t up[1];
    rtt_channel_t down[1];
} rtt_control_block_t;

/* The name SEGGER's tools look for; OpenOCD finds the block by its identifier. */
rtt_control_block_t _SEGGER_RTT;

static char g_up_buffer[RTT_UP_BYTES];
static char g_down_buffer[RTT_DOWN_BYTES];
static uint32_t g_last_read_offset;
static uint32_t g_reader_seen_ms;
static int g_reader_seen;
static int g_gave_up_waiting;

void rtt_console_init(void)
{
    memset(&_SEGGER_RTT, 0, sizeof(_SEGGER_RTT));
    _SEGGER_RTT.up_channels = 1;
    _SEGGER_RTT.down_channels = 1;
    _SEGGER_RTT.up[0].name = "Terminal";
    _SEGGER_RTT.up[0].buffer = g_up_buffer;
    _SEGGER_RTT.up[0].size = RTT_UP_BYTES;
    _SEGGER_RTT.down[0].name = "Terminal";
    _SEGGER_RTT.down[0].buffer = g_down_buffer;
    _SEGGER_RTT.down[0].size = RTT_DOWN_BYTES;
    __DMB();
    /* The identifier last, so that a reader never finds a half-initialised block. It is
       assembled at run time, so that only the RAM holds the complete string. */
    static const char id[] = "SEGGER\0RTT";
    memcpy(_SEGGER_RTT.id, id, 6);
    _SEGGER_RTT.id[6] = ' ';
    memcpy(&_SEGGER_RTT.id[7], &id[7], 4);
}

/* A reader is there if it has moved the read offset recently. */
static int reader_active(void)
{
    const uint32_t read_offset = _SEGGER_RTT.up[0].read_offset;
    if (read_offset != g_last_read_offset) {
        g_last_read_offset = read_offset;
        g_reader_seen_ms = HAL_GetTick();
        g_reader_seen = 1;
    }
    return g_reader_seen && (HAL_GetTick() - g_reader_seen_ms) < READER_ACTIVE_MS;
}

/* A debugger has enabled halting debug: one may be about to start reading. */
static int debugger_attached(void)
{
    return (CoreDebug->DHCSR & CoreDebug_DHCSR_C_DEBUGEN_Msk) != 0U;
}

/* Waits until the reader has made room, at most timeout_ms. */
static int wait_for_space(const rtt_channel_t* channel, uint32_t next, uint32_t timeout_ms)
{
    const uint32_t start = HAL_GetTick();
    while (next == channel->read_offset) {
        if (HAL_GetTick() - start >= timeout_ms) {
            return 0;
        }
        (void)reader_active();
    }
    return 1;
}

void rtt_console_write(const char* data, size_t size)
{
    rtt_channel_t* channel = &_SEGGER_RTT.up[0];
    if (channel->size == 0U) {
        return; /* not initialised yet */
    }
    for (size_t i = 0; i < size; ++i) {
        const uint32_t write_offset = channel->write_offset;
        const uint32_t next = write_offset + 1U == channel->size ? 0U : write_offset + 1U;
        if (next == channel->read_offset) {
            if (reader_active()) {
                if (!wait_for_space(channel, next, WAIT_FOR_SPACE_MS)) {
                    return;
                }
            } else if (!g_reader_seen && !g_gave_up_waiting && debugger_attached()) {
                /* The buffer filled up before the reader started (it needs a moment to find the
                   control block after a reset): wait for it once. */
                if (!wait_for_space(channel, next, WAIT_FOR_READER_MS)) {
                    g_gave_up_waiting = 1;
                    return;
                }
            } else {
                return; /* nobody reads: keep what is there, drop the rest */
            }
        }
        channel->buffer[write_offset] = data[i];
        __DMB();
        channel->write_offset = next;
    }
}
