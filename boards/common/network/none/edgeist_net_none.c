/* edgeist_net.h for a board (or build) without network: nothing to start, never ready.
 * A cluster build needs the lwIP variant; the firmware CMake refuses the combination. */
#include "edgeist_board.h"
#include "edgeist_net.h"
#include "edgeist_results.h"

void edgeist_net_mac_address(uint8_t mac[6])
{
    uint32_t uid[3];
    board_unique_id(uid);
    uint32_t hash = 2166136261UL;
    for (unsigned word = 0; word < 3U; ++word) {
        for (unsigned shift = 0; shift < 32U; shift += 8U) {
            hash ^= (uid[word] >> shift) & 0xFFU;
            hash *= 16777619UL;
        }
    }
    mac[0] = 0x02;
    mac[1] = 0xED;
    mac[2] = (uint8_t)(hash >> 24);
    mac[3] = (uint8_t)(hash >> 16);
    mac[4] = (uint8_t)(hash >> 8);
    mac[5] = (uint8_t)hash;
}

int edgeist_net_init(const edgeist_net_config_t* config)
{
    (void)config;
    return -1;
}

void edgeist_net_poll(void)
{
}

int edgeist_net_ready(void)
{
    return 0;
}

void edgeist_net_address(uint8_t address[4])
{
    address[0] = address[1] = address[2] = address[3] = 0U;
}

unsigned edgeist_net_interface_count(void)
{
    return 0U;
}

int edgeist_net_interface(unsigned index, edgeist_net_interface_t* info)
{
    (void)index;
    (void)info;
    return -1;
}

size_t edgeist_net_command(char* line, size_t size)
{
    if (line != NULL && size > 0U) {
        line[0] = '\0';
    }
    return 0U;
}

void edgeist_net_reply(const void* data, size_t length)
{
    (void)data;
    (void)length;
}

void edgeist_net_status(const char* text)
{
    board_status_line(text);
}

void edgeist_net_result(const char* stream, const char* label, unsigned per_cent)
{
    /* This board's own display; what the application no longer reports leaves it with the next result. */
    edgeist_display_tick(board_millis());
    edgeist_display_result(stream, label, per_cent, board_millis());
}

int edgeist_net_datagram_open(uint16_t port, void* storage, size_t storage_bytes)
{
    (void)port;
    (void)storage;
    (void)storage_bytes;
    return -1;
}

size_t edgeist_net_datagram_receive(void* data, size_t size, uint8_t sender[4])
{
    (void)data;
    (void)size;
    (void)sender;
    return 0U;
}

int edgeist_net_datagram_send(const uint8_t address[4], uint16_t port, const void* data, size_t length)
{
    (void)address;
    (void)port;
    (void)data;
    (void)length;
    return -1;
}

int edgeist_net_stream_open(const char* name, uint16_t port)
{
    (void)name;
    (void)port;
    return -1;
}

unsigned edgeist_net_stream_clients(void)
{
    return 0U;
}

unsigned edgeist_net_stream_send(const void* head, size_t head_length, const void* body, size_t body_length)
{
    (void)head;
    (void)head_length;
    (void)body;
    (void)body_length;
    return 0U;
}
