/* Status lines and results over UDP (edgeist_net.h: edgeist_net_status(), edgeist_net_result()).
 *
 * Both are UDP datagrams of UTF-8 text to EDGEIST_BOARD_STATUS_PORT (7010), sent as broadcasts.
 * A status line says what a board or a test is doing: the coordinator of a test sends its
 * progress, the test scripts on the laptop send theirs (boards/common/tools/net_status.py).
 * Every board listens and hands each line to board_status_line(). A result is the class a model
 * recognised (edgeist_results.h: a line that starts with "class" and a tab): it goes into the
 * table of results, whose rows a board with a display shows (board_display_rows()). One
 * datagram may hold several lines; at most STATUS_MAX_BYTES are used. Errors of other nodes are
 * not reported this way. */
#include "edgeist_net_status.h"

#include <string.h>

#include "edgeist_board.h"
#include "edgeist_board_config.h"
#include "edgeist_net.h"
#include "edgeist_results.h"
#include "lwip/netif.h"
#include "lwip/pbuf.h"
#include "lwip/udp.h"

#define STATUS_MAX_BYTES 120U

static struct udp_pcb* g_status_pcb;
static uint16_t g_status_port;

static void status_received(void* arg, struct udp_pcb* pcb, struct pbuf* p, const ip_addr_t* address, u16_t port)
{
    (void)arg;
    (void)pcb;
    (void)port;
    if (p == NULL) {
        return;
    }
    const uint32_t sender = address != NULL ? ip4_addr_get_u32(ip_2_ip4(address)) : 0U;
    char text[STATUS_MAX_BYTES + 1U];
    const u16_t length = p->tot_len < STATUS_MAX_BYTES ? p->tot_len : (u16_t)STATUS_MAX_BYTES;
    (void)pbuf_copy_partial(p, text, length, 0);
    pbuf_free(p);
    text[length] = '\0';
    char* start = text;
    for (char* c = text;; ++c) {
        if (*c == '\n' || *c == '\r' || *c == '\0') {
            const char end = *c;
            *c = '\0';
            if (c != start && !edgeist_display_line(start, sender, board_millis())) {
                board_status_line(start);
            }
            if (end == '\0') {
                break;
            }
            start = c + 1;
        }
    }
}

int edgeist_net_status_start(uint16_t port)
{
    struct udp_pcb* pcb = udp_new_ip_type(IPADDR_TYPE_V4);
    if (pcb == NULL || udp_bind(pcb, IP4_ADDR_ANY, port) != ERR_OK) {
        if (pcb != NULL) {
            udp_remove(pcb);
        }
        return -1;
    }
    udp_recv(pcb, status_received, NULL);
    g_status_pcb = pcb;
    g_status_port = port;
    return 0;
}

void edgeist_net_status_poll(uint32_t now)
{
    edgeist_display_tick(now);
}

static void broadcast_line(const char* text)
{
    if (g_status_pcb == NULL || netif_default == NULL || !edgeist_net_ready()) {
        return;
    }
    size_t length = strlen(text);
    if (length > STATUS_MAX_BYTES) {
        length = STATUS_MAX_BYTES;
    }
    struct pbuf* p = pbuf_alloc(PBUF_TRANSPORT, (u16_t)length, PBUF_RAM);
    if (p == NULL) {
        return;
    }
    (void)pbuf_take(p, text, (u16_t)length);
    (void)udp_sendto_if(g_status_pcb, p, IP4_ADDR_BROADCAST, g_status_port, netif_default);
    pbuf_free(p);
}

void edgeist_net_status(const char* text)
{
    board_status_line(text);
    broadcast_line(text);
}

void edgeist_net_result(const char* stream, const char* label, unsigned per_cent)
{
    char line[EDGEIST_RESULT_LINE_BYTES];
    if (edgeist_result_format(line, sizeof(line), stream, label, per_cent) == 0U) {
        return;
    }
    (void)edgeist_display_line(line, 0U, board_millis()); /* this board's own display */
    broadcast_line(line);
}
