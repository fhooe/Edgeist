/* Test status lines over UDP (edgeist_net.h: edgeist_net_status()).
 *
 * A status line is a UDP datagram of UTF-8 text to EDGEIST_BOARD_STATUS_PORT (7010), sent as
 * a broadcast: by the coordinator of a test (its progress) and by the test scripts on the
 * laptop (boards/common/tools/net_status.py). Every board listens and hands each line to
 * board_status_line(); only a board with a display (the MCBSTM32F200) shows them, so it logs
 * the status of a test whether it takes part in it or not. One datagram may hold several
 * lines; at most STATUS_MAX_BYTES are used. Errors of other nodes are not reported this way. */
#include "edgeist_net_status.h"

#include <string.h>

#include "edgeist_board.h"
#include "edgeist_board_config.h"
#include "edgeist_net.h"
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
    (void)address;
    (void)port;
    if (p == NULL) {
        return;
    }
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
            if (c != start) {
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

void edgeist_net_status(const char* text)
{
    board_status_line(text);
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
