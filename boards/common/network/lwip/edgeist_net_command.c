/* Commands for the application over UDP (edgeist_net.h: edgeist_net_command(),
 * edgeist_net_reply()) on lwIP's raw API: a datagram to EDGEIST_BOARD_COMMAND_PORT is one line;
 * up to COMMAND_QUEUE lines wait, with their sender, until the application takes them. Runs from
 * edgeist_net_poll() like the rest of the lwIP variant, so nothing here needs a lock. */
#include "edgeist_net_command.h"

#include <string.h>

#include "edgeist_net.h"
#include "lwip/pbuf.h"
#include "lwip/udp.h"

#define COMMAND_QUEUE 4U
#define COMMAND_BYTES 128U
#define REPLY_MAX_BYTES 1024U

typedef struct {
    char text[COMMAND_BYTES];
    ip_addr_t sender;
    u16_t port;
} command_t;

static struct udp_pcb* g_pcb;
static command_t g_queue[COMMAND_QUEUE];
static unsigned g_head;
static unsigned g_used;
static ip_addr_t g_reply_address;
static u16_t g_reply_port;
static int g_have_sender;

static void command_received(void* arg, struct udp_pcb* pcb, struct pbuf* p, const ip_addr_t* address, u16_t port)
{
    (void)arg;
    (void)pcb;
    if (p == NULL) {
        return;
    }
    if (g_used < COMMAND_QUEUE) {
        command_t* command = &g_queue[(g_head + g_used) % COMMAND_QUEUE];
        const u16_t length = p->tot_len < COMMAND_BYTES - 1U ? p->tot_len : (u16_t)(COMMAND_BYTES - 1U);
        (void)pbuf_copy_partial(p, command->text, length, 0);
        command->text[length] = '\0';
        ip_addr_copy(command->sender, *address);
        command->port = port;
        ++g_used;
    }
    pbuf_free(p);
}

int edgeist_net_command_start(uint16_t port)
{
    struct udp_pcb* pcb = udp_new_ip_type(IPADDR_TYPE_V4);
    if (pcb == NULL || udp_bind(pcb, IP4_ADDR_ANY, port) != ERR_OK) {
        if (pcb != NULL) {
            udp_remove(pcb);
        }
        return -1;
    }
    udp_recv(pcb, command_received, NULL);
    g_pcb = pcb;
    return 0;
}

size_t edgeist_net_command(char* line, size_t size)
{
    if (line == NULL || size == 0U) {
        return 0U;
    }
    line[0] = '\0';
    if (g_used == 0U) {
        return 0U;
    }
    command_t* command = &g_queue[g_head];
    g_head = (g_head + 1U) % COMMAND_QUEUE;
    --g_used;
    size_t length = strcspn(command->text, "\r\n");
    if (length >= size) {
        length = size - 1U;
    }
    memcpy(line, command->text, length);
    line[length] = '\0';
    ip_addr_copy(g_reply_address, command->sender);
    g_reply_port = command->port;
    g_have_sender = 1;
    return length;
}

void edgeist_net_reply(const void* data, size_t length)
{
    if (g_pcb == NULL || !g_have_sender || length == 0U || length > REPLY_MAX_BYTES) {
        return;
    }
    struct pbuf* p = pbuf_alloc(PBUF_TRANSPORT, (u16_t)length, PBUF_RAM);
    if (p == NULL) {
        return;
    }
    (void)pbuf_take(p, data, (u16_t)length);
    (void)udp_sendto(g_pcb, p, &g_reply_address, g_reply_port);
    pbuf_free(p);
}
