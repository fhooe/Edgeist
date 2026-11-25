/* Commands for the application over UDP (edgeist_net.h: edgeist_net_command(),
 * edgeist_net_reply()) on lwIP's raw API: a datagram to EDGEIST_BOARD_COMMAND_PORT is one line;
 * up to COMMAND_QUEUE lines wait, with their sender, until the application takes them. Below
 * them the datagrams between boards (edgeist_net_datagram_*()): they wait in the storage the
 * application gives. Runs from edgeist_net_poll() like the rest of the lwIP variant, so nothing
 * here needs a lock. */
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

/* --- Datagrams between boards (edgeist_net.h) ------------------------------------------------- */

/* One slot of the application's storage: EDGEIST_NET_DATAGRAM_SLOT_BYTES. */
typedef struct {
    uint8_t sender[4];
    uint16_t length;
    uint16_t reserved;
    uint8_t data[EDGEIST_NET_DATAGRAM_BYTES];
} datagram_t;

_Static_assert(sizeof(datagram_t) == EDGEIST_NET_DATAGRAM_SLOT_BYTES, "a datagram slot is EDGEIST_NET_DATAGRAM_SLOT_BYTES");

static struct udp_pcb* g_datagram_pcb; /* bound to g_datagram_port, or to no port for a board that only sends */
static uint16_t g_datagram_port;
static datagram_t* g_datagrams;
static unsigned g_datagram_slots;
static unsigned g_datagram_head;
static unsigned g_datagram_used;

static void datagram_received(void* arg, struct udp_pcb* pcb, struct pbuf* p, const ip_addr_t* address, u16_t port)
{
    (void)arg;
    (void)pcb;
    (void)port;
    if (p == NULL) {
        return;
    }
    if (g_datagram_used < g_datagram_slots && p->tot_len <= EDGEIST_NET_DATAGRAM_BYTES) {
        datagram_t* datagram = &g_datagrams[(g_datagram_head + g_datagram_used) % g_datagram_slots];
        datagram->length = p->tot_len;
        (void)pbuf_copy_partial(p, datagram->data, p->tot_len, 0);
        const u32_t from = ip4_addr_get_u32(ip_2_ip4(address)); /* network byte order */
        memcpy(datagram->sender, &from, 4);
        ++g_datagram_used;
    }
    pbuf_free(p);
}

int edgeist_net_datagram_open(uint16_t port, void* storage, size_t storage_bytes)
{
    if (port == 0U) {
        return -1;
    }
    if (g_datagram_port != 0U) {
        return g_datagram_port == port ? 0 : -1;
    }
    /* The storage of an application is aligned for its own types; a slot needs no more than 2. */
    if (storage == NULL || storage_bytes < sizeof(datagram_t) || ((uintptr_t)storage % _Alignof(datagram_t)) != 0U) {
        return -1;
    }
    struct udp_pcb* pcb = g_datagram_pcb != NULL ? g_datagram_pcb : udp_new_ip_type(IPADDR_TYPE_V4);
    if (pcb == NULL || udp_bind(pcb, IP4_ADDR_ANY, port) != ERR_OK) {
        if (pcb != NULL && pcb != g_datagram_pcb) {
            udp_remove(pcb);
        }
        return -1;
    }
    g_datagrams = (datagram_t*)storage;
    g_datagram_slots = (unsigned)(storage_bytes / sizeof(datagram_t));
    g_datagram_head = 0U;
    g_datagram_used = 0U;
    udp_recv(pcb, datagram_received, NULL);
    g_datagram_pcb = pcb;
    g_datagram_port = port;
    return 0;
}

size_t edgeist_net_datagram_receive(void* data, size_t size, uint8_t sender[4])
{
    if (g_datagram_used == 0U || data == NULL || size == 0U) {
        return 0U;
    }
    const datagram_t* datagram = &g_datagrams[g_datagram_head];
    g_datagram_head = (g_datagram_head + 1U) % g_datagram_slots;
    --g_datagram_used;
    const size_t length = datagram->length < size ? datagram->length : size;
    memcpy(data, datagram->data, length);
    if (sender != NULL) {
        memcpy(sender, datagram->sender, 4);
    }
    return length;
}

int edgeist_net_datagram_send(const uint8_t address[4], uint16_t port, const void* data, size_t length)
{
    if (address == NULL || data == NULL || port == 0U || length == 0U || length > EDGEIST_NET_DATAGRAM_BYTES || !edgeist_net_ready()) {
        return -1;
    }
    if (g_datagram_pcb == NULL) {
        g_datagram_pcb = udp_new_ip_type(IPADDR_TYPE_V4);
        if (g_datagram_pcb == NULL) {
            return -1;
        }
    }
    struct pbuf* p = pbuf_alloc(PBUF_TRANSPORT, (u16_t)length, PBUF_RAM);
    if (p == NULL) {
        return -1;
    }
    (void)pbuf_take(p, data, (u16_t)length);
    ip_addr_t to;
    IP_ADDR4(&to, address[0], address[1], address[2], address[3]);
    const err_t sent = udp_sendto(g_datagram_pcb, p, &to, port);
    pbuf_free(p);
    return sent == ERR_OK ? 0 : -1;
}
