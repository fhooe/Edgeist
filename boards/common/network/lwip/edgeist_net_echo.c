/* Echo service of the generic network attachment (RFC 862): every board with Ethernet sends
 * back what it receives, over UDP and over TCP, on one port (EDGEIST_BOARD_ECHO_PORT, 7 by
 * default). Board-independent, on lwIP's raw API; runs from edgeist_net_poll() like the rest
 * of the stack, so it answers whenever the application polls the network.
 *
 * UDP: each datagram goes back to its sender unchanged.
 * TCP: up to ECHO_TCP_CONNECTIONS clients at a time; received data is copied to lwIP's pbuf
 * pool (freeing the driver's receive buffer), queued until the send buffer has room for it and
 * only then acknowledged to the window (tcp_recved), so a fast client is slowed down by TCP
 * flow control instead of losing data.
 *
 * Test from a PC: boards/common/tools/net_echo.py <address>. */
#include <stdio.h>

#include "edgeist_net_echo.h"
#include "lwip/pbuf.h"
#include "lwip/tcp.h"
#include "lwip/udp.h"

#define ECHO_TCP_CONNECTIONS 4

typedef struct {
    struct tcp_pcb* pcb;
    struct pbuf* pending; /* received, not yet written to the send buffer */
    int closing;
} echo_connection_t;

static echo_connection_t g_connections[ECHO_TCP_CONNECTIONS];
static uint32_t g_udp_datagrams;
static uint32_t g_tcp_bytes;

static void echo_udp_received(void* arg, struct udp_pcb* pcb, struct pbuf* p, const ip_addr_t* address, u16_t port)
{
    (void)arg;
    if (p == NULL) {
        return;
    }
    if (udp_sendto(pcb, p, address, port) == ERR_OK) {
        ++g_udp_datagrams;
    }
    pbuf_free(p);
}

static void connection_free(echo_connection_t* connection)
{
    if (connection->pending != NULL) {
        pbuf_free(connection->pending);
    }
    connection->pcb = NULL;
    connection->pending = NULL;
    connection->closing = 0;
}

/* Closes the connection once everything is sent. tcp_close() can fail when lwIP is out of
 * memory; the connection then stays and echo_polled() tries again. */
static void connection_close(echo_connection_t* connection)
{
    struct tcp_pcb* pcb = connection->pcb;
    if (tcp_close(pcb) != ERR_OK) {
        return;
    }
    tcp_arg(pcb, NULL);
    tcp_recv(pcb, NULL);
    tcp_sent(pcb, NULL);
    tcp_err(pcb, NULL);
    tcp_poll(pcb, NULL, 0);
    connection_free(connection);
}

/* Moves as much pending data as fits into the send buffer. */
static void connection_send(echo_connection_t* connection)
{
    struct tcp_pcb* pcb = connection->pcb;
    while (connection->pending != NULL) {
        struct pbuf* head = connection->pending;
        if (head->len > tcp_sndbuf(pcb)) {
            break; /* tcp_sent() calls again once the client has acknowledged data */
        }
        if (tcp_write(pcb, head->payload, head->len, TCP_WRITE_FLAG_COPY) != ERR_OK) {
            break; /* out of segments: the same */
        }
        const u16_t length = head->len;
        connection->pending = head->next;
        if (connection->pending != NULL) {
            pbuf_ref(connection->pending);
        }
        pbuf_free(head);
        tcp_recved(pcb, length);
        g_tcp_bytes += length;
    }
    tcp_output(pcb);
    if (connection->pending == NULL && connection->closing) {
        connection_close(connection);
    }
}

static err_t echo_received(void* arg, struct tcp_pcb* pcb, struct pbuf* p, err_t error)
{
    echo_connection_t* connection = (echo_connection_t*)arg;
    (void)pcb;
    if (p == NULL) { /* the client closed its side: finish sending, then close */
        connection->closing = 1;
        connection_send(connection);
        return ERR_OK;
    }
    if (error != ERR_OK) {
        pbuf_free(p);
        return error;
    }
    /* Received frames often sit in the receive buffers of the board's Ethernet driver (a few,
       zero-copy). Keeping them here while the send buffer is full would leave the driver
       without buffers for the client's ACKs, which are what frees the send buffer. So the
       data moves to lwIP's own pbuf pool at once. If that is empty, lwIP keeps the data and
       offers it again later (ERR_MEM). */
    struct pbuf* copy = pbuf_clone(PBUF_RAW, PBUF_POOL, p);
    if (copy == NULL) {
        return ERR_MEM;
    }
    pbuf_free(p);
    p = copy;
    if (connection->pending == NULL) {
        connection->pending = p;
    } else {
        pbuf_cat(connection->pending, p);
    }
    connection_send(connection);
    return ERR_OK;
}

static err_t echo_sent(void* arg, struct tcp_pcb* pcb, u16_t length)
{
    (void)pcb;
    (void)length;
    connection_send((echo_connection_t*)arg);
    return ERR_OK;
}

static err_t echo_polled(void* arg, struct tcp_pcb* pcb)
{
    (void)pcb;
    connection_send((echo_connection_t*)arg);
    return ERR_OK;
}

static void echo_error(void* arg, err_t error)
{
    (void)error;
    connection_free((echo_connection_t*)arg); /* lwIP has freed the pcb already */
}

static err_t echo_accepted(void* arg, struct tcp_pcb* pcb, err_t error)
{
    (void)arg;
    if (error != ERR_OK || pcb == NULL) {
        return ERR_VAL;
    }
    echo_connection_t* connection = NULL;
    for (unsigned i = 0; i < ECHO_TCP_CONNECTIONS; ++i) {
        if (g_connections[i].pcb == NULL) {
            connection = &g_connections[i];
            break;
        }
    }
    if (connection == NULL) {
        tcp_abort(pcb);
        return ERR_ABRT;
    }
    connection->pcb = pcb;
    connection->pending = NULL;
    connection->closing = 0;
    tcp_arg(pcb, connection);
    tcp_recv(pcb, echo_received);
    tcp_sent(pcb, echo_sent);
    tcp_err(pcb, echo_error);
    tcp_poll(pcb, echo_polled, 4); /* every 2 s: retries a pending send or close */
    tcp_nagle_disable(pcb);
    return ERR_OK;
}

int edgeist_net_echo_start(uint16_t port)
{
    struct udp_pcb* udp = udp_new_ip_type(IPADDR_TYPE_V4);
    if (udp == NULL || udp_bind(udp, IP4_ADDR_ANY, port) != ERR_OK) {
        printf("Network: echo service: UDP port %u not available\r\n", (unsigned)port);
        return -1;
    }
    udp_recv(udp, echo_udp_received, NULL);

    struct tcp_pcb* tcp = tcp_new_ip_type(IPADDR_TYPE_V4);
    if (tcp == NULL || tcp_bind(tcp, IP4_ADDR_ANY, port) != ERR_OK) {
        printf("Network: echo service: TCP port %u not available\r\n", (unsigned)port);
        return -1;
    }
    struct tcp_pcb* listener = tcp_listen(tcp);
    if (listener == NULL) {
        tcp_close(tcp);
        printf("Network: echo service: TCP port %u cannot listen\r\n", (unsigned)port);
        return -1;
    }
    tcp_accept(listener, echo_accepted);
    printf("Network: echo service on UDP and TCP port %u\r\n", (unsigned)port);
    return 0;
}

void edgeist_net_echo_counters(uint32_t* udp_datagrams, uint32_t* tcp_bytes)
{
    *udp_datagrams = g_udp_datagrams;
    *tcp_bytes = g_tcp_bytes;
}
