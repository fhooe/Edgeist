/* edgeist_net.h on lwIP 2.1.2 without an RTOS (NO_SYS = 1), polled from the main loop.
 *
 * Board-independent: the hardware is behind edgeist_netif.h (boards/<name>/network), time
 * and LEDs behind edgeist_board.h. One interface, Ethernet ("eth0"), which is the primary one.
 *
 * Address: stand-alone boards ask a DHCP server, from the main loop, for as long as the link
 * is up. If none answers after three tries, the board takes a link-local address
 * (169.254.x.x, lwIP AutoIP, checked by ARP against the other devices on the link) and keeps
 * asking; a DHCP address replaces it when it comes. A lost link keeps the address; when the
 * link is back, the server is asked to confirm it (link_changed()). A cluster node uses its
 * static address from the start.
 *
 * Telling the laptop: every new address is printed on the console, and while the board has
 * one it broadcasts a one-line announcement (UDP to 255.255.255.255, port
 * EDGEIST_BOARD_ANNOUNCE_PORT, every ANNOUNCE_INTERVAL_MS and at once on a change):
 *
 *     edgeist board=NUCLEO-F767ZI ip=10.42.1.7 mac=02:ed:00:00:f7:67 via=dhcp link=ethernet echo=7 uptime=42
 *
 * boards/common/tools/net_discover.py lists the boards from these. Broadcasts reach the
 * laptop whatever its own address is, as long as it is on the same Ethernet segment.
 *
 * Every board also answers as an echo server (edgeist_net_echo.c) on EDGEIST_BOARD_ECHO_PORT,
 * unless that is 0. */
#include <stdio.h>
#include <string.h>

#include "edgeist_board.h"
#include "edgeist_board_config.h"
#include "edgeist_net.h"
#include "edgeist_net_command.h"
#include "edgeist_net_echo.h"
#include "edgeist_net_status.h"
#include "edgeist_netif.h"
#include "lwip/autoip.h"
#include "lwip/dhcp.h"
#include "lwip/init.h"
#include "lwip/netif.h"
#include "lwip/timeouts.h"
#include "lwip/udp.h"
#include "netif/ethernet.h"

#define LINK_CHECK_INTERVAL_MS 100U
#define ECHO_REPORT_INTERVAL_MS 10000U
#define ANNOUNCE_INTERVAL_MS 5000U

static struct netif g_netif;
static uint8_t g_mac[6];
static edgeist_net_config_t g_config;
static int g_started;
static int g_ready;
static int g_dhcp_running;
static uint32_t g_link_timer;
static uint32_t g_echo_timer;
static uint32_t g_echo_reported[2];
static struct udp_pcb* g_announce_pcb;
static uint32_t g_announce_timer;
static ip4_addr_t g_reported_address; /* last address printed and announced; 0: none */

/* lwIP's clock (LWIP_TIMERS with NO_SYS). */
u32_t sys_now(void)
{
    return board_millis();
}

void edgeist_net_mac_address(uint8_t mac[6])
{
    /* FNV-1a over the three UID words. */
    uint32_t uid[3];
    board_unique_id(uid);
    uint32_t hash = 2166136261UL;
    for (unsigned word = 0; word < 3U; ++word) {
        for (unsigned shift = 0; shift < 32U; shift += 8U) {
            hash ^= (uid[word] >> shift) & 0xFFU;
            hash *= 16777619UL;
        }
    }
    mac[0] = 0x02; /* locally administered, unicast */
    mac[1] = 0xED;
    mac[2] = (uint8_t)(hash >> 24);
    mac[3] = (uint8_t)(hash >> 16);
    mac[4] = (uint8_t)(hash >> 8);
    mac[5] = (uint8_t)hash;
}

static void set_static_address(void)
{
    ip4_addr_t address;
    ip4_addr_t netmask;
    ip4_addr_t gateway;
    IP4_ADDR(&address, g_config.address[0], g_config.address[1], g_config.address[2], g_config.address[3]);
    IP4_ADDR(&netmask, g_config.netmask[0], g_config.netmask[1], g_config.netmask[2], g_config.netmask[3]);
    IP4_ADDR(&gateway, g_config.gateway[0], g_config.gateway[1], g_config.gateway[2], g_config.gateway[3]);
    netif_set_addr(&g_netif, &address, &netmask, &gateway);
}

static const char* address_source(void)
{
#if LWIP_DHCP
    if (dhcp_supplied_address(&g_netif)) {
        return "dhcp";
    }
#endif
#if LWIP_AUTOIP
    if (autoip_supplied_address(&g_netif)) {
        return "link-local";
    }
#endif
    return "static";
}

static int has_address(void)
{
    if (!netif_is_link_up(&g_netif)) {
        return 0;
    }
#if LWIP_DHCP
    if (g_config.use_dhcp) {
        return dhcp_supplied_address(&g_netif) || (LWIP_AUTOIP && autoip_supplied_address(&g_netif));
    }
#endif
    return !ip4_addr_isany_val(*netif_ip4_addr(&g_netif));
}

/* DHCP starts with the first link and then keeps running. A lost link leaves the address in
 * place: when the link comes back, netif_set_link_up() has lwIP ask the server to confirm it
 * (DHCP state REBOOTING; a link-local address is probed again), so TCP connections survive a
 * short loss of the link, such as a cable pulled and put back or a PHY that renegotiates. Only
 * a server that refuses the address leads to a new one, and only that ends the connections. */
static void link_changed(struct netif* netif)
{
    if (netif_is_link_up(netif)) {
        board_led(BOARD_LED_NETWORK, 0);
#if LWIP_DHCP
        if (g_config.use_dhcp) {
            if (g_dhcp_running) {
                printf("Network: link up, confirming the address by DHCP\r\n");
                return;
            }
            printf("Network: link up, asking for an address by DHCP\r\n");
            g_dhcp_running = dhcp_start(netif) == ERR_OK;
            return;
        }
#endif
        set_static_address();
    } else {
        board_led(BOARD_LED_NETWORK, 1);
        printf("Network: link down\r\n");
    }
}

__attribute__((weak)) const char* board_netif_link(void)
{
    return "ethernet";
}

__attribute__((weak)) int board_netif_rssi(void)
{
    return 0;
}

static void announce(void)
{
    if (g_announce_pcb == NULL) {
        return;
    }
    char text[176];
    char address[16];
    char rssi[16] = "";
    ip4addr_ntoa_r(netif_ip4_addr(&g_netif), address, sizeof(address));
    const int dbm = board_netif_rssi();
    if (dbm != 0) {
        snprintf(rssi, sizeof(rssi), " rssi=%d", dbm);
    }
    /* The address the interface uses: a radio may have its own instead of the derived one. */
    const uint8_t* mac = g_netif.hwaddr;
    const int length = snprintf(text, sizeof(text), "edgeist board=%s ip=%s mac=%02x:%02x:%02x:%02x:%02x:%02x via=%s link=%s%s echo=%u uptime=%lu\n",
        board_name(), address, mac[0], mac[1], mac[2], mac[3], mac[4], mac[5], address_source(), board_netif_link(), rssi,
        (unsigned)EDGEIST_BOARD_ECHO_PORT, (unsigned long)(board_millis() / 1000U));
    if (length <= 0 || (size_t)length >= sizeof(text)) {
        return;
    }
    struct pbuf* p = pbuf_alloc(PBUF_TRANSPORT, (u16_t)length, PBUF_RAM);
    if (p == NULL) {
        return;
    }
    pbuf_take(p, text, (u16_t)length);
    (void)udp_sendto_if(g_announce_pcb, p, IP4_ADDR_BROADCAST, EDGEIST_BOARD_ANNOUNCE_PORT, &g_netif);
    pbuf_free(p);
}

/* Follows the address: prints and announces every new one, and repeats the announcement. */
static void address_step(uint32_t now)
{
    g_ready = has_address();
    if (!g_ready) {
        if (!ip4_addr_isany_val(g_reported_address)) {
            board_status_address("");
        }
        ip4_addr_set_zero(&g_reported_address);
        return;
    }
    if (!ip4_addr_cmp(&g_reported_address, netif_ip4_addr(&g_netif))) {
        ip4_addr_copy(g_reported_address, *netif_ip4_addr(&g_netif));
        char address[16];
        ip4addr_ntoa_r(&g_reported_address, address, sizeof(address));
        printf("Network: address %s (%s)\r\n", address, address_source());
        char status[48];
        snprintf(status, sizeof(status), "Adresse %s (%s)", address, address_source());
        board_status_line(status);
        board_status_address(address);
        g_announce_timer = now - ANNOUNCE_INTERVAL_MS; /* announce now */
    }
    if (EDGEIST_BOARD_ANNOUNCE_PORT != 0U && now - g_announce_timer >= ANNOUNCE_INTERVAL_MS) {
        g_announce_timer = now;
        announce();
    }
}

int edgeist_net_init(const edgeist_net_config_t* config)
{
    g_config = *config;
    edgeist_net_mac_address(g_mac);
    lwip_init();

    ip4_addr_t address;
    ip4_addr_t netmask;
    ip4_addr_t gateway;
    IP4_ADDR(&address, config->address[0], config->address[1], config->address[2], config->address[3]);
    IP4_ADDR(&netmask, config->netmask[0], config->netmask[1], config->netmask[2], config->netmask[3]);
    IP4_ADDR(&gateway, config->gateway[0], config->gateway[1], config->gateway[2], config->gateway[3]);
    board_led(BOARD_LED_NETWORK, 1); /* until the PHY reports a link */
    /* netif->state carries the MAC address to the board's driver (edgeist_netif.h). */
    if (netif_add(&g_netif, &address, &netmask, &gateway, g_mac, board_netif_init, ethernet_input) == NULL) {
        printf("Network: the network interface could not be started\r\n");
        return -1;
    }
    netif_set_default(&g_netif);
    netif_set_link_callback(&g_netif, link_changed);
    netif_set_up(&g_netif);
    if (netif_is_link_up(&g_netif)) {
        /* board_netif_init() already looks at the PHY; a link found there came before the
           callback above was set: start the address now. */
        link_changed(&g_netif);
    }
    g_link_timer = board_millis();
    g_echo_timer = board_millis();
#if EDGEIST_BOARD_ANNOUNCE_PORT != 0
    g_announce_pcb = udp_new_ip_type(IPADDR_TYPE_V4);
#endif
#if EDGEIST_BOARD_ECHO_PORT != 0
    (void)edgeist_net_echo_start(EDGEIST_BOARD_ECHO_PORT);
#endif
#if EDGEIST_BOARD_STATUS_PORT != 0
    (void)edgeist_net_status_start(EDGEIST_BOARD_STATUS_PORT);
#endif
#if EDGEIST_BOARD_COMMAND_PORT != 0
    (void)edgeist_net_command_start(EDGEIST_BOARD_COMMAND_PORT);
#endif
    g_started = 1;
    return 0;
}

void edgeist_net_poll(void)
{
    if (!g_started) {
        return;
    }
    board_netif_input(&g_netif);
    sys_check_timeouts();
    const uint32_t now = board_millis();
    if (now - g_link_timer >= LINK_CHECK_INTERVAL_MS) {
        g_link_timer = now;
        board_netif_link_check(&g_netif);
    }
    address_step(now);
    edgeist_net_status_poll(now);
#if EDGEIST_BOARD_ECHO_PORT != 0
    if (now - g_echo_timer >= ECHO_REPORT_INTERVAL_MS) {
        g_echo_timer = now;
        uint32_t counters[2];
        edgeist_net_echo_counters(&counters[0], &counters[1]);
        if (counters[0] != g_echo_reported[0] || counters[1] != g_echo_reported[1]) {
            g_echo_reported[0] = counters[0];
            g_echo_reported[1] = counters[1];
            printf("Network: echoed %lu UDP datagrams, %lu TCP bytes\r\n", (unsigned long)counters[0], (unsigned long)counters[1]);
        }
    }
#endif
}

int edgeist_net_ready(void)
{
    return g_ready;
}

void edgeist_net_address(uint8_t address[4])
{
    const uint32_t value = g_ready ? ip4_addr_get_u32(netif_ip4_addr(&g_netif)) : 0U; /* network byte order */
    memcpy(address, &value, 4);
}

unsigned edgeist_net_interface_count(void)
{
    return g_started ? 1U : 0U;
}

int edgeist_net_interface(unsigned index, edgeist_net_interface_t* info)
{
    if (!g_started || index != 0U || info == NULL) {
        return -1;
    }
    memset(info, 0, sizeof(*info));
    info->name = "eth0";
    info->link = EDGEIST_NET_LINK_ETHERNET;
    info->primary = 1;
    info->link_up = netif_is_link_up(&g_netif) ? 1 : 0;
    info->ready = g_ready;
    edgeist_net_address(info->address);
    memcpy(info->mac, g_mac, sizeof(info->mac));
    info->via = g_ready ? address_source() : "";
    return 0;
}

/* The stream (edgeist_net.h): not on this stack. Its messages are made for boards with megabytes of
 * RAM and an operating system (a camera's frames); the network layers with sockets have it. */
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
