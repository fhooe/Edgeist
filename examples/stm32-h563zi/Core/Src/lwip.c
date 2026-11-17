/* Network bring-up for the NUCLEO-H563ZI: lwIP without an RTOS (NO_SYS = 1), polled from
   the main loop. The address is either obtained by DHCP, with the static address of the
   board configuration as fall-back, or static from the start (EDGEIST_BOARD_USE_DHCP = 0,
   always the case for a board that is a node of a cluster). */

/* Includes ------------------------------------------------------------------*/
#include "lwip.h"
#include "lwip/init.h"
#include "lwip/netif.h"
#if defined(__CC_ARM) /* MDK ARM Compiler */
#include "lwip/sio.h"
#endif /* MDK ARM Compiler */
#include "edgeist_app.h"
#include "ethernetif.h"
#include "lwip/debug.h"
#include "lwip/dhcp.h"
#include "lwip/stats.h"
#include "lwip/tcp.h"
#include "lwip/timeouts.h"
#include "main.h"
#include <string.h>

struct netif gnetif;
static uint32_t EthernetLinkTimer;
static uint8_t NetworkReady;

#define USE_DHCP (LWIP_DHCP && EDGEIST_BOARD_USE_DHCP)

static void print_address(const char* how, struct netif* netif)
{
    char ip_str[16];
    ip4addr_ntoa_r(netif_ip4_addr(netif), ip_str, sizeof(ip_str));
    printf("Network: %s address %s\r\n", how, ip_str);
}

#if USE_DHCP
#define DHCP_OFF (uint8_t)0
#define DHCP_START (uint8_t)1
#define DHCP_WAIT_ADDRESS (uint8_t)2
#define DHCP_ADDRESS_ASSIGNED (uint8_t)3
#define DHCP_TIMEOUT (uint8_t)4
#define DHCP_LINK_DOWN (uint8_t)5

#define MAX_DHCP_TRIES 4
static uint32_t DHCPfineTimer = 0;
static uint8_t DHCP_state = DHCP_OFF;
#endif

void ethernet_link_status_updated(struct netif* netif)
{
    if (netif_is_link_up(netif)) {
#if USE_DHCP
        DHCP_state = DHCP_START;
#else
        /* The static address was set by netif_add(). */
        NetworkReady = 1;
        print_address("link up, static", netif);
        BSP_LED_Off(LED_YELLOW);
#endif
    } else {
        NetworkReady = 0;
#if USE_DHCP
        DHCP_state = DHCP_LINK_DOWN;
#else
        BSP_LED_On(LED_YELLOW);
#endif
    }
}

#if LWIP_NETIF_LINK_CALLBACK
void Ethernet_Link_Periodic_Handle(struct netif* netif)
{
    /* Ethernet Link every 100ms */
    if (HAL_GetTick() - EthernetLinkTimer >= 100) {
        EthernetLinkTimer = HAL_GetTick();
        ethernet_link_check_state(netif);
    }
}
#endif

#if USE_DHCP
void DHCP_Process(struct netif* netif)
{
    ip_addr_t ipaddr;
    ip_addr_t netmask;
    ip_addr_t gw;
    struct dhcp* dhcp;

    switch (DHCP_state) {
    case DHCP_START: {
        printf("Network: link up, looking for a DHCP server\r\n");
        BSP_LED_Off(LED_YELLOW);
        ip_addr_set_zero_ip4(&netif->ip_addr);
        ip_addr_set_zero_ip4(&netif->netmask);
        ip_addr_set_zero_ip4(&netif->gw);
        dhcp_start(netif);
        DHCP_state = DHCP_WAIT_ADDRESS;
    } break;

    case DHCP_WAIT_ADDRESS: {
        if (dhcp_supplied_address(netif)) {
            DHCP_state = DHCP_ADDRESS_ASSIGNED;
            NetworkReady = 1;
            print_address("DHCP", netif);
        } else {
            dhcp = (struct dhcp*)netif_get_client_data(netif, LWIP_NETIF_CLIENT_DATA_INDEX_DHCP);

            /* DHCP timeout: fall back to the configured static address */
            if (dhcp->tries > MAX_DHCP_TRIES) {
                DHCP_state = DHCP_TIMEOUT;
                dhcp_stop(netif);

                IP_ADDR4(&ipaddr, IP_ADDR0, IP_ADDR1, IP_ADDR2, IP_ADDR3);
                IP_ADDR4(&netmask, NETMASK_ADDR0, NETMASK_ADDR1, NETMASK_ADDR2, NETMASK_ADDR3);
                IP_ADDR4(&gw, GW_ADDR0, GW_ADDR1, GW_ADDR2, GW_ADDR3);
                netif_set_addr(netif, &ipaddr, &netmask, &gw);
                NetworkReady = 1;
                print_address("no DHCP answer, static", netif);
            }
        }
    } break;

    case DHCP_LINK_DOWN: {
        DHCP_state = DHCP_OFF;
        BSP_LED_On(LED_YELLOW);
    } break;

    default:
        break;
    }
}

void DHCP_Periodic_Handle(struct netif* netif)
{
    /* Fine DHCP periodic process every 500ms */
    if (HAL_GetTick() - DHCPfineTimer >= DHCP_FINE_TIMER_MSECS) {
        DHCPfineTimer = HAL_GetTick();
        DHCP_Process(netif);
    }
}
#endif

/* One pass of the network stack. This is also the poll hook of the lwip_tcp transport. */
void edgeist_network_poll(void)
{
    /* Read received packets from the Ethernet buffers and hand them to lwIP */
    ethernetif_input(&gnetif);

    /* lwIP timers (TCP, ARP, DHCP) */
    sys_check_timeouts();

#if LWIP_NETIF_LINK_CALLBACK
    Ethernet_Link_Periodic_Handle(&gnetif);
#endif

#if USE_DHCP
    DHCP_Periodic_Handle(&gnetif);
#endif
}

int edgeist_network_ready(void)
{
    return NetworkReady != 0;
}
