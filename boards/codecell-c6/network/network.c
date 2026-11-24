/* Network interfaces of the Microbots CodeCell C6 (edgeist_netif_espidf.h): the WLAN radio of the
 * ESP32-C6 (802.11ax, 2.4 GHz) as a station, which is the primary interface. No Ethernet: the
 * ESP32-C6 has no Ethernet MAC (an SPI Ethernet chip on the free pins would be the way). */
#include <stddef.h>

#include "edgeist_netif_espidf.h"

int board_wlan_present(void)
{
    return 1;
}

esp_eth_handle_t board_ethernet_install(void)
{
    return NULL;
}

edgeist_net_link_t board_net_primary(void)
{
    return EDGEIST_NET_LINK_WLAN;
}

/* At full transmit power (about 20 dBm) the current peaks of the radio pull the supply of the
 * board down far enough to trip the brownout detector, on USB from the laptop: once while joining
 * the WLAN and once in a crash right after it (2026-11-20). Limited, the board joins and sends
 * without that. */
int board_wlan_max_tx_power_dbm(void)
{
    return 13;
}
