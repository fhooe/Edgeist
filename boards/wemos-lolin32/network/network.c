/* Network interfaces of the Wemos LOLIN32 (edgeist_netif_espidf.h): the WLAN radio of the ESP32 as
 * a station, which is the primary interface. No Ethernet: the board has no PHY (an RMII PHY on the
 * free pins would be possible, see boards/esp32-thing-plus/network/network.c). */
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

/* The chip's default transmit power (about 20 dBm). */
int board_wlan_max_tx_power_dbm(void)
{
    return 0;
}
