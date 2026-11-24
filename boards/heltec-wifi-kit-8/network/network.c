/* Network interface of the Heltec WiFi Kit 8 (edgeist_netif_wlan.h): the WLAN radio of the
 * ESP8266EX (802.11 b/g/n, 2.4 GHz) as a station, the board's only network interface. */
#include "edgeist_netif_wlan.h"

int board_wlan_present(void)
{
    return 1;
}

/* The chip's default transmit power (about 20 dBm). */
int board_wlan_max_tx_power_dbm(void)
{
    return 0;
}
