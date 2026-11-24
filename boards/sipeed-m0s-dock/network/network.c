/* Sipeed M0S Dock: the WLAN radio of the board (edgeist_netif_wlan.h) for the WLAN station of
 * boards/common/network/bouffalo. Written by hand.
 *
 * The M0S module has the BL616's radio with a PCB antenna and its RF parameters in network/rf_params.c.
 * The dock is powered from the USB-C connector through an LDO; the radio's peaks (about 300 mA while it
 * transmits at 20 dBm) are within what a USB port gives, so the transmit power is not limited. */
#include "edgeist_netif_wlan.h"

int board_wlan_present(void)
{
    return 1;
}

int board_wlan_max_tx_power_dbm(void)
{
    return 0; /* the chip's default: the power tables of rf_params.c */
}
