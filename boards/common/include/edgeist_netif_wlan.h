/* The WLAN radio of a board with an Espressif chip, on ESP-IDF (the ESP32 family) or on the
 * ESP8266 RTOS SDK, or with a Bouffalo Lab chip (the BL616 of the Sipeed M0S Dock): the hardware side
 * of the WLAN station of boards/common/network/espressif/edgeist_net_wlan.c and
 * boards/common/network/bouffalo/edgeist_net_bouffalo.c.
 *
 * A board implements these functions in boards/<name>/network/ (an ESP32 board as part of
 * edgeist_netif_espidf.h). They say whether the radio may be used and what the board's supply
 * allows, nothing more: no addresses, no WLAN credentials, no Edgeist code. Which network the
 * station joins comes from the build (EDGEIST_BOARD_WLAN_SSID, EDGEIST_BOARD_WLAN_PASSWORD, see
 * boards/common/cmake/EdgeistEspIdf.cmake).
 */
#ifndef EDGEIST_NETIF_WLAN_H
#define EDGEIST_NETIF_WLAN_H

#ifdef __cplusplus
extern "C" {
#endif

/* 1 if the firmware may use the WLAN radio of the chip as a station. */
int board_wlan_present(void);

/* The highest WLAN transmit power the board's supply allows, in dBm; 0 keeps the chip's
 * default (about 20 dBm). A board whose regulator sags at the current peaks of the radio, so
 * that the brownout detector resets the chip while it joins or sends, gives a lower value. */
int board_wlan_max_tx_power_dbm(void);

#ifdef __cplusplus
}
#endif

#endif /* EDGEIST_NETIF_WLAN_H */
