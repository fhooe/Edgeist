/* Network interfaces of an ESP32 board: the hardware side of the network layer on ESP-IDF
 * (boards/common/network/espidf and espressif, edgeist_net.h), the counterpart of edgeist_netif.h
 * of the bare-metal boards.
 *
 * A board implements these functions in boards/<name>/network/: the two of the WLAN radio
 * (edgeist_netif_wlan.h) and the two below. They say which radios and PHYs the board has and how
 * they are wired, nothing more: no addresses, no WLAN credentials, no Edgeist code. The generic
 * layer puts each interface under esp_netif, gives it its address and runs the services of
 * edgeist_net.h on it. A board may have both a WLAN station and Ethernet; both then run at the
 * same time.
 */
#ifndef EDGEIST_NETIF_ESPIDF_H
#define EDGEIST_NETIF_ESPIDF_H

#include "edgeist_net.h"
#include "edgeist_netif_wlan.h"
#include "esp_eth_driver.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Installs the driver of the board's Ethernet MAC and PHY (esp_eth_driver_install()) and
 * returns its handle, or NULL if the board has no Ethernet. Not started: the generic layer
 * attaches it to esp_netif and starts it. */
esp_eth_handle_t board_ethernet_install(void);

/* The primary interface of a board that has both: the one that carries the node's address. */
edgeist_net_link_t board_net_primary(void);

#ifdef __cplusplus
}
#endif

#endif /* EDGEIST_NETIF_ESPIDF_H */
