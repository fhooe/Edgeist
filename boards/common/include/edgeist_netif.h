/* lwIP network interface driver of a board: the hardware side of
 * boards/common/network/lwip/edgeist_net_lwip.c.
 *
 * A board with Ethernet implements these three functions in boards/<name>/network/
 * (MAC, PHY, DMA, pins). They are hardware abstraction only: no Edgeist code and no
 * address management, which is done by the generic layer.
 */
#ifndef EDGEIST_NETIF_H
#define EDGEIST_NETIF_H

#include "lwip/err.h"
#include "lwip/netif.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The init callback passed to netif_add(). Brings up the MAC, its DMA and the PHY and
 * fills in hwaddr, mtu, flags and the output functions of `netif`. netif->state points to
 * the 6-byte MAC address to use (see edgeist_net_mac_address()). The link is not started
 * here: board_netif_link_check() does that once the PHY reports a link. */
err_t board_netif_init(struct netif* netif);

/* Hands every frame received since the last call to netif->input(). */
void board_netif_input(struct netif* netif);

/* Reads the PHY and follows its state: on a new link, configures speed and duplex, starts
 * the MAC and calls netif_set_link_up(); on a lost link, stops the MAC and calls
 * netif_set_link_down(). Called every 100 ms. */
void board_netif_link_check(struct netif* netif);

/* Optional: the kind of link for the address announcement ("ethernet" if the board does not say;
 * a radio says "wlan") and, for a radio, its signal strength in dBm (0: none or unknown; then the
 * announcement leaves it out). A board without them need not define them: the defaults are in
 * boards/common/network/lwip/edgeist_net_lwip.c. */
const char* board_netif_link(void);
int board_netif_rssi(void);

#ifdef __cplusplus
}
#endif

#endif /* EDGEIST_NETIF_H */
