/* What the two network variants on Espressif's SDKs share beyond the socket services, and the seam
 * between the shared part and the part of each SDK. Internal to boards/common/network: the
 * application sees edgeist_net.h.
 *
 * ESP-IDF (espidf/, the ESP32 family) and the ESP8266 RTOS SDK (esp8266/) both run FreeRTOS and
 * lwIP with its socket API in tasks of their own, and both drive the WLAN radio with the same
 * esp_wifi API. They differ in how an interface of the IP stack is made and given its address
 * (esp_netif or tcpip_adapter) and in which interfaces there are (Ethernet only on ESP-IDF). So:
 *
 *   sockets/                          the services and the cluster transport posix_tcp on the
 *                                     sockets, shared with Linux (sockets/edgeist_net_sockets.h);
 *   espressif/edgeist_net_wlan.c      the WLAN station: joining, keeping the association,
 *                                     transmit power (esp_wifi, esp_event);
 *   espressif/edgeist_net_os_freertos.c  the operating-system primitives of the services;
 *   espidf/ or esp8266/               the backend: edgeist_net_init(), the interfaces of its IP
 *                                     stack, Ethernet where there is one, the functions below.
 */
#ifndef EDGEIST_NET_ESPRESSIF_H
#define EDGEIST_NET_ESPRESSIF_H

#include <stdint.h>

#include "edgeist_net.h"
#include "edgeist_net_sockets.h"

#ifdef __cplusplus
extern "C" {
#endif

/* --- Backend (espidf/ or esp8266/) ------------------------------------------------------------- */

/* The WLAN station's interface of the IP stack (edgeist_net_wlan.c calls it before it starts the
 * radio); its handle, or NULL if it could not be made. */
void* edgeist_net_backend_wlan_netif(void);

/* Host name and, for the primary interface of a static configuration, the address
 * (edgeist_net_config); called once the interface exists, before it starts. */
void edgeist_net_backend_configure(edgeist_net_iface_t* iface);

/* --- WLAN station (espressif/edgeist_net_wlan.c) ------------------------------------------------ */

/* Adds the WLAN station as the next interface of the table and starts the radio, if the board has
 * one (board_wlan_present()) and the build names a network (EDGEIST_WLAN_SSID). 1 if it was added.
 * edgeist_net_wlan_rssi() and edgeist_net_wlan_step() of edgeist_net_sockets.h are there too. */
int edgeist_net_wlan_start(int primary);

#ifdef __cplusplus
}
#endif

#endif /* EDGEIST_NET_ESPRESSIF_H */
