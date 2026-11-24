/* edgeist_net.h on the ESP8266 RTOS SDK (v3.4): the backend of the network layer on Espressif's
 * SDKs (boards/common/network/espressif/edgeist_net_espressif.h) for the SDK's lwIP and its
 * tcpip_adapter (the predecessor of ESP-IDF's esp_netif).
 *
 * The ESP8266 has one network interface: its WLAN radio as a station ("wlan0"), the primary
 * interface, if the board allows it (edgeist_netif_wlan.h) and the build names a network. It
 * gets the node's address from edgeist_net_config_t, by DHCP or static. The WLAN station
 * (espressif/edgeist_net_wlan.c) and the services on the sockets (sockets/edgeist_net_services.c:
 * announcements, echo, status lines, commands) are those of the ESP32 boards.
 *
 * tcpip_adapter makes the station's interface of lwIP when the station starts (its default
 * handler of WIFI_EVENT_STA_START, registered by esp_wifi_init()): the host name is set then. A
 * static address is set before: the default handler of WIFI_EVENT_STA_CONNECTED takes it instead
 * of starting the DHCP client once the DHCP client is stopped. */
#include <stdio.h>
#include <string.h>

#include "esp_event.h"
#include "esp_system.h"
#include "esp_wifi.h"
#include "nvs_flash.h"
#include "tcpip_adapter.h"

#include "edgeist_board.h"
#include "edgeist_net.h"
#include "edgeist_net_espressif.h"

static int g_started;
/* The handle of the station in the interface table: tcpip_adapter names interfaces by number. */
static const tcpip_adapter_if_t g_station = TCPIP_ADAPTER_IF_STA;

/* --- Interfaces (edgeist_net_espressif.h) ------------------------------------------------------- */

uint32_t edgeist_net_backend_address(const edgeist_net_iface_t* iface, uint32_t* netmask)
{
    tcpip_adapter_ip_info_t info;
    if (iface->handle == NULL || tcpip_adapter_get_ip_info(*(const tcpip_adapter_if_t*)iface->handle, &info) != ESP_OK) {
        return 0U;
    }
    if (netmask != NULL) {
        *netmask = info.netmask.addr;
    }
    return info.ip.addr;
}

const char* edgeist_net_backend_via(const edgeist_net_iface_t* iface)
{
    tcpip_adapter_dhcp_status_t status = TCPIP_ADAPTER_DHCP_INIT;
    if (iface->handle != NULL && tcpip_adapter_dhcpc_get_status(*(const tcpip_adapter_if_t*)iface->handle, &status) == ESP_OK &&
        status == TCPIP_ADAPTER_DHCP_STARTED) {
        return "dhcp";
    }
    return "static";
}

/* The factory address of the station, from the eFuses; read once (the SDK logs every reading, and
 * the announcements ask every 5 s). */
void edgeist_net_backend_mac(const edgeist_net_iface_t* iface, uint8_t mac[6])
{
    (void)iface;
    static uint8_t station[6];
    static int known;
    if (!known) {
        known = esp_read_mac(station, ESP_MAC_WIFI_STA) == ESP_OK;
    }
    memcpy(mac, station, 6);
}

void* edgeist_net_backend_wlan_netif(void)
{
    return (void*)&g_station;
}

/* WIFI_EVENT_STA_START, after tcpip_adapter made the interface: the host name ("edgeist-" and the
 * last three bytes of the MAC), shown in the DHCP server's table. */
static void station_started(void* argument, esp_event_base_t base, int32_t id, void* data)
{
    (void)base;
    (void)id;
    (void)data;
    const edgeist_net_iface_t* iface = (const edgeist_net_iface_t*)argument;
    uint8_t mac[6];
    edgeist_net_backend_mac(iface, mac);
    char host_name[24];
    snprintf(host_name, sizeof(host_name), "edgeist-%02x%02x%02x", mac[3], mac[4], mac[5]);
    (void)tcpip_adapter_set_hostname(g_station, host_name);
}

void edgeist_net_backend_configure(edgeist_net_iface_t* iface)
{
    (void)esp_event_handler_register(WIFI_EVENT, WIFI_EVENT_STA_START, station_started, iface);
    const edgeist_net_config_t* config = &edgeist_net_config;
    if (!iface->primary || config->use_dhcp) {
        return;
    }
    (void)tcpip_adapter_dhcpc_stop(g_station);
    tcpip_adapter_ip_info_t info;
    memset(&info, 0, sizeof(info));
    IP4_ADDR(&info.ip, config->address[0], config->address[1], config->address[2], config->address[3]);
    IP4_ADDR(&info.netmask, config->netmask[0], config->netmask[1], config->netmask[2], config->netmask[3]);
    IP4_ADDR(&info.gw, config->gateway[0], config->gateway[1], config->gateway[2], config->gateway[3]);
    if (tcpip_adapter_set_ip_info(g_station, &info) != ESP_OK) {
        printf("Network: the static address could not be set on %s\r\n", iface->name);
    }
}

/* --- edgeist_net.h ----------------------------------------------------------------------------------- */

int edgeist_net_init(const edgeist_net_config_t* config)
{
    if (g_started) {
        return 0;
    }
    edgeist_net_config = *config;
    board_led(BOARD_LED_NETWORK, 1); /* until the station has joined */
    esp_err_t error = nvs_flash_init(); /* the WLAN driver keeps its calibration data there */
    if (error == ESP_ERR_NVS_NO_FREE_PAGES) {
        (void)nvs_flash_erase();
        error = nvs_flash_init();
    }
    if (error == ESP_OK) {
        tcpip_adapter_init();
        error = esp_event_loop_create_default();
        if (error == ESP_ERR_INVALID_STATE) {
            error = ESP_OK; /* created before */
        }
    }
    if (error != ESP_OK) {
        printf("Network: the SDK's network stack could not be started (%s)\r\n", esp_err_to_name(error));
        return -1;
    }
    (void)edgeist_net_wlan_start(1);
    if (edgeist_net_iface_count == 0U) {
        printf("Network: this board has no network interface to start\r\n");
        return -1;
    }
    (void)edgeist_net_services_start();
    g_started = 1;
    return 0;
}
