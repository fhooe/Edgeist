/* edgeist_net.h on ESP-IDF (the ESP32 family): the backend of the network layer on Espressif's
 * SDKs (boards/common/network/espressif/edgeist_net_espressif.h) for ESP-IDF's lwIP and esp_netif.
 *
 * Board-independent: what the board has comes from edgeist_netif_espidf.h
 * (boards/<name>/network): the WLAN radio as a station, an Ethernet MAC + PHY, or both. Each
 * becomes an esp_netif interface ("wlan0", "eth0"). The primary one (board_net_primary()) gets
 * the node's address from edgeist_net_config_t, by DHCP or static; every other one asks DHCP.
 *
 * This file makes the interfaces and gives them their addresses; the WLAN station
 * (espressif/edgeist_net_wlan.c) is shared with the ESP8266 (esp8266/), the services on the sockets
 * (sockets/edgeist_net_services.c: announcements, echo, status lines, commands) also with Linux. */
#include <stdio.h>
#include <string.h>

#include "esp_eth.h"
#include "esp_event.h"
#include "esp_mac.h"
#include "esp_netif.h"
#include "esp_wifi.h" /* esp_netif_create_default_wifi_sta() */
#include "nvs_flash.h"

#include "edgeist_board.h"
#include "edgeist_net.h"
#include "edgeist_net_espressif.h"
#include "edgeist_netif_espidf.h"

static int g_started;

/* --- Interfaces (edgeist_net_espressif.h) ------------------------------------------------------- */

uint32_t edgeist_net_backend_address(const edgeist_net_iface_t* iface, uint32_t* netmask)
{
    esp_netif_ip_info_t info;
    if (iface->handle == NULL || esp_netif_get_ip_info((esp_netif_t*)iface->handle, &info) != ESP_OK) {
        return 0U;
    }
    if (netmask != NULL) {
        *netmask = info.netmask.addr;
    }
    return info.ip.addr;
}

const char* edgeist_net_backend_via(const edgeist_net_iface_t* iface)
{
    esp_netif_dhcp_status_t status = ESP_NETIF_DHCP_INIT;
    if (iface->handle != NULL && esp_netif_dhcpc_get_status((esp_netif_t*)iface->handle, &status) == ESP_OK && status == ESP_NETIF_DHCP_STARTED) {
        return "dhcp";
    }
    return "static";
}

/* Before the interface's driver started, esp_netif has no MAC address yet: the factory address of
 * the interface type is read instead. */
void edgeist_net_backend_mac(const edgeist_net_iface_t* iface, uint8_t mac[6])
{
    memset(mac, 0, 6);
    if (iface->handle != NULL) {
        (void)esp_netif_get_mac((esp_netif_t*)iface->handle, mac);
    }
    if ((mac[0] | mac[1] | mac[2] | mac[3] | mac[4] | mac[5]) == 0U) {
        (void)esp_read_mac(mac, iface->link == EDGEIST_NET_LINK_WLAN ? ESP_MAC_WIFI_STA : ESP_MAC_ETH);
    }
}

void* edgeist_net_backend_wlan_netif(void)
{
    return esp_netif_create_default_wifi_sta();
}

/* The primary interface takes the address of the configuration; the others ask DHCP. The host
 * name ("edgeist-" and the last three bytes of the MAC) shows in the DHCP server's table. */
void edgeist_net_backend_configure(edgeist_net_iface_t* iface)
{
    esp_netif_t* netif = (esp_netif_t*)iface->handle;
    uint8_t mac[6];
    edgeist_net_backend_mac(iface, mac);
    char host_name[24];
    snprintf(host_name, sizeof(host_name), "edgeist-%02x%02x%02x", mac[3], mac[4], mac[5]);
    (void)esp_netif_set_hostname(netif, host_name);
    const edgeist_net_config_t* config = &edgeist_net_config;
    if (!iface->primary || config->use_dhcp) {
        return;
    }
    (void)esp_netif_dhcpc_stop(netif);
    esp_netif_ip_info_t info;
    memset(&info, 0, sizeof(info));
    info.ip.addr = ESP_IP4TOADDR(config->address[0], config->address[1], config->address[2], config->address[3]);
    info.netmask.addr = ESP_IP4TOADDR(config->netmask[0], config->netmask[1], config->netmask[2], config->netmask[3]);
    info.gw.addr = ESP_IP4TOADDR(config->gateway[0], config->gateway[1], config->gateway[2], config->gateway[3]);
    if (esp_netif_set_ip_info(netif, &info) != ESP_OK) {
        printf("Network: the static address could not be set on %s\r\n", iface->name);
    }
}

/* --- Ethernet ---------------------------------------------------------------------------------------- */

static void ethernet_event(void* argument, esp_event_base_t base, int32_t id, void* data)
{
    (void)base;
    (void)data;
    edgeist_net_iface_t* iface = (edgeist_net_iface_t*)argument;
    if (id == ETHERNET_EVENT_CONNECTED) {
        iface->link_up = 1;
        printf("Network: Ethernet link up\r\n");
    } else if (id == ETHERNET_EVENT_DISCONNECTED) {
        iface->link_up = 0;
        printf("Network: Ethernet link down\r\n");
    }
    edgeist_net_update_led();
}

static int start_ethernet(int primary)
{
    if (edgeist_net_iface_count >= EDGEIST_NET_MAX_INTERFACES) {
        return 0;
    }
    esp_eth_handle_t handle = board_ethernet_install();
    if (handle == NULL) {
        return 0;
    }
    edgeist_net_iface_t* iface = &edgeist_net_ifaces[edgeist_net_iface_count];
    iface->name = "eth0";
    iface->link = EDGEIST_NET_LINK_ETHERNET;
    iface->primary = primary;
    const esp_netif_config_t config = ESP_NETIF_DEFAULT_ETH();
    esp_netif_t* netif = esp_netif_new(&config);
    iface->handle = netif;
    esp_err_t error = netif != NULL ? ESP_OK : ESP_FAIL;
    if (error == ESP_OK) {
        error = esp_netif_attach(netif, esp_eth_new_netif_glue(handle));
    }
    if (error == ESP_OK) {
        error = esp_event_handler_register(ETH_EVENT, ESP_EVENT_ANY_ID, ethernet_event, iface);
    }
    if (error != ESP_OK) {
        printf("Network: the Ethernet interface could not be set up (%s)\r\n", esp_err_to_name(error));
        return 0;
    }
    edgeist_net_backend_configure(iface);
    ++edgeist_net_iface_count;
    error = esp_eth_start(handle);
    if (error != ESP_OK) {
        printf("Network: Ethernet could not be started (%s)\r\n", esp_err_to_name(error));
    }
    return 1;
}

/* --- edgeist_net.h ----------------------------------------------------------------------------------- */

int edgeist_net_init(const edgeist_net_config_t* config)
{
    if (g_started) {
        return 0;
    }
    edgeist_net_config = *config;
    board_led(BOARD_LED_NETWORK, 1); /* until the primary interface has its link */
    esp_err_t error = nvs_flash_init(); /* the WLAN driver keeps its calibration data there */
    if (error == ESP_ERR_NVS_NO_FREE_PAGES || error == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        (void)nvs_flash_erase();
        error = nvs_flash_init();
    }
    if (error == ESP_OK) {
        error = esp_netif_init();
    }
    if (error == ESP_OK) {
        error = esp_event_loop_create_default();
        if (error == ESP_ERR_INVALID_STATE) {
            error = ESP_OK; /* created before */
        }
    }
    if (error != ESP_OK) {
        printf("Network: ESP-IDF's network stack could not be started (%s)\r\n", esp_err_to_name(error));
        return -1;
    }
    /* The primary interface first: it is interface 0. */
    if (board_net_primary() == EDGEIST_NET_LINK_ETHERNET) {
        (void)start_ethernet(1);
        (void)edgeist_net_wlan_start(edgeist_net_iface_count == 0U);
    } else {
        (void)edgeist_net_wlan_start(1);
        (void)start_ethernet(edgeist_net_iface_count == 0U);
    }
    if (edgeist_net_iface_count == 0U) {
        printf("Network: this board has no network interface to start\r\n");
        return -1;
    }
    (void)edgeist_net_services_start();
    g_started = 1;
    return 0;
}
