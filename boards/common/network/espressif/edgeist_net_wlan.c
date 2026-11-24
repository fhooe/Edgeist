/* The WLAN station of the network layer on Espressif's SDKs (edgeist_net_espressif.h): the same
 * esp_wifi and esp_event API on ESP-IDF and on the ESP8266 RTOS SDK. The network to join comes
 * from the build: EDGEIST_WLAN_SSID and EDGEIST_WLAN_PASSWORD of the generated
 * edgeist_wlan_config.h (boards/common/cmake/EdgeistEspIdf.cmake); the board says whether it has
 * the radio and how much transmit power its supply takes (edgeist_netif_wlan.h).
 *
 * A lost association is brought back every RECONNECT_INTERVAL_MS for as long as it takes; the
 * address is kept over a short loss, so TCP connections survive it, as on lwip/.
 *
 * Power save is off: in its default mode the station sleeps between beacons, and every answer can
 * wait up to a beacon interval (about 100 ms), which a request/reply protocol like the one of the
 * cluster would pay on every frame. */
#include <stdio.h>
#include <string.h>

#include "esp_event.h"
#include "esp_wifi.h"

#include "edgeist_board.h"
#include "edgeist_net_espressif.h"
#include "edgeist_netif_wlan.h"
#include "edgeist_wlan_config.h"

#define RECONNECT_INTERVAL_MS 2000U

static edgeist_net_iface_t* g_wlan; /* NULL: no WLAN */
static volatile uint32_t g_reconnect_due; /* 1: an association attempt is due at g_reconnect_at */
static volatile uint32_t g_reconnect_at;
static volatile uint32_t g_wlan_attempts; /* failed attempts since the last association */

static const char* disconnect_reason(unsigned reason)
{
    switch (reason) {
    case WIFI_REASON_NO_AP_FOUND:
        return "network not found";
    case WIFI_REASON_AUTH_FAIL:
    case WIFI_REASON_4WAY_HANDSHAKE_TIMEOUT:
    case WIFI_REASON_HANDSHAKE_TIMEOUT:
        return "authentication failed: wrong password, or the access point was busy";
    default:
        return "see esp_wifi_types.h";
    }
}

static void schedule_reconnect(void)
{
    g_reconnect_at = board_millis() + RECONNECT_INTERVAL_MS;
    g_reconnect_due = 1U;
}

static void wifi_event(void* argument, esp_event_base_t base, int32_t id, void* data)
{
    (void)argument;
    (void)base;
    if (g_wlan == NULL) {
        return;
    }
    if (id == WIFI_EVENT_STA_START) {
        printf("Network: WLAN started, joining \"%s\"\r\n", EDGEIST_WLAN_SSID);
        if (esp_wifi_connect() != ESP_OK) {
            schedule_reconnect();
        }
    } else if (id == WIFI_EVENT_STA_CONNECTED) {
        const wifi_event_sta_connected_t* event = (const wifi_event_sta_connected_t*)data;
        g_wlan->link_up = 1;
        g_wlan_attempts = 0U;
        g_reconnect_due = 0U;
        printf("Network: WLAN joined \"%.*s\", channel %u\r\n", (int)event->ssid_len, (const char*)event->ssid, (unsigned)event->channel);
        edgeist_net_update_led();
    } else if (id == WIFI_EVENT_STA_DISCONNECTED) {
        const wifi_event_sta_disconnected_t* event = (const wifi_event_sta_disconnected_t*)data;
        const int was_up = g_wlan->link_up;
        g_wlan->link_up = 0;
        edgeist_net_update_led();
        if (was_up) {
            printf("Network: WLAN connection lost (reason %u), joining again\r\n", (unsigned)event->reason);
        } else if (g_wlan_attempts % 15U == 0U) {
            printf("Network: WLAN \"%s\" not joined (reason %u: %s), trying again\r\n", EDGEIST_WLAN_SSID, (unsigned)event->reason,
                disconnect_reason(event->reason));
        }
        ++g_wlan_attempts;
        schedule_reconnect();
    }
}

int edgeist_net_wlan_start(int primary)
{
    if (!board_wlan_present()) {
        return 0;
    }
    if (EDGEIST_WLAN_SSID[0] == '\0') {
        printf("Network: no WLAN configured (EDGEIST_BOARD_WLAN_SSID is empty), the radio stays off\r\n");
        return 0;
    }
    if (strlen(EDGEIST_WLAN_SSID) > 32U || strlen(EDGEIST_WLAN_PASSWORD) > 64U) {
        printf("Network: WLAN SSID longer than 32 or password longer than 64 characters, the radio stays off\r\n");
        return 0;
    }
    if (edgeist_net_iface_count >= EDGEIST_NET_MAX_INTERFACES) {
        return 0;
    }
    edgeist_net_iface_t* iface = &edgeist_net_ifaces[edgeist_net_iface_count];
    iface->name = "wlan0";
    iface->link = EDGEIST_NET_LINK_WLAN;
    iface->primary = primary;
    iface->handle = edgeist_net_backend_wlan_netif();
    if (iface->handle == NULL) {
        printf("Network: the WLAN interface could not be created\r\n");
        return 0;
    }
    const wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
    esp_err_t error = esp_wifi_init(&init);
    if (error == ESP_OK) {
        /* The network comes from the build, not from an earlier configuration kept in NVS. */
        error = esp_wifi_set_storage(WIFI_STORAGE_RAM);
    }
    if (error == ESP_OK) {
        error = esp_wifi_set_mode(WIFI_MODE_STA);
    }
    wifi_config_t config;
    memset(&config, 0, sizeof(config));
    memcpy(config.sta.ssid, EDGEIST_WLAN_SSID, strlen(EDGEIST_WLAN_SSID));
    memcpy(config.sta.password, EDGEIST_WLAN_PASSWORD, strlen(EDGEIST_WLAN_PASSWORD));
    /* WPA2 or better when there is a password; an open network otherwise. */
    config.sta.threshold.authmode = EDGEIST_WLAN_PASSWORD[0] != '\0' ? WIFI_AUTH_WPA2_PSK : WIFI_AUTH_OPEN;
    config.sta.scan_method = WIFI_ALL_CHANNEL_SCAN;
    config.sta.sort_method = WIFI_CONNECT_AP_BY_SIGNAL;
    if (error == ESP_OK) {
        error = esp_wifi_set_config(WIFI_IF_STA, &config);
    }
    if (error == ESP_OK) {
        error = esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, wifi_event, NULL);
    }
    if (error != ESP_OK) {
        printf("Network: the WLAN could not be set up (%s)\r\n", esp_err_to_name(error));
        return 0;
    }
    edgeist_net_backend_configure(iface);
    g_wlan = iface;
    ++edgeist_net_iface_count;
    error = esp_wifi_start();
    if (error == ESP_OK) {
        error = esp_wifi_set_ps(WIFI_PS_NONE);
    }
    const int max_dbm = board_wlan_max_tx_power_dbm();
    if (error == ESP_OK && max_dbm > 0) {
        /* In steps of 0.25 dBm, 2 to 20 dBm. */
        const int quarter_dbm = max_dbm < 2 ? 8 : (max_dbm > 20 ? 80 : max_dbm * 4);
        error = esp_wifi_set_max_tx_power((int8_t)quarter_dbm);
        if (error == ESP_OK) {
            printf("Network: WLAN transmit power limited to %d dBm (board supply)\r\n", quarter_dbm / 4);
        }
    }
    if (error != ESP_OK) {
        printf("Network: the WLAN could not be started (%s)\r\n", esp_err_to_name(error));
    }
    return 1;
}

int edgeist_net_wlan_rssi(const edgeist_net_iface_t* iface)
{
    wifi_ap_record_t access_point;
    if (iface != g_wlan || !iface->link_up || esp_wifi_sta_get_ap_info(&access_point) != ESP_OK) {
        return 0;
    }
    return access_point.rssi;
}

void edgeist_net_wlan_step(uint32_t now_ms)
{
    if (g_wlan == NULL || !g_reconnect_due || (int32_t)(now_ms - g_reconnect_at) < 0) {
        return;
    }
    g_reconnect_due = 0U;
    if (esp_wifi_connect() != ESP_OK) {
        schedule_reconnect();
    }
}
