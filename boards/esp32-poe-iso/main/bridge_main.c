/*
 * The lab bridge on an Olimex ESP32-POE-ISO (Rev. D): the Ethernet port and a WLAN access point of
 * the ESP32 as the two ports of one layer-2 bridge (lwIP's IEEE 802.1D bridge, esp_netif_br_glue).
 * WLAN boards that join the access point are in the network of the Ethernet: the router of the
 * lab network gives them their addresses, and the PC and the Ethernet boards reach them directly,
 * broadcasts included (the boards' announcements, DHCP). Not an Edgeist node; a stand-in for a WLAN
 * router in access-point mode (README.md).
 *
 * The access point is a WLAN of its own: a station cannot pass on the frames of other devices
 * (802.11 with three addresses), so the bridge opens the WLAN instead of joining one.
 *
 * Hardware (Olimex schematic ESP32-PoE-ISO_Rev_D): ESP32-WROOM-32D; PHY LAN8710A on the RMII of the
 * ESP32 (TXD0 19, TXD1 22, TX_EN 21, RXD0 25, RXD1 26, CRS_DV 27, fixed by the chip), MDC GPIO23,
 * MDIO GPIO18, the 50 MHz RMII clock from the ESP32 on GPIO17 (EMAC_CLK_OUT_180), the power of the
 * PHY switched by GPIO12. The PHY's address is not documented: the driver looks for it.
 */
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "bridge_wlan_config.h"
#include "driver/gpio.h"
#include "esp_eth.h"
#include "esp_eth_mac_esp.h"
#include "esp_eth_phy_lan87xx.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_mac.h"
#include "esp_netif.h"
#include "esp_netif_br_glue.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "lwip/sockets.h"
#include "nvs_flash.h"

static const char* TAG = "bridge";

#define ANNOUNCE_PORT 7007
#define ANNOUNCE_INTERVAL_MS 5000
#define STATUS_INTERVAL_MS 60000
/* Addresses the bridge learns per port; the shared lab network has dozens of devices. Beyond
   this the bridge floods frames to unknown addresses to both ports, which still works. */
#define BRIDGE_DYNAMIC_ENTRIES 128

static esp_netif_t* s_bridge;
static uint8_t s_eth_mac[6];
static volatile bool s_link_up;
static volatile bool s_have_address;
static volatile int s_stations;

static void eth_event(void* arg, esp_event_base_t base, int32_t id, void* data)
{
    (void)arg;
    (void)base;
    esp_eth_handle_t eth = *(esp_eth_handle_t*)data;
    if (id == ETHERNET_EVENT_CONNECTED) {
        eth_speed_t speed = ETH_SPEED_10M;
        eth_duplex_t duplex = ETH_DUPLEX_HALF;
        esp_eth_ioctl(eth, ETH_CMD_G_SPEED, &speed);
        esp_eth_ioctl(eth, ETH_CMD_G_DUPLEX_MODE, &duplex);
        s_link_up = true;
        ESP_LOGI(TAG, "Ethernet: link up, %s Mbit/s, %s duplex", speed == ETH_SPEED_100M ? "100" : "10", duplex == ETH_DUPLEX_FULL ? "full" : "half");
    } else if (id == ETHERNET_EVENT_DISCONNECTED) {
        s_link_up = false;
        ESP_LOGW(TAG, "Ethernet: link down");
    }
}

static void wifi_event(void* arg, esp_event_base_t base, int32_t id, void* data)
{
    (void)arg;
    (void)base;
    if (id == WIFI_EVENT_AP_START) {
        ESP_LOGI(TAG, "WLAN: access point \"%s\" on channel %d, at most %d stations", BRIDGE_WLAN_SSID, CONFIG_BRIDGE_WLAN_CHANNEL,
            CONFIG_BRIDGE_WLAN_MAX_STATIONS);
    } else if (id == WIFI_EVENT_AP_STACONNECTED) {
        const wifi_event_ap_staconnected_t* event = (const wifi_event_ap_staconnected_t*)data;
        s_stations++;
        ESP_LOGI(TAG, "WLAN: station " MACSTR " joined (AID %d), %d now", MAC2STR(event->mac), event->aid, s_stations);
    } else if (id == WIFI_EVENT_AP_STADISCONNECTED) {
        const wifi_event_ap_stadisconnected_t* event = (const wifi_event_ap_stadisconnected_t*)data;
        if (s_stations > 0) {
            s_stations--;
        }
        ESP_LOGI(TAG, "WLAN: station " MACSTR " left (reason %d), %d now", MAC2STR(event->mac), event->reason, s_stations);
    }
}

static void ip_event(void* arg, esp_event_base_t base, int32_t id, void* data)
{
    (void)arg;
    (void)base;
    if (id == IP_EVENT_ETH_GOT_IP) {
        const ip_event_got_ip_t* event = (const ip_event_got_ip_t*)data;
        s_have_address = true;
        ESP_LOGI(TAG, "Bridge: address " IPSTR "/" IPSTR ", gateway " IPSTR " (dhcp)", IP2STR(&event->ip_info.ip), IP2STR(&event->ip_info.netmask),
            IP2STR(&event->ip_info.gw));
    } else if (id == IP_EVENT_ETH_LOST_IP) {
        s_have_address = false;
        ESP_LOGW(TAG, "Bridge: address lost");
    }
}

/* The Ethernet: EMAC of the ESP32 with the LAN8710A, as a bridge port (no address of its own). */
static esp_netif_t* start_ethernet(esp_eth_handle_t* handle)
{
    // The PHY (and its part of the board) is off until GPIO12 switches it on.
    gpio_config_t power = {
        .pin_bit_mask = 1ULL << CONFIG_BRIDGE_PHY_POWER_GPIO,
        .mode = GPIO_MODE_OUTPUT,
    };
    ESP_ERROR_CHECK(gpio_config(&power));
    ESP_ERROR_CHECK(gpio_set_level(CONFIG_BRIDGE_PHY_POWER_GPIO, 1));
    vTaskDelay(pdMS_TO_TICKS(10));

    eth_mac_config_t mac_config = ETH_MAC_DEFAULT_CONFIG();
    eth_esp32_emac_config_t emac_config = ETH_ESP32_EMAC_DEFAULT_CONFIG();
    emac_config.smi_gpio.mdc_num = CONFIG_BRIDGE_ETH_MDC_GPIO;
    emac_config.smi_gpio.mdio_num = CONFIG_BRIDGE_ETH_MDIO_GPIO;
    emac_config.clock_config.rmii.clock_mode = EMAC_CLK_OUT;
    emac_config.clock_config.rmii.clock_gpio = CONFIG_BRIDGE_ETH_CLOCK_GPIO;
    esp_eth_mac_t* mac = esp_eth_mac_new_esp32(&emac_config, &mac_config);

    eth_phy_config_t phy_config = ETH_PHY_DEFAULT_CONFIG();
    phy_config.phy_addr = ESP_ETH_PHY_ADDR_AUTO;
    phy_config.reset_gpio_num = -1; // no reset line; the power switch above
    esp_eth_phy_t* phy = esp_eth_phy_new_lan87xx(&phy_config);

    esp_eth_config_t config = ETH_DEFAULT_CONFIG(mac, phy);
    ESP_ERROR_CHECK(esp_eth_driver_install(&config, handle));
    ESP_ERROR_CHECK(esp_read_mac(s_eth_mac, ESP_MAC_ETH));
    ESP_ERROR_CHECK(esp_eth_ioctl(*handle, ETH_CMD_S_MAC_ADDR, s_eth_mac));

    esp_netif_inherent_config_t base = ESP_NETIF_INHERENT_DEFAULT_ETH();
    base.flags = 0; // a bridge port: no DHCP, no address
    base.if_key = "ETH_PORT";
    base.if_desc = "eth";
    esp_netif_config_t netif_config = { .base = &base, .stack = ESP_NETIF_NETSTACK_DEFAULT_ETH };
    esp_netif_t* netif = esp_netif_new(&netif_config);
    ESP_ERROR_CHECK(esp_netif_attach(netif, esp_eth_new_netif_glue(*handle)));
    return netif;
}

/* The access point: WPA2, the SSID and password of bridge_credentials.cmake, as a bridge port. */
static esp_netif_t* start_access_point(void)
{
    esp_err_t err = nvs_flash_init(); // the WLAN driver keeps its calibration in NVS
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    ESP_ERROR_CHECK(err);

    wifi_init_config_t init = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&init));
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    wifi_config_t config = {
        .ap = {
            .channel = CONFIG_BRIDGE_WLAN_CHANNEL,
            .authmode = WIFI_AUTH_WPA2_PSK,
            .max_connection = CONFIG_BRIDGE_WLAN_MAX_STATIONS,
            .pmf_cfg = { .required = false },
        },
    };
    _Static_assert(sizeof(BRIDGE_WLAN_SSID) - 1 <= sizeof(config.ap.ssid), "SSID too long");
    _Static_assert(sizeof(BRIDGE_WLAN_PASSWORD) - 1 < sizeof(config.ap.password), "password too long");
    memcpy(config.ap.ssid, BRIDGE_WLAN_SSID, sizeof(BRIDGE_WLAN_SSID) - 1);
    config.ap.ssid_len = sizeof(BRIDGE_WLAN_SSID) - 1;
    memcpy(config.ap.password, BRIDGE_WLAN_PASSWORD, sizeof(BRIDGE_WLAN_PASSWORD));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_AP));
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_AP, &config));

    esp_netif_inherent_config_t base = ESP_NETIF_INHERENT_DEFAULT_WIFI_AP();
    base.flags = ESP_NETIF_FLAG_AUTOUP; // a bridge port: up with the AP, no DHCP server, no address
    base.ip_info = NULL;
    esp_netif_t* netif = esp_netif_create_wifi(WIFI_IF_AP, &base);
    ESP_ERROR_CHECK(esp_wifi_set_default_wifi_ap_handlers());
    return netif;
}

/* The bridge: both ports, the MAC address of the Ethernet, a DHCP client of its own. */
static esp_netif_t* start_bridge(esp_netif_t* eth_port, esp_netif_t* ap_port)
{
    bridgeif_config_t bridge_config = {
        .max_fdb_dyn_entries = BRIDGE_DYNAMIC_ENTRIES,
        .max_fdb_sta_entries = 2,
        .max_ports = 2,
    };
    esp_netif_inherent_config_t base = ESP_NETIF_INHERENT_DEFAULT_BR();
    base.bridge_info = &bridge_config;
    memcpy(base.mac, s_eth_mac, sizeof(s_eth_mac));
    esp_netif_config_t netif_config = { .base = &base, .stack = ESP_NETIF_NETSTACK_DEFAULT_BR };
    esp_netif_t* bridge = esp_netif_new(&netif_config);
    ESP_ERROR_CHECK(esp_netif_set_hostname(bridge, CONFIG_BRIDGE_HOSTNAME));

    esp_netif_br_glue_handle_t glue = esp_netif_br_glue_new();
    ESP_ERROR_CHECK(esp_netif_br_glue_add_port(glue, eth_port));
    ESP_ERROR_CHECK(esp_netif_br_glue_add_wifi_port(glue, ap_port));
    ESP_ERROR_CHECK(esp_netif_attach(bridge, glue));
    return bridge;
}

/* One line every 5 s to UDP 7007, in the format of the boards' announcements, so that
   net_discover.py and the dashboard list the bridge. */
static void announce_task(void* arg)
{
    (void)arg;
    const int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    const int on = 1;
    if (sock < 0 || setsockopt(sock, SOL_SOCKET, SO_BROADCAST, &on, sizeof(on)) != 0) {
        ESP_LOGE(TAG, "announcement: no socket");
        vTaskDelete(NULL);
        return;
    }
    struct sockaddr_in to = { .sin_family = AF_INET, .sin_port = htons(ANNOUNCE_PORT), .sin_addr.s_addr = htonl(INADDR_BROADCAST) };
    for (;;) {
        vTaskDelay(pdMS_TO_TICKS(ANNOUNCE_INTERVAL_MS));
        esp_netif_ip_info_t ip;
        if (!s_have_address || esp_netif_get_ip_info(s_bridge, &ip) != ESP_OK) {
            continue;
        }
        char text[200];
        const int length = snprintf(text, sizeof(text),
            "edgeist board=ESP32-POE-ISO ip=" IPSTR " mac=%02x:%02x:%02x:%02x:%02x:%02x via=dhcp link=bridge wlan=%s stations=%d uptime=%" PRIu32 "\n",
            IP2STR(&ip.ip), s_eth_mac[0], s_eth_mac[1], s_eth_mac[2], s_eth_mac[3], s_eth_mac[4], s_eth_mac[5], BRIDGE_WLAN_SSID, s_stations,
            (uint32_t)(esp_timer_get_time() / 1000000));
        if (length > 0 && length < (int)sizeof(text)) {
            sendto(sock, text, (size_t)length, 0, (struct sockaddr*)&to, sizeof(to));
        }
    }
}

void app_main(void)
{
    ESP_LOGI(TAG, "Lab bridge on the Olimex ESP32-POE-ISO: Ethernet <-> WLAN \"%s\"", BRIDGE_WLAN_SSID);
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    ESP_ERROR_CHECK(esp_netif_init());

    esp_eth_handle_t eth = NULL;
    esp_netif_t* eth_port = start_ethernet(&eth);
    esp_netif_t* ap_port = start_access_point();
    s_bridge = start_bridge(eth_port, ap_port);

    ESP_ERROR_CHECK(esp_event_handler_register(ETH_EVENT, ESP_EVENT_ANY_ID, eth_event, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, wifi_event, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_ETH_GOT_IP, ip_event, NULL));
    ESP_ERROR_CHECK(esp_event_handler_register(IP_EVENT, IP_EVENT_ETH_LOST_IP, ip_event, NULL));

    // The Ethernet port passes on frames for every address (those of the WLAN stations).
    bool promiscuous = true;
    ESP_ERROR_CHECK(esp_eth_ioctl(eth, ETH_CMD_S_PROMISCUOUS, &promiscuous));
#if CONFIG_BRIDGE_ETH_10MBIT
    // Advertise 10BASE-T only (full and half duplex), so that autonegotiation with the switch
    // settles on 10 Mbit/s full duplex: far more tolerant of the unstable RMII clock (Kconfig help).
    uint32_t anar = 0;
    esp_eth_phy_reg_rw_data_t anar_access = { .reg_addr = 0x04, .reg_value_p = &anar }; // ANAR
    ESP_ERROR_CHECK(esp_eth_ioctl(eth, ETH_CMD_READ_PHY_REG, &anar_access));
    anar &= ~((1U << 7) | (1U << 8)); // no 100BASE-TX half/full duplex
    anar |= (1U << 5) | (1U << 6); // 10BASE-T half/full duplex
    ESP_ERROR_CHECK(esp_eth_ioctl(eth, ETH_CMD_WRITE_PHY_REG, &anar_access));
#endif
    ESP_ERROR_CHECK(esp_eth_start(eth));
    ESP_ERROR_CHECK(esp_wifi_start());
    // A station that vanishes without leaving (reset, new firmware) counts as gone after 60 s
    // instead of the driver's 300 s.
    ESP_ERROR_CHECK(esp_wifi_set_inactive_time(WIFI_IF_AP, 60));
#if CONFIG_BRIDGE_WLAN_TX_POWER_DBM > 0
    ESP_ERROR_CHECK(esp_wifi_set_max_tx_power(CONFIG_BRIDGE_WLAN_TX_POWER_DBM * 4)); // unit 0.25 dBm
    ESP_LOGI(TAG, "WLAN: transmit power at most %d dBm", CONFIG_BRIDGE_WLAN_TX_POWER_DBM);
#endif

#if CONFIG_BRIDGE_ANNOUNCE
    xTaskCreate(announce_task, "announce", 3072, NULL, 3, NULL);
#endif
    for (;;) {
        vTaskDelay(pdMS_TO_TICKS(STATUS_INTERVAL_MS));
        esp_netif_ip_info_t ip = { 0 };
        esp_netif_get_ip_info(s_bridge, &ip);
        ESP_LOGI(TAG, "status: Ethernet %s, address " IPSTR ", %d WLAN stations, free heap %" PRIu32 " bytes", s_link_up ? "up" : "down",
            IP2STR(&ip.ip), s_stations, esp_get_free_heap_size());
    }
}
