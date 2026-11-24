/* Network interfaces of the SparkFun Thing Plus ESP32 WROOM (edgeist_netif_espidf.h): the
 * WLAN radio of the ESP32 as a station, which is the primary interface.
 *
 * The board has no Ethernet. An ESP32 board with Ethernet installs its MAC and PHY in
 * board_ethernet_install(), for the internal EMAC with an RMII PHY for example:
 *
 *     eth_mac_config_t mac_config = ETH_MAC_DEFAULT_CONFIG();
 *     eth_esp32_emac_config_t emac_config = ETH_ESP32_EMAC_DEFAULT_CONFIG();   // MDC, MDIO, clock pins
 *     eth_phy_config_t phy_config = ETH_PHY_DEFAULT_CONFIG();                 // PHY address, reset pin
 *     esp_eth_config_t config = ETH_DEFAULT_CONFIG(esp_eth_mac_new_esp32(&emac_config, &mac_config),
 *                                                  esp_eth_phy_new_generic(&phy_config));
 *     esp_eth_handle_t handle = NULL;
 *     return esp_eth_driver_install(&config, &handle) == ESP_OK ? handle : NULL;
 *
 * and both interfaces then run at once (doc/networking.md). On this board the RMII pins are
 * taken: GPIO 21 and 22 are the I2C bus of the Qwiic connector and the fuel gauge, GPIO 0 is
 * the BOOT button. */
#include <stddef.h>

#include "edgeist_netif_espidf.h"

int board_wlan_present(void)
{
    return 1;
}

esp_eth_handle_t board_ethernet_install(void)
{
    return NULL;
}

edgeist_net_link_t board_net_primary(void)
{
    return EDGEIST_NET_LINK_WLAN;
}

/* The 3.3 V regulator of the board (700 mA) carries the radio at full power. */
int board_wlan_max_tx_power_dbm(void)
{
    return 0;
}
