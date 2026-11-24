/* Network interfaces of the Raspberry Pi Zero W (edgeist_netif_linux.h): its WLAN (CYW43438,
 * 2.4 GHz), wlan0, which NetworkManager keeps associated with the network of the SD card's set-up
 * (README.md) and which gets its address by DHCP. The board has no Ethernet; a USB gadget Ethernet
 * (usb0, dtoverlay=dwc2 and the g_ether module) would be the second interface. */
#include "edgeist_netif_linux.h"

static const edgeist_netif_linux_t g_interfaces[] = {
    { "wlan0", EDGEIST_NET_LINK_WLAN },
    { "usb0", EDGEIST_NET_LINK_ETHERNET },
};

unsigned board_linux_interfaces(const edgeist_netif_linux_t** interfaces)
{
    *interfaces = g_interfaces;
    return (unsigned)(sizeof(g_interfaces) / sizeof(g_interfaces[0]));
}
