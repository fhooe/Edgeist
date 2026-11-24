/* Network interfaces of a Linux board (the network layer boards/common/network/linux): hardware
 * abstraction, no Edgeist code.
 *
 * On Linux the operating system owns the interfaces: the kernel's drivers, and NetworkManager (or
 * another manager) for the association with the WLAN and the address. The firmware only reads
 * their state. A Linux board implements this header in boards/<name>/network/network.c and names
 * the interfaces the network layer reports (edgeist_net_interface()), the primary one first. */
#ifndef EDGEIST_NETIF_LINUX_H
#define EDGEIST_NETIF_LINUX_H

#include "edgeist_net.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    const char* name; /* the kernel's name of the interface: "wlan0", "eth0", "usb0" */
    edgeist_net_link_t link;
} edgeist_netif_linux_t;

/* The board's interfaces, the primary one first: sets *interfaces to a table that lives as long as
 * the program and returns its length (at most EDGEIST_NET_MAX_INTERFACES are used). An interface
 * the kernel does not have is left out. */
unsigned board_linux_interfaces(const edgeist_netif_linux_t** interfaces);

#ifdef __cplusplus
}
#endif

#endif /* EDGEIST_NETIF_LINUX_H */
