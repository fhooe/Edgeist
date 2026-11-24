/* The network layer on a socket API: what the backends with BSD sockets share, and the seam
 * between the shared part and the part of each backend. Internal to boards/common/network: the
 * application sees edgeist_net.h.
 *
 * Three backends run their IP stack in tasks or in a kernel of its own and give the firmware the
 * socket API: ESP-IDF (espidf/, the ESP32 family) and the ESP8266 RTOS SDK (esp8266/), both lwIP
 * on FreeRTOS (espressif/), and Linux (linux/, a Linux board such as the Raspberry Pi Zero W) with
 * the kernel's stack. They share
 *
 *   sockets/edgeist_net_services.c  the services on the sockets (a service task or thread: address
 *                                   announcements, echo, status lines, commands) and the functions
 *                                   of edgeist_net.h that only read the interfaces;
 *   sockets/edgeist_net_stream.c    the stream (edgeist_net_stream_*(), a task of its own);
 *   sockets/edgeist_net_cluster.cpp the cluster transport posix_tcp on the sockets.
 *
 * A backend provides edgeist_net_init(), fills the table of its interfaces, and implements the
 * functions of the sections "Backend", "WLAN" and "Operating system" below: espressif/ (with
 * espidf/ or esp8266/) on FreeRTOS, linux/ on POSIX threads.
 */
#ifndef EDGEIST_NET_SOCKETS_H
#define EDGEIST_NET_SOCKETS_H

#include <stddef.h>
#include <stdint.h>

#include "edgeist_net.h"

#ifdef __cplusplus
extern "C" {
#endif

/* One interface of the board, in the table below. */
typedef struct {
    const char* name; /* "wlan0", "eth0" */
    edgeist_net_link_t link;
    int primary; /* 1 for interface 0, which carries the node's address */
    volatile int link_up; /* set by the backend: associated / PHY link / the kernel's operstate */
    uint32_t reported; /* the services: address last printed and announced (network byte order), 0: none */
    void* handle; /* the backend's handle of the interface in its IP stack */
} edgeist_net_iface_t;

/* The interfaces, the primary one first. Filled by the backend in edgeist_net_init(). */
extern edgeist_net_iface_t edgeist_net_ifaces[EDGEIST_NET_MAX_INTERFACES];
extern unsigned edgeist_net_iface_count;
/* The configuration edgeist_net_init() was given. */
extern edgeist_net_config_t edgeist_net_config;

/* --- Backend --------------------------------------------------------------------------------- */

/* IPv4 address (and netmask) of an interface, network byte order; 0 while it has none. */
uint32_t edgeist_net_backend_address(const edgeist_net_iface_t* iface, uint32_t* netmask);

/* How the interface got its address: "dhcp", "static" or "link-local". */
const char* edgeist_net_backend_via(const edgeist_net_iface_t* iface);

/* The MAC address of the interface (on Espressif's chips: the factory address before its driver
 * started; for an interface that is not in the table, the factory address of its kind). */
void edgeist_net_backend_mac(const edgeist_net_iface_t* iface, uint8_t mac[6]);

/* --- WLAN -------------------------------------------------------------------------------------- */

/* Signal strength of the access point in dBm while associated, 0 otherwise. */
int edgeist_net_wlan_rssi(const edgeist_net_iface_t* iface);

/* Called by the service task on every pass (about every 100 ms): on Espressif's chips an
 * association attempt when one is due, on Linux a look at the link state of the interfaces. */
void edgeist_net_wlan_step(uint32_t now_ms);

/* --- Services (sockets/edgeist_net_services.c) -------------------------------------------------- */

/* Starts the service task and the command queue; called by edgeist_net_init() after the
 * interfaces were added. 0, or -1 if the task could not be started. */
int edgeist_net_services_start(void);

/* The network LED: on while the primary interface has no link. */
void edgeist_net_update_led(void);

/* "192.168.1.2" from an address in network byte order. */
void edgeist_net_format_address(uint32_t address, char text[16]);

/* " stream=<name>:<port>" while the stream of edgeist_net_stream_open() is open, else "": the part
 * of the address announcement (sockets/edgeist_net_stream.c). */
void edgeist_net_stream_describe(char* text, size_t size);

/* --- Operating system ---------------------------------------------------------------------------- */

/* Runs entry(NULL) in a task (thread) of its own, the service task and the stream's: on FreeRTOS
 * with the stack size, priority and core of the services, on Linux a detached POSIX thread. 0, or -1. */
int edgeist_net_os_start_services(void (*entry)(void* argument));

/* A mutex; NULL if it could not be made. */
void* edgeist_net_os_mutex(void);
void edgeist_net_os_lock(void* mutex);
void edgeist_net_os_unlock(void* mutex);

/* A queue of `count` items of `item_bytes` bytes; NULL if it could not be made. Neither function
 * waits: send returns 1 if the item was queued (0: the queue is full), receive 1 if an item was
 * taken (0: the queue is empty). */
void* edgeist_net_os_queue(unsigned count, size_t item_bytes);
int edgeist_net_os_send(void* queue, const void* item);
int edgeist_net_os_receive(void* queue, void* item);

/* Gives up the processor for `ms` milliseconds; 0: for the shortest time the system offers (one
 * FreeRTOS tick, a millisecond on Linux), which edgeist_net_poll() does. */
void edgeist_net_os_sleep(unsigned ms);

#ifdef __cplusplus
}
#endif

#endif /* EDGEIST_NET_SOCKETS_H */
