/* The abstract network layer of the firmware.
 *
 * The Edgeist application and the shared main() see the network only through this header and
 * its C++ half, edgeist_net_cluster.hpp (the transport between the nodes of a cluster). Which
 * medium carries the packets, Ethernet or WLAN, and which IP stack runs on it, is the business
 * of the implementation a board selects (EDGEIST_FIRMWARE_NETWORK, boards/common/network):
 *
 *   lwip/    lwIP 2.1.2 without an RTOS, polled from the main loop, on the Ethernet MAC and PHY
 *            of a bare-metal board (edgeist_netif.h). Cluster transport: lwip_tcp.
 *   espidf/  ESP-IDF: FreeRTOS, its lwIP and esp_netif, on the interfaces an ESP32 board
 *            declares (edgeist_netif_espidf.h): a WLAN station, Ethernet, or both at once.
 *   esp8266/ the ESP8266 RTOS SDK: FreeRTOS, its lwIP and tcpip_adapter, on the WLAN station of
 *            an ESP8266 board (edgeist_netif_wlan.h).
 *            Both share espressif/: the WLAN station, the services and the cluster transport
 *            posix_tcp on the socket API of their lwIP.
 *   none/    for a board without network: no interface, never ready.
 *
 * Every variant gives a board the same services: an IPv4 address (DHCP or static), the
 * announcement of that address to the laptop (UDP broadcast, read by
 * boards/common/tools/net_discover.py), an echo service and the test status lines. A board
 * has one or more interfaces; the first one is the primary interface: it carries the node's
 * address (edgeist_net_config_t), and edgeist_net_ready() and edgeist_net_address() refer to it.
 * Further interfaces ask DHCP.
 *
 * All cluster transports speak one wire protocol (doc/transports.md), so nodes on WLAN and
 * nodes on Ethernet form one cluster as long as they reach each other over IP. What that
 * takes on the laptop's networks: doc/networking.md.
 */
#ifndef EDGEIST_NET_H
#define EDGEIST_NET_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* The medium of an interface. */
typedef enum {
    EDGEIST_NET_LINK_ETHERNET = 0,
    EDGEIST_NET_LINK_WLAN = 1,
} edgeist_net_link_t;

/* At most this many interfaces per board (edgeist_net_interface()). */
#define EDGEIST_NET_MAX_INTERFACES 2U

/* The address of the primary interface. */
typedef struct {
    int use_dhcp; /* 1: DHCP (lwip: link-local 169.254.x.x until a server answers); 0: the static address below */
    uint8_t address[4];
    uint8_t netmask[4];
    uint8_t gateway[4];
} edgeist_net_config_t;

/* State of one interface, as edgeist_net_interface() reports it. */
typedef struct {
    const char* name; /* "eth0", "wlan0" */
    edgeist_net_link_t link;
    int primary; /* 1 for the interface that carries the node's address */
    int link_up; /* Ethernet: the PHY reports a link; WLAN: associated with the access point */
    int ready; /* link up and an IPv4 address */
    uint8_t address[4]; /* most significant byte first; 0.0.0.0 while not ready */
    uint8_t mac[6];
    const char* via; /* how the address came: "dhcp", "static", "link-local"; "" while not ready */
    int rssi_dbm; /* WLAN: signal strength of the access point in dBm while associated; 0 otherwise */
} edgeist_net_interface_t;

/* Starts the network interfaces of the board; does not wait for a link. Returns 0, or -1 if
 * this build has no network or the board no usable interface. */
int edgeist_net_init(const edgeist_net_config_t* config);

/* Call it whenever the application waits. lwip: one pass of the network stack (received
 * frames, timers, link state, DHCP), also the poll hook of the lwip_tcp transport. espidf: the
 * stack runs in its own tasks; this only yields the CPU for one tick so that a wait loop does
 * not starve other tasks. */
void edgeist_net_poll(void);

/* 1 once the primary interface has its link and an address. */
int edgeist_net_ready(void);

/* The current IPv4 address of the primary interface, most significant byte first; 0.0.0.0
 * while not ready. */
void edgeist_net_address(uint8_t address[4]);

/* The MAC address of the primary interface. The bare-metal boards have no factory address and
 * use a locally administered unicast address 02:ED:xx:xx:xx:xx whose last four bytes are a hash
 * of the device UID, so boards on one network do not collide; an ESP32 uses its factory address. */
void edgeist_net_mac_address(uint8_t mac[6]);

/* Number of interfaces this board runs (0 before edgeist_net_init() and without network). */
unsigned edgeist_net_interface_count(void);

/* Fills `info` for interface `index` (0: the primary one). Returns 0, or -1 if there is no
 * such interface. */
int edgeist_net_interface(unsigned index, edgeist_net_interface_t* info);

/* One line of status (UTF-8, at most 120 bytes are sent): what a test or an application is
 * doing. It goes to this board's own board_status_line() and, on every interface that is ready,
 * as a UDP broadcast to EDGEIST_BOARD_STATUS_PORT. Every board listens there and passes what it
 * receives to board_status_line(): the ESP32 boards and the boards with a display print the
 * lines on their console, the other boards ignore them. The displays do not show them (unless a
 * board is built with EDGEIST_BOARD_DISPLAY=status): a display is for edgeist_net_result().
 * boards/common/tools/net_status.py sends such lines from the laptop, and the dashboards list
 * them. */
void edgeist_net_status(const char* text);

/* What a model recognised: the class `label` with a probability of `per_cent` (0 to 100), as the
 * result of `stream` ("" when the board has one stream; else the name of the stream, such as the
 * sensor node the samples come from). It goes to this board's own display and, as a UDP
 * broadcast to EDGEIST_BOARD_STATUS_PORT, to the displays of the network (the MCBSTM32F200, the
 * Heltec WiFi Kit 8): they show the newest result of every stream and nothing else
 * (edgeist_results.h has the line and the rows). Call it when the class of a stream changes and
 * again every EDGEIST_RESULT_REPEAT_MS: a display forgets a result it did not hear of for
 * EDGEIST_RESULT_TIMEOUT_MS, and a broadcast may get lost. */
void edgeist_net_result(const char* stream, const char* label, unsigned per_cent);

/* Commands for the application: one line of text per UDP datagram to EDGEIST_BOARD_COMMAND_PORT
 * (7012; 0 turns it off), sent to this board (boards/common/tools/sensor_teach.py, or any script).
 * Copies the oldest line that waits into `line` (NUL-terminated, line end removed, cut at
 * size - 1) and returns its length; 0 if none waits. Up to 4 lines wait; more are dropped. The
 * sender of the line returned is kept for edgeist_net_reply(). */
size_t edgeist_net_command(char* line, size_t size);

/* Sends `length` bytes (at most 1024) as one UDP datagram to the sender of the last command that
 * edgeist_net_command() returned, to its address and port. Nothing before the first command. */
void edgeist_net_reply(const void* data, size_t length);

/* Datagrams between boards, for data that one board sends to another one as it comes: the sensor
 * application of a board that only collects samples sends each of them to the board that
 * processes them (boards/common/app/sensor_streams.hpp says what is in such a datagram). One
 * UDP port per board; a datagram holds up to EDGEIST_NET_DATAGRAM_BYTES. Call these functions
 * from one task, the application's.
 *
 * edgeist_net_datagram_open() listens on UDP `port`. The lwIP variant without an RTOS keeps the
 * datagrams that wait in `storage` (each takes EDGEIST_NET_DATAGRAM_SLOT_BYTES; at least one
 * slot): what arrives while all slots are taken is dropped. The variants with sockets keep them
 * in the socket buffer of their IP stack and do not use `storage` (NULL and 0 will do). Returns
 * 0 (also if this port is open already), or -1: port 0, no network in this build, another port
 * open already, too little storage, or the port could not be opened.
 *
 * edgeist_net_datagram_receive() copies the oldest datagram that waits into `data` (cut at
 * `size`) and returns its length, 0 if none waits; `sender` (may be NULL) gets its IPv4 address.
 *
 * edgeist_net_datagram_send() sends `length` bytes (at most EDGEIST_NET_DATAGRAM_BYTES) as one
 * datagram to `port` of the board at `address`; it needs no open port. Returns 0, or -1 if the
 * network is not ready or the datagram could not be handed to the stack. Nothing tells the
 * sender whether it arrived. */
#define EDGEIST_NET_DATAGRAM_BYTES 160U /* a sample of 16 channels with their scales takes 152 */
#define EDGEIST_NET_DATAGRAM_SLOT_BYTES (EDGEIST_NET_DATAGRAM_BYTES + 8U)
int edgeist_net_datagram_open(uint16_t port, void* storage, size_t storage_bytes);
size_t edgeist_net_datagram_receive(void* data, size_t size, uint8_t sender[4]);
int edgeist_net_datagram_send(const uint8_t address[4], uint16_t port, const void* data, size_t length);

/* A stream: one TCP port whose clients all get the messages the application hands over, for data
 * that programs on the network follow as it comes (the camera application sends every classified
 * frame; boards/common/tools/camera_stream.py receives them). Up to EDGEIST_NET_STREAM_CLIENTS
 * clients at once; a further one finds its connection closed at once. A client gets the newest
 * message when it connects and then every new one; a client still busy with an older message gets
 * the newest next and skips those in between, so a slow client holds up neither the other clients
 * nor the application. The network layer sends the bytes as they are: the application puts its own
 * header in front of its data (the camera application: one line of JSON that gives the length). The
 * address announcement names an open stream (stream=<name>:<port>). There is a stream on the
 * network layers with sockets (ESP-IDF, the ESP8266 RTOS SDK, Linux); bare-metal lwIP and builds
 * without network have none. Call these functions from one task, the application's. */
#define EDGEIST_NET_STREAM_CLIENTS 4U

/* Opens the stream on TCP `port` (EDGEIST_BOARD_STREAM_PORT) under `name` (letters, digits, '-'
 * and '_', at most 15; the announcement shows it). Returns 0 (also if this stream is open already),
 * or -1: port 0, no stream on this network layer, another port open already, or the port could not
 * be opened. */
int edgeist_net_stream_open(const char* name, uint16_t port);

/* The number of clients connected now (0 without a stream). */
unsigned edgeist_net_stream_clients(void);

/* Copies `head` and then `body` into one message, the newest, for every client; does not wait for
 * the network. Returns the number of clients connected (0 also without a stream or without the
 * memory for the copy, which drops the message). */
unsigned edgeist_net_stream_send(const void* head, size_t head_length, const void* body, size_t body_length);

/* "ethernet" or "wlan", as in the announcement (link=...). */
static inline const char* edgeist_net_link_name(edgeist_net_link_t link)
{
    return link == EDGEIST_NET_LINK_WLAN ? "wlan" : "ethernet";
}

#ifdef __cplusplus
}
#endif

#endif /* EDGEIST_NET_H */
