/* The services of edgeist_net.h on the sockets of the backend's IP stack (edgeist_net_sockets.h):
 * the same on ESP-IDF and on the ESP8266 RTOS SDK (lwIP) and on Linux (the kernel's stack), and the
 * functions of edgeist_net.h that only read the interface table of the backend.
 *
 * A service task (a thread on Linux) does what the bare-metal variant (lwip/) does from
 * edgeist_net_poll():
 *   - it follows the addresses: a console line and a status line for every new one;
 *   - it announces every ready interface to the laptop, every ANNOUNCE_INTERVAL_MS and at once
 *     on a change, as a UDP broadcast into the interface's subnet (EDGEIST_BOARD_ANNOUNCE_PORT):
 *
 *     edgeist board=ESP32-THING-PLUS ip=192.168.178.57 mac=b8:d6:1a:00:00:0c via=dhcp link=wlan rssi=-52 echo=7 uptime=42
 *
 *     (with a stream open, edgeist_net_stream_open(), " stream=camera:7013" before the uptime);
 *
 *   - it answers on the echo port over UDP and TCP (EDGEIST_BOARD_ECHO_PORT,
 *     boards/common/tools/net_echo.py) and passes the status lines it receives
 *     (EDGEIST_BOARD_STATUS_PORT) to board_status_line();
 *   - it queues the command lines for the application (EDGEIST_BOARD_COMMAND_PORT,
 *     edgeist_net_command()); the application answers with edgeist_net_reply();
 *   - it lets the backend look after the WLAN (edgeist_net_wlan_step()): on Espressif's chips it
 *     brings a lost association back, on Linux it follows the link state the kernel reports.
 *
 * The few operating-system calls (the task, a mutex, the command queue, sleeping) go through
 * edgeist_net_os_*() of the backend. */
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <stdio.h>
#include <string.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include "edgeist_board.h"
#include "edgeist_board_config.h"
#include "edgeist_net.h"
#include "edgeist_results.h"
#include "edgeist_net_sockets.h"

#define ANNOUNCE_INTERVAL_MS 5000U
#define ECHO_REPORT_INTERVAL_MS 10000U
#define SERVICE_WAIT_MS 100
#define ECHO_TCP_CONNECTIONS 2
#define ECHO_BUFFER_BYTES 1472U
#define STATUS_MAX_BYTES 120U
#define COMMAND_QUEUE 4U
#define COMMAND_BYTES 128U
#define REPLY_MAX_BYTES 1024U

edgeist_net_iface_t edgeist_net_ifaces[EDGEIST_NET_MAX_INTERFACES];
unsigned edgeist_net_iface_count;
edgeist_net_config_t edgeist_net_config;

static int g_started;
static void* g_status_lock;
static int g_status_socket = -1;

typedef struct {
    char text[COMMAND_BYTES];
    struct sockaddr_in sender;
} command_t;

static void* g_commands; /* filled by the service task, emptied by edgeist_net_command() */
static int g_reply_socket = -1; /* used by the application task only */
static int g_datagram_socket = -1; /* edgeist_net_datagram_*(): used by the application task only */
static uint16_t g_datagram_port;
static struct sockaddr_in g_reply_to;
static int g_have_sender;
static uint32_t g_echo_datagrams;
static uint32_t g_echo_bytes;
static int g_echo_open; /* the echo port is open (announced as echo=<port>, else echo=0) */

/* --- Interfaces ---------------------------------------------------------------------------------- */

static int iface_ready(const edgeist_net_iface_t* iface)
{
    return iface->link_up && edgeist_net_backend_address(iface, NULL) != 0U;
}

void edgeist_net_format_address(uint32_t address, char text[16])
{
    const uint8_t* octets = (const uint8_t*)&address; /* network byte order: the first octet first */
    snprintf(text, 16, "%u.%u.%u.%u", octets[0], octets[1], octets[2], octets[3]);
}

void edgeist_net_update_led(void)
{
    if (edgeist_net_iface_count > 0U) {
        board_led(BOARD_LED_NETWORK, edgeist_net_ifaces[0].link_up ? 0 : 1);
    }
}

static int iface_rssi(const edgeist_net_iface_t* iface)
{
    return iface->link == EDGEIST_NET_LINK_WLAN ? edgeist_net_wlan_rssi(iface) : 0;
}

/* --- Sockets ------------------------------------------------------------------------------------------ */

static int open_udp(uint16_t port, int broadcast)
{
    const int fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) {
        return -1;
    }
    const int one = 1;
    if (broadcast) {
        (void)setsockopt(fd, SOL_SOCKET, SO_BROADCAST, &one, sizeof(one));
    }
    if (port != 0U) {
        struct sockaddr_in address;
        memset(&address, 0, sizeof(address));
        address.sin_family = AF_INET;
        address.sin_port = htons(port);
        address.sin_addr.s_addr = htonl(INADDR_ANY);
        if (bind(fd, (const struct sockaddr*)&address, sizeof(address)) != 0) {
            close(fd);
            return -1;
        }
    }
    return fd;
}

static int open_tcp_listener(uint16_t port)
{
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return -1;
    }
    const int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in address;
    memset(&address, 0, sizeof(address));
    address.sin_family = AF_INET;
    address.sin_port = htons(port);
    address.sin_addr.s_addr = htonl(INADDR_ANY);
    if (bind(fd, (const struct sockaddr*)&address, sizeof(address)) != 0 || listen(fd, ECHO_TCP_CONNECTIONS) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

/* Sends `length` bytes to the subnet broadcast address of every ready interface. */
static void broadcast(int fd, uint16_t port, const void* data, size_t length, const edgeist_net_iface_t* only)
{
    for (unsigned i = 0; i < edgeist_net_iface_count; ++i) {
        const edgeist_net_iface_t* iface = &edgeist_net_ifaces[i];
        if ((only != NULL && iface != only) || !iface_ready(iface)) {
            continue;
        }
        uint32_t netmask = 0U;
        const uint32_t address = edgeist_net_backend_address(iface, &netmask);
        struct sockaddr_in destination;
        memset(&destination, 0, sizeof(destination));
        destination.sin_family = AF_INET;
        destination.sin_port = htons(port);
        destination.sin_addr.s_addr = address | ~netmask; /* both in network byte order */
        (void)sendto(fd, data, length, 0, (const struct sockaddr*)&destination, sizeof(destination));
    }
}

/* --- Address announcements ------------------------------------------------------------------------------ */

static void announce(int fd, const edgeist_net_iface_t* iface)
{
    uint8_t mac[6];
    edgeist_net_backend_mac(iface, mac);
    char address[16];
    edgeist_net_format_address(edgeist_net_backend_address(iface, NULL), address);
    char signal[16] = "";
    if (iface->link == EDGEIST_NET_LINK_WLAN) {
        snprintf(signal, sizeof(signal), " rssi=%d", iface_rssi(iface));
    }
    char stream[32];
    edgeist_net_stream_describe(stream, sizeof(stream));
    char text[224];
    const int length = snprintf(text, sizeof(text), "edgeist board=%s ip=%s mac=%02x:%02x:%02x:%02x:%02x:%02x via=%s link=%s%s echo=%u%s uptime=%lu\n",
        board_name(), address, mac[0], mac[1], mac[2], mac[3], mac[4], mac[5], edgeist_net_backend_via(iface), edgeist_net_link_name(iface->link), signal,
        g_echo_open ? (unsigned)EDGEIST_BOARD_ECHO_PORT : 0U, stream, (unsigned long)(board_millis() / 1000U));
    if (length > 0 && (size_t)length < sizeof(text)) {
        broadcast(fd, (uint16_t)EDGEIST_BOARD_ANNOUNCE_PORT, text, (size_t)length, iface);
    }
}

/* Prints and announces every new address and repeats the announcements. */
static void address_step(int announcer, uint32_t now, uint32_t* announce_timer)
{
    int announce_now = 0;
    for (unsigned i = 0; i < edgeist_net_iface_count; ++i) {
        edgeist_net_iface_t* iface = &edgeist_net_ifaces[i];
        if (!iface_ready(iface)) {
            if (iface->primary && iface->reported != 0U) {
                board_status_address("");
            }
            iface->reported = 0U;
            continue;
        }
        const uint32_t address = edgeist_net_backend_address(iface, NULL);
        if (address == iface->reported) {
            continue;
        }
        iface->reported = address;
        char text[16];
        edgeist_net_format_address(address, text);
        const char* via = edgeist_net_backend_via(iface);
        printf("Network: address %s on %s (%s, %s)\r\n", text, iface->name, via, edgeist_net_link_name(iface->link));
        char status[64];
        snprintf(status, sizeof(status), "Adresse %s (%s, %s)", text, via, edgeist_net_link_name(iface->link));
        board_status_line(status);
        if (iface->primary) {
            board_status_address(text);
        }
        announce_now = 1;
    }
    if (announcer < 0 || EDGEIST_BOARD_ANNOUNCE_PORT == 0U) {
        return;
    }
    if (announce_now || now - *announce_timer >= ANNOUNCE_INTERVAL_MS) {
        *announce_timer = now;
        for (unsigned i = 0; i < edgeist_net_iface_count; ++i) {
            if (iface_ready(&edgeist_net_ifaces[i])) {
                announce(announcer, &edgeist_net_ifaces[i]);
            }
        }
    }
}

/* --- Echo ------------------------------------------------------------------------------------------------ */

static void echo_datagram(int fd, uint8_t* buffer)
{
    struct sockaddr_in sender;
    socklen_t sender_length = sizeof(sender);
    const ssize_t received = recvfrom(fd, buffer, ECHO_BUFFER_BYTES, MSG_DONTWAIT, (struct sockaddr*)&sender, &sender_length);
    if (received > 0 && sendto(fd, buffer, (size_t)received, 0, (const struct sockaddr*)&sender, sender_length) == received) {
        ++g_echo_datagrams;
    }
}

static void accept_client(int listener, int clients[ECHO_TCP_CONNECTIONS])
{
    const int fd = accept(listener, NULL, NULL);
    if (fd < 0) {
        return;
    }
    for (int k = 0; k < ECHO_TCP_CONNECTIONS; ++k) {
        if (clients[k] < 0) {
            /* A client that stops reading must not hold up the service task for long. */
            const struct timeval timeout = { 2, 0 };
            (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
            clients[k] = fd;
            return;
        }
    }
    close(fd); /* all places taken */
}

/* Sends back what arrived; the client of net_echo.py reads between its writes. */
static void echo_stream(int* client, uint8_t* buffer)
{
    const ssize_t received = recv(*client, buffer, ECHO_BUFFER_BYTES, MSG_DONTWAIT);
    if (received < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
        return;
    }
    size_t done = 0;
    while (received > 0 && done < (size_t)received) {
        const ssize_t sent = send(*client, buffer + done, (size_t)received - done, 0);
        if (sent <= 0) {
            break;
        }
        done += (size_t)sent;
    }
    g_echo_bytes += (uint32_t)done;
    if (received <= 0 || done < (size_t)received) {
        close(*client);
        *client = -1;
    }
}

/* --- Status lines and commands ------------------------------------------------------------------------------ */

/* 1 if `address` (network byte order) is the address of one of the board's interfaces. */
static int own_address(uint32_t address)
{
    for (unsigned i = 0; i < edgeist_net_iface_count; ++i) {
        if (address != 0U && edgeist_net_backend_address(&edgeist_net_ifaces[i], NULL) == address) {
            return 1;
        }
    }
    return 0;
}

/* A result (edgeist_results.h) goes into the table of results, which the application's task writes
 * too (edgeist_net_result()): the lock of the status lines keeps them apart. 1: `line` was one. */
static int result_line(const char* line, uint32_t sender)
{
    if (strncmp(line, EDGEIST_RESULT_PREFIX, sizeof(EDGEIST_RESULT_PREFIX) - 1U) != 0) {
        return 0;
    }
    edgeist_net_os_lock(g_status_lock);
    const int taken = edgeist_display_line(line, sender, board_millis());
    edgeist_net_os_unlock(g_status_lock);
    return taken;
}

/* One datagram may hold several lines; at most STATUS_MAX_BYTES are used. The board's own lines
 * come back where the stack delivers a broadcast to its own sockets (Linux): edgeist_net_status()
 * and edgeist_net_result() have shown them already. */
static void receive_status(int fd, uint8_t* buffer)
{
    struct sockaddr_in sender;
    socklen_t sender_length = sizeof(sender);
    const ssize_t received = recvfrom(fd, buffer, STATUS_MAX_BYTES, MSG_DONTWAIT, (struct sockaddr*)&sender, &sender_length);
    if (received <= 0 || own_address(sender.sin_addr.s_addr)) {
        return;
    }
    char* text = (char*)buffer;
    text[received] = '\0';
    char* start = text;
    for (char* c = text;; ++c) {
        if (*c == '\n' || *c == '\r' || *c == '\0') {
            const char end = *c;
            *c = '\0';
            if (c != start && !result_line(start, sender.sin_addr.s_addr)) {
                board_status_line(start);
            }
            if (end == '\0') {
                break;
            }
            start = c + 1;
        }
    }
}

/* A command line: queued for the application with its sender; dropped when 4 wait already. */
static void receive_command(int fd)
{
    command_t command;
    memset(&command, 0, sizeof(command));
    socklen_t sender_length = sizeof(command.sender);
    const ssize_t received = recvfrom(fd, command.text, sizeof(command.text) - 1U, MSG_DONTWAIT, (struct sockaddr*)&command.sender, &sender_length);
    if (received <= 0 || g_commands == NULL) {
        return;
    }
    command.text[received] = '\0';
    (void)edgeist_net_os_send(g_commands, &command);
}

/* --- Service task -------------------------------------------------------------------------------------------- */

static void watch(int fd, fd_set* set, int* highest)
{
    if (fd >= 0) {
        FD_SET(fd, set);
        if (fd > *highest) {
            *highest = fd;
        }
    }
}

static void service_task(void* argument)
{
    (void)argument;
    static uint8_t buffer[ECHO_BUFFER_BYTES + 1U]; /* static: off the task stack */
    const int echo_udp = EDGEIST_BOARD_ECHO_PORT != 0U ? open_udp((uint16_t)EDGEIST_BOARD_ECHO_PORT, 0) : -1;
    const int echo_tcp = EDGEIST_BOARD_ECHO_PORT != 0U ? open_tcp_listener((uint16_t)EDGEIST_BOARD_ECHO_PORT) : -1;
    const int status_in = EDGEIST_BOARD_STATUS_PORT != 0U ? open_udp((uint16_t)EDGEIST_BOARD_STATUS_PORT, 0) : -1;
    const int commands = EDGEIST_BOARD_COMMAND_PORT != 0U ? open_udp((uint16_t)EDGEIST_BOARD_COMMAND_PORT, 0) : -1;
    const int announcer = open_udp(0U, 1);
    g_echo_open = echo_udp >= 0 && echo_tcp >= 0;
    if (EDGEIST_BOARD_ECHO_PORT != 0U && !g_echo_open) {
        /* Linux: a port below 1024 needs CAP_NET_BIND_SERVICE (boards/raspberry-pi-zero-w/tools/pi.sh deploy gives it). */
        printf("Network: the echo port %u cannot be opened (UDP %s, TCP %s)\r\n", (unsigned)EDGEIST_BOARD_ECHO_PORT, echo_udp >= 0 ? "open" : "refused",
            echo_tcp >= 0 ? "open" : "refused");
    }
    int clients[ECHO_TCP_CONNECTIONS];
    for (int k = 0; k < ECHO_TCP_CONNECTIONS; ++k) {
        clients[k] = -1;
    }
    uint32_t announce_timer = board_millis();
    uint32_t echo_timer = board_millis();
    uint32_t echo_reported[2] = { 0U, 0U };
    for (;;) {
        fd_set readable;
        FD_ZERO(&readable);
        int highest = -1;
        watch(echo_udp, &readable, &highest);
        watch(echo_tcp, &readable, &highest);
        watch(status_in, &readable, &highest);
        watch(commands, &readable, &highest);
        for (int k = 0; k < ECHO_TCP_CONNECTIONS; ++k) {
            watch(clients[k], &readable, &highest);
        }
        int ready = 0;
        if (highest >= 0) {
            struct timeval timeout = { 0, SERVICE_WAIT_MS * 1000 };
            ready = select(highest + 1, &readable, NULL, NULL, &timeout);
        } else {
            edgeist_net_os_sleep(SERVICE_WAIT_MS);
        }
        if (ready > 0) {
            if (echo_udp >= 0 && FD_ISSET(echo_udp, &readable)) {
                echo_datagram(echo_udp, buffer);
            }
            if (status_in >= 0 && FD_ISSET(status_in, &readable)) {
                receive_status(status_in, buffer);
            }
            if (commands >= 0 && FD_ISSET(commands, &readable)) {
                receive_command(commands);
            }
            for (int k = 0; k < ECHO_TCP_CONNECTIONS; ++k) {
                if (clients[k] >= 0 && FD_ISSET(clients[k], &readable)) {
                    echo_stream(&clients[k], buffer);
                }
            }
            if (echo_tcp >= 0 && FD_ISSET(echo_tcp, &readable)) {
                accept_client(echo_tcp, clients);
            }
        }
        const uint32_t now = board_millis();
        edgeist_net_wlan_step(now);
        address_step(announcer, now, &announce_timer);
        edgeist_net_os_lock(g_status_lock);
        edgeist_display_tick(now); /* results that were not heard of leave the displays */
        edgeist_net_os_unlock(g_status_lock);
        if (now - echo_timer >= ECHO_REPORT_INTERVAL_MS) {
            echo_timer = now;
            if (g_echo_datagrams != echo_reported[0] || g_echo_bytes != echo_reported[1]) {
                echo_reported[0] = g_echo_datagrams;
                echo_reported[1] = g_echo_bytes;
                printf("Network: echoed %lu UDP datagrams, %lu TCP bytes\r\n", (unsigned long)echo_reported[0], (unsigned long)echo_reported[1]);
            }
        }
    }
}

int edgeist_net_services_start(void)
{
    g_status_lock = edgeist_net_os_mutex();
    g_commands = edgeist_net_os_queue(COMMAND_QUEUE, sizeof(command_t));
    if (edgeist_net_os_start_services(service_task) != 0) {
        printf("Network: the service task could not be started\r\n");
        return -1;
    }
    g_started = 1;
    return 0;
}

/* --- edgeist_net.h ------------------------------------------------------------------------------------------- */

void edgeist_net_poll(void)
{
    edgeist_net_os_sleep(0U);
}

int edgeist_net_ready(void)
{
    return edgeist_net_iface_count > 0U && iface_ready(&edgeist_net_ifaces[0]);
}

void edgeist_net_address(uint8_t address[4])
{
    const uint32_t value = edgeist_net_ready() ? edgeist_net_backend_address(&edgeist_net_ifaces[0], NULL) : 0U; /* network byte order */
    memcpy(address, &value, 4);
}

void edgeist_net_mac_address(uint8_t mac[6])
{
    if (edgeist_net_iface_count == 0U) {
        /* No interface: the factory address of the WLAN station. */
        const edgeist_net_iface_t station = { "wlan0", EDGEIST_NET_LINK_WLAN, 1, 0, 0U, NULL };
        edgeist_net_backend_mac(&station, mac);
        return;
    }
    edgeist_net_backend_mac(&edgeist_net_ifaces[0], mac);
}

unsigned edgeist_net_interface_count(void)
{
    return edgeist_net_iface_count;
}

int edgeist_net_interface(unsigned index, edgeist_net_interface_t* info)
{
    if (index >= edgeist_net_iface_count || info == NULL) {
        return -1;
    }
    const edgeist_net_iface_t* iface = &edgeist_net_ifaces[index];
    memset(info, 0, sizeof(*info));
    info->name = iface->name;
    info->link = iface->link;
    info->primary = iface->primary;
    info->link_up = iface->link_up;
    info->ready = iface_ready(iface);
    const uint32_t address = info->ready ? edgeist_net_backend_address(iface, NULL) : 0U;
    memcpy(info->address, &address, 4);
    edgeist_net_backend_mac(iface, info->mac);
    info->via = info->ready ? edgeist_net_backend_via(iface) : "";
    info->rssi_dbm = iface_rssi(iface);
    return 0;
}

/* A line as a broadcast to the status port; call with the lock of the status lines held. */
static void broadcast_line(const char* text)
{
    size_t length = strlen(text);
    if (length > STATUS_MAX_BYTES) {
        length = STATUS_MAX_BYTES;
    }
    if (g_status_socket < 0) {
        g_status_socket = open_udp(0U, 1);
    }
    if (g_status_socket >= 0) {
        broadcast(g_status_socket, (uint16_t)EDGEIST_BOARD_STATUS_PORT, text, length, NULL);
    }
}

void edgeist_net_status(const char* text)
{
    board_status_line(text);
    if (!g_started || EDGEIST_BOARD_STATUS_PORT == 0U || g_status_lock == NULL) {
        return;
    }
    edgeist_net_os_lock(g_status_lock);
    broadcast_line(text);
    edgeist_net_os_unlock(g_status_lock);
}

void edgeist_net_result(const char* stream, const char* label, unsigned per_cent)
{
    char line[EDGEIST_RESULT_LINE_BYTES];
    if (edgeist_result_format(line, sizeof(line), stream, label, per_cent) == 0U) {
        return;
    }
    if (!g_started || g_status_lock == NULL) {
        (void)edgeist_display_line(line, 0U, board_millis()); /* no other task yet: this board's own display */
        return;
    }
    edgeist_net_os_lock(g_status_lock);
    (void)edgeist_display_line(line, 0U, board_millis());
    if (EDGEIST_BOARD_STATUS_PORT != 0U) {
        broadcast_line(line);
    }
    edgeist_net_os_unlock(g_status_lock);
}

size_t edgeist_net_command(char* line, size_t size)
{
    if (line == NULL || size == 0U) {
        return 0U;
    }
    line[0] = '\0';
    command_t command;
    if (g_commands == NULL || !edgeist_net_os_receive(g_commands, &command)) {
        return 0U;
    }
    size_t length = strcspn(command.text, "\r\n");
    if (length >= size) {
        length = size - 1U;
    }
    memcpy(line, command.text, length);
    line[length] = '\0';
    g_reply_to = command.sender;
    g_have_sender = 1;
    return length;
}

void edgeist_net_reply(const void* data, size_t length)
{
    if (!g_have_sender || length == 0U || length > REPLY_MAX_BYTES) {
        return;
    }
    if (g_reply_socket < 0) {
        g_reply_socket = open_udp(0U, 0);
    }
    if (g_reply_socket >= 0) {
        (void)sendto(g_reply_socket, data, length, 0, (const struct sockaddr*)&g_reply_to, sizeof(g_reply_to));
    }
}

/* --- Datagrams between boards (edgeist_net.h) --------------------------------------------------------------- */

/* The socket of the application task for edgeist_net_datagram_*(): bound to `port`, or to any
 * port (0) for a board that only sends. The datagrams that wait are in its buffer of the stack. */
int edgeist_net_datagram_open(uint16_t port, void* storage, size_t storage_bytes)
{
    (void)storage;
    (void)storage_bytes;
    if (port == 0U) {
        return -1;
    }
    if (g_datagram_socket >= 0 && g_datagram_port != 0U) {
        return g_datagram_port == port ? 0 : -1;
    }
    const int fd = open_udp(port, 0);
    if (fd < 0) {
        return -1;
    }
    if (g_datagram_socket >= 0) {
        close(g_datagram_socket); /* was opened for sending only */
    }
    g_datagram_socket = fd;
    g_datagram_port = port;
    return 0;
}

size_t edgeist_net_datagram_receive(void* data, size_t size, uint8_t sender[4])
{
    if (g_datagram_socket < 0 || g_datagram_port == 0U || data == NULL || size == 0U) {
        return 0U;
    }
    struct sockaddr_in from;
    memset(&from, 0, sizeof(from));
    socklen_t from_length = sizeof(from);
    const ssize_t received = recvfrom(g_datagram_socket, data, size, MSG_DONTWAIT, (struct sockaddr*)&from, &from_length);
    if (received <= 0) {
        return 0U;
    }
    if (sender != NULL) {
        memcpy(sender, &from.sin_addr.s_addr, 4); /* network byte order: most significant byte first */
    }
    return (size_t)received;
}

int edgeist_net_datagram_send(const uint8_t address[4], uint16_t port, const void* data, size_t length)
{
    if (address == NULL || data == NULL || port == 0U || length == 0U || length > EDGEIST_NET_DATAGRAM_BYTES || !edgeist_net_ready()) {
        return -1;
    }
    if (g_datagram_socket < 0) {
        g_datagram_socket = open_udp(0U, 0);
        if (g_datagram_socket < 0) {
            return -1;
        }
    }
    struct sockaddr_in to;
    memset(&to, 0, sizeof(to));
    to.sin_family = AF_INET;
    to.sin_port = htons(port);
    memcpy(&to.sin_addr.s_addr, address, 4);
    return sendto(g_datagram_socket, data, length, 0, (const struct sockaddr*)&to, sizeof(to)) == (ssize_t)length ? 0 : -1;
}
