/* edgeist_net.h on Linux (a Linux board: the Raspberry Pi Zero W): the backend of the network layer
 * on a socket API (boards/common/network/sockets/edgeist_net_sockets.h) for the kernel's IP stack.
 *
 * The operating system owns the interfaces: the kernel's drivers bring them up, NetworkManager (or
 * another manager) associates the WLAN and gets the address. This backend only reads their state:
 *   - which interfaces: the board names them (edgeist_netif_linux.h, boards/<name>/network), the
 *     primary one first; one the kernel does not have is left out;
 *   - link: the kernel's operstate (/sys/class/net/<name>/operstate is "up" while a WLAN interface
 *     is associated and an Ethernet interface has its carrier), looked at on every pass of the
 *     service thread (edgeist_net_wlan_step());
 *   - address, netmask and how it came: the kernel's IPv4 address of the interface (netlink
 *     RTM_GETADDR), "dhcp" for an address with a lifetime (a lease), "static" for a permanent one,
 *     "link-local" for 169.254.x.x;
 *   - MAC: /sys/class/net/<name>/address; signal strength: /proc/net/wireless.
 * A static address of the build (EDGEIST_BOARD_USE_DHCP OFF, a cluster node's entry in
 * EDGEIST_BOARD_PEERS) is not applied: give the board that address in the operating system (a
 * fixed address in NetworkManager or a reservation in the DHCP server). edgeist_net_init() says so.
 *
 * The services (announcements, echo, status lines, commands) and the cluster transport posix_tcp
 * are those of the ESP32 boards (sockets/); they run in a thread of their own
 * (edgeist_net_os_posix.c). */
#include <arpa/inet.h>
#include <linux/netlink.h>
#include <linux/rtnetlink.h>
#include <net/if.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "edgeist_board.h"
#include "edgeist_net.h"
#include "edgeist_net_sockets.h"
#include "edgeist_netif_linux.h"

#define ADDRESS_REFRESH_MS 250U /* the services ask several times per pass: read the kernel's table at most this often */

typedef struct {
    uint32_t address; /* network byte order, 0: none */
    uint32_t netmask;
    int permanent;
} address_t;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static address_t g_addresses[EDGEIST_NET_MAX_INTERFACES];
static uint32_t g_refreshed_ms;
static int g_have_addresses;

static unsigned iface_index(const edgeist_net_iface_t* iface)
{
    return (unsigned)(uintptr_t)iface->handle;
}

/* --- Kernel state --------------------------------------------------------------------------------- */

/* The first line of a small sysfs or proc file, without the line end; 0, or -1. */
static int read_line(const char* path, char* text, size_t size)
{
    FILE* file = fopen(path, "re");
    if (file == NULL) {
        return -1;
    }
    const int ok = fgets(text, (int)size, file) != NULL;
    fclose(file);
    if (!ok) {
        return -1;
    }
    text[strcspn(text, "\r\n")] = '\0';
    return 0;
}

static int read_link_up(const char* name)
{
    char path[96];
    char state[32];
    snprintf(path, sizeof(path), "/sys/class/net/%s/operstate", name);
    return read_line(path, state, sizeof(state)) == 0 && strcmp(state, "up") == 0;
}

/* One RTM_NEWADDR message of the dump: the address, if it is the primary one of an interface of the
 * table that has none yet. */
static void note_address(const struct nlmsghdr* header, address_t addresses[EDGEIST_NET_MAX_INTERFACES])
{
    const struct ifaddrmsg* message = (const struct ifaddrmsg*)NLMSG_DATA(header);
    uint32_t flags = message->ifa_flags;
    uint32_t local = 0U;
    uint32_t address = 0U;
    const size_t end = header->nlmsg_len - NLMSG_LENGTH(sizeof(struct ifaddrmsg));
    const char* attributes = (const char*)message + NLMSG_ALIGN(sizeof(struct ifaddrmsg));
    size_t offset = 0U;
    while (offset + sizeof(struct rtattr) <= end) {
        const struct rtattr* attribute = (const struct rtattr*)(attributes + offset);
        if (attribute->rta_len < sizeof(struct rtattr) || attribute->rta_len > end - offset) {
            break;
        }
        const size_t payload = attribute->rta_len - sizeof(struct rtattr);
        const void* data = (const char*)attribute + RTA_ALIGN(sizeof(struct rtattr));
        if (payload >= 4U) {
            if (attribute->rta_type == IFA_LOCAL) {
                memcpy(&local, data, 4);
            } else if (attribute->rta_type == IFA_ADDRESS) {
                memcpy(&address, data, 4);
            } else if (attribute->rta_type == IFA_FLAGS) {
                memcpy(&flags, data, 4);
            }
        }
        offset += RTA_ALIGN(attribute->rta_len);
    }
    if (local == 0U) {
        local = address; /* an interface without a peer has IFA_ADDRESS only */
    }
    if ((flags & IFA_F_SECONDARY) != 0U || local == 0U) {
        return;
    }
    for (unsigned i = 0; i < edgeist_net_iface_count; ++i) {
        if (iface_index(&edgeist_net_ifaces[i]) == message->ifa_index && addresses[i].address == 0U) {
            addresses[i].address = local;
            addresses[i].netmask = message->ifa_prefixlen == 0U ? 0U : htonl(0xFFFFFFFFU << (32U - message->ifa_prefixlen));
            addresses[i].permanent = (flags & IFA_F_PERMANENT) != 0U;
        }
    }
}

/* The primary IPv4 address of every interface of the table, from one netlink dump. */
static void read_addresses(address_t addresses[EDGEIST_NET_MAX_INTERFACES])
{
    memset(addresses, 0, sizeof(address_t) * EDGEIST_NET_MAX_INTERFACES);
    const int fd = socket(AF_NETLINK, SOCK_RAW | SOCK_CLOEXEC, NETLINK_ROUTE);
    if (fd < 0) {
        return;
    }
    struct {
        struct nlmsghdr header;
        struct ifaddrmsg message;
    } request;
    memset(&request, 0, sizeof(request));
    request.header.nlmsg_len = NLMSG_LENGTH(sizeof(struct ifaddrmsg));
    request.header.nlmsg_type = RTM_GETADDR;
    request.header.nlmsg_flags = NLM_F_REQUEST | NLM_F_DUMP;
    request.header.nlmsg_seq = 1U;
    request.message.ifa_family = AF_INET;
    if (send(fd, &request, request.header.nlmsg_len, 0) < 0) {
        close(fd);
        return;
    }
    static uint32_t buffer[4096]; /* aligned for the headers; used under g_lock only */
    const struct timeval timeout = { 1, 0 };
    (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    int done = 0;
    while (!done) {
        const ssize_t received = recv(fd, buffer, sizeof(buffer), 0);
        if (received <= 0) {
            break;
        }
        const size_t total = (size_t)received;
        size_t offset = 0U;
        while (!done && offset + sizeof(struct nlmsghdr) <= total) {
            const struct nlmsghdr* header = (const struct nlmsghdr*)((const char*)buffer + offset);
            if (header->nlmsg_len < sizeof(struct nlmsghdr) || header->nlmsg_len > total - offset) {
                break;
            }
            offset += NLMSG_ALIGN(header->nlmsg_len);
            if (header->nlmsg_type == NLMSG_DONE || header->nlmsg_type == NLMSG_ERROR) {
                done = 1;
            } else if (header->nlmsg_type == RTM_NEWADDR && header->nlmsg_len >= NLMSG_LENGTH(sizeof(struct ifaddrmsg))) {
                note_address(header, addresses);
            }
        }
    }
    close(fd);
}

/* The address of interface `slot`, from a table at most ADDRESS_REFRESH_MS old. */
static address_t address_of(unsigned slot)
{
    pthread_mutex_lock(&g_lock);
    const uint32_t now = board_millis();
    if (!g_have_addresses || now - g_refreshed_ms >= ADDRESS_REFRESH_MS) {
        read_addresses(g_addresses);
        g_refreshed_ms = now;
        g_have_addresses = 1;
    }
    const address_t result = g_addresses[slot];
    pthread_mutex_unlock(&g_lock);
    return result;
}

static unsigned slot_of(const edgeist_net_iface_t* iface)
{
    for (unsigned i = 0; i < edgeist_net_iface_count; ++i) {
        if (&edgeist_net_ifaces[i] == iface) {
            return i;
        }
    }
    return EDGEIST_NET_MAX_INTERFACES;
}

/* --- Backend (edgeist_net_sockets.h) ----------------------------------------------------------------- */

uint32_t edgeist_net_backend_address(const edgeist_net_iface_t* iface, uint32_t* netmask)
{
    const unsigned slot = slot_of(iface);
    if (slot >= edgeist_net_iface_count) {
        if (netmask != NULL) {
            *netmask = 0U;
        }
        return 0U;
    }
    const address_t address = address_of(slot);
    if (netmask != NULL) {
        *netmask = address.netmask;
    }
    return address.address;
}

const char* edgeist_net_backend_via(const edgeist_net_iface_t* iface)
{
    const unsigned slot = slot_of(iface);
    if (slot >= edgeist_net_iface_count) {
        return "";
    }
    const address_t address = address_of(slot);
    if ((ntohl(address.address) & 0xFFFF0000U) == 0xA9FE0000U) {
        return "link-local";
    }
    return address.permanent ? "static" : "dhcp";
}

void edgeist_net_backend_mac(const edgeist_net_iface_t* iface, uint8_t mac[6])
{
    memset(mac, 0, 6);
    char path[96];
    char text[32];
    snprintf(path, sizeof(path), "/sys/class/net/%s/address", iface->name);
    unsigned octets[6];
    if (read_line(path, text, sizeof(text)) == 0
        && sscanf(text, "%x:%x:%x:%x:%x:%x", &octets[0], &octets[1], &octets[2], &octets[3], &octets[4], &octets[5]) == 6) {
        for (int k = 0; k < 6; ++k) {
            mac[k] = (uint8_t)octets[k];
        }
    }
}

/* --- WLAN ------------------------------------------------------------------------------------------- */

int edgeist_net_wlan_rssi(const edgeist_net_iface_t* iface)
{
    if (iface->link != EDGEIST_NET_LINK_WLAN || !iface->link_up) {
        return 0;
    }
    FILE* file = fopen("/proc/net/wireless", "re");
    if (file == NULL) {
        return 0;
    }
    char line[256];
    int rssi = 0;
    const size_t name_length = strlen(iface->name);
    while (fgets(line, sizeof(line), file) != NULL) {
        const char* text = line + strspn(line, " ");
        if (strncmp(text, iface->name, name_length) != 0 || text[name_length] != ':') {
            continue;
        }
        unsigned status = 0U;
        float quality = 0.0F;
        float level = 0.0F;
        if (sscanf(text + name_length + 1U, "%x %f %f", &status, &quality, &level) == 3) {
            rssi = (int)level;
        }
        break;
    }
    fclose(file);
    return rssi;
}

/* The link state of every interface; a change goes to the console and to the network LED. */
void edgeist_net_wlan_step(uint32_t now_ms)
{
    (void)now_ms;
    for (unsigned i = 0; i < edgeist_net_iface_count; ++i) {
        edgeist_net_iface_t* iface = &edgeist_net_ifaces[i];
        const int up = read_link_up(iface->name);
        if (up != iface->link_up) {
            iface->link_up = up;
            printf("Network: %s link %s\r\n", iface->name, up ? "up" : "down");
            if (iface->primary) {
                edgeist_net_update_led();
            }
        }
    }
}

/* --- edgeist_net.h ------------------------------------------------------------------------------------ */

int edgeist_net_init(const edgeist_net_config_t* config)
{
    if (config != NULL) {
        edgeist_net_config = *config;
    }
    const edgeist_netif_linux_t* interfaces = NULL;
    const unsigned count = board_linux_interfaces(&interfaces);
    edgeist_net_iface_count = 0U;
    for (unsigned i = 0; i < count && edgeist_net_iface_count < EDGEIST_NET_MAX_INTERFACES; ++i) {
        const unsigned index = if_nametoindex(interfaces[i].name);
        if (index == 0U) {
            printf("Network: the kernel has no interface %s\r\n", interfaces[i].name);
            continue;
        }
        edgeist_net_iface_t* iface = &edgeist_net_ifaces[edgeist_net_iface_count];
        memset(iface, 0, sizeof(*iface));
        iface->name = interfaces[i].name;
        iface->link = interfaces[i].link;
        iface->primary = edgeist_net_iface_count == 0U;
        iface->handle = (void*)(uintptr_t)index;
        iface->link_up = read_link_up(iface->name);
        printf("Network: %s (%s, link %s), address and association by the operating system\r\n", iface->name,
            edgeist_net_link_name(iface->link), iface->link_up ? "up" : "down");
        ++edgeist_net_iface_count;
    }
    if (edgeist_net_iface_count == 0U) {
        printf("Network: no interface\r\n");
        return -1;
    }
    if (config != NULL && !config->use_dhcp) {
        printf("Network: the static address %u.%u.%u.%u of this build is not applied: give %s that address in the operating system\r\n",
            config->address[0], config->address[1], config->address[2], config->address[3], edgeist_net_ifaces[0].name);
    }
    edgeist_net_update_led();
    return edgeist_net_services_start();
}
