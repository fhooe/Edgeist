/* edgeist_net.h on Bouffalo Lab's WLAN (the BL616/BL618 family with Bouffalo SDK 2.3's WLAN 6 stack):
 * the backend of the network layer on the sockets (boards/common/network/sockets/edgeist_net_sockets.h)
 * for a board such as the Sipeed M0S Dock.
 *
 * The chip has one network interface: its WLAN radio as a station ("wlan0"), the primary interface, if
 * the board allows it (edgeist_netif_wlan.h) and the build names a network (EDGEIST_WLAN_SSID and
 * EDGEIST_WLAN_PASSWORD of the generated edgeist_wlan_config.h, boards/common/cmake/EdgeistFirmware.cmake
 * edgeist_wlan_config()). Bouffalo's stack runs in FreeRTOS tasks of its own: lwIP 2.1.2 with its
 * socket API, the MAC software and the WLAN manager (fhost, wifi_mgmr). The services on the sockets
 * (sockets/edgeist_net_services.c: announcements, echo, status lines, commands), the stream and the
 * cluster transport posix_tcp are those of the ESP32 and Linux boards.
 *
 * Start-up: the steps of the SDK's own start-up records, which this firmware does not run (it has no
 * SYSINIT task; components/wireless/wifi6/macsw_os_adapter/src/platform_bouffalo_sdk.c: wifi_events,
 * wifi_start), in their order, from the task that calls edgeist_net_init(): the driver's event loop
 * (async_event, run in FreeRTOS's timer task), the RF calibration with the board's parameters
 * (platform_chip_rf_init(): the BL616's memory split between WLAN and Bluetooth, then rfparam), the MAC
 * software's task, lwIP's thread, 300 ms for the MAC software's own start, fhost and the WLAN manager;
 * the last two report through an event when they are ready. The board has powered the WLAN blocks and
 * given their interrupt to the MAC software in board_init().
 *
 * The station then joins. After a loss (or a failed join) the WLAN manager joins again by itself, with
 * its back-off; when it has stayed silent for JOIN_WATCHDOG_MS without an association, the service
 * task asks it again. The driver's events arrive in the timer task with the scheduler suspended: the
 * handler here only queues them, the service task (edgeist_net_wlan_step()) prints, switches the link
 * and asks for joins. Power save is left off after joining (an answer would wait up to a beacon
 * interval otherwise, see espressif/edgeist_net_wlan.c). */
#include <netinet/in.h> /* first: lwIP's socket API and errno, as posix/ sets them up */
#include <stdio.h>
#include <string.h>

#include "FreeRTOS.h"
#include "async_event.h"
#include "edgeist_board.h"
#include "edgeist_net.h"
#include "edgeist_net_sockets.h"
#include "edgeist_netif_wlan.h"
#include "edgeist_wlan_config.h"
#include "lwip/tcpip.h"
#include "task.h"
#include "timers.h"
#include "wifi_mgmr_ext.h"

#define FHOST_INIT_DELAY_MS 300U /* the SDK's WIFI6_FHOST_INIT_DELAY_MS */
#define START_TIMEOUT_MS 5000U /* for each of fhost and the WLAN manager to report */
#define JOIN_WATCHDOG_MS 30000U
#define EVENT_QUEUE_LENGTH 8U

/* The driver's start-up (the SDK's start-up records call them): the chip's RF set-up
 * (macsw_os_adapter), the MAC software's task (libmacsw), fhost and the WLAN manager (libfhost). */
extern int platform_chip_rf_init(void);
extern void _wifi_task_create(void);
extern int _fhost_init(void);
extern int _wifi_mgmr_task_start(void);

typedef struct {
    uint16_t code; /* CODE_WIFI_ON_... */
    uint32_t value; /* the reason of a CODE_WIFI_ON_DISCONNECT */
} wlan_event_t;

static int g_started;
static edgeist_net_iface_t* g_wlan; /* NULL: no WLAN */
static void* g_events; /* wlan_event_t, from the driver's event loop to the service task */
static volatile int g_firmware_ready; /* CODE_WIFI_ON_INIT_DONE_SYS: fhost runs */
static volatile int g_manager_ready; /* CODE_WIFI_ON_MGMR_DONE_SYS: the WLAN manager runs */
static uint32_t g_join_activity_ms; /* the last join asked for, or the last word of the manager on one */
static uint32_t g_failures; /* failed joins since the last association */
static int g_static; /* the address is static (a cluster node), not by DHCP */

/* --- Interfaces (edgeist_net_sockets.h) ----------------------------------------------------------- */

uint32_t edgeist_net_backend_address(const edgeist_net_iface_t* iface, uint32_t* netmask)
{
    uint32_t address = 0U;
    uint32_t mask = 0U;
    uint32_t gateway = 0U;
    uint32_t dns = 0U;
    if (iface != g_wlan || g_wlan == NULL || !iface->link_up || wifi_sta_ip4_addr_get(&address, &mask, &gateway, &dns) != 0) {
        return 0U;
    }
    if (netmask != NULL) {
        *netmask = mask;
    }
    return address; /* network byte order, as lwIP keeps it */
}

const char* edgeist_net_backend_via(const edgeist_net_iface_t* iface)
{
    (void)iface;
    return g_static ? "static" : "dhcp";
}

/* The station's address: the factory MAC address of the eFuses, as the WLAN driver uses it. */
void edgeist_net_backend_mac(const edgeist_net_iface_t* iface, uint8_t mac[6])
{
    (void)iface;
    static uint8_t station[6];
    static int known;
    if (!known && g_manager_ready) {
        known = wifi_mgmr_sta_mac_get(station) == 0;
    }
    memcpy(mac, station, 6);
}

/* --- The driver's events --------------------------------------------------------------------------- */

/* Runs the driver's event loop in FreeRTOS's timer task with the scheduler suspended, so that no
 * handler blocks: platform_bouffalo_sdk.c's async_event_loop_wake(), which replaces this one with the
 * driver's first event, does the same. */
static void run_event_loop(void* unused, uint32_t unused_value)
{
    (void)unused;
    (void)unused_value;
    vTaskSuspendAll();
    async_event_loop();
    (void)xTaskResumeAll();
}

static void wake_event_loop(void)
{
    const TickType_t wait = xTimerGetTimerDaemonTaskHandle() == xTaskGetCurrentTaskHandle() ? 0U : portMAX_DELAY;
    (void)xTimerPendFunctionCall(run_event_loop, NULL, 0U, wait);
}

/* In the timer task, the scheduler suspended: notes and queues, nothing that waits. */
static void driver_event(async_input_event_t event, void* argument)
{
    (void)argument;
    if (event == NULL) {
        return; /* the filter is being removed */
    }
    switch (event->code) {
    case CODE_WIFI_ON_INIT_DONE_SYS:
        g_firmware_ready = 1;
        break;
    case CODE_WIFI_ON_MGMR_DONE_SYS:
        g_manager_ready = 1;
        break;
    case CODE_WIFI_ON_CONNECTING:
    case CODE_WIFI_ON_CONNECTED:
    case CODE_WIFI_ON_DISCONNECT:
    case CODE_WIFI_ON_GOT_IP_TIMEOUT:
        if (g_events != NULL) {
            const wlan_event_t queued = { event->code, (uint32_t)event->value };
            (void)edgeist_net_os_send(g_events, &queued); /* a full queue drops it: the watchdog joins */
        }
        break;
    default:
        break;
    }
}

/* --- WLAN station ---------------------------------------------------------------------------------- */

static void join(uint32_t now_ms)
{
    g_join_activity_ms = now_ms;
    /* PMF capable (WPA2/WPA3 networks), any access point of the name, on any channel. */
    if (wifi_sta_connect(EDGEIST_WLAN_SSID, EDGEIST_WLAN_PASSWORD, NULL, NULL, 1U, 0U, 0U, g_static ? 0U : 1U) != 0) {
        printf("Network: the WLAN manager did not take the join of \"%s\"\r\n", EDGEIST_WLAN_SSID);
    }
}

static void set_static_address(void)
{
    const edgeist_net_config_t* config = &edgeist_net_config;
#define OCTETS(a) ((uint32_t)(a)[0] | ((uint32_t)(a)[1] << 8) | ((uint32_t)(a)[2] << 16) | ((uint32_t)(a)[3] << 24))
    if (wifi_mgmr_sta_ip_set(OCTETS(config->address), OCTETS(config->netmask), OCTETS(config->gateway), OCTETS(config->gateway)) != 0) {
        printf("Network: the static address could not be set on wlan0\r\n");
    }
#undef OCTETS
}

static void handle_event(const wlan_event_t* event, uint32_t now_ms)
{
    switch (event->code) {
    case CODE_WIFI_ON_CONNECTING:
        g_join_activity_ms = now_ms;
        break;
    case CODE_WIFI_ON_CONNECTED: {
        uint8_t channel = 0U;
        (void)wifi_mgmr_sta_channel_get(&channel);
        (void)wifi_mgmr_sta_ps_exit();
        if (g_static) {
            set_static_address();
        }
        g_wlan->link_up = 1;
        g_failures = 0U;
        printf("Network: WLAN joined \"%s\", channel %u\r\n", EDGEIST_WLAN_SSID, (unsigned)channel);
        edgeist_net_update_led();
        break;
    }
    case CODE_WIFI_ON_DISCONNECT:
        g_join_activity_ms = now_ms;
        if (g_wlan->link_up) {
            g_wlan->link_up = 0;
            edgeist_net_update_led();
            printf("Network: WLAN connection lost (reason %lu), joining again\r\n", (unsigned long)event->value);
        } else if (g_failures % 10U == 0U) {
            printf("Network: WLAN \"%s\" not joined (reason %lu: network not found, or a wrong password), trying again\r\n", EDGEIST_WLAN_SSID,
                (unsigned long)event->value);
        }
        ++g_failures;
        break;
    case CODE_WIFI_ON_GOT_IP_TIMEOUT:
        printf("Network: no DHCP answer on wlan0 yet\r\n");
        break;
    default:
        break;
    }
}

/* Waits for a start-up event of the driver; 0 when it came. */
static int wait_until(volatile int* ready, uint32_t timeout_ms)
{
    const uint32_t start = board_millis();
    while (!*ready) {
        if (board_millis() - start >= timeout_ms) {
            return -1;
        }
        vTaskDelay(1);
    }
    return 0;
}

static int wlan_start(void)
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
    g_events = edgeist_net_os_queue(EVENT_QUEUE_LENGTH, sizeof(wlan_event_t));
    async_event_init(wake_event_loop);
    if (g_events == NULL || async_register_event_filter(EV_WIFI, driver_event, NULL) != 0) {
        printf("Network: no memory for the WLAN driver's events\r\n");
        return 0;
    }
    if (platform_chip_rf_init() != 0) {
        printf("Network: the radio could not be calibrated (RF parameters)\r\n");
        return 0;
    }
    _wifi_task_create();
    _tcpip_init(NULL, NULL);
    vTaskDelay(pdMS_TO_TICKS(FHOST_INIT_DELAY_MS));
    if (_fhost_init() != 0 || wait_until(&g_firmware_ready, START_TIMEOUT_MS) != 0) {
        printf("Network: the WLAN driver did not start\r\n");
        return 0;
    }
    if (_wifi_mgmr_task_start() != 0 || wait_until(&g_manager_ready, START_TIMEOUT_MS) != 0) {
        printf("Network: the WLAN manager did not start\r\n");
        return 0;
    }

    edgeist_net_iface_t* iface = &edgeist_net_ifaces[edgeist_net_iface_count];
    iface->name = "wlan0";
    iface->link = EDGEIST_NET_LINK_WLAN;
    iface->primary = 1;
    iface->handle = NULL;
    g_static = !edgeist_net_config.use_dhcp;
    g_wlan = iface;
    ++edgeist_net_iface_count;

    const int max_dbm = board_wlan_max_tx_power_dbm();
    if (max_dbm > 0) {
        printf("Network: a transmit power limit of %d dBm is not supported on this chip; the RF parameters set it\r\n", max_dbm);
    }
    (void)wifi_mgmr_sta_autoconnect_enable(); /* the manager joins again after a loss */
    printf("Network: WLAN started, joining \"%s\"\r\n", EDGEIST_WLAN_SSID);
    join(board_millis());
    return 1;
}

int edgeist_net_wlan_rssi(const edgeist_net_iface_t* iface)
{
    int rssi = 0;
    if (iface != g_wlan || g_wlan == NULL || !iface->link_up || wifi_mgmr_sta_rssi_get(&rssi) != 0) {
        return 0;
    }
    return rssi;
}

void edgeist_net_wlan_step(uint32_t now_ms)
{
    if (g_wlan == NULL) {
        return;
    }
    wlan_event_t event;
    while (edgeist_net_os_receive(g_events, &event)) {
        handle_event(&event, now_ms);
    }
    if (!g_wlan->link_up && now_ms - g_join_activity_ms >= JOIN_WATCHDOG_MS) {
        join(now_ms);
    }
}

/* --- edgeist_net.h --------------------------------------------------------------------------------- */

int edgeist_net_init(const edgeist_net_config_t* config)
{
    if (g_started) {
        return 0;
    }
    edgeist_net_config = *config;
    board_led(BOARD_LED_NETWORK, 1); /* until the station has joined */
    (void)wlan_start();
    if (edgeist_net_iface_count == 0U) {
        printf("Network: this board has no network interface to start\r\n");
        return -1;
    }
    (void)edgeist_net_services_start();
    g_started = 1;
    return 0;
}
