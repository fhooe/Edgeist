/* PSOC Edge E84 AI Kit: the WLAN as lwIP network interface (edgeist_netif.h), on Infineon's WLAN
 * driver (WHD 5.3.1) and FreeRTOS. Written by hand.
 *
 * board_netif_init() starts the WLAN task. That task switches the radio on (network/wlan_hal.c),
 * starts the WHD (firmware, CLM blob and NVRAM of the Murata 2FY module from drivers/), joins the
 * WLAN of edgeist_wlan_config.h (boards/common/wlan_credentials.cmake) and keeps the association:
 * when the link is lost it joins again. The rest of the network layer stays the one of the
 * Ethernet boards (boards/common/network/lwip, lwIP without an operating system) and runs in the
 * main task:
 *   - received frames: the WHD thread puts them into a queue, board_netif_input() hands them to
 *     lwIP;
 *   - sent frames: copied into one pbuf with room in front for the WHD's headers
 *     (PBUF_LINK_ENCAPSULATION_HLEN), handed to the WHD;
 *   - the link: up while the radio is associated (board_netif_link_check()).
 * The WHD allocates its buffers as lwIP pbufs from its own thread; lwIP's pools are protected for
 * that (SYS_LIGHTWEIGHT_PROT, sys_arch_protect() below) and its heap is newlib's malloc. */
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "FreeRTOS.h"
#include "board_hal.h"
#include "cyabs_rtos.h"
#include "edgeist_board.h"
#include "edgeist_netif.h"
#include "edgeist_wlan_config.h"
#include "edgeist_wlan_pmk.h"
#include "lwip/etharp.h"
#include "lwip/pbuf.h"
#include "lwip/sys.h"
#include "netif/ethernet.h"
#include "queue.h"
#include "semphr.h"
#include "task.h"
#include "whd.h"
#include "whd_network_types.h"
#include "whd_resource_api.h"
#include "whd_wifi_api.h"
#include "wlan_hal.h"

#ifndef EDGEIST_WLAN_COUNTRY
#define EDGEIST_WLAN_COUNTRY WHD_COUNTRY_GERMANY /* EDGEIST_BOARD_WLAN_COUNTRY of the board's CMakeLists.txt */
#endif

#define RX_QUEUE_LENGTH 32U
#define WLAN_TASK_WORDS 2048U
#define WLAN_TASK_PRIORITY (tskIDLE_PRIORITY + 3U) /* above the main task (2), below the WHD thread */
#define WHD_THREAD_BYTES (8U * 1024U)
#define RADIO_START_TIMEOUT_MS 20000U
/* A join: the radio's scan of all channels (about 3.5 s) and the association with the key exchange
   (the firmware gives it up to 5 s). The WHD's default of 13 s also allows for the radio computing
   the key from the passphrase, which it need not (edgeist_wlan_pmk.h). */
#define JOIN_TIMEOUT_MS 7000U
/* After a failed join the next one comes at once, further ones every 5 s. The first join after a
   reset usually fails: the router still holds the board's previous association, protected by
   management frame protection (802.11w), so it ignores the board's authentication until it has
   found out that the old association is gone; the second join then succeeds. */
#define JOIN_FIRST_RETRY_MS 500U
#define JOIN_RETRY_MS 5000U
#define LINK_WATCH_MS 1000U

/* Not in the WHD's public headers. */
extern whd_result_t whd_wifi_set_mac_address(whd_interface_t ifp, whd_mac_t mac);

static whd_driver_t g_whd;
static whd_interface_t g_ifp;
static cyhal_sdio_t g_sdio;
static QueueHandle_t g_rx;
static SemaphoreHandle_t g_radio_started;
static volatile int g_radio_up;
static volatile int g_joined;
static uint8_t g_mac[6];
static uint8_t g_whd_stack[WHD_THREAD_BYTES] __attribute__((aligned(8)));
/* Frame counters (shown by the WLAN task while the link is up). */
static volatile uint32_t g_tx_ok;
static volatile uint32_t g_tx_failed;
static volatile uint32_t g_rx_queued;
static volatile uint32_t g_rx_dropped;
static volatile uint32_t g_rx_rejected;

/* Console lines from the WLAN task: formatted here and written in one go, without stdio (which
   belongs to the main task). */
static void wlan_log(const char* format, ...) __attribute__((format(printf, 1, 2)));
static void wlan_log(const char* format, ...)
{
    char line[160];
    va_list arguments;
    va_start(arguments, format);
    const int length = vsnprintf(line, sizeof(line), format, arguments);
    va_end(arguments);
    if (length > 0) {
        board_console_write(line, (size_t)(length < (int)sizeof(line) ? length : (int)sizeof(line) - 1));
    }
}

/* --- lwIP's protection of its pools (SYS_LIGHTWEIGHT_PROT) --------------------------------------- */
sys_prot_t sys_arch_protect(void)
{
    taskENTER_CRITICAL();
    return 0;
}

void sys_arch_unprotect(sys_prot_t level)
{
    (void)level;
    taskEXIT_CRITICAL();
}

/* --- The WHD's buffers: lwIP pbufs ----------------------------------------------------------------- */
static whd_result_t buffer_get(whd_buffer_t* buffer, whd_buffer_dir_t direction, uint16_t size, uint32_t timeout_ms)
{
    (void)direction;
    for (uint32_t waited = 0;; ++waited) {
        struct pbuf* p = pbuf_alloc(PBUF_RAW, size, PBUF_RAM);
        if (p != NULL) {
            *buffer = p;
            return WHD_SUCCESS;
        }
        if (waited >= timeout_ms) {
            return WHD_BUFFER_UNAVAILABLE_PERMANENT;
        }
        vTaskDelay(1U);
    }
}

static void buffer_release(whd_buffer_t buffer, whd_buffer_dir_t direction)
{
    (void)direction;
    (void)pbuf_free((struct pbuf*)buffer);
}

static uint8_t* buffer_data(whd_buffer_t buffer)
{
    return (uint8_t*)((struct pbuf*)buffer)->payload;
}

static uint16_t buffer_size(whd_buffer_t buffer)
{
    return ((struct pbuf*)buffer)->len;
}

static whd_result_t buffer_set_size(whd_buffer_t buffer, uint16_t size)
{
    struct pbuf* p = (struct pbuf*)buffer;
    p->len = size; /* the WHD only shrinks what it got */
    p->tot_len = size;
    return WHD_SUCCESS;
}

static whd_result_t buffer_front(whd_buffer_t* buffer, int32_t amount)
{
    /* Positive: remove at the front; negative: add (the room the buffer was allocated with). */
    return pbuf_header((struct pbuf*)*buffer, (s16_t)(-amount)) == 0 ? WHD_SUCCESS : WHD_BUFFER_POINTER_MOVE_ERROR;
}

static whd_buffer_funcs_t g_buffer_ops = {
    .whd_host_buffer_get = buffer_get,
    .whd_buffer_release = buffer_release,
    .whd_buffer_get_current_piece_data_pointer = buffer_data,
    .whd_buffer_get_current_piece_size = buffer_size,
    .whd_buffer_set_size = buffer_set_size,
    .whd_buffer_add_remove_at_front = buffer_front,
};

/* --- Received frames: from the WHD thread into the queue ------------------------------------------ */
static void received(whd_interface_t ifp, whd_buffer_t buffer)
{
    (void)ifp;
    struct pbuf* p = (struct pbuf*)buffer;
    if (g_rx == NULL || xQueueSend(g_rx, &p, 0U) != pdTRUE) {
        g_rx_dropped = g_rx_dropped + 1U;
        (void)pbuf_free(p); /* the main task is busy: drop it, as a full Ethernet ring would */
    } else {
        g_rx_queued = g_rx_queued + 1U;
    }
}

static whd_netif_funcs_t g_netif_ops = { .whd_network_process_ethernet_data = received };

/* --- The WHD's resources: firmware, CLM blob, NVRAM (drivers/wifi-host-driver/.../whd_resources.c) -- */
extern whd_result_t host_platform_resource_size(whd_driver_t, whd_resource_type_t, uint32_t*);
extern whd_result_t host_get_resource_block(whd_driver_t, whd_resource_type_t, uint32_t, const uint8_t**, uint32_t*);
extern whd_result_t host_get_resource_no_of_blocks(whd_driver_t, whd_resource_type_t, uint32_t*);
extern whd_result_t host_get_resource_block_size(whd_driver_t, whd_resource_type_t, uint32_t*);
extern whd_result_t host_resource_read(whd_driver_t, whd_resource_type_t, uint32_t, uint32_t, uint32_t*, void*);

static whd_resource_source_t g_resource_ops = {
    .whd_resource_size = host_platform_resource_size,
    .whd_get_resource_block = host_get_resource_block,
    .whd_get_resource_no_of_blocks = host_get_resource_no_of_blocks,
    .whd_get_resource_block_size = host_get_resource_block_size,
    .whd_resource_read = host_resource_read,
};

/* --- The WLAN task --------------------------------------------------------------------------------- */
static int radio_start(void)
{
    uint32_t rca = 0;
    const int sdio = wlan_hal_start(&rca);
    if (sdio != 0) {
        wlan_log("WLAN: the radio does not answer on the SDIO bus (step %d)\r\n", sdio);
        return -1;
    }
    whd_init_config_t init = {
        .thread_stack_start = g_whd_stack,
        .thread_stack_size = sizeof(g_whd_stack),
        .thread_priority = (uint32_t)CY_RTOS_PRIORITY_HIGH,
        .country = EDGEIST_WLAN_COUNTRY,
    };
    whd_result_t result = whd_init(&g_whd, &init, &g_resource_ops, &g_buffer_ops, &g_netif_ops);
    if (result != WHD_SUCCESS) {
        wlan_log("WLAN: whd_init failed (%lu)\r\n", (unsigned long)result);
        return -1;
    }
    whd_sdio_config_t sdio_config = {
        .sdio_1bit_mode = WHD_FALSE,
        .high_speed_sdio_clock = WHD_FALSE,
        .oob_config = {
            .host_oob_pin = WLAN_HAL_HOST_WAKE,
            .drive_mode = CYHAL_GPIO_DRIVE_NONE,
            .init_drive_state = WHD_TRUE,
            .dev_gpio_sel = 0U,
            .is_falling_edge = WHD_FALSE,
            .intr_priority = WLAN_HAL_IRQ_PRIORITY,
        },
    };
    result = whd_bus_sdio_attach(g_whd, &sdio_config, &g_sdio);
    if (result != WHD_SUCCESS) {
        wlan_log("WLAN: whd_bus_sdio_attach failed (%lu)\r\n", (unsigned long)result);
        return -1;
    }
    const uint32_t start = board_millis();
    result = whd_wifi_on(g_whd, &g_ifp);
    if (result != WHD_SUCCESS) {
        wlan_log("WLAN: whd_wifi_on failed (%lu): firmware, CLM, NVRAM or country (EDGEIST_BOARD_WLAN_COUNTRY) not accepted\r\n",
            (unsigned long)result);
        wlan_hal_report();
        (void)whd_print_stats(g_whd, WHD_FALSE);
        return -1;
    }
    /* (The WHD itself prints the MAC address, the firmware and the CLM version.) */
    wlan_log("WLAN: CYW55513 started in %lu ms\r\n", (unsigned long)(board_millis() - start));
    /* No power saving: the radio stays awake, for short round trips (Edgeist runs on mains power). */
    if (whd_wifi_disable_powersave(g_ifp) != WHD_SUCCESS) {
        wlan_log("WLAN: power saving could not be switched off\r\n");
    }
    (void)whd_set_wifi_join_timeout(g_ifp, JOIN_TIMEOUT_MS);

    /* The module's address; the placeholder of the NVRAM file means it has none of its own: then the
       one the network layer derived from the chip's ID. */
    whd_mac_t mac = { { 0 } };
    static const uint8_t placeholder[6] = { 0x00, 0x90, 0x4C, 0x2E, 0xC0, 0x01 };
    if (whd_wifi_get_mac_address(g_ifp, &mac) == WHD_SUCCESS && memcmp(mac.octet, placeholder, 6) != 0) {
        memcpy(g_mac, mac.octet, 6);
    } else {
        memcpy(mac.octet, g_mac, 6);
        if (whd_wifi_set_mac_address(g_ifp, mac) != WHD_SUCCESS) {
            wlan_log("WLAN: the MAC address could not be set\r\n");
        }
    }
    return 0;
}

static whd_result_t join(unsigned failures)
{
    whd_ssid_t ssid = { 0 };
    const size_t length = strlen(EDGEIST_WLAN_SSID);
    ssid.length = (uint8_t)(length < sizeof(ssid.value) ? length : sizeof(ssid.value));
    memcpy(ssid.value, EDGEIST_WLAN_SSID, ssid.length);
    /* With a passphrase: its key (the PMK, edgeist_wlan_pmk.h), computed at build time, so the radio
       need not compute it on the first join. The radio takes it as a passphrase of 64 hex digits (the
       way of Broadcom's and Infineon's WLAN firmware). */
    const char* key = EDGEIST_WLAN_PMK;
    const whd_security_t security = key[0] == '\0' ? WHD_SECURITY_OPEN : WHD_SECURITY_WPA2_AES_PSK;
    const uint32_t start = board_millis();
    const whd_result_t result = whd_wifi_join(g_ifp, &ssid, security, (const uint8_t*)key, (uint8_t)strlen(key));
    const uint32_t took = board_millis() - start;
    if (result == WHD_SUCCESS) {
        g_joined = 1;
        uint32_t channel = 0;
        (void)whd_wifi_get_channel(g_ifp, &channel);
        wlan_log("WLAN: joined \"%s\" in %lu ms, channel %lu\r\n", EDGEIST_WLAN_SSID, (unsigned long)took, (unsigned long)channel);
    } else if (result == WHD_NETWORK_NOT_FOUND) {
        wlan_log("WLAN: \"%s\" not found (scan of %lu ms), again in %u s\r\n", EDGEIST_WLAN_SSID, (unsigned long)took, JOIN_RETRY_MS / 1000U);
    } else if (failures == 0U) {
        wlan_log("WLAN: joining \"%s\" failed (%lu, %lu ms), again at once (after a reset the router may still hold the old association)\r\n",
            EDGEIST_WLAN_SSID, (unsigned long)result, (unsigned long)took);
    } else {
        wlan_log("WLAN: joining \"%s\" failed (%lu, %lu ms), again in %u s\r\n", EDGEIST_WLAN_SSID, (unsigned long)result,
            (unsigned long)took, JOIN_RETRY_MS / 1000U);
    }
    return result;
}

static void wlan_task(void* argument)
{
    (void)argument;
    g_radio_up = radio_start() == 0;
    (void)xSemaphoreGive(g_radio_started);
    if (!g_radio_up || EDGEIST_WLAN_SSID[0] == '\0') {
        if (g_radio_up) {
            wlan_log("WLAN: no WLAN configured (boards/common/wlan_credentials.cmake)\r\n");
        }
        vTaskDelete(NULL);
        return;
    }
    unsigned failures = 0U; /* failed joins in a row */
    for (;;) {
        if (!g_joined) {
            const whd_result_t result = join(failures);
            if (result != WHD_SUCCESS) {
                const int at_once = failures == 0U && result != WHD_NETWORK_NOT_FOUND;
                failures = failures + 1U;
                vTaskDelay(pdMS_TO_TICKS(at_once ? JOIN_FIRST_RETRY_MS : JOIN_RETRY_MS));
            } else {
                failures = 0U;
            }
        } else {
            vTaskDelay(pdMS_TO_TICKS(LINK_WATCH_MS));
            if (whd_wifi_is_ready_to_transceive(g_ifp) != WHD_SUCCESS) {
                g_joined = 0;
                wlan_log("WLAN: the link to \"%s\" is lost (frames sent %lu, failed %lu, received %lu, dropped %lu, rejected %lu)\r\n",
                    EDGEIST_WLAN_SSID, (unsigned long)g_tx_ok, (unsigned long)g_tx_failed, (unsigned long)g_rx_queued,
                    (unsigned long)g_rx_dropped, (unsigned long)g_rx_rejected);
                (void)whd_wifi_leave(g_ifp);
            }
        }
    }
}

/* --- edgeist_netif.h ------------------------------------------------------------------------------- */
static err_t link_output(struct netif* netif, struct pbuf* p)
{
    (void)netif;
    if (!g_joined) {
        return ERR_IF;
    }
    /* One contiguous pbuf with room for the WHD's headers in front (PBUF_RAW_TX). */
    struct pbuf* frame = pbuf_alloc(PBUF_RAW_TX, p->tot_len, PBUF_RAM);
    if (frame == NULL) {
        return ERR_MEM;
    }
    if (pbuf_copy(frame, p) != ERR_OK) {
        (void)pbuf_free(frame);
        return ERR_BUF;
    }
    /* The WHD releases the frame when it is sent (buffer_release()). */
    const whd_result_t result = whd_network_send_ethernet_data(g_ifp, frame);
    if (result != WHD_SUCCESS) {
        g_tx_failed = g_tx_failed + 1U;
        return ERR_IF;
    }
    g_tx_ok = g_tx_ok + 1U;
    return ERR_OK;
}

err_t board_netif_init(struct netif* netif)
{
    memcpy(g_mac, netif->state, 6); /* the address the network layer derived (edgeist_net_mac_address()) */
    g_rx = xQueueCreate(RX_QUEUE_LENGTH, sizeof(struct pbuf*));
    g_radio_started = xSemaphoreCreateBinary();
    if (g_rx == NULL || g_radio_started == NULL
        || xTaskCreate(wlan_task, "wlan", WLAN_TASK_WORDS, NULL, WLAN_TASK_PRIORITY, NULL) != pdPASS) {
        return ERR_MEM;
    }
    /* Wait for the radio: its address goes into the interface. Joining goes on in the background. */
    (void)xSemaphoreTake(g_radio_started, pdMS_TO_TICKS(RADIO_START_TIMEOUT_MS));

    netif->name[0] = 'w';
    netif->name[1] = 'l';
    netif->hwaddr_len = 6;
    memcpy(netif->hwaddr, g_mac, 6);
    netif->mtu = 1500;
    netif->flags = NETIF_FLAG_BROADCAST | NETIF_FLAG_ETHARP | NETIF_FLAG_ETHERNET | NETIF_FLAG_IGMP;
    netif->output = etharp_output;
    netif->linkoutput = link_output;
    return ERR_OK;
}

void board_netif_input(struct netif* netif)
{
    struct pbuf* p = NULL;
    while (g_rx != NULL && xQueueReceive(g_rx, &p, 0U) == pdTRUE) {
        if (netif->input(p, netif) != ERR_OK) {
            g_rx_rejected = g_rx_rejected + 1U;
            (void)pbuf_free(p);
        }
    }
}

const char* board_netif_link(void)
{
    return "wlan";
}

int board_netif_rssi(void)
{
    int32_t rssi = 0;
    if (!g_joined || whd_wifi_get_rssi(g_ifp, &rssi) != WHD_SUCCESS) {
        return 0;
    }
    return (int)rssi;
}

void board_netif_link_check(struct netif* netif)
{
    if (g_joined && !netif_is_link_up(netif)) {
        netif_set_link_up(netif);
    } else if (!g_joined && netif_is_link_up(netif)) {
        netif_set_link_down(netif);
    }
}
