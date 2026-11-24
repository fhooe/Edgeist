/* Sipeed M0S Dock: the console as a USB serial port (CDC ACM) on the USB-C connector. Written by hand
 * with CherryUSB 1.6.1 and the BL616's USB driver (LHAL bflb_usb_v2.c), after the console of Bouffalo
 * SDK 2.3.39 (bsp/common/usb_app/usb_console.c).
 *
 * The M0S Dock has no USB-UART chip: the chip itself is the USB device. Writers append to a ring buffer
 * and never wait; a task sends it to the host in packets of up to 512 bytes while a host has the port
 * open (DTR set), starting 100 ms after it opened the port (its terminal settings come after the
 * opening). Until then the buffer keeps what was written (what does not fit is dropped and counted), so
 * a console opened after a restart still sees the start-up messages: 16 KiB in the OCRAM, 64 KiB in
 * the WRAM when the firmware has no WLAN (whose buffers take the WRAM otherwise), enough for the whole
 * log of a train_compare run (about 37 KiB with the MobileNet case).
 *
 * The host controls the board through the line coding, as Arduino boards do ("1200 baud touch"):
 * closing the port at 1200 baud restarts the chip into the boot ROM's download mode (tools/flash.py
 * uses it, so that flashing needs no BOOT key), closing it at 2400 baud restarts it normally
 * (tools/console.py --reset). Only the closing counts: Linux keeps the last speed of a port number
 * and opens the port with it again, also when the board comes back under that number later, before
 * the program sets its own speed.
 *
 * USB IDs: 0x1209/0x0001, the test pair of pid.codes for devices that never leave the lab; product
 * "Edgeist M0S Dock", serial number the chip's MAC address (so /dev/serial/by-id/ names the board). */
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "FreeRTOS.h"
#include "board_hal.h"
#include "semphr.h"
#include "task.h"
#include "usbd_core.h" /* first: usb_util.h, which the CDC header needs */
#include "usbd_cdc_acm.h"

#define BUS 0U
#define IN_EP 0x83U
#define OUT_EP 0x04U
#define INT_EP 0x85U
#define HS_MPS 512U
#define FS_MPS 64U
#define CONFIG_SIZE (9U + CDC_ACM_DESCRIPTOR_LEN)
#ifdef BOARD_WLAN
#define RING_BYTES (16U * 1024U)
#define RING_SECTION
#else
#define RING_BYTES (64U * 1024U)
#define RING_SECTION __attribute__((section(".wifi_ram.usb_console"))) /* the WRAM, zeroed by start.S */
#endif
#define TASK_STACK_WORDS 512U
#define TASK_PRIORITY (configMAX_PRIORITIES - 4U)
#define USB_VID 0x1209U
#define USB_PID 0x0001U
#define BAUD_ROM_DOWNLOAD 1200U
#define BAUD_RESTART 2400U
#define OPEN_DELAY_MS 100U

/* --- Descriptors ------------------------------------------------------------------------------------ */
static const uint8_t g_device_descriptor[] = { USB_DEVICE_DESCRIPTOR_INIT(USB_2_0, USB_DEVICE_CLASS_MISC, 0x02, 0x01, USB_VID, USB_PID, 0x0100, 0x01) };
static const uint8_t g_hs_config[] = {
    USB_CONFIG_DESCRIPTOR_INIT(CONFIG_SIZE, 0x02, 0x01, USB_CONFIG_BUS_POWERED, 100),
    CDC_ACM_DESCRIPTOR_INIT(0x00, INT_EP, OUT_EP, IN_EP, HS_MPS, 0x02),
};
static const uint8_t g_fs_config[] = {
    USB_CONFIG_DESCRIPTOR_INIT(CONFIG_SIZE, 0x02, 0x01, USB_CONFIG_BUS_POWERED, 100),
    CDC_ACM_DESCRIPTOR_INIT(0x00, INT_EP, OUT_EP, IN_EP, FS_MPS, 0x02),
};
static const uint8_t g_other_hs_config[] = {
    USB_OTHER_SPEED_CONFIG_DESCRIPTOR_INIT(CONFIG_SIZE, 0x02, 0x01, USB_CONFIG_BUS_POWERED, 100),
    CDC_ACM_DESCRIPTOR_INIT(0x00, INT_EP, OUT_EP, IN_EP, HS_MPS, 0x02),
};
static const uint8_t g_other_fs_config[] = {
    USB_OTHER_SPEED_CONFIG_DESCRIPTOR_INIT(CONFIG_SIZE, 0x02, 0x01, USB_CONFIG_BUS_POWERED, 100),
    CDC_ACM_DESCRIPTOR_INIT(0x00, INT_EP, OUT_EP, IN_EP, FS_MPS, 0x02),
};
static const uint8_t g_qualifier[] = { USB_DEVICE_QUALIFIER_DESCRIPTOR_INIT(USB_2_0, USB_DEVICE_CLASS_MISC, 0x02, 0x01, 0x01) };
static char g_serial[13];
static const char* g_strings[] = { (const char[]) { 0x09, 0x04 }, "Edgeist", "Edgeist M0S Dock", g_serial };

static const uint8_t* device_descriptor(uint8_t speed)
{
    (void)speed;
    return g_device_descriptor;
}
static const uint8_t* config_descriptor(uint8_t speed)
{
    return speed == USB_SPEED_HIGH ? g_hs_config : g_fs_config;
}
static const uint8_t* qualifier_descriptor(uint8_t speed)
{
    (void)speed;
    return g_qualifier;
}
static const uint8_t* other_speed_descriptor(uint8_t speed)
{
    return speed == USB_SPEED_HIGH ? g_other_fs_config : g_other_hs_config;
}
static const char* string_descriptor(uint8_t speed, uint8_t index)
{
    (void)speed;
    return index < sizeof(g_strings) / sizeof(g_strings[0]) ? g_strings[index] : NULL;
}
static const struct usb_descriptor g_descriptor = {
    .device_descriptor_callback = device_descriptor,
    .config_descriptor_callback = config_descriptor,
    .device_quality_descriptor_callback = qualifier_descriptor,
    .other_speed_descriptor_callback = other_speed_descriptor,
    .string_descriptor_callback = string_descriptor,
};

/* --- State --------------------------------------------------------------------------------------------- */
static char g_ring[RING_BYTES] RING_SECTION;
static volatile uint32_t g_head; /* written by the writers (under g_lock) */
static volatile uint32_t g_tail; /* advanced by the task */
static volatile uint32_t g_dropped;
static SemaphoreHandle_t g_lock;
static StaticSemaphore_t g_lock_buffer;
static SemaphoreHandle_t g_wake;
static StaticSemaphore_t g_wake_buffer;
static volatile bool g_configured;
static volatile bool g_open;
static volatile TickType_t g_open_tick; /* when the host set DTR */
static volatile bool g_in_flight;
static volatile uint32_t g_rate; /* the speed the host set last */
static volatile int g_restart; /* 0: none; else the board_restart_t the host asked for */
static USB_NOCACHE_RAM_SECTION __attribute__((aligned(32))) uint8_t g_packet[HS_MPS];
static USB_NOCACHE_RAM_SECTION __attribute__((aligned(32))) uint8_t g_rx[HS_MPS];
static struct usbd_interface g_intf0;
static struct usbd_interface g_intf1;
static StackType_t g_task_stack[TASK_STACK_WORDS];
static StaticTask_t g_task;

static void wake_from_isr(void)
{
    BaseType_t higher = pdFALSE;
    if (g_wake != NULL) {
        (void)xSemaphoreGiveFromISR(g_wake, &higher);
    }
    portYIELD_FROM_ISR(higher);
}

/* --- CherryUSB callbacks (interrupt context) ---------------------------------------------------------- */
static void in_done(uint8_t busid, uint8_t ep, uint32_t nbytes)
{
    (void)ep;
    if (nbytes != 0U && nbytes % HS_MPS == 0U) {
        (void)usbd_ep_start_write(busid, IN_EP, NULL, 0U); /* zero-length packet ends the transfer */
        return;
    }
    g_in_flight = false;
    wake_from_isr();
}

static void out_done(uint8_t busid, uint8_t ep, uint32_t nbytes)
{
    (void)ep;
    (void)nbytes; /* the firmware reads no console input: drop it, take the next packet */
    (void)usbd_ep_start_read(busid, OUT_EP, g_rx, sizeof(g_rx));
}

static struct usbd_endpoint g_in_endpoint = { .ep_addr = IN_EP, .ep_cb = in_done };
static struct usbd_endpoint g_out_endpoint = { .ep_addr = OUT_EP, .ep_cb = out_done };

static void usb_event(uint8_t busid, uint8_t event)
{
    switch (event) {
    case USBD_EVENT_CONFIGURED:
        g_configured = true;
        g_in_flight = false;
        (void)usbd_ep_start_read(busid, OUT_EP, g_rx, sizeof(g_rx));
        wake_from_isr();
        break;
    case USBD_EVENT_RESET:
    case USBD_EVENT_DISCONNECTED:
        g_configured = false;
        g_open = false;
        g_in_flight = false;
        break;
    default:
        break;
    }
}

void usbd_cdc_acm_set_dtr(uint8_t busid, uint8_t intf, bool dtr)
{
    (void)busid;
    (void)intf;
    if (dtr && !g_open) {
        g_open_tick = xTaskGetTickCountFromISR();
    }
    if (!dtr && g_open) { /* the host closed the port: a request if at one of the two speeds */
        if (g_rate == BAUD_ROM_DOWNLOAD) {
            g_restart = BOARD_RESTART_ROM_DOWNLOAD;
        } else if (g_rate == BAUD_RESTART) {
            g_restart = BOARD_RESTART_REQUEST;
        }
    }
    g_open = dtr;
    wake_from_isr();
}

void usbd_cdc_acm_set_line_coding(uint8_t busid, uint8_t intf, struct cdc_line_coding* line_coding)
{
    (void)busid;
    (void)intf;
    g_rate = line_coding->dwDTERate;
}

void usbd_cdc_acm_get_line_coding(uint8_t busid, uint8_t intf, struct cdc_line_coding* line_coding)
{
    (void)busid;
    (void)intf;
    line_coding->dwDTERate = 115200U;
    line_coding->bDataBits = 8U;
    line_coding->bParityType = 0U;
    line_coding->bCharFormat = 0U;
}

/* --- The task that sends ---------------------------------------------------------------------------- */
static void console_task(void* argument)
{
    (void)argument;
    for (;;) {
        (void)xSemaphoreTake(g_wake, pdMS_TO_TICKS(20));
        if (g_restart != 0) {
            vTaskDelay(pdMS_TO_TICKS(50)); /* let the host finish its control transfer */
            board_reset((board_restart_t)g_restart);
        }
        if (!g_configured || !g_open || g_in_flight) {
            continue;
        }
        /* The host's terminal settings (raw mode) follow the opening of the port: what arrives before
           them is taken as text (CR becomes LF). The first 100 ms after DTR the buffer only fills. */
        if (xTaskGetTickCount() - g_open_tick < pdMS_TO_TICKS(OPEN_DELAY_MS)) {
            continue;
        }
        const uint32_t head = g_head;
        const uint32_t tail = g_tail;
        if (head == tail) {
            continue;
        }
        uint32_t size = head - tail;
        if (size > sizeof(g_packet)) {
            size = sizeof(g_packet);
        }
        for (uint32_t i = 0; i < size; ++i) {
            g_packet[i] = (uint8_t)g_ring[(tail + i) % RING_BYTES];
        }
        g_in_flight = true;
        if (usbd_ep_start_write(BUS, IN_EP, g_packet, size) != 0) {
            g_in_flight = false;
            continue;
        }
        g_tail = tail + size;
    }
}

/* --- board_hal.h ------------------------------------------------------------------------------------- */
int board_usb_console_start(void)
{
    uint8_t mac[6] = { 0 };
    (void)board_mac_address(mac);
    (void)snprintf(g_serial, sizeof(g_serial), "%02X%02X%02X%02X%02X%02X", mac[0], mac[1], mac[2], mac[3], mac[4], mac[5]);
    g_lock = xSemaphoreCreateMutexStatic(&g_lock_buffer);
    g_wake = xSemaphoreCreateBinaryStatic(&g_wake_buffer);
    if (g_lock == NULL || g_wake == NULL) {
        return -1;
    }
    usbd_desc_register(BUS, &g_descriptor);
    usbd_add_interface(BUS, usbd_cdc_acm_init_intf(BUS, &g_intf0));
    usbd_add_interface(BUS, usbd_cdc_acm_init_intf(BUS, &g_intf1));
    usbd_add_endpoint(BUS, &g_in_endpoint);
    usbd_add_endpoint(BUS, &g_out_endpoint);
    if (xTaskCreateStatic(console_task, "usb_console", TASK_STACK_WORDS, NULL, TASK_PRIORITY, g_task_stack, &g_task) == NULL) {
        return -1;
    }
    return usbd_initialize(BUS, 0U, usb_event) == 0 ? 0 : -1;
}

void board_usb_console_write(const char* data, size_t size)
{
    const bool locked = xTaskGetSchedulerState() == taskSCHEDULER_RUNNING && (__builtin_expect(g_lock != NULL, 1));
    if (locked) {
        (void)xSemaphoreTake(g_lock, portMAX_DELAY);
    }
    const uint32_t head = g_head;
    const uint32_t free_bytes = RING_BYTES - (head - g_tail);
    const uint32_t take = size < free_bytes ? (uint32_t)size : free_bytes;
    for (uint32_t i = 0; i < take; ++i) {
        g_ring[(head + i) % RING_BYTES] = data[i];
    }
    g_head = head + take;
    g_dropped += (uint32_t)size - take;
    if (locked) {
        (void)xSemaphoreGive(g_lock);
        (void)xSemaphoreGive(g_wake);
    }
}

int board_usb_console_open(void)
{
    return g_configured && g_open;
}
