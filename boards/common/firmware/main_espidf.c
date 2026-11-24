/* app_main() of every board firmware on Espressif's SDKs (ESP-IDF for the ESP32 family, the
 * ESP8266 RTOS SDK for the ESP8266), the counterpart of main.c. The board-specific part is
 * board_init() (boards/<name>/board) and the board's network interfaces (boards/<name>/network);
 * everything after that is shared.
 *
 * The SDK has already set up the clocks, the flash cache, the heap and the console when
 * app_main() runs. The Edgeist application gets a task of its own; on a chip with two cores it
 * runs on the second (APP_CPU), while the WLAN driver, the network stack and the service task of
 * the network layer run on the first: a long training loop then neither starves the network nor
 * trips the task watchdog of the first core (sdkconfig.defaults of the board turns the check of
 * the second core off). The kernels of the runtime use the first core as well, through a helper
 * task below the network's priorities that works while the network waits. */
#include <stdio.h>

#include "edgeist_app.h"
#include "edgeist_board.h"
#include "edgeist_board_config.h"
#include "edgeist_net.h"
#include "esp_heap_caps.h"
#include "esp_system.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"
#if CONFIG_IDF_TARGET_ESP8266
#include "esp_heap_port.h" /* heap_caps_get_dram_free_size() */
#endif

/* The cores of the kernels (EDGEIST_BOARD_KERNEL_CORES): on a chip with two, 2 shares the loops of
 * the runtime's kernels with a helper task on the other core (platform/esp32/second_core.hpp). */
#ifndef EDGEIST_KERNEL_CORES
#define EDGEIST_KERNEL_CORES 2
#endif
#if !CONFIG_IDF_TARGET_ESP8266 && defined(CONFIG_FREERTOS_NUMBER_OF_CORES) && CONFIG_FREERTOS_NUMBER_OF_CORES > 1
#define EDGEIST_TWO_CORES 1
#include "edgeist/platform/esp32/kernel_cores.h"
#else
#define EDGEIST_TWO_CORES 0
#endif

/* The stack of the application task: the board's choice (APP_STACK_BYTES of
 * edgeist_espidf_firmware()), 32 KiB unless it has little RAM. */
#ifndef EDGEIST_APP_TASK_STACK_BYTES
#define EDGEIST_APP_TASK_STACK_BYTES (32U * 1024U)
#endif
#define APP_TASK_PRIORITY 4U
#if CONFIG_FREERTOS_UNICORE || CONFIG_IDF_TARGET_ESP8266
#define APP_TASK_CORE 0
#else
#define APP_TASK_CORE 1
#endif

static void app_task(void* argument)
{
    (void)argument;
    /* What the SDK, the WLAN driver and the tasks left of the heap: the runtime takes the few
       allocations of its set-up from it. */
#if CONFIG_IDF_TARGET_ESP8266
    /* The ESP8266's heap has two regions: the free part of the instruction RAM (32-bit access only)
       and the data RAM, from which the network stack takes its packet buffers. */
    printf("Heap: %lu bytes free when the application starts, %lu of them in data RAM\r\n", (unsigned long)esp_get_free_heap_size(),
        (unsigned long)heap_caps_get_dram_free_size());
#else
    printf("Heap: %lu bytes free when the application starts\r\n", (unsigned long)esp_get_free_heap_size());
#endif
#if EDGEIST_TWO_CORES
    /* Before the runtime is used: the helper runs on the other core, the first, between the
       network's tasks. */
#if EDGEIST_KERNEL_CORES > 1
    printf("Kernels: on %d cores\r\n", edgeist_esp32_start_kernel_helper());
#else
    printf("Kernels: on 1 core (EDGEIST_BOARD_KERNEL_CORES=1)\r\n");
#endif
#endif
    /* Model check, checkpoints, inference, retraining and, in a cluster build, the distributed
       session. Returns when it has nothing left to do. */
    edgeist_app_run();
    /* What the WLAN driver, the network stack and the application left of the heap, and how much
       of its stack the application needed. */
#if CONFIG_IDF_TARGET_ESP8266
    printf("Heap: %lu bytes free, at least %lu free since start\r\n", (unsigned long)esp_get_free_heap_size(),
        (unsigned long)esp_get_minimum_free_heap_size());
#else
    printf("Heap: %lu bytes free, at least %lu free since start, largest block %lu bytes\r\n", (unsigned long)esp_get_free_heap_size(),
        (unsigned long)esp_get_minimum_free_heap_size(), (unsigned long)heap_caps_get_largest_free_block(MALLOC_CAP_8BIT));
#endif
    const unsigned long stack_bytes = (unsigned long)EDGEIST_APP_TASK_STACK_BYTES;
    printf("Stack of the application: %lu of %lu bytes used at most\r\n", stack_bytes - (unsigned long)uxTaskGetStackHighWaterMark(NULL), stack_bytes);
    /* The network keeps running in its own tasks; this one only waits. */
    for (;;) {
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}

/* Why the chip started: a brownout or a watchdog would otherwise go unnoticed, since the chip
 * simply starts again. */
static const char* reset_reason(esp_reset_reason_t reason)
{
    switch (reason) {
    case ESP_RST_POWERON:
        return "power-on";
    case ESP_RST_EXT:
    case ESP_RST_SW:
        return "reset (pin or software)";
#if !CONFIG_IDF_TARGET_ESP8266
    case ESP_RST_USB:
    case ESP_RST_JTAG:
        return "reset over USB";
    case ESP_RST_PWR_GLITCH:
        return "BROWNOUT: the supply voltage dropped";
#endif
    case ESP_RST_PANIC:
        return "panic (crash)";
    case ESP_RST_INT_WDT:
    case ESP_RST_TASK_WDT:
    case ESP_RST_WDT:
        return "watchdog";
    case ESP_RST_BROWNOUT:
        return "BROWNOUT: the supply voltage dropped";
    case ESP_RST_DEEPSLEEP:
        return "deep sleep";
    default:
        return "other";
    }
}

void app_main(void)
{
    board_init();
    printf("Board: %s, started after %s\r\n", board_name(), reset_reason(esp_reset_reason()));

    const edgeist_net_config_t network = {
        EDGEIST_BOARD_USE_DHCP,
        { IP_ADDR0, IP_ADDR1, IP_ADDR2, IP_ADDR3 },
        { NETMASK_ADDR0, NETMASK_ADDR1, NETMASK_ADDR2, NETMASK_ADDR3 },
        { GW_ADDR0, GW_ADDR1, GW_ADDR2, GW_ADDR3 },
    };
    (void)edgeist_net_init(&network);

    if (xTaskCreatePinnedToCore(app_task, "edgeist_app", EDGEIST_APP_TASK_STACK_BYTES, NULL, APP_TASK_PRIORITY, NULL, APP_TASK_CORE) != pdPASS) {
        printf("Edgeist: the application task could not be started\r\n");
    }
}
