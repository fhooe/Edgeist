/* The operating-system primitives of the socket services (edgeist_net_sockets.h) on plain FreeRTOS,
 * for Bouffalo's SDK (its FreeRTOS 10.6.2): the same as espressif/edgeist_net_os_freertos.c without
 * ESP-IDF's headers and core pinning (the BL616 has one core). The services' task runs below the
 * WLAN driver's and lwIP's tasks (priorities 25 to 30) and above the application (2). */
#include <stddef.h>

#include "FreeRTOS.h"
#include "queue.h"
#include "semphr.h"
#include "task.h"

#include "edgeist_net_sockets.h"

#define SERVICE_TASK_STACK_BYTES 5120U
#define SERVICE_TASK_PRIORITY 5U

int edgeist_net_os_start_services(void (*entry)(void* argument))
{
    return xTaskCreate(entry, "edgeist_net", SERVICE_TASK_STACK_BYTES / sizeof(StackType_t), NULL, SERVICE_TASK_PRIORITY, NULL) == pdPASS ? 0 : -1;
}

void* edgeist_net_os_mutex(void)
{
    return xSemaphoreCreateMutex();
}

void edgeist_net_os_lock(void* mutex)
{
    (void)xSemaphoreTake((SemaphoreHandle_t)mutex, portMAX_DELAY);
}

void edgeist_net_os_unlock(void* mutex)
{
    (void)xSemaphoreGive((SemaphoreHandle_t)mutex);
}

void* edgeist_net_os_queue(unsigned count, size_t item_bytes)
{
    return xQueueCreate(count, item_bytes);
}

int edgeist_net_os_send(void* queue, const void* item)
{
    return xQueueSend((QueueHandle_t)queue, item, 0) == pdTRUE;
}

int edgeist_net_os_receive(void* queue, void* item)
{
    return xQueueReceive((QueueHandle_t)queue, item, 0) == pdTRUE;
}

void edgeist_net_os_sleep(unsigned ms)
{
    const TickType_t ticks = pdMS_TO_TICKS(ms);
    vTaskDelay(ticks > 0U ? ticks : 1U);
}
