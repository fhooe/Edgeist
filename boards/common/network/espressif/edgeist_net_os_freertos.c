/* The operating-system primitives of the socket services (edgeist_net_sockets.h) on FreeRTOS, the
 * same on ESP-IDF and on the ESP8266 RTOS SDK. */
#include <stddef.h>

#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/semphr.h"
#include "freertos/task.h"
#include "sdkconfig.h"

#include "edgeist_net_sockets.h"

#if CONFIG_IDF_TARGET_ESP8266
#define SERVICE_TASK_STACK_BYTES 3584U /* the ESP8266's data RAM is scarce: what the task needs, with room */
#else
#define SERVICE_TASK_STACK_BYTES 5120U
#endif
#define SERVICE_TASK_PRIORITY 5U
#define SERVICE_TASK_CORE 0 /* with the WLAN driver; on two cores the application runs on the other */

int edgeist_net_os_start_services(void (*entry)(void* argument))
{
    /* On a chip with one core (ESP32-C6, ESP8266) the core argument is ignored. */
    return xTaskCreatePinnedToCore(entry, "edgeist_net", SERVICE_TASK_STACK_BYTES, NULL, SERVICE_TASK_PRIORITY, NULL, SERVICE_TASK_CORE) == pdPASS ? 0 : -1;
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
