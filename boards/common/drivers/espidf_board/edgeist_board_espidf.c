/* The parts of edgeist_board.h that are the same on every ESP-IDF board: clock, millisecond
 * counter, device ID, the storage partition of the checkpoints and the status lines.
 *
 * Hardware abstraction (no Edgeist code), built into the "board" component of every ESP-IDF
 * board next to its own board.c, which adds board_init(), board_name() and board_led(). The
 * partition table of the board (partitions.csv) has a data partition named "edgeist". */
#include <stdio.h>

#include "edgeist_board.h"
#include "esp_mac.h"
#include "esp_partition.h"
#include "esp_rom_sys.h"
#include "esp_timer.h"

#define STORAGE_PARTITION "edgeist"

uint32_t board_core_clock_hz(void)
{
    return esp_rom_get_cpu_ticks_per_us() * 1000000U;
}

uint32_t board_millis(void)
{
    return (uint32_t)(esp_timer_get_time() / 1000);
}

/* No display: the status lines of the network go to the console. */
void board_status_line(const char* text)
{
    printf("Status: %s\r\n", text);
}

/* The factory MAC address in the eFuses, unique per chip. */
void board_unique_id(uint32_t uid[3])
{
    uint8_t mac[6] = { 0 };
    (void)esp_efuse_mac_get_default(mac);
    uid[0] = ((uint32_t)mac[0] << 24) | ((uint32_t)mac[1] << 16) | ((uint32_t)mac[2] << 8) | mac[3];
    uid[1] = ((uint32_t)mac[4] << 24) | ((uint32_t)mac[5] << 16);
    uid[2] = 0U;
}

/* The "edgeist" partition of partitions.csv, mapped once into the data address space. */
void board_storage_region(const uint8_t** start, size_t* size)
{
    static const void* mapped;
    static size_t bytes;
    if (mapped == NULL) {
        const esp_partition_t* partition = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, STORAGE_PARTITION);
        esp_partition_mmap_handle_t handle;
        if (partition != NULL && esp_partition_mmap(partition, 0, partition->size, ESP_PARTITION_MMAP_DATA, &mapped, &handle) == ESP_OK) {
            bytes = partition->size;
        } else {
            mapped = NULL;
            printf("Board: no \"%s\" partition to map (partitions.csv)\r\n", STORAGE_PARTITION);
        }
    }
    *start = (const uint8_t*)mapped;
    *size = mapped != NULL ? bytes : 0U;
}
