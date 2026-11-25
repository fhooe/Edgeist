/* The parts of edgeist_board.h that are the same on every ESP8266 board (ESP8266 RTOS SDK): clock,
 * millisecond counter, device ID and the storage partition of the checkpoints. The counterpart of
 * espidf_board/edgeist_board_espidf.c of the ESP32 boards.
 *
 * Hardware abstraction (no Edgeist code), built into the "board" component of every ESP8266 board
 * next to its own board.c, which adds board_init(), board_name(), board_led() and, with a
 * display, board_display_rows() and board_status_line(). The partition table of the board (partitions.csv) has a data
 * partition named "edgeist" in the flash window the cache maps (the first MiB, with the
 * application). */
#include <stdio.h>

#include "edgeist_board.h"
#include "esp_clk.h"
#include "esp_partition.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "spi_flash.h"

#define STORAGE_PARTITION "edgeist"

uint32_t board_core_clock_hz(void)
{
    return (uint32_t)esp_clk_cpu_freq();
}

uint32_t board_millis(void)
{
    return (uint32_t)(esp_timer_get_time() / 1000);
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

/* The "edgeist" partition of partitions.csv, where the cache maps it. The cache of the ESP8266 maps
 * one window of the flash at 0x40200000; where this function itself lies in it tells which one,
 * and the partition lies at the same distance from it as in the flash. */
void board_storage_region(const uint8_t** start, size_t* size)
{
    static const uint8_t* mapped;
    static size_t bytes;
    if (mapped == NULL) {
        const esp_partition_t* partition = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_ANY, STORAGE_PARTITION);
        const uintptr_t here = (uintptr_t)&board_storage_region;
        const uintptr_t here_in_flash = spi_flash_cache2phys((const void*)here);
        if (partition == NULL) {
            printf("Board: no \"%s\" partition (partitions.csv)\r\n", STORAGE_PARTITION);
        } else if (here_in_flash != SPI_FLASH_CACHE2PHYS_FAIL) {
            const uintptr_t candidate = here + (partition->address - here_in_flash);
            if (spi_flash_cache2phys((const void*)candidate) == partition->address &&
                spi_flash_cache2phys((const void*)(candidate + partition->size - 1U)) == partition->address + partition->size - 1U) {
                mapped = (const uint8_t*)candidate;
                bytes = partition->size;
            }
        }
        if (partition != NULL && mapped == NULL) {
            printf("Board: the \"%s\" partition at 0x%lx is not in the flash window of the cache (partitions.csv)\r\n", STORAGE_PARTITION,
                (unsigned long)partition->address);
        }
    }
    *start = mapped;
    *size = mapped != NULL ? bytes : 0U;
}
