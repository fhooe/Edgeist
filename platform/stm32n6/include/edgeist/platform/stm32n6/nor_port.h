/* The external NOR flash as the board provides it to XspiNorFlashDriver.
 *
 * Plain C, implemented by the board (boards/<name>/board) with its vendor BSP: the board knows
 * the flash part, the XSPI instance, the pins and the interface mode; the platform driver only
 * needs these four operations. Offsets are byte offsets into the flash. All functions return
 * 0 on success. */
#ifndef EDGEIST_PLATFORM_STM32N6_NOR_PORT_H
#define EDGEIST_PLATFORM_STM32N6_NOR_PORT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Brings the flash up in indirect mode. May be called again; then it does nothing. */
int board_nor_init(void);

/* Erases the 4 KiB block that starts at `offset` (a multiple of 4096). */
int board_nor_erase_4k(uint32_t offset);

/* Programs `size` bytes; the range must be erased. Page boundaries are handled by the board. */
int board_nor_program(uint32_t offset, const uint8_t* data, uint32_t size);

int board_nor_read(uint32_t offset, uint8_t* data, uint32_t size);

#ifdef __cplusplus
}
#endif

#endif /* EDGEIST_PLATFORM_STM32N6_NOR_PORT_H */
