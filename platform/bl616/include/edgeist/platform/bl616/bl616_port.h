/* What the board provides to the drivers of platform/bl616.
 *
 * Plain C, implemented by the board (boards/<name>/board) with Bouffalo's drivers: the board knows
 * its flash part and how the flash controller and the caches are set up; the platform drivers only
 * need these operations. Offsets are byte offsets into the SPI NOR flash. Functions returning int
 * return 0 on success. */
#ifndef EDGEIST_PLATFORM_BL616_PORT_H
#define EDGEIST_PLATFORM_BL616_PORT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Clock of the core in Hz (the clock of its cycle counter). */
uint32_t bl616_port_core_clock_hz(void);

/* The flash offset that appears at the start of the XIP window, 0xA0000000 (the image offset the
 * boot ROM set from the boot header), and the size of the flash in bytes. */
uint32_t bl616_port_flash_image_offset(void);
uint32_t bl616_port_flash_bytes(void);

/* Erases [offset, offset + size); both are multiples of the 4 KiB sector. */
int bl616_port_flash_erase(uint32_t offset, uint32_t size);

/* Programs `size` bytes; the range must be erased. `data` must not lie in the flash itself. */
int bl616_port_flash_program(uint32_t offset, const uint8_t* data, uint32_t size);

/* After either of the two, reading the XIP window returns the new content: the board has
 * invalidated what the cache held of the range. */

#ifdef __cplusplus
}
#endif

#endif /* EDGEIST_PLATFORM_BL616_PORT_H */
