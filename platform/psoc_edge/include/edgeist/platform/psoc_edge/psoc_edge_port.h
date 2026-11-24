/* What the board provides to the drivers of platform/psoc_edge.
 *
 * Plain C, implemented by the board (boards/<name>/board) with Infineon's PDL: the board knows the
 * flash part, the SMIF instance and how its XIP mode is set up; the platform drivers only need
 * these operations. Offsets are byte offsets into the QSPI flash. All functions returning int
 * return 0 on success. */
#ifndef EDGEIST_PLATFORM_PSOC_EDGE_PORT_H
#define EDGEIST_PLATFORM_PSOC_EDGE_PORT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Milliseconds of the board's tick, wrapping at 2^32 (the same as board_millis()). */
uint32_t board_tick_ms(void);

/* Gets the flash ready for erase and program. May be called again; then it does nothing. */
int board_qspi_init(void);

/* Erases the sector that starts at `offset` (a multiple of the sector size). */
int board_qspi_erase_sector(uint32_t offset);

/* Programs `size` bytes; the range must be erased. Page boundaries are handled by the board.
 * `data` must not lie in the QSPI flash itself. */
int board_qspi_program(uint32_t offset, const uint8_t* data, uint32_t size);

/* After either of the two, reading the memory-mapped flash returns the new content: the board
 * has invalidated what the caches held of it. */

/* NNLite, the NPU (nnlite_accelerator.hpp): 1 when the secure side of the chip has handed it to
 * this firmware, 0 otherwise. Handed over means: its registers are open to the firmware, and its two
 * bus masters (they read activations, weights, bias and multipliers and write the output) are in a
 * protection context for which the memory is open that the firmware gives them as workspace. */
int board_npu_ready(void);

#ifdef __cplusplus
}
#endif

#endif /* EDGEIST_PLATFORM_PSOC_EDGE_PORT_H */
