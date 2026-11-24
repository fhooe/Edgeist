/* PSOC Edge E84 AI Kit: the memory layout of Edgeist on this board, shared by the starter (the
 * secure Cortex-M33 image, starter/) and the firmware (the Cortex-M55 image). Written by hand.
 *
 * External QSPI flash (64 MiB S25HS512T on SMIF0, memory-mapped at 0x60000000; 256 KiB sectors
 * above the first 256 KiB):
 *   0x60000000  1 MiB   left alone (erased on the kit as shipped)
 *   0x60100000  3 MiB   the starter: the boot firmware of the chip starts the image there
 *                       (MCUboot header of 0x400 bytes, then the vector table); secure
 *   0x60400000  44 MiB  the firmware of the Cortex-M55 (its vector table first), non-secure
 *   0x63000000  16 MiB  checkpoint slots of the firmware, non-secure
 * SoCMEM (5 MiB SRAM at 0x26000000): the firmware runs there (its startup copies it from the
 * QSPI flash, startup/psoc_edge_e84_ai.ld); the last 4 KiB hold the handoff record below.
 * HyperRAM (16 MiB, 128-Mbit Octal xSPI HYPERRAM on SMIF1, slave select 2, memory-mapped at
 * 0x64000000): the starter opens it for the non-secure side, the firmware brings it up and tests
 * it (board/hyperram.c); its heap goes on there when the SoCMEM is full (startup/syscalls.c).
 *
 * The numbers of the firmware's part are repeated in startup/psoc_edge_e84_ai.ld. */
#ifndef BOARD_LAYOUT_H
#define BOARD_LAYOUT_H

#include <stdint.h>

#define BOARD_QSPI_BASE 0x60000000UL /* non-secure alias; the secure one is 0x70000000 */
#define BOARD_QSPI_BYTES 0x04000000UL
#define BOARD_QSPI_STARTER_OFFSET 0x00100000UL
#define BOARD_QSPI_FIRMWARE_OFFSET 0x00400000UL
#define BOARD_QSPI_CHECKPOINT_OFFSET 0x03000000UL
#define BOARD_QSPI_CHECKPOINT_BYTES 0x01000000UL
#define BOARD_QSPI_SECTOR_BYTES 0x00040000UL

#define BOARD_FIRMWARE_VECTORS (BOARD_QSPI_BASE + BOARD_QSPI_FIRMWARE_OFFSET)

/* The kit's external 24 MHz oscillator at P7.4 (EXT_CLK): the reference of clock path 0. */
#define BOARD_EXT_CLK_HZ 24000000UL

#define BOARD_SOCMEM_BASE 0x26000000UL /* non-secure alias; the secure one is 0x36000000 */
#define BOARD_SOCMEM_BYTES 0x00500000UL
#define BOARD_HANDOFF_ADDRESS (BOARD_SOCMEM_BASE + BOARD_SOCMEM_BYTES - 0x1000UL)

/* The HyperRAM: the start of the window of SMIF1 (non-secure alias; secure 0x74000000), the size
 * of the memory. The MPCs of SMIF1 count from the start of that window. */
#define BOARD_HYPERRAM_BASE 0x64000000UL
#define BOARD_HYPERRAM_BYTES 0x01000000UL

/* What the starter tells the firmware. The firmware waits in its reset handler until `magic` is
 * BOARD_HANDOFF_MAGIC: by then the starter has given it the memories, the peripherals and the pins. */
#define BOARD_HANDOFF_MAGIC 0x45444745UL /* "EDGE" */
/* starter_version: 1 the first starter; 2 the record has `features` (older starters leave that word
 * as the last start left it: it counts only from version 2 on). */
#define BOARD_STARTER_VERSION 2UL
#define BOARD_STARTER_VERSION_FEATURES 2UL
#define BOARD_FEATURE_HYPERRAM 0x00000001UL /* SMIF1, its pads and the HyperRAM's window are open */
/* NNLite, the NPU: its registers are open, and its two bus masters are in a protection context
 * for which the SoCMEM is open (starter/protection.c: starter_open_npu()). */
#define BOARD_FEATURE_NNLITE 0x00000002UL
typedef struct {
    volatile uint32_t magic;
    uint32_t starter_version;
    uint32_t cm55_clock_hz; /* CLK_HF1, as the starter set it */
    uint32_t unique_id[2]; /* the die ID of the chip (eFuse, which only the secure side reads) */
    uint32_t features; /* BOARD_FEATURE_*: what the starter opened for the firmware besides the rest */
} board_handoff_t;

#define BOARD_HANDOFF ((board_handoff_t*)BOARD_HANDOFF_ADDRESS)

#endif /* BOARD_LAYOUT_H */
