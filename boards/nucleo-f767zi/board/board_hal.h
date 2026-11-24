/* Vendor HAL of the NUCLEO-F767ZI, for the files in boards/nucleo-f767zi. */
#ifndef BOARD_HAL_H
#define BOARD_HAL_H

#include "stm32f7xx_hal.h"

#ifdef __cplusplus
extern "C" {
#endif

/* SRAM2 (16 KiB at 0x2007C000) is made non-cacheable by the MPU in board_init(). The
 * Ethernet DMA descriptors and receive buffers are placed there with this attribute, so the
 * DMA and the CPU see the same data without cache maintenance (linker section .dma_buffers). */
#define BOARD_DMA_BUFFER __attribute__((section(".dma_buffers")))

/* Called by board code on a HAL error during bring-up: interrupts off, stop. */
void Error_Handler(void);

#ifdef __cplusplus
}
#endif

#endif /* BOARD_HAL_H */
