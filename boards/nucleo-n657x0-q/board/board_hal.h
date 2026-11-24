/* Vendor HAL of the NUCLEO-N657X0-Q, for the files in boards/nucleo-n657x0-q. */
#ifndef BOARD_HAL_H
#define BOARD_HAL_H

#include "stm32n6xx_hal.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The DMA_RAM region of the linker script (64 KiB at 0x341F0000) is made non-cacheable by the
 * MPU in board_init(). The Ethernet DMA descriptors and receive buffers are placed there, so
 * the DMA and the CPU see the same data without cache maintenance. */
#define BOARD_DMA_BUFFER __attribute__((section(".dma_buffers")))

/* Called by board code on a HAL error during bring-up: interrupts off, stop. */
void Error_Handler(void);

#ifdef __cplusplus
}
#endif

#endif /* BOARD_HAL_H */
