/* Vendor HAL of the Keil MCBSTM32F200, for the files in boards/mcbstm32f200. */
#ifndef BOARD_HAL_H
#define BOARD_HAL_H

#include "stm32f2xx_hal.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Called by board code on a HAL error during bring-up: interrupts off, stop. */
void Error_Handler(void);

#ifdef __cplusplus
}
#endif

#endif /* BOARD_HAL_H */
