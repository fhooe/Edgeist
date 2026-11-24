/* Vendor HAL of the NUCLEO-H563ZI, for the files in boards/nucleo-h563zi. */
#ifndef BOARD_HAL_H
#define BOARD_HAL_H

#include "stm32h5xx_hal.h"
#include "stm32h5xx_nucleo.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Called by board code on a HAL error during bring-up: interrupts off, stop. */
void Error_Handler(void);

#ifdef __cplusplus
}
#endif

#endif /* BOARD_HAL_H */
