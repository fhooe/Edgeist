/* Vendor drivers of the PSOC Edge E84 AI Kit (Infineon's PDL), for the files in
 * boards/psoc-edge-e84-ai, and what the board files share among themselves. */
#ifndef BOARD_HAL_H
#define BOARD_HAL_H

#include <stddef.h>
#include <stdint.h>

#include "cy_device_headers.h"
#include "cy_gpio.h"
#include "cy_scb_uart.h"
#include "cy_sysclk.h"
#include "cy_syslib.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The console (board.c): SCB2, the USB-UART of the KitProg3. Blocking. */
void board_console_write(const char* data, size_t length);
/* Whatever the console has received, at most `capacity` bytes; 0 if nothing. */
size_t board_console_read(char* data, size_t capacity);

/* The heap (startup/syscalls.c): [start, end) becomes its second region, used when a request does
 * not fit into the rest of the SoCMEM any more. board/hyperram.c gives it the HyperRAM once that
 * has passed its test. */
void board_heap_extend(uint8_t* start, uint8_t* end);

#ifdef __cplusplus
}
#endif

#endif /* BOARD_HAL_H */
