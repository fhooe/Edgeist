/* Sipeed M0S Dock: what the parts of the board code tell each other (startup/, board/, network/).
 * Not part of edgeist_board.h: nothing of Edgeist uses it. */
#ifndef BOARD_HAL_H
#define BOARD_HAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* --- Pins of the M0S Dock (schematic V1.0; Zephyr's maix_m0s_dock devicetree) ------------------- */
#define BOARD_PIN_LED0 27U /* red LED, lit when low */
#define BOARD_PIN_LED1 28U /* red LED, lit when low */
#define BOARD_PIN_BOOT 2U /* the BOOT key, high while pressed (also sampled by the boot ROM) */
#define BOARD_PIN_UART0_TX 21U /* pins beside the USB connector */
#define BOARD_PIN_UART0_RX 22U
#define BOARD_UART0_BAUD 115200U

/* --- Console (board/board.c, board/usb_console.c) ------------------------------------------------ */
/* Text for the console: the USB serial port of the board (buffered until a host opens it) and, before
 * the USB device runs, UART0. Never waits for the host. */
void board_console_write(const char* data, size_t size);

/* Text of a fault report: written to UART0 by polling, with the interrupts off, and kept in RAM across
 * the restart (written back from the data cache at once); the next board_init() prints it on the
 * console. */
void board_console_panic(const char* data, size_t size);

/* After a fault: blinks the error LED for 2 s, then restarts the chip. Does not return. */
void board_restart_after_fault(void) __attribute__((noreturn));

/* Why the firmware restarts the chip. board_reset() leaves it in a note that survives the restart;
 * the next board_init() names it in its line "Reset: ...". */
typedef enum {
    BOARD_RESTART_REQUEST = 1, /* the host closed the USB serial port at 2400 baud (tools/console.py --reset) */
    BOARD_RESTART_ROM_DOWNLOAD = 2, /* at 1200 baud: into the boot ROM's download mode (tools/flash.py) */
    BOARD_RESTART_FAULT = 3, /* after a fault report (board_restart_after_fault()) */
} board_restart_t;

/* Restarts the chip now (power-on reset of the digital part), the data cache written back first (the
 * fault report). BOARD_RESTART_ROM_DOWNLOAD erases the boot header before, so that the boot ROM finds
 * no image and waits for a flash tool on USB and UART. */
void board_reset(board_restart_t why) __attribute__((noreturn));

/* The USB serial port: started by board_init() once the scheduler runs; 0 on success. */
int board_usb_console_start(void);
/* Appends to its transmit buffer (from any task; bytes that do not fit are dropped and counted). */
void board_usb_console_write(const char* data, size_t size);
/* 1 while a host has the port open (DTR). */
int board_usb_console_open(void);

/* The chip's MAC address from the eFuses (the WLAN station's address); 0 on success. */
int board_mac_address(uint8_t mac[6]);

/* --- Flash (board/board_flash.c) ------------------------------------------------------------------- */
/* Finds the flash by its JEDEC ID (Bouffalo's flash driver: quad I/O for the M0S module's flash),
 * measures its read timing and sets its clock to 80 MHz (Bouffalo's board_set_flash_80m()). Called
 * first by board_init(), with the interrupts off, before clock_init(): it leaves the core at 240 MHz.
 * 0 on success of the driver (the flash may still run at 40 MHz, see board_flash_info()). */
int board_flash_init(void);

typedef struct {
    uint32_t clock_hz; /* the flash clock */
    uint8_t io_mode; /* how the cache reads it: 1 dual output, 4 quad I/O (the SF_CTRL_..._MODE values) */
    uint8_t measured; /* the period of the first step whose read failed, in 0.2 ns; 0: none failed */
    uint8_t final; /* the same with the delay added on the pads */
    uint8_t added; /* delay steps added */
    uint8_t sampling; /* 0: stayed at 40 MHz; 2 or 3: 80 MHz, data sampled 1 or 1.5 clocks after the edge */
} board_flash_info_t;
/* What board_flash_init() found and set. */
void board_flash_info(board_flash_info_t* info);

/* --- FreeRTOS (board/board_rtos.c) ----------------------------------------------------------------- */
/* Called by start.S: creates the task that runs main() and starts the scheduler. */
void board_start(void) __attribute__((noreturn));
/* configASSERT() of FreeRTOSConfig.h. */
void board_rtos_assert(const char* file, int line);

#ifdef __cplusplus
}
#endif

#endif /* BOARD_HAL_H */
