/* Board interface: what every board in boards/<name>/ provides to the firmware.
 *
 * This is plain hardware abstraction. It knows nothing about Edgeist: a board implements
 * it in boards/<name>/board/board.c with its vendor HAL (an ESP32 board: with ESP-IDF's
 * drivers), and the shared firmware (boards/common) uses only these functions. The network
 * has its own interface (edgeist_net.h; the hardware side in edgeist_netif.h for lwIP and
 * edgeist_netif_espidf.h for ESP-IDF); the Edgeist-specific drivers (checkpoint flash, cycle
 * counter) come from platform/<family> and are selected in boards/<name>/edgeist/.
 */
#ifndef EDGEIST_BOARD_H
#define EDGEIST_BOARD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* LEDs by meaning; a board maps them to whatever LEDs it has. */
typedef enum {
    BOARD_LED_OK = 0, /* the run completed / a worker serves a session */
    BOARD_LED_NETWORK = 1, /* on while there is no network link */
    BOARD_LED_ERROR = 2, /* the application stopped with an error */
} board_led_t;

/* Brings the board up: clocks at their maximum, caches and MPU, the millisecond tick,
 * GPIO, LEDs and the console UART of the on-board debugger (115200 8N1, stdout
 * unbuffered). After it returns, printf() works and board_millis() counts. Does not touch
 * the network hardware: that is edgeist_net_init()'s job. */
void board_init(void);

/* Human-readable board name, e.g. "NUCLEO-H563ZI". */
const char* board_name(void);

/* Core clock in Hz, as configured by board_init(). */
uint32_t board_core_clock_hz(void);

/* Milliseconds since board_init(), wrapping at 2^32. */
uint32_t board_millis(void);

void board_led(board_led_t led, int on);

/* Optional: one line of status (UTF-8). The firmware calls it with its own events and with the
 * status lines it receives from the network (edgeist_net_status()). A board need not define
 * it: the default does nothing (boards/common/firmware/board_status.c). A board with a display
 * does not show these lines unless it is built to (the boards that have one: their README);
 * its display is for board_display_rows(). */
void board_status_line(const char* text);

/* Optional: the address of the board's primary network interface ("192.168.178.57", "" while it
 * has none), for a board that shows its status. The network layer calls it whenever the address
 * changes. The default does nothing (boards/common/firmware/board_status.c). */
void board_status_address(const char* text);

/* Optional: what a display of the board shows, as `count` rows of text (UTF-8); they replace all
 * rows shown before, and 0 rows mean there is nothing to show at present. The rows are few and
 * short (the firmware passes the classes the models of the network recognise, edgeist_results.h):
 * a display may use large letters when they fit. The default does nothing
 * (boards/common/firmware/board_status.c). */
void board_display_rows(const char* const* rows, size_t count);

/* The 96-bit unique device ID of the chip (an ESP32: its factory MAC address, zero-padded). */
void board_unique_id(uint32_t uid[3]);

/* The flash region the board reserves for the application's persistent data (the checkpoint
 * slots of the Edgeist application), mapped into the address space so that it can be read in
 * place. A bare-metal board reserves it in its linker script (__edgeist_checkpoint_start/_end;
 * the shared definition is boards/common/firmware/storage_region.c), an ESP32 board in its
 * partition table. Sets *start to NULL and *size to 0 if the board has none. */
void board_storage_region(const uint8_t** start, size_t* size);

#ifdef __cplusplus
}
#endif

#endif /* EDGEIST_BOARD_H */
