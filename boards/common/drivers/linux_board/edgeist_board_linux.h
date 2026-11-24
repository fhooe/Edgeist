/* The parts of edgeist_board.h that every Linux board shares (boards/raspberry-pi-zero-w): plain
 * hardware abstraction on the operating system, no Edgeist code.
 *
 * edgeist_board_linux.c defines board_core_clock_hz() (the maximum clock of cpufreq),
 * board_millis() (the monotonic clock), board_unique_id() (the serial number of the device tree,
 * else /etc/machine-id), board_status_line() (the line on the console) and board_storage_region():
 * the region for the checkpoints is a file that stands in for the flash partition of a
 * microcontroller board, mapped read-only into the address space (platform/linux writes it). A
 * Linux board's board.c calls linux_board_init() from its board_init() and adds board_name() and
 * board_led(). */
#ifndef EDGEIST_BOARD_LINUX_H
#define EDGEIST_BOARD_LINUX_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Starts board_millis(), makes stdout unbuffered and maps the storage file: the path in the
 * environment variable EDGEIST_STORAGE_FILE if it is set, else
 * $XDG_STATE_HOME/edgeist/<file_name> ($HOME/.local/state/edgeist/<file_name> without
 * XDG_STATE_HOME). A file that does not exist is made with `bytes` bytes of 0xFF (erased flash);
 * one of another size is not used (board_storage_region() then reports none). Prints what it did.
 * Ignores SIGPIPE: a TCP connection closed by its peer makes send() fail instead of ending the firmware. */
void linux_board_init(const char* file_name, size_t bytes);

/* The path of the storage file ("" before linux_board_init()). */
const char* linux_board_storage_path(void);

#ifdef __cplusplus
}
#endif

#endif /* EDGEIST_BOARD_LINUX_H */
