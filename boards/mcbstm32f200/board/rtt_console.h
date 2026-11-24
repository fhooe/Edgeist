/* Console through the debugger (SEGGER RTT layout), for a board without a serial connection.
 *
 * The firmware writes its console output into a ring buffer in RAM; a debugger that runs
 * beside the program reads it (OpenOCD: "rtt setup", "rtt start", "rtt server start"; see
 * boards/mcbstm32f200/tools/console.sh). Hardware abstraction only, no Edgeist code.
 *
 * Writes never stop the program for long: while a reader has taken data within the last two
 * seconds, a full buffer is waited for (up to 200 ms per character). Before any reader has been
 * seen, a full buffer is waited for once, up to 3 s, if a debugger is attached (DHCSR
 * C_DEBUGEN): the reader needs a moment after a reset to find the buffer. Without a reader the
 * buffer keeps the first output after the reset and drops what does not fit. */
#ifndef RTT_CONSOLE_H
#define RTT_CONSOLE_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

void rtt_console_init(void);
void rtt_console_write(const char* data, size_t size);

#ifdef __cplusplus
}
#endif

#endif /* RTT_CONSOLE_H */
