/* Defaults of the optional board_status_line() and board_status_address() of edgeist_board.h: a
 * board without a status display ignores the lines and the address. A board with one defines the
 * functions in its own sources, and those definitions replace these weak ones. */
#include "edgeist_board.h"

__attribute__((weak)) void board_status_line(const char* text)
{
    (void)text;
}

__attribute__((weak)) void board_status_address(const char* text)
{
    (void)text;
}
