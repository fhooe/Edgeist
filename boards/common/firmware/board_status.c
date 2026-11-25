/* Defaults of the optional board_status_line(), board_status_address() and board_display_rows() of
 * edgeist_board.h: a board without a display ignores the lines, the address and the rows. A board
 * with one defines the functions in its own sources, and those definitions replace these weak
 * ones. */
#include "edgeist_board.h"

__attribute__((weak)) void board_status_line(const char* text)
{
    (void)text;
}

__attribute__((weak)) void board_status_address(const char* text)
{
    (void)text;
}

__attribute__((weak)) void board_display_rows(const char* const* rows, size_t count)
{
    (void)rows;
    (void)count;
}
