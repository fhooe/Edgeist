/* Defaults of the optional board_status_line() and board_display_rows() of edgeist_board.h: a
 * board ignores the status lines unless it prints them on its console, and a board without a
 * display ignores the rows. A board that wants them defines the functions in its own sources, and
 * those definitions replace these weak ones. */
#include "edgeist_board.h"

__attribute__((weak)) void board_status_line(const char* text)
{
    (void)text;
}

__attribute__((weak)) void board_display_rows(const char* const* rows, size_t count)
{
    (void)rows;
    (void)count;
}
