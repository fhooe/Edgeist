/* What the displays of the network show: the classes the models recognise right now.
 *
 * A board that runs a model says what it recognised with edgeist_net_result() (edgeist_net.h): a
 * line "class<TAB>stream<TAB>label<TAB>per cent" as a UDP broadcast to the status port, sent when the
 * class of a stream changes and again every EDGEIST_RESULT_REPEAT_MS. Every board keeps the newest
 * result of up to EDGEIST_RESULT_STREAMS streams in a table and hands the rows of the table to
 * board_display_rows() (edgeist_board.h) whenever they change: a board with a display shows these
 * rows and nothing else. A result that was not heard of for EDGEIST_RESULT_TIMEOUT_MS leaves the
 * table, so that a display does not keep a class nobody recognises any more.
 *
 * The rows: one result of a stream without a name gives two rows, the label and "93 %" (few and
 * short rows: a display may use large letters); otherwise every result is one row,
 * "stream: label 93 %", without "stream: " where the stream has no name.
 *
 * Plain C without hardware or network, for the network layers of the firmware and for a test on the
 * PC (tests/test_display_results.cpp). Not thread-safe: the caller keeps the calls apart. */
#ifndef EDGEIST_RESULTS_H
#define EDGEIST_RESULTS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define EDGEIST_RESULT_PREFIX "class\t"
#define EDGEIST_RESULT_STREAMS 4U /* streams a display shows at once */
#define EDGEIST_RESULT_STREAM_BYTES 12U /* a stream's name with its NUL */
#define EDGEIST_RESULT_LABEL_BYTES 28U /* a class's name with its NUL */
#define EDGEIST_RESULT_ROW_BYTES 48U /* a row for a display with its NUL */
#define EDGEIST_RESULT_LINE_BYTES 56U /* a result line with its NUL */
#define EDGEIST_RESULT_REPEAT_MS 2000U
#define EDGEIST_RESULT_TIMEOUT_MS 10000U

typedef struct {
    char stream[EDGEIST_RESULT_STREAM_BYTES]; /* "" for the only stream of a board */
    char label[EDGEIST_RESULT_LABEL_BYTES];
    uint32_t sender; /* IPv4 address of the board it came from, 0: this board; set by the caller */
    uint8_t per_cent;
    uint8_t used;
    uint32_t heard_ms;
} edgeist_result_t;

typedef struct {
    edgeist_result_t entries[EDGEIST_RESULT_STREAMS];
} edgeist_results_t;

/* Writes the line of a result into `line` and returns its length; 0 if `size` is below
 * EDGEIST_RESULT_LINE_BYTES. Names that are too long are cut (between characters of UTF-8), tabs
 * and line ends in them become blanks, per cent above 100 is 100. */
size_t edgeist_result_format(char* line, size_t size, const char* stream, const char* label, unsigned per_cent);

/* Reads a result line. Returns 1 and fills `result` (stream, label, per_cent), or 0: `line` is
 * something else (a status line). */
int edgeist_result_parse(const char* line, edgeist_result_t* result);

/* Puts a result into the table: over the entry of its stream (the same name from the same sender),
 * into a free entry, or over the entry that was heard of longest ago. Returns 1 if the rows of
 * the table changed. */
int edgeist_results_take(edgeist_results_t* table, const edgeist_result_t* result, uint32_t now_ms);

/* Drops the results not heard of for EDGEIST_RESULT_TIMEOUT_MS. Returns 1 if rows changed. */
int edgeist_results_expire(edgeist_results_t* table, uint32_t now_ms);

/* The rows of the table for a display, in the order the streams appeared; returns how many
 * (at most `capacity`). */
size_t edgeist_results_rows(const edgeist_results_t* table, char rows[][EDGEIST_RESULT_ROW_BYTES], size_t capacity);

/* --- The firmware's one table and the board's display --------------------------------------------- */

/* A line received on the status port from `sender` (its IPv4 address as a number, 0: this board).
 * Returns 1 if it was a result (it went into the table and, if the rows changed, to
 * board_display_rows()), 0 if it is a status line. */
int edgeist_display_line(const char* line, uint32_t sender, uint32_t now_ms);

/* A result of this board itself. */
void edgeist_display_result(const char* stream, const char* label, unsigned per_cent, uint32_t now_ms);

/* Call a few times per second: drops what was not heard of and tells the display. */
void edgeist_display_tick(uint32_t now_ms);

#ifdef __cplusplus
}
#endif

#endif /* EDGEIST_RESULTS_H */
