/* The classes the models of the network recognise, as the rows a display shows (edgeist_results.h). */
#include "edgeist_results.h"

#include <stdio.h>
#include <string.h>

#include "edgeist_board.h"

/* Copies `text` into `out` (`size` bytes with the NUL): control characters become blanks, and a text
 * that is too long ends between two characters of UTF-8, not inside one. Returns the length. */
static size_t copy_text(char* out, size_t size, const char* text)
{
    size_t used = 0;
    for (; text[used] != '\0' && used + 1U < size; ++used) {
        const unsigned char c = (unsigned char)text[used];
        out[used] = c < 0x20U ? ' ' : (char)c;
    }
    if (text[used] != '\0') {
        /* Cut: drop the bytes of a character whose rest did not fit. */
        while (used > 0U && ((unsigned char)text[used] & 0xC0U) == 0x80U) {
            --used;
        }
    }
    out[used] = '\0';
    return used;
}

size_t edgeist_result_format(char* line, size_t size, const char* stream, const char* label, unsigned per_cent)
{
    if (line == NULL || size < EDGEIST_RESULT_LINE_BYTES || stream == NULL || label == NULL) {
        return 0U;
    }
    char name[EDGEIST_RESULT_STREAM_BYTES];
    char text[EDGEIST_RESULT_LABEL_BYTES];
    (void)copy_text(name, sizeof(name), stream);
    (void)copy_text(text, sizeof(text), label);
    const int length = snprintf(line, size, EDGEIST_RESULT_PREFIX "%s\t%s\t%u", name, text, per_cent > 100U ? 100U : per_cent);
    return length > 0 && (size_t)length < size ? (size_t)length : 0U;
}

int edgeist_result_parse(const char* line, edgeist_result_t* result)
{
    const size_t prefix = sizeof(EDGEIST_RESULT_PREFIX) - 1U;
    if (line == NULL || result == NULL || strncmp(line, EDGEIST_RESULT_PREFIX, prefix) != 0) {
        return 0;
    }
    const char* stream = line + prefix;
    const char* label = strchr(stream, '\t');
    if (label == NULL) {
        return 0;
    }
    const char* number = strchr(label + 1, '\t');
    if (number == NULL || (size_t)(label - stream) >= EDGEIST_RESULT_STREAM_BYTES || (size_t)(number - label - 1) >= EDGEIST_RESULT_LABEL_BYTES
        || number == label + 1) {
        return 0;
    }
    unsigned per_cent = 0U;
    const char* digit = number + 1;
    if (*digit < '0' || *digit > '9') {
        return 0;
    }
    for (; *digit >= '0' && *digit <= '9'; ++digit) {
        per_cent = per_cent * 10U + (unsigned)(*digit - '0');
        if (per_cent > 100U) {
            return 0;
        }
    }
    if (*digit != '\0' && *digit != '\r' && *digit != '\n') {
        return 0;
    }
    memset(result, 0, sizeof(*result));
    memcpy(result->stream, stream, (size_t)(label - stream));
    memcpy(result->label, label + 1, (size_t)(number - label - 1));
    result->per_cent = (uint8_t)per_cent;
    return 1;
}

int edgeist_results_take(edgeist_results_t* table, const edgeist_result_t* result, uint32_t now_ms)
{
    edgeist_result_t* entry = NULL;
    edgeist_result_t* oldest = &table->entries[0];
    for (unsigned i = 0; i < EDGEIST_RESULT_STREAMS; ++i) {
        edgeist_result_t* candidate = &table->entries[i];
        if (candidate->used && candidate->sender == result->sender && strcmp(candidate->stream, result->stream) == 0) {
            entry = candidate;
            break;
        }
        if (now_ms - candidate->heard_ms > now_ms - oldest->heard_ms) {
            oldest = candidate;
        }
    }
    if (entry == NULL) {
        for (unsigned i = 0; i < EDGEIST_RESULT_STREAMS && entry == NULL; ++i) {
            if (!table->entries[i].used) {
                entry = &table->entries[i];
            }
        }
    }
    if (entry == NULL) {
        /* More streams than rows: the one heard of longest ago goes; the rows keep their order. */
        const size_t behind = (size_t)(&table->entries[EDGEIST_RESULT_STREAMS] - (oldest + 1));
        memmove(oldest, oldest + 1, behind * sizeof(*oldest));
        entry = &table->entries[EDGEIST_RESULT_STREAMS - 1U];
        entry->used = 0U;
    }
    const int changed = !entry->used || entry->per_cent != result->per_cent || strcmp(entry->label, result->label) != 0;
    if (changed) {
        const uint8_t used_before = entry->used;
        *entry = *result;
        entry->used = used_before;
    }
    entry->used = 1U;
    entry->heard_ms = now_ms;
    return changed;
}

int edgeist_results_expire(edgeist_results_t* table, uint32_t now_ms)
{
    int changed = 0;
    unsigned kept = 0;
    for (unsigned i = 0; i < EDGEIST_RESULT_STREAMS; ++i) {
        edgeist_result_t* entry = &table->entries[i];
        if (!entry->used) {
            continue;
        }
        if (now_ms - entry->heard_ms > EDGEIST_RESULT_TIMEOUT_MS) {
            entry->used = 0U;
            changed = 1;
            continue;
        }
        if (kept != i) { /* close the gap: the rows keep the order in which the streams appeared */
            table->entries[kept] = *entry;
            entry->used = 0U;
        }
        ++kept;
    }
    return changed;
}

size_t edgeist_results_rows(const edgeist_results_t* table, char rows[][EDGEIST_RESULT_ROW_BYTES], size_t capacity)
{
    unsigned used = 0;
    const edgeist_result_t* only = NULL;
    for (unsigned i = 0; i < EDGEIST_RESULT_STREAMS; ++i) {
        if (table->entries[i].used) {
            only = &table->entries[i];
            ++used;
        }
    }
    if (used == 1U && only->stream[0] == '\0' && capacity >= 2U) {
        (void)snprintf(rows[0], EDGEIST_RESULT_ROW_BYTES, "%s", only->label);
        (void)snprintf(rows[1], EDGEIST_RESULT_ROW_BYTES, "%u %%", (unsigned)only->per_cent);
        return 2U;
    }
    size_t count = 0;
    for (unsigned i = 0; i < EDGEIST_RESULT_STREAMS && count < capacity; ++i) {
        const edgeist_result_t* entry = &table->entries[i];
        if (!entry->used) {
            continue;
        }
        if (entry->stream[0] != '\0') {
            (void)snprintf(rows[count], EDGEIST_RESULT_ROW_BYTES, "%s: %s %u %%", entry->stream, entry->label, (unsigned)entry->per_cent);
        } else {
            (void)snprintf(rows[count], EDGEIST_RESULT_ROW_BYTES, "%s %u %%", entry->label, (unsigned)entry->per_cent);
        }
        ++count;
    }
    return count;
}

/* --- The firmware's one table ------------------------------------------------------------------------ */

static edgeist_results_t g_table;

static void show(void)
{
    char rows[EDGEIST_RESULT_STREAMS][EDGEIST_RESULT_ROW_BYTES];
    const size_t count = edgeist_results_rows(&g_table, rows, EDGEIST_RESULT_STREAMS);
    const char* pointers[EDGEIST_RESULT_STREAMS];
    for (size_t i = 0; i < count; ++i) {
        pointers[i] = rows[i];
    }
    board_display_rows(pointers, count);
}

int edgeist_display_line(const char* line, uint32_t sender, uint32_t now_ms)
{
    edgeist_result_t result;
    if (!edgeist_result_parse(line, &result)) {
        return 0;
    }
    result.sender = sender;
    if (edgeist_results_take(&g_table, &result, now_ms)) {
        show();
    }
    return 1;
}

void edgeist_display_result(const char* stream, const char* label, unsigned per_cent, uint32_t now_ms)
{
    char line[EDGEIST_RESULT_LINE_BYTES];
    if (edgeist_result_format(line, sizeof(line), stream, label, per_cent) != 0U) {
        (void)edgeist_display_line(line, 0U, now_ms);
    }
}

void edgeist_display_tick(uint32_t now_ms)
{
    if (edgeist_results_expire(&g_table, now_ms)) {
        show();
    }
}
