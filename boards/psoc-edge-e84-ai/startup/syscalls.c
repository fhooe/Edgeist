/* PSOC Edge E84 AI Kit: the newlib system calls of the firmware. Written by hand. stdout and stderr
 * go to the console of the board (board_console_write(), board/board.c), stdin reads from it. No
 * file system.
 *
 * The heap has two regions: the rest of the SoCMEM (.heap in psoc_edge_e84_ai.ld) and, once
 * board/hyperram.c has found the HyperRAM working, the HyperRAM (.hyperram_heap,
 * board_heap_extend()). newlib-nano's malloc takes memory from _sbrk() and keeps every piece as a
 * block of its own, so the pieces need not follow each other: a request goes to the SoCMEM if it
 * still fits there, else to the HyperRAM. Large buffers that no longer fit beside the rest (the
 * camera application's trainable copy of 4.1 MB) thus end up in the HyperRAM, while everything that
 * fits stays in the faster SoCMEM; a firmware that never fills the SoCMEM (the default application)
 * uses the heap as before.
 *
 * Two of malloc's calls expect contiguous memory: after _sbrk(0) it may ask for more to extend the
 * free block that ends at the break _sbrk(0) returned. The request right after _sbrk(0) therefore
 * only grows the region that grew last (whose break _sbrk(0) returned), or fails. */
#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/stat.h>

#include "board_hal.h"
#include "edgeist_board.h"

extern uint8_t __heap_start__[];
extern uint8_t __heap_end__[];

int _write(int file, const char* data, int length)
{
    if (file != 1 && file != 2) {
        errno = EBADF;
        return -1;
    }
    board_console_write(data, (size_t)length);
    return length;
}

int _read(int file, char* data, int length)
{
    if (file != 0) {
        errno = EBADF;
        return -1;
    }
    return (int)board_console_read(data, (size_t)length);
}

typedef struct {
    uint8_t* start;
    uint8_t* end;
    uint8_t* brk; /* the break: start <= brk <= end */
} heap_region_t;

static heap_region_t g_regions[2] = {
    { __heap_start__, __heap_end__, __heap_start__ }, /* SoCMEM */
    { NULL, NULL, NULL }, /* HyperRAM, once board_heap_extend() gives it */
};
static heap_region_t* g_last = &g_regions[0]; /* the region that grew last */
static int g_after_break_query; /* the last call was _sbrk(0) */

void board_heap_extend(uint8_t* start, uint8_t* end)
{
    g_regions[1].start = start;
    g_regions[1].end = end;
    g_regions[1].brk = start;
}

static void* grow(heap_region_t* region, ptrdiff_t increment)
{
    if (region->start == NULL || increment > region->end - region->brk || increment < region->start - region->brk) {
        return NULL;
    }
    uint8_t* const previous = region->brk;
    region->brk += increment;
    g_last = region;
    return previous;
}

/* Called by malloc only, under its lock (board/board_rtos.c). */
void* _sbrk(ptrdiff_t increment)
{
    if (increment == 0) {
        g_after_break_query = 1;
        return g_last->brk;
    }
    void* block = NULL;
    if (g_after_break_query || increment < 0) {
        block = grow(g_last, increment);
    } else {
        for (size_t i = 0; block == NULL && i < sizeof(g_regions) / sizeof(g_regions[0]); ++i) {
            block = grow(&g_regions[i], increment);
        }
    }
    g_after_break_query = 0;
    if (block == NULL) {
        errno = ENOMEM;
        return (void*)-1;
    }
    return block;
}

/* No file system: every file fails to open (the camera application's snapshot says so). */
int _open(const char* path, int flags, int mode)
{
    (void)path;
    (void)flags;
    (void)mode;
    errno = ENOENT;
    return -1;
}

int _close(int file)
{
    (void)file;
    return -1;
}

int _lseek(int file, int offset, int whence)
{
    (void)file;
    (void)offset;
    (void)whence;
    return 0;
}

int _fstat(int file, struct stat* status)
{
    (void)file;
    status->st_mode = S_IFCHR;
    return 0;
}

int _isatty(int file)
{
    (void)file;
    return 1;
}

int _getpid(void)
{
    return 1;
}

int _kill(int pid, int signal)
{
    (void)pid;
    (void)signal;
    errno = EINVAL;
    return -1;
}

/* exit() and abort() (also a failed operator new, the firmware has no exceptions): said on the
   console, then the red LED. */
void _exit(int status)
{
    static const char k_text[] = "\r\nEdgeist: stopped by exit or abort (out of memory?)\r\n";
    (void)status;
    board_console_write(k_text, sizeof(k_text) - 1U);
    board_led(BOARD_LED_ERROR, 1);
    for (;;) {
    }
}
