/* Sipeed M0S Dock: what Picolibc needs from the firmware. Written by hand.
 *
 * - stdin/stdout/stderr: tinystdio streams on the board console (board_console_write(): UART0 and,
 *   once a host has opened it, the USB serial port);
 * - errno for Bouffalo's code, which reads it through __errno() (compiled with
 *   __PICOLIBC_ERRNO_FUNCTION=__errno): the thread-local errno of Picolibc;
 * - the lock of the C library (malloc, atexit, ...) on FreeRTOS: the scheduler is suspended while a
 *   task holds it, which nests, so the recursive lock comes for free;
 * - the environment of getenv(): one entry, which keeps libstdc++ from taking 12,800 bytes of heap
 *   at the start for exceptions;
 * - _exit(): a fault; the chip restarts.
 * The heap is Picolibc's malloc on sbrk() between __heap_start and __heap_end of the linker script. */
#include <errno.h>
#include <stdio.h>
#include <sys/lock.h>

#include "FreeRTOS.h"
#include "board_hal.h"
#include "task.h"

/* --- Console streams ---------------------------------------------------------------------------- */
static int console_put(char c, FILE* stream)
{
    (void)stream;
    board_console_write(&c, 1U);
    return (unsigned char)c;
}

static int console_get(FILE* stream)
{
    (void)stream;
    return _FDEV_EOF; /* the firmware reads no console input */
}

static FILE g_console = FDEV_SETUP_STREAM(console_put, console_get, NULL, _FDEV_SETUP_RW);
FILE* const stdin = &g_console;
FILE* const stdout = &g_console;
FILE* const stderr = &g_console;

/* --- errno for code that calls __errno() -------------------------------------------------------- */
int* __errno(void);
int* __errno(void)
{
    return &errno;
}

/* --- The environment ------------------------------------------------------------------------------ */
/* What getenv() finds, in place of Picolibc's empty list. One of the constructors that start.S runs
 * before board_start() is that of libstdc++'s emergency pool (eh_alloc.cc of GCC 14): it reads
 * GLIBCXX_TUNABLES and takes 64 objects of 200 bytes, 12,800 bytes, from the heap for exceptions thrown
 * while malloc() fails. The firmware has no exceptions (-fno-exceptions; the linker script drops the
 * unwind tables): any throw ends in std::terminate(), with or without the pool. obj_count=0 (a tunable
 * since GCC 13) leaves the pool out; the heap stays as it was before the constructors ran (until
 * 2026-11-23 they did not run at all, see the linker script). */
static char* g_environment[] = { "GLIBCXX_TUNABLES=glibcxx.eh_pool.obj_count=0", NULL };
char** environ = g_environment;

/* --- The lock of the C library -------------------------------------------------------------------- */
struct __lock {
    int unused;
};
struct __lock __lock___libc_recursive_mutex;

/* Balanced: once the scheduler has started, every acquire suspends it (nesting) and every release
 * resumes it once. */
static void lock(void)
{
    if (xTaskGetSchedulerState() != taskSCHEDULER_NOT_STARTED) {
        vTaskSuspendAll();
    }
}

static void unlock(void)
{
    if (xTaskGetSchedulerState() != taskSCHEDULER_NOT_STARTED) {
        (void)xTaskResumeAll();
    }
}

void __retarget_lock_init(_LOCK_T* lock_ptr) { *lock_ptr = &__lock___libc_recursive_mutex; }
void __retarget_lock_init_recursive(_LOCK_T* lock_ptr) { *lock_ptr = &__lock___libc_recursive_mutex; }
void __retarget_lock_close(_LOCK_T lock_ptr) { (void)lock_ptr; }
void __retarget_lock_close_recursive(_LOCK_T lock_ptr) { (void)lock_ptr; }
void __retarget_lock_acquire(_LOCK_T lock_ptr)
{
    (void)lock_ptr;
    lock();
}
void __retarget_lock_acquire_recursive(_LOCK_T lock_ptr)
{
    (void)lock_ptr;
    lock();
}
int __retarget_lock_try_acquire(_LOCK_T lock_ptr)
{
    (void)lock_ptr;
    lock();
    return 1;
}
int __retarget_lock_try_acquire_recursive(_LOCK_T lock_ptr)
{
    (void)lock_ptr;
    lock();
    return 1;
}
void __retarget_lock_release(_LOCK_T lock_ptr)
{
    (void)lock_ptr;
    unlock();
}
void __retarget_lock_release_recursive(_LOCK_T lock_ptr)
{
    (void)lock_ptr;
    unlock();
}

/* --- Exit ------------------------------------------------------------------------------------------- */
void _exit(int status);
void _exit(int status)
{
    char text[48];
    const int length = snprintf(text, sizeof(text), "\r\n*** exit(%d)\r\n", status);
    board_console_panic(text, length > 0 ? (size_t)length : 0U);
    board_restart_after_fault();
}
