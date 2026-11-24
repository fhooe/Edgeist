/* The POSIX functions of the network layer and the cluster transport (posix_tcp) on Bouffalo's lwIP
 * and FreeRTOS that Picolibc declares but leaves to the system: read(), write(), close() and fcntl()
 * on lwIP's sockets (the only file descriptors of the firmware), clock_gettime() and usleep(). The
 * socket calls themselves are inline functions of posix/netinet/in.h.
 *
 * No file system: open(), lseek() and rename() fail. Bouffalo's WLAN stack links fopen() and rename()
 * (hostapd's configuration files of the access-point mode, which a station never reads or writes). */
#include <fcntl.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/socket.h> /* posix/: lwIP's sockets without its macros */
#include <time.h>
#include <unistd.h>

#include "FreeRTOS.h"
#include "task.h"

/* lwip_fcntl() of Bouffalo's lwIP takes lwIP's own values (lwip/sockets.h): its sockets.c is built
 * without Picolibc's fcntl.h, whose O_NONBLOCK is 0x4000. */
#define LWIP_F_GETFL 3
#define LWIP_F_SETFL 4
#define LWIP_O_NONBLOCK 1

ssize_t read(int fd, void* buffer, size_t length)
{
    return lwip_read(fd, buffer, length);
}

ssize_t write(int fd, const void* data, size_t length)
{
    return lwip_write(fd, data, length);
}

int close(int fd)
{
    return lwip_close(fd);
}

/* F_GETFL and F_SETFL with O_NONBLOCK, what lwIP's sockets have. */
int fcntl(int fd, int command, ...)
{
    va_list arguments;
    va_start(arguments, command);
    const int value = command == F_SETFL ? va_arg(arguments, int) : 0;
    va_end(arguments);
    if (command == F_GETFL) {
        const int flags = lwip_fcntl(fd, LWIP_F_GETFL, 0);
        return flags < 0 ? flags : O_RDWR | ((flags & LWIP_O_NONBLOCK) != 0 ? O_NONBLOCK : 0);
    }
    if (command == F_SETFL) {
        return lwip_fcntl(fd, LWIP_F_SETFL, (value & O_NONBLOCK) != 0 ? LWIP_O_NONBLOCK : 0);
    }
    errno = ENOSYS;
    return -1;
}

int open(const char* path, int flags, ...)
{
    (void)path;
    (void)flags;
    errno = ENOENT;
    return -1;
}

off_t lseek(int fd, off_t offset, int whence)
{
    (void)fd;
    (void)offset;
    (void)whence;
    errno = ESPIPE;
    return -1;
}

int rename(const char* from, const char* to)
{
    (void)from;
    (void)to;
    errno = ENOENT;
    return -1;
}

/* Both clocks count from the start of the scheduler, in ticks (1 ms): FreeRTOS's tick count with its
 * overflow count, the 64 bits of vTaskSetTimeOutState(). */
int clock_gettime(clockid_t clock, struct timespec* now)
{
    if (now == NULL || (clock != CLOCK_MONOTONIC && clock != CLOCK_REALTIME)) {
        errno = EINVAL;
        return -1;
    }
    TimeOut_t state;
    vTaskSetTimeOutState(&state);
    const uint64_t ticks = ((uint64_t)(uint32_t)state.xOverflowCount << 32) | (uint64_t)state.xTimeOnEntering;
    const uint64_t ms = ticks * 1000U / configTICK_RATE_HZ;
    now->tv_sec = (time_t)(ms / 1000U);
    now->tv_nsec = (long)(ms % 1000U) * 1000000L;
    return 0;
}

/* At least the time asked for: whole ticks rounded up, plus the tick already begun. */
int usleep(useconds_t microseconds)
{
    if (microseconds == 0U) {
        taskYIELD();
        return 0;
    }
    const uint64_t ticks = ((uint64_t)microseconds * configTICK_RATE_HZ + 999999U) / 1000000U;
    vTaskDelay((TickType_t)(ticks + 1U));
    return 0;
}
