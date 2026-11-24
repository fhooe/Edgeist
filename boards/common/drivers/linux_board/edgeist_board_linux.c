/* edgeist_board.h on Linux: what every Linux board shares (edgeist_board_linux.h). */
#define _GNU_SOURCE
#include "edgeist_board_linux.h"

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "edgeist_board.h"

static struct timespec g_start;
static const uint8_t* g_region;
static size_t g_region_bytes;
static char g_storage_path[512];

static int64_t elapsed_ms(void)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    return (int64_t)(now.tv_sec - g_start.tv_sec) * 1000 + (now.tv_nsec - g_start.tv_nsec) / 1000000;
}

uint32_t board_millis(void)
{
    return (uint32_t)elapsed_ms();
}

uint32_t board_core_clock_hz(void)
{
    static uint32_t hz;
    if (hz == 0U) {
        FILE* file = fopen("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq", "re");
        unsigned long khz = 0UL;
        if (file != NULL) {
            if (fscanf(file, "%lu", &khz) != 1) {
                khz = 0UL;
            }
            fclose(file);
        }
        hz = khz > 0UL ? (uint32_t)(khz * 1000UL) : 1U; /* 1: unknown */
    }
    return hz;
}

/* 96 bits that tell this device from others: the serial number of the device tree (a Raspberry
 * Pi's 64-bit serial), else the first 96 bits of /etc/machine-id. */
void board_unique_id(uint32_t uid[3])
{
    uid[0] = uid[1] = uid[2] = 0U;
    char text[64] = "";
    FILE* file = fopen("/sys/firmware/devicetree/base/serial-number", "re");
    if (file != NULL) {
        const size_t length = fread(text, 1, sizeof(text) - 1U, file);
        text[length] = '\0';
        fclose(file);
        const unsigned long long serial = strtoull(text, NULL, 16);
        if (serial != 0ULL) {
            uid[0] = (uint32_t)serial;
            uid[1] = (uint32_t)(serial >> 32U);
            return;
        }
    }
    file = fopen("/etc/machine-id", "re");
    if (file != NULL) {
        if (fgets(text, sizeof(text), file) != NULL && strlen(text) >= 24U) {
            for (int k = 0; k < 3; ++k) {
                char word[9];
                memcpy(word, text + 8 * k, 8);
                word[8] = '\0';
                uid[k] = (uint32_t)strtoul(word, NULL, 16);
            }
        }
        fclose(file);
    }
}

/* The status lines of the network (edgeist_net_status()) on the console, as on the ESP32 boards. */
void board_status_line(const char* text)
{
    printf("Status: %s\r\n", text);
}

void board_storage_region(const uint8_t** start, size_t* size)
{
    *start = g_region;
    *size = g_region_bytes;
}

const char* linux_board_storage_path(void)
{
    return g_storage_path;
}

/* mkdir -p of the directory part of `path`. */
static void make_directories(const char* path)
{
    char directory[sizeof(g_storage_path)];
    snprintf(directory, sizeof(directory), "%s", path);
    for (char* c = directory + 1; *c != '\0'; ++c) {
        if (*c == '/') {
            *c = '\0';
            (void)mkdir(directory, 0700);
            *c = '/';
        }
    }
}

/* A new storage file: `bytes` bytes of 0xFF, written out before it is used. */
static int fill_erased(int fd, size_t bytes)
{
    static uint8_t erased[65536];
    memset(erased, 0xFF, sizeof(erased));
    size_t done = 0U;
    while (done < bytes) {
        const size_t chunk = bytes - done < sizeof(erased) ? bytes - done : sizeof(erased);
        const ssize_t written = pwrite(fd, erased, chunk, (off_t)done);
        if (written <= 0) {
            return -1;
        }
        done += (size_t)written;
    }
    return fdatasync(fd);
}

static void map_storage(const char* file_name, size_t bytes)
{
    const char* path = getenv("EDGEIST_STORAGE_FILE");
    if (path != NULL && path[0] != '\0') {
        snprintf(g_storage_path, sizeof(g_storage_path), "%s", path);
    } else {
        const char* state = getenv("XDG_STATE_HOME");
        const char* home = getenv("HOME");
        if (state != NULL && state[0] == '/') {
            snprintf(g_storage_path, sizeof(g_storage_path), "%s/edgeist/%s", state, file_name);
        } else {
            snprintf(g_storage_path, sizeof(g_storage_path), "%s/.local/state/edgeist/%s", home != NULL ? home : "/tmp", file_name);
        }
    }
    make_directories(g_storage_path);
    const int fd = open(g_storage_path, O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (fd < 0) {
        printf("Storage: cannot open %s: %s\r\n", g_storage_path, strerror(errno));
        return;
    }
    struct stat status;
    if (fstat(fd, &status) != 0) {
        close(fd);
        return;
    }
    if (status.st_size == 0) {
        if (fill_erased(fd, bytes) != 0) {
            printf("Storage: cannot write %s: %s\r\n", g_storage_path, strerror(errno));
            close(fd);
            return;
        }
        printf("Storage: %s made, %lu bytes (erased)\r\n", g_storage_path, (unsigned long)bytes);
    } else if ((size_t)status.st_size != bytes) {
        printf("Storage: %s has %lu bytes, this firmware expects %lu: not used (move it away to start without checkpoints)\r\n",
            g_storage_path, (unsigned long)status.st_size, (unsigned long)bytes);
        close(fd);
        return;
    }
    void* region = mmap(NULL, bytes, PROT_READ, MAP_SHARED, fd, 0);
    close(fd); /* the mapping keeps the file; platform/linux opens it again for writing */
    if (region == MAP_FAILED) {
        printf("Storage: cannot map %s: %s\r\n", g_storage_path, strerror(errno));
        return;
    }
    g_region = (const uint8_t*)region;
    g_region_bytes = bytes;
}

void linux_board_init(const char* file_name, size_t bytes)
{
    clock_gettime(CLOCK_MONOTONIC, &g_start);
    setvbuf(stdout, NULL, _IONBF, 0);
    /* A peer that closes a TCP connection while the firmware sends on it must make that send() fail
       with EPIPE, not end the program with SIGPIPE: the echo service sends without MSG_NOSIGNAL (the
       stream and posix_tcp use it). */
    (void)signal(SIGPIPE, SIG_IGN);
    map_storage(file_name, bytes);
}
