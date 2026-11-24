/* Raspberry Pi Zero W (v1.1): edgeist_board.h on Linux (Raspberry Pi OS), the board's own part.
 *
 * BCM2835: one ARM1176JZF-S core (ARMv6 with VFPv2 and the 32-bit SIMD instructions, no NEON) at
 * 1 GHz, 512 MiB RAM shared with the VideoCore GPU, WLAN 802.11n in the 2.4 GHz band and Bluetooth
 * 4.1 (CYW43438), a CSI connector for a camera module, the system on a micro-SD card. Edgeist runs as
 * a program of the operating system: the kernel's drivers and NetworkManager provide clock, network
 * and storage, so what every Linux board shares (boards/common/drivers/linux_board: clock,
 * device ID from the serial number, the storage file of the checkpoints) does most of this board's
 * part; this file adds the name and the LED.
 *
 * LED: the green ACT LED (GPIO 47, through the kernel's LED class /sys/class/leds/ACT). The
 * kernel shows SD card activity on it (trigger mmc0); while Edgeist runs it shows the most
 * important state by a pattern that a thread of 8 Hz steps, as on the ESP32 boards with one LED:
 * fast blinking (4 Hz) for BOARD_LED_ERROR, otherwise slow blinking (1 Hz) while there is no network
 * link (BOARD_LED_NETWORK), otherwise lit with BOARD_LED_OK, otherwise dark. At the end of the
 * program (also on SIGINT and SIGTERM) the kernel's trigger comes back. Writing the LED needs write
 * access to its files, which tools/setup_pi.sh gives the group gpio by a udev rule; without it the
 * LED keeps showing SD card activity and Edgeist says so once. */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "edgeist_board.h"
#include "edgeist_board_linux.h"

#define STORAGE_FILE "raspberry-pi-zero-w-checkpoints.bin"
#ifndef EDGEIST_BOARD_STORAGE_BYTES
#define EDGEIST_BOARD_STORAGE_BYTES (16U * 1024U * 1024U) /* two slots for the weights of a MobileNet head */
#endif
#define PATTERN_STEP_NS 125000000L /* 8 steps per second */
#define LED_DEFAULT_TRIGGER "mmc0"

static volatile int g_leds[3];
static char g_led_dir[64];
static int g_brightness = -1; /* descriptor of <led>/brightness, -1: no LED */

/* --- LED --------------------------------------------------------------------------------------------- */

/* Writes `text` into <led>/<name>; only async-signal-safe calls (also used from the signal handler). */
static int led_write(const char* name, const char* text)
{
    char path[96];
    size_t used = 0U;
    for (const char* c = g_led_dir; *c != '\0' && used + 1U < sizeof(path); ++c) {
        path[used++] = *c;
    }
    for (const char* c = name; *c != '\0' && used + 1U < sizeof(path); ++c) {
        path[used++] = *c;
    }
    path[used] = '\0';
    const int fd = open(path, O_WRONLY | O_CLOEXEC);
    if (fd < 0) {
        return -1;
    }
    const ssize_t written = write(fd, text, strlen(text));
    close(fd);
    return written > 0 ? 0 : -1;
}

static void led_set(int on)
{
    if (g_brightness >= 0) {
        (void)pwrite(g_brightness, on ? "1" : "0", 1U, 0);
    }
}

static void led_restore(void)
{
    if (g_brightness >= 0) {
        (void)led_write("trigger", LED_DEFAULT_TRIGGER);
    }
}

static void on_signal(int number)
{
    led_restore();
    signal(number, SIG_DFL);
    raise(number);
}

static void* pattern_thread(void* argument)
{
    (void)argument;
    unsigned step = 0U;
    for (;;) {
        const struct timespec pause = { 0, PATTERN_STEP_NS };
        nanosleep(&pause, NULL);
        ++step;
        if (g_leds[BOARD_LED_ERROR]) {
            led_set((step & 1U) != 0U); /* 4 Hz */
        } else if (g_leds[BOARD_LED_NETWORK]) {
            led_set((step & 4U) != 0U); /* 1 Hz */
        } else {
            led_set(g_leds[BOARD_LED_OK]);
        }
    }
    return NULL;
}

static void led_init(void)
{
    /* "ACT" since kernel 6.1, "led0" before. */
    const char* const names[] = { "/sys/class/leds/ACT/", "/sys/class/leds/led0/" };
    for (size_t k = 0; k < sizeof(names) / sizeof(names[0]); ++k) {
        snprintf(g_led_dir, sizeof(g_led_dir), "%s", names[k]);
        if (access(g_led_dir, F_OK) == 0) {
            break;
        }
        g_led_dir[0] = '\0';
    }
    if (g_led_dir[0] == '\0') {
        printf("LED: the kernel has no ACT LED\r\n");
        return;
    }
    if (led_write("trigger", "none") != 0) {
        printf("LED: no write access to %s (tools/setup_pi.sh): it keeps showing SD card activity\r\n", g_led_dir);
        return;
    }
    char path[96];
    snprintf(path, sizeof(path), "%sbrightness", g_led_dir);
    g_brightness = open(path, O_WRONLY | O_CLOEXEC);
    if (g_brightness < 0) {
        (void)led_write("trigger", LED_DEFAULT_TRIGGER);
        return;
    }
    led_set(0);
    atexit(led_restore);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    pthread_t thread;
    if (pthread_create(&thread, NULL, pattern_thread, NULL) == 0) {
        (void)pthread_detach(thread);
        (void)pthread_setname_np(thread, "edgeist_led");
    }
}

/* --- edgeist_board.h ---------------------------------------------------------------------------------- */

void board_init(void)
{
    linux_board_init(STORAGE_FILE, EDGEIST_BOARD_STORAGE_BYTES);
    led_init();
}

const char* board_name(void)
{
    return "RPI-ZERO-W";
}

/* Only records the state: the pattern thread shows it within 125 ms. */
void board_led(board_led_t led, int on)
{
    if ((unsigned)led > (unsigned)BOARD_LED_ERROR) {
        return;
    }
    g_leds[led] = on != 0;
}
