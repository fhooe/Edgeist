/* PSOC Edge E84 AI Kit: edgeist_camera.h. Hardware abstraction, no Edgeist code. Written by hand.
 *
 * Two cameras: an OV7675 module at the kit's camera connector (DVP, board/dvp.c and
 * boards/common/drivers/ov7675), else a USB camera (UVC) at the USB-C port (usb/camera_uvc.c).
 * board_camera_start() asks for the OV7675 on the connector's control bus first; if it answers, it
 * captures QVGA frames in RGB565 at the rate of Infineon's settings (CLKRC 4: about 5 frames per
 * second), and board_camera_frame() converts the newest one to RGB, scaled to the requested size
 * and cut from the middle to its aspect ratio (nearest pixel). Without it, the USB camera.
 *
 * Built with EDGEIST_BOARD_CAMERA_TEST_PATTERN (CMake option, off by default), a kit without either
 * camera gets a moving test pattern instead (colour bars, 5 frames per second, the requested size):
 * the camera application then classifies and trains as with a camera, for tests of the firmware. */
#include <stdio.h>

#include "FreeRTOS.h"
#include "board_i2c.h"
#include "camera_uvc.h"
#include "cy_syslib.h"
#include "dvp.h"
#include "edgeist_camera.h"
#include "ov7675.h"
#include "task.h"

#define DVP_WIDTH 320U
#define DVP_HEIGHT 240U
#define DVP_BYTES_PER_PIXEL 2U
#define DVP_CLOCK_DIVIDER 4U /* CLKRC: internal clock XCLK x 4 / 5 */
#define FIRST_FRAME_MS 3000U

#ifndef BOARD_CAMERA_TEST_PATTERN
#define BOARD_CAMERA_TEST_PATTERN 0
#endif
#define PATTERN_FPS 5U

typedef enum {
    CAMERA_NONE = 0,
    CAMERA_DVP,
    CAMERA_USB,
    CAMERA_PATTERN,
} camera_t;

static camera_t g_camera;
static unsigned g_out_width;
static unsigned g_out_height;

static void delay_us(uint32_t microseconds)
{
    Cy_SysLib_Delay((microseconds + 999U) / 1000U);
}

/* --- The OV7675 at the camera connector -------------------------------------------------------------- */
static int dvp_start(void)
{
    if (board_i2c_init(BOARD_I2C_CAMERA) != 0) {
        printf("Camera: the control bus of the camera connector does not start\r\n");
        return -1;
    }
    board_dvp_power_on();
    sensor_i2c_t device;
    board_i2c_device(&device, BOARD_I2C_CAMERA, OV7675_ADDRESS);
    uint16_t id = 0;
    if (ov7675_identify(&device, &id) != 0) {
        board_dvp_power_off();
        printf("Camera: no OV7675 at the camera connector\r\n");
        return -1;
    }
    if (ov7675_init(&device, OV7675_QVGA, DVP_CLOCK_DIVIDER, delay_us) != 0) {
        board_dvp_power_off();
        printf("Camera: the camera at the camera connector (ID %04x) is no OV7675 or does not take its settings\r\n", id);
        return -1;
    }
    if (board_dvp_start(DVP_WIDTH, DVP_HEIGHT, DVP_BYTES_PER_PIXEL) != 0) {
        board_dvp_power_off();
        printf("Camera: no memory for two frames of %u x %u pixels\r\n", DVP_WIDTH, DVP_HEIGHT);
        return -1;
    }
    /* The first two frames: does the capture work, at which rate? */
    const uint8_t* pixels = NULL;
    uint32_t first = 0;
    uint32_t second = 0;
    if (board_dvp_take(&pixels, FIRST_FRAME_MS, &first) != 1) {
        board_dvp_stats_t stats;
        board_dvp_stats(&stats);
        board_dvp_power_off();
        printf("Camera: the OV7675 (ID %04x) at the camera connector sends no complete frame within %u ms: %lu begun, %lu broken, %lu of %u "
               "lines in the last, DMA status %lu\r\n",
            id, FIRST_FRAME_MS, (unsigned long)stats.vsyncs, (unsigned long)stats.broken, (unsigned long)stats.lines, DVP_HEIGHT,
            (unsigned long)stats.dma_status);
        return -1;
    }
    board_dvp_release();
    const TickType_t start = xTaskGetTickCount();
    if (board_dvp_take(&pixels, FIRST_FRAME_MS, &second) == 1) {
        board_dvp_release();
    }
    const uint32_t elapsed_ms = (uint32_t)((xTaskGetTickCount() - start) * portTICK_PERIOD_MS);
    const uint32_t centi_fps = second > first && elapsed_ms > 0U ? (second - first) * 100000U / elapsed_ms : 0U;
    printf("Camera: OV7675 (ID %04x) at the camera connector (DVP): RGB565 %ux%u, %lu.%02lu frames/s, scaled to %ux%u\r\n", id, DVP_WIDTH,
        DVP_HEIGHT, (unsigned long)(centi_fps / 100U), (unsigned long)(centi_fps % 100U), g_out_width, g_out_height);
    return 0;
}

static int dvp_frame(uint8_t* rgb, uint32_t timeout_ms, uint32_t* sequence)
{
    const uint8_t* pixels = NULL;
    const int got = board_dvp_take(&pixels, timeout_ms, sequence);
    if (got != 1) {
        return got;
    }
    /* The part of the frame with the aspect ratio of the output, from the middle. */
    unsigned crop_width = DVP_WIDTH;
    unsigned crop_height = DVP_HEIGHT;
    if ((uint32_t)DVP_WIDTH * g_out_height > (uint32_t)g_out_width * DVP_HEIGHT) {
        crop_width = (unsigned)((uint32_t)DVP_HEIGHT * g_out_width / g_out_height);
    } else {
        crop_height = (unsigned)((uint32_t)DVP_WIDTH * g_out_height / g_out_width);
    }
    const unsigned x0 = (DVP_WIDTH - crop_width) / 2U;
    const unsigned y0 = (DVP_HEIGHT - crop_height) / 2U;
    for (unsigned y = 0; y < g_out_height; ++y) {
        const uint8_t* row = &pixels[(uint32_t)(y0 + y * crop_height / g_out_height) * DVP_WIDTH * DVP_BYTES_PER_PIXEL];
        uint8_t* out = &rgb[(uint32_t)y * g_out_width * 3U];
        for (unsigned x = 0; x < g_out_width; ++x) {
            /* RGB565, the first byte red and the upper green bits: RRRRRGGG GGGBBBBB. */
            const uint8_t* pixel = &row[(x0 + x * crop_width / g_out_width) * DVP_BYTES_PER_PIXEL];
            const unsigned red = pixel[0] >> 3U;
            const unsigned green = ((pixel[0] & 7U) << 3U) | (pixel[1] >> 5U);
            const unsigned blue = pixel[1] & 31U;
            out[3U * x] = (uint8_t)((red << 3U) | (red >> 2U));
            out[3U * x + 1U] = (uint8_t)((green << 2U) | (green >> 4U));
            out[3U * x + 2U] = (uint8_t)((blue << 3U) | (blue >> 2U));
        }
    }
    board_dvp_release();
    return 1;
}

/* --- The test pattern (EDGEIST_BOARD_CAMERA_TEST_PATTERN) -------------------------------------------- */
static TickType_t g_pattern_next;
static uint32_t g_pattern_frames;

/* Eight colour bars that move to the left by an eighth of their width per frame, darker towards
   the bottom. */
static void pattern_draw(uint8_t* rgb, uint32_t frame)
{
    static const uint8_t k_bars[8][3] = {
        { 255, 255, 255 }, { 255, 255, 0 }, { 0, 255, 255 }, { 0, 255, 0 }, { 255, 0, 255 }, { 255, 0, 0 }, { 0, 0, 255 }, { 0, 0, 0 },
    };
    const unsigned bar_width = g_out_width / 8U > 0U ? g_out_width / 8U : 1U;
    const unsigned shift = (unsigned)(frame * bar_width / 8U);
    for (unsigned y = 0; y < g_out_height; ++y) {
        const unsigned level = 255U - 128U * y / g_out_height;
        uint8_t* out = &rgb[(uint32_t)y * g_out_width * 3U];
        for (unsigned x = 0; x < g_out_width; ++x) {
            const uint8_t* colour = k_bars[((x + shift) / bar_width) % 8U];
            for (unsigned c = 0; c < 3U; ++c) {
                out[3U * x + c] = (uint8_t)(colour[c] * level / 255U);
            }
        }
    }
}

static int pattern_frame(uint8_t* rgb, uint32_t timeout_ms, uint32_t* sequence)
{
    const TickType_t now = xTaskGetTickCount();
    if ((int32_t)(g_pattern_next - now) > 0) {
        const TickType_t wait = g_pattern_next - now;
        if (wait > pdMS_TO_TICKS(timeout_ms)) {
            vTaskDelay(pdMS_TO_TICKS(timeout_ms));
            return 0;
        }
        vTaskDelay(wait);
        g_pattern_next += pdMS_TO_TICKS(1000U / PATTERN_FPS);
    } else {
        g_pattern_next = now + pdMS_TO_TICKS(1000U / PATTERN_FPS); /* the application was slower */
    }
    pattern_draw(rgb, g_pattern_frames);
    *sequence = ++g_pattern_frames;
    return 1;
}

/* --- edgeist_camera.h ------------------------------------------------------------------------------------ */
int board_camera_start(unsigned width, unsigned height, unsigned fps)
{
    g_out_width = width;
    g_out_height = height;
    if (dvp_start() == 0) {
        g_camera = CAMERA_DVP;
        return 0;
    }
    if (uvc_camera_start(width, height, fps) == 0) {
        g_camera = CAMERA_USB;
        return 0;
    }
    if (BOARD_CAMERA_TEST_PATTERN) {
        g_camera = CAMERA_PATTERN;
        g_pattern_next = xTaskGetTickCount();
        g_pattern_frames = 0U;
        printf("Camera: no camera; a moving test pattern of %ux%u instead, %u frames/s (EDGEIST_BOARD_CAMERA_TEST_PATTERN)\r\n", width, height,
            PATTERN_FPS);
        return 0;
    }
    g_camera = CAMERA_NONE;
    return -1;
}

int board_camera_frame(uint8_t* rgb, uint32_t timeout_ms, uint32_t* sequence)
{
    switch (g_camera) {
    case CAMERA_DVP:
        return dvp_frame(rgb, timeout_ms, sequence);
    case CAMERA_USB:
        return uvc_camera_frame(rgb, timeout_ms, sequence);
    case CAMERA_PATTERN:
        return pattern_frame(rgb, timeout_ms, sequence);
    default:
        return -1;
    }
}

void board_camera_stop(void)
{
    if (g_camera == CAMERA_DVP) {
        board_dvp_power_off();
    } else if (g_camera == CAMERA_USB) {
        uvc_camera_stop();
    }
    g_camera = CAMERA_NONE;
}

const char* board_camera_name(void)
{
    switch (g_camera) {
    case CAMERA_DVP:
        return "ov7675";
    case CAMERA_USB:
        return uvc_camera_name();
    case CAMERA_PATTERN:
        return "test-pattern";
    default:
        return "";
    }
}
