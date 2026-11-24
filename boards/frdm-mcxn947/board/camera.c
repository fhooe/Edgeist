/* FRDM-MCXN947: edgeist_camera.h on an OV7675 module (Arducam 0.3 MP, the one in the box of the PSOC
 * Edge E84 AI Kit). Hardware abstraction, no Edgeist code. Written by hand.
 *
 * The camera is wired as dvp.h describes (NXP's variant that keeps the Ethernet). board_camera_start()
 * asks for the OV7675 on its control bus (LP_FLEXCOMM7 as I2C, 100 kHz, P3_8 SDA / P3_7 SCL) and sets
 * it up with the common driver (boards/common/drivers/ov7675): QVGA RGB565, internal clock
 * XCLK 12.5 MHz x 4 / 8 = 6.25 MHz (CLKRC 7: the PCLK of Zephyr's settings for this camera on this
 * board), COM10 0x20 as Zephyr's driver; the SmartDMA (dvp.c) captures the frames into two buffers,
 * and board_camera_frame() converts the newest one to RGB, scaled to the requested size and cut from
 * the middle to its aspect ratio (nearest pixel), as on the PSOC Edge E84 AI Kit.
 *
 * NOT TESTED ON THE BOARD (2026-11-23: no camera connected; see the README). */
#include <stdio.h>

#include "board_hal.h"
#include "board_lpi2c.h"
#include "dvp.h"
#include "edgeist_board.h"
#include "edgeist_camera.h"
#include "ov7675.h"

#define DVP_WIDTH 320U
#define DVP_HEIGHT 240U
#define DVP_BYTES_PER_PIXEL 2U
#define OV7675_CLOCK_DIVIDER 7U /* CLKRC: internal clock XCLK x 4 / 8 */
#define FIRST_FRAME_MS 3000U
#define SCCB_SDA_PIN 8U /* P3_8: FC7_P0 (ALT3) */
#define SCCB_SCL_PIN 7U /* P3_7: FC7_P1 (ALT3) */

static board_lpi2c_device_t g_sccb = { LPI2C7, OV7675_ADDRESS };
static sensor_i2c_t g_device;
static int g_running;
static unsigned g_out_width;
static unsigned g_out_height;

static void delay_us(uint32_t microseconds)
{
    const uint32_t milliseconds = (microseconds + 999U) / 1000U;
    const uint32_t start = board_millis();
    while (board_millis() - start <= milliseconds) {
    }
}

/* The camera's control bus: open drain with the pins' pull-ups. */
static int control_bus_start(void)
{
    CLOCK_EnableClock(kCLOCK_Port3);
    const uint32_t pcr = PORT_PCR_MUX(3U) | PORT_PCR_IBE_MASK | PORT_PCR_ODE_MASK | PORT_PCR_PE_MASK | PORT_PCR_PS_MASK;
    PORT3->PCR[SCCB_SDA_PIN] = pcr;
    PORT3->PCR[SCCB_SCL_PIN] = pcr;
    if (board_lpi2c_init(7U, LPI2C7) != 0) {
        return -1;
    }
    board_lpi2c_device(&g_device, &g_sccb);
    return 0;
}

static void fail(void)
{
    board_dvp_power_off();
    g_running = 0;
}

int board_camera_start(unsigned width, unsigned height, unsigned fps)
{
    (void)fps; /* the rate follows from the camera's clock (CLKRC) */
    g_out_width = width;
    g_out_height = height;
    if (width == 0U || height == 0U) {
        return -1;
    }
    board_dvp_power_on();
    if (control_bus_start() != 0) {
        fail();
        printf("Camera: the control bus of the camera (LP_FLEXCOMM7 as I2C) does not start\r\n");
        return -1;
    }
    uint16_t id = 0;
    if (ov7675_identify(&g_device, &id) != 0) {
        fail();
        printf("Camera: no OV7675 on the camera's control bus (SDA P3_8 = TP16, SCL P3_7 = TP18; wiring in the README)\r\n");
        return -1;
    }
    if (ov7675_init(&g_device, OV7675_QVGA, OV7675_CLOCK_DIVIDER, delay_us) != 0 || ov7675_set_pclk_reverse(&g_device, 0) != 0) {
        fail();
        printf("Camera: the camera (ID %04x) is no OV7675 or does not take its settings\r\n", id);
        return -1;
    }
    if (board_dvp_start(DVP_WIDTH, DVP_HEIGHT, DVP_BYTES_PER_PIXEL) != 0) {
        fail();
        printf("Camera: no memory for two frames of %u x %u pixels (2 x %u bytes)\r\n", DVP_WIDTH, DVP_HEIGHT,
            DVP_WIDTH * DVP_HEIGHT * DVP_BYTES_PER_PIXEL);
        return -1;
    }
    /* The first two frames: does the capture work, at which rate? */
    const uint8_t* pixels = NULL;
    uint32_t first = 0;
    uint32_t second = 0;
    if (board_dvp_take(&pixels, FIRST_FRAME_MS, &first) != 1) {
        board_dvp_stats_t stats;
        board_dvp_stats(&stats);
        fail();
        printf("Camera: the OV7675 (ID %04x) sends no complete frame within %u ms: %lu parts stored, %lu frames whole, %lu broken, "
               "last part %lu\r\n",
            id, FIRST_FRAME_MS, (unsigned long)stats.interrupts, (unsigned long)stats.complete, (unsigned long)stats.broken,
            (unsigned long)stats.last_part);
        return -1;
    }
    board_dvp_release();
    const uint32_t start = board_millis();
    if (board_dvp_take(&pixels, FIRST_FRAME_MS, &second) == 1) {
        board_dvp_release();
    }
    const uint32_t elapsed_ms = board_millis() - start;
    const uint32_t centi_fps = second > first && elapsed_ms > 0U ? (second - first) * 100000U / elapsed_ms : 0U;
    g_running = 1;
    printf("Camera: OV7675 (ID %04x) through the SmartDMA: RGB565 %ux%u, %lu.%02lu frames/s, scaled to %ux%u\r\n", id, DVP_WIDTH, DVP_HEIGHT,
        (unsigned long)(centi_fps / 100U), (unsigned long)(centi_fps % 100U), g_out_width, g_out_height);
    return 0;
}

int board_camera_frame(uint8_t* rgb, uint32_t timeout_ms, uint32_t* sequence)
{
    if (!g_running) {
        return -1;
    }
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
            /* RGB565 as the camera sends it, the first byte red and the upper green bits: RRRRRGGG GGGBBBBB. */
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

void board_camera_stop(void)
{
    if (g_running) {
        fail();
    }
}

const char* board_camera_name(void)
{
    return g_running ? "ov7675" : "";
}
