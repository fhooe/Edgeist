/* FRDM-MCXN947: camera capture through the SmartDMA (dvp.h). Written by hand on the register
 * definitions of the SDK device header; the use of NXP's camera firmware follows Zephyr's driver
 * drivers/video/video_mcux_smartdma.c (Apache-2.0) and NXP's application note AN14191.
 *
 * The SmartDMA (EZH) is a small processor that reads the eight data pins in one cycle. It runs NXP's
 * camera firmware (drivers/mcuxsdk/smartdma/fsl_smartdma_fw.c, BSD-3-Clause), which must lie at the
 * start of SRAMX (0x04000000): it jumps to absolute addresses. Its program "Div16FrameQVGA" stores
 * a QVGA frame in 16 parts of 15 lines (RGB565, the bytes in the order they come) and raises an
 * interrupt after each part; it writes the number of the part (0..15) to *p_stripe_index. Two parts
 * go into one buffer of 30 lines, p_buffer_ping_pong; the firmware takes the address of the next
 * buffer after the first part's interrupt and before the second's (Zephyr's driver relies on this).
 * Here the "buffers" are the 30-line chunks of a whole frame buffer: after the first part of a chunk
 * the interrupt points the firmware at the next chunk, and after part 14 at the first chunk of the
 * next frame, in the other frame buffer unless that one is being read (then the frame is filled
 * again and the finished one dropped). After part 15 the frame is complete if all its parts came in
 * order.
 *
 * VSYNC, HSYNC (HREF) and PCLK reach the SmartDMA through the INPUTMUX (inputs 0, 1, 2, which take
 * GPIO pins P0_1..P0_15). The firmware's parameters are passed through ARM2EZH (4-byte aligned:
 * bit 1 lets the firmware interrupt the CPU).
 *
 * NOT TESTED ON THE BOARD (2026-11-23: no camera connected; see the README). The CPU core has no
 * data cache, so the frame buffers need no cache maintenance. */
#include "dvp.h"

#include <stdlib.h>
#include <string.h>

#include "board_hal.h"
#include "edgeist_board.h"
#include "fsl_smartdma_fw.h"

#define WIDTH 320U
#define HEIGHT 240U
#define BYTES_PER_PIXEL 2U
#define LINE_BYTES (WIDTH * BYTES_PER_PIXEL)
#define FRAME_BYTES (LINE_BYTES * HEIGHT)
#define PARTS 16U /* per frame, 15 lines each */
#define CHUNK_BYTES (2U * (HEIGHT / PARTS) * LINE_BYTES) /* two parts: one buffer of the firmware */

#define SMARTDMA_KEY 0xC0DE0000U /* CTRL is written with this key (NXP's driver) */
#define SMARTDMA_START 0x1U
#define SMARTDMA_GPISYNCH 0x10U /* synchronise the GPIO inputs */
#define ARM2EZH_INTERRUPT 0x2U
#define IRQ_PRIORITY 1U

#define XCLK_DIVIDER 12U /* main clock 150 MHz / 12 = 12.5 MHz */
#define VSYNC_PIN 4U /* P0_4 */
#define HSYNC_PIN 11U /* P0_11 */
#define PCLK_PIN 5U /* P0_5 */
#define RESET_PIN 19U /* P1_19, low active */
#define PWDN_PIN 18U /* P1_18, high: power down */

/* The SmartDMA interrupt (called by SMARTDMA_IRQHandler() of fsl_smartdma_fw.c). */
void SMARTDMA_HandleIRQ(void);

typedef struct {
    PORT_Type* port;
    uint8_t pin;
} pin_t;

/* D0..D7: SmartDMA inputs PIO0..PIO7 (ALT7). */
static const pin_t k_data_pins[8] = {
    { PORT3, 0U }, { PORT3, 1U }, { PORT3, 2U }, { PORT3, 3U }, { PORT3, 4U }, { PORT3, 5U }, { PORT1, 10U }, { PORT1, 11U },
};

static uint8_t* g_frames[2];
static int g_smartdma_on;
static smartdma_camera_param_t g_params __attribute__((aligned(4)));
static uint32_t g_smartdma_stack[64] __attribute__((aligned(32))); /* as Zephyr's driver; NXP: at least 64 bytes */

/* State of the interrupt, read by board_dvp_take() with the interrupts off. */
static volatile uint32_t g_part; /* written by the firmware: the part just stored */
static volatile unsigned g_writing; /* buffer being filled */
static volatile unsigned g_next; /* buffer of the next frame */
static volatile int g_frame_ok;
static volatile uint32_t g_expected;
static volatile int g_newest = -1; /* buffer of the newest complete frame */
static volatile int g_taking = -1; /* buffer taken by board_dvp_take() */
static volatile uint32_t g_sequence;
static volatile uint32_t g_interrupts;
static volatile uint32_t g_complete;
static volatile uint32_t g_broken;
static uint32_t g_returned;

static void delay_ms(uint32_t milliseconds)
{
    const uint32_t start = board_millis();
    while (board_millis() - start <= milliseconds) {
    }
}

static void set_pin(PORT_Type* port, uint32_t pin, uint32_t mux)
{
    port->PCR[pin] = PORT_PCR_MUX(mux) | PORT_PCR_IBE_MASK;
}

/* --- Power and XCLK ------------------------------------------------------------------------------------ */
void board_dvp_power_on(void)
{
    CLOCK_EnableClock(kCLOCK_Port0);
    CLOCK_EnableClock(kCLOCK_Port1);
    CLOCK_EnableClock(kCLOCK_Port2);
    CLOCK_EnableClock(kCLOCK_Port3);
    CLOCK_EnableClock(kCLOCK_Gpio1);
    const gpio_pin_config_t low = { kGPIO_DigitalOutput, 0U };
    GPIO_PinInit(GPIO1, PWDN_PIN, &low); /* powered */
    GPIO_PinInit(GPIO1, RESET_PIN, &low); /* in reset */
    set_pin(PORT1, PWDN_PIN, 0U);
    set_pin(PORT1, RESET_PIN, 0U);

    CLOCK_SetClkDiv(kCLOCK_DivClkOut, XCLK_DIVIDER);
    CLOCK_AttachClk(kMAIN_CLK_to_CLKOUT);
    set_pin(PORT2, 2U, 1U); /* P2_2: CLKOUT */

    /* A reset pulse with the clock running; the camera answers 1 ms after it. */
    delay_ms(1U);
    GPIO_PinWrite(GPIO1, RESET_PIN, 1U);
    delay_ms(5U);
}

void board_dvp_power_off(void)
{
    NVIC_DisableIRQ(SMARTDMA_IRQn);
    if (g_smartdma_on) {
        RESET_PeripheralReset(kSMART_DMA_RST_SHIFT_RSTn); /* stops the firmware */
        SMARTDMA0->CTRL = SMARTDMA_KEY | SMARTDMA_GPISYNCH;
        g_smartdma_on = 0;
    }
    CLOCK_AttachClk(kNONE_to_CLKOUT);
    GPIO_PinWrite(GPIO1, PWDN_PIN, 1U);
}

/* --- Capture --------------------------------------------------------------------------------------------- */
void SMARTDMA_HandleIRQ(void)
{
    g_interrupts = g_interrupts + 1U;
    const uint32_t part = g_part % PARTS;
    if (part != g_expected) {
        g_frame_ok = 0; /* a part is missing or came out of order */
    }
    g_expected = (part + 1U) % PARTS;
    if ((part & 1U) == 0U) {
        /* First part of a chunk: the firmware takes the next chunk's address before the second. */
        const uint32_t chunk = part / 2U + 1U;
        if (chunk < PARTS / 2U) {
            g_params.p_buffer_ping_pong = (uint32_t*)(void*)(g_frames[g_writing] + chunk * CHUNK_BYTES);
        } else {
            const unsigned other = g_writing ^ 1U;
            if (g_taking == (int)other) {
                g_next = g_writing; /* the other one is being read: fill this one again */
            } else {
                g_next = other;
                if (g_newest == (int)other) {
                    g_newest = -1; /* to be overwritten: no longer for board_dvp_take() */
                }
            }
            g_params.p_buffer_ping_pong = (uint32_t*)(void*)g_frames[g_next];
        }
    } else if (part == PARTS - 1U) {
        if (!g_frame_ok) {
            g_broken = g_broken + 1U;
        } else {
            g_complete = g_complete + 1U;
            if (g_next != g_writing) {
                g_newest = (int)g_writing;
                g_sequence = g_sequence + 1U;
            }
        }
        g_writing = g_next;
        g_frame_ok = 1;
    }
}

int board_dvp_start(unsigned width, unsigned height, unsigned bytes_per_pixel)
{
    if (width != WIDTH || height != HEIGHT || bytes_per_pixel != BYTES_PER_PIXEL) {
        return -1;
    }
    for (unsigned i = 0; i < 2U; ++i) {
        if (g_frames[i] == NULL) {
            g_frames[i] = (uint8_t*)malloc(FRAME_BYTES);
            if (g_frames[i] == NULL) {
                return -1;
            }
        }
    }
    NVIC_DisableIRQ(SMARTDMA_IRQn);
    g_part = 0U;
    g_writing = 0U;
    g_next = 0U;
    g_frame_ok = 1;
    g_expected = 0U;
    g_newest = -1;
    g_taking = -1;
    g_sequence = 0U;
    g_interrupts = 0U;
    g_complete = 0U;
    g_broken = 0U;
    g_returned = 0U;

    /* The SmartDMA and its firmware at the start of SRAMX. */
    CLOCK_EnableClock(kCLOCK_Smartdma);
    RESET_PeripheralReset(kSMART_DMA_RST_SHIFT_RSTn);
    (void)memcpy((void*)SMARTDMA_CAMERA_MEM_ADDR, s_smartdmaCameraFirmware, s_smartdmaCameraFirmwareSize);
    SMARTDMA0->CTRL = SMARTDMA_KEY | SMARTDMA_GPISYNCH;
    g_smartdma_on = 1;

    /* Pins: D0..D7 to the SmartDMA, VSYNC/HSYNC/PCLK as GPIO inputs to the INPUTMUX. */
    for (unsigned i = 0; i < 8U; ++i) {
        set_pin(k_data_pins[i].port, k_data_pins[i].pin, 7U);
    }
    set_pin(PORT0, VSYNC_PIN, 0U);
    set_pin(PORT0, HSYNC_PIN, 0U);
    set_pin(PORT0, PCLK_PIN, 0U);
    CLOCK_EnableClock(kCLOCK_InputMux0);
    INPUTMUX0->SMARTDMAARCHB_INMUX[0] = INPUTMUX_INPUTMUX_SMARTDMA_SMARTDMAARCHB_INMUX_INP(VSYNC_PIN);
    INPUTMUX0->SMARTDMAARCHB_INMUX[1] = INPUTMUX_INPUTMUX_SMARTDMA_SMARTDMAARCHB_INMUX_INP(HSYNC_PIN);
    INPUTMUX0->SMARTDMAARCHB_INMUX[2] = INPUTMUX_INPUTMUX_SMARTDMA_SMARTDMAARCHB_INMUX_INP(PCLK_PIN);
    CLOCK_DisableClock(kCLOCK_InputMux0); /* needed only to change the routing (Zephyr's driver) */

    g_params.smartdma_stack = g_smartdma_stack;
    g_params.p_buffer = NULL; /* not used by this program (Zephyr's driver leaves it 0 too) */
    g_params.p_stripe_index = (uint32_t*)(uintptr_t)&g_part;
    g_params.p_buffer_ping_pong = (uint32_t*)(void*)g_frames[0];

    NVIC_SetPriority(SMARTDMA_IRQn, IRQ_PRIORITY);
    NVIC_ClearPendingIRQ(SMARTDMA_IRQn);
    NVIC_EnableIRQ(SMARTDMA_IRQn);
    const volatile uint32_t* programs = (const volatile uint32_t*)SMARTDMA_CAMERA_MEM_ADDR; /* the firmware's table */
    SMARTDMA0->ARM2EZH = (uint32_t)(uintptr_t)&g_params | ARM2EZH_INTERRUPT;
    SMARTDMA0->BOOTADR = programs[kSMARTDMA_CameraDiv16FrameQVGA];
    SMARTDMA0->CTRL = SMARTDMA_KEY | SMARTDMA_GPISYNCH | SMARTDMA_START;
    return 0;
}

int board_dvp_take(const uint8_t** pixels, uint32_t timeout_ms, uint32_t* sequence)
{
    const uint32_t start = board_millis();
    int buffer = -1;
    uint32_t taken = 0;
    for (;;) {
        __disable_irq();
        const int newest = g_newest;
        const uint32_t frames = g_sequence;
        if (newest >= 0 && frames != g_returned) {
            g_taking = newest;
            buffer = newest;
            taken = frames;
        }
        __enable_irq();
        if (buffer >= 0) {
            break;
        }
        if (board_millis() - start >= timeout_ms) {
            return 0;
        }
    }
    g_returned = taken;
    *pixels = g_frames[buffer];
    if (sequence != NULL) {
        *sequence = taken;
    }
    return 1;
}

void board_dvp_release(void)
{
    __disable_irq();
    g_taking = -1;
    __enable_irq();
}

void board_dvp_stats(board_dvp_stats_t* stats)
{
    stats->interrupts = g_interrupts;
    stats->complete = g_complete;
    stats->broken = g_broken;
    stats->last_part = g_part;
}
