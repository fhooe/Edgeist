/* PSOC Edge E84 AI Kit: capture from the DVP camera connector (dvp.h). Written by hand on the PDL;
 * the hardware path follows the kit's BSP and Infineon's camera-dvp-ov7675 library (Apache-2.0),
 * since the chip has no camera interface of its own:
 *
 *  - XCLK: counter 4 of TCPWM0 as PWM of two counts, clocked by the fractional divider 1 of
 *    peripheral clock group 1 (CLK_HF10 100 MHz / 4.15625 = 24.06 MHz): 12.03 MHz on its
 *    complementary line output, P17.4.
 *  - Pixels: PCLK (P11.1) is a trigger input of the chip; the trigger multiplexer passes it (as a
 *    level) to channel 0 of DataWire 0, a DMA controller of the Cortex-M33's subsystem. Each pulse
 *    makes the channel read the input register of port 16 (D0..D7 in its low byte) and write that
 *    byte into the frame buffer. One descriptor is one line (2D: 160 bytes x line / 160), after
 *    which the channel disables itself.
 *  - Lines and frames: HREF falls at the end of every line; its interrupt points the descriptor at
 *    the next line and enables the channel again, during the horizontal blanking. VSYNC falls
 *    before the first line of a frame; its interrupt closes the frame (complete if every line came
 *    whole), switches the buffers and arms the first line. Both pins raise the interrupt of port 17.
 *    Infineon's driver lets DataWire 0 fill two line buffers and copies each line through the AXI
 *    DMA into the frame; here DataWire 0 writes into the frame buffer directly.
 *  DataWire 0's bus master keeps the settings the boot firmware gave it: setting it from the starter
 *  (its register set on the system side) stopped the starter. Whether its writes reach the SoCMEM
 *  like this is not verified yet: on 2026-11-22 no OV7675 was connected. board_dvp_stats() reports
 *  the DMA channel's status for that case. The CPU never writes the frame buffers: they are cleaned
 *  out of the D-cache once and invalidated before each frame is read. */
#include "dvp.h"

#include <stdlib.h>

#include "FreeRTOS.h"
#include "cy_dma.h"
#include "cy_gpio.h"
#include "cy_sysclk.h"
#include "cy_sysint.h"
#include "cy_syslib.h"
#include "cy_tcpwm_pwm.h"
#include "cy_trigmux.h"
#include "semphr.h"
#include "task.h"

#define DATA_PORT GPIO_PRT16
#define PCLK_PORT GPIO_PRT11
#define PCLK_PIN 1U
#define SYNC_PORT GPIO_PRT17
#define VSYNC_PIN 2U
#define HREF_PIN 3U
#define XCLK_PIN 4U
#define RESET_PIN 5U
#define PWDN_PIN 7U
#define SYNC_IRQ ioss_interrupts_gpio_17_IRQn
#define SYNC_IRQ_PRIORITY 1U /* the highest that may use FreeRTOS: each line is armed in the blanking */

#define XCLK_TCPWM TCPWM0
#define XCLK_COUNTER 4U
#define XCLK_DIVIDER 1U
#define CLOCK_GROUP ((1UL << PERI_PCLK_GR_NUM_Pos) | (0UL << PERI_PCLK_INST_NUM_Pos)) /* PERI0, group 1 */

#define DMA DW0
#define DMA_CHANNEL 0U
#define DMA_X_COUNT 160U
#define CACHE_LINE 32U

static uint8_t* g_memory[2];
static uint8_t* g_frames[2]; /* 32-byte aligned in g_memory */
static uint32_t g_frame_bytes;
static uint32_t g_line_bytes;
static unsigned g_lines;
static cy_stc_dma_descriptor_t g_descriptor __attribute__((aligned(CACHE_LINE)));
static SemaphoreHandle_t g_ready;

/* State of the interrupt, read by the task in critical sections. */
static volatile unsigned g_writing; /* buffer being filled */
static volatile unsigned g_line; /* lines of the frame done */
static volatile int g_armed; /* a line is armed */
static volatile int g_short; /* a line of this frame came short */
static volatile int g_in_frame; /* a VSYNC came, the lines count */
static volatile int g_newest = -1; /* buffer of the newest complete frame */
static volatile int g_taking = -1; /* buffer taken by board_dvp_take() */
static volatile uint32_t g_sequence;
static volatile uint32_t g_vsyncs;
static volatile uint32_t g_complete;
static volatile uint32_t g_broken;
static volatile uint32_t g_last_lines;
static uint32_t g_returned;

/* --- Power and XCLK -------------------------------------------------------------------------------- */
void board_dvp_power_on(void)
{
    Cy_GPIO_Pin_FastInit(SYNC_PORT, PWDN_PIN, CY_GPIO_DM_STRONG_IN_OFF, 0U, HSIOM_SEL_GPIO);
    Cy_GPIO_Pin_FastInit(SYNC_PORT, RESET_PIN, CY_GPIO_DM_STRONG_IN_OFF, 0U, HSIOM_SEL_GPIO);

    Cy_SysClk_PeriGroupSlaveInit(CY_MMIO_TCPWM0_PERI_NR, CY_MMIO_TCPWM0_GROUP_NR, CY_MMIO_TCPWM0_SLAVE_NR, CY_MMIO_TCPWM0_CLK_HF_NR);
    Cy_SysClk_PeriPclkDisableDivider((en_clk_dst_t)CLOCK_GROUP, CY_SYSCLK_DIV_16_5_BIT, XCLK_DIVIDER);
    Cy_SysClk_PeriPclkSetFracDivider((en_clk_dst_t)CLOCK_GROUP, CY_SYSCLK_DIV_16_5_BIT, XCLK_DIVIDER, 3U, 5U); /* 4 + 5/32 */
    Cy_SysClk_PeriPclkEnableDivider((en_clk_dst_t)CLOCK_GROUP, CY_SYSCLK_DIV_16_5_BIT, XCLK_DIVIDER);
    Cy_SysClk_PeriPclkAssignDivider(PCLK_TCPWM0_CLOCK_COUNTER_EN4, CY_SYSCLK_DIV_16_5_BIT, XCLK_DIVIDER);
    static const cy_stc_tcpwm_pwm_config_t k_xclk = {
        .pwmMode = CY_TCPWM_PWM_MODE_PWM,
        .clockPrescaler = CY_TCPWM_PWM_PRESCALER_DIVBY_1,
        .pwmAlignment = CY_TCPWM_PWM_LEFT_ALIGN,
        .runMode = CY_TCPWM_PWM_CONTINUOUS,
        .period0 = 1U,
        .compare0 = 1U,
        .period1 = 32768U,
        .compare1 = 16384U,
        .killMode = CY_TCPWM_PWM_STOP_ON_KILL,
        .swapInputMode = CY_TCPWM_INPUT_LEVEL,
        .swapInput = CY_TCPWM_INPUT_0,
        .reloadInputMode = CY_TCPWM_INPUT_LEVEL,
        .reloadInput = CY_TCPWM_INPUT_0,
        .startInputMode = CY_TCPWM_INPUT_LEVEL,
        .startInput = CY_TCPWM_INPUT_0,
        .killInputMode = CY_TCPWM_INPUT_LEVEL,
        .killInput = CY_TCPWM_INPUT_0,
        .countInputMode = CY_TCPWM_INPUT_LEVEL,
        .countInput = CY_TCPWM_INPUT_1, /* count every clock */
        .compare0MatchUp = true,
        .compare1MatchUp = true,
        .kill1InputMode = CY_TCPWM_INPUT_LEVEL,
        .kill1Input = CY_TCPWM_INPUT_0,
        .pwmOnDisable = CY_TCPWM_PWM_OUTPUT_HIGHZ,
        .trigger0Event = CY_TCPWM_CNT_TRIGGER_ON_DISABLED,
        .trigger1Event = CY_TCPWM_CNT_TRIGGER_ON_DISABLED,
        .line_out_sel = CY_TCPWM_OUTPUT_PWM_SIGNAL,
        .linecompl_out_sel = CY_TCPWM_OUTPUT_INVERTED_PWM_SIGNAL,
        .line_out_sel_buff = CY_TCPWM_OUTPUT_PWM_SIGNAL,
        .linecompl_out_sel_buff = CY_TCPWM_OUTPUT_INVERTED_PWM_SIGNAL,
    };
    (void)Cy_TCPWM_PWM_Init(XCLK_TCPWM, XCLK_COUNTER, &k_xclk);
    Cy_TCPWM_PWM_Enable(XCLK_TCPWM, XCLK_COUNTER);
    Cy_TCPWM_TriggerStart_Single(XCLK_TCPWM, XCLK_COUNTER);
    Cy_GPIO_Pin_FastInit(SYNC_PORT, XCLK_PIN, CY_GPIO_DM_STRONG_IN_OFF, 0U, P17_4_TCPWM0_LINE_COMPL4);

    /* A reset pulse with the clock running; the camera answers 1 ms after it. */
    Cy_SysLib_Delay(1U);
    Cy_GPIO_Write(SYNC_PORT, RESET_PIN, 1U);
    Cy_SysLib_Delay(5U);
}

void board_dvp_power_off(void)
{
    NVIC_DisableIRQ(SYNC_IRQ);
    Cy_GPIO_SetInterruptMask(SYNC_PORT, VSYNC_PIN, 0U);
    Cy_GPIO_SetInterruptMask(SYNC_PORT, HREF_PIN, 0U);
    Cy_DMA_Channel_Disable(DMA, DMA_CHANNEL);
    Cy_TCPWM_PWM_Disable(XCLK_TCPWM, XCLK_COUNTER);
    Cy_GPIO_Write(SYNC_PORT, PWDN_PIN, 1U);
    g_armed = 0;
}

/* --- Capture ------------------------------------------------------------------------------------------ */
static void arm_line(unsigned line)
{
    Cy_DMA_Channel_Disable(DMA, DMA_CHANNEL);
    Cy_DMA_Descriptor_SetDstAddress(&g_descriptor, &g_frames[g_writing][(uint32_t)line * g_line_bytes]);
    SCB_CleanDCache_by_Addr((volatile void*)&g_descriptor, (int32_t)CACHE_LINE);
    Cy_DMA_Channel_SetDescriptor(DMA, DMA_CHANNEL, &g_descriptor); /* also back to its first byte */
    Cy_DMA_Channel_Enable(DMA, DMA_CHANNEL);
    g_armed = 1;
}

/* VSYNC: the frame being filled is over. */
static void end_frame(BaseType_t* woken)
{
    if (!g_in_frame) {
        return;
    }
    g_last_lines = g_line;
    if (g_line == g_lines && !g_short) {
        g_complete = g_complete + 1U;
        const unsigned other = g_writing ^ 1U;
        if (g_taking != (int)other) {
            g_newest = (int)g_writing;
            g_writing = other;
            g_sequence = g_sequence + 1U;
            (void)xSemaphoreGiveFromISR(g_ready, woken);
        }
        /* (else the other buffer is being read: this one is filled again) */
    } else {
        g_broken = g_broken + 1U;
    }
}

static void sync_isr(void)
{
    BaseType_t woken = pdFALSE;
    if (Cy_GPIO_GetInterruptStatusMasked(SYNC_PORT, HREF_PIN) != 0U) {
        Cy_GPIO_ClearInterrupt(SYNC_PORT, HREF_PIN);
        if (g_armed) {
            if (Cy_DMA_Channel_IsEnabled(DMA, DMA_CHANNEL)) {
                g_short = 1; /* the line ended before all its bytes came */
            }
            g_line = g_line + 1U;
            if (g_line < g_lines) {
                arm_line(g_line);
            } else {
                Cy_DMA_Channel_Disable(DMA, DMA_CHANNEL);
                g_armed = 0;
            }
        }
    }
    if (Cy_GPIO_GetInterruptStatusMasked(SYNC_PORT, VSYNC_PIN) != 0U) {
        Cy_GPIO_ClearInterrupt(SYNC_PORT, VSYNC_PIN);
        end_frame(&woken);
        g_vsyncs = g_vsyncs + 1U;
        g_line = 0U;
        g_short = 0;
        g_in_frame = 1;
        arm_line(0U);
    }
    (void)Cy_GPIO_GetInterruptStatus(SYNC_PORT, VSYNC_PIN); /* read back: the clears have reached the port */
    portYIELD_FROM_ISR(woken);
}

int board_dvp_start(unsigned width, unsigned height, unsigned bytes_per_pixel)
{
    g_line_bytes = (uint32_t)width * bytes_per_pixel;
    g_lines = height;
    g_frame_bytes = g_line_bytes * height;
    if (g_line_bytes % DMA_X_COUNT != 0U || g_line_bytes / DMA_X_COUNT > 256U) {
        return -1;
    }
    if (g_ready == NULL) {
        g_ready = xSemaphoreCreateBinary();
    }
    const uint32_t rounded = (g_frame_bytes + CACHE_LINE - 1U) & ~(CACHE_LINE - 1U);
    for (unsigned i = 0; i < 2U; ++i) {
        free(g_memory[i]);
        g_memory[i] = (uint8_t*)malloc(rounded + CACHE_LINE);
        if (g_memory[i] == NULL || g_ready == NULL) {
            return -1;
        }
        g_frames[i] = (uint8_t*)(((uintptr_t)g_memory[i] + CACHE_LINE - 1U) & ~(uintptr_t)(CACHE_LINE - 1U));
        /* Nothing of the heap's earlier use may stay dirty in the cache and be written back later. */
        SCB_CleanInvalidateDCache_by_Addr((volatile void*)g_frames[i], (int32_t)rounded);
    }
    g_writing = 0U;
    g_line = 0U;
    g_armed = 0;
    g_short = 0;
    g_in_frame = 0;
    g_newest = -1;
    g_taking = -1;
    g_sequence = 0U;
    g_vsyncs = 0U;
    g_complete = 0U;
    g_broken = 0U;
    g_last_lines = 0U;
    g_returned = 0U;

    /* DataWire 0, channel 0: one byte of port 16 per PCLK pulse, one line per descriptor. */
    const cy_stc_dma_descriptor_config_t descriptor = {
        .retrigger = CY_DMA_RETRIG_IM,
        .interruptType = CY_DMA_DESCR,
        .triggerOutType = CY_DMA_DESCR,
        .channelState = CY_DMA_CHANNEL_DISABLED,
        .triggerInType = CY_DMA_1ELEMENT,
        .dataSize = CY_DMA_BYTE,
        .srcTransferSize = CY_DMA_TRANSFER_SIZE_WORD, /* the 32-bit input register */
        .dstTransferSize = CY_DMA_TRANSFER_SIZE_DATA, /* its low byte */
        .descriptorType = CY_DMA_2D_TRANSFER,
        .srcAddress = (void*)&DATA_PORT->IN,
        .dstAddress = g_frames[0],
        .srcXincrement = 0,
        .dstXincrement = 1,
        .xCount = DMA_X_COUNT,
        .srcYincrement = 0,
        .dstYincrement = (int32_t)DMA_X_COUNT,
        .yCount = g_line_bytes / DMA_X_COUNT,
        .nextDescriptor = &g_descriptor,
    };
    const cy_stc_dma_channel_config_t channel = {
        .descriptor = &g_descriptor,
        .preemptable = false,
        .priority = 3U,
        .enable = false,
        .bufferable = true,
    };
    if (Cy_DMA_Descriptor_Init(&g_descriptor, &descriptor) != CY_DMA_SUCCESS || Cy_DMA_Channel_Init(DMA, DMA_CHANNEL, &channel) != CY_DMA_SUCCESS) {
        return -1;
    }
    Cy_DMA_Enable(DMA);
    (void)Cy_TrigMux_Connect(PERI_0_TRIG_IN_MUX_0_PERI1_HSIOM_TR_OUT1, PERI_0_TRIG_OUT_MUX_0_PDMA0_TR_IN0, false, TRIGGER_TYPE_LEVEL);

    for (uint32_t pin = 0; pin < 8U; ++pin) {
        Cy_GPIO_Pin_FastInit(DATA_PORT, pin, CY_GPIO_DM_HIGHZ, 0U, HSIOM_SEL_GPIO);
    }
    Cy_GPIO_Pin_FastInit(PCLK_PORT, PCLK_PIN, CY_GPIO_DM_HIGHZ, 0U, P11_1_PERI1_TR_IO_INPUT1);
    Cy_GPIO_Pin_FastInit(SYNC_PORT, VSYNC_PIN, CY_GPIO_DM_HIGHZ, 0U, HSIOM_SEL_GPIO);
    Cy_GPIO_Pin_FastInit(SYNC_PORT, HREF_PIN, CY_GPIO_DM_HIGHZ, 0U, HSIOM_SEL_GPIO);

    const cy_stc_sysint_t irq = { .intrSrc = SYNC_IRQ, .intrPriority = SYNC_IRQ_PRIORITY };
    (void)Cy_SysInt_Init(&irq, sync_isr);
    Cy_GPIO_SetInterruptEdge(SYNC_PORT, VSYNC_PIN, CY_GPIO_INTR_FALLING);
    Cy_GPIO_SetInterruptEdge(SYNC_PORT, HREF_PIN, CY_GPIO_INTR_FALLING);
    Cy_GPIO_ClearInterrupt(SYNC_PORT, VSYNC_PIN);
    Cy_GPIO_ClearInterrupt(SYNC_PORT, HREF_PIN);
    NVIC_ClearPendingIRQ(SYNC_IRQ);
    Cy_GPIO_SetInterruptMask(SYNC_PORT, VSYNC_PIN, 1U);
    Cy_GPIO_SetInterruptMask(SYNC_PORT, HREF_PIN, 1U);
    NVIC_EnableIRQ(SYNC_IRQ);
    return 0;
}

int board_dvp_take(const uint8_t** pixels, uint32_t timeout_ms, uint32_t* sequence)
{
    const TickType_t start = xTaskGetTickCount();
    uint32_t taken = 0;
    int buffer = -1;
    for (;;) {
        taskENTER_CRITICAL();
        const int newest = g_newest;
        const uint32_t frames = g_sequence;
        if (newest >= 0 && frames != g_returned) {
            g_taking = newest;
            buffer = newest;
            taken = frames;
        }
        taskEXIT_CRITICAL();
        if (buffer >= 0) {
            break;
        }
        const TickType_t waited = xTaskGetTickCount() - start;
        if (waited >= pdMS_TO_TICKS(timeout_ms)) {
            return 0;
        }
        (void)xSemaphoreTake(g_ready, pdMS_TO_TICKS(timeout_ms) - waited);
    }
    SCB_InvalidateDCache_by_Addr((volatile void*)g_frames[buffer], (int32_t)((g_frame_bytes + CACHE_LINE - 1U) & ~(CACHE_LINE - 1U)));
    g_returned = taken;
    *pixels = g_frames[buffer];
    if (sequence != NULL) {
        *sequence = taken;
    }
    return 1;
}

void board_dvp_release(void)
{
    taskENTER_CRITICAL();
    g_taking = -1;
    taskEXIT_CRITICAL();
}

void board_dvp_stats(board_dvp_stats_t* stats)
{
    stats->vsyncs = g_vsyncs;
    stats->complete = g_complete;
    stats->broken = g_broken;
    stats->lines = g_last_lines;
    stats->dma_status = (uint32_t)Cy_DMA_Channel_GetStatus(DMA, DMA_CHANNEL);
}
