/* PSOC Edge E84 AI Kit: the digital microphones (sound.h). Written by hand on the PDL.
 *
 * The kit's two PDM microphones share one clock (P8.5, pdm_clk[3]) and one data line (P8.6,
 * pdm_data[3]): one answers while the clock is high, the other while it is low. PDM receivers 2 and
 * 3 both take data line 3 (ROUTE_CTL: receiver 2 the line of its neighbour) and sample it at the two
 * phases of the clock.
 *
 * Clock: CLK_HF7 (50 MHz, set by the starter) through fractional divider 0 of peripheral clock
 * group 1 of PERI1 (divide by 4) gives the interface clock of 12.5 MHz; the PDM clock is an eighth
 * of it, 1.5625 MHz. The CIC filter (decimation 32) and the second FIR filter (its default
 * coefficients with droop correction, decimation 3) turn that into 16-bit samples at 16.28 kHz; the
 * DC blocker takes the offset away. Every receiver interrupts when its FIFO holds 32 samples (2 ms);
 * the interrupt adds the squares of the samples up, and board_sound_levels() turns the sum into the
 * RMS level of the time since its last call. */
#include "sound.h"

#include <math.h>

#include "cy_gpio.h"
#include "cy_pdm_pcm_v2.h"
#include "cy_sysclk.h"
#include "cy_sysint.h"

#define PDM_PORT GPIO_PRT8
#define PDM_CLK_PIN 5U
#define PDM_DATA_PIN 6U
#define FIRST_RECEIVER 2U
#define CLK_IF_DIVIDER 0U /* 16.5-bit divider 0 of PERI1 clock group 1 */
#define CLK_IF_DIVIDE 4U
#define FIFO_TRIGGER 31U /* interrupt above 31 samples */
#define IRQ_PRIORITY 6U

typedef struct {
    float sum_of_squares;
    uint32_t count;
} accumulator_t;

static volatile accumulator_t g_accumulators[BOARD_SOUND_MICROPHONES];
static int g_started;

static void drain(unsigned microphone)
{
    const uint8_t receiver = (uint8_t)(FIRST_RECEIVER + microphone);
    float sum = 0.0F;
    uint32_t count = 0;
    while (Cy_PDM_PCM_Channel_GetNumInFifo(PDM0, receiver) > 0U) {
        /* The sample is the low 16 bits of the FIFO word; bit 19 above it is set in some words. */
        const float sample = (float)(int16_t)(uint16_t)Cy_PDM_PCM_Channel_ReadFifo(PDM0, receiver);
        sum += sample * sample;
        ++count;
    }
    g_accumulators[microphone].sum_of_squares += sum;
    g_accumulators[microphone].count += count;
    Cy_PDM_PCM_Channel_ClearInterrupt(PDM0, receiver, CY_PDM_PCM_INTR_RX_TRIGGER | CY_PDM_PCM_INTR_RX_OVERFLOW);
}

static void receiver2_isr(void)
{
    drain(0U);
}

static void receiver3_isr(void)
{
    drain(1U);
}

int board_sound_start(void)
{
    if (g_started) {
        return 0;
    }
    if (Cy_SysClk_ClkHfIsEnabled(CY_MMIO_PDM0_CLK_HF_NR) == false || Cy_SysClk_ClkHfIsEnabled(7U) == false) {
        return -1; /* an older starter that leaves the audio clock off */
    }
    Cy_GPIO_Pin_FastInit(PDM_PORT, PDM_CLK_PIN, CY_GPIO_DM_STRONG_IN_OFF, 0U, P8_5_PDM_PDM_CLK3);
    Cy_GPIO_Pin_FastInit(PDM_PORT, PDM_DATA_PIN, CY_GPIO_DM_HIGHZ, 0U, P8_6_PDM_PDM_DATA3);

    Cy_SysClk_PeriGroupSlaveInit(CY_MMIO_PDM0_PERI_NR, CY_MMIO_PDM0_GROUP_NR, CY_MMIO_PDM0_SLAVE_NR, CY_MMIO_PDM0_CLK_HF_NR);
    const uint32_t group = (1UL << PERI_PCLK_GR_NUM_Pos) | (1UL << PERI_PCLK_INST_NUM_Pos);
    Cy_SysClk_PeriPclkDisableDivider((en_clk_dst_t)group, CY_SYSCLK_DIV_16_5_BIT, CLK_IF_DIVIDER);
    Cy_SysClk_PeriPclkSetFracDivider((en_clk_dst_t)group, CY_SYSCLK_DIV_16_5_BIT, CLK_IF_DIVIDER, CLK_IF_DIVIDE - 1U, 0U);
    Cy_SysClk_PeriPclkEnableDivider((en_clk_dst_t)group, CY_SYSCLK_DIV_16_5_BIT, CLK_IF_DIVIDER);
    Cy_SysClk_PeriPclkAssignDivider(PCLK_PDM0_CLK_IF_SRSS, CY_SYSCLK_DIV_16_5_BIT, CLK_IF_DIVIDER);

    static const cy_stc_pdm_pcm_config_v2_t config = {
        .clkDiv = 7U, /* PDM clock = interface clock / 8 */
        .clksel = CY_PDM_PCM_SEL_SRSS_CLOCK,
        .halverate = CY_PDM_PCM_RATE_FULL,
        .route = (uint8_t)(1U << FIRST_RECEIVER), /* receiver 2 takes pdm_data[3] */
        .fir0_coeff_user_value = 0U,
        .fir1_coeff_user_value = 0U,
    };
    if (Cy_PDM_PCM_Init(PDM0, &config) != CY_PDM_PCM_SUCCESS) {
        return -1;
    }
    /* The two phases of the PDM clock: 8 interface clocks per PDM clock, sampled in the 2nd and 6th. */
    static const uint8_t k_sample_delay[BOARD_SOUND_MICROPHONES] = { 1U, 5U };
    static void (*const k_isr[BOARD_SOUND_MICROPHONES])(void) = { receiver2_isr, receiver3_isr };
    for (unsigned microphone = 0; microphone < BOARD_SOUND_MICROPHONES; ++microphone) {
        const uint8_t receiver = (uint8_t)(FIRST_RECEIVER + microphone);
        const cy_stc_pdm_pcm_channel_config_t channel = {
            .sampledelay = k_sample_delay[microphone],
            .wordSize = CY_PDM_PCM_WSIZE_16_BIT,
            .signExtension = true,
            .rxFifoTriggerLevel = FIFO_TRIGGER,
            .fir0_enable = false,
            .cic_decim_code = CY_PDM_PCM_CHAN_CIC_DECIM_32,
            .fir0_decim_code = CY_PDM_PCM_CHAN_FIR0_DECIM_1,
            .fir0_scale = 0U,
            .fir1_decim_code = CY_PDM_PCM_CHAN_FIR1_DECIM_3,
            .fir1_scale = 10U,
            .dc_block_disable = false,
            .dc_block_code = CY_PDM_PCM_CHAN_DCBLOCK_CODE_16,
        };
        if (Cy_PDM_PCM_Channel_Init(PDM0, &channel, receiver) != CY_PDM_PCM_SUCCESS) {
            return -1;
        }
        const cy_stc_sysint_t interrupt = {
            .intrSrc = (IRQn_Type)((uint32_t)pdm_0_interrupts_2_IRQn + microphone),
            .intrPriority = IRQ_PRIORITY,
        };
        (void)Cy_SysInt_Init(&interrupt, k_isr[microphone]);
        NVIC_ClearPendingIRQ(interrupt.intrSrc);
        NVIC_EnableIRQ(interrupt.intrSrc);
        Cy_PDM_PCM_Channel_ClearInterrupt(PDM0, receiver, CY_PDM_PCM_INTR_RX_TRIGGER | CY_PDM_PCM_INTR_RX_OVERFLOW);
        Cy_PDM_PCM_Channel_SetInterruptMask(PDM0, receiver, CY_PDM_PCM_INTR_RX_TRIGGER);
    }
    for (unsigned microphone = 0; microphone < BOARD_SOUND_MICROPHONES; ++microphone) {
        Cy_PDM_PCM_Activate_Channel(PDM0, (uint8_t)(FIRST_RECEIVER + microphone));
    }
    g_started = 1;
    return 0;
}

unsigned board_sound_levels(float level_db[BOARD_SOUND_MICROPHONES])
{
    accumulator_t taken[BOARD_SOUND_MICROPHONES];
    const uint32_t mask = Cy_SysLib_EnterCriticalSection();
    for (unsigned microphone = 0; microphone < BOARD_SOUND_MICROPHONES; ++microphone) {
        taken[microphone].sum_of_squares = g_accumulators[microphone].sum_of_squares;
        taken[microphone].count = g_accumulators[microphone].count;
        g_accumulators[microphone].sum_of_squares = 0.0F;
        g_accumulators[microphone].count = 0U;
    }
    Cy_SysLib_ExitCriticalSection(mask);
    for (unsigned microphone = 0; microphone < BOARD_SOUND_MICROPHONES; ++microphone) {
        const float mean_square = taken[microphone].count > 0U ? taken[microphone].sum_of_squares / (float)taken[microphone].count : 0.0F;
        const float rms = sqrtf(mean_square) / 32768.0F;
        level_db[microphone] = rms > 1.0e-6F ? 20.0F * log10f(rms) : -120.0F;
    }
    return taken[0].count;
}
