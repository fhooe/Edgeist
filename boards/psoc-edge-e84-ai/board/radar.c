/* PSOC Edge E84 AI Kit: the radar BGT60TR13C (radar.h). Written by hand on the PDL.
 *
 * Wiring: SPI on SCB3 (P21.6 clock, P21.5 MOSI, P21.4 MISO), chip select P21.7 and reset P20.7
 * (active low) as GPIOs; the interrupt line P20.3 is not used (the FIFO is polled).
 *
 * Frames: one frame per board_radar_poll() (MAX_FRAME_CNT 1, started by FRAME_START): 16 chirps of
 * 128 samples, RX antenna 3, TX antenna 1, 61.02 to 61.48 GHz (inside the 61.0 to 61.5 GHz band of
 * short-range devices). The chip's FIFO then holds 2048 samples of 12 bits.
 *
 * Registers: Infineon's driver writes a list of register values. The chirp is computed here from
 * its parameters, with the formulas of Infineon's Arduino library for this chip (MIT): start
 * frequency FSU = 2^20 (f / 640 MHz - 96), ramp time RTU = ADC divider x samples / 8 + 60 (in steps
 * of 8 clocks of 80 MHz), frequency step RSU = 2^20 bandwidth / (8 RTU) / 640 MHz; the samples per
 * chirp (PLL1_3), the ADC divider (ADC0 bits 21:14), the chirps per frame and the frame count (CCR2),
 * the receive antennas (CSU1_1 bits 22:20) and the gains of the baseband amplifiers (CSU1_2) are
 * fields of their registers. The settings of the analog front end whose fields no public document
 * describes (power, LO, filters, timing within a chirp) are the constants of Infineon's "presence"
 * configuration of this kit (code example mtb-example-psoc-edge-ml-deepcraft-deploy-radar); each is
 * named below.
 *
 * Evaluation: every chirp without its mean, with a Hann window, through an FFT to 64 range bins of
 * 0.36 m (414 MHz swept while sampling); the magnitudes of the 16 chirps averaged give the range
 * profile. The distance is that of its strongest bin from 0.7 m on (parabolic interpolation between
 * the bins); the motion is the mean square change of the profile since the last frame. */
#include "radar.h"

#include <math.h>
#include <string.h>

#include "FreeRTOS.h"
#include "cy_gpio.h"
#include "cy_scb_spi.h"
#include "cy_sysclk.h"
#include "task.h"
#include "xensiv_bgt60trxx.h"
#include "xensiv_bgt60trxx_platform.h"
#include "xensiv_bgt60trxx_regs.h"

#define RADAR_SCB SCB3
#define SPI_PORT GPIO_PRT21
#define SPI_MISO_PIN 4U
#define SPI_MOSI_PIN 5U
#define SPI_CLK_PIN 6U
#define SPI_CS_PIN 7U
#define RESET_PORT GPIO_PRT20
#define RESET_PIN 7U
#define SPI_DIVIDER 3U /* 16-bit divider 3 of clock group 1 (console 1, I2C 2): 100 MHz */
#define SPI_OVERSAMPLE 8U /* 12.5 MHz */
#define SPI_TIMEOUT_LOOPS 200000U

/* The chirp. */
#define START_HZ 61020000000.0
#define BANDWIDTH_HZ 460000000.0
#define SAMPLES 128U
#define ADC_DIVIDER 34U /* 80 MHz / 34: 2.353 MHz */
#define CHIRPS 16U
#define SETUP_STEPS 60U /* ramp before the first sample, in steps of 8 clocks: 6 us */
#define FRAME_SAMPLES (SAMPLES * CHIRPS)
#define BINS (SAMPLES / 2U)
#define FIRST_BIN 2U /* below 0.7 m: the coupling of the antennas */
#define LAST_BIN 48U

#define REG(address, data) ((((uint32_t)(address)) << 25U) | 0x01000000UL | ((uint32_t)(data) & 0x00FFFFFFUL))

static xensiv_bgt60trxx_t g_radar;
static int g_iface; /* the driver wants an interface object: SCB3 is the only one */
static int g_started;
static uint8_t g_bytes[FRAME_SAMPLES * 3U / 2U];
static uint16_t g_samples[FRAME_SAMPLES];
static float g_cos[SAMPLES / 2U]; /* twiddle factors of the FFT */
static float g_sin[SAMPLES / 2U];
static uint8_t g_reversed[SAMPLES]; /* bit-reversed indices */
static float g_window[SAMPLES];
static float g_profile[BINS];
static float g_previous[BINS];
static float g_range_per_bin;
static int g_have_previous;

/* --- Platform functions of the driver (xensiv_bgt60trxx_platform.h) -------------------------------- */
void xensiv_bgt60trxx_platform_rst_set(const void* iface, bool val)
{
    (void)iface;
    Cy_GPIO_Write(RESET_PORT, RESET_PIN, val ? 1U : 0U);
}

void xensiv_bgt60trxx_platform_spi_cs_set(const void* iface, bool val)
{
    (void)iface;
    Cy_GPIO_Write(SPI_PORT, SPI_CS_PIN, val ? 1U : 0U);
}

/* Full duplex, 8-bit frames; `fill` goes out where there is nothing to send. */
static int32_t exchange(const uint8_t* tx, uint8_t* rx, uint32_t length, uint8_t fill)
{
    uint32_t sent = 0;
    uint32_t received = 0;
    uint32_t idle = 0;
    while (received < length) {
        while (sent < length && sent - received < 8U) {
            (void)Cy_SCB_SPI_Write(RADAR_SCB, tx != NULL ? tx[sent] : fill);
            ++sent;
        }
        if (Cy_SCB_SPI_GetNumInRxFifo(RADAR_SCB) > 0U) {
            const uint8_t byte = (uint8_t)Cy_SCB_SPI_Read(RADAR_SCB);
            if (rx != NULL) {
                rx[received] = byte;
            }
            ++received;
            idle = 0;
        } else if (++idle > SPI_TIMEOUT_LOOPS) {
            return XENSIV_BGT60TRXX_STATUS_COM_ERROR;
        }
    }
    return XENSIV_BGT60TRXX_STATUS_OK;
}

int32_t xensiv_bgt60trxx_platform_spi_transfer(void* iface, uint8_t* tx_data, uint8_t* rx_data, uint32_t len)
{
    (void)iface;
    return exchange(tx_data, rx_data, len, 0x00U);
}

/* 12-bit samples: two in three bytes, the first in the upper 12 bits. MOSI stays high. */
int32_t xensiv_bgt60trxx_platform_spi_fifo_read(void* iface, uint16_t* rx_data, uint32_t len)
{
    (void)iface;
    const uint32_t bytes = len * 3U / 2U;
    if (bytes > sizeof(g_bytes) || exchange(NULL, g_bytes, bytes, 0xFFU) != XENSIV_BGT60TRXX_STATUS_OK) {
        return XENSIV_BGT60TRXX_STATUS_COM_ERROR;
    }
    for (uint32_t i = 0, j = 0; i + 1U < len; i += 2U, j += 3U) {
        rx_data[i] = (uint16_t)(((uint16_t)g_bytes[j] << 4U) | ((uint16_t)g_bytes[j + 1U] >> 4U));
        rx_data[i + 1U] = (uint16_t)((((uint16_t)g_bytes[j + 1U] & 0x0FU) << 8U) | g_bytes[j + 2U]);
    }
    return XENSIV_BGT60TRXX_STATUS_OK;
}

void xensiv_bgt60trxx_platform_delay(uint32_t ms)
{
    vTaskDelay(pdMS_TO_TICKS(ms));
}

uint32_t xensiv_bgt60trxx_platform_word_reverse(uint32_t x)
{
    return __REV(x);
}

void board_rtos_assert(const char* file, int line);
void xensiv_bgt60trxx_platform_assert(bool expr)
{
    if (!expr) {
        board_rtos_assert(__FILE__, __LINE__);
    }
}

/* --- The register list ----------------------------------------------------------------------------- */
static uint32_t build_registers(uint32_t* list)
{
    const uint32_t rtu = ADC_DIVIDER * SAMPLES / 8U + SETUP_STEPS;
    const uint32_t rsu = (uint32_t)(1048576.0 * BANDWIDTH_HZ / (8.0 * (double)rtu) / 640.0e6 + 0.5);
    const uint32_t fsu = (uint32_t)(int32_t)lround(1048576.0 * (START_HZ / 640.0e6 - 96.0)) & 0x00FFFFFFUL;
    uint32_t n = 0;
    list[n++] = REG(XENSIV_BGT60TRXX_REG_MAIN, 0x1E8270U); /* clocks, LDOs: Infineon's value */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_ADC0, (0x088210U & ~(0xFFUL << 14U)) | (ADC_DIVIDER << 14U)); /* ADC: divider, rest Infineon's */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_PACR1, 0xE967FDU); /* PLL analog: Infineon's */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_PACR2, 0x0805B4U); /* PLL analog: Infineon's */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_SFCTL, 0xF023FFU); /* FIFO; the driver sets the limit and read mode */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_SADC_CTRL, 0x010700U); /* sensor ADC: Infineon's */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_CSI_0, 0U); /* channel sets idle and deep sleep: Infineon's */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_CSI_1, 0U);
    list[n++] = REG(XENSIV_BGT60TRXX_REG_CSI_2, 0U);
    list[n++] = REG(XENSIV_BGT60TRXX_REG_CSCI, 0x000BE0U);
    list[n++] = REG(XENSIV_BGT60TRXX_REG_CSDS_0, 0U);
    list[n++] = REG(XENSIV_BGT60TRXX_REG_CSDS_1, 0U);
    list[n++] = REG(XENSIV_BGT60TRXX_REG_CSDS_2, 0U);
    list[n++] = REG(XENSIV_BGT60TRXX_REG_CSCDS, 0x000B60U);
    list[n++] = REG(XENSIV_BGT60TRXX_REG_CSU1_0, 0x130C51U); /* channel set of the up-chirp: Infineon's */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_CSU1_1, (0x0FF41FU & ~(0x7UL << 20U)) | (0x4UL << 20U)); /* receivers: RX3 */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_CSU1_2, (0x006F7BU & ~(0x7UL << 2U | 0x7UL << 7U | 0x7UL << 12U))
            | (6UL << 2U) | (6UL << 7U) | (6UL << 12U)); /* gains of the baseband amplifiers 6, 6, 6; rest Infineon's */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_CSC1, 0x000490U); /* shape 1 on, 2 to 4 off: Infineon's */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_CSC2, 0x000480U);
    list[n++] = REG(XENSIV_BGT60TRXX_REG_CSC3, 0x000480U);
    list[n++] = REG(XENSIV_BGT60TRXX_REG_CSC4, 0x000480U);
    list[n++] = REG(XENSIV_BGT60TRXX_REG_CCR0, 0x11BE0EU); /* chirp timing: Infineon's */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_CCR1, 0x677C0AU); /* T_START 1.1 us, frame timing: Infineon's */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_CCR2, ((CHIRPS - 1U) << 12U) | 1U); /* chirps per frame, one frame per start */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_CCR3, 0x787E1EU); /* T_PAEN, T_SSTART 3 us: Infineon's */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_PLL1_0, fsu); /* start frequency */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_PLL1_1, rsu); /* frequency step per clock */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_PLL1_2, rtu & 0x3FFFU); /* ramp time */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_PLL1_3, SAMPLES); /* samples per chirp */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_PLL1_4, 0U); /* no down-chirp */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_PLL1_5, 0U);
    list[n++] = REG(XENSIV_BGT60TRXX_REG_PLL1_6, 0U);
    list[n++] = REG(XENSIV_BGT60TRXX_REG_PLL1_7, 0x092910U); /* end of the chirp: Infineon's */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_PLL2_7, 0x000100U); /* shapes 2 to 4: off */
    list[n++] = REG(XENSIV_BGT60TRXX_REG_PLL3_7, 0x000100U);
    list[n++] = REG(XENSIV_BGT60TRXX_REG_PLL4_7, 0x000100U);
    list[n++] = REG(0x56U, 0U); /* RFT1: no test mode */
    list[n++] = REG(0x5BU, 0U);
    /* The frequency swept while sampling: RSU per clock over the samples (ADC_DIVIDER clocks each). */
    const double swept = (double)rsu * 640.0e6 / 1048576.0 * (double)(SAMPLES * ADC_DIVIDER);
    g_range_per_bin = (float)(299792458.0 / (2.0 * swept));
    return n;
}

/* --- SPI ------------------------------------------------------------------------------------------- */
static int spi_init(void)
{
    Cy_GPIO_Pin_FastInit(SPI_PORT, SPI_CS_PIN, CY_GPIO_DM_STRONG_IN_OFF, 1U, HSIOM_SEL_GPIO);
    Cy_GPIO_Pin_FastInit(RESET_PORT, RESET_PIN, CY_GPIO_DM_STRONG_IN_OFF, 1U, HSIOM_SEL_GPIO);
    Cy_GPIO_Pin_FastInit(SPI_PORT, SPI_CLK_PIN, CY_GPIO_DM_STRONG_IN_OFF, 0U, P21_6_SCB3_SPI_CLK);
    Cy_GPIO_Pin_FastInit(SPI_PORT, SPI_MOSI_PIN, CY_GPIO_DM_STRONG_IN_OFF, 0U, P21_5_SCB3_SPI_MOSI);
    Cy_GPIO_Pin_FastInit(SPI_PORT, SPI_MISO_PIN, CY_GPIO_DM_HIGHZ, 0U, P21_4_SCB3_SPI_MISO);

    Cy_SysClk_PeriGroupSlaveInit(CY_MMIO_SCB3_PERI_NR, CY_MMIO_SCB3_GROUP_NR, CY_MMIO_SCB3_SLAVE_NR, CY_MMIO_SCB3_CLK_HF_NR);
    const uint32_t group = (1UL << PERI_PCLK_GR_NUM_Pos) | (0UL << PERI_PCLK_INST_NUM_Pos);
    Cy_SysClk_PeriPclkDisableDivider((en_clk_dst_t)group, CY_SYSCLK_DIV_16_BIT, SPI_DIVIDER);
    Cy_SysClk_PeriPclkSetDivider((en_clk_dst_t)group, CY_SYSCLK_DIV_16_BIT, SPI_DIVIDER, 0U);
    Cy_SysClk_PeriPclkEnableDivider((en_clk_dst_t)group, CY_SYSCLK_DIV_16_BIT, SPI_DIVIDER);
    Cy_SysClk_PeriPclkAssignDivider(PCLK_SCB3_CLOCK_SCB_EN, CY_SYSCLK_DIV_16_BIT, SPI_DIVIDER);

    static const cy_stc_scb_spi_config_t config = {
        .spiMode = CY_SCB_SPI_MASTER,
        .subMode = CY_SCB_SPI_MOTOROLA,
        .sclkMode = CY_SCB_SPI_CPHA0_CPOL0,
        .oversample = SPI_OVERSAMPLE,
        .rxDataWidth = 8U,
        .txDataWidth = 8U,
        .enableMsbFirst = true,
        .enableMisoLateSample = true,
        .ssPolarity = CY_SCB_SPI_ACTIVE_LOW,
    };
    if (Cy_SCB_SPI_Init(RADAR_SCB, &config, NULL) != CY_SCB_SPI_SUCCESS) {
        return -1;
    }
    Cy_SCB_SPI_Enable(RADAR_SCB);
    return 0;
}

/* --- Evaluation ------------------------------------------------------------------------------------ */
/* In-place radix-2 FFT of SAMPLES complex values (input in bit-reversed order). */
static void fft(float* re, float* im)
{
    for (uint32_t size = 2U; size <= SAMPLES; size *= 2U) {
        const uint32_t half = size / 2U;
        const uint32_t step = SAMPLES / size;
        for (uint32_t start = 0; start < SAMPLES; start += size) {
            for (uint32_t k = 0; k < half; ++k) {
                const float wr = g_cos[k * step];
                const float wi = -g_sin[k * step];
                const uint32_t a = start + k;
                const uint32_t b = a + half;
                const float tr = re[b] * wr - im[b] * wi;
                const float ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
    }
}

static void evaluate(float* distance_m, float* motion_db)
{
    memset(g_profile, 0, sizeof(g_profile));
    static float re[SAMPLES];
    static float im[SAMPLES];
    for (uint32_t c = 0; c < CHIRPS; ++c) {
        const uint16_t* raw = &g_samples[c * SAMPLES];
        float mean = 0.0F;
        for (uint32_t n = 0; n < SAMPLES; ++n) {
            mean += (float)raw[n];
        }
        mean /= (float)SAMPLES;
        for (uint32_t n = 0; n < SAMPLES; ++n) {
            re[g_reversed[n]] = ((float)raw[n] - mean) * g_window[n];
            im[g_reversed[n]] = 0.0F;
        }
        fft(re, im);
        for (uint32_t k = 0; k < BINS; ++k) {
            g_profile[k] += sqrtf(re[k] * re[k] + im[k] * im[k]);
        }
    }
    uint32_t best = FIRST_BIN;
    float change = 0.0F;
    for (uint32_t k = FIRST_BIN; k <= LAST_BIN; ++k) {
        g_profile[k] /= (float)CHIRPS;
        if (g_profile[k] > g_profile[best]) {
            best = k;
        }
        const float d = g_profile[k] - g_previous[k];
        change += d * d;
    }
    /* Parabolic interpolation around the peak. */
    float offset = 0.0F;
    if (best > FIRST_BIN && best < LAST_BIN) {
        const float a = g_profile[best - 1U];
        const float b = g_profile[best];
        const float c = g_profile[best + 1U];
        const float denominator = a - 2.0F * b + c;
        if (denominator < 0.0F) {
            offset = 0.5F * (a - c) / denominator;
        }
    }
    *distance_m = ((float)best + offset) * g_range_per_bin;
    const float mean_change = change / (float)(LAST_BIN - FIRST_BIN + 1U);
    *motion_db = g_have_previous && mean_change > 1.0e-6F ? 10.0F * log10f(mean_change) : -60.0F;
    memcpy(g_previous, g_profile, sizeof(g_previous));
    g_have_previous = 1;
}

/* --- radar.h --------------------------------------------------------------------------------------- */
int board_radar_start(void)
{
    if (g_started) {
        return 0;
    }
    if (spi_init() != 0) {
        return -1;
    }
    for (uint32_t n = 0; n < SAMPLES; ++n) {
        const float angle = 2.0F * 3.14159265F * (float)n / (float)SAMPLES;
        if (n < SAMPLES / 2U) {
            g_cos[n] = cosf(angle);
            g_sin[n] = sinf(angle);
        }
        g_window[n] = 0.5F - 0.5F * cosf(angle);
        uint32_t reversed = 0;
        for (uint32_t bit = 1U, mirror = SAMPLES / 2U; bit < SAMPLES; bit <<= 1U, mirror >>= 1U) {
            if ((n & bit) != 0U) {
                reversed |= mirror;
            }
        }
        g_reversed[n] = (uint8_t)reversed;
    }
    static uint32_t registers[40];
    const uint32_t count = build_registers(registers);
    xensiv_bgt60trxx_t* radar = &g_radar;
    radar->iface = &g_iface; /* hard_reset() uses it before init() */
    xensiv_bgt60trxx_hard_reset(radar);
    if (xensiv_bgt60trxx_init(radar, &g_iface, false) != XENSIV_BGT60TRXX_STATUS_OK
        || xensiv_bgt60trxx_config(radar, registers, count) != XENSIV_BGT60TRXX_STATUS_OK
        || xensiv_bgt60trxx_set_fifo_limit(radar, FRAME_SAMPLES) != XENSIV_BGT60TRXX_STATUS_OK
        || xensiv_bgt60trxx_start_frame(radar, true) != XENSIV_BGT60TRXX_STATUS_OK) {
        return -1;
    }
    g_started = 1;
    return 0;
}

int board_radar_poll(float* distance_m, float* motion_db)
{
    uint32_t fstat = 0;
    const uint32_t fstat_register = XENSIV_BGT60TRXX_REG_FSTAT_TR13C;
    if (xensiv_bgt60trxx_get_reg(&g_radar, fstat_register, &fstat) != XENSIV_BGT60TRXX_STATUS_OK) {
        return -1;
    }
    /* FILL_STATUS counts FIFO words of two samples. */
    if ((fstat & XENSIV_BGT60TRXX_REG_FSTAT_FILL_STATUS_MSK) < FRAME_SAMPLES / 2U) {
        return 0;
    }
    const int32_t read = xensiv_bgt60trxx_get_fifo_data(&g_radar, g_samples, FRAME_SAMPLES);
    if (read == XENSIV_BGT60TRXX_STATUS_OK) {
        evaluate(distance_m, motion_db);
    }
    /* The next frame: FIFO and state machine back to the start. */
    if (xensiv_bgt60trxx_soft_reset(&g_radar, XENSIV_BGT60TRXX_RESET_FIFO) != XENSIV_BGT60TRXX_STATUS_OK
        || xensiv_bgt60trxx_start_frame(&g_radar, true) != XENSIV_BGT60TRXX_STATUS_OK || read != XENSIV_BGT60TRXX_STATUS_OK) {
        return -1;
    }
    return 1;
}
