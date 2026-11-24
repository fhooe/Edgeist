/* FRDM-MCXN947: the touch pad on TSI0 (touch.h). Written by hand on the register definitions of the
 * SDK device header (PERI_TSI.h); the settings are the defaults of NXP's TSI driver for
 * self-capacitance (fsl_tsi_v6.c, TSI_GetSelfCapModeDefaultConfig), with which NXP's self_cap example
 * runs this pad: TSI clock 20.72 MHz (SETCLK 0), DVOLT 2, sinc filter of order 1 without cutoff
 * division and a decimation of 8, spread spectrum by PRBS (charge 3, no-charge 2 periods, PRBS
 * output 2), sensitivity XDN 1/8, CTRIM 20 pF, input current 1/8, charge current 1/16. The TSI's
 * digital part runs on the 12 MHz FRO here (NXP's example uses clk_in, the crystal oscillator,
 * which this firmware does not start).
 *
 * Each read is one scan started by software. With these settings the counter falls when a finger is
 * on the pad: measured on the board (2026-11-23) 1232 counts untouched, 22 to 31 counts less with
 * a finger, and no change at all between scans without one. board_touch_read() reports the fall. */
#include "touch.h"

#include "board_hal.h"
#include "edgeist_board.h"

#define TOUCH_CHANNEL 3U
#define SCAN_TIMEOUT_MS 5U
#define BASELINE_SCANS 16U
/* The baseline follows the counter (by 1/256 of the difference per read, about 10 s at 25 reads per
 * second) while the difference is at most this many counts: slow drift with temperature, not a
 * finger (about 25 counts). */
#define DRIFT_LIMIT 8
#define DATA_FLAGS (TSI_DATA_EOSF_MASK | TSI_DATA_OVERRUNF_MASK | TSI_DATA_OUTRGF_MASK)

static int32_t g_baseline_q8; /* baseline x 256 */
static int g_started;

static int scan(uint16_t* counter)
{
    TSI0->DATA = (TSI0->DATA & ~DATA_FLAGS) | TSI_DATA_EOSF_MASK; /* clear the end-of-scan flag */
    TSI0->GENCS |= TSI_GENCS_SWTS_MASK;
    const uint32_t start = board_millis();
    while ((TSI0->DATA & TSI_DATA_EOSF_MASK) == 0U) {
        if (board_millis() - start > SCAN_TIMEOUT_MS) {
            return -1;
        }
    }
    *counter = (uint16_t)(TSI0->DATA & TSI_DATA_TSICNT_MASK);
    TSI0->DATA = (TSI0->DATA & ~DATA_FLAGS) | TSI_DATA_EOSF_MASK;
    return 0;
}

int board_touch_start(uint32_t* baseline)
{
    CLOCK_SetClkDiv(kCLOCK_DivTsiClk, 1U);
    CLOCK_AttachClk(kFRO12M_to_TSI);
    (void)CLOCK_SetupClk16KClocking(kCLOCK_Clk16KToVsys); /* as NXP's example */
    CLOCK_EnableClock(kCLOCK_Tsi);
    RESET_PeripheralReset(kTSI_RST_SHIFT_RSTn);

    /* P1_3: analog function TSI0_CH3, digital input off, no pull. */
    CLOCK_EnableClock(kCLOCK_Port1);
    PORT1->PCR[3] = PORT_PCR_MUX(0U);

    TSI0->GENCS = 0U;
    TSI0->CONFIG = TSI_CONFIG_MODE(0U) | TSI_CONFIG_TSICH(TOUCH_CHANNEL) | TSI_CONFIG_S_SEN(0U) | TSI_CONFIG_S_XDN(1U)
        | TSI_CONFIG_S_CTRIM(7U) | TSI_CONFIG_S_XIN(0U) | TSI_CONFIG_S_XCH(0U);
    TSI0->SINC = TSI_SINC_CUTOFF(0U) | TSI_SINC_ORDER(0U) | TSI_SINC_DECIMATION(7U);
    TSI0->SSC0 = TSI_SSC0_PRBS_OUTSEL(2U) | TSI_SSC0_SSC_MODE(0U) | TSI_SSC0_CHARGE_NUM(2U) | TSI_SSC0_BASE_NOCHARGE_NUM(1U)
        | TSI_SSC0_SSC_PRESCALE_NUM(0U);
    TSI0->GENCS = TSI_GENCS_SETCLK(0U) | TSI_GENCS_DVOLT(2U) | TSI_GENCS_STM(0U) | TSI_GENCS_TSIEN_MASK;

    uint32_t sum = 0;
    for (unsigned i = 0; i < BASELINE_SCANS; ++i) {
        uint16_t counter = 0;
        if (scan(&counter) != 0) {
            return -1;
        }
        sum += counter;
    }
    g_baseline_q8 = (int32_t)(sum * 256U / BASELINE_SCANS);
    *baseline = sum / BASELINE_SCANS;
    g_started = 1;
    return 0;
}

int board_touch_read(int32_t* delta)
{
    uint16_t counter = 0;
    if (!g_started || scan(&counter) != 0) {
        return -1;
    }
    const int32_t fall_q8 = g_baseline_q8 - (int32_t)counter * 256;
    if (fall_q8 <= DRIFT_LIMIT * 256 && fall_q8 >= -DRIFT_LIMIT * 256) {
        g_baseline_q8 -= fall_q8 / 256;
    }
    *delta = (fall_q8 >= 0 ? fall_q8 + 128 : fall_q8 - 128) / 256; /* rounded to whole counts */
    return 0;
}
