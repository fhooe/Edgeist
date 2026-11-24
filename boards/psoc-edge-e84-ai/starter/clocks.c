/* The starter's clocks: the Cortex-M55 at its maximum, 400 MHz. Written by hand.
 *
 * The boot firmware leaves the system in the HP power profile with clock path 0 at 200 MHz (the
 * IHO, 50 MHz, through DPLL_LP0: x40 / 10) and every used clock root on it: CLK_HF0 (Cortex-M33)
 * and CLK_HF1 (Cortex-M55, the bus clock of SMIF0, SoCMEM, SDHC, USB) undivided, CLK_HF3 (the
 * interface clock of SMIF0, the QSPI flash) and CLK_HF10 (peripherals) divided by 2. The starter
 * doubles path 0 to 400 MHz and divides so that only the Cortex-M55 gets faster:
 *
 *   CLK_HF0   /2  200 MHz  Cortex-M33; NNLite, the neural processing unit (PERI0 group 4: the
 *                          firmware switches its clock on when it uses it, platform/psoc_edge)
 *   CLK_HF1   /1  400 MHz  Cortex-M55, its TCMs, bus clock of SMIF0, SoCMEM, SDHC, USB, PDM
 *   CLK_HF2   /2  200 MHz  SoCMEM
 *   CLK_HF3   /4  100 MHz  SMIF0 interface (the QSPI flash keeps its clock)
 *   CLK_HF10  /4  100 MHz  peripherals (SCB, TCPWM: the console keeps its baud rate)
 *
 * and switches on the roots of further peripheral clock groups, which the boot firmware leaves off:
 * CLK_HF4 400 MHz, CLK_HF5 200 MHz (among others the SDHC of the WLAN), CLK_HF6 200 MHz, CLK_HF7
 * 50 MHz (the audio clock: the PDM microphones), CLK_HF9 80 MHz, CLK_HF11 200 MHz, CLK_HF13 100 MHz,
 * all from path 0, and CLK_HF8, the reference of the USB PHY: 24 MHz straight from the kit's
 * oscillator through path 4 (no PLL in between, as in Infineon's configuration of this kit for USB
 * cameras), or 50 MHz from path 0 without the oscillator. (CLK_HF12 stays off. Exact audio rates
 * would need the crystal and a second PLL; the microphones only give sound levels.)
 *
 * The reference of the PLL becomes the kit's external 24 MHz oscillator (EXT_CLK at P7.4, x50 / 3):
 * the IHO is not accurate enough for USB high speed (+-500 ppm needed). Without the oscillator the
 * PLL stays on the IHO (x8).
 *
 * While the PLL changes, these roots run from the IHO directly (the first clock path without a
 * PLL), so the starter can do it from the QSPI flash it runs from. */
#include "board_layout.h"
#include "cy_gpio.h"
#include "cy_sysclk.h"
#include "cy_syslib.h"
#include "starter.h"

#define IHO_HZ 50000000UL
#define PATH0_HZ 400000000UL
#define PLL_LOCK_TIMEOUT_US 10000UL
#define DIRECT_PATH ((cy_en_clkhf_in_sources_t)CY_SRSS_NUM_PLL) /* the first path without a PLL */
#define USB_PATH (CY_SRSS_NUM_PLL + 1U) /* the second one: the oscillator for CLK_HF8 */

static const struct {
    uint32_t root;
    cy_en_clkhf_dividers_t divider;
} k_roots[] = {
    { 0U, CY_SYSCLK_CLKHF_DIVIDE_BY_2 },
    { 1U, CY_SYSCLK_CLKHF_NO_DIVIDE },
    { 2U, CY_SYSCLK_CLKHF_DIVIDE_BY_2 },
    { 3U, CY_SYSCLK_CLKHF_DIVIDE_BY_4 },
    { 10U, CY_SYSCLK_CLKHF_DIVIDE_BY_4 },
};
#define ROOT_COUNT (sizeof(k_roots) / sizeof(k_roots[0]))

/* Roots the boot firmware leaves off; they clock peripheral groups of the firmware. */
static const struct {
    uint32_t root;
    cy_en_clkhf_dividers_t divider;
} k_more_roots[] = {
    { 4U, CY_SYSCLK_CLKHF_NO_DIVIDE }, /* 400 MHz */
    { 5U, CY_SYSCLK_CLKHF_DIVIDE_BY_2 }, /* 200 MHz: PERI1 clock group 2 (SDHC: the WLAN), PERI0 group 3 */
    { 6U, CY_SYSCLK_CLKHF_DIVIDE_BY_2 }, /* 200 MHz: PERI1 group 3, PERI0 group 4 */
    { 7U, CY_SYSCLK_CLKHF_DIVIDE_BY_8 }, /* 50 MHz: PERI1 group 1 (PDM, TDM) */
    { 8U, CY_SYSCLK_CLKHF_DIVIDE_BY_8 }, /* 50 MHz */
    { 9U, CY_SYSCLK_CLKHF_DIVIDE_BY_5 }, /* 80 MHz: PERI0 group 2 */
    { 11U, CY_SYSCLK_CLKHF_DIVIDE_BY_2 }, /* 200 MHz: PERI0 group 8 */
    { 13U, CY_SYSCLK_CLKHF_DIVIDE_BY_4 }, /* 100 MHz: PERI0 groups 6 and 9 */
};
#define MORE_ROOT_COUNT (sizeof(k_more_roots) / sizeof(k_more_roots[0]))

int starter_clocks_to_maximum(void)
{
    /* 1. The roots onto the IHO, with their present dividers (50 MHz or less). */
    (void)Cy_SysClk_ClkPathSetSource((uint32_t)DIRECT_PATH, CY_SYSCLK_CLKPATH_IN_IHO);
    for (uint32_t i = 0; i < ROOT_COUNT; ++i) {
        (void)Cy_SysClk_ClkHfSetSource(k_roots[i].root, DIRECT_PATH);
    }

    /* 2. DPLL_LP0 (path 0) to 400 MHz, from the external oscillator, else from the IHO. */
    (void)Cy_SysClk_PllDisable(0U);
    Cy_GPIO_Pin_SecFastInit(GPIO_PRT7, 4U, CY_GPIO_DM_HIGHZ, 0U, P7_4_SRSS_EXT_CLK);
    Cy_SysClk_ExtClkSetFrequency(BOARD_EXT_CLK_HZ);
    int result = 0;
    uint32_t reference = 0U;
    static const struct {
        cy_en_clkpath_in_sources_t source;
        uint32_t hz;
    } k_references[] = { { CY_SYSCLK_CLKPATH_IN_EXT, BOARD_EXT_CLK_HZ }, { CY_SYSCLK_CLKPATH_IN_IHO, IHO_HZ } };
    for (uint32_t i = 0; i < 2U; ++i) {
        reference = i;
        const cy_stc_pll_config_t pll = {
            .inputFreq = k_references[i].hz,
            .outputFreq = PATH0_HZ,
            .lfMode = false,
            .outputMode = CY_SYSCLK_FLLPLL_OUTPUT_AUTO,
        };
        (void)Cy_SysClk_ClkPathSetSource(0U, k_references[i].source);
        result = Cy_SysClk_PllConfigure(0U, &pll) == CY_SYSCLK_SUCCESS && Cy_SysClk_PllEnable(0U, PLL_LOCK_TIMEOUT_US) == CY_SYSCLK_SUCCESS ? 0 : -1;
        if (result == 0) {
            break;
        }
        (void)Cy_SysClk_PllDisable(0U);
    }
    /* (If neither locks, the roots stay on the IHO: slower, but running.) */

    /* 3. The new dividers while still on the IHO, then back onto path 0. */
    if (result == 0) {
        for (uint32_t i = 0; i < ROOT_COUNT; ++i) {
            (void)Cy_SysClk_ClkHfSetDivider(k_roots[i].root, k_roots[i].divider);
        }
        for (uint32_t i = 0; i < ROOT_COUNT; ++i) {
            (void)Cy_SysClk_ClkHfSetSource(k_roots[i].root, CY_SYSCLK_CLKHF_IN_CLKPATH0);
        }
        /* 4. The roots that were off: divider, source, on. */
        for (uint32_t i = 0; i < MORE_ROOT_COUNT; ++i) {
            (void)Cy_SysClk_ClkHfSetDivider(k_more_roots[i].root, k_more_roots[i].divider);
            (void)Cy_SysClk_ClkHfSetSource(k_more_roots[i].root, CY_SYSCLK_CLKHF_IN_CLKPATH0);
            (void)Cy_SysClk_ClkHfEnable(k_more_roots[i].root);
        }
        /* 5. With the oscillator: CLK_HF8, the reference of the USB PHY, straight from it (path 4,
              without a PLL) instead of 50 MHz from path 0. Source first, then the divider, so that
              the root never runs faster than 50 MHz. */
        if (k_references[reference].source == CY_SYSCLK_CLKPATH_IN_EXT) {
            (void)Cy_SysClk_ClkPathSetSource(USB_PATH, CY_SYSCLK_CLKPATH_IN_EXT);
            (void)Cy_SysClk_ClkHfSetSource(8U, (cy_en_clkhf_in_sources_t)USB_PATH);
            (void)Cy_SysClk_ClkHfSetDivider(8U, CY_SYSCLK_CLKHF_NO_DIVIDE);
        }
    }
    SystemCoreClockUpdate();
    return result;
}
