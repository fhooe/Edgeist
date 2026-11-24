/* PSOC Edge E84 AI Kit: SystemInit() and the clock variables of the PDL on the Cortex-M55. Written
 * by hand. The clocks are set by the boot firmware and the starter; the Cortex-M55 only reads them
 * (its core clock is CLK_HF1). The PDL computes every clock from its sources: the frequency of the
 * external oscillator (the reference of path 0) is one it cannot measure, so it is set here, as in
 * the starter. */
#include <stdint.h>

#include "board_layout.h"
#include "cy_device.h"
#include "cy_device_headers.h"
#include "cy_sysclk.h"
#include "cy_syslib.h"

uint32_t SystemCoreClock = 200000000UL;
uint32_t cy_delayFreqHz = 200000000UL;
uint32_t cy_delayFreqKhz = 200000UL;
uint32_t cy_delayFreqMhz = 200UL;
uint32_t cy_AhbFreqHz = 200000000UL;

void SystemCoreClockUpdate(void)
{
    SystemCoreClock = Cy_SysClk_ClkHfGetFrequency(CY_SYSCLK_CLK_CORE_HF_PATH_NUM);
    cy_delayFreqHz = SystemCoreClock;
    cy_delayFreqMhz = (SystemCoreClock + 999999UL) / 1000000UL;
    cy_delayFreqKhz = (SystemCoreClock + 999UL) / 1000UL;
    cy_AhbFreqHz = Cy_SysClk_ClkHfGetFrequency(0UL);
}

void SystemInit(void)
{
    Cy_PDL_Init(CY_DEVICE_CFG);
    Cy_SysClk_ExtClkSetFrequency(BOARD_EXT_CLK_HZ);
    SystemCoreClockUpdate();
}
