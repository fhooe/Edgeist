/* The starter of the PSOC Edge E84 AI Kit: the secure Cortex-M33 program that the boot firmware of
 * the chip runs first (from the QSPI flash at 0x60100000). Written by hand, without the Device
 * Configurator. It brings the chip up for the Edgeist firmware, which runs non-secure on the
 * Cortex-M55, and then has nothing more to do:
 *
 *   1. clocks at their maximum (clocks.c); console on SCB2 (the USB-UART of the KitProg3: P6.7 TX,
 *      P6.5 RX, 115200 baud), LED1 on;
 *   2. power for the application domain (Cortex-M55 and its TCMs) and the SoCMEM;
 *   3. the memories of the firmware (SoCMEM, QSPI flash, HyperRAM) non-secure, the SAU set up
 *      (protection.c);
 *   4. the Cortex-M55 started at the firmware's vector table (board_layout.h), where it waits;
 *   5. pins and peripherals handed to the non-secure side, among them NNLite, the neural
 *      processing unit, with its two bus masters (protection.c);
 *   6. the handoff record written: the firmware goes on;
 *   7. the Cortex-M33 sleeps in SRAM with its interrupts off, so that it never reads the QSPI
 *      flash again while the firmware writes checkpoints into it.
 *
 * Clocks (clocks.c): Cortex-M33 200 MHz, Cortex-M55 400 MHz, SoCMEM 200 MHz, QSPI interface and
 * peripherals 100 MHz. */
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "board_layout.h"
#include "cy_device_headers.h"
#include "cy_gpio.h"
#include "cy_scb_uart.h"
#include "cy_sysclk.h"
#include "cy_syslib.h"
#include "cy_syspm_pdcm.h"
#include "starter.h"
#include "system_edge.h"

#ifndef STARTER_VERSION
#define STARTER_VERSION "dev"
#endif

#define CONSOLE_SCB SCB2
#define CONSOLE_BAUD 115200UL
#define CONSOLE_OVERSAMPLE 10UL
#define CONSOLE_DIVIDER 1U /* 16-bit divider 1 of the SCB2's clock group */

#define CM55_START_WAIT_US 10UL

/* The secure alias of a non-secure address (address bit 28). */
#define SECURE_ALIAS(address) ((address) | 0x10000000UL)

static void console_init(void)
{
    /* The boot firmware leaves every pin non-secure; the starter takes the console pins and the
       LED for itself until it hands the chip to the Cortex-M55 (starter_release_pins()). */
    Cy_GPIO_Pin_SecFastInit(GPIO_PRT6, 7U, CY_GPIO_DM_STRONG_IN_OFF, 1U, P6_7_SCB2_UART_TX);
    Cy_GPIO_Pin_SecFastInit(GPIO_PRT6, 5U, CY_GPIO_DM_HIGHZ, 1U, P6_5_SCB2_UART_RX);

    Cy_SysClk_PeriGroupSlaveInit(CY_MMIO_SCB2_PERI_NR, CY_MMIO_SCB2_GROUP_NR, CY_MMIO_SCB2_SLAVE_NR, CY_MMIO_SCB2_CLK_HF_NR);
    const uint32_t group = (1UL << PERI_PCLK_GR_NUM_Pos) | (0UL << PERI_PCLK_INST_NUM_Pos);
    const uint32_t source_hz = Cy_SysClk_ClkHfGetFrequency(CY_MMIO_SCB2_CLK_HF_NR);
    const uint32_t divider = (source_hz + (CONSOLE_BAUD * CONSOLE_OVERSAMPLE) / 2UL) / (CONSOLE_BAUD * CONSOLE_OVERSAMPLE) - 1UL;
    Cy_SysClk_PeriPclkDisableDivider((en_clk_dst_t)group, CY_SYSCLK_DIV_16_BIT, CONSOLE_DIVIDER);
    Cy_SysClk_PeriPclkSetDivider((en_clk_dst_t)group, CY_SYSCLK_DIV_16_BIT, CONSOLE_DIVIDER, divider);
    Cy_SysClk_PeriPclkEnableDivider((en_clk_dst_t)group, CY_SYSCLK_DIV_16_BIT, CONSOLE_DIVIDER);
    Cy_SysClk_PeriPclkAssignDivider(PCLK_SCB2_CLOCK_SCB_EN, CY_SYSCLK_DIV_16_BIT, CONSOLE_DIVIDER);

    static const cy_stc_scb_uart_config_t config = {
        .uartMode = CY_SCB_UART_STANDARD,
        .oversample = CONSOLE_OVERSAMPLE,
        .dataWidth = 8UL,
        .parity = CY_SCB_UART_PARITY_NONE,
        .stopBits = CY_SCB_UART_STOP_BITS_1,
        .breakWidth = 11UL,
        .rxFifoTriggerLevel = 63UL,
        .txFifoTriggerLevel = 63UL,
    };
    (void)Cy_SCB_UART_Init(CONSOLE_SCB, &config, NULL);
    Cy_SCB_UART_Enable(CONSOLE_SCB);
}

void starter_console_write(const char* text, int length)
{
    for (int i = 0; i < length; ++i) {
        while (Cy_SCB_UART_Put(CONSOLE_SCB, (uint32_t)(uint8_t)text[i]) == 0UL) {
        }
    }
}

void starter_print(const char* format, ...)
{
    char line[192];
    va_list arguments;
    va_start(arguments, format);
    const int length = vsnprintf(line, sizeof(line), format, arguments);
    va_end(arguments);
    if (length > 0) {
        starter_console_write(line, length < (int)sizeof(line) ? length : (int)sizeof(line) - 1);
    }
}

static void console_drain(void)
{
    while (!Cy_SCB_UART_IsTxComplete(CONSOLE_SCB)) {
    }
}

/* The end of the starter: in SRAM, interrupts off. */
__attribute__((section(".cy_ramfunc"), noinline, noreturn)) static void sleep_forever(void)
{
    __disable_irq();
    for (;;) {
        __DSB();
        __WFI();
    }
}

static __attribute__((noreturn)) void stop(const char* why)
{
    starter_print("starter: %s; the Cortex-M55 is not started\r\n", why);
    console_drain();
    sleep_forever();
}

/* A firmware at BOARD_FIRMWARE_VECTORS: its initial stack pointer in the DTCM of the Cortex-M55
   (0x20000000, 256 KiB) and its reset handler in the firmware's part of the QSPI flash. */
static int firmware_present(uint32_t* stack, uint32_t* reset)
{
    const volatile uint32_t* vectors = (const volatile uint32_t*)SECURE_ALIAS(BOARD_FIRMWARE_VECTORS);
    *stack = vectors[0];
    *reset = vectors[1];
    const uint32_t flash_start = BOARD_QSPI_BASE + BOARD_QSPI_FIRMWARE_OFFSET;
    const uint32_t flash_end = BOARD_QSPI_BASE + BOARD_QSPI_CHECKPOINT_OFFSET;
    return *stack > 0x20000000UL && *stack <= 0x20040000UL && (*reset & 1UL) != 0UL && *reset >= flash_start && *reset < flash_end;
}

int main(void)
{
    const int clocks = starter_clocks_to_maximum();
    console_init();
    Cy_GPIO_Pin_SecFastInit(GPIO_PRT10, 7U, CY_GPIO_DM_STRONG_IN_OFF, 1U, HSIOM_SEL_GPIO); /* LED1 on */
    const uint32_t cm33_hz = Cy_SysClk_ClkHfGetFrequency(0UL);
    const uint32_t cm55_hz = Cy_SysClk_ClkHfGetFrequency(1UL);
    starter_print("\r\nEdgeist starter %s on KIT_PSE84_AI: Cortex-M33 %lu MHz, Cortex-M55 %lu MHz, peripherals %lu MHz (%s)\r\n",
        STARTER_VERSION, (unsigned long)(cm33_hz / 1000000UL), (unsigned long)(cm55_hz / 1000000UL),
        (unsigned long)(Cy_SysClk_ClkHfGetFrequency(CY_SYSCLK_CLK_PERI_HF_PATH_NUM) / 1000000UL),
        Cy_SysClk_ClkPathGetSource(0U) == CY_SYSCLK_CLKPATH_IN_EXT ? "24 MHz oscillator" : "internal oscillator");
    if (clocks != 0) {
        starter_print("starter: the PLL of clock path 0 did not lock; the clocks run from the IHO (50 MHz)\r\n");
    }
    if (Cy_SysClk_ClkPathGetSource(0U) != CY_SYSCLK_CLKPATH_IN_EXT) {
        starter_print("starter: no 24 MHz oscillator at P7.4; USB high speed needs it\r\n");
    }

    /* --- Power: the application domain (Cortex-M55 with its TCMs) and the SoCMEM ----------------- */
    Cy_System_EnablePD1();
    Cy_SysClk_PeriGroupSlaveInit(CY_MMIO_CM55_TCM_512K_PERI_NR, CY_MMIO_CM55_TCM_512K_GROUP_NR, CY_MMIO_CM55_TCM_512K_SLAVE_NR,
        CY_MMIO_CM55_TCM_512K_CLK_HF_NR);
    (void)cy_pd_pdcm_clear_dependency(CY_PD_PDCM_APPCPU, CY_PD_PDCM_SYSCPU); /* set by the boot firmware */
    Cy_SysEnableSOCMEM(true);

    uint32_t stack = 0;
    uint32_t reset = 0;
    if (!firmware_present(&stack, &reset)) {
        starter_print("starter: no firmware at 0x%08lx (stack 0x%08lx, reset 0x%08lx)\r\n", (unsigned long)BOARD_FIRMWARE_VECTORS,
            (unsigned long)stack, (unsigned long)reset);
        stop("flash the firmware (boards/psoc-edge-e84-ai/tools/flash.sh)");
    }

    /* --- Memories of the firmware: non-secure; the SAU: non-secure aliases non-secure ------------- */
    if (starter_open_memories() != 0) {
        stop("the memory protection (MPC) could not be set");
    }
    /* The HyperRAM is an addition: without it the firmware still runs (from the SoCMEM). */
    const int hyperram = starter_open_hyperram();
    if (hyperram != 0) {
        starter_print("starter: the protection (MPC) of the HyperRAM on SMIF1 could not be set; the firmware runs without it\r\n");
    }
    starter_enable_sau();
    /* The die ID of the chip, in the non-secure part of the RRAM's protected area: readable now that
       the SAU makes the access non-secure. */
    const uint64_t unique_id = Cy_SysLib_GetUniqueId();
    /* The handoff record (non-secure alias): not handed over yet. The SoCMEM keeps its content over
       a reset, so the record of the last start may still be there. */
    board_handoff_t* const handoff = BOARD_HANDOFF;
    memset((void*)handoff, 0, sizeof(*handoff));
    __DSB();
    if (starter_open_cm55_tcm() != 0) {
        stop("the peripheral protection (PPC) of the Cortex-M55's TCMs could not be set");
    }

    /* NNLite, the neural processing unit, is an addition like the HyperRAM: without its bus masters
       the firmware computes every layer itself (and says why its accelerator does not initialise). */
    const int npu = starter_open_npu();
    if (npu != 0) {
        starter_print("starter: the bus masters of NNLite are not in a protection context of the firmware; it runs without the NPU\r\n");
    }

    /* --- The Cortex-M55: started, it waits for the handoff record ------------------------------------ */
    starter_print("starter: chip %08lx%08lx; Cortex-M55 firmware at 0x%08lx (reset handler 0x%08lx); handing over\r\n",
        (unsigned long)(unique_id >> 32U), (unsigned long)unique_id, (unsigned long)BOARD_FIRMWARE_VECTORS, (unsigned long)reset);
    console_drain();
    Cy_SysEnableCM55(MXCM55, BOARD_FIRMWARE_VECTORS, CM55_START_WAIT_US);

    /* --- Pins and peripherals: from here on the starter reaches no peripheral through its secure
       alias any more, and prints nothing. ------------------------------------------------------------- */
    starter_release_pins();
    starter_configure_masters();
    if (starter_open_peripherals() != 0) {
        sleep_forever(); /* the firmware keeps waiting; the console belongs to it already */
    }

    handoff->starter_version = BOARD_STARTER_VERSION;
    handoff->features = (hyperram == 0 ? BOARD_FEATURE_HYPERRAM : 0UL) | (npu == 0 ? BOARD_FEATURE_NNLITE : 0UL);
    handoff->cm55_clock_hz = cm55_hz;
    handoff->unique_id[0] = (uint32_t)unique_id;
    handoff->unique_id[1] = (uint32_t)(unique_id >> 32U);
    __DSB();
    handoff->magic = BOARD_HANDOFF_MAGIC;
    __DSB();
    sleep_forever();
}
