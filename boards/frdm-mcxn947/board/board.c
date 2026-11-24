/* FRDM-MCXN947: edgeist_board.h on the MCUXpresso SDK drivers. Written by hand, without the
 * MCUXpresso Config Tools; the sequences follow the SDK board files of the FRDM-MCXN947.
 *
 * Clock: core 150 MHz, the maximum of the MCXN947: DCDC and core LDO at 1.2 V (overdrive),
 * 3 flash wait states, SRAM timing for 1.2 V, FRO HF 48 MHz -> PLL0 (N=8, M=50, P=1) ->
 * main clock. The LPCAC flash cache is enabled by SystemInit().
 * Tick: SysTick, 1 ms.
 * Console: LP_FLEXCOMM4 as LPUART, P1_8 RX / P1_9 TX (ALT2), FRO 12 MHz, 115200 8N1: the
 * virtual COM port of the MCU-Link.
 * LEDs (RGB LED, active low): green P0_27 (OK), blue P1_2 (no network link), red P0_10 (error).
 * Cores: only core 0 runs.
 */
#include <stdio.h>

#include "board_hal.h"
#include "edgeist_board.h"
#include "fsl_flash.h"
#include "fsl_flash_ffr.h"
#include "fsl_lpuart.h"
#include "fsl_spc.h"

#define CORE_CLOCK_HZ 150000000U
#define CONSOLE_UART LPUART4
#define CONSOLE_CLOCK_HZ 12000000U

static volatile uint32_t g_millis;

/* Called by SystemInit() before the startup code copies .data and clears .bss: the RAM of the
 * linker script spans all SRAM banks, so all of them must be clocked first. */
void SystemInitHook(void)
{
    CLOCK_EnableClock(kCLOCK_Sram1);
    CLOCK_EnableClock(kCLOCK_Sram2);
    CLOCK_EnableClock(kCLOCK_Sram3);
    CLOCK_EnableClock(kCLOCK_Sram4);
    CLOCK_EnableClock(kCLOCK_Sram5);
    CLOCK_EnableClock(kCLOCK_Sram6);
    CLOCK_EnableClock(kCLOCK_Sram7);
}

void SysTick_Handler(void)
{
    g_millis = g_millis + 1U;
}

void board_pin_mux(PORT_Type* port, uint32_t pin, uint32_t mux)
{
    const port_pin_config_t config = {
        .pullSelect = kPORT_PullDisable,
        .pullValueSelect = kPORT_LowPullResistor,
        .slewRate = kPORT_FastSlewRate,
        .passiveFilterEnable = kPORT_PassiveFilterDisable,
        .openDrainEnable = kPORT_OpenDrainDisable,
        .driveStrength = kPORT_LowDriveStrength,
        .mux = mux,
        .inputBuffer = kPORT_InputBufferEnable,
        .invertInput = kPORT_InputNormal,
        .lockRegister = kPORT_UnlockRegister,
    };
    PORT_SetPinConfig(port, pin, &config);
}

static void clock_config(void)
{
    CLOCK_EnableClock(kCLOCK_Scg);
    CLOCK_AttachClk(kFRO12M_to_MAIN_CLK); /* run from FRO 12 MHz while the PLL is changed */

    /* 150 MHz needs the overdrive voltage (1.2 V) on the DCDC and the core LDO. */
    const spc_active_mode_dcdc_option_t dcdc = {
        .DCDCVoltage = kSPC_DCDC_OverdriveVoltage,
        .DCDCDriveStrength = kSPC_DCDC_NormalDriveStrength,
    };
    (void)SPC_SetActiveModeDCDCRegulatorConfig(SPC0, &dcdc);
    const spc_active_mode_core_ldo_option_t ldo = {
        .CoreLDOVoltage = kSPC_CoreLDO_OverDriveVoltage,
        .CoreLDODriveStrength = kSPC_CoreLDO_NormalDriveStrength,
    };
    (void)SPC_SetActiveModeCoreLDORegulatorConfig(SPC0, &ldo);
    FMU0->FCTRL = (FMU0->FCTRL & ~((uint32_t)FMU_FCTRL_RWSC_MASK)) | FMU_FCTRL_RWSC(0x3U); /* flash wait states */
    const spc_sram_voltage_config_t sram = {
        .operateVoltage = kSPC_sramOperateAt1P2V,
        .requestVoltageUpdate = true,
    };
    SPC_SetSRAMOperateVoltage(SPC0, &sram);

    (void)CLOCK_SetupFROHFClocking(48000000U);
    const pll_setup_t pll0 = {
        .pllctrl = SCG_APLLCTRL_SOURCE(1U) | SCG_APLLCTRL_SELI(27U) | SCG_APLLCTRL_SELP(13U), /* source: FRO HF 48 MHz */
        .pllndiv = SCG_APLLNDIV_NDIV(8U),
        .pllpdiv = SCG_APLLPDIV_PDIV(1U),
        .pllmdiv = SCG_APLLMDIV_MDIV(50U),
        .pllRate = CORE_CLOCK_HZ,
    };
    (void)CLOCK_SetPLL0Freq(&pll0);
    CLOCK_SetPll0MonitorMode(kSCG_Pll0MonitorDisable);
    CLOCK_AttachClk(kPLL0_to_MAIN_CLK);
    CLOCK_SetClkDiv(kCLOCK_DivAhbClk, 1U);
    SystemCoreClock = CORE_CLOCK_HZ;
}

static void led_config(void)
{
    CLOCK_EnableClock(kCLOCK_Port0);
    CLOCK_EnableClock(kCLOCK_Port1);
    CLOCK_EnableClock(kCLOCK_Gpio0);
    CLOCK_EnableClock(kCLOCK_Gpio1);
    RESET_ClearPeripheralReset(kGPIO0_RST_SHIFT_RSTn);
    RESET_ClearPeripheralReset(kGPIO1_RST_SHIFT_RSTn);
    board_pin_mux(PORT0, 10U, 0U);
    board_pin_mux(PORT0, 27U, 0U);
    board_pin_mux(PORT1, 2U, 0U);
    const gpio_pin_config_t off = { kGPIO_DigitalOutput, 1U }; /* active low: 1 = off */
    GPIO_PinInit(GPIO0, 10U, &off);
    GPIO_PinInit(GPIO0, 27U, &off);
    GPIO_PinInit(GPIO1, 2U, &off);
}

static void console_config(void)
{
    board_pin_mux(PORT1, 8U, 2U); /* FC4_P0: RX */
    board_pin_mux(PORT1, 9U, 2U); /* FC4_P1: TX */
    CLOCK_SetClkDiv(kCLOCK_DivFlexcom4Clk, 1U);
    CLOCK_AttachClk(kFRO12M_to_FLEXCOMM4);
    RESET_ClearPeripheralReset(kFC4_RST_SHIFT_RSTn);
    lpuart_config_t config;
    LPUART_GetDefaultConfig(&config);
    config.baudRate_Bps = 115200U;
    config.enableTx = true;
    config.enableRx = true;
    (void)LPUART_Init(CONSOLE_UART, &config, CONSOLE_CLOCK_HZ); /* also selects LPUART in LP_FLEXCOMM4 */
    /* Unbuffered: every printf goes out at once and stdio needs no heap for a buffer. */
    setvbuf(stdout, NULL, _IONBF, 0);
}

/* printf -> _write (startup/syscalls.c) -> __io_putchar -> LPUART4. */
int __io_putchar(int ch)
{
    const uint8_t byte = (uint8_t)ch;
    (void)LPUART_WriteBlocking(CONSOLE_UART, &byte, 1U);
    return ch;
}

void board_init(void)
{
    clock_config();
    (void)SysTick_Config(SystemCoreClock / 1000U);
    led_config();
    console_config();
}

const char* board_name(void)
{
    return "FRDM-MCXN947";
}

uint32_t board_core_clock_hz(void)
{
    return SystemCoreClock;
}

uint32_t board_millis(void)
{
    return g_millis;
}

void board_led(board_led_t led, int on)
{
    const uint32_t level = on ? 0U : 1U; /* active low */
    switch (led) {
    case BOARD_LED_OK:
        GPIO_PinWrite(GPIO0, 27U, level);
        break;
    case BOARD_LED_NETWORK:
        GPIO_PinWrite(GPIO1, 2U, level);
        break;
    case BOARD_LED_ERROR:
        GPIO_PinWrite(GPIO0, 10U, level);
        break;
    }
}

/* The 128-bit UUID of the chip from the flash FFR (boot ROM API), folded into three words.
 *
 * FFR_GetUUID() needs FFR_Init() first: it takes the address from the FFR fields of the flash
 * config, and FLASH_Init() leaves them at 0. Without FFR_Init() the ROM returned the first 16 bytes
 * of the flash, the vector table of the running firmware (stack pointer, reset, NMI and HardFault
 * vector), and still reported kStatus_Success. Every firmware whose HardFault handler sat elsewhere
 * then had another MAC address (found on the board, 2026-11-23). With FFR_Init() it returns the
 * same 16 bytes in every firmware, the ones the chip shows at 0x01100000. */
void board_unique_id(uint32_t uid[3])
{
    static flash_config_t flash;
    uint32_t uuid[4] = { 0U, 0U, 0U, 0U };
    status_t status = FLASH_Init(&flash);
    if (status == kStatus_Success) {
        status = FFR_Init(&flash);
    }
    if (status == kStatus_Success) {
        status = FFR_GetUUID(&flash, (uint8_t*)uuid);
    }
    if (status != kStatus_Success) {
        /* Then every FRDM-MCXN947 gets the same MAC address: say so. */
        printf("Board: no UUID from the flash FFR (status %ld)\r\n", (long)status);
        uuid[0] = 0U;
        uuid[1] = 0U;
        uuid[2] = 0U;
        uuid[3] = 0U;
    }
    uid[0] = uuid[0];
    uid[1] = uuid[1];
    uid[2] = uuid[2] ^ uuid[3];
}
