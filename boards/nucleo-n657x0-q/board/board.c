/* NUCLEO-N657X0-Q: edgeist_board.h on the STM32N6 HAL. Written by hand, without STM32CubeMX;
 * the clock sequence follows ST's template project for this board (STM32CubeN6).
 *
 * Boot: development boot (BOOT1 on 2-3). The debugger loads the image into AXISRAM and starts
 * it (boards/nucleo-n657x0-q/tools); the core runs secure and privileged.
 * Clock: HSI 64 MHz -> PLL1 (M=4, N=100: 1600 MHz) -> IC1 /2 = CPU 800 MHz, the maximum of the
 * STM32N657; IC2 /4 = 400 MHz system bus, IC6 /4 and IC11 /4 = 400 MHz; AHB /2 = 200 MHz.
 * 800 MHz needs voltage scale 0 and the overdrive voltage of the external SMPS of the board
 * (PB12 high; NUCLEO board revision C01 or later, see BSP_SMPS_Init() in ST's BSP).
 * Caches: I- and D-cache on; DMA_RAM (0x341F0000, 64 KiB) non-cacheable for the Ethernet DMA.
 * Console: USART1 on PE5 (TX) / PE6 (RX), AF7: the virtual COM port of the STLINK-V3.
 * LEDs (active low): green PG0 (OK), blue PG8 (no network link), red PG10 (error).
 */
#include <stdio.h>

#include "board_hal.h"
#include "edgeist_board.h"

static UART_HandleTypeDef g_console;

static void mpu_config(void)
{
    MPU_Region_InitTypeDef region = { 0 };
    MPU_Attributes_InitTypeDef attributes = { 0 };

    HAL_MPU_Disable();
    region.Enable = MPU_REGION_ENABLE;
    region.Number = MPU_REGION_NUMBER0;
    region.BaseAddress = 0x341F0000UL;
    region.LimitAddress = 0x341FFFFFUL;
    region.AttributesIndex = MPU_ATTRIBUTES_NUMBER0;
    region.AccessPermission = MPU_REGION_ALL_RW;
    region.DisableExec = MPU_INSTRUCTION_ACCESS_DISABLE;
    region.DisablePrivExec = MPU_PRIV_INSTRUCTION_ACCESS_DISABLE;
    region.IsShareable = MPU_ACCESS_NOT_SHAREABLE;
    HAL_MPU_ConfigRegion(&region);

    attributes.Number = MPU_ATTRIBUTES_NUMBER0;
    attributes.Attributes = INNER_OUTER(MPU_NOT_CACHEABLE);
    HAL_MPU_ConfigMemoryAttributes(&attributes);

    /* Everything outside region 0 keeps the default memory map. */
    HAL_MPU_Enable(MPU_PRIVILEGED_DEFAULT);
}

static void clock_config(void)
{
    RCC_OscInitTypeDef osc = { 0 };
    RCC_ClkInitTypeDef clk = { 0 };

    if (HAL_PWREx_ConfigSupply(PWR_EXTERNAL_SOURCE_SUPPLY) != HAL_OK) {
        Error_Handler();
    }
    /* External SMPS to its overdrive voltage (PB12 high), then voltage scale 0: both before the
       clock goes above 600 MHz. */
    __HAL_RCC_GPIOB_CLK_ENABLE();
    GPIO_InitTypeDef smps = { 0 };
    smps.Pin = GPIO_PIN_12;
    smps.Mode = GPIO_MODE_OUTPUT_PP;
    smps.Pull = GPIO_NOPULL;
    smps.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_WritePin(GPIOB, GPIO_PIN_12, GPIO_PIN_SET);
    HAL_GPIO_Init(GPIOB, &smps);
    HAL_Delay(2); /* the SMPS ramps up */
    if (HAL_PWREx_ControlVoltageScaling(PWR_REGULATOR_VOLTAGE_SCALE0) != HAL_OK) {
        Error_Handler();
    }

    osc.OscillatorType = RCC_OSCILLATORTYPE_HSI;
    osc.HSIState = RCC_HSI_ON;
    osc.HSIDiv = RCC_HSI_DIV1;
    osc.HSICalibrationValue = RCC_HSICALIBRATION_DEFAULT;
    osc.PLL1.PLLState = RCC_PLL_NONE;
    osc.PLL2.PLLState = RCC_PLL_NONE;
    osc.PLL3.PLLState = RCC_PLL_NONE;
    osc.PLL4.PLLState = RCC_PLL_NONE;
    if (HAL_RCC_OscConfig(&osc) != HAL_OK) {
        Error_Handler();
    }

    /* If an earlier stage left the CPU or the buses on the PLL, move them to HSI before the PLL changes. */
    HAL_RCC_GetClockConfig(&clk);
    if (clk.CPUCLKSource == RCC_CPUCLKSOURCE_IC1 || clk.SYSCLKSource == RCC_SYSCLKSOURCE_IC2_IC6_IC11) {
        clk.ClockType = RCC_CLOCKTYPE_CPUCLK | RCC_CLOCKTYPE_SYSCLK;
        clk.CPUCLKSource = RCC_CPUCLKSOURCE_HSI;
        clk.SYSCLKSource = RCC_SYSCLKSOURCE_HSI;
        if (HAL_RCC_ClockConfig(&clk) != HAL_OK) {
            Error_Handler();
        }
    }

    osc.OscillatorType = RCC_OSCILLATORTYPE_NONE;
    osc.PLL1.PLLState = RCC_PLL_ON;
    osc.PLL1.PLLSource = RCC_PLLSOURCE_HSI;
    osc.PLL1.PLLM = 4;
    osc.PLL1.PLLN = 100;
    osc.PLL1.PLLFractional = 0;
    osc.PLL1.PLLP1 = 1;
    osc.PLL1.PLLP2 = 1;
    if (HAL_RCC_OscConfig(&osc) != HAL_OK) {
        Error_Handler();
    }

    clk.ClockType = RCC_CLOCKTYPE_CPUCLK | RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK | RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2
        | RCC_CLOCKTYPE_PCLK5 | RCC_CLOCKTYPE_PCLK4;
    clk.CPUCLKSource = RCC_CPUCLKSOURCE_IC1;
    clk.SYSCLKSource = RCC_SYSCLKSOURCE_IC2_IC6_IC11;
    clk.AHBCLKDivider = RCC_HCLK_DIV2;
    clk.APB1CLKDivider = RCC_APB1_DIV1;
    clk.APB2CLKDivider = RCC_APB2_DIV1;
    clk.APB4CLKDivider = RCC_APB4_DIV1;
    clk.APB5CLKDivider = RCC_APB5_DIV1;
    clk.IC1Selection.ClockSelection = RCC_ICCLKSOURCE_PLL1;
    clk.IC1Selection.ClockDivider = 2;
    clk.IC2Selection.ClockSelection = RCC_ICCLKSOURCE_PLL1;
    clk.IC2Selection.ClockDivider = 4;
    clk.IC6Selection.ClockSelection = RCC_ICCLKSOURCE_PLL1;
    clk.IC6Selection.ClockDivider = 4;
    clk.IC11Selection.ClockSelection = RCC_ICCLKSOURCE_PLL1;
    clk.IC11Selection.ClockDivider = 4;
    if (HAL_RCC_ClockConfig(&clk) != HAL_OK) {
        Error_Handler();
    }
}

static void led_config(void)
{
    __HAL_RCC_GPIOG_CLK_ENABLE();
    GPIO_InitTypeDef pin = { 0 };
    pin.Pin = GPIO_PIN_0 | GPIO_PIN_8 | GPIO_PIN_10;
    pin.Mode = GPIO_MODE_OUTPUT_PP;
    pin.Pull = GPIO_NOPULL;
    pin.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_WritePin(GPIOG, pin.Pin, GPIO_PIN_SET); /* active low: off */
    HAL_GPIO_Init(GPIOG, &pin);
}

static void console_config(void)
{
    g_console.Instance = USART1;
    g_console.Init.BaudRate = 115200;
    g_console.Init.WordLength = UART_WORDLENGTH_8B;
    g_console.Init.StopBits = UART_STOPBITS_1;
    g_console.Init.Parity = UART_PARITY_NONE;
    g_console.Init.Mode = UART_MODE_TX_RX;
    g_console.Init.HwFlowCtl = UART_HWCONTROL_NONE;
    g_console.Init.OverSampling = UART_OVERSAMPLING_16;
    g_console.Init.OneBitSampling = UART_ONE_BIT_SAMPLE_DISABLE;
    g_console.Init.ClockPrescaler = UART_PRESCALER_DIV1;
    g_console.AdvancedInit.AdvFeatureInit = UART_ADVFEATURE_NO_INIT;
    if (HAL_UART_Init(&g_console) != HAL_OK) { /* pins: HAL_UART_MspInit() in stm32n6xx_hal_msp.c */
        Error_Handler();
    }
    /* Unbuffered: every printf goes out at once and stdio needs no heap for a buffer. */
    setvbuf(stdout, NULL, _IONBF, 0);
}

/* printf -> _write (startup/syscalls.c) -> __io_putchar -> USART1. */
int __io_putchar(int ch)
{
    uint8_t byte = (uint8_t)ch;
    (void)HAL_UART_Transmit(&g_console, &byte, 1U, 0xFFFFU);
    return ch;
}

void board_init(void)
{
    mpu_config();
    SCB_EnableICache();
    SCB_EnableDCache();
    HAL_Init(); /* SysTick: 1 ms tick */
    clock_config();
    led_config();
    console_config();
}

const char* board_name(void)
{
    return "NUCLEO-N657X0-Q";
}

uint32_t board_core_clock_hz(void)
{
    return SystemCoreClock;
}

uint32_t board_millis(void)
{
    return HAL_GetTick();
}

void board_led(board_led_t led, int on)
{
    uint16_t pin = GPIO_PIN_0;
    switch (led) {
    case BOARD_LED_OK:
        pin = GPIO_PIN_0;
        break;
    case BOARD_LED_NETWORK:
        pin = GPIO_PIN_8;
        break;
    case BOARD_LED_ERROR:
        pin = GPIO_PIN_10;
        break;
    }
    HAL_GPIO_WritePin(GPIOG, pin, on ? GPIO_PIN_RESET : GPIO_PIN_SET);
}

void board_unique_id(uint32_t uid[3])
{
    uid[0] = HAL_GetUIDw0();
    uid[1] = HAL_GetUIDw1();
    uid[2] = HAL_GetUIDw2();
}

void Error_Handler(void)
{
    __disable_irq();
    for (;;) {
    }
}
