/* NUCLEO-F767ZI: edgeist_board.h on the STM32F7 HAL. Written by hand, no STM32CubeMX.
 *
 * Clock: HSE 8 MHz from the MCO of the ST-LINK (bypass), PLL M=4 N=216 P=2 Q=9 ->
 * SYSCLK 216 MHz, the maximum of the STM32F767 (voltage scale 1 with over-drive, 7 flash
 * wait states); AHB 216 MHz, APB1 54 MHz, APB2 108 MHz.
 * Caches: L1 instruction and data cache on; SRAM2 non-cacheable for DMA buffers (MPU).
 * Console: USART3 on PD8 (TX) / PD9 (RX), AF7: the virtual COM port of the ST-LINK.
 * LEDs: LD1 green PB0 (OK), LD2 blue PB7 (no network link), LD3 red PB14 (error).
 */
#include <stdio.h>

#include "board_hal.h"
#include "edgeist_board.h"

static UART_HandleTypeDef g_console;

static void clock_config(void)
{
    RCC_OscInitTypeDef osc = { 0 };
    RCC_ClkInitTypeDef clk = { 0 };

    __HAL_RCC_PWR_CLK_ENABLE();
    __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE1);

    osc.OscillatorType = RCC_OSCILLATORTYPE_HSE;
    osc.HSEState = RCC_HSE_BYPASS;
    osc.PLL.PLLState = RCC_PLL_ON;
    osc.PLL.PLLSource = RCC_PLLSOURCE_HSE;
    osc.PLL.PLLM = 4; /* 8 MHz / 4 = 2 MHz VCO input */
    osc.PLL.PLLN = 216; /* VCO 432 MHz */
    osc.PLL.PLLP = RCC_PLLP_DIV2; /* SYSCLK 216 MHz */
    osc.PLL.PLLQ = 9; /* 48 MHz for USB/SDMMC/RNG */
    osc.PLL.PLLR = 7;
    if (HAL_RCC_OscConfig(&osc) != HAL_OK) {
        Error_Handler();
    }
    /* 216 MHz needs the over-drive mode of the regulator. */
    if (HAL_PWREx_EnableOverDrive() != HAL_OK) {
        Error_Handler();
    }

    clk.ClockType = RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK | RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2;
    clk.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
    clk.AHBCLKDivider = RCC_SYSCLK_DIV1;
    clk.APB1CLKDivider = RCC_HCLK_DIV4;
    clk.APB2CLKDivider = RCC_HCLK_DIV2;
    if (HAL_RCC_ClockConfig(&clk, FLASH_LATENCY_7) != HAL_OK) {
        Error_Handler();
    }
}

/* SRAM2 (0x2007C000, 16 KiB) as normal, non-cacheable, non-shareable memory for the DMA
 * buffers of the Ethernet MAC. Everything else keeps the default memory map. */
static void mpu_config(void)
{
    MPU_Region_InitTypeDef region = { 0 };

    HAL_MPU_Disable();
    region.Enable = MPU_REGION_ENABLE;
    region.Number = MPU_REGION_NUMBER0;
    region.BaseAddress = 0x2007C000UL;
    region.Size = MPU_REGION_SIZE_16KB;
    region.SubRegionDisable = 0x00;
    region.TypeExtField = MPU_TEX_LEVEL1; /* TEX=1, C=0, B=0: normal, non-cacheable */
    region.AccessPermission = MPU_REGION_FULL_ACCESS;
    region.DisableExec = MPU_INSTRUCTION_ACCESS_DISABLE;
    region.IsShareable = MPU_ACCESS_NOT_SHAREABLE;
    region.IsCacheable = MPU_ACCESS_NOT_CACHEABLE;
    region.IsBufferable = MPU_ACCESS_NOT_BUFFERABLE;
    HAL_MPU_ConfigRegion(&region);
    HAL_MPU_Enable(MPU_PRIVILEGED_DEFAULT);
}

static void led_config(void)
{
    __HAL_RCC_GPIOB_CLK_ENABLE();
    GPIO_InitTypeDef pin = { 0 };
    pin.Pin = GPIO_PIN_0 | GPIO_PIN_7 | GPIO_PIN_14;
    pin.Mode = GPIO_MODE_OUTPUT_PP;
    pin.Pull = GPIO_NOPULL;
    pin.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_WritePin(GPIOB, pin.Pin, GPIO_PIN_RESET);
    HAL_GPIO_Init(GPIOB, &pin);
}

static void console_config(void)
{
    g_console.Instance = USART3;
    g_console.Init.BaudRate = 115200;
    g_console.Init.WordLength = UART_WORDLENGTH_8B;
    g_console.Init.StopBits = UART_STOPBITS_1;
    g_console.Init.Parity = UART_PARITY_NONE;
    g_console.Init.Mode = UART_MODE_TX_RX;
    g_console.Init.HwFlowCtl = UART_HWCONTROL_NONE;
    g_console.Init.OverSampling = UART_OVERSAMPLING_16;
    g_console.Init.OneBitSampling = UART_ONE_BIT_SAMPLE_DISABLE;
    g_console.AdvancedInit.AdvFeatureInit = UART_ADVFEATURE_NO_INIT;
    if (HAL_UART_Init(&g_console) != HAL_OK) { /* pins: HAL_UART_MspInit() in stm32f7xx_hal_msp.c */
        Error_Handler();
    }
    /* Unbuffered: every printf goes out at once and stdio needs no heap for a buffer. */
    setvbuf(stdout, NULL, _IONBF, 0);
}

/* printf -> _write (startup/syscalls.c) -> __io_putchar -> USART3. */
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
    HAL_Init(); /* flash prefetch and ART, SysTick: 1 ms tick */
    clock_config();
    led_config();
    console_config();
}

const char* board_name(void)
{
    return "NUCLEO-F767ZI";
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
        pin = GPIO_PIN_7;
        break;
    case BOARD_LED_ERROR:
        pin = GPIO_PIN_14;
        break;
    }
    HAL_GPIO_WritePin(GPIOB, pin, on ? GPIO_PIN_SET : GPIO_PIN_RESET);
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
