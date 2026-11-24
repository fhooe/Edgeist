/* NUCLEO-H563ZI: edgeist_board.h on the STM32H5 HAL and the NUCLEO BSP.
 *
 * Clock: HSE 8 MHz from the ST-LINK (bypass), PLL1 M=4 N=250 P=2 -> 250 MHz, the maximum of
 * the STM32H563 (voltage scale 0, 5 flash wait states).
 * Console: USART3 on PD8/PD9, the virtual COM port of the ST-LINK, through the BSP.
 * LEDs: LD1 green (OK), LD2 yellow (no network link), LD3 red (error).
 */
#include <stdio.h>

#include "board_hal.h"
#include "edgeist_board.h"

static void clock_config(void)
{
    RCC_OscInitTypeDef osc = { 0 };
    RCC_ClkInitTypeDef clk = { 0 };

    __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE0);
    while (!__HAL_PWR_GET_FLAG(PWR_FLAG_VOSRDY)) { }

    osc.OscillatorType = RCC_OSCILLATORTYPE_HSE;
    osc.HSEState = RCC_HSE_BYPASS;
    osc.PLL.PLLState = RCC_PLL_ON;
    osc.PLL.PLLSource = RCC_PLL1_SOURCE_HSE;
    osc.PLL.PLLM = 4;
    osc.PLL.PLLN = 250;
    osc.PLL.PLLP = 2;
    osc.PLL.PLLQ = 2;
    osc.PLL.PLLR = 2;
    osc.PLL.PLLRGE = RCC_PLL1_VCIRANGE_1;
    osc.PLL.PLLVCOSEL = RCC_PLL1_VCORANGE_WIDE;
    osc.PLL.PLLFRACN = 0;
    if (HAL_RCC_OscConfig(&osc) != HAL_OK) {
        Error_Handler();
    }

    clk.ClockType = RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK | RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2 | RCC_CLOCKTYPE_PCLK3;
    clk.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
    clk.AHBCLKDivider = RCC_SYSCLK_DIV1;
    clk.APB1CLKDivider = RCC_HCLK_DIV1;
    clk.APB2CLKDivider = RCC_HCLK_DIV1;
    clk.APB3CLKDivider = RCC_HCLK_DIV1;
    if (HAL_RCC_ClockConfig(&clk, FLASH_LATENCY_5) != HAL_OK) {
        Error_Handler();
    }
    __HAL_FLASH_SET_PROGRAM_DELAY(FLASH_PROGRAMMING_DELAY_2);
}

/* The OTP / read-only area (0x08FFF000..0x08FFFFFF: UID, flash size, package) must not be
 * read through the ICACHE: with the cache on and the default (cacheable) attributes of the
 * Code region, a read of the UID ends in a precise bus fault. Must run before the ICACHE
 * is enabled. */
static void mpu_config(void)
{
    MPU_Attributes_InitTypeDef attr = { 0 };
    MPU_Region_InitTypeDef region = { 0 };

    HAL_MPU_Disable();

    attr.Number = MPU_ATTRIBUTES_NUMBER0;
    attr.Attributes = INNER_OUTER(MPU_NOT_CACHEABLE);
    HAL_MPU_ConfigMemoryAttributes(&attr);

    region.Enable = MPU_REGION_ENABLE;
    region.Number = MPU_REGION_NUMBER0;
    region.BaseAddress = 0x08FFF000UL;
    region.LimitAddress = 0x08FFFFFFUL;
    region.AttributesIndex = MPU_ATTRIBUTES_NUMBER0;
    region.AccessPermission = MPU_REGION_ALL_RO;
    region.DisableExec = MPU_INSTRUCTION_ACCESS_DISABLE;
    region.IsShareable = MPU_ACCESS_NOT_SHAREABLE;
    HAL_MPU_ConfigRegion(&region);

    /* Everything outside region 0 keeps the default memory map. */
    HAL_MPU_Enable(MPU_PRIVILEGED_DEFAULT);
}

static void cache_config(void)
{
    if (HAL_ICACHE_ConfigAssociativityMode(ICACHE_1WAY) != HAL_OK) {
        Error_Handler();
    }
    if (HAL_ICACHE_Enable() != HAL_OK) {
        Error_Handler();
    }
}

static void console_config(void)
{
    COM_InitTypeDef config;
    config.BaudRate = 115200;
    config.WordLength = COM_WORDLENGTH_8B;
    config.StopBits = COM_STOPBITS_1;
    config.Parity = COM_PARITY_NONE;
    config.HwFlowCtl = COM_HWCONTROL_NONE;
    if (BSP_COM_Init(COM1, &config) != BSP_ERROR_NONE) {
        Error_Handler();
    }
    (void)BSP_COM_SelectLogPort(COM1); /* printf -> __io_putchar (BSP) -> USART3 */
    /* Unbuffered: every printf goes out at once and stdio needs no heap for a buffer. */
    setvbuf(stdout, NULL, _IONBF, 0);
}

void board_init(void)
{
    HAL_Init(); /* SysTick: 1 ms tick */
    clock_config();
    mpu_config();
    cache_config();

    __HAL_RCC_GPIOA_CLK_ENABLE();
    __HAL_RCC_GPIOB_CLK_ENABLE();
    __HAL_RCC_GPIOC_CLK_ENABLE();
    __HAL_RCC_GPIOD_CLK_ENABLE();
    __HAL_RCC_GPIOF_CLK_ENABLE();
    __HAL_RCC_GPIOG_CLK_ENABLE();
    __HAL_RCC_GPIOH_CLK_ENABLE();

    console_config();
    BSP_LED_Init(LED_GREEN);
    BSP_LED_Init(LED_YELLOW);
    BSP_LED_Init(LED_RED);
}

const char* board_name(void)
{
    return "NUCLEO-H563ZI";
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
    Led_TypeDef which = LED_GREEN;
    switch (led) {
    case BOARD_LED_OK:
        which = LED_GREEN;
        break;
    case BOARD_LED_NETWORK:
        which = LED_YELLOW;
        break;
    case BOARD_LED_ERROR:
        which = LED_RED;
        break;
    }
    if (on) {
        (void)BSP_LED_On(which);
    } else {
        (void)BSP_LED_Off(which);
    }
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
