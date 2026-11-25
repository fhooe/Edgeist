/* Keil MCBSTM32F200: edgeist_board.h on the STM32F2 HAL. Written by hand, without STM32CubeMX.
 *
 * MCU: STM32F207IGH6 (Cortex-M3 without FPU, 1 MiB flash, 128 KiB SRAM).
 * Clock: 25 MHz crystal (Q1, HSE), PLL M=25 N=240 P=2 Q=5 -> SYSCLK 120 MHz, the maximum of the
 * STM32F2; AHB 120 MHz, APB1 30 MHz, APB2 60 MHz; 3 flash wait states (2.7 .. 3.6 V); ART
 * accelerator (prefetch, instruction and data cache) on.
 * Console: no serial connection is used; printf goes to an RTT buffer that the debugger reads
 * (rtt_console.c, tools/console.py).
 * LEDs (active high, jumper J18 LED_EN installed): PG6 = OK, PG7 = no network link, PG8 = error.
 * Display (display.c): the classes the models of the network recognise, in large letters
 * (board_display_rows()); nothing else. Status lines go to the console. A build with
 * EDGEIST_BOARD_DISPLAY=status (BOARD_DISPLAY_STATUS) shows a log of the status lines instead, as
 * the board did until November 2026.
 */
#include <stdio.h>

#include "board_hal.h"
#include "display.h"
#include "edgeist_board.h"
#include "rtt_console.h"

static void clock_config(void)
{
    RCC_OscInitTypeDef osc = { 0 };
    RCC_ClkInitTypeDef clk = { 0 };

    osc.OscillatorType = RCC_OSCILLATORTYPE_HSE;
    osc.HSEState = RCC_HSE_ON;
    osc.PLL.PLLState = RCC_PLL_ON;
    osc.PLL.PLLSource = RCC_PLLSOURCE_HSE;
    osc.PLL.PLLM = 25; /* 1 MHz VCO input */
    osc.PLL.PLLN = 240; /* VCO 240 MHz */
    osc.PLL.PLLP = RCC_PLLP_DIV2; /* SYSCLK 120 MHz */
    osc.PLL.PLLQ = 5; /* 48 MHz for USB, SDIO, RNG */
    if (HAL_RCC_OscConfig(&osc) != HAL_OK) {
        Error_Handler();
    }

    clk.ClockType = RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK | RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2;
    clk.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
    clk.AHBCLKDivider = RCC_SYSCLK_DIV1;
    clk.APB1CLKDivider = RCC_HCLK_DIV4; /* at most 30 MHz */
    clk.APB2CLKDivider = RCC_HCLK_DIV2; /* at most 60 MHz */
    if (HAL_RCC_ClockConfig(&clk, FLASH_LATENCY_3) != HAL_OK) {
        Error_Handler();
    }
}

#define LED_PORT GPIOG
#define LED_OK_PIN GPIO_PIN_6
#define LED_NETWORK_PIN GPIO_PIN_7
#define LED_ERROR_PIN GPIO_PIN_8

static void led_config(void)
{
    __HAL_RCC_GPIOG_CLK_ENABLE();
    GPIO_InitTypeDef pin = { 0 };
    pin.Pin = LED_OK_PIN | LED_NETWORK_PIN | LED_ERROR_PIN;
    pin.Mode = GPIO_MODE_OUTPUT_PP;
    pin.Pull = GPIO_NOPULL;
    pin.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_WritePin(LED_PORT, pin.Pin, GPIO_PIN_RESET);
    HAL_GPIO_Init(LED_PORT, &pin);
}

void board_init(void)
{
    HAL_Init(); /* SysTick: 1 ms tick; flash prefetch and ART caches per stm32f2xx_hal_conf.h */
    clock_config();
    rtt_console_init();
    setvbuf(stdout, NULL, _IONBF, 0);
    led_config();
    if (display_init() == 0) {
#if BOARD_DISPLAY_STATUS
        display_header("Edgeist-Teststatus      MCBSTM32F200");
#else
        display_header("Edgeist: erkannte Klasse    MCBSTM32F200");
#endif
    } else {
        printf("Display: no HX8347-D answers (identifier %04x), the status log stays off\r\n", (unsigned)display_controller_id);
    }
}

#if BOARD_DISPLAY_STATUS
/* Status lines of this board and of the network (edgeist_board.h) go to the display. */
void board_status_line(const char* text)
{
    display_log(text);
}
#else
/* Status lines of this board and of the network (edgeist_board.h): on the console. */
void board_status_line(const char* text)
{
    printf("Status: %s\r\n", text);
}

/* What the display shows: the rows the firmware passes, the classes that are recognised. */
void board_display_rows(const char* const* rows, size_t count)
{
    display_rows(rows, count);
}
#endif

/* printf -> _write (startup/syscalls.c) -> __io_putchar -> RTT buffer. */
int __io_putchar(int ch)
{
    const char c = (char)ch;
    rtt_console_write(&c, 1U);
    return ch;
}

const char* board_name(void)
{
    return "MCBSTM32F200";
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
    uint16_t pin = LED_OK_PIN;
    switch (led) {
    case BOARD_LED_OK:
        pin = LED_OK_PIN;
        break;
    case BOARD_LED_NETWORK:
        pin = LED_NETWORK_PIN;
        break;
    case BOARD_LED_ERROR:
        pin = LED_ERROR_PIN;
        break;
    default:
        return;
    }
    HAL_GPIO_WritePin(LED_PORT, pin, on ? GPIO_PIN_SET : GPIO_PIN_RESET);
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
