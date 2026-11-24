/* MSP of the NUCLEO-N657X0-Q: clocks and pins of the peripherals board.c uses. The Ethernet
 * MSP is part of the network driver (network/ethernetif.c). */
#include "board_hal.h"

void HAL_MspInit(void)
{
}

/* USART1: PE5 TX, PE6 RX (AF7), wired to the virtual COM port of the STLINK-V3. */
void HAL_UART_MspInit(UART_HandleTypeDef* huart)
{
    if (huart->Instance != USART1) {
        return;
    }
    RCC_PeriphCLKInitTypeDef clock = { 0 };
    clock.PeriphClockSelection = RCC_PERIPHCLK_USART1;
    clock.Usart1ClockSelection = RCC_USART1CLKSOURCE_PCLK2; /* 200 MHz */
    if (HAL_RCCEx_PeriphCLKConfig(&clock) != HAL_OK) {
        Error_Handler();
    }
    __HAL_RCC_USART1_CLK_ENABLE();
    __HAL_RCC_GPIOE_CLK_ENABLE();

    GPIO_InitTypeDef pin = { 0 };
    pin.Pin = GPIO_PIN_5 | GPIO_PIN_6;
    pin.Mode = GPIO_MODE_AF_PP;
    pin.Pull = GPIO_NOPULL;
    pin.Speed = GPIO_SPEED_FREQ_LOW;
    pin.Alternate = GPIO_AF7_USART1;
    HAL_GPIO_Init(GPIOE, &pin);
}
