/* MSP of the NUCLEO-F767ZI: clocks and pins of the peripherals board.c uses. The Ethernet
 * MSP is part of the network driver (network/ethernetif.c). */
#include "board_hal.h"

void HAL_MspInit(void)
{
    __HAL_RCC_PWR_CLK_ENABLE();
    __HAL_RCC_SYSCFG_CLK_ENABLE();
}

/* USART3: PD8 TX, PD9 RX (AF7), wired to the virtual COM port of the ST-LINK. */
void HAL_UART_MspInit(UART_HandleTypeDef* huart)
{
    if (huart->Instance != USART3) {
        return;
    }
    RCC_PeriphCLKInitTypeDef clock = { 0 };
    clock.PeriphClockSelection = RCC_PERIPHCLK_USART3;
    clock.Usart3ClockSelection = RCC_USART3CLKSOURCE_PCLK1;
    if (HAL_RCCEx_PeriphCLKConfig(&clock) != HAL_OK) {
        Error_Handler();
    }
    __HAL_RCC_USART3_CLK_ENABLE();
    __HAL_RCC_GPIOD_CLK_ENABLE();

    GPIO_InitTypeDef pin = { 0 };
    pin.Pin = GPIO_PIN_8 | GPIO_PIN_9;
    pin.Mode = GPIO_MODE_AF_PP;
    pin.Pull = GPIO_PULLUP;
    pin.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
    pin.Alternate = GPIO_AF7_USART3;
    HAL_GPIO_Init(GPIOD, &pin);
}
