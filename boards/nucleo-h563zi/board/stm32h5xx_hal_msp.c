/* Global MSP of the NUCLEO-H563ZI. The Ethernet MSP is part of the network driver
 * (network/ethernetif.c), the UART MSP part of the BSP. */
#include "board_hal.h"

void HAL_MspInit(void)
{
    /* Disable the internal pull-up in the dead-battery pins of the UCPD peripheral. */
    HAL_PWREx_DisableUCPDDeadBattery();
}
