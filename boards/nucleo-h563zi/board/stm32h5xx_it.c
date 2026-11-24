/* Exception handlers of the NUCLEO-H563ZI. The firmware polls everything (no peripheral
 * interrupts); only SysTick drives the HAL millisecond tick. */
#include "board_hal.h"
#include "edgeist/platform/stm32h5/flash_nmi.h"

void NMI_Handler(void)
{
    /* Reading a flash word whose programming was cut off by a power loss raises a double
       ECC error, which arrives here. The checkpoint code rejects such data by its CRC, so
       the error is recorded and execution continues. Any other NMI halts. */
    if (stm32h5_flash_nmi_handler() != 0) {
        return;
    }
    for (;;) {
    }
}

/* Fault handlers stop where a debugger can find them: halt the core and read PC, LR, the
   stacked frame and CFSR/HFSR/BFAR (doc/de/edgeist_boards_portierung.pdf, "Debugging"). */
void HardFault_Handler(void)
{
    for (;;) {
    }
}

void MemManage_Handler(void)
{
    for (;;) {
    }
}

void BusFault_Handler(void)
{
    for (;;) {
    }
}

void UsageFault_Handler(void)
{
    for (;;) {
    }
}

void SVC_Handler(void)
{
}

void DebugMon_Handler(void)
{
}

void PendSV_Handler(void)
{
}

void SysTick_Handler(void)
{
    HAL_IncTick();
}
