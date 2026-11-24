/* Exception handlers of the NUCLEO-F767ZI. The firmware polls everything (no peripheral
 * interrupts); only SysTick drives the HAL millisecond tick. The STM32F7 flash has no ECC,
 * so unlike the STM32H5 the NMI needs no hook for the checkpoint driver. */
#include "board_hal.h"

void NMI_Handler(void)
{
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
