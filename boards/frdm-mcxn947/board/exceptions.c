/* Fault handlers of the FRDM-MCXN947 (the startup code has weak defaults that all loop in one
 * place; these make the cause visible to a debugger). SysTick_Handler is in board.c. A
 * multi-bit ECC error on a data read of the flash arrives here as a bus fault; the checkpoint
 * driver avoids it by reading through the ROM (platform/mcxn). */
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
