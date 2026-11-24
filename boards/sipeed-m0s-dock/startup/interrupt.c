/* Sipeed M0S Dock (Bouffalo Lab BL616): interrupt dispatch and exception reports. Written by hand
 * after Bouffalo SDK 2.3.39 (drivers/soc/bl616/std/startup/interrupt.c).
 *
 * Once FreeRTOS runs, every trap enters its handler (portASM.S, freertos_risc_v_trap_handler): it
 * serves the tick of the machine timer itself and calls interrupt_entry() for any other interrupt and
 * exception_entry() for an exception. interrupt_entry() looks the interrupt up in the table that
 * Bouffalo's drivers fill (bflb_irq_attach(), drivers/lhal/src/bflb_irq.c; the WLAN driver and the
 * USB controller register there). Before the scheduler, start.S sends traps to early_trap_handler,
 * which ends in early_exception(). An exception is a fault of the firmware: its registers go to the
 * console (board_console_panic(), written without interrupts), then the chip restarts after a few
 * seconds, so that a board in the lab comes back on its own. */
#include <stdint.h>
#include <stdio.h>

#include "bflb_irq.h"
#include "board_hal.h"

struct bflb_irq_info_s g_irqvector[CONFIG_IRQ_NUM];

void interrupt_entry(void);
void exception_entry(uintptr_t* regs);
void early_exception(uintptr_t* regs);

static uint32_t read_mcause(void)
{
    uint32_t value;
    __asm__ volatile("csrr %0, mcause" : "=r"(value));
    return value;
}

void interrupt_entry(void)
{
    const uint32_t irq = read_mcause() & 0x3FFU;
    if (irq < CONFIG_IRQ_NUM && g_irqvector[irq].handler != NULL) {
        g_irqvector[irq].handler((int)irq, g_irqvector[irq].arg);
    }
}

static const char* cause_name(uint32_t code)
{
    static const char* const names[] = {
        "instruction address misaligned",
        "instruction access fault",
        "illegal instruction",
        "breakpoint",
        "load address misaligned",
        "load access fault",
        "store address misaligned",
        "store access fault",
        "ecall from U-mode",
        "ecall from S-mode",
        "reserved",
        "ecall from M-mode",
    };
    return code < sizeof(names) / sizeof(names[0]) ? names[code] : "other";
}

static void report(const char* where, const uintptr_t* regs)
{
    uint32_t mepc;
    uint32_t mtval;
    __asm__ volatile("csrr %0, mepc" : "=r"(mepc));
    __asm__ volatile("csrr %0, mtval" : "=r"(mtval));
    const uint32_t mcause = read_mcause();
    char text[200];
    const int length = snprintf(text, sizeof(text), "\r\n*** %s: %s (mcause 0x%08lx) at pc 0x%08lx, address 0x%08lx, ra 0x%08lx\r\n", where,
        cause_name(mcause & 0x3FFU), (unsigned long)mcause, (unsigned long)mepc, (unsigned long)mtval, (unsigned long)(regs != NULL ? regs[1] : 0U));
    board_console_panic(text, length > 0 ? (size_t)length : 0U);
}

/* Called by FreeRTOS's trap handler with mcause in a0 (not a register frame: the task's registers are
 * on its own stack). */
void exception_entry(uintptr_t* regs)
{
    (void)regs;
    report("Exception", NULL);
    board_restart_after_fault();
}

void early_exception(uintptr_t* regs)
{
    report("Exception before the scheduler", regs);
    board_restart_after_fault();
}
