/* PSOC Edge E84 AI Kit: start of the Edgeist firmware on the Cortex-M55. Written by hand.
 *
 * The starter (starter/main.c) starts the Cortex-M55 at the vector table below, in the QSPI flash
 * (psoc_edge_e84_ai.ld). The reset handler runs from there:
 *   1. it waits until the starter has handed the memories, peripherals and pins over (the handoff
 *      record of board_layout.h);
 *   2. it copies code, read-only data and data into the SoCMEM and clears the bss;
 *   3. it switches to the full vector table in the DTCM (__ns_vector_table_rw, which the PDL's
 *      Cy_SysInt_SetVector() fills), enables the FPU and the MVE (Helium), the low-overhead
 *      branches and the caches;
 *   4. SystemInit() (system_cm55.c), the static constructors, then board_start() (board/board_rtos.c),
 *      which runs main() in a FreeRTOS task.
 * Everything up to the copy is in .startup, which stays in the flash: it calls nothing else. */
#include <stdint.h>

#include "board_layout.h"
#include "cy_device_headers.h"
#include "startup_edge.h"

extern uint32_t __StackTop;
extern uint32_t __StackLimit;
extern const uint32_t __ram_copy_start__;
extern const uint32_t __ram_copy_end__;
extern uint32_t __bss_start__;
extern uint32_t __bss_end__;

extern void SystemInit(void);
extern void __libc_init_array(void);
extern void board_start(void); /* board/board_rtos.c: main() in a FreeRTOS task */

void Reset_Handler(void);

/* The exception handlers: weak, the board and an RTOS give their own. */
void Default_Handler(void);
void NMI_Handler(void) __attribute__((weak, alias("Default_Handler")));
void HardFault_Handler(void) __attribute__((weak, alias("Default_Handler")));
void MemManage_Handler(void) __attribute__((weak, alias("Default_Handler")));
void BusFault_Handler(void) __attribute__((weak, alias("Default_Handler")));
void UsageFault_Handler(void) __attribute__((weak, alias("Default_Handler")));
void SVC_Handler(void) __attribute__((weak, alias("Default_Handler")));
void DebugMon_Handler(void) __attribute__((weak, alias("Default_Handler")));
void PendSV_Handler(void) __attribute__((weak, alias("Default_Handler")));
void SysTick_Handler(void) __attribute__((weak, alias("Default_Handler")));

void Default_Handler(void)
{
    __asm volatile("bkpt #1");
    for (;;) {
    }
}

/* Until the copy is done, every exception ends here (in the flash). */
__attribute__((section(".startup"), noreturn)) static void Startup_Fault_Handler(void)
{
    for (;;) {
        __asm volatile("bkpt #2");
    }
}

/* The vector table the Cortex-M55 starts with (in the flash). */
__attribute__((section(".vectors"), used)) static const ExecFuncPtr g_boot_vectors[16] = {
    (ExecFuncPtr)&__StackTop,
    Reset_Handler,
    Startup_Fault_Handler, /* NMI */
    Startup_Fault_Handler, /* HardFault */
    Startup_Fault_Handler, /* MemManage */
    Startup_Fault_Handler, /* BusFault */
    Startup_Fault_Handler, /* UsageFault */
    0, 0, 0, 0,
    Startup_Fault_Handler, /* SVC */
    Startup_Fault_Handler, /* DebugMon */
    0,
    Startup_Fault_Handler, /* PendSV */
    Startup_Fault_Handler, /* SysTick */
};

/* The full vector table: in the SoCMEM (read-only data), copied into __ns_vector_table_rw. */
static const ExecFuncPtr g_vectors[16] = {
    (ExecFuncPtr)&__StackTop,
    Reset_Handler,
    NMI_Handler,
    HardFault_Handler,
    MemManage_Handler,
    BusFault_Handler,
    UsageFault_Handler,
    0, 0, 0, 0,
    SVC_Handler,
    DebugMon_Handler,
    0,
    PendSV_Handler,
    SysTick_Handler,
};

ExecFuncPtrRw __ns_vector_table_rw[VECTORTABLE_SIZE] __attribute__((section(".ram_vectors"), aligned(VECTORTABLE_ALIGN)));

#define CPACR_CP10_CP11_FULL (0xFUL << 20U)

__attribute__((section(".startup"), noreturn, used)) void Reset_Handler(void)
{
    __asm volatile("cpsid i" ::: "memory");
    __set_MSPLIM((uint32_t)&__StackLimit);

    /* 1. Wait for the starter. */
    const volatile uint32_t* const magic = &((const board_handoff_t*)BOARD_HANDOFF_ADDRESS)->magic;
    while (*magic != BOARD_HANDOFF_MAGIC) {
    }

    /* 2. Copy into the SoCMEM, clear the bss: plain word loops (volatile, so that the compiler makes
       no memcpy() or memset() call of them: those are not copied yet). Entries: source, destination,
       words. */
    for (const volatile uint32_t* entry = &__ram_copy_start__; entry < &__ram_copy_end__; entry += 3) {
        const volatile uint32_t* source = (const volatile uint32_t*)entry[0];
        volatile uint32_t* destination = (volatile uint32_t*)entry[1];
        for (uint32_t words = entry[2]; words != 0U; --words) {
            *destination++ = *source++;
        }
    }
    for (volatile uint32_t* word = &__bss_start__; word < &__bss_end__; ++word) {
        *word = 0U;
    }
    __DSB();
    __ISB();

    /* 3. Vector table, FPU and MVE, low-overhead branches, caches. */
    for (uint32_t i = 0; i < VECTORTABLE_SIZE; ++i) {
        __ns_vector_table_rw[i] = i < 16U ? g_vectors[i] : Default_Handler;
    }
    SCB->VTOR = (uint32_t)__ns_vector_table_rw;
    SCB->CPACR |= CPACR_CP10_CP11_FULL;
    SCB->CCR |= SCB_CCR_LOB_Msk;
    __DSB();
    __ISB();
    SCB_EnableICache();
    SCB_EnableDCache();

    /* 4. System, constructors, application. */
    SystemInit();
    __libc_init_array();
    __asm volatile("cpsie i" ::: "memory");
    board_start();
    for (;;) {
    }
}
