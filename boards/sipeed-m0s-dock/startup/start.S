/* Sipeed M0S Dock (Bouffalo Lab BL616, T-Head E907 RISC-V core): reset code. Written by hand after
 * the BL616 reference manual and Bouffalo SDK 2.3.39 (drivers/soc/bl616/std/startup/start.S).
 *
 * The boot ROM has checked the boot header (startup/fw_header.c), set the clocks it names, mapped the
 * flash at 0xA0000000 and jumped here, to the first word of the image, in machine mode with the
 * interrupts off. This code sets up the global pointer, the trap vector, the FPU and the stack, lets
 * system_init() (startup/system.c) configure the core, copies what runs or lives in RAM, clears
 * .bss, sets up the thread-local storage of Picolibc, runs the C++ constructors and hands over to
 * board_start() (board/board_rtos.c), which starts FreeRTOS with main() in a task. */
    .section .init, "ax", @progbits
    .globl __start
    .type __start, @function
__start:
.option push
.option norelax
    la      gp, __global_pointer$
.option pop
    csrci   mstatus, 8                  /* MIE: no interrupts until FreeRTOS starts its first task */

    /* Traps before the scheduler: CLIC mode (mtvec[1:0] = 3), all to one handler. FreeRTOS later
       points mtvec at its own handler (portASM.S, xPortStartFirstTask). */
    la      t0, early_trap_handler
    ori     t0, t0, 3
    csrw    mtvec, t0

    /* FPU on: mstatus.FS = Initial. */
    li      t0, 0x6000
    csrc    mstatus, t0
    li      t0, 0x2000
    csrs    mstatus, t0
    fscsr   zero

    la      sp, __StackTop
    csrw    mscratch, sp

    /* Core set-up; runs from flash and uses no RAM data. */
    call    system_init

    /* Code and data that live in RAM, from their copies in the flash. */
    la      a0, __tcm_text_start
    la      a1, __tcm_text_end
    la      a2, __tcm_text_load
    call    copy_words
    la      a0, __tcm_rodata_start
    la      a1, __tcm_rodata_end
    la      a2, __tcm_rodata_load
    call    copy_words
    la      a0, __nocache_data_start
    la      a1, __nocache_data_end
    la      a2, __nocache_data_load
    call    copy_words
    la      a0, __data_start
    la      a1, __data_end
    la      a2, __data_load
    call    copy_words

    la      a0, __nocache_bss_start
    la      a1, __nocache_bss_end
    call    zero_words
    la      a0, __bss_start
    la      a1, __bss_end
    call    zero_words
    la      a0, __wifi_bss_start
    la      a1, __wifi_bss_end
    call    zero_words

    /* The code copied to RAM is fetched through the instruction cache: write the data cache back,
       drop what the instruction cache holds. */
    call    system_after_copy

    /* Picolibc keeps errno in thread-local storage: a block for the code before the scheduler. */
    la      a0, __boot_tls_start
    call    _init_tls
    la      a0, __boot_tls_start
    call    _set_tls

    /* C++ constructors: .preinit_array and .init_array (__bothinit_array_* of the linker script).
       They run before board_init(): no console, the ROM's clocks, no scheduler. */
    call    __libc_init_array
    call    board_start                 /* does not return */
1:
    wfi
    j       1b
    .size   __start, . - __start

/* copy_words(a0 = destination start, a1 = destination end, a2 = source): word by word. */
    .type copy_words, @function
copy_words:
    bgeu    a0, a1, 2f
1:
    lw      t0, 0(a2)
    sw      t0, 0(a0)
    addi    a0, a0, 4
    addi    a2, a2, 4
    bltu    a0, a1, 1b
2:
    ret
    .size   copy_words, . - copy_words

/* zero_words(a0 = start, a1 = end). */
    .type zero_words, @function
zero_words:
    bgeu    a0, a1, 2f
1:
    sw      zero, 0(a0)
    addi    a0, a0, 4
    bltu    a0, a1, 1b
2:
    ret
    .size   zero_words, . - zero_words

/* Trap before the scheduler runs (no interrupt is enabled then): an exception. The registers
   are saved for the report of early_exception() (startup/interrupt.c), which does not return. */
    .section .text.early_trap_handler, "ax", @progbits
    .align  6
    .globl  early_trap_handler
    .type   early_trap_handler, @function
early_trap_handler:
    addi    sp, sp, -128
    sw      ra, 4(sp)
    sw      t0, 20(sp)
    sw      t1, 24(sp)
    sw      t2, 28(sp)
    sw      a0, 40(sp)
    sw      a1, 44(sp)
    mv      a0, sp
    call    early_exception
1:
    j       1b
    .size   early_trap_handler, . - early_trap_handler
