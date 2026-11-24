/* PSOC Edge E84 AI Kit: linker script of the Edgeist firmware on the Cortex-M55. Written by hand.
 *
 * The image lies in the external QSPI flash; the starter (starter/) starts the Cortex-M55 at its
 * vector table there. The reset handler (startup_cm55.c, in .startup) runs from the flash and
 * copies everything else that is executed or written into the SoCMEM: code, read-only data and
 * data run from RAM, so the firmware can program the QSPI flash (checkpoints) while it runs. Only
 * the assets (model, factory weights, samples: .rodata.edgeist_*) stay in the flash and are read
 * in place, memory-mapped.
 *
 *   0x60400000  FLASH       44 MiB  vector table, reset handler, copy tables, assets, load image
 *   0x63000000  CHECKPOINT  16 MiB  A/B checkpoint slots (64 sectors of 256 KiB)
 *   0x26000000  SOCMEM   5 MiB - 4 KiB  code, read-only data, data, bss (arena), heap
 *   0x264FF000  (4 KiB)                 the handoff record of the starter (board_layout.h)
 *   0x20000000  DTCM       256 KiB  RAM vector table, stack of the main task, interrupt stack (MSP)
 *   0x64000000  HYPERRAM    16 MiB  buffers placed in .hyperram, then the heap's second region
 *
 * The HyperRAM (board/hyperram.c) works only after board_init() has set it up and tested it: what
 * lies there is neither loaded nor cleared, and nothing that a static constructor touches may go
 * there. A buffer goes there with __attribute__((section(".hyperram"))); the rest of it is heap,
 * used when a request no longer fits into the SoCMEM (startup/syscalls.c).
 *
 * These numbers are the ones of board/board_layout.h. */
ENTRY(Reset_Handler)

__stack_size = 0x10000; /* 64 KiB main stack: the application runs on it */

MEMORY
{
    FLASH      (rx)  : ORIGIN = 0x60400000, LENGTH = 0x02C00000
    CHECKPOINT (r)   : ORIGIN = 0x63000000, LENGTH = 0x01000000
    SOCMEM     (rwx) : ORIGIN = 0x26000000, LENGTH = 0x004FF000
    DTCM       (rw)  : ORIGIN = 0x20000000, LENGTH = 0x00040000
    HYPERRAM   (rw)  : ORIGIN = 0x64000000, LENGTH = 0x01000000
}

__edgeist_checkpoint_start = ORIGIN(CHECKPOINT);
__edgeist_checkpoint_end = ORIGIN(CHECKPOINT) + LENGTH(CHECKPOINT);
__edgeist_flash_sector_size = 0x40000;

SECTIONS
{
    /* --- In the flash, executed or read in place ------------------------------------------------ */
    .vectors : ALIGN(1024)
    {
        KEEP(*(.vectors))
    } > FLASH

    .startup : ALIGN(4)
    {
        *(.startup .startup.*)
    } > FLASH

    .copy_table : ALIGN(4)
    {
        __ram_copy_start__ = .;
        LONG(LOADADDR(.text))       LONG(ADDR(.text))       LONG(SIZEOF(.text) / 4)
        LONG(LOADADDR(.ARM.extab))  LONG(ADDR(.ARM.extab))  LONG(SIZEOF(.ARM.extab) / 4)
        LONG(LOADADDR(.ARM.exidx))  LONG(ADDR(.ARM.exidx))  LONG(SIZEOF(.ARM.exidx) / 4)
        LONG(LOADADDR(.data))       LONG(ADDR(.data))       LONG(SIZEOF(.data) / 4)
        __ram_copy_end__ = .;
    } > FLASH

    /* Before .text, whose *(.rodata .rodata.*) would take them otherwise. */
    .assets : ALIGN(16)
    {
        KEEP(*(.rodata.edgeist_*))
        . = ALIGN(16);
    } > FLASH

    /* --- In the SoCMEM, copied from the flash by the reset handler --------------------------------- */
    .text : ALIGN(8)
    {
        *(.text .text.* .gnu.linkonce.t.*)
        *(.cy_itcm .cy_ramfunc) /* the PDL's code for the TCM and for RAM: here everything is in RAM */
        *(.glue_7) *(.glue_7t) *(.vfp11_veneer) *(.v4_bx)
        KEEP(*(.init))
        KEEP(*(.fini))
        *(.rodata .rodata.* .gnu.linkonce.r.*)
        . = ALIGN(8);
    } > SOCMEM AT > FLASH

    .ARM.extab : ALIGN(8)
    {
        *(.ARM.extab* .gnu.linkonce.armextab.*)
        . = ALIGN(8);
    } > SOCMEM AT > FLASH

    .ARM.exidx : ALIGN(8)
    {
        __exidx_start = .;
        *(.ARM.exidx* .gnu.linkonce.armexidx.*)
        __exidx_end = .;
        . = ALIGN(8);
    } > SOCMEM AT > FLASH

    .data : ALIGN(8)
    {
        __data_start__ = .;
        *(.data .data.* .gnu.linkonce.d.*)
        . = ALIGN(8);
        PROVIDE_HIDDEN(__preinit_array_start = .);
        KEEP(*(.preinit_array))
        PROVIDE_HIDDEN(__preinit_array_end = .);
        . = ALIGN(4);
        PROVIDE_HIDDEN(__init_array_start = .);
        KEEP(*(SORT(.init_array.*)))
        KEEP(*(.init_array))
        PROVIDE_HIDDEN(__init_array_end = .);
        . = ALIGN(4);
        PROVIDE_HIDDEN(__fini_array_start = .);
        KEEP(*(SORT(.fini_array.*)))
        KEEP(*(.fini_array))
        PROVIDE_HIDDEN(__fini_array_end = .);
        . = ALIGN(8);
        __data_end__ = .;
    } > SOCMEM AT > FLASH
    __image_end__ = LOADADDR(.data) + SIZEOF(.data);

    .bss (NOLOAD) : ALIGN(8)
    {
        __bss_start__ = .;
        *(.bss .bss.* .gnu.linkonce.b.*)
        *(COMMON)
        *(.noinit .noinit.* .cy_sharedmem)
        . = ALIGN(8);
        __bss_end__ = .;
    } > SOCMEM

    /* The rest of the SoCMEM: the heap of newlib (_sbrk in syscalls.c). */
    .heap (NOLOAD) : ALIGN(8)
    {
        __heap_start__ = .;
        end = .;
        . = ORIGIN(SOCMEM) + LENGTH(SOCMEM);
        __heap_end__ = .;
    } > SOCMEM

    /* --- In the DTCM --------------------------------------------------------------------------------- */
    .ram_vectors (NOLOAD) : ALIGN(1024)
    {
        KEEP(*(.ram_vectors))
    } > DTCM

    /* Not cleared: the stack of the main task (board/board_rtos.c). */
    .dtcm_bss (NOLOAD) : ALIGN(8)
    {
        *(.dtcm_bss .dtcm_bss.*)
    } > DTCM

    .stack (NOLOAD) : ALIGN(8)
    {
        . = ORIGIN(DTCM) + LENGTH(DTCM) - __stack_size;
        __StackLimit = .;
        . += __stack_size;
        __StackTop = .;
    } > DTCM

    /* --- In the HyperRAM: not loaded, not cleared (see above) ---------------------------------------- */
    .hyperram (NOLOAD) : ALIGN(32)
    {
        *(.hyperram .hyperram.*)
        . = ALIGN(32);
    } > HYPERRAM

    /* The rest: the second region of the heap (startup/syscalls.c, board_heap_extend()). */
    .hyperram_heap (NOLOAD) : ALIGN(8)
    {
        __hyperram_heap_start__ = .;
        . = ORIGIN(HYPERRAM) + LENGTH(HYPERRAM);
        __hyperram_heap_end__ = .;
    } > HYPERRAM

}

ASSERT(ORIGIN(CHECKPOINT) % __edgeist_flash_sector_size == 0, "checkpoint region must start on a sector boundary")
ASSERT(LENGTH(CHECKPOINT) % (2 * __edgeist_flash_sector_size) == 0, "checkpoint region must hold an even number of sectors")
ASSERT(__image_end__ <= ORIGIN(CHECKPOINT), "the image reaches into the checkpoint region")
ASSERT(__heap_end__ - __heap_start__ >= 0x10000, "less than 64 KiB of heap left in the SoCMEM")
