/*
 * Linker script of the FRDM-MCXN947 firmware (MCXN947, core 0 only). Written for this project
 * after the MCUXpresso SDK GCC script MCXN947_cm33_core0_flash.ld; the symbols are those the
 * SDK startup code (startup_MCXN947_cm33_core0.S) and startup/sysmem.c expect.
 *
 * Flash (2 MiB at 0x00000000, two 1 MiB blocks, 8 KiB sectors):
 *
 *   0x00000000  FLASH       1920K  vectors, firmware, NMCF model, factory weights, samples
 *   0x001E0000  CHECKPOINT   128K  A/B checkpoint slots of edgeist::CheckpointManager
 *                                  (block 1, sectors 240..255; each slot is 8 sectors)
 *
 * The checkpoint region is in flash block 1; while firmware fits into block 0 (1 MiB) the code
 * stays readable while the region is erased.
 *
 * RAM: 416 KiB at 0x20000000 (RAMA..RAMH; the SDK splits it between the two cores, here core 0
 * has all of it; SystemInit() turns the RAM ECC off for the full size, SystemInitHook() in
 * board/board.c enables the clocks of all banks before .data and .bss are written).
 *
 * The stack is at the *start* of the RAM, in RAMA: the startup code uses it before
 * SystemInitHook() runs, and a bank that is not clocked yet would stall the bus on the first
 * push (seen on the board: the core hung and the debugger only got WAIT answers). The stack
 * grows down towards 0x20000000; MSPLIM (= __StackLimit) turns an overflow into a fault.
 */
ENTRY(Reset_Handler)

_Min_Heap_Size = 0x4000;   /* used once, at start-up, by ModelInfo and ModelRuntime */
__stack_size = 0x4000;     /* the application runs on the main stack */
_Min_Stack_Size = 0;       /* for _sbrk (sysmem.c): the stack is not above the heap here */

MEMORY
{
  FLASH      (rx)  : ORIGIN = 0x00000000, LENGTH = 1920K
  CHECKPOINT (r)   : ORIGIN = 0x001E0000, LENGTH = 128K
  STACK      (rw)  : ORIGIN = 0x20000000, LENGTH = 16K
  RAM        (rwx) : ORIGIN = 0x20004000, LENGTH = 400K
}

/* Checkpoint region, read by the firmware (boards/common/app/app_default.cpp). */
__edgeist_flash_sector_size = 0x2000;
__edgeist_checkpoint_start = ORIGIN(CHECKPOINT);
__edgeist_checkpoint_end = ORIGIN(CHECKPOINT) + LENGTH(CHECKPOINT);

SECTIONS
{
  .stack (NOLOAD) :
  {
    __StackLimit = .;
    . = . + __stack_size;
    __StackTop = .;
  } > STACK

  .interrupts :
  {
    . = ALIGN(4);
    KEEP(*(.isr_vector))
    . = ALIGN(4);
  } > FLASH

  .text :
  {
    . = ALIGN(4);
    *(.text)
    *(.text*)
    *(.rodata)
    *(.rodata*)       /* includes .rodata.edgeist_model, _trainable, _samples, _recipe */
    *(.glue_7)
    *(.glue_7t)
    *(.eh_frame)
    KEEP (*(.init))
    KEEP (*(.fini))
    . = ALIGN(4);
  } > FLASH

  .ARM.extab : { *(.ARM.extab* .gnu.linkonce.armextab.*) } > FLASH
  .ARM :
  {
    __exidx_start = .;
    *(.ARM.exidx*)
    __exidx_end = .;
  } > FLASH

  .preinit_array :
  {
    PROVIDE_HIDDEN (__preinit_array_start = .);
    KEEP (*(.preinit_array*))
    PROVIDE_HIDDEN (__preinit_array_end = .);
  } > FLASH
  .init_array :
  {
    PROVIDE_HIDDEN (__init_array_start = .);
    KEEP (*(SORT(.init_array.*)))
    KEEP (*(.init_array*))
    PROVIDE_HIDDEN (__init_array_end = .);
  } > FLASH
  .fini_array :
  {
    PROVIDE_HIDDEN (__fini_array_start = .);
    KEEP (*(SORT(.fini_array.*)))
    KEEP (*(.fini_array*))
    PROVIDE_HIDDEN (__fini_array_end = .);
  } > FLASH

  __etext = .;            /* load address of .data, read by the startup code */

  .data : AT(__etext)
  {
    . = ALIGN(4);
    __data_start__ = .;
    *(.ramfunc*)
    *(.data)
    *(.data*)
    . = ALIGN(4);
    __data_end__ = .;
  } > RAM

  .bss (NOLOAD) :
  {
    . = ALIGN(4);
    __bss_start__ = .;
    *(.bss)
    *(.bss*)
    *(COMMON)
    . = ALIGN(4);
    __bss_end__ = .;
  } > RAM

  /* Heap for newlib (_sbrk in startup/sysmem.c) from _end up to the stack. */
  ._user_heap_stack (NOLOAD) :
  {
    . = ALIGN(8);
    PROVIDE(end = .);
    PROVIDE(_end = .);
    __HeapBase = .;          /* the startup code zero-fills [__HeapBase, __HeapLimit) */
    __HeapLimit = .;
    . = . + _Min_Heap_Size;
    . = ALIGN(8);
  } > RAM

  _estack = ORIGIN(RAM) + LENGTH(RAM); /* upper limit of the heap for _sbrk */
  PROVIDE(__stack = __StackTop);

  .ARM.attributes 0 : { *(.ARM.attributes) }
}

ASSERT(__etext + (__data_end__ - __data_start__) <= ORIGIN(CHECKPOINT), "FLASH overlaps the checkpoint region")
ASSERT(ORIGIN(CHECKPOINT) % __edgeist_flash_sector_size == 0, "checkpoint region must start on a flash sector boundary")
ASSERT(LENGTH(CHECKPOINT) % (2 * __edgeist_flash_sector_size) == 0, "checkpoint region must hold an even number of flash sectors")
ASSERT(ORIGIN(CHECKPOINT) + LENGTH(CHECKPOINT) <= 2048K, "checkpoint region runs past the end of the flash")
ASSERT(ORIGIN(CHECKPOINT) / 1024K == (ORIGIN(CHECKPOINT) + LENGTH(CHECKPOINT) - 1) / 1024K, "checkpoint region must stay inside one flash block")
