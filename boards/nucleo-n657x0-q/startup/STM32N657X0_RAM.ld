/*
 * Linker script of the NUCLEO-N657X0-Q firmware, development boot: the debugger loads the
 * image into the internal AXI SRAM and starts it; nothing is in the external flash (yet).
 * Written for this project after ST's STM32N657XX_AXISRAM2_fsbl.ld (CMSIS device N6); the
 * symbols are those of startup_stm32n657xx_fsbl.s and startup/sysmem.c.
 *
 *   0x34000000  CODE        1024K  AXISRAM1: vectors, firmware, NMCF model, factory weights, samples
 *   0x34100000  RAM          896K  AXISRAM2: data, bss, arena, heap, stack
 *
 * Checkpoints are in the external NOR flash (XSPI2, memory-mapped at 0x70000000, 64 MiB):
 *   0x73FE0000  CHECKPOINT   128K  A/B checkpoint slots (last 128 KiB of the flash, 32 blocks of 4 KiB)
 *   0x341F0000  DMA_RAM       64K  Ethernet DMA descriptors and receive buffers; non-cacheable (MPU)
 *
 * The core runs secure, so the secure aliases 0x34xxxxxx are used.
 */
ENTRY(Reset_Handler)

_Min_Heap_Size = 0x4000;   /* used once, at start-up, by ModelInfo and ModelRuntime */
_Min_Stack_Size = 0x4000;  /* the application runs on the main stack */

MEMORY
{
  CODE       (rx)  : ORIGIN = 0x34000000, LENGTH = 1024K
  RAM        (rw)  : ORIGIN = 0x34100000, LENGTH = 896K
  CHECKPOINT (r)   : ORIGIN = 0x73FE0000, LENGTH = 128K
  DMA_RAM    (rw)  : ORIGIN = 0x341F0000, LENGTH = 64K
}

_estack = ORIGIN(RAM) + LENGTH(RAM);
_sstack = _estack - _Min_Stack_Size;

/* Checkpoint region, read by the firmware (boards/common/app/app_default.cpp). */
__edgeist_flash_sector_size = 0x1000;
__edgeist_checkpoint_start = ORIGIN(CHECKPOINT);
__edgeist_checkpoint_end = ORIGIN(CHECKPOINT) + LENGTH(CHECKPOINT);
__dma_ram_start = ORIGIN(DMA_RAM);
__dma_ram_end = ORIGIN(DMA_RAM) + LENGTH(DMA_RAM);

SECTIONS
{
  .isr_vector :
  {
    . = ALIGN(1024);
    KEEP(*(.isr_vector))
    . = ALIGN(4);
  } >CODE

  .text :
  {
    . = ALIGN(4);
    *(.text)
    *(.text*)
    *(.glue_7)
    *(.glue_7t)
    *(.eh_frame)
    KEEP (*(.init))
    KEEP (*(.fini))
    . = ALIGN(4);
    _etext = .;
  } >CODE

  .rodata :
  {
    . = ALIGN(4);
    *(.rodata)
    *(.rodata*)   /* includes .rodata.edgeist_model, _trainable, _samples, _recipe */
    . = ALIGN(4);
  } >CODE

  .ARM.extab : { *(.ARM.extab* .gnu.linkonce.armextab.*) } >CODE
  .ARM :
  {
    __exidx_start = .;
    *(.ARM.exidx*)
    __exidx_end = .;
  } >CODE

  .preinit_array :
  {
    PROVIDE_HIDDEN (__preinit_array_start = .);
    KEEP (*(.preinit_array*))
    PROVIDE_HIDDEN (__preinit_array_end = .);
  } >CODE
  .init_array :
  {
    PROVIDE_HIDDEN (__init_array_start = .);
    KEEP (*(SORT(.init_array.*)))
    KEEP (*(.init_array*))
    PROVIDE_HIDDEN (__init_array_end = .);
  } >CODE
  .fini_array :
  {
    PROVIDE_HIDDEN (__fini_array_start = .);
    KEEP (*(SORT(.fini_array.*)))
    KEEP (*(.fini_array*))
    PROVIDE_HIDDEN (__fini_array_end = .);
  } >CODE

  /* Secure gateway veneers (-mcmse: SystemInit's non-secure entry points in the ST system file). */
  .gnu.sgstubs :
  {
    . = ALIGN(32);
    *(.gnu.sgstubs*)
    . = ALIGN(32);
  } >CODE

  _sidata = LOADADDR(.data);
  .data :
  {
    . = ALIGN(4);
    _sdata = .;
    *(.data)
    *(.data*)
    *(.RamFunc)
    *(.RamFunc*)
    . = ALIGN(4);
    _edata = .;
  } >RAM AT> CODE

  .bss (NOLOAD) :
  {
    . = ALIGN(4);
    _sbss = .;
    __bss_start__ = _sbss;
    *(.bss)
    *(.bss*)
    *(COMMON)
    . = ALIGN(4);
    _ebss = .;
    __bss_end__ = _ebss;
  } >RAM

  ._user_heap_stack (NOLOAD) :
  {
    . = ALIGN(8);
    PROVIDE ( end = . );
    PROVIDE ( _end = . );
    . = . + _Min_Heap_Size;
    . = . + _Min_Stack_Size;
    . = ALIGN(8);
  } >RAM

  /* Ethernet DMA descriptors and receive pool (BOARD_DMA_BUFFER): non-cacheable. */
  .dma_buffers (NOLOAD) :
  {
    . = ALIGN(32);
    *(.dma_buffers)
    *(.dma_buffers*)
  } >DMA_RAM

  .ARM.attributes 0 : { *(.ARM.attributes) }
}

ASSERT(ORIGIN(CHECKPOINT) % __edgeist_flash_sector_size == 0, "checkpoint region must start on a sector boundary")
ASSERT(LENGTH(CHECKPOINT) % (2 * __edgeist_flash_sector_size) == 0, "checkpoint region must hold an even number of sectors")
