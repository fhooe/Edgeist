/* Sipeed M0S Dock (Bouffalo Lab BL616, 4 MiB SPI NOR flash in the M0S module): memory layout of
 * the Edgeist firmware. Written by hand after the BL616 reference manual (memory map) and Bouffalo
 * SDK 2.3.39's bsp/board/bl616dk/bl616_common.ld.in, which this replaces.
 *
 * Flash (seen by the core through the cache at 0xA0000000 from the boot header's image offset on):
 *   offset 0x000000   4 KiB  boot header (startup/fw_header.c), read by the boot ROM
 *   offset 0x001000          firmware, mapped at 0xA0000000 (the ROM jumps to its first word)
 *   offset 0x300000   1 MiB  CHECKPOINT: the A/B checkpoint slots of the Edgeist application
 * RAM:
 *   OCRAM 0x62FC0000 320 KiB (cached; 0x22FC0000 is the same RAM uncached). The first KiB is left
 *         to the boot ROM, as in Bouffalo's linker scripts.
 *   WRAM  0x23010000 160 KiB (uncached): the buffers the WLAN MAC reaches by DMA; the rest is unused.
 */
OUTPUT_ARCH("riscv")
ENTRY(__start)

__edgeist_flash_sector_size = 4K;

/* The WRAM's split between the WLAN and the exchange memory of the Bluetooth controller
   (bl_sys_em_config() of Bouffalo's WLAN start-up reads it): no Bluetooth, all 160 KiB to the WLAN. */
PROVIDE(__LD_CONFIG_EM_SEL = 0);

/* Link-time switches of the MAC software (libmacsw, libfhost: weak symbols whose address is the value;
   an undefined one is 0), as Bouffalo's linker script sets them without the low-power firmware: the
   platform DMA for the frames on, the low-power mode off. */
PROVIDE(__macsw_conf_plat_dma_enable = 1);
PROVIDE(__macsw_conf_bl_wifi_ps_enable = 0);

MEMORY
{
    BOOT_HEADER (r)  : ORIGIN = 0xA0000000 - 0x1000, LENGTH = 4K
    FLASH (rx)       : ORIGIN = 0xA0000000, LENGTH = 0x300000 - 0x1000
    CHECKPOINT (r)   : ORIGIN = 0xA0000000 + 0x300000 - 0x1000, LENGTH = 1M
    RAM_NOCACHE (rw) : ORIGIN = 0x22FC0400, LENGTH = 320K - 1K
    RAM (rwx)        : ORIGIN = 0x62FC0400, LENGTH = 320K - 1K
    WIFI_RAM (rw)    : ORIGIN = 0x23010000, LENGTH = 160K
}

SECTIONS
{
    /* Boot header: flash offset 0, in front of the XIP window (not readable by the core). */
    .fw_header :
    {
        KEEP(*(.fw_header))
        . = ORIGIN(BOOT_HEADER) + LENGTH(BOOT_HEADER);
    } > BOOT_HEADER

    /* The reset code first: the boot ROM jumps to 0xA0000000. */
    .init :
    {
        KEEP(*(SORT_NONE(.init)))
    } > FLASH

    /* RAM the cache must not see: buffers of DMA (USB). Placed through the uncached alias of the
     * start of the OCRAM; the cached view below skips the same bytes. */
    .nocache_data : ALIGN(32)
    {
        __nocache_data_start = .;
        *(.nocache_ram)
        . = ALIGN(32);
        __nocache_data_end = .;
    } > RAM_NOCACHE AT > FLASH
    __nocache_data_load = LOADADDR(.nocache_data);

    .nocache_bss (NOLOAD) : ALIGN(32)
    {
        __nocache_bss_start = .;
        *(.nocache_noinit_ram)
        *(.noncacheable)
        . = ALIGN(32);
        __nocache_bss_end = .;
    } > RAM_NOCACHE

    .ram_skip_nocache (NOLOAD) :
    {
        . += __nocache_bss_end - ORIGIN(RAM_NOCACHE);
    } > RAM

    /* Code and constants that must not come from the flash: the flash and clock drivers run while
     * the flash is busy or its clock changes (copied to RAM by start.S). */
    .tcm_text : ALIGN(4)
    {
        __tcm_text_start = .;
        *(.tcm_code*)
        *(.sclock_rlt_code*)
        *libgcc.a:_udivdi3.o(.text*)
        . = ALIGN(4);
        __tcm_text_end = .;
    } > RAM AT > FLASH
    __tcm_text_load = LOADADDR(.tcm_text);

    .tcm_rodata : ALIGN(4)
    {
        __tcm_rodata_start = .;
        *(.tcm_const*)
        *(.sclock_rlt_const*)
        *bl616_glb*.o*(.rodata* .srodata*)
        *bl616_pds*.o*(.rodata* .srodata*)
        *bl616_common*.o*(.rodata* .srodata*)
        *bl616_clock*.o*(.rodata* .srodata*)
        *bl616_romapi_patch*.o*(.rodata* .srodata*)
        *bflb_sf_cfg*.o*(.rodata* .srodata*)
        *bflb_sf_ctrl*.o*(.rodata* .srodata*)
        *bflb_sflash*.o*(.rodata* .srodata*)
        *bflb_xip_sflash*.o*(.rodata* .srodata*)
        *bflb_flash*.o*(.rodata* .srodata*)
        *bflb_ef_ctrl*.o*(.rodata* .srodata*)
        *libgcc.a:_clz*.o(.rodata*)
        . = ALIGN(4);
        __tcm_rodata_end = .;
    } > RAM AT > FLASH
    __tcm_rodata_load = LOADADDR(.tcm_rodata);

    .text : ALIGN(4)
    {
        *(.text .text.*)
        . = ALIGN(4);
    } > FLASH

    .rodata : ALIGN(8)
    {
        /* RF parameters of the board (network/rf_params.c) for Bouffalo's RF driver, which finds
         * them through this symbol. */
        _ld_symbol_rftlv_address = .;
        KEEP(*(.rf_params))
        . = ALIGN(8);
        *(.rodata .rodata.*)
        *(.srodata .srodata.*)
        . = ALIGN(4);
    } > FLASH

    /* The constructors that start.S runs through Picolibc's __libc_init_array() before board_start().
     * Picolibc 1.8 (Bouffalo's toolchain) walks ONE list, from __bothinit_array_start to
     * __bothinit_array_end: .preinit_array and .init_array together, as its own picolibc.ld lays them
     * out. Its symbols are weak; without them both are 0 and no constructor ran (until 2026-11-23:
     * libstdc++'s, and a cluster node's transport object, stayed zero). The __preinit_/__init_array_
     * names are newlib's, kept for code that asks for them. */
    .init_array : ALIGN(4)
    {
        PROVIDE_HIDDEN(__preinit_array_start = .);
        PROVIDE_HIDDEN(__bothinit_array_start = .);
        KEEP(*(.preinit_array))
        PROVIDE_HIDDEN(__preinit_array_end = .);
        PROVIDE_HIDDEN(__init_array_start = .);
        KEEP(*(SORT_BY_INIT_PRIORITY(.init_array.*) SORT_BY_INIT_PRIORITY(.ctors.*)))
        KEEP(*(.init_array .ctors))
        PROVIDE_HIDDEN(__init_array_end = .);
        PROVIDE_HIDDEN(__bothinit_array_end = .);
        PROVIDE_HIDDEN(__fini_array_start = .);
        PROVIDE_HIDDEN(__fini_array_end = .);
    } > FLASH

    .data : ALIGN(8)
    {
        __data_start = .;
        *(.tcm_data)
        *(.data .data.*)
        . = ALIGN(8);
        PROVIDE(__global_pointer$ = . + 0x800);
        *(.sdata .sdata.* .sdata2 .sdata2.*)
        . = ALIGN(4);
        __data_end = .;
    } > RAM AT > FLASH
    __data_load = LOADADDR(.data);

    /* Thread-local storage of Picolibc (errno): the template, and a block for the code that runs
     * before the scheduler (FreeRTOS gives every task a block of its own). */
    .tdata : ALIGN_WITH_INPUT
    {
        *(.tdata .tdata.* .gnu.linkonce.td.*)
    } > RAM AT > FLASH
    .tbss (NOLOAD) :
    {
        *(.tbss .tbss.* .gnu.linkonce.tb.*)
        *(.tcommon)
        __tls_end = .;
    } > RAM
    PROVIDE(__tdata_start = ADDR(.tdata));
    PROVIDE(__tdata_source = LOADADDR(.tdata));
    PROVIDE(__tdata_size = SIZEOF(.tdata));
    PROVIDE(__tbss_start = ADDR(.tbss));
    PROVIDE(__tbss_offset = ADDR(.tbss) - ADDR(.tdata));
    PROVIDE(__tbss_size = SIZEOF(.tbss));
    PROVIDE(__tls_base = ADDR(.tdata));
    PROVIDE(__tls_align = MAX(MAX(ALIGNOF(.tdata), ALIGNOF(.tbss)), 4));
    PROVIDE(__tls_size = __tls_end - __tls_base);
    .tbss_space (NOLOAD) :
    {
        . = ADDR(.tbss) + SIZEOF(.tbss);
    } > RAM
    .tls_boot (NOLOAD) :
    {
        . = ALIGN(__tls_align);
        __boot_tls_start = .;
        . += __tls_size;
    } > RAM

    .bss (NOLOAD) : ALIGN(4)
    {
        __bss_start = .;
        *(.sbss .sbss.* .scommon)
        *(.bss .bss.*)
        *(COMMON)
        . = ALIGN(4);
        __bss_end = .;
    } > RAM

    /* Not cleared at start: the report of a fault survives the restart that follows it
     * (board/board.c). */
    .noinit (NOLOAD) : ALIGN(4)
    {
        *(.noinit .noinit.*)
        . = ALIGN(4);
    } > RAM

    /* The stack of the start-up code, which becomes the stack of the interrupts once FreeRTOS runs
     * (__freertos_irq_stack_top). */
    .stack (NOLOAD) : ALIGN(16)
    {
        . += 8K;
        __StackTop = .;
        __freertos_irq_stack_top = .;
    } > RAM

    /* Picolibc's malloc (sbrk) takes the rest of the OCRAM: FreeRTOS (heap_3), lwIP, the WLAN
     * driver and the few allocations of the application. */
    .heap (NOLOAD) : ALIGN(16)
    {
        __heap_start = .;
        . = ORIGIN(RAM) + LENGTH(RAM);
        __heap_end = .;
    } > RAM

    /* WRAM: the buffers of the WLAN MAC (Bouffalo's SHAREDRAM), zeroed by start.S. */
    .wifi_bss (NOLOAD) : ALIGN(16)
    {
        __wifi_bss_start = .;
        _sshram = .;
        *(SHAREDRAMIPC)
        *(SHAREDRAM)
        *(.wifi_ram*)
        _eshram = .;
        . = ALIGN(16);
        __wifi_bss_end = .;
    } > WIFI_RAM
    _heap_wifi_start = __wifi_bss_end;
    _heap_wifi_size = ORIGIN(WIFI_RAM) + LENGTH(WIFI_RAM) - _heap_wifi_start;

    /* Checkpoint region of the Edgeist application (boards/common/firmware/storage_region.c),
     * erased and programmed through platform/bl616. Not part of the image. */
    .checkpoint (NOLOAD) :
    {
        __edgeist_checkpoint_start = .;
        . = ORIGIN(CHECKPOINT) + LENGTH(CHECKPOINT);
        __edgeist_checkpoint_end = .;
    } > CHECKPOINT

    /* No C++ exceptions on the board. */
    /DISCARD/ :
    {
        *(.gcc_except_table .gcc_except_table.*)
        *(.eh_frame .eh_frame.* .eh_frame_hdr)
    }
}

/* The end of the image in the flash: the boot header's image length covers the firmware up to
 * here (tools/fw_image.py reads it from the .bin). */
__image_end = LOADADDR(.tdata) + SIZEOF(.tdata);

ASSERT(__edgeist_checkpoint_start % __edgeist_flash_sector_size == 0, "checkpoint region not sector aligned")
ASSERT((__edgeist_checkpoint_end - __edgeist_checkpoint_start) % (2 * __edgeist_flash_sector_size) == 0, "checkpoint region must be an even number of sectors")
ASSERT(__image_end <= ORIGIN(CHECKPOINT), "firmware overlaps the checkpoint region")
ASSERT(__heap_end - __heap_start >= 64K, "less than 64 KiB of heap")
ASSERT(ADDR(.init) == 0xA0000000, "the reset code must be the first word of the image")
