/* The memory regions of the secure Cortex-M33 image (the starter), for the secure linker script of
 * the BSP (drivers/TARGET_KIT_PSE84_AI/COMPONENT_CM33/TOOLCHAIN_GCC_ARM/pse84_s_cm33.ld), which
 * INCLUDEs this file by its name. Written by hand from the memory layout of the kit: the boot
 * firmware of the chip starts the secure image from the external QSPI flash at 0x60100000 (after a
 * MCUboot header of 0x400 bytes); the secure code bus sees that flash at 0x18000000, the secure
 * system bus the SRAM at 0x34000000 and the code bus the same SRAM at 0x14000000. */
MEMORY
{
    m33s_nvm_C_S              (rx)  : ORIGIN = 0x18100000, LENGTH = 0x00200000  /* QSPI 0x60100000 */
    m33s_trailer_C_S          (r)   : ORIGIN = 0x18300000, LENGTH = 0x00040000  /* QSPI 0x60300000 */
    m33s_shared_S             (rw)  : ORIGIN = 0x34001000, LENGTH = 0x00001000
    m33s_code_S               (rwx) : ORIGIN = 0x34002000, LENGTH = 0x00035000  /* SRAM, system bus */
    m33s_code_C_S             (rx)  : ORIGIN = 0x14002000, LENGTH = 0x00035000  /* the same SRAM, code bus */
    m33s_data_S               (rw)  : ORIGIN = 0x34037000, LENGTH = 0x00021000
    m33s_allocatable_shared_S (rw)  : ORIGIN = 0x340FD000, LENGTH = 0x00001000
}

REGION_ALIAS("m33s_nvm_sel_S", m33s_nvm_C_S)
REGION_ALIAS("m33s_trailer_sel_S", m33s_trailer_C_S)
REGION_ALIAS("m33s_code_sel_S", m33s_code_C_S)
