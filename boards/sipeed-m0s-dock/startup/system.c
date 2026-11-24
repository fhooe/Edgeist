/* Sipeed M0S Dock (Bouffalo Lab BL616): core set-up before the C runtime. Written by hand after the
 * BL616 reference manual and Bouffalo SDK 2.3.39 (drivers/soc/bl616/std/startup/system_bl616.c,
 * SystemInit() and System_Post_Init()), keeping what this firmware needs.
 *
 * system_init() runs from the flash before .data and .bss exist: register writes only. It
 *   - holds the USB controller in reset and its PHY off until the USB console starts it (the boot ROM
 *     may have left its own USB device running),
 *   - opens the address ranges beyond the ROM and the PSRAM window to speculative fetches of the core
 *     (TZC "not locked" regions, as the SDK does: a prefetch into a closed range raises a bus error),
 *   - sets the physical memory protection: RAM and peripherals read/write/execute, ROM and flash
 *     read/execute, the core's own registers read/write, everything else no access (a stray pointer,
 *     NULL among them, then traps instead of reading garbage),
 *   - enables the T-Head extensions (Bouffalo's WLAN and PHY libraries use their instructions) and
 *     misaligned loads and stores in hardware,
 *   - sets up the CLIC: every interrupt off, not pending, not vectored; the software interrupts edge
 *     triggered (FreeRTOS uses none, the WLAN driver its own),
 *   - enables both caches, resets the UART signal routing, gives the whole WRAM to the system (no
 *     Bluetooth exchange memory).
 * system_after_copy() runs after start.S copied the RAM code: the copy went through the data cache,
 * the instruction cache must not hold stale lines of it. */
#include <stdint.h>

#include "bl616.h"
#include "bl616_glb.h"
#include "csi_core.h"
#include "glb_reg.h"
#include "pds_reg.h"
#include "tzc_sec_reg.h"

void system_init(void);
void system_after_copy(void);

/* --- TrustZone controller: the prefetch barrier ---------------------------------------------------- */
/* One region of a TZC address filter: its group (group_bits wide per region) in the control register,
 * its range ([31:16] first KiB, [15:0] last KiB, as the SDK computes them, including the wrap of the
 * 16-bit fields at 64 MiB), then enabled but not locked (bit 16 + region). */
static void tzc_open_region(uint32_t ctrl_offset, uint32_t region_offset, unsigned region, unsigned group_bits, uint32_t range)
{
    uint32_t value = BL_RD_WORD(TZC_SEC_BASE + ctrl_offset);
    value &= ~(((1U << group_bits) - 1U) << (region * group_bits)); /* group 0 */
    BL_WR_WORD(TZC_SEC_BASE + ctrl_offset, value);
    BL_WR_WORD(TZC_SEC_BASE + region_offset + region * 4U, range);
    value = BL_RD_WORD(TZC_SEC_BASE + ctrl_offset);
    value |= 1U << (region + 16U);
    BL_WR_WORD(TZC_SEC_BASE + ctrl_offset, value);
}

/* --- Physical memory protection (NAPOT regions, machine mode locked) -------------------------------- */
#define PMP_R 0x01U
#define PMP_W 0x02U
#define PMP_X 0x04U
#define PMP_NAPOT 0x18U
#define PMP_L 0x80U
#define PMP_NAPOT_ADDR(base, size) (((base) | (((size) >> 1) - 1U)) >> 2)

static void pmp_init(void)
{
    /* Entry i in pmpaddr<i>, its configuration in byte i of pmpcfg0/1. Lower entries win. */
    const uint32_t addr[8] = {
        0U,
        PMP_NAPOT_ADDR(0x20000000U, 0x10000000U), /* peripherals, uncached RAM aliases, WLAN */
        PMP_NAPOT_ADDR(0x62000000U, 0x02000000U), /* OCRAM and WRAM through the cache */
        PMP_NAPOT_ADDR(0x90000000U, 0x00020000U), /* boot ROM and its drivers */
        PMP_NAPOT_ADDR(0xA0000000U, 0x04000000U), /* flash (XIP window) */
        0U,
        PMP_NAPOT_ADDR(0xE0000000U, 0x10000000U), /* the core's registers: CLIC, machine timer */
        0x1FFFFFFFU, /* everything else (NAPOT of all 4 GiB) */
    };
    const uint8_t cfg[8] = {
        0U,
        PMP_L | PMP_NAPOT | PMP_R | PMP_W | PMP_X,
        PMP_L | PMP_NAPOT | PMP_R | PMP_W | PMP_X,
        PMP_L | PMP_NAPOT | PMP_R | PMP_X,
        PMP_L | PMP_NAPOT | PMP_R | PMP_X,
        0U,
        PMP_L | PMP_NAPOT | PMP_R | PMP_W,
        PMP_L | PMP_NAPOT,
    };
    __asm__ volatile("csrw pmpaddr0, %0" ::"r"(addr[0]));
    __asm__ volatile("csrw pmpaddr1, %0" ::"r"(addr[1]));
    __asm__ volatile("csrw pmpaddr2, %0" ::"r"(addr[2]));
    __asm__ volatile("csrw pmpaddr3, %0" ::"r"(addr[3]));
    __asm__ volatile("csrw pmpaddr4, %0" ::"r"(addr[4]));
    __asm__ volatile("csrw pmpaddr5, %0" ::"r"(addr[5]));
    __asm__ volatile("csrw pmpaddr6, %0" ::"r"(addr[6]));
    __asm__ volatile("csrw pmpaddr7, %0" ::"r"(addr[7]));
    const uint32_t cfg0 = (uint32_t)cfg[0] | ((uint32_t)cfg[1] << 8) | ((uint32_t)cfg[2] << 16) | ((uint32_t)cfg[3] << 24);
    const uint32_t cfg1 = (uint32_t)cfg[4] | ((uint32_t)cfg[5] << 8) | ((uint32_t)cfg[6] << 16) | ((uint32_t)cfg[7] << 24);
    __asm__ volatile("csrw pmpcfg0, %0" ::"r"(cfg0));
    __asm__ volatile("csrw pmpcfg1, %0" ::"r"(cfg1));
    __asm__ volatile("fence.i");
}

void system_init(void)
{
    /* USB: controller in reset, device role (IDDIG), PHY powered down. */
    BL_WR_WORD(PDS_BASE + PDS_USB_CTL_OFFSET, PDS_REG_USB_IDDIG_MSK);
    BL_WR_WORD(PDS_BASE + PDS_USB_PHY_CTRL_OFFSET, 0U);

    /* Prefetch barrier, open to group 0: the 64 MiB PSRAM window (no PSRAM on the M0S: start 0, last
       KiB 0xFFFF) and the 256 MiB above the 128 KiB of ROM (0x90020000 to 0xA0000000; the SDK's
       arithmetic wraps the end to 0xFFFF and sets every bit of the register). */
    tzc_open_region(TZC_SEC_TZC_PSRAMB_TZSRG_CTRL_OFFSET, TZC_SEC_TZC_PSRAMB_TZSRG_R0_OFFSET, 0U, 2U, 0x0000FFFFU);
    tzc_open_region(TZC_SEC_TZC_ROM_TZSRG_CTRL_OFFSET, TZC_SEC_TZC_ROM_TZSRG_R0_OFFSET, 1U, 4U, 0xFFFFFFFFU);

    pmp_init();

    /* T-Head extended instructions (mxstatus.THEADISAEE, bit 22) and misaligned access (MM, bit 15).
       The Edgeist code is compiled for misaligned loads and stores (-mno-strict-align, see
       cmake/toolchains/riscv64-unknown-elf-gcc.cmake); this function runs before any of it. The core
       does them in the cached memory only: in the uncached memory (0x2xxxxxxx) one is a fault. */
    uint32_t mxstatus = __get_MXSTATUS();
    mxstatus |= (1U << 22) | (1U << 15);
    __set_MXSTATUS(mxstatus);

    /* CLIC: all interrupt levels from the bits the CLIC has, every interrupt off and not pending. */
    CLIC->CLICCFG = (uint8_t)(((CLIC->CLICINFO & CLIC_INFO_CLICINTCTLBITS_Msk) >> CLIC_INFO_CLICINTCTLBITS_Pos) << CLIC_CLICCFG_NLBIT_Pos);
    for (uint32_t irq = 0; irq < (uint32_t)IRQn_LAST; ++irq) {
        CLIC->CLICINT[irq].IE = 0U;
        CLIC->CLICINT[irq].IP = 0U;
        CLIC->CLICINT[irq].ATTR = 0U; /* not vectored, level triggered */
    }
    CLIC->CLICINT[MSOFT_IRQn].ATTR = 0x2U; /* positive edge */
    CLIC->CLICINT[SDU_SOFT_RST_IRQn].ATTR = 0x2U;

    csi_dcache_enable();
    csi_icache_enable();

    /* No automatic push/pop of the stack and the context for interrupts (mexstatus SPUSHEN, SPSWAPEN):
       FreeRTOS saves the context itself. */
    uint32_t mexstatus = __get_MEXSTATUS();
    mexstatus &= ~(0x3U << 16);
    __set_MEXSTATUS(mexstatus);

    /* UART signals routed nowhere until a driver claims a pin (reset value of the boot ROM may differ). */
    BL_WR_REG(GLB_BASE, GLB_UART_CFG1, 0xFFFFFFFFU);
    BL_WR_REG(GLB_BASE, GLB_UART_CFG2, 0x0000FFFFU);

    /* WRAM: all 160 KiB for the system, none as exchange memory of the Bluetooth controller. */
    uint32_t sram_cfg3 = BL_RD_REG(GLB_BASE, GLB_SRAM_CFG3);
    sram_cfg3 = BL_SET_REG_BITS_VAL(sram_cfg3, GLB_EM_SEL, 0x00U);
    BL_WR_REG(GLB_BASE, GLB_SRAM_CFG3, sram_cfg3);
}

void system_after_copy(void)
{
    csi_dcache_clean();
    csi_icache_invalid();
}
