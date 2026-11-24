/* The starter's protection setup: what the non-secure Cortex-M55 may use. Written by hand; the
 * policy is simple and the same for every Edgeist firmware:
 *
 * - Memories (MPC, per protection context): the SoCMEM, the QSPI flash from the firmware's slot on
 *   and the HyperRAM on SMIF1 (board_layout.h) are non-secure and readable and writable by the
 *   Cortex-M33 (PC2 and PC5), the Cortex-M55 (PC6) and the debugger (PC7). The rest stays as the
 *   boot firmware left it: secure (the starter's own flash and SRAM). The firmware sets SMIF1 and
 *   the HyperRAM up itself (board/hyperram.c); the starter only clocks and enables the block (its
 *   MPCs are part of it) and gives its pads to the non-secure side. Without the HyperRAM's MPCs the
 *   firmware still starts, and runs without it (the handoff record says so).
 * - Peripherals (PPC): every region is non-secure and open to every protection context, except
 *   the ones that guard the security of the chip itself (the PPCs, MPCs and memory-controller
 *   setup, the boot and protection-context registers of the CPUs, the secure part of the SRSS)
 *   and the control of the Cortex-M55 (started and stopped by the starter only).
 * - SAU of the Cortex-M33: the non-secure aliases of memory and peripherals are non-secure, so the
 *   starter itself reaches what it handed over (the handoff record) through them.
 * - Bus masters of the Cortex-M55's side that move data on their own (DMA): the USB high-speed and
 *   SD host controllers on its expansion interconnect and its AXI DMA controller make non-secure,
 *   privileged transfers with the protection context of the Cortex-M55 (PC6), like the Cortex-M55
 *   itself, so the MPCs let them into the SoCMEM.
 */
#include <stdbool.h>

#include "board_layout.h"
#include "cy_device_headers.h"
#include "cy_cmsis_utils.h"
#include "cy_gpio.h"
#include "cy_mpc.h"
#include "cy_ms_ctl.h"
#include "cy_ppc.h"
#include "cy_sysclk.h"
#include "starter.h"

#define PC_MASK_ALL 0xFFUL /* PC0 ... PC7 */
#define CM55_PC 6UL /* the protection context of the Cortex-M55 */
#define MPC_INIT_TIMEOUT_US 10000UL /* the MPCs of SMIF1 take about 10 us */

static cy_en_mpc_status_t open_mpc_status(MPC_Type* mpc, uint32_t offset, uint32_t size)
{
    static const cy_stc_mpc_rot_cfg_t open[] = {
        { .pc = CY_MPC_PC_2, .secure = CY_MPC_NON_SECURE, .access = CY_MPC_ACCESS_RW },
        { .pc = CY_MPC_PC_5, .secure = CY_MPC_NON_SECURE, .access = CY_MPC_ACCESS_RW },
        { .pc = CY_MPC_PC_6, .secure = CY_MPC_NON_SECURE, .access = CY_MPC_ACCESS_RW },
        { .pc = CY_MPC_PC_7, .secure = CY_MPC_NON_SECURE, .access = CY_MPC_ACCESS_RW },
    };
    Cy_Mpc_SetViolationResponse(mpc, CY_MPC_BUS_ERR); /* a fault, not silently read-as-zero */
    for (uint32_t i = 0; i < sizeof(open) / sizeof(open[0]); ++i) {
        const cy_en_mpc_status_t status = Cy_Mpc_ConfigRotMpcStruct(mpc, offset, size, &open[i]);
        if (status != CY_MPC_SUCCESS) {
            return status;
        }
    }
    return CY_MPC_SUCCESS;
}

static int open_mpc(MPC_Type* mpc, uint32_t offset, uint32_t size)
{
    return open_mpc_status(mpc, offset, size) == CY_MPC_SUCCESS ? 0 : -1;
}

int starter_open_memories(void)
{
    const uint32_t firmware_bytes = BOARD_QSPI_BYTES - BOARD_QSPI_FIRMWARE_OFFSET;
    /* The QSPI flash has one MPC on the AHB port (Cortex-M33, through the SMIF cache) and one on
       the AXI port (Cortex-M55). */
    if (open_mpc((MPC_Type*)SMIF0_CACHE_BLOCK_CACHEBLK_AHB_MPC0, BOARD_QSPI_FIRMWARE_OFFSET, firmware_bytes) != 0
        || open_mpc((MPC_Type*)SMIF0_CORE_AXI_MPC0, BOARD_QSPI_FIRMWARE_OFFSET, firmware_bytes) != 0) {
        return -1;
    }
    return open_mpc((MPC_Type*)SOCMEM_SRAM_MPC0, 0UL, BOARD_SOCMEM_BYTES);
}

int starter_open_hyperram(void)
{
    /* SMIF1 clocked and out of reset (the boot firmware leaves it off), and enabled: its MPCs are
       part of it and initialise themselves only while the SMIF core is enabled (until then
       INIT_IN_PROGRESS stays set; seen on the kit). The MPCs keep their settings when the firmware
       disables and enables the SMIF core again to set it up (board/hyperram.c; seen as well). */
    Cy_SysClk_PeriGroupSlaveInit(CY_MMIO_SMIF01_PERI_NR, CY_MMIO_SMIF01_GROUP_NR, CY_MMIO_SMIF01_SLAVE_NR, CY_MMIO_SMIF01_CLK_HF_NR);
    SMIF1_CORE->CTL |= SMIF_CORE_CTL_ENABLED_Msk;
    /* Then the MPCs, the same two ports as for the QSPI flash. */
    static const struct {
        MPC_Type* mpc;
        const char* name;
    } k_mpcs[] = {
        { (MPC_Type*)SMIF1_CACHE_BLOCK_CACHEBLK_AHB_MPC0, "AHB" },
        { (MPC_Type*)SMIF1_CORE_AXI_MPC0, "AXI" },
    };
    for (uint32_t waited_us = 0; waited_us < MPC_INIT_TIMEOUT_US
         && ((k_mpcs[0].mpc->ROT_BLK_CFG | k_mpcs[1].mpc->ROT_BLK_CFG) & RAMC_MPC_ROT_BLK_CFG_INIT_IN_PROGRESS_Msk) != 0UL;
         waited_us += 10U) {
        Cy_SysLib_DelayUs(10U);
    }
    for (uint32_t i = 0; i < sizeof(k_mpcs) / sizeof(k_mpcs[0]); ++i) {
        const cy_en_mpc_status_t status = open_mpc_status(k_mpcs[i].mpc, 0UL, BOARD_HYPERRAM_BYTES);
        if (status != CY_MPC_SUCCESS) {
            starter_print("starter: MPC of SMIF1 (%s port): status 0x%08lx, ROT_BLK_CFG 0x%08lx; SMIF1 CTL 0x%08lx, CLK_HF4 %lu MHz\r\n",
                k_mpcs[i].name, (unsigned long)status, (unsigned long)k_mpcs[i].mpc->ROT_BLK_CFG, (unsigned long)SMIF1_CORE->CTL,
                (unsigned long)(Cy_SysClk_ClkHfIsEnabled(4U) ? Cy_SysClk_ClkHfGetFrequency(4U) / 1000000UL : 0UL));
            return -1;
        }
    }
    return 0;
}

/* The regions that stay secure. */
static bool keeps_secure(uint32_t region)
{
    switch (region) {
    case PROT_PERI0_GR0_GROUP: /* clock and slave control of peripheral group 0 */
    case PROT_PERI0_GR0_BOOT:
    case PROT_PERI0_GR1_BOOT:
    case PROT_PERI0_GR2_BOOT:
    case PROT_PERI0_GR3_BOOT:
    case PROT_PERI0_GR4_BOOT:
    case PROT_PERI0_GR5_BOOT:
    case PROT_PERI0_PPC0_PPC_PPC_SECURE:
    case PROT_PERI0_PPC0_PPC_PPC_NONSECURE:
    case PROT_PERI0_RRAMC0_RRAM_EXTRA_AREA_RRAMC_PROTECTED:
    case PROT_PERI0_RRAMC0_RRAM_EXTRA_AREA_RRAMC_REPAIR:
    case PROT_PERI0_RRAMC0_RRAM_EXTRA_AREA_RRAMC_EXTRA:
    case PROT_PERI0_RRAMC0_RRAMC0_RRAMC_M0SEC:
    case PROT_PERI0_RRAMC0_MPC0_PPC_MPC_MAIN:
    case PROT_PERI0_RRAMC0_MPC1_PPC_MPC_MAIN:
    case PROT_PERI0_RRAMC0_MPC0_PPC_MPC_PC:
    case PROT_PERI0_RRAMC0_MPC1_PPC_MPC_PC:
    case PROT_PERI0_RRAMC0_MPC0_PPC_MPC_ROT:
    case PROT_PERI0_RRAMC0_MPC1_PPC_MPC_ROT:
    case PROT_PERI0_RRAMC0_RRAM_SFR_RRAMC_SFR_FPGA:
    case PROT_PERI0_RRAMC0_RRAM_SFR_RRAMC_SFR_NONUSER:
    case PROT_PERI0_RAMC0_BOOT:
    case PROT_PERI0_RAMC1_BOOT:
    case PROT_PERI0_MXCM33_BOOT_PC0:
    case PROT_PERI0_MXCM33_BOOT_PC1:
    case PROT_PERI0_MXCM33_BOOT_PC3:
    case PROT_PERI0_MXCM33_BOOT:
    case PROT_PERI0_CPUSS_AP:
    case PROT_PERI0_MS0_MAIN:
    case PROT_PERI0_MS4_MAIN:
    case PROT_PERI0_MS5_MAIN:
    case PROT_PERI0_MS6_MAIN:
    case PROT_PERI0_MS7_MAIN:
    case PROT_PERI0_MS8_MAIN:
    case PROT_PERI0_MS9_MAIN:
    case PROT_PERI0_MS10_MAIN:
    case PROT_PERI0_MS11_MAIN:
    case PROT_PERI0_MS29_MAIN:
    case PROT_PERI0_MS31_MAIN:
    case PROT_PERI0_MS_PC31_PRIV:
    case PROT_PERI0_CPUSS_SL_CTL_GROUP:
    case PROT_PERI0_SRSS_SECURE2:
    case PROT_PERI0_SRSS_SECURE:
    case PROT_PERI0_M0SECCPUSS_STATUS_MAIN:
    case PROT_PERI0_M0SECCPUSS_STATUS_PC1:
    case PROT_PERI1_PPC1_PPC_PPC_SECURE:
    case PROT_PERI1_PPC1_PPC_PPC_NONSECURE:
    case PROT_PERI1_MXCM55_CM55:
    case PROT_PERI1_MXCM55_CM55_S:
    case PROT_PERI1_MXCM55_CM55_NS:
    case PROT_PERI1_MXCM55_BOOT:
        return true;
    default:
        return false;
    }
}

static int open_region(PPC_Type* ppc, uint32_t region)
{
    static const cy_stc_ppc_attribute_t open = {
        .pcMask = PC_MASK_ALL,
        .secAttribute = CY_PPC_NON_SECURE,
        .privAttribute = CY_PPC_NONPRIV,
    };
    if (Cy_Ppc_ConfigAttrib(ppc, (cy_en_prot_region_t)region, &open) != CY_PPC_SUCCESS
        || Cy_Ppc_SetPcMask(ppc, (cy_en_prot_region_t)region, PC_MASK_ALL) != CY_PPC_SUCCESS) {
        return -1;
    }
    return 0;
}

static int open_ppc(PPC_Type* ppc, uint32_t first, uint32_t last)
{
    (void)Cy_Ppc_InitPpc(ppc, CY_PPC_BUS_ERR);
    for (uint32_t region = first; region <= last; ++region) {
        if (!keeps_secure(region) && open_region(ppc, region) != 0) {
            return -1;
        }
    }
    return 0;
}

int starter_open_cm55_tcm(void)
{
    /* Before the Cortex-M55 is started: Cy_SysEnableCM55() clears the start of its ITCM through the
       non-secure alias of the TCMs on the system bus. */
    if (open_region(PPC1, (uint32_t)PROT_PERI1_ITCM) != 0) {
        return -1;
    }
    return open_region(PPC1, (uint32_t)PROT_PERI1_DTCM);
}

void starter_configure_masters(void)
{
    static const en_ms_ctl_master_t k_masters[] = {
        CY_MS_CTL_ID_EXP_APPCPUSS_MS_0, CY_MS_CTL_ID_EXP_APPCPUSS_MS_1, CY_MS_CTL_ID_EXP_APPCPUSS_MS_2, CY_MS_CTL_ID_AXIDMAC0_MS,
    };
    for (uint32_t i = 0; i < sizeof(k_masters) / sizeof(k_masters[0]); ++i) {
        (void)Cy_Ms_Ctl_ConfigBusMasterV1(k_masters[i], true, true, 1UL << CM55_PC);
        (void)Cy_Ms_Ctl_SetActivePCV1(k_masters[i], CM55_PC);
    }
}

int starter_open_peripherals(void)
{
    if (open_ppc(PPC0, (uint32_t)PROT_PERI0_MAIN, (uint32_t)PROT_PERI0_END) != 0) {
        return -1;
    }
    return open_ppc(PPC1, (uint32_t)PROT_PERI1_START, (uint32_t)PROT_PERI1_END);
}

void starter_release_pins(void)
{
    /* The console pins and the LED the starter took (main.c) go back to the non-secure side, where
       the boot firmware had left every pin. */
    Cy_GPIO_SetHSIOM_SecPin(GPIO_PRT6, 7U, 1UL);
    Cy_GPIO_SetHSIOM_SecPin(GPIO_PRT6, 5U, 1UL);
    Cy_GPIO_SetHSIOM_SecPin(GPIO_PRT10, 7U, 1UL);
    Cy_GPIO_SetHSIOM_SecPin(GPIO_PRT7, 4U, 1UL); /* EXT_CLK (clocks.c) */
    /* SMIF1's own pads (port 0: DQ0 to DQ7 of the HyperRAM, P4.0 to P4.7; port 1: the clock; port
       2: RWDS): non-secure, so that the firmware sets them up (board/hyperram.c). */
    for (uint32_t pin = 0U; pin < 8U; ++pin) {
        Cy_GPIO_SetHSIOM_SecPin((GPIO_PRT_Type*)SMIF1_CORE_SMIF_GPIO_SMIF_PRT0, pin, 1UL);
    }
    Cy_GPIO_SetHSIOM_SecPin((GPIO_PRT_Type*)SMIF1_CORE_SMIF_GPIO_SMIF_PRT1, 0U, 1UL);
    Cy_GPIO_SetHSIOM_SecPin((GPIO_PRT_Type*)SMIF1_CORE_SMIF_GPIO_SMIF_PRT1, 1U, 1UL);
    Cy_GPIO_SetHSIOM_SecPin((GPIO_PRT_Type*)SMIF1_CORE_SMIF_GPIO_SMIF_PRT2, 0U, 1UL);
}

void starter_enable_sau(void)
{
    /* Non-secure: 0x00000000-0x0FFFFFFF, 0x20000000-0x2FFFFFFF and 0x40000000-0xFFFFFFFF. The
       IDAU of the chip keeps the secure aliases (address bit 28 set) secure inside them. */
    static const cy_stc_sau_config_t regions[] = {
        { .reg_num = 0U, .base_addr = 0x00000000UL, .size = 0x10000000UL, .nsc = false },
        { .reg_num = 1U, .base_addr = 0x20000000UL, .size = 0x10000000UL, .nsc = false },
        { .reg_num = 2U, .base_addr = 0x40000000UL, .size = 0xC0000000UL, .nsc = false },
    };
    Cy_SAU_Init(SAU, regions, (uint8_t)(sizeof(regions) / sizeof(regions[0])));
    __DSB();
    __ISB();
}
