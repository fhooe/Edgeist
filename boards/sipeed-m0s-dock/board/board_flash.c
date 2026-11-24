/* Sipeed M0S Dock: the flash. Written by hand with Bouffalo's flash driver (LHAL bflb_flash.c and
 * flash/, most of whose functions run in the chip's ROM).
 *
 * The boot ROM reads the flash as the boot header tells it (startup/fw_header.c): two data lines at
 * 40 MHz, from the crystal. board_flash_init() then sets it up for the firmware as Bouffalo's SDK does
 * after the start (bsp/board/bl616dk/board.c, board_flash_init(), and board_flash_psram.c,
 * board_set_flash_80m()):
 *
 *  1. bflb_flash_init() finds the flash by its JEDEC ID in the driver's table (the M0S module's
 *     GD25LQ32: quad I/O with continuous read), sets its quad-enable bit and lets the cache read it
 *     with four lines (command 0xEB).
 *  2. The read timing is measured: the flash clock is raised step by step from 27.8 to 125 MHz (the
 *     sources and dividers of Bouffalo's table, and the WLAN PLL's fractional divider moved between
 *     them), and at each step the boot header is read with four lines and its CRC-32 checked. The
 *     period of the first step at which it no longer reads right (after one at which it did) tells how
 *     late the flash's data arrive.
 *  3. From that period: the flash clock becomes 80 MHz (the PLL's 80 MHz output) and the controller
 *     samples the data 1.5 clocks or 1 clock after it sent the edge; data that arrive between the two
 *     windows get a delay on the data lines (up to 3 steps, then on the clock as well) until they fit
 *     1.5 clocks. If the measurement finds nothing that fits, the flash stays at 40 MHz.
 *
 * All of this runs from RAM (.tcm_code, with its table in .tcm_const) with the interrupts off: the
 * flash cannot be read meanwhile, and the core runs from the RC oscillator and from the PLL at 240 MHz
 * while the PLL's divider moves. board_init() calls it first; clock_init() then sets the PLL and the core
 * to their final 320 MHz again (Bouffalo: board_flash_init() before system_clock_init()).
 *
 * The flash operations of platform/bl616 (bl616_port.h) on the same driver: bflb_flash_erase() and
 * bflb_flash_write() run from RAM with the interrupts off and leave the flash in its read mode again;
 * afterwards the cache may still hold the old content of the range, so it is invalidated through the
 * XIP addresses (flash offset - image offset + 0xA0000000). */
#include <stdint.h>

#include "bflb_clock.h"
#include "bflb_common.h"
#include "bflb_flash.h"
#include "bflb_l1c.h"
#include "bflb_sf_ctrl.h"
#include "bflb_sflash.h"
#include "bflb_xip_sflash.h"
#include "bl616_clock.h"
#include "bl616_glb.h"
#include "board_hal.h"
#include "edgeist/platform/bl616/bl616_port.h"
#include "hardware/sf_ctrl_reg.h"

#define XIP_BASE 0xA0000000U
#define RAM_CODE(name) __attribute__((section(".tcm_code.board_flash_" name), noinline))

/* --- Read timing (Bouffalo: board_flash_psram.c) ----------------------------------------------------- */
typedef struct {
    uint8_t clock; /* the source of the flash clock (GLB_SFLASH_CLK_...) */
    uint8_t divider; /* the flash clock is the source divided by divider + 1 */
    uint8_t period; /* the flash clock's period at this step in 0.2 ns (five times its nanoseconds) */
    uint32_t sdmin; /* the WLAN PLL's fractional divider: its VCO runs at 40 MHz * sdmin / 2^20 (960 MHz: 25165824) */
} flash_step_t;

/* Bouffalo's steps (flash_clock_para_list[]): 27.8 MHz (36 ns) to 125 MHz (8 ns). In RAM: read while the
 * flash cannot be read. */
static const flash_step_t g_flash_steps[] __attribute__((section(".tcm_const.board_flash_steps"))) = {
    { GLB_SFLASH_CLK_WIFIPLL_120M, 3U, 180U, 23320330U },
    { GLB_SFLASH_CLK_WIFIPLL_120M, 3U, 175U, 23991419U },
    { GLB_SFLASH_CLK_WIFIPLL_120M, 3U, 170U, 24662508U },
    { GLB_SFLASH_CLK_WIFIPLL_120M, 3U, 165U, 25231360U },
    { GLB_SFLASH_CLK_WIFIPLL_120M, 3U, 160U, 26282666U },
    { GLB_SFLASH_CLK_WIFIPLL_120M, 3U, 155U, 27123712U },
    { GLB_SFLASH_CLK_WIFIPLL_120M, 3U, 150U, 27961852U },
    { GLB_SFLASH_CLK_MUXPLL_80M, 1U, 145U, 21705523U },
    { GLB_SFLASH_CLK_MUXPLL_80M, 1U, 140U, 22465741U },
    { GLB_SFLASH_CLK_MUXPLL_80M, 1U, 135U, 23278387U },
    { GLB_SFLASH_CLK_MUXPLL_80M, 1U, 130U, 24222106U },
    { GLB_SFLASH_CLK_MUXPLL_80M, 1U, 125U, 25165824U },
    { GLB_SFLASH_CLK_MUXPLL_80M, 1U, 120U, 26214400U },
    { GLB_SFLASH_CLK_MUXPLL_80M, 1U, 115U, 27341619U },
    { GLB_SFLASH_CLK_WIFIPLL_96M, 1U, 110U, 23890944U },
    { GLB_SFLASH_CLK_WIFIPLL_96M, 1U, 105U, 25031611U },
    { GLB_SFLASH_CLK_WIFIPLL_96M, 1U, 100U, 26282666U },
    { GLB_SFLASH_CLK_WIFIPLL_96M, 1U, 95U, 27665134U },
    { GLB_SFLASH_CLK_WIFIPLL_120M, 1U, 90U, 23364239U },
    { GLB_SFLASH_CLK_WIFIPLL_120M, 1U, 85U, 24735143U },
    { GLB_SFLASH_CLK_WIFIPLL_120M, 1U, 80U, 26282666U },
    { GLB_SFLASH_CLK_WIFIPLL_120M, 1U, 75U, 28032040U },
    { GLB_SFLASH_CLK_MUXPLL_80M, 0U, 70U, 22525296U },
    { GLB_SFLASH_CLK_MUXPLL_80M, 0U, 65U, 24259952U },
    { GLB_SFLASH_CLK_MUXPLL_80M, 0U, 60U, 26214400U },
    { GLB_SFLASH_CLK_WIFIPLL_96M, 0U, 55U, 23831272U },
    { GLB_SFLASH_CLK_WIFIPLL_96M, 0U, 50U, 26214400U },
    { GLB_SFLASH_CLK_WIFIPLL_120M, 0U, 45U, 23301688U },
    { GLB_SFLASH_CLK_WIFIPLL_120M, 0U, 40U, 26214400U },
};
#define FLASH_STEPS (sizeof(g_flash_steps) / sizeof(g_flash_steps[0]))

/* The controller's timing (in RAM, set field by field: no initializer the compiler might copy from the
 * flash). */
static struct sf_ctrl_cfg_type g_sf_ctrl;
/* What board_flash_init() found, for board_flash_info(). */
static uint8_t g_measured; /* the period of the first step that failed, 0.2 ns; 0: none */
static uint8_t g_final; /* the same after the added delay */
static uint8_t g_added; /* delay steps added */
static int8_t g_sampling; /* 0: stayed at 40 MHz, 2: 1 clock, 3: 1.5 clocks */

static void RAM_CODE("timing") set_timing(uint8_t clk_delay, uint8_t rx_clk_invert)
{
    g_sf_ctrl.owner = SF_CTRL_OWNER_SAHB;
    g_sf_ctrl.en32b_addr = 0U;
    g_sf_ctrl.clk_delay = clk_delay; /* read data one clock later */
    g_sf_ctrl.clk_invert = 1U;
    g_sf_ctrl.rx_clk_invert = rx_clk_invert; /* and half a clock later */
    g_sf_ctrl.do_delay = 0U;
    g_sf_ctrl.di_delay = 0U;
    g_sf_ctrl.oe_delay = 0U;
    bflb_sflash_init(&g_sf_ctrl, NULL);
}

/* The delays of the pads off, or di_steps on the data inputs and clk_steps on the clock output (each
 * step about 1 ns; Bouffalo: "add ~3 ns delay" for three). */
static void RAM_CODE("pad_delays") set_pad_delays(uint8_t di_steps, uint8_t clk_steps)
{
    for (uint8_t pad = SF_CTRL_PAD1; pad <= SF_CTRL_PAD3; ++pad) {
        bflb_sf_ctrl_set_io_delay(pad, 0U, di_steps, 0U);
        bflb_sf_ctrl_set_cs_clk_delay(pad, 0U, clk_steps);
    }
}

/* The WLAN PLL's fractional divider set to sdmin, the core meanwhile on the RC oscillator and then on the
 * PLL's 240 MHz output (at the highest step its 320 MHz output would run at 356 MHz). Bouffalo:
 * clk_pll_set(); here the core leaves the PLL before its divider changes. */
static void RAM_CODE("pll") set_pll(uint32_t sdmin)
{
    GLB_Set_MCU_System_CLK(GLB_MCU_SYS_CLK_RC32M);
    GLB_Set_MCU_System_CLK_Div(0U, 0U);
    uint32_t value = BL_RD_REG(GLB_BASE, GLB_WIFI_PLL_CFG6);
    value = BL_SET_REG_BITS_VAL(value, GLB_WIFIPLL_SDMIN, sdmin);
    BL_WR_REG(GLB_BASE, GLB_WIFI_PLL_CFG6, value);
    /* The sigma-delta modulator and the feedback divider through a reset (pulse > 1 us), then 40 us for
       the PLL to lock. */
    value = BL_RD_REG(GLB_BASE, GLB_WIFI_PLL_CFG0);
    value = BL_SET_REG_BITS_VAL(value, GLB_WIFIPLL_SDM_RSTB, 0U);
    value = BL_SET_REG_BITS_VAL(value, GLB_WIFIPLL_FBDV_RSTB, 0U);
    BL_WR_REG(GLB_BASE, GLB_WIFI_PLL_CFG0, value);
    arch_delay_us(2U);
    value = BL_SET_REG_BITS_VAL(value, GLB_WIFIPLL_SDM_RSTB, 1U);
    BL_WR_REG(GLB_BASE, GLB_WIFI_PLL_CFG0, value);
    arch_delay_us(2U);
    value = BL_SET_REG_BITS_VAL(value, GLB_WIFIPLL_FBDV_RSTB, 1U);
    BL_WR_REG(GLB_BASE, GLB_WIFI_PLL_CFG0, value);
    arch_delay_us(40U);
    GLB_Set_MCU_System_CLK(GLB_MCU_SYS_CLK_TOP_WIFIPLL_240M);
    GLB_Set_MCU_System_CLK_Div(0U, 3U);
}

/* 1 if the boot header (flash offset 0) reads right with four lines: its CRC-32 over the first 252 bytes
 * matches the one at offset 252 (tools/fw_image.py). */
static int RAM_CODE("header_ok") header_reads_right(spi_flash_cfg_type* cfg)
{
    uint8_t header[256] __attribute__((aligned(4)));
    if (bflb_sflash_read(cfg, SF_CTRL_QIO_MODE, 0U, 0U, header, sizeof(header)) != 0) {
        return 0;
    }
    const uint32_t crc = bflb_soft_crc32(header, 252U);
    const uint32_t stored = (uint32_t)header[252] | ((uint32_t)header[253] << 8) | ((uint32_t)header[254] << 16) | ((uint32_t)header[255] << 24);
    return crc == stored;
}

/* Bouffalo: board_get_flash_delay(). The period of the first step that fails after one that read right;
 * 0 if none does. The PLL's divider afterwards as before. */
static uint8_t RAM_CODE("measure") measure(spi_flash_cfg_type* cfg)
{
    const uint32_t sdmin = BL_GET_REG_BITS_VAL(BL_RD_REG(GLB_BASE, GLB_WIFI_PLL_CFG6), GLB_WIFIPLL_SDMIN);
    int read_right = 0;
    uint8_t period = 0U;
    for (uint32_t i = 0; i < FLASH_STEPS; ++i) {
        GLB_Set_SF_CLK(1U, g_flash_steps[i].clock, g_flash_steps[i].divider);
        set_pll(g_flash_steps[i].sdmin);
        if (header_reads_right(cfg)) {
            read_right = 1;
        } else if (read_right) {
            period = g_flash_steps[i].period;
            break;
        }
    }
    set_pll(sdmin);
    return period;
}

/* Bouffalo: board_set_flash_80m(), with the interrupts already off. */
static void RAM_CODE("80m") set_80m(spi_flash_cfg_type* cfg)
{
    /* What the measurement changes, to be restored if the flash stays at 40 MHz. */
    const uint32_t sf_ctrl_0 = getreg32(BFLB_SF_CTRL_BASE + SF_CTRL_0_OFFSET);
    const uint32_t sf_ctrl_1 = getreg32(BFLB_SF_CTRL_BASE + SF_CTRL_1_OFFSET);
    const uint32_t sf_clock = BL_RD_REG(GLB_BASE, GLB_SF_CFG0);

    uint8_t aes = 0U;
    uint32_t offset = 0U;
    bflb_xip_sflash_opt_enter(&aes);
    bflb_xip_sflash_state_save(cfg, &offset, 0U, 0U); /* out of the cache's continuous read, commands from the CPU */
    set_timing(0U, 1U);
    bflb_sflash_reset_continue_read(cfg);
    set_pad_delays(0U, 0U);

    g_measured = measure(cfg);
    g_final = g_measured;
    g_added = 0U;
    g_sampling = 0;
    if (g_measured >= 120U && g_measured <= 155U) {
        g_sampling = 3; /* data late enough for 1.5 clocks at 80 MHz */
    } else if (g_measured >= 50U && g_measured <= 70U) {
        g_sampling = 2; /* early enough for 1 clock */
    } else if (g_measured > 70U && g_measured < 120U) {
        /* Between the two: delay the data until a measurement says 1.5 clocks (125 or more; 110 at the
           last step) and keep the delay of that measurement. */
        for (uint8_t added = 1U; added <= 6U; ++added) {
            set_pad_delays(added <= 3U ? added : 3U, added <= 3U ? 0U : (uint8_t)(added - 3U));
            g_final = measure(cfg);
            if (g_final >= 125U || (g_final >= 110U && added == 6U)) {
                g_added = added;
                g_sampling = 3;
                break;
            }
        }
        if (g_sampling == 0) {
            g_final = g_measured;
        }
    }

    if (g_sampling != 0) {
        set_timing(1U, g_sampling == 3 ? 1U : 0U);
        GLB_Set_SF_CLK(1U, GLB_SFLASH_CLK_MUXPLL_80M, 0U);
        cfg->clk_delay = g_sf_ctrl.clk_delay;
        cfg->clk_invert = (uint8_t)(g_sf_ctrl.clk_invert | (g_sf_ctrl.rx_clk_invert << 1));
    } else {
        set_pad_delays(0U, 0U);
        putreg32(sf_ctrl_0, BFLB_SF_CTRL_BASE + SF_CTRL_0_OFFSET);
        putreg32(sf_ctrl_1, BFLB_SF_CTRL_BASE + SF_CTRL_1_OFFSET);
        BL_WR_REG(GLB_BASE, GLB_SF_CFG0, sf_clock);
    }
    bflb_sf_ctrl_set_owner(SF_CTRL_OWNER_SAHB);
    bflb_xip_sflash_state_restore(cfg, offset, 0U, 0U); /* the cache reads again, in the mode of cfg */
    bflb_xip_sflash_opt_exit(aes);
}

int board_flash_init(void)
{
    const int result = bflb_flash_init();
    if (result != 0) {
        return result;
    }
    spi_flash_cfg_type* cfg = NULL;
    uint32_t length = 0U;
    bflb_flash_get_cfg((uint8_t**)&cfg, &length);
    set_80m(cfg);
    return 0;
}

void board_flash_info(board_flash_info_t* info)
{
    spi_flash_cfg_type* cfg = NULL;
    uint32_t length = 0U;
    bflb_flash_get_cfg((uint8_t**)&cfg, &length);
    info->io_mode = (uint8_t)(cfg->io_mode & 0x0FU);
    info->clock_hz = Clock_Peripheral_Clock_Get(BL_PERIPHERAL_CLOCK_FLASH);
    info->measured = g_measured;
    info->final = g_final;
    info->added = g_added;
    info->sampling = (uint8_t)g_sampling;
}

/* --- platform/bl616 ------------------------------------------------------------------------------- */
static void invalidate(uint32_t offset, uint32_t size)
{
    const uint32_t image_offset = bflb_flash_get_image_offset();
    if (offset + size <= image_offset) {
        return; /* in front of the window: never cached */
    }
    const uint32_t first = offset < image_offset ? image_offset : offset;
    bflb_l1c_dcache_invalidate_range((void*)(uintptr_t)(XIP_BASE + first - image_offset), offset + size - first);
}

uint32_t bl616_port_flash_image_offset(void)
{
    return bflb_flash_get_image_offset();
}

uint32_t bl616_port_flash_bytes(void)
{
    return bflb_flash_get_size();
}

int bl616_port_flash_erase(uint32_t offset, uint32_t size)
{
    const int result = bflb_flash_erase(offset, size);
    invalidate(offset, size);
    return result;
}

int bl616_port_flash_program(uint32_t offset, const uint8_t* data, uint32_t size)
{
    const int result = bflb_flash_write(offset, (uint8_t*)data, size);
    invalidate(offset, size);
    return result;
}
