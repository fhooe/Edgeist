/* Sipeed M0S Dock (Bouffalo Lab BL616): the boot header, which the boot ROM reads from the first
 * 256 bytes of the flash. Written by hand after the BL616 reference manual ("Boot") and the layout
 * of Bouffalo SDK 2.3.39 (bsp/board/bl616dk/fw_header.c, fw_header.h) and bflb-mcu-tool 1.10.0
 * (libs/bl616/bootheader_cfg_keys.py).
 *
 * It tells the ROM how to drive the flash (the commands of the M0S module's GD25LQ32-class SPI NOR
 * flash, which the ROM also probes by JEDEC ID), which clocks to set before it jumps to the firmware
 * (40 MHz crystal, the WLAN PLL, the core at 320 MHz from it, the flash from the crystal) and where the
 * firmware lies (flash offset 0x1000, mapped at 0xA0000000). The fields the build cannot know are
 * filled by tools/fw_image.py after the link: the CRC-32 of the flash and clock configuration, the
 * image length, the SHA-256 of the image and the CRC-32 of the header. The ROM checks the hash
 * (hash_ignore = 0): a firmware whose flashing was cut off does not start. */
#include <stdint.h>

struct __attribute__((packed, aligned(4))) boot_flash_cfg {
    uint32_t magic; /* "FCFG" */
    uint8_t io_mode; /* [3:0] interface mode (1: dual output), [4] unwrap */
    uint8_t cont_read_support;
    uint8_t clk_delay;
    uint8_t clk_invert;
    uint8_t reset_en_cmd;
    uint8_t reset_cmd;
    uint8_t reset_cread_cmd;
    uint8_t reset_cread_cmd_size;
    uint8_t jedec_id_cmd;
    uint8_t jedec_id_cmd_dummy_clocks;
    uint8_t enter_32bit_addr_cmd;
    uint8_t exit_32bit_addr_cmd;
    uint8_t sector_size_kib;
    uint8_t manufacturer_id;
    uint16_t page_size;
    uint8_t chip_erase_cmd;
    uint8_t sector_erase_cmd;
    uint8_t block32k_erase_cmd;
    uint8_t block64k_erase_cmd;
    uint8_t write_enable_cmd;
    uint8_t page_program_cmd;
    uint8_t qpage_program_cmd;
    uint8_t qpp_addr_mode;
    uint8_t fast_read_cmd;
    uint8_t fast_read_dummy_clocks;
    uint8_t qpi_fast_read_cmd;
    uint8_t qpi_fast_read_dummy_clocks;
    uint8_t fast_read_do_cmd;
    uint8_t fast_read_do_dummy_clocks;
    uint8_t fast_read_dio_cmd;
    uint8_t fast_read_dio_dummy_clocks;
    uint8_t fast_read_qo_cmd;
    uint8_t fast_read_qo_dummy_clocks;
    uint8_t fast_read_qio_cmd;
    uint8_t fast_read_qio_dummy_clocks;
    uint8_t qpi_fast_read_qio_cmd;
    uint8_t qpi_fast_read_qio_dummy_clocks;
    uint8_t qpi_page_program_cmd;
    uint8_t write_vreg_enable_cmd;
    uint8_t wr_enable_index;
    uint8_t qe_index;
    uint8_t busy_index;
    uint8_t wr_enable_bit;
    uint8_t qe_bit;
    uint8_t busy_bit;
    uint8_t wr_enable_write_reg_len;
    uint8_t wr_enable_read_reg_len;
    uint8_t qe_write_reg_len;
    uint8_t qe_read_reg_len;
    uint8_t release_power_down_cmd;
    uint8_t busy_read_reg_len;
    uint8_t read_reg_cmd[4];
    uint8_t write_reg_cmd[4];
    uint8_t enter_qpi_cmd;
    uint8_t exit_qpi_cmd;
    uint8_t cont_read_mode;
    uint8_t cont_read_exit;
    uint8_t burst_wrap_cmd;
    uint8_t burst_wrap_cmd_dummy_clocks;
    uint8_t burst_wrap_data_mode;
    uint8_t burst_wrap_data;
    uint8_t de_burst_wrap_cmd;
    uint8_t de_burst_wrap_cmd_dummy_clocks;
    uint8_t de_burst_wrap_data_mode;
    uint8_t de_burst_wrap_data;
    uint16_t time_sector_erase_ms;
    uint16_t time_32k_erase_ms;
    uint16_t time_64k_erase_ms;
    uint16_t time_page_program_us;
    uint16_t time_chip_erase_ms;
    uint8_t power_down_delay;
    uint8_t qe_data;
    uint32_t crc32; /* over the 84 bytes after the magic */
};

struct __attribute__((packed, aligned(4))) boot_clk_cfg {
    uint32_t magic; /* "PCFG" */
    uint8_t xtal_type; /* 4: 40 MHz, 7: measured by the ROM */
    uint8_t mcu_clk; /* 5: WLAN PLL 320 MHz */
    uint8_t mcu_clk_div;
    uint8_t mcu_bclk_div;
    uint8_t mcu_pbclk_div;
    uint8_t emi_clk;
    uint8_t emi_clk_div;
    uint8_t flash_clk_type; /* 1: the crystal */
    uint8_t flash_clk_div;
    uint8_t wifipll_pu;
    uint8_t aupll_pu;
    uint8_t reserved;
    uint32_t crc32; /* over the 12 bytes after the magic */
};

struct __attribute__((packed, aligned(4))) boot_basic_cfg {
    uint32_t flags; /* see BOOT_FLAGS below */
    uint32_t group_image_offset; /* flash offset of the firmware, mapped at 0xA0000000 */
    uint32_t aes_region_len;
    uint32_t image_length; /* tools/fw_image.py */
    uint32_t hash[8]; /* SHA-256 of the image, tools/fw_image.py */
};

struct __attribute__((packed, aligned(4))) boot_cpu_cfg {
    uint8_t config_enable;
    uint8_t halt_cpu;
    uint8_t cache_flags;
    uint8_t reserved;
    uint32_t image_address_offset;
    uint32_t boot_entry; /* the address the ROM jumps to: the start of the XIP window */
    uint32_t msp_value;
};

struct __attribute__((packed, aligned(4))) boot_header {
    uint32_t magic; /* "BFNP" */
    uint32_t revision;
    struct boot_flash_cfg flash_cfg;
    struct boot_clk_cfg clk_cfg;
    struct boot_basic_cfg basic_cfg;
    struct boot_cpu_cfg cpu_cfg;
    uint32_t boot2_partition_table[2];
    uint32_t flash_cfg_table_addr;
    uint32_t flash_cfg_table_len;
    uint32_t patch_on_read[6];
    uint32_t patch_on_jump[6];
    uint32_t reserved;
    uint32_t crc32; /* over the 252 bytes in front of it, tools/fw_image.py */
};

_Static_assert(sizeof(struct boot_flash_cfg) == 4 + 84 + 4, "flash configuration: 92 bytes");
_Static_assert(sizeof(struct boot_clk_cfg) == 4 + 12 + 4, "clock configuration: 20 bytes");
_Static_assert(sizeof(struct boot_header) == 256, "boot header: 256 bytes");

/* basic_cfg.flags, bit by bit (fw_header.h of the SDK): no signature, no encryption (bits 0-7);
 * no segments: one image (bit 8); no boot2 (9, 10); master CPU 0 (11-14); loaded by the ROM (15);
 * CRC and hash checked (16, 17 = 0); power on the memories (18); exchange memory selection 1 (19-21);
 * command splitter on (22) with wrap mode 1 (23-24) and wrap length 4096 (25-28: 9); both caches
 * invalidated before the jump (29, 30). */
#define BOOT_FLAGS ((1U << 8) | (1U << 18) | (1U << 19) | (1U << 22) | (1U << 23) | (9U << 25) | (1U << 29) | (1U << 30))

__attribute__((section(".fw_header"), used)) const struct boot_header g_boot_header = {
    .magic = 0x504E4642U, /* "BFNP" */
    .revision = 1U,
    .flash_cfg = {
        .magic = 0x47464346U, /* "FCFG" */
        .io_mode = 0x11U, /* dual output reads, unwrapped */
        .cont_read_support = 0x00U,
        .clk_delay = 0x01U,
        .clk_invert = 0x01U,
        .reset_en_cmd = 0x66U,
        .reset_cmd = 0x99U,
        .reset_cread_cmd = 0xFFU,
        .reset_cread_cmd_size = 0x03U,
        .jedec_id_cmd = 0x9FU,
        .jedec_id_cmd_dummy_clocks = 0x00U,
        .enter_32bit_addr_cmd = 0xB7U,
        .exit_32bit_addr_cmd = 0xE9U,
        .sector_size_kib = 4U,
        .manufacturer_id = 0x00U,
        .page_size = 256U,
        .chip_erase_cmd = 0xC7U,
        .sector_erase_cmd = 0x20U,
        .block32k_erase_cmd = 0x52U,
        .block64k_erase_cmd = 0xD8U,
        .write_enable_cmd = 0x06U,
        .page_program_cmd = 0x02U,
        .qpage_program_cmd = 0x32U,
        .qpp_addr_mode = 0x00U,
        .fast_read_cmd = 0x0BU,
        .fast_read_dummy_clocks = 0x01U,
        .qpi_fast_read_cmd = 0x0BU,
        .qpi_fast_read_dummy_clocks = 0x01U,
        .fast_read_do_cmd = 0x3BU,
        .fast_read_do_dummy_clocks = 0x01U,
        .fast_read_dio_cmd = 0xBBU,
        .fast_read_dio_dummy_clocks = 0x00U,
        .fast_read_qo_cmd = 0x6BU,
        .fast_read_qo_dummy_clocks = 0x01U,
        .fast_read_qio_cmd = 0xEBU,
        .fast_read_qio_dummy_clocks = 0x02U,
        .qpi_fast_read_qio_cmd = 0xEBU,
        .qpi_fast_read_qio_dummy_clocks = 0x02U,
        .qpi_page_program_cmd = 0x02U,
        .write_vreg_enable_cmd = 0x50U,
        .wr_enable_index = 0x00U,
        .qe_index = 0x01U,
        .busy_index = 0x00U,
        .wr_enable_bit = 0x01U,
        .qe_bit = 0x01U,
        .busy_bit = 0x00U,
        .wr_enable_write_reg_len = 0x02U,
        .wr_enable_read_reg_len = 0x01U,
        .qe_write_reg_len = 0x02U,
        .qe_read_reg_len = 0x01U,
        .release_power_down_cmd = 0xABU,
        .busy_read_reg_len = 0x01U,
        .read_reg_cmd = { 0x05U, 0x35U, 0x00U, 0x00U },
        .write_reg_cmd = { 0x01U, 0x01U, 0x00U, 0x00U },
        .enter_qpi_cmd = 0x38U,
        .exit_qpi_cmd = 0xFFU,
        .cont_read_mode = 0x20U,
        .cont_read_exit = 0xF0U,
        .burst_wrap_cmd = 0x77U,
        .burst_wrap_cmd_dummy_clocks = 0x03U,
        .burst_wrap_data_mode = 0x02U,
        .burst_wrap_data = 0x40U,
        .de_burst_wrap_cmd = 0x77U,
        .de_burst_wrap_cmd_dummy_clocks = 0x03U,
        .de_burst_wrap_data_mode = 0x02U,
        .de_burst_wrap_data = 0xF0U,
        .time_sector_erase_ms = 300U,
        .time_32k_erase_ms = 1200U,
        .time_64k_erase_ms = 1200U,
        .time_page_program_us = 50U,
        .time_chip_erase_ms = 30000U,
        .power_down_delay = 20U,
        .qe_data = 0U,
        .crc32 = 0xDEADBEEFU,
    },
    .clk_cfg = {
        .magic = 0x47464350U, /* "PCFG" */
        .xtal_type = 7U, /* the ROM measures the crystal (40 MHz on the M0S module; board_init() prints it) */
        .mcu_clk = 5U, /* the core from the WLAN PLL at 320 MHz */
        .mcu_clk_div = 0U,
        .mcu_bclk_div = 0U,
        .mcu_pbclk_div = 3U, /* peripheral bus 80 MHz */
        .emi_clk = 2U,
        .emi_clk_div = 1U,
        .flash_clk_type = 1U, /* flash from the crystal, 40 MHz */
        .flash_clk_div = 0U,
        .wifipll_pu = 1U,
        .aupll_pu = 0U,
        .reserved = 0U,
        .crc32 = 0xDEADBEEFU,
    },
    .basic_cfg = {
        .flags = BOOT_FLAGS,
        .group_image_offset = 0x00001000U,
        .aes_region_len = 0U,
        .image_length = 0U,
        .hash = { 0xDEADBEEFU },
    },
    .cpu_cfg = {
        .config_enable = 1U,
        .halt_cpu = 0U,
        .cache_flags = 0U,
        .reserved = 0U,
        .image_address_offset = 0U,
        .boot_entry = 0xA0000000U,
        .msp_value = 0U,
    },
    .boot2_partition_table = { 0U, 0U },
    .flash_cfg_table_addr = 0U,
    .flash_cfg_table_len = 0U,
    .patch_on_read = { 0x20000548U, 0x01000000U, 0U, 0U, 0U, 0U },
    .patch_on_jump = { 0U },
    .reserved = 0U,
    .crc32 = 0xDEADBEEFU,
};
