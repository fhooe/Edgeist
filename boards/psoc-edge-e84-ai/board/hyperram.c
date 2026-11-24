/* PSOC Edge E84 AI Kit: the HyperRAM, 16 MiB for the Cortex-M55. Hardware abstraction, no Edgeist
 * code. Written by hand on the PDL's SMIF driver (a memory slot in memory mode), without the QSPI
 * Configurator.
 *
 * The memory: the kit's 128-Mbit Octal xSPI HYPERRAM, self-refreshing DRAM at 1.8 V, on SMIF1,
 * slave select 2 (the kit's BSP, design.modus: "CYBSP_SMIF_CORE_1_PSRAM", "OSPI_RAM"). Its pins:
 * chip select P0.1 (SMIF1's select 2), DQ0 to DQ7 P4.0 to P4.7, which are pads of SMIF1 itself
 * (its port 0), the clock and RWDS on SMIF1's own clock and RWDS pads (Cy_SMIF_MemInit() sets those
 * up). RESET# (P0.0) is not driven: the memory's pull-up holds it high.
 *
 * Transfers: 8D-8D-8D, everything on both edges of the clock on 8 lines: the command and its
 * repetition, 4 address bytes, 15 clock cycles of latency, then the data. Read EEh, write DEh; during
 * a write the SMIF drives RWDS as the data mask. These are the values Infineon's QSPI Configurator
 * gives the S70KS1283 (Octal xSPI HYPERRAM, 128 Mbit) on the PSOC Edge E84 Evaluation Kit, where it
 * sits on the same SMIF and slave select. The memory keeps the configuration it starts with: its
 * fixed latency is what the 15 cycles are for. Two things the board showed besides (2026-11-23):
 * - the memory ignores writes until it gets a Write Enable (06h 06h, from the same configuration);
 *   one at start is enough, it stays enabled;
 * - the data it sends back must be sampled with its strobe, RWDS (the SMIF's capture mode for
 *   HyperBus, xSPI and octal DDR memories): sampled with the SMIF's own clock (the configurator's
 *   "normal SPI" capture) the bytes of a clock cycle come out of order, at every delay setting.
 *
 * Clock: SMIF1 runs from CLK_HF4, 400 MHz (starter/clocks.c); the clock to the memory is half of
 * it, 200 MHz, or a quarter if the memory does not pass its test at 200 MHz. RWDS reaches the
 * sampling stage through the SMIF's delay line (16 settings): at start all of them read a test
 * pattern, and the middle of the window that reads it correctly is kept (on the kit every setting
 * works).
 *
 * Memory-mapped (XIP): the SMIF turns every read or write of the Cortex-M55 in its window,
 * 0x64000000 to 0x64FFFFFF, into one such transfer, a cache line (32 bytes) at a time; transfers are
 * not merged, so chip select goes high between them and the memory can refresh itself. (Merged, with
 * chip select low for at most 1 us, the test failed at 200 MHz exactly at 0x64800000, where the
 * second of the memory's two 8-MiB dies begins: a burst cannot run on from one die into the other;
 * at 100 MHz it passed, but slower than unmerged at 200 MHz.) The Cortex-M55 caches the window like
 * the SoCMEM (write-back: the default memory map of the core).
 *
 * board_init() calls board_hyperram_init(): SMIF1 and the memory set up, the read delay chosen, the
 * whole memory tested (every word written with its own address and read back, then the same with
 * the inverse), the throughput measured on the way. Only if all of that passes does the heap go on
 * in the HyperRAM (startup/syscalls.c). The starter has given SMIF1, its pads and the memory's
 * window to the non-secure side before (starter/protection.c).
 */
#include "hyperram.h"

#include <stdbool.h>
#include <stdio.h>

#include "board_hal.h"
#include "board_layout.h"
#include "cy_smif.h"
#include "cy_smif_memslot.h"

#define RAM SMIF1_CORE
#define RAM_SELECT CY_SMIF_SLAVE_SELECT_2
#define RAM_CLOCK_ROOT 4U /* CLK_HF4 */
#define RAM_LATENCY_CYCLES 15U
#define RAM_DESELECT_DELAY 7U /* chip select high for at least 8 memory clock cycles between transfers */
#define SMIF_TIMEOUT_US 1000UL
#define READ_DELAYS 16U /* settings of the SMIF's delay line */
#define CALIBRATION_WORDS 1024U /* 4 KiB at the start of the memory: whole cache lines */
#define RAM_WORDS (BOARD_HYPERRAM_BYTES / sizeof(uint32_t))

extern uint8_t __hyperram_heap_start__[];
extern uint8_t __hyperram_heap_end__[];

/* --- The memory slot --------------------------------------------------------------------------- */
/* Read: EEh EEh, the address, 15 cycles of latency, the data; all on 8 lines, both edges. */
static cy_stc_smif_mem_cmd_t g_read = {
    .command = 0xEEU,
    .commandH = 0xEEU,
    .cmdWidth = CY_SMIF_WIDTH_OCTAL,
    .cmdRate = CY_SMIF_DDR,
    .cmdPresence = CY_SMIF_PRESENT_2BYTE,
    .addrWidth = CY_SMIF_WIDTH_OCTAL,
    .addrRate = CY_SMIF_DDR,
    .mode = CY_SMIF_NO_COMMAND_OR_MODE,
    .modeH = 0U,
    .modeWidth = CY_SMIF_WIDTH_NA,
    .modeRate = CY_SMIF_SDR,
    .modePresence = CY_SMIF_NOT_PRESENT,
    .dummyCycles = RAM_LATENCY_CYCLES,
    .dummyCyclesPresence = CY_SMIF_PRESENT_1BYTE,
    .dataWidth = CY_SMIF_WIDTH_OCTAL,
    .dataRate = CY_SMIF_DDR,
};

/* Write: DEh DEh, otherwise the same; the latency with RWDS (the PDL sets RWDS_EN for it). */
static cy_stc_smif_mem_cmd_t g_write = {
    .command = 0xDEU,
    .commandH = 0xDEU,
    .cmdWidth = CY_SMIF_WIDTH_OCTAL,
    .cmdRate = CY_SMIF_DDR,
    .cmdPresence = CY_SMIF_PRESENT_2BYTE,
    .addrWidth = CY_SMIF_WIDTH_OCTAL,
    .addrRate = CY_SMIF_DDR,
    .mode = CY_SMIF_NO_COMMAND_OR_MODE,
    .modeH = 0U,
    .modeWidth = CY_SMIF_WIDTH_NA,
    .modeRate = CY_SMIF_SDR,
    .modePresence = CY_SMIF_NOT_PRESENT,
    .dummyCycles = RAM_LATENCY_CYCLES,
    .dummyCyclesPresence = CY_SMIF_PRESENT_1BYTE,
    .dataWidth = CY_SMIF_WIDTH_OCTAL,
    .dataRate = CY_SMIF_DDR,
};

/* Only what the memory mode uses (Cy_SMIF_MemInit()): address bytes, size, read and write. */
static cy_stc_smif_mem_device_cfg_t g_device = {
    .numOfAddrBytes = 4U,
    .memSize = BOARD_HYPERRAM_BYTES,
    .readCmd = &g_read,
    .programCmd = &g_write,
};

static cy_stc_smif_mem_config_t g_memory = {
    .slaveSelect = RAM_SELECT,
    .flags = CY_SMIF_FLAG_SMIF_REV_3 | CY_SMIF_FLAG_MEMORY_MAPPED | CY_SMIF_FLAG_WR_EN, /* no merging (see above) */
    .dataSelect = CY_SMIF_DATA_SEL0,
    .baseAddress = BOARD_HYPERRAM_BASE,
    .memMappedSize = BOARD_HYPERRAM_BYTES,
    .dualQuadSlots = 0U,
    .deviceCfg = &g_device,
    .mergeTimeout = CY_SMIF_MERGE_TIMEOUT_1_CYCLE,
    .hbdeviceCfg = NULL,
};

static cy_stc_smif_mem_config_t* g_memories[] = { &g_memory };

static const cy_stc_smif_block_config_t g_block = {
    .memCount = 1U,
    .memConfig = g_memories,
    .majorVersion = CY_SMIF_DRV_VERSION_MAJOR,
    .minorVersion = CY_SMIF_DRV_VERSION_MINOR,
};

static cy_stc_smif_context_t g_context;

/* --- SMIF1 ---------------------------------------------------------------------------------------- */
static void pins_init(void)
{
    /* Chip select: P0.1, SMIF1's select 2. */
    static const cy_stc_gpio_pin_config_t k_select = {
        .outVal = 1UL,
        .driveMode = CY_GPIO_DM_STRONG_IN_OFF,
        .hsiom = P0_1_SMIF1_SMIF0_SPIHB_SELECT2,
        .intEdge = CY_GPIO_INTR_DISABLE,
        .vtrip = CY_GPIO_VTRIP_CMOS,
        .slewRate = CY_GPIO_SLEW_FAST,
        .driveSel = CY_GPIO_DRIVE_1_2,
        .nonSec = 1UL,
    };
    (void)Cy_GPIO_Pin_Init(GPIO_PRT0, 1U, &k_select);
    /* DQ0 to DQ7: P4.0 to P4.7, port 0 of SMIF1's own pads, given to the SMIF (ACT_15). */
    static const cy_stc_gpio_pin_config_t k_data = {
        .outVal = 1UL,
        .driveMode = CY_GPIO_DM_STRONG,
        .hsiom = HSIOM_SEL_ACT_15,
        .intEdge = CY_GPIO_INTR_DISABLE,
        .vtrip = CY_GPIO_VTRIP_CMOS,
        .slewRate = CY_GPIO_SLEW_FAST,
        .driveSel = CY_GPIO_DRIVE_1_2,
        .nonSec = 1UL,
    };
    for (uint32_t pin = 0U; pin < 8U; ++pin) {
        (void)Cy_GPIO_Pin_Init((GPIO_PRT_Type*)SMIF1_CORE_SMIF_GPIO_SMIF_PRT0, pin, &k_data);
    }
}

/* SMIF1 with the memory clock CLK_HF4 / (2 << divider), the memory in its window. 0 on success. */
static int smif_start(cy_en_smif_dll_divider_t divider, uint32_t source_hz)
{
    const cy_stc_smif_config_t config = {
        .mode = (uint32_t)CY_SMIF_NORMAL,
        .deselectDelay = RAM_DESELECT_DELAY,
        .blockEvent = (uint32_t)CY_SMIF_BUS_ERROR,
        .inputFrequencyMHz = source_hz / 1000000UL,
        .enable_internal_dll = false, /* the delay lines in open loop */
        .dll_divider_value = divider,
        .mdl_tap = CY_SMIF_MDL_8_TAP_DELAY,
        .device0_sdl_tap = CY_SMIF_SDL_8_TAP_DELAY,
        .device1_sdl_tap = CY_SMIF_SDL_8_TAP_DELAY,
        .device2_sdl_tap = CY_SMIF_SDL_8_TAP_DELAY,
        .device3_sdl_tap = CY_SMIF_SDL_8_TAP_DELAY,
        .rx_capture_mode = CY_SMIF_SEL_XSPI_HYPERBUS_WITH_DQS, /* read data sampled with RWDS */
        .tx_sdr_extra = CY_SMIF_TX_TWO_PERIOD_AHEAD,
    };
    SCB_CleanInvalidateDCache(); /* nothing of an earlier try left in the cache */
    Cy_SMIF_SetMode(RAM, CY_SMIF_NORMAL);
    Cy_SMIF_Disable(RAM);
    if (Cy_SMIF_Init(RAM, &config, SMIF_TIMEOUT_US, &g_context) != CY_SMIF_SUCCESS) {
        return -1;
    }
    Cy_SMIF_SetDataSelect(RAM, RAM_SELECT, CY_SMIF_DATA_SEL0);
    Cy_SMIF_Enable(RAM, &g_context);
    if (Cy_SMIF_MemInit(RAM, &g_block, &g_context) != CY_SMIF_SUCCESS) {
        return -1;
    }
    /* Write Enable, 06h 06h (command only): the memory takes writes from now on. */
    if (Cy_SMIF_TransmitCommand_Ext(RAM, 0x0606U, true, CY_SMIF_WIDTH_OCTAL, CY_SMIF_DDR, NULL, 0UL, CY_SMIF_WIDTH_OCTAL, CY_SMIF_DDR,
            RAM_SELECT, CY_SMIF_TX_LAST_BYTE, &g_context)
        != CY_SMIF_SUCCESS) {
        return -1;
    }
    while (Cy_SMIF_BusyCheck(RAM)) {
    }
    Cy_SMIF_SetMode(RAM, CY_SMIF_MEMORY);
    return 0;
}

static void set_read_delay(uint32_t delay)
{
    while (Cy_SMIF_BusyCheck(RAM)) {
    }
    (void)Cy_SMIF_MemSetSDLTap(RAM, &g_memory, (uint8_t)delay, (uint8_t)delay);
}

/* --- Read delay ----------------------------------------------------------------------------------- */
/* A test pattern in which every bit of every word changes often. */
static uint32_t pattern(uint32_t index)
{
    uint32_t x = index * 0x9E3779B9UL + 0x6A09E667UL;
    x ^= x >> 16U;
    x *= 0x85EBCA6BUL;
    x ^= x >> 13U;
    return (index & 1U) != 0U ? ~x : x;
}

/* Every setting of the delay line reads the pattern at the start of the memory back (the writes do
   not depend on it); *passing gets one bit per setting that reads it correctly. The middle of the
   longest run of such settings, or -1 if there is none. */
static int choose_read_delay(uint32_t* passing)
{
    volatile uint32_t* const words = (volatile uint32_t*)BOARD_HYPERRAM_BASE;
    for (uint32_t i = 0U; i < CALIBRATION_WORDS; ++i) {
        words[i] = pattern(i); /* whole cache lines: what a line fill reads first does not matter */
    }
    SCB_CleanDCache_by_Addr((volatile void*)words, (int32_t)(CALIBRATION_WORDS * sizeof(uint32_t)));
    *passing = 0U;
    for (uint32_t delay = 0U; delay < READ_DELAYS; ++delay) {
        set_read_delay(delay);
        SCB_InvalidateDCache_by_Addr((volatile void*)words, (int32_t)(CALIBRATION_WORDS * sizeof(uint32_t)));
        bool correct = true;
        for (uint32_t i = 0U; correct && i < CALIBRATION_WORDS; ++i) {
            correct = words[i] == pattern(i);
        }
        if (correct) {
            *passing |= 1UL << delay;
        }
    }
    int best = -1;
    uint32_t best_length = 0U;
    for (uint32_t first = 0U; first < READ_DELAYS;) {
        uint32_t length = 0U;
        while (first + length < READ_DELAYS && (*passing & (1UL << (first + length))) != 0U) {
            ++length;
        }
        if (length > best_length) {
            best_length = length;
            best = (int)(first + (length - 1U) / 2U);
        }
        first += length > 0U ? length : 1U;
    }
    return best;
}

/* --- Test ------------------------------------------------------------------------------------------ */
typedef struct {
    uint32_t errors;
    uint32_t first_address;
    uint32_t first_expected;
    uint32_t first_read;
    uint32_t wrong_bits; /* every bit that was wrong somewhere */
    uint32_t write_cycles;
    uint32_t read_cycles;
} test_t;

/* Every word gets its own address (exclusive-or `invert`): a memory that is too small or whose
   address lines are swapped or stuck shows as a wrong word as well as a wrong data line does. */
static void write_pass(uint32_t invert, test_t* test)
{
    volatile uint32_t* const end = (volatile uint32_t*)BOARD_HYPERRAM_BASE + RAM_WORDS;
    const uint32_t start = DWT->CYCCNT;
    for (volatile uint32_t* word = (volatile uint32_t*)BOARD_HYPERRAM_BASE; word < end; ++word) {
        *word = (uint32_t)(uintptr_t)word ^ invert;
    }
    SCB_CleanInvalidateDCache(); /* all of it in the memory, none of it left in the cache */
    test->write_cycles += DWT->CYCCNT - start;
}

static void read_pass(uint32_t invert, test_t* test)
{
    volatile const uint32_t* const end = (volatile const uint32_t*)BOARD_HYPERRAM_BASE + RAM_WORDS;
    const uint32_t start = DWT->CYCCNT;
    for (volatile const uint32_t* word = (volatile const uint32_t*)BOARD_HYPERRAM_BASE; word < end; ++word) {
        const uint32_t expected = (uint32_t)(uintptr_t)word ^ invert;
        const uint32_t read = *word;
        if (read != expected) {
            if (test->errors == 0U) {
                test->first_address = (uint32_t)(uintptr_t)word;
                test->first_expected = expected;
                test->first_read = read;
            }
            ++test->errors;
            test->wrong_bits |= read ^ expected;
        }
    }
    test->read_cycles += DWT->CYCCNT - start;
}

static void memory_test(test_t* test)
{
    *test = (test_t) { 0 };
    write_pass(0UL, test);
    read_pass(0UL, test);
    write_pass(0xFFFFFFFFUL, test);
    read_pass(0xFFFFFFFFUL, test);
}

/* Megabytes (10^6 bytes) per second for `bytes` in `cycles` of the Cortex-M55. */
static uint32_t megabytes_per_second(uint32_t bytes, uint32_t cycles)
{
    return cycles == 0U ? 0U : (uint32_t)((uint64_t)bytes * (SystemCoreClock / 1000000UL) / cycles);
}

/* --- Start ----------------------------------------------------------------------------------------- */
int board_hyperram_init(void)
{
    if (BOARD_HANDOFF->starter_version < BOARD_STARTER_VERSION_FEATURES) {
        printf("HyperRAM: not used: the starter on the board is older than the HyperRAM (flash the starter of this firmware)\r\n");
        return -1;
    }
    if ((BOARD_HANDOFF->features & BOARD_FEATURE_HYPERRAM) == 0U) {
        printf("HyperRAM: not used: the starter could not open it (its console says why)\r\n");
        return -1;
    }
    const uint32_t source_hz = Cy_SysClk_ClkHfIsEnabled(RAM_CLOCK_ROOT) ? Cy_SysClk_ClkHfGetFrequency(RAM_CLOCK_ROOT) : 0U;
    if (source_hz == 0U) {
        printf("HyperRAM: not used: CLK_HF4, the clock of SMIF1, is off\r\n");
        return -1;
    }
    Cy_SysClk_PeriGroupSlaveInit(CY_MMIO_SMIF01_PERI_NR, CY_MMIO_SMIF01_GROUP_NR, CY_MMIO_SMIF01_SLAVE_NR, CY_MMIO_SMIF01_CLK_HF_NR);
    pins_init();
    DCB->DEMCR |= DCB_DEMCR_TRCENA_Msk; /* the cycle counter, for the throughput */
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;

    static const struct {
        cy_en_smif_dll_divider_t divider;
        uint32_t by;
    } k_clocks[] = {
        { CY_SMIF_DLL_DIVIDE_BY_2, 2U },
        { CY_SMIF_DLL_DIVIDE_BY_4, 4U },
    };
    for (uint32_t i = 0U; i < sizeof(k_clocks) / sizeof(k_clocks[0]); ++i) {
        const unsigned long mhz = (unsigned long)(source_hz / k_clocks[i].by / 1000000UL);
        if (smif_start(k_clocks[i].divider, source_hz) != 0) {
            printf("HyperRAM: SMIF1 does not start\r\n");
            break;
        }
        uint32_t passing = 0U;
        const int delay = choose_read_delay(&passing);
        if (delay < 0) {
            printf("HyperRAM: at %lu MHz no read delay reads a test pattern back\r\n", mhz);
            continue;
        }
        set_read_delay((uint32_t)delay);
        test_t test;
        memory_test(&test);
        if (test.errors != 0U) {
            printf("HyperRAM: at %lu MHz (read delay %d, delays read correctly 0x%04lx) the test finds %lu wrong words, the first at "
                   "0x%08lx: 0x%08lx instead of 0x%08lx; wrong bits 0x%08lx\r\n",
                mhz, delay, (unsigned long)passing, (unsigned long)test.errors, (unsigned long)test.first_address,
                (unsigned long)test.first_read, (unsigned long)test.first_expected, (unsigned long)test.wrong_bits);
            continue;
        }
        const uint32_t heap_bytes = (uint32_t)(__hyperram_heap_end__ - __hyperram_heap_start__);
        printf("HyperRAM: %lu MiB on SMIF1, memory clock %lu MHz, read delay %d (delays that read correctly: 0x%04lx); "
               "test of every word passed in %lu ms: write %lu MB/s, read %lu MB/s; %lu KiB of heap there\r\n",
            (unsigned long)(BOARD_HYPERRAM_BYTES >> 20U), mhz, delay, (unsigned long)passing,
            (unsigned long)(((uint64_t)test.write_cycles + test.read_cycles) / (SystemCoreClock / 1000UL)),
            (unsigned long)megabytes_per_second(2U * BOARD_HYPERRAM_BYTES, test.write_cycles),
            (unsigned long)megabytes_per_second(2U * BOARD_HYPERRAM_BYTES, test.read_cycles), (unsigned long)(heap_bytes >> 10U));
        board_heap_extend(__hyperram_heap_start__, __hyperram_heap_end__);
        return 0;
    }
    SCB_CleanInvalidateDCache();
    Cy_SMIF_SetMode(RAM, CY_SMIF_NORMAL);
    Cy_SMIF_Disable(RAM);
    printf("HyperRAM: not used; the heap stays in the SoCMEM\r\n");
    return -1;
}
