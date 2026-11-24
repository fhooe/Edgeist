/* Sipeed M0S Dock (Bouffalo Lab BL616: T-Head E907 RISC-V core at 320 MHz, 480 KiB RAM, 4 MiB flash,
 * WLAN 6): the board interface of the firmware (edgeist_board.h). Written by hand with Bouffalo's
 * drivers (LHAL and the BL616 standard drivers, most of which run from the chip's ROM).
 *
 * Clocks: the boot ROM has already set the core to the WLAN PLL at 320 MHz (boot header,
 * startup/fw_header.c); board_init() sets them again explicitly, as Bouffalo's board code does, so
 * that the firmware does not depend on the ROM: the crystal (40 MHz) as reference and as XCLK, the
 * WLAN PLL (960 MHz VCO) powered, the core from its 320 MHz output, the bus at 320 MHz and the
 * peripheral bus at 80 MHz (the dividers of the header), the machine timer from XCLK divided by 40:
 * 1 MHz (the FreeRTOS tick and board_millis()), UART0 from XCLK, USB from the WLAN PLL. The flash goes
 * from the header's dual-output read at 40 MHz (the crystal) to quad I/O at 80 MHz (the PLL's 80 MHz
 * output) after a measurement of its read timing (board/board_flash.c), before the clocks are set.
 *
 * LEDs: two red LEDs, lit when low. LED0 (GPIO27) = BOARD_LED_OK; LED1 (GPIO28) = BOARD_LED_NETWORK,
 * on while there is no network; BOARD_LED_ERROR blinks LED1 at 4 Hz and turns LED0 off.
 *
 * Console: the board has no USB-UART chip. The firmware is a USB serial device of its own
 * (board/usb_console.c, CDC ACM on the USB-C connector); before it runs and for fault reports the text
 * goes to UART0 (GPIO21 TX, GPIO22 RX beside the USB connector, 115200 8N1). A fault report is also
 * kept in RAM across the restart and printed by the next board_init().
 *
 * Restarts: board_init() says after the banner why the chip started ("Reset: ..."), from the chip's
 * reset recorder and the note that board_reset() leaves for a restart of the firmware's own. */
#include <stdio.h>
#include <string.h>

#include "FreeRTOS.h"
#include "bflb_clock.h"
#include "bflb_flash.h"
#include "bflb_gpio.h"
#include "bflb_irq.h"
#include "bflb_mtimer.h"
#include "bflb_uart.h"
#include "bl616_clock.h"
#include "bl616_glb.h"
#include "bl616_hbn.h"
#include "bl616_mfg_media.h"
#include "board_hal.h"
#include "csi_core.h"
#include "edgeist_board.h"
#include "edgeist/platform/bl616/bl616_port.h"
#include "hardware/aon_reg.h"
#include "hardware/hbn_reg.h"
#include "hardware/pds_reg.h"
#include "timers.h"

static struct bflb_device_s* g_gpio;
static struct bflb_device_s* g_uart0;
static volatile int g_usb_console; /* 1 once the USB serial port runs: the console goes there */
static uint32_t g_core_clock_hz;

/* --- Clocks ------------------------------------------------------------------------------------------ */
/* Runs from RAM (.tcm_code): the core switches between clock sources while it runs. */
static void __attribute__((section(".tcm_code.board_clock_init"), noinline)) clock_init(void)
{
    /* The crystal's amplifier set for a crystal (not an external oscillator), changed while the core
       runs from the RC oscillator (Bouffalo: System_Post_Init(), system_setup_xtal_config()). */
    const uint8_t xclk = HBN_Get_MCU_XCLK_Sel();
    const uint8_t root = HBN_Get_MCU_Root_CLK_Sel();
    HBN_Set_MCU_XCLK_Sel(HBN_MCU_XCLK_RC32M);
    HBN_Set_MCU_Root_CLK_Sel(HBN_MCU_ROOT_CLK_XCLK);
    uint32_t xtal_cfg = BL_RD_REG(AON_BASE, AON_XTAL_CFG);
    xtal_cfg = BL_SET_REG_BITS_VAL(xtal_cfg, AON_XTAL_AMP_CTRL_AON, 2U);
    xtal_cfg = BL_SET_REG_BITS_VAL(xtal_cfg, AON_XTAL_EXT_SEL_AON, 0U);
    BL_WR_REG(AON_BASE, AON_XTAL_CFG, xtal_cfg);
    for (volatile int i = 0; i < 16; ++i) {
    }
    HBN_Set_MCU_XCLK_Sel(xclk);
    HBN_Set_MCU_Root_CLK_Sel(root);

    /* 40 MHz crystal, WLAN PLL on; the core at 320 MHz from it; XCLK from the crystal. */
    GLB_Power_On_XTAL_And_PLL_CLK(GLB_XTAL_40M, GLB_PLL_WIFIPLL);
    GLB_Set_MCU_System_CLK(GLB_MCU_SYS_CLK_TOP_WIFIPLL_320M);
    HBN_Set_MCU_XCLK_Sel(HBN_MCU_XCLK_XTAL);
    /* Machine timer: XCLK / 40 = 1 MHz. */
    CPU_Set_MTimer_CLK(ENABLE, BL_MTIMER_SOURCE_CLOCK_MCU_XCLK, 40U - 1U);
}

static void peripheral_clocks_init(void)
{
    PERIPHERAL_CLOCK_UART0_ENABLE();
    PERIPHERAL_CLOCK_USB_ENABLE();
    GLB_Set_UART_CLK(ENABLE, HBN_UART_CLK_XCLK, 0U); /* 40 MHz */
    GLB_Set_USB_CLK_From_WIFIPLL(1U);
}

/* --- LEDs ---------------------------------------------------------------------------------------------- */
static volatile int g_led_ok;
static volatile int g_led_network;
static volatile int g_led_error;
static StaticTimer_t g_led_timer_buffer;
static TimerHandle_t g_led_timer;

static void led_write(uint8_t pin, int on)
{
    if (on) {
        bflb_gpio_reset(g_gpio, pin); /* lit when low */
    } else {
        bflb_gpio_set(g_gpio, pin);
    }
}

static void led_update(TimerHandle_t timer)
{
    (void)timer;
    static uint32_t phase;
    ++phase;
    if (g_led_error) {
        led_write(BOARD_PIN_LED0, 0);
        led_write(BOARD_PIN_LED1, (phase & 1U) != 0U); /* 125 ms on, 125 ms off */
    } else {
        led_write(BOARD_PIN_LED0, g_led_ok);
        led_write(BOARD_PIN_LED1, g_led_network);
    }
}

void board_led(board_led_t led, int on)
{
    switch (led) {
    case BOARD_LED_OK:
        g_led_ok = on;
        break;
    case BOARD_LED_NETWORK:
        g_led_network = on;
        break;
    case BOARD_LED_ERROR:
        g_led_error = on;
        break;
    default:
        return;
    }
    if (g_led_timer == NULL) {
        led_update(NULL);
    }
}

/* --- Console ---------------------------------------------------------------------------------------- */
static void uart_write(const char* data, size_t size)
{
    if (g_uart0 == NULL) {
        return;
    }
    for (size_t i = 0; i < size; ++i) {
        (void)bflb_uart_putchar(g_uart0, (uint8_t)data[i]);
    }
}

void board_console_write(const char* data, size_t size)
{
    if (g_usb_console) {
        board_usb_console_write(data, size);
    } else {
        uart_write(data, size);
    }
}

/* --- Fault reports and restarts ---------------------------------------------------------------------- */
/* The report of the last fault, kept across the restart (.noinit is not cleared by start.S). The data
 * cache writes back (write-back with write-allocate, csi_dcache_enable()): what it has not written to
 * the RAM yet is lost in the reset. So the report goes to the RAM at once, and board_reset() writes the
 * whole cache back before it restarts the chip. (Without that the report never arrived.) */
#define FAULT_MAGIC 0x544C5546U /* "FULT" */
static struct {
    uint32_t magic;
    uint32_t length;
    char text[248];
} g_last_fault __attribute__((section(".noinit"), aligned(32)));

static void last_fault_write_back(void)
{
    csi_dcache_clean_range(&g_last_fault, (int32_t)sizeof(g_last_fault));
}

/* Why the firmware restarted the chip: a note in the RAM of the HBN domain, which keeps what it holds
 * through every reset but a power cycle and is not cached (Bouffalo keeps its own reset reason there
 * as well, bl_sys_rstinfo_set()). The last 16 bytes of its 4 KiB: the RF parameters of the WLAN driver
 * lie at 0x20010600 (WL_API_RMEM_ADDR), the low-power firmware of Bouffalo's SDK, which this firmware
 * does not use, below them. Uncached memory: aligned words only. */
#define RESET_NOTE ((volatile uint32_t*)(HBN_RAM_BASE + HBN_RAM_SIZE - 16U))
#define RESET_NOTE_MAGIC 0x54455352U /* "RSET" */

static void reset_note_write(board_restart_t why)
{
    RESET_NOTE[1] = (uint32_t)why;
    RESET_NOTE[2] = ~(uint32_t)why;
    RESET_NOTE[0] = RESET_NOTE_MAGIC;
}

/* The board_restart_t of the note (0: none, or not valid: a power cycle leaves random bits), cleared. */
static uint32_t reset_note_take(void)
{
    const uint32_t why = RESET_NOTE[1];
    const int valid = RESET_NOTE[0] == RESET_NOTE_MAGIC && RESET_NOTE[2] == ~why;
    RESET_NOTE[0] = 0U;
    return valid ? why : 0U;
}

/* The USB serial port cannot send without interrupts: the report goes to UART0 now and to the USB
 * console after the restart (board_init() prints it). */
void board_console_panic(const char* data, size_t size)
{
    __asm__ volatile("csrc mstatus, 8"); /* interrupts off: nothing else runs while the report is written */
    uart_write(data, size);
    const size_t keep = size < sizeof(g_last_fault.text) ? size : sizeof(g_last_fault.text);
    memcpy(g_last_fault.text, data, keep);
    g_last_fault.length = (uint32_t)keep;
    g_last_fault.magic = FAULT_MAGIC;
    last_fault_write_back();
}

void board_restart_after_fault(void)
{
    g_led_error = 1;
    /* About 2 s, counted on the machine timer (interrupts may be off). */
    const uint64_t until = bflb_mtimer_get_time_us() + 2000000U;
    while (bflb_mtimer_get_time_us() < until) {
        led_write(BOARD_PIN_LED1, ((bflb_mtimer_get_time_us() / 125000U) & 1U) != 0U);
    }
    board_reset(BOARD_RESTART_FAULT);
}

void board_reset(board_restart_t why)
{
    if (why == BOARD_RESTART_ROM_DOWNLOAD) {
        /* The boot ROM enters its download mode (USB and UART) when the flash holds no valid image:
           the boot header goes, the firmware stays. Flashing writes the header again. (The ROM's own
           switch for this, the user boot select in the HBN domain, survives every reset but a power
           cycle, and the ROM does not clear it: the chip would come back to the download mode after
           flashing, too.) The header lies in front of the XIP window: no code of the firmware is in it. */
        (void)bflb_flash_erase(0U, 4096U);
    }
    __asm__ volatile("csrc mstatus, 8");
    reset_note_write(why);
    HBN_Set_User_Boot_Config(0U);
    /* The software power-on reset does not reset the USB block: back to the device role of the
       hardware reset, so that the ROM can start its own USB device (Bouffalo: bl_sys_reset_por()). */
    uint32_t usb_ctl = BL_RD_REG(PDS_BASE, PDS_USB_CTL);
    usb_ctl = BL_SET_REG_BIT(usb_ctl, PDS_REG_USB_IDDIG);
    BL_WR_REG(PDS_BASE, PDS_USB_CTL, usb_ctl);
    GLB_AHB_MCU_Software_Reset(GLB_AHB_MCU_SW_WIFI);
    const uint64_t until = bflb_mtimer_get_time_us() + 10000U;
    while (bflb_mtimer_get_time_us() < until) {
    }
    /* The cache's lines that are not in the RAM yet would be lost in the reset (the fault report). */
    csi_dcache_clean();
    GLB_SW_POR_Reset();
    for (;;) {
    }
}

/* --- Why the chip started ---------------------------------------------------------------------------- */
/* The chip records the kind of a reset twice and keeps the bits until they are cleared: in the reset
 * recorder of the GLB (reset_sts0, GLB_Get_Reset_Reason()) and in the reset events of the HBN domain
 * (HBN_Get_Reset_Event()). board_init() reads and clears both at every start and takes the note of
 * board_reset(). Measured on the board: the software power-on reset of board_reset()
 * (GLB_SW_POR_Reset()) leaves no bit in either, so the note is the only witness of the firmware's own
 * restarts; the boot ROM restarts the chip after flashing with a system reset (recorder 0x30), the
 * watchdog sets 0x08 and the HBN event 0x01, a power cycle 0x7d and the events 0x1a (among them the
 * watchdog's and the brown-out's bits: power-on is checked first). */
#define RECORDER_POWER 0x01U /* ana_powb: the analog power-on reset */
#define RECORDER_PIN 0x02U /* ext_rst_n: the chip enable pin */
/* 0x04U pds_reset: the wake-up from the power-down sleep (not used by this firmware) */
#define RECORDER_WATCHDOG 0x08U /* wdt_rst_n */
#define RECORDER_SYSTEM 0x70U /* cpu_porst_n, sys_reset_n, cpu_sys_rstreq_n: a reset of the CPU and the system */
#define EVENT_WATCHDOG 0x01U
#define EVENT_POR 0x02U /* por_out: power-on */
/* 0x04U sw_rst: not set by GLB_SW_POR_Reset() */
#define EVENT_PIN 0x08U /* pwr_rst_n: the chip enable pin */
#define EVENT_BROWN_OUT 0x10U /* bor_out: the supply below the brown-out threshold */

static uint8_t g_reset_recorder;
static uint8_t g_reset_events;
static uint32_t g_reset_why; /* board_restart_t of the note, 0: none */

/* The HBN events are cleared on the rising edge of bit 13 of HBN_GLB, not by the bit being set
 * (measured: with the bit left set a watchdog's event was recorded, and setting the bit again did not
 * clear it). Bouffalo's HBN_Clr_Reset_Event() sets the bit and leaves it set, which makes the next
 * clearing do nothing: 0, then the function, then 0 again. */
static void reset_events_clear(void)
{
    BL_WR_REG(HBN_BASE, HBN_GLB, BL_RD_REG(HBN_BASE, HBN_GLB) & ~(1U << 13));
    HBN_Clr_Reset_Event();
    BL_WR_REG(HBN_BASE, HBN_GLB, BL_RD_REG(HBN_BASE, HBN_GLB) & ~(1U << 13));
}

static void reset_reason_read(void)
{
    GLB_RESET_RECORD_Type record;
    memset(&record, 0, sizeof(record));
    (void)GLB_Get_Reset_Reason(&record);
    memcpy(&g_reset_recorder, &record, sizeof(g_reset_recorder));
    g_reset_recorder &= 0x7FU;
    HBN_Get_Reset_Event(&g_reset_events);
    g_reset_why = reset_note_take();
    (void)GLB_Clr_Reset_Reason();
    reset_events_clear();
}

/* The line "Reset: ...": the note first (it is written just before the reset and taken at the start),
 * else what the bits say, and the bits themselves. */
static void print_reset(void)
{
    const char* cause;
    switch (g_reset_why) {
    case BOARD_RESTART_REQUEST:
        cause = "software (USB 2400 baud: tools/console.py --reset)";
        break;
    case BOARD_RESTART_ROM_DOWNLOAD:
        cause = "software (USB 1200 baud: flashed through the boot ROM, tools/flash.py)";
        break;
    case BOARD_RESTART_FAULT:
        cause = "software (after a fault, its report below)";
        break;
    default:
        if ((g_reset_events & EVENT_POR) != 0U || (g_reset_recorder & RECORDER_POWER) != 0U) {
            cause = "power-on";
        } else if ((g_reset_events & EVENT_BROWN_OUT) != 0U) {
            cause = "brown-out (the supply fell below 2.4 V)";
        } else if ((g_reset_events & EVENT_WATCHDOG) != 0U || (g_reset_recorder & RECORDER_WATCHDOG) != 0U) {
            cause = "watchdog";
        } else if ((g_reset_events & EVENT_PIN) != 0U || (g_reset_recorder & RECORDER_PIN) != 0U) {
            cause = "chip enable pin";
        } else if ((g_reset_recorder & RECORDER_SYSTEM) != 0U) {
            cause = "system reset (no note: the boot ROM after flashing, or another firmware)";
        } else {
            cause = "software (no note from this firmware: Bouffalo's code or another firmware)";
        }
        break;
    }
    printf("Reset: %s [reset recorder 0x%02x, HBN events 0x%02x]\r\n", cause, g_reset_recorder, g_reset_events);
}

/* The flash's read mode and clock, and what the measurement of its read timing found (periods in 0.2 ns:
 * five times their nanoseconds). */
static void print_flash(void)
{
    static const char* const modes[] = { "one data line", "dual output", "quad output", "dual I/O", "quad I/O" };
    board_flash_info_t info;
    board_flash_info(&info);
    printf("Flash: %s at %lu MHz", info.io_mode < 5U ? modes[info.io_mode] : "?", (unsigned long)((info.clock_hz + 500000U) / 1000000U));
    if (info.measured == 0U) {
        printf(" (read timing: no step failed after one that read right, 40 MHz kept)\r\n");
        return;
    }
    printf(" (read timing: first failure at a period of %u.%u ns", info.measured / 5U, (info.measured % 5U) * 2U);
    if (info.added != 0U) {
        printf(", %u.%u ns with %u delay steps", info.final / 5U, (info.final % 5U) * 2U, info.added);
    }
    if (info.sampling == 0U) {
        printf("; no sampling point fits, 40 MHz kept)\r\n");
    } else {
        printf("; data sampled %s clocks after the edge)\r\n", info.sampling == 3U ? "1.5" : "1");
    }
}

/* --- edgeist_board.h ----------------------------------------------------------------------------------- */
void board_init(void)
{
    /* No interrupt while the flash and the core change their clocks (the tick runs from the machine
       timer). The flash first, as in Bouffalo's board code: the driver finds it by its JEDEC ID (and
       the checkpoints use it), then its read timing is measured and its clock set to 80 MHz
       (board/board_flash.c); the measurement moves the WLAN PLL, and clock_init() sets the PLL and the
       core to their final clocks afterwards. Before all that: why the chip started. */
    reset_reason_read();
    uintptr_t irq = bflb_irq_save();
    const int flash = board_flash_init();
    clock_init();
    bflb_irq_restore(irq);
    g_core_clock_hz = Clock_System_Clock_Get(BL_SYSTEM_CLOCK_MCU_CLK);
    /* The boot select of the HBN domain back to "boot pin": a firmware that set it to the download
       mode (or a tool) leaves it so across every restart but a power cycle. */
    (void)HBN_Set_User_Boot_Config(0U);

    /* Brown-out: reset below 2.4 V (threshold 7), as Bouffalo's start-up code sets it. */
    HBN_BOD_CFG_Type bod = { 1U, 0U, 7U, 1U };
    (void)HBN_Set_BOD_Cfg(&bod);
    (void)HBN_Trim_RC32K();
    (void)HBN_Enable_RTC_Counter();
    peripheral_clocks_init();
#ifdef BOARD_WLAN
    /* The WLAN blocks: clocks on, out of reset, their interrupt to the MAC software (libmacsw), as
       Bouffalo's board code does in a WLAN build (bsp/board/bl616dk/board.c). The network layer starts
       the WLAN stack (boards/common/network/bouffalo). */
    GLB_PER_Clock_UnGate(GLB_AHB_CLOCK_IP_WIFI_PHY | GLB_AHB_CLOCK_IP_WIFI_MAC_PHY | GLB_AHB_CLOCK_IP_WIFI_PLATFORM);
    GLB_AHB_MCU_Software_Reset(GLB_AHB_MCU_SW_WIFI);
    extern void interrupt0_handler(void);
    bflb_irq_attach(WIFI_IRQn, (irq_callback)interrupt0_handler, NULL);
    bflb_irq_enable(WIFI_IRQn);
#endif

    g_gpio = bflb_device_get_by_name("gpio");
    for (uint8_t pin = BOARD_PIN_LED0; pin <= BOARD_PIN_LED1; ++pin) {
        bflb_gpio_set(g_gpio, pin);
        bflb_gpio_init(g_gpio, pin, GPIO_OUTPUT | GPIO_FLOAT | GPIO_SMT_EN | GPIO_DRV_1);
        led_write(pin, 0);
    }

    bflb_gpio_uart_init(g_gpio, BOARD_PIN_UART0_TX, GPIO_UART_FUNC_UART0_TX);
    bflb_gpio_uart_init(g_gpio, BOARD_PIN_UART0_RX, GPIO_UART_FUNC_UART0_RX);
    g_uart0 = bflb_device_get_by_name("uart0");
    const struct bflb_uart_config_s uart = {
        .baudrate = BOARD_UART0_BAUD,
        .direction = UART_DIRECTION_TXRX,
        .data_bits = UART_DATA_BITS_8,
        .stop_bits = UART_STOP_BITS_1,
        .parity = UART_PARITY_NONE,
        .bit_order = UART_LSB_FIRST,
        .flow_ctrl = 0U,
        .tx_fifo_threshold = 7U,
        .rx_fifo_threshold = 7U,
    };
    bflb_uart_init(g_uart0, &uart);

    /* From here on the console is the USB serial port (it buffers until a host opens it). */
    if (board_usb_console_start() == 0) {
        g_usb_console = 1;
    }
    g_led_timer = xTimerCreateStatic("leds", pdMS_TO_TICKS(125), pdTRUE, NULL, led_update, &g_led_timer_buffer);
    if (g_led_timer != NULL) {
        (void)xTimerStart(g_led_timer, 0);
    }

    uint32_t xtal_hz = 0;
    (void)HBN_Get_Xtal_Value(&xtal_hz);
    printf("\r\nSipeed M0S Dock (BL616): core %lu MHz, crystal %lu MHz, flash JEDEC %06lx%s, console %s\r\n",
        (unsigned long)(g_core_clock_hz / 1000000U), (unsigned long)(xtal_hz / 1000000U), (unsigned long)bflb_flash_get_jedec_id(),
        flash == 0 ? "" : " (flash driver failed)", g_usb_console ? "USB serial port" : "UART0");
    print_reset();
    if (g_last_fault.magic == FAULT_MAGIC && g_last_fault.length <= sizeof(g_last_fault.text)) {
        printf("Last run ended with:");
        board_console_write(g_last_fault.text, g_last_fault.length);
    }
    g_last_fault.magic = 0U;
    last_fault_write_back(); /* not again after a reset that does not write the cache back */
    print_flash();
}

const char* board_name(void)
{
    return "SIPEED-M0S-DOCK"; /* one word, as in the address announcements (board=...) */
}

uint32_t board_core_clock_hz(void)
{
    return g_core_clock_hz;
}

uint32_t board_millis(void)
{
    return (uint32_t)(bflb_mtimer_get_time_us() / 1000U);
}

/* The factory MAC address in the eFuses, read as the WLAN driver reads it (the last of the three MAC
 * slots that was written: mfg_media_read_macaddr_with_lock(), platform_get_mac()). */
int board_mac_address(uint8_t mac[6])
{
    return mfg_media_read_macaddr_with_lock(mac, 1U);
}

/* That MAC address, zero-padded, like the ESP32 boards. */
void board_unique_id(uint32_t uid[3])
{
    uint8_t mac[6] = { 0 };
    (void)board_mac_address(mac);
    uid[0] = (uint32_t)mac[0] | ((uint32_t)mac[1] << 8) | ((uint32_t)mac[2] << 16) | ((uint32_t)mac[3] << 24);
    uid[1] = (uint32_t)mac[4] | ((uint32_t)mac[5] << 8);
    uid[2] = 0U;
}

/* --- platform/bl616 ---------------------------------------------------------------------------------- */
uint32_t bl616_port_core_clock_hz(void)
{
    return g_core_clock_hz;
}
