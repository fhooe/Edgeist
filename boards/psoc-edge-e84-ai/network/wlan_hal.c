/* PSOC Edge E84 AI Kit: the hardware the WLAN driver (Infineon's WHD) needs, on the PDL. Written by
 * hand; the WHD calls these functions by the names of its stub headers
 * (drivers/wifi-host-driver/External/hal: cyhal_sdio.h, cyhal_gpio.h).
 *
 * The radio is a Murata Type 2FY module (CYW55513) on SDHC0 in SDIO mode, 4 data lines:
 *   CLK P12.0, CMD P21.0, DAT0 P12.1, DAT1 P12.2, DAT2 P12.4, DAT3 P12.5;
 *   WL_REG_ON P11.4 (power of the radio, open drain), HOST_WAKE P11.6 (the radio's interrupt,
 *   rising edge, the WHD's "out-of-band" interrupt).
 * Clock of SDHC0: CLK_HF1 (400 MHz) / 2 = 200 MHz; the SDIO clock is 400 kHz while the card is
 * enumerated and 25 MHz after (SDIO default speed). Data transfers by the CPU (no DMA): the
 * buffers of the WHD lie in the SoCMEM, behind the data cache.
 *
 * The WHD expects an enumerated card: wlan_hal_start() switches the radio on and runs CMD0, CMD5,
 * CMD3 and CMD7 before the WHD's bus attaches; the WHD sends only CMD52 and CMD53 itself. */
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "FreeRTOS.h"
#include "board_hal.h"
#include "cy_sd_host.h"
#include "cy_sysint.h"
#include "cyhal_gpio.h"
#include "cyhal_sdio.h"
#include "task.h"
#include "timers.h"
#include "wlan_hal.h"

#define SDIO SDHC0
#define SDIO_BASE_HZ_DIVIDER 1U /* 8-bit divider value: CLK_HF1 / 2 */
#define SDIO_ENUMERATION_HZ 400000UL
#define SDIO_DATA_HZ 25000000UL
#define SDIO_BLOCK_BYTES 64U /* the WHD sets the block size of functions 1 and 2 to 64 */
#define SDIO_IRQ_PRIORITY 5U /* below configMAX_SYSCALL_INTERRUPT_PRIORITY: may use FreeRTOS */
#define SDIO_TIMEOUT_US 100000UL

#define PIN(port, pin) (((uint32_t)(port) << 8U) | (uint32_t)(pin))
#define PIN_PORT(value) ((value) >> 8U)
#define PIN_NUMBER(value) ((value) & 0xFFU)

static cy_stc_sd_host_context_t g_sd_context;
static uint32_t g_base_hz;

#define TRACE(...)                                                         \
    do {                                                                   \
        char trace_line[200];                                              \
        int trace_length = snprintf(trace_line, sizeof(trace_line), __VA_ARGS__); \
        if (trace_length >= (int)sizeof(trace_line)) {                     \
            trace_length = (int)sizeof(trace_line) - 1;                    \
        }                                                                  \
        if (trace_length > 0) {                                            \
            board_console_write(trace_line, (size_t)trace_length);         \
        }                                                                  \
    } while (0)

/* --- Small things -------------------------------------------------------------------------------- */
void cyhal_system_delay_ms(uint32_t milliseconds)
{
    if (xTaskGetSchedulerState() == taskSCHEDULER_RUNNING) {
        vTaskDelay(pdMS_TO_TICKS(milliseconds) == 0U ? 1U : pdMS_TO_TICKS(milliseconds));
    } else {
        Cy_SysLib_Delay(milliseconds);
    }
}

void cyhal_syspm_lock_deepsleep(void)
{
}

void cyhal_syspm_unlock_deepsleep(void)
{
}

void cyhal_system_reset_device(void)
{
    NVIC_SystemReset();
}

/* --- GPIO: the host-wake interrupt of the radio ---------------------------------------------------- */
static GPIO_PRT_Type* port_of(cyhal_gpio_t pin)
{
    return Cy_GPIO_PortToAddr(PIN_PORT(pin));
}

static cyhal_gpio_irq_handler_t g_gpio_handler;
static void* g_gpio_argument;
static cyhal_gpio_t g_gpio_pin = 0xFFFFFFFFUL;
static volatile uint32_t g_gpio_interrupts;
static volatile uint32_t g_sdio_interrupts;
static volatile uint32_t g_gpio_enables;
static volatile uint32_t g_sdio_enables;

cy_rslt_t cyhal_gpio_init(cyhal_gpio_t pin, cyhal_gpio_direction_t direction, cyhal_gpio_drive_mode_t drive_mode, bool initial)
{
    (void)drive_mode;
    const uint32_t mode = direction == CYHAL_GPIO_DIR_INPUT ? CY_GPIO_DM_HIGHZ : CY_GPIO_DM_OD_DRIVESLOW;
    Cy_GPIO_Pin_FastInit(port_of(pin), PIN_NUMBER(pin), mode, initial ? 1U : 0U, HSIOM_SEL_GPIO);
    return CY_RSLT_SUCCESS;
}

void cyhal_gpio_free(cyhal_gpio_t pin)
{
    Cy_GPIO_SetInterruptMask(port_of(pin), PIN_NUMBER(pin), 0U);
}

void cyhal_gpio_write(cyhal_gpio_t pin, bool value)
{
    Cy_GPIO_Write(port_of(pin), PIN_NUMBER(pin), value ? 1U : 0U);
}

bool cyhal_gpio_read(cyhal_gpio_t pin)
{
    return Cy_GPIO_Read(port_of(pin), PIN_NUMBER(pin)) != 0U;
}

static void gpio_port11_isr(void)
{
    GPIO_PRT_Type* const port = GPIO_PRT11;
    const uint32_t pin = PIN_NUMBER(g_gpio_pin);
    if (Cy_GPIO_GetInterruptStatusMasked(port, pin) != 0U) {
        g_gpio_interrupts = g_gpio_interrupts + 1U;
        Cy_GPIO_ClearInterrupt(port, pin);
        if (g_gpio_handler != NULL) {
            g_gpio_handler(g_gpio_argument, CYHAL_GPIO_IRQ_RISE);
        }
    }
    (void)Cy_GPIO_GetInterruptStatus(port, pin); /* read back: the clear has reached the port */
}

/* HOST_WAKE is a level, the WHD expects an edge for every wake-up: while the radio holds the level
   and the interrupt is enabled, this timer wakes the WHD every millisecond (its handler only gives
   a semaphore), so a level that stays up after the WHD's thread has run is not lost. */
static TimerHandle_t g_level_timer;
static StaticTimer_t g_level_timer_memory;
static volatile bool g_gpio_enabled;

static void level_poll(TimerHandle_t timer)
{
    (void)timer;
    if (g_gpio_enabled && g_gpio_handler != NULL && Cy_GPIO_Read(port_of(g_gpio_pin), PIN_NUMBER(g_gpio_pin)) != 0U) {
        g_gpio_handler(g_gpio_argument, CYHAL_GPIO_IRQ_RISE);
    }
}

void cyhal_gpio_register_irq(cyhal_gpio_t pin, uint8_t priority, cyhal_gpio_irq_handler_t handler, void* argument)
{
    (void)priority;
    g_gpio_pin = pin;
    g_gpio_handler = handler;
    g_gpio_argument = argument;
    if (PIN_PORT(pin) != 11U) {
        return; /* only the host-wake pin of this board */
    }
    const cy_stc_sysint_t irq = { .intrSrc = ioss_interrupts_gpio_11_IRQn, .intrPriority = SDIO_IRQ_PRIORITY };
    (void)Cy_SysInt_Init(&irq, gpio_port11_isr);
    NVIC_EnableIRQ(ioss_interrupts_gpio_11_IRQn);
    if (g_level_timer == NULL) {
        g_level_timer = xTimerCreateStatic("hostwake", pdMS_TO_TICKS(1U), pdTRUE, NULL, level_poll, &g_level_timer_memory);
        (void)xTimerStart(g_level_timer, 0U);
    }
}

void cyhal_gpio_irq_enable(cyhal_gpio_t pin, cyhal_gpio_irq_event_t event, bool enable)
{
    GPIO_PRT_Type* const port = port_of(pin);
    const uint32_t number = PIN_NUMBER(pin);
    g_gpio_enables = g_gpio_enables + (enable ? 1U : 0x10000U);
    g_gpio_enabled = enable;
    Cy_GPIO_SetInterruptEdge(port, number, event == CYHAL_GPIO_IRQ_FALL ? CY_GPIO_INTR_FALLING : CY_GPIO_INTR_RISING);
    Cy_GPIO_ClearInterrupt(port, number);
    Cy_GPIO_SetInterruptMask(port, number, enable ? 1U : 0U);
    /* HOST_WAKE is a level: the radio holds it until it is served. If it is active already, the edge
       came before the interrupt was enabled and would be missed: raise the interrupt by software. */
    if (enable) {
        const bool high = Cy_GPIO_Read(port, number) != 0U;
        if (high == (event != CYHAL_GPIO_IRQ_FALL)) {
            Cy_GPIO_SetSwInterrupt(port, number);
        }
    }
}

/* --- SDIO --------------------------------------------------------------------------------------------- */
static cyhal_sdio_irq_handler_t g_sdio_handler;
static void* g_sdio_argument;

static void sdio_isr(void)
{
    const uint32_t status = Cy_SD_Host_GetNormalInterruptStatus(SDIO);
    if ((status & CY_SD_HOST_CARD_INTERRUPT) != 0U) {
        g_sdio_interrupts = g_sdio_interrupts + 1U;
        /* The card interrupt is level triggered: off until the WHD has served it and enables it again. */
        Cy_SD_Host_SetNormalInterruptMask(SDIO, Cy_SD_Host_GetNormalInterruptMask(SDIO) & ~CY_SD_HOST_CARD_INTERRUPT);
        if (g_sdio_handler != NULL) {
            g_sdio_handler(g_sdio_argument, CYHAL_SDIO_CARD_INTERRUPT);
        }
    }
}

void cyhal_sdio_register_irq(cyhal_sdio_t* obj, cyhal_sdio_irq_handler_t handler, void* argument)
{
    (void)obj;
    g_sdio_handler = handler;
    g_sdio_argument = argument;
    const cy_stc_sysint_t irq = { .intrSrc = sdhc_0_interrupt_general_IRQn, .intrPriority = SDIO_IRQ_PRIORITY };
    (void)Cy_SysInt_Init(&irq, sdio_isr);
    NVIC_EnableIRQ(sdhc_0_interrupt_general_IRQn);
}

void cyhal_sdio_irq_enable(cyhal_sdio_t* obj, cyhal_sdio_irq_event_t event, bool enable)
{
    (void)obj;
    if ((event & CYHAL_SDIO_CARD_INTERRUPT) == 0U) {
        return;
    }
    g_sdio_enables = g_sdio_enables + (enable ? 1U : 0x10000U);
    uint32_t mask = Cy_SD_Host_GetNormalInterruptMask(SDIO);
    mask = enable ? (mask | CY_SD_HOST_CARD_INTERRUPT) : (mask & ~CY_SD_HOST_CARD_INTERRUPT);
    Cy_SD_Host_SetNormalInterruptMask(SDIO, mask);
    /* The status bit of the card interrupt is signalled to the CPU only while enabled. */
    Cy_SD_Host_SetNormalInterruptEnable(SDIO, Cy_SD_Host_GetNormalInterruptEnable(SDIO) | CY_SD_HOST_CARD_INTERRUPT);
}

static void set_clock(uint32_t hz)
{
    uint32_t divider = (g_base_hz + 2U * hz - 1U) / (2U * hz); /* SD clock = base / (2 * divider) */
    if (divider > 1023U) {
        divider = 1023U;
    }
    Cy_SD_Host_DisableSdClk(SDIO);
    (void)Cy_SD_Host_SetSdClkDiv(SDIO, (uint16_t)divider);
    Cy_SD_Host_EnableSdClk(SDIO);
    Cy_SysLib_DelayUs(10U);
}

static int wait_normal(uint32_t flags, uint32_t timeout_us)
{
    for (uint32_t waited = 0; waited < timeout_us; ++waited) {
        const uint32_t status = Cy_SD_Host_GetNormalInterruptStatus(SDIO);
        if ((status & CY_SD_HOST_ERR_INTERRUPT) != 0U) {
            return -1;
        }
        if ((status & flags) == flags) {
            Cy_SD_Host_ClearNormalInterruptStatus(SDIO, flags);
            return 0;
        }
        Cy_SysLib_DelayUs(1U);
    }
    return -1;
}

static void clear_errors(void)
{
    const uint32_t errors = Cy_SD_Host_GetErrorInterruptStatus(SDIO);
    if (errors != 0U) {
        Cy_SD_Host_ClearErrorInterruptStatus(SDIO, errors);
        /* Reset the command and data lines after an error. */
        (void)Cy_SD_Host_SoftwareReset(SDIO, CY_SD_HOST_RESET_CMD_LINE);
        (void)Cy_SD_Host_SoftwareReset(SDIO, CY_SD_HOST_RESET_DATALINE);
    }
    Cy_SD_Host_ClearNormalInterruptStatus(SDIO, CY_SD_HOST_CMD_COMPLETE | CY_SD_HOST_XFER_COMPLETE | CY_SD_HOST_BUF_RD_READY | CY_SD_HOST_BUF_WR_READY);
}

/* One command, its 48-bit response (R1, R4, R5, R6) in *response. R4 (CMD5) has no CRC and no index. */
static cy_rslt_t command(uint32_t index, uint32_t argument, cy_en_sd_host_response_type_t type, bool data, uint32_t* response)
{
    const bool checked = index != 5U;
    cy_stc_sd_host_cmd_config_t config = {
        .commandIndex = index,
        .commandArgument = argument,
        .enableCrcCheck = checked && type != CY_SD_HOST_RESPONSE_NONE,
        .enableAutoResponseErrorCheck = false,
        .respType = type,
        .enableIdxCheck = checked && type != CY_SD_HOST_RESPONSE_NONE,
        .dataPresent = data,
        .cmdType = CY_SD_HOST_CMD_NORMAL,
    };
    clear_errors();
    if (Cy_SD_Host_SendCommand(SDIO, &config) != CY_SD_HOST_SUCCESS || wait_normal(CY_SD_HOST_CMD_COMPLETE, SDIO_TIMEOUT_US) != 0) {
        clear_errors();
        return CYHAL_SDIO_RSLT_ERR_FUNC_RET(CYHAL_SDIO_RET_CMD_TIMEOUT);
    }
    if (response != NULL) {
        *response = 0U;
        if (type != CY_SD_HOST_RESPONSE_NONE) {
            (void)Cy_SD_Host_GetResponse(SDIO, response, false);
        }
    }
    return CY_RSLT_SUCCESS;
}

cy_rslt_t cyhal_sdio_send_cmd(const cyhal_sdio_t* obj, cyhal_transfer_t direction, cyhal_sdio_command_t index, uint32_t argument, uint32_t* response)
{
    (void)obj;
    (void)direction;
    cy_en_sd_host_response_type_t type = CY_SD_HOST_RESPONSE_LEN_48;
    if (index == CYHAL_SDIO_CMD_GO_IDLE_STATE) {
        type = CY_SD_HOST_RESPONSE_NONE;
    } else if (index == CYHAL_SDIO_CMD_SELECT_CARD) {
        type = CY_SD_HOST_RESPONSE_LEN_48B;
    }
    return command((uint32_t)index, argument, type, false, response);
}

/* CMD53. Block mode (argument bit 27): `length` is whole blocks of SDIO_BLOCK_BYTES; byte mode: one
   transfer of `length` bytes (at most 512). The data go through the buffer port of the host, one
   32-bit word at a time. */
cy_rslt_t cyhal_sdio_bulk_transfer(cyhal_sdio_t* obj, cyhal_transfer_t direction, uint32_t argument, const uint32_t* data, uint16_t length,
    uint32_t* response)
{
    (void)obj;
    const bool block_mode = (argument & (1UL << 27U)) != 0U;
    const uint32_t block_bytes = block_mode ? SDIO_BLOCK_BYTES : length;
    const uint32_t blocks = block_mode ? ((uint32_t)length + SDIO_BLOCK_BYTES - 1U) / SDIO_BLOCK_BYTES : 1U;
    const bool read = direction == CYHAL_READ;
    uint8_t* bytes = (uint8_t*)(uintptr_t)data;

    cy_stc_sd_host_data_config_t transfer = {
        .blockSize = block_bytes,
        .numberOfBlock = blocks,
        .enableDma = false,
        .autoCommand = CY_SD_HOST_AUTO_CMD_NONE,
        .read = read,
        .data = (uint32_t*)(uintptr_t)data,
        .dataTimeout = 0x0EU, /* the longest */
        .enableIntAtBlockGap = false,
        .enReliableWrite = false,
    };
    clear_errors();
    if (Cy_SD_Host_InitDataTransfer(SDIO, &transfer) != CY_SD_HOST_SUCCESS) {
        return CYHAL_SDIO_RSLT_ERR_FUNC_RET(CYHAL_SDIO_RET_DAT_TIMEOUT);
    }
    cy_rslt_t result = command(53U, argument, CY_SD_HOST_RESPONSE_LEN_48, true, response);
    if (result != CY_RSLT_SUCCESS) {
        return result;
    }
    uint32_t done = 0;
    for (uint32_t block = 0; block < blocks; ++block) {
        if (wait_normal(read ? CY_SD_HOST_BUF_RD_READY : CY_SD_HOST_BUF_WR_READY, SDIO_TIMEOUT_US) != 0) {
            clear_errors();
            return CYHAL_SDIO_RSLT_ERR_FUNC_RET(CYHAL_SDIO_RET_DAT_TIMEOUT);
        }
        for (uint32_t offset = 0; offset < block_bytes; offset += 4U) {
            const uint32_t count = block_bytes - offset < 4U ? block_bytes - offset : 4U; /* the last word of a byte transfer */
            if (read) {
                const uint32_t word = Cy_SD_Host_BufferRead(SDIO);
                if (done < length) {
                    const uint32_t keep = (uint32_t)length - done < count ? (uint32_t)length - done : count;
                    memcpy(bytes + done, &word, keep);
                }
            } else {
                uint32_t word = 0U;
                if (done < length) {
                    const uint32_t take = (uint32_t)length - done < count ? (uint32_t)length - done : count;
                    memcpy(&word, bytes + done, take);
                }
                (void)Cy_SD_Host_BufferWrite(SDIO, word);
            }
            done += count;
        }
    }
    if (wait_normal(CY_SD_HOST_XFER_COMPLETE, SDIO_TIMEOUT_US) != 0) {
        clear_errors();
        return CYHAL_SDIO_RSLT_ERR_FUNC_RET(CYHAL_SDIO_RET_DAT_TIMEOUT);
    }
    return CY_RSLT_SUCCESS;
}

/* --- Bring-up ---------------------------------------------------------------------------------------- */
static void sdio_pins(void)
{
    Cy_GPIO_Pin_FastInit(GPIO_PRT12, 0U, CY_GPIO_DM_STRONG, 1U, P12_0_SDHC0_CLK_CARD);
    Cy_GPIO_Pin_FastInit(GPIO_PRT21, 0U, CY_GPIO_DM_STRONG, 1U, P21_0_SDHC0_CARD_CMD);
    Cy_GPIO_Pin_FastInit(GPIO_PRT12, 1U, CY_GPIO_DM_STRONG, 1U, P12_1_SDHC0_CARD_DAT_3TO00);
    Cy_GPIO_Pin_FastInit(GPIO_PRT12, 2U, CY_GPIO_DM_STRONG, 1U, P12_2_SDHC0_CARD_DAT_3TO01);
    Cy_GPIO_Pin_FastInit(GPIO_PRT12, 4U, CY_GPIO_DM_STRONG, 1U, P12_4_SDHC0_CARD_DAT_3TO02);
    Cy_GPIO_Pin_FastInit(GPIO_PRT12, 5U, CY_GPIO_DM_STRONG, 1U, P12_5_SDHC0_CARD_DAT_3TO03);
}

static void sdio_clock(void)
{
    Cy_SysClk_PeriGroupSlaveInit(CY_MMIO_SDHC0_PERI_NR, CY_MMIO_SDHC0_GROUP_NR, CY_MMIO_SDHC0_SLAVE_NR, CY_MMIO_SDHC0_CLK_HF_NR);
    const uint32_t group = (2UL << PERI_PCLK_GR_NUM_Pos) | (1UL << PERI_PCLK_INST_NUM_Pos); /* PERI1, group 2 */
    Cy_SysClk_PeriPclkDisableDivider((en_clk_dst_t)group, CY_SYSCLK_DIV_8_BIT, 0U);
    Cy_SysClk_PeriPclkSetDivider((en_clk_dst_t)group, CY_SYSCLK_DIV_8_BIT, 0U, SDIO_BASE_HZ_DIVIDER);
    Cy_SysClk_PeriPclkEnableDivider((en_clk_dst_t)group, CY_SYSCLK_DIV_8_BIT, 0U);
    Cy_SysClk_PeriPclkAssignDivider(PCLK_SDHC0_CLK_HF, CY_SYSCLK_DIV_8_BIT, 0U);
    g_base_hz = Cy_SysClk_ClkHfGetFrequency(CY_MMIO_SDHC0_CLK_HF_NR) / (SDIO_BASE_HZ_DIVIDER + 1U);
}

static int enumerate(uint32_t* rca)
{
    uint32_t response = 0;
    (void)command(0U, 0U, CY_SD_HOST_RESPONSE_NONE, false, NULL); /* CMD0: idle */
    Cy_SysLib_Delay(2U);
    /* CMD5 without a voltage first (it reports the card's OCR), then with it until the card is ready. */
    if (command(5U, 0U, CY_SD_HOST_RESPONSE_LEN_48, false, &response) != CY_RSLT_SUCCESS) {
        TRACE("  sdio: CMD5 no answer, normal 0x%04lx error 0x%04lx\r\n", (unsigned long)Cy_SD_Host_GetNormalInterruptStatus(SDIO),
            (unsigned long)Cy_SD_Host_GetErrorInterruptStatus(SDIO));
        return -1;
    }

    const uint32_t ocr = response & 0x00FFFFFFUL;
    for (uint32_t tries = 0;; ++tries) {
        if (command(5U, ocr, CY_SD_HOST_RESPONSE_LEN_48, false, &response) == CY_RSLT_SUCCESS && (response & 0x80000000UL) != 0U) {
            break;
        }
        if (tries >= 200U) {
            return -2;
        }
        Cy_SysLib_Delay(5U);
    }
    if (command(3U, 0U, CY_SD_HOST_RESPONSE_LEN_48, false, &response) != CY_RSLT_SUCCESS) { /* CMD3: address */
        return -3;
    }
    *rca = response >> 16U;
    if (command(7U, *rca << 16U, CY_SD_HOST_RESPONSE_LEN_48B, false, &response) != CY_RSLT_SUCCESS) { /* CMD7: select */
        return -4;
    }
    return 0;
}

int wlan_hal_start(uint32_t* rca)
{
    /* The radio off, then on: it needs a while before it answers on the SDIO bus. */
    (void)cyhal_gpio_init(WLAN_HAL_REG_ON, CYHAL_GPIO_DIR_OUTPUT, CYHAL_GPIO_DRIVE_OPENDRAINDRIVESLOW, false);
    cyhal_system_delay_ms(10U);
    cyhal_gpio_write(WLAN_HAL_REG_ON, true);
    cyhal_system_delay_ms(250U);

    sdio_pins();
    sdio_clock();
    Cy_SD_Host_Enable(SDIO);
    static const cy_stc_sd_host_init_config_t host = { .emmc = false, .dmaType = CY_SD_HOST_DMA_SDMA, .enableLedControl = false };
    if (Cy_SD_Host_Init(SDIO, &host, &g_sd_context) != CY_SD_HOST_SUCCESS) {
        return -10;
    }
    Cy_SD_Host_SetNormalInterruptEnable(SDIO, CY_SD_HOST_CMD_COMPLETE | CY_SD_HOST_XFER_COMPLETE | CY_SD_HOST_BUF_RD_READY | CY_SD_HOST_BUF_WR_READY
            | CY_SD_HOST_CARD_INTERRUPT);
    Cy_SD_Host_SetErrorInterruptEnable(SDIO, 0x0FFFU);
    Cy_SD_Host_SetNormalInterruptMask(SDIO, 0U); /* polled; only the card interrupt goes to the CPU (cyhal_sdio_irq_enable) */
    Cy_SD_Host_EnableCardVoltage(SDIO);
    (void)Cy_SD_Host_SetHostBusWidth(SDIO, CY_SD_HOST_BUS_WIDTH_4_BIT);
    set_clock(SDIO_ENUMERATION_HZ);
    Cy_SysLib_Delay(1U); /* 74 clocks before the first command */

    const int enumerated = enumerate(rca);
    if (enumerated != 0) {
        return enumerated;
    }
    set_clock(SDIO_DATA_HZ);
    return 0;
}

uint32_t wlan_hal_sdio_hz(void)
{
    return g_base_hz;
}

void wlan_hal_report(void)
{
    TRACE("  wlan_hal: HOST_WAKE level %u, GPIO interrupts %lu (enable calls 0x%08lx, mask 0x%02lx)\r\n",
        (unsigned)Cy_GPIO_Read(GPIO_PRT11, 6U), (unsigned long)g_gpio_interrupts, (unsigned long)g_gpio_enables,
        (unsigned long)GPIO_PRT11->INTR_MASK);
    TRACE("  wlan_hal: SDIO interrupts %lu (enable calls 0x%08lx), SDIO status 0x%04lx\r\n", (unsigned long)g_sdio_interrupts,
        (unsigned long)g_sdio_enables, (unsigned long)Cy_SD_Host_GetNormalInterruptStatus(SDIO));
}
