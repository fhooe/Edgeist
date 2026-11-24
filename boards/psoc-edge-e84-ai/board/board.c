/* PSOC Edge E84 AI Kit (KIT_PSE84_AI): edgeist_board.h on Infineon's PDL, for the Edgeist firmware
 * on the Cortex-M55. Written by hand, without the Device Configurator.
 *
 * The starter (starter/) has brought the chip up and handed the memories, peripherals and pins to
 * the Cortex-M55 (non-secure, protection context 6); the reset handler (startup/startup_cm55.c) has
 * copied the firmware into the SoCMEM and enabled the caches. board_init() adds:
 * Clock: as set by the starter (starter/clocks.c): Cortex-M55 (CLK_HF1) 400 MHz; peripherals
 *   (CLK_HF10) 100 MHz.
 * Tick: the 1 ms tick of FreeRTOS (SysTick); board_init() runs in the main task (board_rtos.c).
 * Console: SCB2 on P6.7 (TX) / P6.5 (RX): the USB-UART of the KitProg3, 115200 8N1.
 * LEDs (active high): the RGB LED, green P20.4 (OK), blue P20.5 (no network link), red P20.6
 *   (error). LED1 (P10.7) shows that the starter ran; LED2 (P10.5) is not used.
 * HyperRAM: 16 MiB on SMIF1 at 0x64000000, set up and tested (board/hyperram.c); the heap goes on
 *   there when the SoCMEM is full.
 */
#include <stdio.h>

#include "FreeRTOS.h"
#include "board_hal.h"
#include "board_layout.h"
#include "hyperram.h"
#include "task.h"
#include "edgeist/platform/psoc_edge/psoc_edge_port.h"
#include "edgeist_board.h"

#define CONSOLE_SCB SCB2
#define CONSOLE_BAUD 115200UL
#define CONSOLE_OVERSAMPLE 10UL
#define CONSOLE_DIVIDER 1U /* 16-bit divider 1 of the SCB2's clock group (group 1) */

#define LED_PORT GPIO_PRT20
#define LED_GREEN 4U
#define LED_BLUE 5U
#define LED_RED 6U

static void console_init(void)
{
    Cy_GPIO_Pin_FastInit(GPIO_PRT6, 7U, CY_GPIO_DM_STRONG_IN_OFF, 1U, P6_7_SCB2_UART_TX);
    Cy_GPIO_Pin_FastInit(GPIO_PRT6, 5U, CY_GPIO_DM_HIGHZ, 1U, P6_5_SCB2_UART_RX);

    Cy_SysClk_PeriGroupSlaveInit(CY_MMIO_SCB2_PERI_NR, CY_MMIO_SCB2_GROUP_NR, CY_MMIO_SCB2_SLAVE_NR, CY_MMIO_SCB2_CLK_HF_NR);
    const uint32_t group = (1UL << PERI_PCLK_GR_NUM_Pos) | (0UL << PERI_PCLK_INST_NUM_Pos);
    const uint32_t source_hz = Cy_SysClk_ClkHfGetFrequency(CY_MMIO_SCB2_CLK_HF_NR);
    const uint32_t divider = (source_hz + (CONSOLE_BAUD * CONSOLE_OVERSAMPLE) / 2UL) / (CONSOLE_BAUD * CONSOLE_OVERSAMPLE) - 1UL;
    Cy_SysClk_PeriPclkDisableDivider((en_clk_dst_t)group, CY_SYSCLK_DIV_16_BIT, CONSOLE_DIVIDER);
    Cy_SysClk_PeriPclkSetDivider((en_clk_dst_t)group, CY_SYSCLK_DIV_16_BIT, CONSOLE_DIVIDER, divider);
    Cy_SysClk_PeriPclkEnableDivider((en_clk_dst_t)group, CY_SYSCLK_DIV_16_BIT, CONSOLE_DIVIDER);
    Cy_SysClk_PeriPclkAssignDivider(PCLK_SCB2_CLOCK_SCB_EN, CY_SYSCLK_DIV_16_BIT, CONSOLE_DIVIDER);

    static const cy_stc_scb_uart_config_t config = {
        .uartMode = CY_SCB_UART_STANDARD,
        .oversample = CONSOLE_OVERSAMPLE,
        .dataWidth = 8UL,
        .parity = CY_SCB_UART_PARITY_NONE,
        .stopBits = CY_SCB_UART_STOP_BITS_1,
        .breakWidth = 11UL,
        .rxFifoTriggerLevel = 63UL,
        .txFifoTriggerLevel = 63UL,
    };
    Cy_SCB_UART_Disable(CONSOLE_SCB, NULL); /* the starter left it running */
    (void)Cy_SCB_UART_Init(CONSOLE_SCB, &config, NULL);
    Cy_SCB_UART_Enable(CONSOLE_SCB);
    /* Unbuffered: every printf goes out at once and stdio needs no heap for a buffer. */
    setvbuf(stdout, NULL, _IONBF, 0);
}

void board_console_write(const char* data, size_t length)
{
    for (size_t i = 0; i < length; ++i) {
        while (Cy_SCB_UART_Put(CONSOLE_SCB, (uint32_t)(uint8_t)data[i]) == 0UL) {
        }
    }
}

size_t board_console_read(char* data, size_t capacity)
{
    size_t count = 0;
    while (count < capacity && Cy_SCB_UART_GetNumInRxFifo(CONSOLE_SCB) != 0UL) {
        data[count++] = (char)Cy_SCB_UART_Get(CONSOLE_SCB);
    }
    return count;
}

static void led_init(void)
{
    Cy_GPIO_Pin_FastInit(LED_PORT, LED_GREEN, CY_GPIO_DM_STRONG_IN_OFF, 0U, HSIOM_SEL_GPIO);
    Cy_GPIO_Pin_FastInit(LED_PORT, LED_BLUE, CY_GPIO_DM_STRONG_IN_OFF, 0U, HSIOM_SEL_GPIO);
    Cy_GPIO_Pin_FastInit(LED_PORT, LED_RED, CY_GPIO_DM_STRONG_IN_OFF, 0U, HSIOM_SEL_GPIO);
}

void board_init(void)
{
    led_init();
    console_init();
    (void)board_hyperram_init(); /* it says on the console what it found */
}

const char* board_name(void)
{
    return "KIT_PSE84_AI";
}

uint32_t board_core_clock_hz(void)
{
    return SystemCoreClock;
}

uint32_t board_millis(void)
{
    return (uint32_t)xTaskGetTickCount(); /* 1 ms tick of FreeRTOS (SysTick) */
}

void board_led(board_led_t led, int on)
{
    uint32_t pin = LED_GREEN;
    switch (led) {
    case BOARD_LED_OK:
        pin = LED_GREEN;
        break;
    case BOARD_LED_NETWORK:
        pin = LED_BLUE;
        break;
    case BOARD_LED_ERROR:
        pin = LED_RED;
        break;
    }
    Cy_GPIO_Write(LED_PORT, pin, on ? 1U : 0U);
}

void board_unique_id(uint32_t uid[3])
{
    /* Read by the starter (the eFuses are secure) and passed on in the handoff record. */
    uid[0] = BOARD_HANDOFF->unique_id[0];
    uid[1] = BOARD_HANDOFF->unique_id[1];
    uid[2] = 0U;
}

/* psoc_edge_port.h: whether the starter gave NNLite, the NPU, to this firmware (starter/protection.c):
   a starter that knows the NPU says so in the handoff record. */
int board_npu_ready(void)
{
    return BOARD_HANDOFF->starter_version >= BOARD_STARTER_VERSION_FEATURES && (BOARD_HANDOFF->features & BOARD_FEATURE_NNLITE) != 0UL ? 1 : 0;
}

/* A fault: what the core says about it, on the console, then the red LED. */
void board_fault_report(const uint32_t* frame);
void board_fault_report(const uint32_t* frame)
{
    char line[160];
    const int length = snprintf(line, sizeof(line), "\r\nHardFault: pc 0x%08lx lr 0x%08lx CFSR 0x%08lx HFSR 0x%08lx BFAR 0x%08lx MMFAR 0x%08lx\r\n",
        (unsigned long)frame[6], (unsigned long)frame[5], (unsigned long)SCB->CFSR, (unsigned long)SCB->HFSR, (unsigned long)SCB->BFAR,
        (unsigned long)SCB->MMFAR);
    if (length > 0) {
        board_console_write(line, (size_t)length);
    }
    board_led(BOARD_LED_ERROR, 1);
    for (;;) {
    }
}

__attribute__((naked)) void HardFault_Handler(void)
{
    __asm volatile("tst lr, #4\n"
                   "ite eq\n"
                   "mrseq r0, msp\n"
                   "mrsne r0, psp\n"
                   "b board_fault_report\n");
}
