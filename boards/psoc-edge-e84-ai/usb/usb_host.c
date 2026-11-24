/* PSOC Edge E84 AI Kit: the USB host (usb_host.h). Written by hand; Infineon's configuration
 * template of emUSB-Host for this chip and its USB host example (both not part of the firmware)
 * served as reference.
 *
 * Controller: the high-speed controller USBHS (a Synopsys DWC2 with DMA) at 0x44900000, its bus
 * clock CLK_HF1, the reference clock of its PHY CLK_HF8 (50 MHz from the kit's 24 MHz oscillator,
 * set by the starter: the internal oscillator is not accurate enough, and with it the controller's
 * DMA hangs). Its DMA reaches the SoCMEM, not the TCMs: the stack's memory and every buffer it
 * transfers lie in the SoCMEM (the firmware's .bss and heap), and the stack checks each address
 * against that range. The D-cache is cleaned and invalidated around the transfers (the stack's
 * cache configuration). The starter gives the controller's bus master the protection context of
 * the Cortex-M55.
 * Power of the port: VBUS of the USB-C port is switched by the kit's port controller (it takes the
 * host role when a device is plugged in), not by a pin of the chip: no overcurrent input, the port
 * counts as always powered, and the stack's port power callback does nothing.
 * Tasks: emUSB-Host runs in two tasks of its own, USBH_Task (enumeration, transfers) and, one
 * priority below it as in Infineon's example, USBH_ISRTask (the work of the interrupt), both above
 * the WLAN task and the main task.
 *
 * State (2026-11-22): a USB camera at the port is detected and negotiates high speed, but does not
 * answer the first control transfers reliably (the stack reports NOTRESPONDING, then HC_ERROR):
 * see boards/psoc-edge-e84-ai/README.md. */
#include "usb_host.h"

#include <stdio.h>
#include <string.h>

#include "FreeRTOS.h"
#include "USBH.h"
#include "USBH_HW_Infineon_PSOCE84.h"
#include "board_hal.h"
#include "cy_sysclk.h"
#include "cy_sysint.h"
#include "task.h"

#define USB_CONTROLLER ((void*)0x44900000UL)
#define POOL_BYTES (192U * 1024U)
#define ISR_PRIORITY 3U
#define TASK_WORDS 2048U
#define TASK_PRIORITY (tskIDLE_PRIORITY + 5U)
#define ISR_TASK_PRIORITY (tskIDLE_PRIORITY + 4U)
#define SOCMEM_START 0x26000000UL
#define SOCMEM_END 0x26500000UL

static uint32_t g_pool[POOL_BYTES / 4U] __attribute__((aligned(32)));
static int g_started;

/* --- Console lines of the stack ---------------------------------------------------------------------- */
static void line(const char* prefix, const char* text)
{
    board_console_write(prefix, strlen(prefix));
    board_console_write(text, strlen(text));
    board_console_write("\r\n", 2U);
}

void USBH_Log(const char* s)
{
    line("USB: ", s);
}

void USBH_Warn(const char* s)
{
    line("USB warning: ", s);
}

void USBH_Puts(const char* s)
{
    line("USB: ", s);
}

void USBH_Panic(const char* s)
{
    line("USB panic: ", s);
    for (;;) {
    }
}

/* --- Configuration (called by USBH_Init()) ----------------------------------------------------------- */
static void clean_dcache(void* address, unsigned long bytes)
{
    SCB_CleanDCache_by_Addr(address, (int32_t)bytes);
}

static void invalidate_dcache(void* address, unsigned long bytes)
{
    SCB_InvalidateDCache_by_Addr(address, (int32_t)bytes);
}

static const SEGGER_CACHE_CONFIG k_cache = { 32, NULL, clean_dcache, invalidate_dcache };

static void usbhs_isr(void)
{
    USBH_ServiceISR(0U);
}

static void on_port_power(U32 controller, U8 port, U8 on)
{
    (void)controller;
    (void)port;
    (void)on;
}

/* 0 if the controller's DMA can reach the address (the SoCMEM), 1 if not. */
static int check_dma_address(const void* address)
{
    const uint32_t a = (uint32_t)address;
    return a >= SOCMEM_START && a < SOCMEM_END ? 0 : 1;
}

void USBH_X_Config(void)
{
    USBH_AssignMemory(g_pool, sizeof(g_pool));
    USBH_ConfigSupportExternalHubs(1U);
    USBH_ConfigPowerOnGoodTime(300U);
    USBH_ConfigRootHub(0U, 1U, 0U);
    USBH_ConfigMaxNumEndpoints(4U, 4U, 2U); /* isochronous endpoints for the video stream */
    USBH_SetCacheConfig(&k_cache, sizeof(k_cache));
    USBH_Infineon_PSOCE84_DMA_SetPLLRefClock(Cy_SysClk_ClkHfGetFrequency(8U) == 24000000UL ? 24U : 50U);
    (void)USBH_Infineon_PSOCE84_DMA_Add(USB_CONTROLLER);
    USBH_Infineon_PSOCE84_SetCheckAddress(check_dma_address);
    USBH_SetOnSetPortPower(on_port_power);
    const cy_stc_sysint_t interrupt = { .intrSrc = usbhs_interrupt_usbhsctrl_IRQn, .intrPriority = ISR_PRIORITY };
    (void)Cy_SysInt_Init(&interrupt, usbhs_isr);
    NVIC_EnableIRQ(usbhs_interrupt_usbhsctrl_IRQn);
}

/* --- Every interface that appears, every failed enumeration ------------------------------------------ */
static void on_pnp(void* context, USBH_PNP_EVENT event, USBH_INTERFACE_ID id)
{
    (void)context;
    USBH_INTERFACE_INFO info;
    if (event == USBH_ADD_DEVICE && USBH_GetInterfaceInfo(id, &info) == USBH_STATUS_SUCCESS) {
        printf("USB: device %04x:%04x interface %u class %02x/%02x/%02x, %s speed\r\n", info.VendorId, info.ProductId, info.Interface,
            info.Class, info.SubClass, info.Protocol, info.Speed == USBH_HIGH_SPEED ? "high" : (info.Speed == USBH_FULL_SPEED ? "full" : "low"));
    } else if (event == USBH_REMOVE_DEVICE) {
        printf("USB: device removed\r\n");
    }
}

static void on_enum_error(void* context, const USBH_ENUM_ERROR* error)
{
    (void)context;
    printf("USB: enumeration failed (flags 0x%x, port %d, %s)\r\n", (unsigned)error->Flags, error->PortNumber, USBH_GetStatusStr(error->Status));
}

/* --- Tasks ------------------------------------------------------------------------------------------- */
static void host_task(void* argument)
{
    (void)argument;
    USBH_Task(); /* does not return */
}

static void isr_task(void* argument)
{
    (void)argument;
    USBH_ISRTask(); /* does not return */
}

int board_usb_host_start(void)
{
    if (g_started) {
        return 0;
    }
    Cy_SysClk_PeriGroupSlaveInit(CY_MMIO_USBHS_PERI_NR, CY_MMIO_USBHS_GROUP_NR, CY_MMIO_USBHS_SLAVE_NR, CY_MMIO_USBHS_CLK_HF_NR);
    USBH_Init();
    if (xTaskCreate(host_task, "usbh", TASK_WORDS, NULL, TASK_PRIORITY, NULL) != pdPASS
        || xTaskCreate(isr_task, "usbh_isr", TASK_WORDS, NULL, ISR_TASK_PRIORITY, NULL) != pdPASS) {
        return -1;
    }
    static USBH_PNP_NOTIFICATION pnp;
    memset(&pnp, 0, sizeof(pnp));
    pnp.pfPnpNotification = on_pnp;
    pnp.InterfaceMask.Mask = 0U; /* every interface */
    (void)USBH_RegisterPnPNotification(&pnp);
    (void)USBH_RegisterEnumErrorNotification(NULL, on_enum_error);
    printf("USB: host started, PHY reference %lu Hz\r\n", (unsigned long)Cy_SysClk_ClkHfGetFrequency(8U));
    g_started = 1;
    return 0;
}
