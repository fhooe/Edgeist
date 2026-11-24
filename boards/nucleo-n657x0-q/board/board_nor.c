/* NUCLEO-N657X0-Q: the external NOR flash (Macronix MX25UM51245G, 64 MiB, XSPI2) for
 * platform/stm32n6 (nor_port.h), on ST's NUCLEO BSP. Hardware abstraction only. Used by the
 * firmware (checkpoints) and by the boot loader (loader/), in development boot and in boot
 * from flash.
 *
 * Single-line SPI, single transfer rate, indirect mode, at most 50 MHz. The BSP powers VDDIO3
 * at 1.8 V and configures the XSPIM port 2 pins (port N) itself, but leaves the XSPI2 kernel
 * clock as it finds it and, at the end of BSP_XSPI_NOR_Init(), sets the XSPI prescaler to 0
 * (the full kernel clock). Both depend on who ran before: the flash did not answer at 200 MHz
 * (found on the board: JEDEC ID 00 00 00, every erase timed out), and in boot from flash the
 * boot ROM has set up XSPI2 for itself. So the kernel clock is set to HCLK here, and the
 * prescaler is computed from the real kernel clock. */
#include "edgeist/platform/stm32n6/nor_port.h"
#include "stm32n6xx_nucleo_xspi.h"

#define NOR_INSTANCE 0U
#define NOR_MAX_HZ 50000000U
#define MACRONIX_ID 0xC2U

static int g_started;

/* Why board_nor_init() failed last: 50 kernel clock, 100 - BSP error for the init, 200 the
 * prescaler, 300 + first ID byte for a wrong ID;
 * for a debugger. 0 = no failure. */
volatile int32_t board_nor_init_failure;

int board_nor_init(void)
{
    if (g_started) {
        return 0;
    }
    RCC_PeriphCLKInitTypeDef clock = { 0 };
    clock.PeriphClockSelection = RCC_PERIPHCLK_XSPI2;
    clock.Xspi2ClockSelection = RCC_XSPI2CLKSOURCE_HCLK;
    if (HAL_RCCEx_PeriphCLKConfig(&clock) != HAL_OK) {
        board_nor_init_failure = 50;
        return -1;
    }
    /* Start XSPI2 and its I/O manager from their reset state, whatever the boot ROM or an
       earlier stage left in them. (Known limit, found on the board: right after
       STM32CubeProgrammer has written the flash, a RESET into boot from flash fails here
       anyway: the first command stays BUSY and the loader blinks red. The flash chip is not
       reset by NRST and keeps the mode the programmer's external loader left; a power cycle
       clears it. A RESET while the firmware runs is fine.) */
    __HAL_RCC_XSPI2_FORCE_RESET();
    __HAL_RCC_XSPIM_FORCE_RESET();
    __HAL_RCC_XSPI2_RELEASE_RESET();
    __HAL_RCC_XSPIM_RELEASE_RESET();
    BSP_XSPI_NOR_Init_t init;
    init.InterfaceMode = BSP_XSPI_NOR_SPI_MODE;
    init.TransferRate = BSP_XSPI_NOR_STR_TRANSFER;
    const int32_t error = BSP_XSPI_NOR_Init(NOR_INSTANCE, &init);
    if (error != BSP_ERROR_NONE) {
        board_nor_init_failure = 100 - error;
        return -1;
    }
    const uint32_t kernel_hz = HAL_RCCEx_GetPeriphCLKFreq(RCC_PERIPHCLK_XSPI2);
    const uint32_t prescaler = kernel_hz <= NOR_MAX_HZ ? 0U : (kernel_hz + NOR_MAX_HZ - 1U) / NOR_MAX_HZ - 1U;
    if (HAL_XSPI_SetClockPrescaler(&hxspi_nor[NOR_INSTANCE], prescaler) != HAL_OK) {
        board_nor_init_failure = 200;
        return -1;
    }
    /* A flash that does not answer reads as zeros: check the manufacturer ID. */
    uint8_t id[6] = { 0 };
    if (BSP_XSPI_NOR_ReadID(NOR_INSTANCE, id) != BSP_ERROR_NONE || id[0] != MACRONIX_ID) {
        board_nor_init_failure = 300 + id[0];
        return -1;
    }
    g_started = 1;
    return 0;
}

int board_nor_erase_4k(uint32_t offset)
{
    if (BSP_XSPI_NOR_Erase_Block(NOR_INSTANCE, offset, BSP_XSPI_NOR_ERASE_4K) != BSP_ERROR_NONE) {
        return -1;
    }
    while (BSP_XSPI_NOR_GetStatus(NOR_INSTANCE) == BSP_ERROR_BUSY) {
    }
    return 0;
}

int board_nor_program(uint32_t offset, const uint8_t* data, uint32_t size)
{
    return BSP_XSPI_NOR_Write(NOR_INSTANCE, (uint8_t*)data, offset, size) == BSP_ERROR_NONE ? 0 : -1;
}

int board_nor_read(uint32_t offset, uint8_t* data, uint32_t size)
{
    return BSP_XSPI_NOR_Read(NOR_INSTANCE, data, offset, size) == BSP_ERROR_NONE ? 0 : -1;
}
