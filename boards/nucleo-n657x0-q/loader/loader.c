/* NUCLEO-N657X0-Q boot loader: the first-stage boot loader (FSBL) that the boot ROM starts in
 * boot from flash (BOOT0 1-2, BOOT1 1-2).
 *
 * The boot ROM copies only a signed FSBL of limited size into AXISRAM2 (0x34180400) and starts
 * it. The Edgeist firmware is larger (train_compare: about 800 KiB) and is linked to run from
 * AXISRAM1, exactly as in development boot. This loader therefore copies the firmware image
 * from the external NOR flash into AXISRAM1 and starts it; the firmware itself is unchanged.
 *
 * Flash layout (tools/n6_flash.sh writes it):
 *   0x00000000  this loader, with the header of ST's signing tool
 *   0x00100000  firmware image: header (n6_image_header_t) + binary of the CODE region
 *   0x03FE0000  checkpoint slots of the firmware
 *
 * The loader runs on the reset clock (HSI 64 MHz) with the caches off; the firmware sets up
 * everything itself. On a bad image (magic, size or CRC) the red LED blinks. */
#include <stdint.h>
#include <string.h>

#include "edgeist/platform/stm32n6/nor_port.h"
#include "stm32n6xx_hal.h"

#define IMAGE_OFFSET 0x00100000U
#define IMAGE_MAGIC 0x41474445U /* "EDGA" */
#define LOAD_ADDRESS 0x34000000U
#define LOAD_LIMIT (1024U * 1024U) /* AXISRAM1: the CODE region of the firmware */

typedef struct {
    uint32_t magic;
    uint32_t size; /* bytes of the binary that follows */
    uint32_t crc32; /* of the binary */
    uint32_t load_address; /* where it runs: LOAD_ADDRESS */
} n6_image_header_t;

static uint32_t crc32_update(uint32_t crc, const uint8_t* data, uint32_t size)
{
    crc = ~crc;
    for (uint32_t i = 0; i < size; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1) ^ (0xEDB88320U & (0U - (crc & 1U)));
        }
    }
    return ~crc;
}

static void fail(void)
{
    __HAL_RCC_GPIOG_CLK_ENABLE();
    GPIO_InitTypeDef pin = { 0 };
    pin.Pin = GPIO_PIN_10; /* red LED, active low */
    pin.Mode = GPIO_MODE_OUTPUT_PP;
    HAL_GPIO_Init(GPIOG, &pin);
    for (;;) {
        HAL_GPIO_TogglePin(GPIOG, GPIO_PIN_10);
        HAL_Delay(200);
    }
}

static void start(uint32_t address)
{
    const uint32_t* vectors = (const uint32_t*)address;
    __disable_irq();
    SysTick->CTRL = 0U;
    for (uint32_t i = 0; i < sizeof(NVIC->ICER) / sizeof(NVIC->ICER[0]); ++i) {
        NVIC->ICER[i] = 0xFFFFFFFFU;
        NVIC->ICPR[i] = 0xFFFFFFFFU;
    }
    SCB->VTOR = address;
    __set_MSPLIM(0U);
    __set_MSP(vectors[0]);
    __DSB();
    __ISB();
    __enable_irq();
    ((void (*)(void))vectors[1])();
}

int main(void)
{
    HAL_Init();
    if (board_nor_init() != 0) {
        fail();
    }
    n6_image_header_t header;
    if (board_nor_read(IMAGE_OFFSET, (uint8_t*)&header, sizeof(header)) != 0 || header.magic != IMAGE_MAGIC || header.size == 0U
        || header.size > LOAD_LIMIT || header.load_address != LOAD_ADDRESS) {
        fail();
    }
    if (board_nor_read(IMAGE_OFFSET + sizeof(header), (uint8_t*)LOAD_ADDRESS, header.size) != 0) {
        fail();
    }
    if (crc32_update(0U, (const uint8_t*)LOAD_ADDRESS, header.size) != header.crc32) {
        fail();
    }
    start(LOAD_ADDRESS);
    return 0;
}

void SysTick_Handler(void)
{
    HAL_IncTick();
}

void HardFault_Handler(void)
{
    for (;;) {
    }
}
