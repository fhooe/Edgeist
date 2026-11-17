/* Board services for the Edgeist application that are plain HAL/BSP calls. */
#include "edgeist_app.h"

#include "main.h"

void edgeist_console_init(void)
{
    COM_InitTypeDef config;
    config.BaudRate = 115200;
    config.WordLength = COM_WORDLENGTH_8B;
    config.StopBits = COM_STOPBITS_1;
    config.Parity = COM_PARITY_NONE;
    config.HwFlowCtl = COM_HWCONTROL_NONE;
    if (BSP_COM_Init(COM1, &config) != BSP_ERROR_NONE) {
        Error_Handler();
    }
    (void)BSP_COM_SelectLogPort(COM1);
    /* Unbuffered: every printf goes out at once and stdio needs no heap for a buffer. */
    setvbuf(stdout, NULL, _IONBF, 0);

    BSP_LED_Init(LED_GREEN);
    BSP_LED_Init(LED_YELLOW);
    BSP_LED_Init(LED_RED);
}

void edgeist_board_mac_address(uint8_t mac[6])
{
    /* FNV-1a over the three UID words. */
    const uint32_t uid[3] = { HAL_GetUIDw0(), HAL_GetUIDw1(), HAL_GetUIDw2() };
    uint32_t hash = 2166136261UL;
    for (unsigned word = 0; word < 3U; ++word) {
        for (unsigned shift = 0; shift < 32U; shift += 8U) {
            hash ^= (uid[word] >> shift) & 0xFFU;
            hash *= 16777619UL;
        }
    }
    mac[0] = 0x02; /* locally administered, unicast */
    mac[1] = 0xED;
    mac[2] = (uint8_t)(hash >> 24);
    mac[3] = (uint8_t)(hash >> 16);
    mac[4] = (uint8_t)(hash >> 8);
    mac[5] = (uint8_t)hash;
}
