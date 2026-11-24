/* PSOC Edge E84 AI Kit: what network/wlan.c needs of network/wlan_hal.c besides the HAL functions
 * the WHD calls by name. */
#ifndef WLAN_HAL_H
#define WLAN_HAL_H

#include <stdint.h>

#include "cyhal_gpio.h"

/* The pins in the encoding of wlan_hal.c (port << 8 | pin). */
#define WLAN_HAL_REG_ON ((cyhal_gpio_t)((11UL << 8U) | 4UL)) /* P11.4 */
#define WLAN_HAL_HOST_WAKE ((cyhal_gpio_t)((11UL << 8U) | 6UL)) /* P11.6 */
#define WLAN_HAL_IRQ_PRIORITY 5U

/* Switches the radio on, starts SDHC0 and enumerates the radio as SDIO card (its relative card
   address in *rca). 0 on success. */
int wlan_hal_start(uint32_t* rca);

/* Diagnostics: interrupt counters and the host-wake pin, on the console. */
void wlan_hal_report(void);

/* The base clock of SDHC0 in Hz. */
uint32_t wlan_hal_sdio_hz(void);

#endif /* WLAN_HAL_H */
