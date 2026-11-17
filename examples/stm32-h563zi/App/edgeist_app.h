/* C interface between the CubeMX-generated board code (Core/) and the Edgeist
   application (App/). */
#ifndef EDGEIST_APP_H
#define EDGEIST_APP_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ST-LINK virtual COM port (USART3, 115200 8N1) as stdout. */
void edgeist_console_init(void);

/* Fills in a locally administered unicast MAC address derived from the 96-bit device UID. */
void edgeist_board_mac_address(uint8_t mac[6]);

/* The application. Called once from main() after the peripherals and lwIP are set up. */
void edgeist_app_run(void);

/* One pass of the network stack (Core/Src/lwip.c). */
void edgeist_network_poll(void);
/* 1 once the link is up and the interface has an address. */
int edgeist_network_ready(void);

/* Flash ECC part of the NMI handler (platform/stm32h5). Returns 1 if it handled the NMI. */
int stm32h5_flash_nmi_handler(void);

#ifdef __cplusplus
}
#endif

#endif /* EDGEIST_APP_H */
