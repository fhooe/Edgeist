/* Sipeed M0S Dock: configuration of CherryUSB 1.6.1 (Bouffalo SDK 2.3.39's copy) for the USB serial
 * console (board/usb_console.c). Written by hand: CherryUSB's template with these changes, as in
 * Bouffalo's own console (bsp/common/usb_app/usb_config.h): no debug output, high speed, transfer
 * buffers 32-byte aligned (cache lines) in uncached RAM (the controller's DMA does not see the data
 * cache), the device's descriptors through callbacks. The template's host settings stay: the BL616's
 * USB driver (LHAL bflb_usb_v2.c) has a host side, which this firmware does not use. */
#ifndef BOARD_USB_CONFIG_H
#define BOARD_USB_CONFIG_H

#define CONFIG_USB_DBG_LEVEL (-1)
#include "cherryusb_config_template.h"

#undef CONFIG_USB_PRINTF
#define CONFIG_USB_PRINTF(...) ((void)0)
#undef CONFIG_USB_PRINTF_COLOR_ENABLE

#undef CONFIG_USB_ALIGN_SIZE
#define CONFIG_USB_ALIGN_SIZE 32
#undef USB_NOCACHE_RAM_SECTION
#define USB_NOCACHE_RAM_SECTION __attribute__((section(".nocache_noinit_ram")))

#define CONFIG_USB_HS
#ifndef CONFIG_USB_EHCI_HCOR_RESERVED_DISABLE
#define CONFIG_USB_EHCI_HCOR_RESERVED_DISABLE
#endif

#endif /* BOARD_USB_CONFIG_H */
