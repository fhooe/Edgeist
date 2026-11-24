/* PSOC Edge E84 AI Kit: the USB host (the USB-C port, high speed) on SEGGER's emUSB-Host, as
 * distributed by Infineon for this chip (drivers/emusb-host). Hardware abstraction, no Edgeist code. */
#ifndef BOARD_USB_HOST_H
#define BOARD_USB_HOST_H

#ifdef __cplusplus
extern "C" {
#endif

/* Starts the controller and the stack's two tasks (once; later calls do nothing). 0, or -1. */
int board_usb_host_start(void);

#ifdef __cplusplus
}
#endif

#endif /* BOARD_USB_HOST_H */
