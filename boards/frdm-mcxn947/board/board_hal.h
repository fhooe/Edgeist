/* Vendor SDK (MCUXpresso) of the FRDM-MCXN947, for the files in boards/frdm-mcxn947. */
#ifndef BOARD_HAL_H
#define BOARD_HAL_H

#include "fsl_clock.h"
#include "fsl_device_registers.h"
#include "fsl_gpio.h"
#include "fsl_port.h"
#include "fsl_reset.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Sets one pin of a PORT: mux (0 = GPIO), input buffer on, no pull, fast slew rate. */
void board_pin_mux(PORT_Type* port, uint32_t pin, uint32_t mux);

#ifdef __cplusplus
}
#endif

#endif /* BOARD_HAL_H */
