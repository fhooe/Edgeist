/* PSOC Edge E84 AI Kit: stand-in for the ModusToolbox HAL header that emUSB-Host's RTOS layer
 * (drivers/emusb-host/OS/usbh_os_abs_rtos.c) includes for its critical sections, the only part of
 * the HAL it uses. The firmware has no ModusToolbox HAL; these two functions are the PDL's.
 * Written by hand. */
#ifndef BOARD_MTB_HAL_STAND_IN_H
#define BOARD_MTB_HAL_STAND_IN_H

#include <stdint.h>

#include "cy_syslib.h"

static inline uint32_t mtb_hal_system_critical_section_enter(void)
{
    return Cy_SysLib_EnterCriticalSection();
}

static inline void mtb_hal_system_critical_section_exit(uint32_t state)
{
    Cy_SysLib_ExitCriticalSection(state);
}

#endif /* BOARD_MTB_HAL_STAND_IN_H */
