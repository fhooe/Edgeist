/* PSOC Edge E84 AI Kit: the power policy that the system code of Infineon's BSP
 * (drivers/TARGET_KIT_PSE84_AI/system_edge.c) reads under this name. Written by hand, not by the
 * Device Configurator: Edgeist keeps every power domain it uses on (no low-power modes). */
#ifndef CYCFG_SYSTEM_H
#define CYCFG_SYSTEM_H

#include "cy_syspm_ppu.h"

#define CY_CFG_PWR_PPU_PD1 PPU_V1_MODE_ON /* the application domain: Cortex-M55, NPU, SoCMEM */
#define CY_CFG_PWR_PPU_APPCPUSS PPU_V1_MODE_ON
#define CY_CFG_PWR_PPU_APPCPU PPU_V1_MODE_ON /* the Cortex-M55 itself */
#define CY_CFG_PWR_PPU_SOCMEM PPU_V1_MODE_ON
#define CY_CFG_PWR_PPU_U55 PPU_V1_MODE_ON /* the Ethos-U55 NPU, when it is enabled */

#endif /* CYCFG_SYSTEM_H */
