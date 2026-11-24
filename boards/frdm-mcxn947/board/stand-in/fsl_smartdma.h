/* Stand-in for fsl_smartdma.h of the MCUXpresso SDK (drivers/smartdma), whose driver this board does
 * not use: only what drivers/mcuxsdk/smartdma/fsl_smartdma_fw.c needs from it. That file holds NXP's
 * SmartDMA firmware and defines SMARTDMA_IRQHandler(), which calls SMARTDMA_HandleIRQ(); board/dvp.c
 * implements it. Written by hand; only fsl_smartdma_fw.c sees this directory. */
#ifndef FSL_SMARTDMA_H_
#define FSL_SMARTDMA_H_

#include "fsl_smartdma_fw.h"

#ifdef __cplusplus
extern "C" {
#endif

/* The SmartDMA interrupt: the firmware has stored a part of a frame (board/dvp.c). */
void SMARTDMA_HandleIRQ(void);

#ifdef __cplusplus
}
#endif

#endif /* FSL_SMARTDMA_H_ */
