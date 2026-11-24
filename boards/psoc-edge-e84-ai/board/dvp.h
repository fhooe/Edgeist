/* PSOC Edge E84 AI Kit: the camera connector with its parallel interface (DVP), for a camera of 8
 * data bits such as the OV7675 module. Written by hand on the PDL. Hardware abstraction, no Edgeist
 * code.
 *
 * Signals (the kit's BSP): D0 to D7 on P16.0 to P16.7, PCLK P11.1, VSYNC P17.2, HREF P17.3, XCLK
 * P17.4 (out), RESET P17.5 (out, low active), PWDN P17.7 (out, high active); the camera's control
 * bus is BOARD_I2C_CAMERA (board_i2c.h). */
#ifndef BOARD_DVP_H
#define BOARD_DVP_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Powers the camera (PWDN low, a reset pulse) and starts its clock XCLK, 12.0 MHz. After this the
 * camera answers on its control bus. */
void board_dvp_power_on(void);

/* Stops capture and XCLK and puts the camera into power down. */
void board_dvp_power_off(void);

/* Starts the capture of frames of `width` x `height` pixels of `bytes_per_pixel` bytes, which the
 * camera sends with PCLK only during the pixels (every edge one byte), HREF high during a line and
 * a VSYNC pulse before each frame. Two frame buffers from the heap. 0, or -1 without memory. */
int board_dvp_start(unsigned width, unsigned height, unsigned bytes_per_pixel);

/* The newest complete frame, as soon as there is one newer than the one taken last; waits up to
 * timeout_ms for it. 1 with *pixels (kept until board_dvp_release()) and *sequence (1, 2, ...; frames
 * in between were dropped), 0 if none came in time. */
int board_dvp_take(const uint8_t** pixels, uint32_t timeout_ms, uint32_t* sequence);

/* Gives the frame of board_dvp_take() back. */
void board_dvp_release(void);

/* What the capture saw since board_dvp_start(), for the console when no frame comes. */
typedef struct {
    uint32_t vsyncs; /* frames begun */
    uint32_t complete; /* frames with every line whole */
    uint32_t broken; /* frames with a missing or short line */
    uint32_t lines; /* lines of the last frame that ended */
    uint32_t dma_status; /* the DMA channel's last cause (cy_en_dma_intr_cause_t) */
} board_dvp_stats_t;

void board_dvp_stats(board_dvp_stats_t* stats);

#ifdef __cplusplus
}
#endif

#endif /* BOARD_DVP_H */
