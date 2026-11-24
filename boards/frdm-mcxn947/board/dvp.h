/* FRDM-MCXN947: the parallel camera interface (DVP) through the SmartDMA, for an OV7675 module
 * (Arducam 0.3 MP). Hardware abstraction, no Edgeist code. The functions follow
 * boards/psoc-edge-e84-ai/board/dvp.h.
 *
 * Wiring (NXP's "Ethernet and camera" variant, see the README: the camera's D0-D3 at J9 share
 * P1_4-P1_7 with the Ethernet PHY, so they come in on P3_0-P3_3 instead; solder jumpers SJ16 and
 * SJ26 on the camera side):
 *   D0 P3_0 (TP12), D1 P3_1 (TP31), D2 P3_2, D3 P3_3, D4 P3_4, D5 P3_5, D6 P1_10, D7 P1_11: SmartDMA
 *   inputs PIO0-PIO7 (ALT7); VSYNC P0_4, HSYNC (HREF) P0_11, PCLK P0_5: GPIO inputs routed to the
 *   SmartDMA by the INPUTMUX; XCLK P2_2 (CLKOUT); RESET P1_19 and PWDN P1_18 (GPIO outputs); the
 *   control bus LP_FLEXCOMM7 as I2C: SDA P3_8 (TP16), SCL P3_7 (TP18). */
#ifndef BOARD_DVP_H
#define BOARD_DVP_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Powers the camera (PWDN low, a reset pulse) and starts its clock XCLK: main clock 150 MHz / 12 =
 * 12.5 MHz on CLKOUT. After this the camera answers on its control bus. */
void board_dvp_power_on(void);

/* Stops capture and XCLK and puts the camera into power down. */
void board_dvp_power_off(void);

/* Starts the capture of frames of 320 x 240 pixels of 2 bytes (RGB565, QVGA: the only size of NXP's
 * camera firmware), which the camera sends with PCLK only during the pixels, HREF high during a line
 * and a VSYNC pulse before each frame. Two frame buffers from the heap (300 KiB). 0, or -1 for
 * another size or without memory. */
int board_dvp_start(unsigned width, unsigned height, unsigned bytes_per_pixel);

/* The newest complete frame, as soon as there is one newer than the one taken last; waits up to
 * timeout_ms for it. 1 with *pixels (kept until board_dvp_release()) and *sequence (1, 2, ...; frames
 * in between were dropped), 0 if none came in time. */
int board_dvp_take(const uint8_t** pixels, uint32_t timeout_ms, uint32_t* sequence);

/* Gives the frame of board_dvp_take() back. */
void board_dvp_release(void);

/* What the capture saw since board_dvp_start(), for the console when no frame comes. */
typedef struct {
    uint32_t interrupts; /* parts of 15 lines stored by the SmartDMA */
    uint32_t complete; /* frames with all 16 parts in order */
    uint32_t broken; /* frames with a part missing or out of order */
    uint32_t last_part; /* the number (0..15) the firmware gave the last part */
} board_dvp_stats_t;

void board_dvp_stats(board_dvp_stats_t* stats);

#ifdef __cplusplus
}
#endif

#endif /* BOARD_DVP_H */
