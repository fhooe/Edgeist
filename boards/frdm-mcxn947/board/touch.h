/* FRDM-MCXN947: the touch pad of the board (E1, P1_3) on the touch sensing input TSI0, channel 3,
 * in self-capacitance mode. Hardware abstraction, no Edgeist code. */
#ifndef BOARD_TOUCH_H
#define BOARD_TOUCH_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Clock, pin and TSI0; the baseline from the first scans (the pad must not be touched meanwhile).
 * 0, or -1 if the TSI does not finish its scans. *baseline gets the untouched counter value. */
int board_touch_start(uint32_t* baseline);

/* One scan: *delta gets how far the counter is below the baseline (about 25 counts with a finger on
 * the pad, 0 without). The baseline follows slow drift while the pad is not touched. 0, or -1 if
 * the scan does not finish. */
int board_touch_read(int32_t* delta);

#ifdef __cplusplus
}
#endif

#endif /* BOARD_TOUCH_H */
