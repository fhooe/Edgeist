/* PSOC Edge E84 AI Kit: the 60 GHz radar BGT60TR13C as two sensor values. Written by hand on the
 * PDL and Infineon's driver core (boards/common/drivers/bgt60trxx/infineon). Hardware abstraction,
 * no Edgeist code. */
#ifndef BOARD_RADAR_H
#define BOARD_RADAR_H

#ifdef __cplusplus
extern "C" {
#endif

/* Resets and configures the radar and starts its first frame. 0, or -1 if it does not answer. */
int board_radar_start(void);

/* The result of the last complete frame: the distance of the strongest reflection in metres and
 * the change of the range profile since the frame before, in dB (movement in front of the board);
 * then starts the next frame. 1 with new values, 0 if the frame is not done yet (values unchanged),
 * -1 on a bus error. */
int board_radar_poll(float* distance_m, float* motion_db);

#ifdef __cplusplus
}
#endif

#endif /* BOARD_RADAR_H */
