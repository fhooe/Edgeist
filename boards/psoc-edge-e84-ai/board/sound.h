/* PSOC Edge E84 AI Kit: the two digital (PDM) microphones as sound levels. Written by hand on the
 * PDL. Hardware abstraction, no Edgeist code. */
#ifndef BOARD_SOUND_H
#define BOARD_SOUND_H

#ifdef __cplusplus
extern "C" {
#endif

#define BOARD_SOUND_MICROPHONES 2U

/* Starts both microphones (PDM receivers 2 and 3, 16.3 kHz). 0, or -1 if the PDM block does not
 * start. */
int board_sound_start(void);

/* The level of each microphone since the last call, in dB relative to full scale (RMS; -120 for
 * silence or when no sample came). Returns the number of samples per microphone it covers. */
unsigned board_sound_levels(float level_db[BOARD_SOUND_MICROPHONES]);

#ifdef __cplusplus
}
#endif

#endif /* BOARD_SOUND_H */
