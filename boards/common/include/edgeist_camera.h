/* Camera of a board: hardware abstraction, no Edgeist code.
 *
 * A board with a camera implements these functions (the Raspberry Pi Zero W:
 * boards/common/drivers/rpicam, on the camera stack of Raspberry Pi OS); every other board links
 * boards/common/firmware/camera_none.c. The camera delivers frames all the time; board_camera_frame()
 * gives the newest one as 8-bit RGB, row by row from the top left, three bytes per pixel (red,
 * green, blue). The camera application of Edgeist (boards/common/app/app_camera.cpp,
 * EDGEIST_BOARD_APP=camera) turns them into the inputs of a model. */
#ifndef EDGEIST_CAMERA_H
#define EDGEIST_CAMERA_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Starts the camera for frames of width x height pixels at about `fps` frames per second: the
 * whole field of view of the sensor, scaled (and cut to the aspect ratio of the frame) by the
 * camera's own image processor. 0, or -1 if the board has no camera or it did not start (it says
 * why on the console). */
int board_camera_start(unsigned width, unsigned height, unsigned fps);

/* Copies the newest frame into rgb[0 .. width * height * 3 - 1] as soon as there is one newer than
 * the one returned last; waits up to timeout_ms for it. Returns 1 with a frame, 0 if none came in
 * time, -1 if the camera has stopped (it said why). *sequence gets the number of the frame since
 * board_camera_start() (1, 2, ...; frames in between were dropped). */
int board_camera_frame(uint8_t* rgb, uint32_t timeout_ms, uint32_t* sequence);

/* Stops the camera (nothing if it does not run). */
void board_camera_stop(void);

/* The camera's name, e.g. its sensor ("ov5647", "imx219"); "" if not known (yet). */
const char* board_camera_name(void);

#ifdef __cplusplus
}
#endif

#endif /* EDGEIST_CAMERA_H */
