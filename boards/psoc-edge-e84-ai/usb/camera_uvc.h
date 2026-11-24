/* PSOC Edge E84 AI Kit: a USB camera (UVC) at the USB-C port, one of the two cameras of
 * board/camera.c. The functions are those of edgeist_camera.h. Hardware abstraction, no Edgeist
 * code. */
#ifndef CAMERA_UVC_H
#define CAMERA_UVC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int uvc_camera_start(unsigned width, unsigned height, unsigned fps);
int uvc_camera_frame(uint8_t* rgb, uint32_t timeout_ms, uint32_t* sequence);
void uvc_camera_stop(void);
const char* uvc_camera_name(void);

#ifdef __cplusplus
}
#endif

#endif /* CAMERA_UVC_H */
