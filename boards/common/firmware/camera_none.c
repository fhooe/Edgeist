/* edgeist_camera.h for a board without a camera. Linked by every board that does not bring its own
 * implementation (EdgeistFirmware.cmake: CAMERA_SOURCES). */
#include <stdio.h>

#include "edgeist_camera.h"

int board_camera_start(unsigned width, unsigned height, unsigned fps)
{
    (void)width;
    (void)height;
    (void)fps;
    printf("Camera: this board has none\r\n");
    return -1;
}

int board_camera_frame(uint8_t* rgb, uint32_t timeout_ms, uint32_t* sequence)
{
    (void)rgb;
    (void)timeout_ms;
    (void)sequence;
    return -1;
}

void board_camera_stop(void)
{
}

const char* board_camera_name(void)
{
    return "";
}
