/* PSOC Edge E84 AI Kit: a USB camera (USB video class, UVC) at the USB-C port, behind board/camera.c.
 * Hardware abstraction, no Edgeist code. Written by hand on emUSB-Host's video class.
 *
 * uvc_camera_start() starts the USB host, waits for a camera, picks its uncompressed format
 * (YUY2; there is no JPEG decoder for MJPEG), the smallest frame size that covers the requested one
 * (or the largest there is) and the frame interval nearest to the requested rate, and opens the
 * stream. The stack hands the data of the stream to on_data() in pieces (payload headers already
 * removed), the end of each frame marked; the pieces go into one of two frame buffers in the
 * SoCMEM. A complete frame becomes the newest one; uvc_camera_frame() takes it (the other buffer
 * fills meanwhile; a frame that completes while the newest is being taken is dropped), converts
 * YUY2 to RGB (ITU-R BT.601, video range) and scales it to the requested size, cut from the middle
 * to its aspect ratio (nearest pixel). */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "FreeRTOS.h"
#include "USBH.h"
#include "USBH_VIDEO.h"
#include "camera_uvc.h"
#include "semphr.h"
#include "task.h"
#include "usb_host.h"

#define MAX_FRAME_BYTES (640U * 480U * 2U)
#define ATTACH_TIMEOUT_MS 10000U
#define MAX_FORMATS 8U

static uint8_t* g_buffers[2]; /* two frames, from the heap (SoCMEM) once the size is known */
static USBH_NOTIFICATION_HOOK g_hook;
static SemaphoreHandle_t g_attached;
static SemaphoreHandle_t g_frame_ready;
static volatile int g_device_index = -1;
static USBH_VIDEO_DEVICE_HANDLE g_device;
static USBH_VIDEO_STREAM_HANDLE g_stream;
static unsigned g_camera_width;
static unsigned g_camera_height;
static uint32_t g_frame_bytes;
static unsigned g_out_width;
static unsigned g_out_height;
static char g_name[24];
/* Filled by on_data() (the stack's task), taken by uvc_camera_frame() (the main task). */
static volatile unsigned g_writing; /* buffer being filled */
static volatile uint32_t g_filled; /* its bytes so far */
static volatile int g_newest = -1; /* buffer of the newest complete frame, -1: none */
static volatile int g_taking = -1; /* buffer being converted, -1: none */
static volatile uint32_t g_sequence; /* frames completed */
static uint32_t g_returned; /* sequence of the frame returned last */
static volatile int g_failed;

static void on_video_event(void* context, U8 index, USBH_DEVICE_EVENT event)
{
    (void)context;
    if (event == USBH_DEVICE_EVENT_ADD) {
        g_device_index = index;
        (void)xSemaphoreGive(g_attached);
    } else if (event == USBH_DEVICE_EVENT_REMOVE && index == (U8)g_device_index) {
        g_device_index = -1;
        g_failed = 1;
        (void)xSemaphoreGive(g_frame_ready);
    }
}

static void on_data(USBH_VIDEO_DEVICE_HANDLE device, USBH_VIDEO_STREAM_HANDLE stream, USBH_STATUS status, const U8* data, unsigned bytes, U32 flags,
    void* context)
{
    (void)device;
    (void)context;
    if (status == USBH_STATUS_SUCCESS) {
        const uint32_t room = g_frame_bytes - g_filled;
        const uint32_t take = bytes < room ? bytes : room;
        memcpy(&g_buffers[g_writing][g_filled], data, take);
        g_filled = g_filled + take;
        if ((flags & USBH_UVC_END_OF_FRAME) != 0U) {
            if (g_filled == g_frame_bytes) {
                taskENTER_CRITICAL();
                const unsigned other = g_writing ^ 1U;
                if (g_taking != (int)other) {
                    g_newest = (int)g_writing;
                    g_writing = other;
                    g_sequence = g_sequence + 1U;
                }
                taskEXIT_CRITICAL();
                (void)xSemaphoreGive(g_frame_ready);
            }
            g_filled = 0;
        }
    } else if (status != USBH_STATUS_PENDING) {
        g_failed = 1;
        (void)xSemaphoreGive(g_frame_ready);
    }
    (void)USBH_VIDEO_Ack(stream);
}

/* The uncompressed format YUY2: its GUID begins with the four letters. */
static int is_yuy2(const USBH_VIDEO_FORMAT_INFO* format)
{
    return format->FormatType == USBH_VIDEO_VS_FORMAT_UNCOMPRESSED && memcmp(format->u.UncompressedFormat.guidFormat, "YUY2", 4U) == 0;
}

int uvc_camera_start(unsigned width, unsigned height, unsigned fps)
{
    g_out_width = width;
    g_out_height = height;
    if (g_attached == NULL) {
        g_attached = xSemaphoreCreateBinary();
        g_frame_ready = xSemaphoreCreateBinary();
    }
    if (g_attached == NULL || g_frame_ready == NULL || board_usb_host_start() != 0 || USBH_VIDEO_Init() != USBH_STATUS_SUCCESS) {
        printf("Camera: the USB host does not start\r\n");
        return -1;
    }
    (void)USBH_VIDEO_AddNotification(&g_hook, on_video_event, NULL);
    printf("Camera: waiting for a USB camera (UVC) at the USB-C port\r\n");
    if (g_device_index < 0 && xSemaphoreTake(g_attached, pdMS_TO_TICKS(ATTACH_TIMEOUT_MS)) != pdTRUE) {
        printf("Camera: no USB camera within %u s\r\n", ATTACH_TIMEOUT_MS / 1000U);
        return -1;
    }
    if (USBH_VIDEO_Open((unsigned)g_device_index, &g_device) != USBH_STATUS_SUCCESS) {
        printf("Camera: the camera does not open\r\n");
        return -1;
    }
    USBH_VIDEO_INTERFACE_INFO interface;
    USBH_VIDEO_INPUT_HEADER_INFO header;
    (void)USBH_VIDEO_GetInterfaceInfo(g_device, &interface);
    (void)snprintf(g_name, sizeof(g_name), "uvc-%04x:%04x", interface.VendorId, interface.ProductId);
    if (USBH_VIDEO_GetInputHeader(g_device, &header) != USBH_STATUS_SUCCESS) {
        printf("Camera: %s has no video stream\r\n", g_name);
        return -1;
    }
    /* The YUY2 frame size: the smallest that covers width x height, else the largest. */
    int best_format = -1;
    int best_frame = -1;
    USBH_VIDEO_FRAME_INFO best = { 0 };
    for (unsigned f = 0; f < header.bNumFormats && f < MAX_FORMATS; ++f) {
        USBH_VIDEO_FORMAT_INFO format;
        if (USBH_VIDEO_GetFormatInfo(g_device, f, &format) != USBH_STATUS_SUCCESS) {
            continue;
        }
        const unsigned frames = format.FormatType == USBH_VIDEO_VS_FORMAT_MJPEG ? format.u.MJPEG_Format.bNumFrameDescriptors
                                                                                : format.u.UncompressedFormat.bNumFrameDescriptors;
        printf("Camera: format %u: %s, %u sizes:", f, is_yuy2(&format) ? "YUY2" : (format.FormatType == USBH_VIDEO_VS_FORMAT_MJPEG ? "MJPEG" : "other"), frames);
        for (unsigned i = 0; i < frames; ++i) {
            USBH_VIDEO_FRAME_INFO frame;
            if (USBH_VIDEO_GetFrameInfo(g_device, f, i, &frame) != USBH_STATUS_SUCCESS) {
                continue;
            }
            printf(" %ux%u", frame.wWidth, frame.wHeight);
            const uint32_t bytes = (uint32_t)frame.wWidth * frame.wHeight * 2U;
            if (!is_yuy2(&format) || bytes > MAX_FRAME_BYTES) {
                continue;
            }
            const int covers = frame.wWidth >= width && frame.wHeight >= height;
            const int best_covers = best_frame >= 0 && best.wWidth >= width && best.wHeight >= height;
            const uint32_t area = (uint32_t)frame.wWidth * frame.wHeight;
            const uint32_t best_area = (uint32_t)best.wWidth * best.wHeight;
            if (best_frame < 0 || (covers && (!best_covers || area < best_area)) || (!covers && !best_covers && area > best_area)) {
                best_format = (int)f;
                best_frame = (int)i;
                best = frame;
            }
        }
        printf("\r\n");
    }
    if (best_frame < 0) {
        printf("Camera: %s offers no uncompressed (YUY2) frames up to 640x480\r\n", g_name);
        return -1;
    }
    /* The frame interval (100 ns units) nearest to 1/fps. */
    const uint32_t wanted = 10000000U / (fps > 0U ? fps : 1U);
    unsigned interval_index = 0;
    uint32_t interval = best.dwDefaultFrameInterval;
    if (best.bFrameIntervalType > 0U) {
        uint32_t nearest = 0xFFFFFFFFU;
        for (unsigned i = 0; i < best.bFrameIntervalType && i < USBH_VIDEO_MAX_FRAME_INTERVALS; ++i) {
            const uint32_t candidate = best.u.dwFrameInterval[i];
            const uint32_t distance = candidate > wanted ? candidate - wanted : wanted - candidate;
            if (distance < nearest) {
                nearest = distance;
                interval_index = i;
                interval = candidate;
            }
        }
    }
    g_camera_width = best.wWidth;
    g_camera_height = best.wHeight;
    g_frame_bytes = (uint32_t)g_camera_width * g_camera_height * 2U;
    for (unsigned i = 0; i < 2U; ++i) {
        free(g_buffers[i]);
        g_buffers[i] = (uint8_t*)malloc(g_frame_bytes);
        if (g_buffers[i] == NULL) {
            printf("Camera: no memory for two frames of %lu bytes\r\n", (unsigned long)g_frame_bytes);
            return -1;
        }
    }
    g_writing = 0;
    g_filled = 0;
    g_newest = -1;
    g_taking = -1;
    g_sequence = 0;
    g_returned = 0;
    g_failed = 0;
    USBH_VIDEO_STREAM_CONFIG config;
    memset(&config, 0, sizeof(config));
    config.FormatIdx = (U8)best_format;
    config.FrameIdx = (U8)best_frame;
    config.FrameIntervalIdx = (U8)interval_index;
    config.IntervalValue = interval;
    config.pfDataCallback = on_data;
    const USBH_STATUS opened = USBH_VIDEO_OpenStream(g_device, &config, &g_stream);
    if (opened != USBH_STATUS_SUCCESS) {
        printf("Camera: %s: the stream %ux%u does not open (%s)\r\n", g_name, g_camera_width, g_camera_height, USBH_GetStatusStr(opened));
        return -1;
    }
    printf("Camera: %s (%s speed): YUY2 %ux%u, %lu.%lu frames/s, scaled to %ux%u\r\n", g_name,
        interface.Speed == USBH_HIGH_SPEED ? "high" : "full", g_camera_width, g_camera_height, (unsigned long)(100000000U / interval / 10U),
        (unsigned long)(100000000U / interval % 10U), width, height);
    return 0;
}

static uint8_t clamp(int value)
{
    return (uint8_t)(value < 0 ? 0 : (value > 255 ? 255 : value));
}

int uvc_camera_frame(uint8_t* rgb, uint32_t timeout_ms, uint32_t* sequence)
{
    const TickType_t start = xTaskGetTickCount();
    uint32_t taken = 0;
    for (;;) {
        if (g_failed) {
            printf("Camera: the stream stopped (camera removed or transfer error)\r\n");
            return -1;
        }
        taskENTER_CRITICAL();
        const int newest = g_newest;
        const uint32_t frames = g_sequence;
        const int fresh = newest >= 0 && frames != g_returned;
        if (fresh) {
            g_taking = newest;
            taken = frames;
        }
        taskEXIT_CRITICAL();
        if (fresh) {
            break;
        }
        const TickType_t waited = xTaskGetTickCount() - start;
        if (waited >= pdMS_TO_TICKS(timeout_ms)) {
            return 0;
        }
        (void)xSemaphoreTake(g_frame_ready, pdMS_TO_TICKS(timeout_ms) - waited);
    }
    const uint8_t* yuy2 = g_buffers[g_taking];
    /* The part of the camera frame with the aspect ratio of the output, from the middle. */
    unsigned crop_width = g_camera_width;
    unsigned crop_height = g_camera_height;
    if ((uint32_t)g_camera_width * g_out_height > (uint32_t)g_out_width * g_camera_height) {
        crop_width = (unsigned)((uint32_t)g_camera_height * g_out_width / g_out_height);
    } else {
        crop_height = (unsigned)((uint32_t)g_camera_width * g_out_height / g_out_width);
    }
    const unsigned x0 = (g_camera_width - crop_width) / 2U;
    const unsigned y0 = (g_camera_height - crop_height) / 2U;
    for (unsigned y = 0; y < g_out_height; ++y) {
        const unsigned sy = y0 + y * crop_height / g_out_height;
        const uint8_t* row = &yuy2[(uint32_t)sy * g_camera_width * 2U];
        uint8_t* out = &rgb[(uint32_t)y * g_out_width * 3U];
        for (unsigned x = 0; x < g_out_width; ++x) {
            const unsigned sx = x0 + x * crop_width / g_out_width;
            const uint8_t* pair = &row[(sx & ~1U) * 2U]; /* Y0 U Y1 V */
            const int c = (int)pair[(sx & 1U) * 2U] - 16;
            const int d = (int)pair[1] - 128;
            const int e = (int)pair[3] - 128;
            out[3U * x] = clamp((298 * c + 409 * e + 128) >> 8);
            out[3U * x + 1U] = clamp((298 * c - 100 * d - 208 * e + 128) >> 8);
            out[3U * x + 2U] = clamp((298 * c + 516 * d + 128) >> 8);
        }
    }
    taskENTER_CRITICAL();
    g_taking = -1;
    taskEXIT_CRITICAL();
    g_returned = taken;
    if (sequence != NULL) {
        *sequence = g_returned;
    }
    return 1;
}

void uvc_camera_stop(void)
{
    if (g_stream != NULL) {
        (void)USBH_VIDEO_CloseStream(g_stream);
        g_stream = NULL;
    }
    if (g_device != NULL) {
        USBH_VIDEO_Close(g_device);
        g_device = NULL;
    }
}

const char* uvc_camera_name(void)
{
    return g_name;
}
