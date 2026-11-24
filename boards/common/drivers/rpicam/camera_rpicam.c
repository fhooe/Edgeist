/* edgeist_camera.h on the camera stack of Raspberry Pi OS (libcamera): a Raspberry Pi with a camera
 * module on its CSI connector (the Raspberry Pi Zero W). Hardware abstraction, no Edgeist code.
 *
 * The frames come from rpicam-vid, the video program of rpicam-apps (part of Raspberry Pi OS Lite),
 * as a child process: raw YUV 4:2:0 frames (codec yuv420) of the requested size on its standard
 * output, one after the other, which a reader thread takes in; the newest complete frame is kept.
 * The image processor of the GPU scales the sensor's image, so the ARM core only moves the bytes
 * through the pipe, and a low frame rate costs little. board_camera_frame() converts the newest
 * frame to RGB only when the application asks for one, in integers, with the colour space that
 * libcamera reports for the stream ("configuring streams: (0) 384x288-YUV420/sYCC" in its log):
 * sYCC (BT.601 with full range, what rpicam-vid chose for 384 x 288 on the Raspberry Pi Zero W),
 * Smpte170m (BT.601, limited range) or Rec709 (limited range); until the line has come, sYCC.
 *
 * Frame sizes: the width a multiple of 128 and the height even, so that the planes of a frame have
 * no padding (the image processor aligns its lines); 384 x 288 has the 4:3 aspect of the sensors.
 * The sensor's name comes from libcamera's log on rpicam-vid's error output; warnings and errors of
 * that log go to the console with "Camera:" in front. The environment variable EDGEIST_CAMERA_PROGRAM
 * names another program with rpicam-vid's arguments and output, for tests on the PC
 * (fake_rpicam_vid.py next to this file). */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "edgeist_camera.h"

#define CAMERA_PROGRAM "rpicam-vid"

typedef struct {
    pid_t pid;
    int frames_fd; /* rpicam-vid's standard output */
    int log_fd; /* its error output */
    unsigned width;
    unsigned height;
    size_t frame_bytes;
    uint8_t* newest; /* the newest complete frame */
    uint8_t* filling; /* the frame the reader fills */
    pthread_mutex_t lock;
    pthread_cond_t arrived;
    uint32_t sequence; /* number of the newest complete frame, 0: none yet */
    uint32_t delivered; /* number of the frame board_camera_frame() returned last */
    int stopped; /* the reader saw the end of the stream */
    int threads; /* reader and log thread run */
    pthread_t reader;
    pthread_t logger;
    char name[32];
    atomic_int name_ready; /* the log thread has written name (release), board_camera_name() reads it (acquire) */
    atomic_int colour_space; /* colour_space_t, set by the log thread */
} camera_t;

typedef enum {
    COLOUR_UNKNOWN = -1, /* not yet in the log */
    COLOUR_SYCC = 0, /* BT.601, full range (JPEG) */
    COLOUR_SMPTE170M = 1, /* BT.601, limited range */
    COLOUR_REC709 = 2, /* BT.709, limited range */
} colour_space_t;

static camera_t g_camera = {
    .pid = -1,
    .frames_fd = -1,
    .log_fd = -1,
    .lock = PTHREAD_MUTEX_INITIALIZER,
    .arrived = PTHREAD_COND_INITIALIZER,
};

/* --- Threads -------------------------------------------------------------------------------------------- */

static void* read_frames(void* argument)
{
    (void)argument;
    for (;;) {
        size_t got = 0U;
        while (got < g_camera.frame_bytes) {
            const ssize_t received = read(g_camera.frames_fd, g_camera.filling + got, g_camera.frame_bytes - got);
            if (received > 0) {
                got += (size_t)received;
            } else if (received < 0 && errno == EINTR) {
                continue;
            } else {
                break;
            }
        }
        pthread_mutex_lock(&g_camera.lock);
        if (got < g_camera.frame_bytes) {
            g_camera.stopped = 1;
            pthread_cond_broadcast(&g_camera.arrived);
            pthread_mutex_unlock(&g_camera.lock);
            return NULL;
        }
        uint8_t* const done = g_camera.filling;
        g_camera.filling = g_camera.newest;
        g_camera.newest = done;
        ++g_camera.sequence;
        pthread_cond_broadcast(&g_camera.arrived);
        pthread_mutex_unlock(&g_camera.lock);
    }
}

/* The colour space of the stream from "configuring streams: (0) 384x288-YUV420/sYCC ...". */
static void colour_space_of(const char* line)
{
    const char* format = strstr(line, "YUV420/");
    if (strstr(line, "configuring streams") == NULL || format == NULL) {
        return;
    }
    format += strlen("YUV420/");
    int space = COLOUR_SYCC;
    if (strncmp(format, "Smpte170m", 9) == 0) {
        space = COLOUR_SMPTE170M;
    } else if (strncmp(format, "Rec709", 6) == 0) {
        space = COLOUR_REC709;
    } else if (strncmp(format, "sYCC", 4) != 0 && strncmp(format, "Jpeg", 4) != 0) {
        printf("Camera: unknown colour space \"%.24s\", taken as sYCC\r\n", format);
    }
    /* Under the lock: board_camera_frame() may wait for it with the first frame. */
    pthread_mutex_lock(&g_camera.lock);
    atomic_store(&g_camera.colour_space, space);
    pthread_cond_broadcast(&g_camera.arrived);
    pthread_mutex_unlock(&g_camera.lock);
    const size_t length = strcspn(format, " )");
    printf("Camera: colour space %.*s\r\n", (int)(length < 24U ? length : 24U), format);
}

/* One line of libcamera's and rpicam-vid's log: the sensor's name from "Registered camera
 * /base/.../ov5647@36 to Unicam device ...", the colour space of the stream, warnings and errors
 * to the console. */
static void log_line(char* line)
{
    colour_space_of(line);
    const char* registered = strstr(line, "Registered camera ");
    if (registered != NULL && !atomic_load_explicit(&g_camera.name_ready, memory_order_acquire)) {
        const char* path = registered + strlen("Registered camera ");
        const char* end = strchr(path, ' ');
        const char* last = path;
        for (const char* c = path; *c != '\0' && c != end; ++c) {
            if (*c == '/') {
                last = c + 1;
            }
        }
        size_t length = strcspn(last, "@ ");
        if (length >= sizeof(g_camera.name)) {
            length = sizeof(g_camera.name) - 1U;
        }
        memcpy(g_camera.name, last, length);
        g_camera.name[length] = '\0';
        atomic_store_explicit(&g_camera.name_ready, 1, memory_order_release);
        printf("Camera: %s\r\n", g_camera.name);
    }
    /* libcamera's warnings and errors ("[time] [thread]  WARN ...") and rpicam-vid's ("ERROR: ...");
       its other lines (mode selection, frame statistics) are not for the console. */
    if (strstr(line, " WARN ") != NULL || strstr(line, " ERROR ") != NULL || strncmp(line, "ERROR", 5) == 0) {
        printf("Camera: %s\r\n", line);
    }
}

static void* read_log(void* argument)
{
    (void)argument;
    FILE* log = fdopen(g_camera.log_fd, "r");
    if (log == NULL) {
        return NULL;
    }
    char line[512];
    while (fgets(line, sizeof(line), log) != NULL) {
        line[strcspn(line, "\r\n")] = '\0';
        log_line(line);
    }
    fclose(log); /* closes log_fd */
    g_camera.log_fd = -1;
    return NULL;
}

/* --- edgeist_camera.h ---------------------------------------------------------------------------------- */

int board_camera_start(unsigned width, unsigned height, unsigned fps)
{
    if (g_camera.pid > 0) {
        printf("Camera: already started\r\n");
        return -1;
    }
    if (width == 0U || height == 0U || width % 128U != 0U || height % 2U != 0U || fps == 0U) {
        printf("Camera: %ux%u at %u fps: the width must be a multiple of 128, the height even\r\n", width, height, fps);
        return -1;
    }
    g_camera.width = width;
    g_camera.height = height;
    g_camera.frame_bytes = (size_t)width * height + 2U * ((size_t)width / 2U) * (height / 2U);
    g_camera.newest = malloc(g_camera.frame_bytes);
    g_camera.filling = malloc(g_camera.frame_bytes);
    if (g_camera.newest == NULL || g_camera.filling == NULL) {
        board_camera_stop();
        return -1;
    }
    int frames[2];
    int log[2];
    if (pipe2(frames, O_CLOEXEC) != 0) {
        board_camera_stop();
        return -1;
    }
    if (pipe2(log, O_CLOEXEC) != 0) {
        close(frames[0]);
        close(frames[1]);
        board_camera_stop();
        return -1;
    }
    char size_w[16];
    char size_h[16];
    char rate[16];
    snprintf(size_w, sizeof(size_w), "%u", width);
    snprintf(size_h, sizeof(size_h), "%u", height);
    snprintf(rate, sizeof(rate), "%u", fps);
    const char* program = getenv("EDGEIST_CAMERA_PROGRAM");
    if (program == NULL || program[0] == '\0') {
        program = CAMERA_PROGRAM;
    }
    char* const arguments[] = { (char*)program, "--nopreview", "--timeout", "0", "--codec", "yuv420", "--width", size_w, "--height", size_h,
        "--framerate", rate, "--flush", "--verbose", "1", "--output", "-", NULL }; /* verbose 0 silences libcamera's log as well */
    /* The child ends with this program (PR_SET_PDEATHSIG), also when it is killed: a camera program
       that has no frames to write would otherwise never notice and keep the camera. A pipe that
       closes at exec says whether exec worked (nothing comes) or not (its errno). */
    int status_pipe[2];
    if (pipe2(status_pipe, O_CLOEXEC) != 0) {
        close(frames[0]);
        close(frames[1]);
        close(log[0]);
        close(log[1]);
        board_camera_stop();
        return -1;
    }
    const pid_t parent = getpid();
    const pid_t pid = fork();
    if (pid == 0) {
        /* The child: only async-signal-safe calls until exec. */
        (void)prctl(PR_SET_PDEATHSIG, SIGTERM);
        if (getppid() != parent) {
            _exit(127);
        }
        (void)signal(SIGPIPE, SIG_DFL); /* the firmware ignores it (linux_board_init()); exec would keep that */
        (void)dup2(frames[1], STDOUT_FILENO);
        (void)dup2(log[1], STDERR_FILENO);
        execvp(program, arguments);
        const int error = errno;
        (void)write(status_pipe[1], &error, sizeof(error));
        _exit(127);
    }
    close(status_pipe[1]);
    close(frames[1]);
    close(log[1]);
    int spawned = pid < 0 ? errno : 0;
    if (pid > 0) {
        int error = 0;
        ssize_t got;
        do {
            got = read(status_pipe[0], &error, sizeof(error));
        } while (got < 0 && errno == EINTR);
        if (got == (ssize_t)sizeof(error)) {
            spawned = error;
            (void)waitpid(pid, NULL, 0);
        }
    }
    close(status_pipe[0]);
    if (spawned != 0) {
        printf("Camera: cannot start %s: %s\r\n", program, strerror(spawned));
        close(frames[0]);
        close(log[0]);
        board_camera_stop();
        return -1;
    }
    g_camera.pid = pid;
    g_camera.frames_fd = frames[0];
    g_camera.log_fd = log[0];
    g_camera.sequence = 0U;
    g_camera.delivered = 0U;
    g_camera.stopped = 0;
    atomic_store(&g_camera.colour_space, COLOUR_UNKNOWN);
    if (pthread_create(&g_camera.reader, NULL, read_frames, NULL) != 0) {
        board_camera_stop();
        return -1;
    }
    if (pthread_create(&g_camera.logger, NULL, read_log, NULL) != 0) {
        g_camera.threads = 1;
        board_camera_stop();
        return -1;
    }
    (void)pthread_setname_np(g_camera.reader, "edgeist_camera");
    g_camera.threads = 2;
    printf("Camera: %s, %ux%u at %u frames per second\r\n", program, width, height, fps);
    return 0;
}

static uint8_t clamp_shift(int value)
{
    if (value < 0) {
        return 0U;
    }
    value >>= 8;
    return value > 255 ? 255U : (uint8_t)value;
}

/* YUV to RGB in integers, the coefficients times 256: full range (sYCC) R = Y + 1.402 (V - 128),
 * G = Y - 0.344 (U - 128) - 0.714 (V - 128), B = Y + 1.772 (U - 128); limited range BT.601
 * R = 1.164 (Y - 16) + 1.596 (V - 128), ... and BT.709 R = 1.164 (Y - 16) + 1.793 (V - 128), .... */
static void convert(const uint8_t* yuv, uint8_t* rgb)
{
    const unsigned width = g_camera.width;
    const unsigned height = g_camera.height;
    int luma_gain = 256, luma_offset = 0, rv = 359, gu = 88, gv = 183, bu = 454; /* sYCC, also when not known */
    const int space = atomic_load(&g_camera.colour_space);
    if (space == COLOUR_SMPTE170M) {
        luma_gain = 298, luma_offset = 16, rv = 409, gu = 100, gv = 208, bu = 516;
    } else if (space == COLOUR_REC709) {
        luma_gain = 298, luma_offset = 16, rv = 459, gu = 55, gv = 136, bu = 541;
    }
    const uint8_t* plane_u = yuv + (size_t)width * height;
    const uint8_t* plane_v = plane_u + ((size_t)width / 2U) * (height / 2U);
    for (unsigned y = 0; y < height; ++y) {
        const uint8_t* row_y = yuv + (size_t)y * width;
        const uint8_t* row_u = plane_u + (size_t)(y / 2U) * (width / 2U);
        const uint8_t* row_v = plane_v + (size_t)(y / 2U) * (width / 2U);
        uint8_t* out = rgb + (size_t)y * width * 3U;
        for (unsigned x = 0; x < width; ++x) {
            const int c = luma_gain * ((int)row_y[x] - luma_offset) + 128;
            const int d = (int)row_u[x / 2U] - 128;
            const int e = (int)row_v[x / 2U] - 128;
            out[0] = clamp_shift(c + rv * e);
            out[1] = clamp_shift(c - gu * d - gv * e);
            out[2] = clamp_shift(c + bu * d);
            out += 3;
        }
    }
}

int board_camera_frame(uint8_t* rgb, uint32_t timeout_ms, uint32_t* sequence)
{
    if (g_camera.pid <= 0) {
        return -1;
    }
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += (time_t)(timeout_ms / 1000U);
    deadline.tv_nsec += (long)(timeout_ms % 1000U) * 1000000L;
    if (deadline.tv_nsec >= 1000000000L) {
        deadline.tv_sec += 1;
        deadline.tv_nsec -= 1000000000L;
    }
    pthread_mutex_lock(&g_camera.lock);
    /* A frame, and the colour space of the stream: libcamera logs it before the first frame, but the
       log has a thread of its own. Without it after a second, the frame is taken as sYCC. */
    struct timespec colour_deadline;
    clock_gettime(CLOCK_REALTIME, &colour_deadline);
    colour_deadline.tv_sec += 1;
    while ((g_camera.sequence == g_camera.delivered || atomic_load(&g_camera.colour_space) == COLOUR_UNKNOWN) && !g_camera.stopped) {
        const int waited = pthread_cond_timedwait(&g_camera.arrived, &g_camera.lock,
            g_camera.sequence != g_camera.delivered && colour_deadline.tv_sec < deadline.tv_sec ? &colour_deadline : &deadline);
        if (waited == ETIMEDOUT) {
            break;
        }
    }
    int result = 0;
    if (g_camera.sequence != g_camera.delivered) {
        /* Converted under the lock: the reader fills the other buffer meanwhile and waits only if
           it finishes a frame before the conversion does. */
        convert(g_camera.newest, rgb);
        g_camera.delivered = g_camera.sequence;
        if (sequence != NULL) {
            *sequence = g_camera.sequence;
        }
        result = 1;
    } else if (g_camera.stopped) {
        result = -1;
    }
    pthread_mutex_unlock(&g_camera.lock);
    if (result < 0) {
        int status = 0;
        if (waitpid(g_camera.pid, &status, WNOHANG) == g_camera.pid) {
            printf("Camera: the camera program ended (%s %d)\r\n", WIFEXITED(status) ? "exit code" : "signal",
                WIFEXITED(status) ? WEXITSTATUS(status) : WTERMSIG(status));
            g_camera.pid = -1;
        }
    }
    return result;
}

void board_camera_stop(void)
{
    if (g_camera.pid > 0) {
        (void)kill(g_camera.pid, SIGTERM);
        int status = 0;
        (void)waitpid(g_camera.pid, &status, 0);
        g_camera.pid = -1;
    }
    if (g_camera.threads >= 1) {
        (void)pthread_join(g_camera.reader, NULL);
    }
    if (g_camera.threads >= 2) {
        (void)pthread_join(g_camera.logger, NULL);
    }
    g_camera.threads = 0;
    if (g_camera.frames_fd >= 0) {
        close(g_camera.frames_fd);
        g_camera.frames_fd = -1;
    }
    if (g_camera.log_fd >= 0) {
        close(g_camera.log_fd);
        g_camera.log_fd = -1;
    }
    free(g_camera.newest);
    free(g_camera.filling);
    g_camera.newest = NULL;
    g_camera.filling = NULL;
}

const char* board_camera_name(void)
{
    return atomic_load_explicit(&g_camera.name_ready, memory_order_acquire) ? g_camera.name : "";
}
