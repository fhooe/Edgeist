/* The cores of an ESP32 for the kernels of the runtime, for the firmware's app_main (C):
 * boards/common/firmware/main_espidf.c. See second_core.hpp. */
#ifndef EDGEIST_PLATFORM_ESP32_KERNEL_CORES_H
#define EDGEIST_PLATFORM_ESP32_KERNEL_CORES_H

#ifdef __cplusplus
extern "C" {
#endif

/* Starts the helper of the kernels on the core the calling task does not run on and installs it
 * as the executor of parallel_for(). Call it once, from the task that runs the application,
 * before the runtime is used. Returns the cores the kernels use from then on: 2, or 1 on a chip
 * with one core or when the helper task could not be created. */
int edgeist_esp32_start_kernel_helper(void);

#ifdef __cplusplus
}
#endif

#endif
