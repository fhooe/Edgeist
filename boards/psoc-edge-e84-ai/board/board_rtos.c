/* PSOC Edge E84 AI Kit: FreeRTOS for the firmware. Written by hand.
 *
 * The reset handler (startup/startup_cm55.c) calls board_start() instead of main(): main() runs in
 * a task with its stack in the DTCM, and the scheduler starts. Everything of the firmware, from
 * board_init() on, runs in that task; the WLAN driver adds its threads. The main stack (MSP) is
 * left to the interrupts. Also here: the kernel's hooks and the lock that makes newlib's malloc
 * usable from several tasks. */
#include <stdio.h>

#include "FreeRTOS.h"
#include "board_hal.h"
#include "task.h"

#define MAIN_STACK_WORDS (64U * 1024U / sizeof(StackType_t)) /* 64 KiB: the application runs on it */
#define MAIN_PRIORITY (tskIDLE_PRIORITY + 2U)

extern int main(void);

static StackType_t g_main_stack[MAIN_STACK_WORDS] __attribute__((section(".dtcm_bss"), aligned(8)));
static StaticTask_t g_main_task;

static void main_task(void* argument)
{
    (void)argument;
    (void)main();
    vTaskDelete(NULL);
}

void board_start(void)
{
    (void)xTaskCreateStatic(main_task, "main", MAIN_STACK_WORDS, NULL, MAIN_PRIORITY, g_main_stack, &g_main_task);
    vTaskStartScheduler();
    for (;;) {
    }
}

/* --- Kernel hooks ------------------------------------------------------------------------------- */
static void stop(const char* what)
{
    taskDISABLE_INTERRUPTS();
    board_console_write(what, __builtin_strlen(what));
    for (;;) {
    }
}

void board_rtos_assert(const char* file, int line)
{
    char text[160];
    (void)snprintf(text, sizeof(text), "\r\nFreeRTOS assertion failed: %s:%d\r\n", file, line);
    stop(text);
}

void vApplicationStackOverflowHook(TaskHandle_t task, char* name)
{
    (void)task;
    char text[96];
    (void)snprintf(text, sizeof(text), "\r\nStack overflow in task %s\r\n", name);
    stop(text);
}

void vApplicationMallocFailedHook(void)
{
    stop("\r\nFreeRTOS: out of heap\r\n");
}

void vApplicationGetIdleTaskMemory(StaticTask_t** task, StackType_t** stack, uint32_t* words)
{
    static StaticTask_t idle_task;
    static StackType_t idle_stack[configMINIMAL_STACK_SIZE];
    *task = &idle_task;
    *stack = idle_stack;
    *words = configMINIMAL_STACK_SIZE;
}

void vApplicationGetTimerTaskMemory(StaticTask_t** task, StackType_t** stack, uint32_t* words)
{
    static StaticTask_t timer_task;
    static StackType_t timer_stack[configTIMER_TASK_STACK_DEPTH];
    *task = &timer_task;
    *stack = timer_stack;
    *words = configTIMER_TASK_STACK_DEPTH;
}

/* --- newlib's malloc from several tasks ---------------------------------------------------------- */
struct _reent;
void __malloc_lock(struct _reent* reent)
{
    (void)reent;
    if (xTaskGetSchedulerState() != taskSCHEDULER_NOT_STARTED) {
        vTaskSuspendAll();
    }
}

void __malloc_unlock(struct _reent* reent)
{
    (void)reent;
    if (xTaskGetSchedulerState() != taskSCHEDULER_NOT_STARTED) {
        (void)xTaskResumeAll();
    }
}
