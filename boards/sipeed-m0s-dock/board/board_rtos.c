/* Sipeed M0S Dock: FreeRTOS for the firmware. Written by hand, after the same file of the PSOC Edge
 * E84 AI Kit (boards/psoc-edge-e84-ai/board/board_rtos.c).
 *
 * The reset code (startup/start.S) calls board_start() instead of main(): main() runs in a task of its
 * own, and the scheduler starts. Everything of the firmware, from board_init() on, runs in that task;
 * the USB console, lwIP and the WLAN driver add theirs. The stack of the reset code becomes the stack
 * of the interrupts (__freertos_irq_stack_top). Also here: the hooks of the kernel. */
#include <stdio.h>

#include "FreeRTOS.h"
#include "board_hal.h"
#include "task.h"

/* The stack of main(): the Edgeist application and its kernels run on it. */
#define MAIN_STACK_WORDS (32U * 1024U / sizeof(StackType_t))
#define MAIN_PRIORITY (tskIDLE_PRIORITY + 2U)

extern int main(void);

static StackType_t g_main_stack[MAIN_STACK_WORDS] __attribute__((aligned(16)));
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
    board_console_panic(what, __builtin_strlen(what));
    board_restart_after_fault();
}

void board_rtos_assert(const char* file, int line)
{
    char text[160];
    (void)snprintf(text, sizeof(text), "\r\n*** FreeRTOS assertion failed: %s:%d\r\n", file, line);
    stop(text);
}

void vApplicationStackOverflowHook(TaskHandle_t task, char* name);
void vApplicationStackOverflowHook(TaskHandle_t task, char* name)
{
    (void)task;
    char text[96];
    (void)snprintf(text, sizeof(text), "\r\n*** Stack overflow in task %s\r\n", name);
    stop(text);
}

void vApplicationMallocFailedHook(void);
void vApplicationMallocFailedHook(void)
{
    stop("\r\n*** FreeRTOS: out of heap\r\n");
}

void vApplicationGetIdleTaskMemory(StaticTask_t** task, StackType_t** stack, uint32_t* words);
void vApplicationGetIdleTaskMemory(StaticTask_t** task, StackType_t** stack, uint32_t* words)
{
    static StaticTask_t idle_task;
    static StackType_t idle_stack[configMINIMAL_STACK_SIZE];
    *task = &idle_task;
    *stack = idle_stack;
    *words = configMINIMAL_STACK_SIZE;
}

void vApplicationGetTimerTaskMemory(StaticTask_t** task, StackType_t** stack, uint32_t* words);
void vApplicationGetTimerTaskMemory(StaticTask_t** task, StackType_t** stack, uint32_t* words)
{
    static StaticTask_t timer_task;
    static StackType_t timer_stack[configTIMER_TASK_STACK_DEPTH];
    *task = &timer_task;
    *stack = timer_stack;
    *words = configTIMER_TASK_STACK_DEPTH;
}
