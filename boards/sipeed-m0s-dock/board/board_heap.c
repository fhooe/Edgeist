/* Sipeed M0S Dock: Bouffalo's heap interface (components/mm/mm.h: kmalloc(), kfree(), ...) on
 * Picolibc's malloc. Written by hand.
 *
 * Bouffalo's code allocates through kmalloc(): FreeRTOS's heap_3 of the SDK, the WLAN driver's OS
 * adapter (rtos_malloc(), platform_malloc()). The SDK backs it with TLSF heaps of its own; here
 * everything comes from the one heap of the firmware, Picolibc's malloc between __heap_start and
 * __heap_end (startup/sipeed_m0s_dock.ld), so that the application's memory figures cover all of it.
 * Alignment and zeroing follow the flags. A request for the WRAM heap (MM_FLAG_HEAP_WRAM_0: buffers the
 * WLAN MAC reads by DMA, uncached) is served from the WRAM behind the MAC's own buffers; such blocks are
 * allocated once by the driver and never freed, so a pointer that only moves forward does. */
#include <malloc.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h> /* sbrk */

#include "FreeRTOS.h"
#include "bouffalo_config.h" /* IS_ENABLED() for mm.h */
#include "mm.h"
#include "task.h"

extern uint8_t _heap_wifi_start[];
extern uint8_t _heap_wifi_size[];
static uintptr_t g_wram_next;

static size_t alignment_of(uint32_t flags)
{
    const uint32_t code = (flags & MM_FLAG_ALIGN_MASK) >> MM_FLAG_ALIGN_SHIFT;
    return code == 0U ? sizeof(void*) : (size_t)1U << (code + 1U); /* 1: 4 bytes ... 7: 256 bytes */
}

static int in_wram(const void* ptr)
{
    const uintptr_t start = (uintptr_t)_heap_wifi_start;
    return (uintptr_t)ptr >= start && (uintptr_t)ptr < start + (uintptr_t)_heap_wifi_size;
}

static void* wram_alloc(size_t size, size_t align)
{
    void* result = NULL;
    vTaskSuspendAll();
    if (g_wram_next == 0U) {
        g_wram_next = (uintptr_t)_heap_wifi_start;
    }
    const uintptr_t start = (g_wram_next + align - 1U) & ~(uintptr_t)(align - 1U);
    if (start + size <= (uintptr_t)_heap_wifi_start + (uintptr_t)_heap_wifi_size) {
        g_wram_next = start + size;
        result = (void*)start;
    }
    (void)xTaskResumeAll();
    return result;
}

void* kmalloc(size_t size, uint32_t flags)
{
    const size_t align = alignment_of(flags);
    void* ptr;
    if ((flags & MM_FLAG_HEAP_MASK) == MM_FLAG_HEAP_WRAM_0) {
        ptr = wram_alloc(size, align);
    } else if (align > sizeof(void*)) {
        ptr = memalign(align, size);
    } else {
        ptr = malloc(size);
    }
    if (ptr != NULL && (flags & MM_FLAG_PROP_ZERO) != 0U) {
        memset(ptr, 0, size);
    }
    return ptr;
}

void kfree(void* ptr)
{
    if (ptr != NULL && !in_wram(ptr)) {
        free(ptr);
    }
}

void* krealloc(void* ptr, size_t newsize)
{
    if (in_wram(ptr)) {
        return NULL; /* WRAM blocks do not move */
    }
    return realloc(ptr, newsize);
}

void* kmemalign(size_t size, size_t align)
{
    return memalign(align, size);
}

size_t kmalloc_size(void* ptr)
{
    return in_wram(ptr) ? 0U : malloc_usable_size(ptr);
}

/* Free bytes: what the heap holds free plus what it has not taken from the RAM yet. */
size_t kfree_size(uint32_t heap_id)
{
    if (heap_id == MM_HEAP_WRAM_0) {
        const uintptr_t next = g_wram_next != 0U ? g_wram_next : (uintptr_t)_heap_wifi_start;
        return (uintptr_t)_heap_wifi_start + (uintptr_t)_heap_wifi_size - next;
    }
    extern char __heap_end[];
    const struct mallinfo info = mallinfo();
    void* top = sbrk(0);
    const size_t untouched = top == (void*)-1 ? 0U : (size_t)(__heap_end - (char*)top);
    return info.fordblks + untouched;
}

size_t kmax_free_size(uint32_t heap_id)
{
    return kfree_size(heap_id);
}

/* The low-water mark is not tracked: the current figure. */
size_t kmin_free_size(void)
{
    return kfree_size(0U);
}

size_t kmin_free_size_reset(void)
{
    return kfree_size(0U);
}
