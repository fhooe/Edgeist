/* The operating-system primitives of the socket services (edgeist_net_sockets.h) on POSIX threads:
 * the service task is a detached thread, the command queue a ring under a mutex. */
#define _GNU_SOURCE /* pthread_setname_np() */
#include <errno.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "edgeist_net_sockets.h"

typedef struct {
    void (*entry)(void* argument);
} start_t;

static void* run_services(void* argument)
{
    start_t start = *(start_t*)argument;
    free(argument);
    start.entry(NULL);
    return NULL;
}

int edgeist_net_os_start_services(void (*entry)(void* argument))
{
    start_t* start = malloc(sizeof(*start));
    if (start == NULL) {
        return -1;
    }
    start->entry = entry;
    pthread_attr_t attributes;
    pthread_attr_init(&attributes);
    pthread_attr_setdetachstate(&attributes, PTHREAD_CREATE_DETACHED);
    pthread_t thread;
    const int result = pthread_create(&thread, &attributes, run_services, start);
    pthread_attr_destroy(&attributes);
    if (result != 0) {
        free(start);
        return -1;
    }
    (void)pthread_setname_np(thread, "edgeist_net");
    return 0;
}

void* edgeist_net_os_mutex(void)
{
    pthread_mutex_t* mutex = malloc(sizeof(*mutex));
    if (mutex != NULL && pthread_mutex_init(mutex, NULL) != 0) {
        free(mutex);
        mutex = NULL;
    }
    return mutex;
}

void edgeist_net_os_lock(void* mutex)
{
    (void)pthread_mutex_lock((pthread_mutex_t*)mutex);
}

void edgeist_net_os_unlock(void* mutex)
{
    (void)pthread_mutex_unlock((pthread_mutex_t*)mutex);
}

typedef struct {
    pthread_mutex_t lock;
    unsigned count; /* places */
    unsigned head; /* the oldest item */
    unsigned used;
    size_t item_bytes;
    unsigned char items[];
} queue_t;

void* edgeist_net_os_queue(unsigned count, size_t item_bytes)
{
    if (count == 0U || item_bytes == 0U) {
        return NULL;
    }
    queue_t* queue = malloc(sizeof(queue_t) + (size_t)count * item_bytes);
    if (queue == NULL) {
        return NULL;
    }
    if (pthread_mutex_init(&queue->lock, NULL) != 0) {
        free(queue);
        return NULL;
    }
    queue->count = count;
    queue->head = 0U;
    queue->used = 0U;
    queue->item_bytes = item_bytes;
    return queue;
}

int edgeist_net_os_send(void* handle, const void* item)
{
    queue_t* queue = (queue_t*)handle;
    pthread_mutex_lock(&queue->lock);
    const int queued = queue->used < queue->count;
    if (queued) {
        const unsigned tail = (queue->head + queue->used) % queue->count;
        memcpy(queue->items + (size_t)tail * queue->item_bytes, item, queue->item_bytes);
        ++queue->used;
    }
    pthread_mutex_unlock(&queue->lock);
    return queued;
}

int edgeist_net_os_receive(void* handle, void* item)
{
    queue_t* queue = (queue_t*)handle;
    pthread_mutex_lock(&queue->lock);
    const int taken = queue->used > 0U;
    if (taken) {
        memcpy(item, queue->items + (size_t)queue->head * queue->item_bytes, queue->item_bytes);
        queue->head = (queue->head + 1U) % queue->count;
        --queue->used;
    }
    pthread_mutex_unlock(&queue->lock);
    return taken;
}

void edgeist_net_os_sleep(unsigned ms)
{
    if (ms == 0U) {
        ms = 1U;
    }
    struct timespec rest = { (time_t)(ms / 1000U), (long)(ms % 1000U) * 1000000L };
    while (nanosleep(&rest, &rest) != 0 && errno == EINTR) {
    }
}
