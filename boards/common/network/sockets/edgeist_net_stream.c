/* The stream of edgeist_net.h (edgeist_net_stream_open(), _clients(), _send()) on the sockets of the
 * backend's IP stack: the same on ESP-IDF, the ESP8266 RTOS SDK and Linux.
 *
 * A task of its own (a thread on Linux) listens on the TCP port, takes up to
 * EDGEIST_NET_STREAM_CLIENTS clients and never waits for one: select() tells which client can take
 * bytes, and each send() gives its socket what the socket takes at once. edgeist_net_stream_send()
 * copies a message into one block of memory with a reference count and makes it the newest; the
 * task hands the newest message to every client that has finished its last one (within
 * STREAM_WAIT_MS), and a message is freed once it is no longer the newest and no client sends it.
 * So a client that connects gets the newest message at once, and a client that reads slowly
 * finishes the message it has begun and then takes the newest, skipping those in between. What a
 * client sends is read and dropped; a client that closes its end, or whose connection fails, is
 * closed.
 *
 * Memory: the newest message and at most one per client. A message of the camera application is a
 * frame of 224 x 224 pixels, 150 KB: a board for that has megabytes (Linux). Where the copy does not
 * fit, edgeist_net_stream_send() drops the message. */
#include <errno.h>
#include <netinet/in.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include "edgeist_net.h"
#include "edgeist_net_sockets.h"

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0 /* lwIP raises no signal anyway */
#endif

#define STREAM_WAIT_MS 50 /* the longest a new message waits for the task */
#define STREAM_NAME_BYTES 16U
#define STREAM_BACKLOG 4 /* connections that wait for the task; it takes one per pass */

typedef struct {
    unsigned references; /* the clients that send it, and one while it is the newest */
    uint32_t number; /* 1, 2, ... in the order of edgeist_net_stream_send(); 0 stands for none */
    size_t length;
    uint8_t bytes[];
} message_t;

typedef struct {
    int fd; /* -1: a free place */
    message_t* message; /* the message being sent; NULL: none */
    size_t sent; /* its bytes sent so far */
    uint32_t last; /* the number of the last message taken; 0: none yet */
} client_t;

typedef struct {
    void* lock; /* the newest message, the reference counts and `connected` */
    int listener;
    uint16_t port;
    char name[STREAM_NAME_BYTES];
    message_t* newest;
    uint32_t numbers;
    unsigned connected;
    client_t clients[EDGEIST_NET_STREAM_CLIENTS]; /* the stream task's alone */
} stream_t;

/* Set once by edgeist_net_stream_open() when the stream runs (release); the services task reads it
 * for the announcement (acquire). With the builtins of GCC and clang: the ESP8266 RTOS SDK compiles C
 * as gnu99, which has no _Atomic. */
static stream_t* g_stream;
/* The stream for its task, written before the task is made. */
static stream_t* g_starting;

static stream_t* stream(void)
{
    return __atomic_load_n(&g_stream, __ATOMIC_ACQUIRE);
}

/* --- Messages and clients (in the stream task) --------------------------------------------------------- */

/* With the lock held. */
static void release(message_t* message)
{
    if (message != NULL && --message->references == 0U) {
        free(message);
    }
}

static void drop(stream_t* s, client_t* client)
{
    close(client->fd);
    client->fd = -1;
    edgeist_net_os_lock(s->lock);
    release(client->message);
    --s->connected;
    edgeist_net_os_unlock(s->lock);
    client->message = NULL;
    client->sent = 0U;
}

static void accept_client(stream_t* s)
{
    const int fd = accept(s->listener, NULL, NULL);
    if (fd < 0) {
        return;
    }
    for (unsigned k = 0; k < EDGEIST_NET_STREAM_CLIENTS; ++k) {
        client_t* client = &s->clients[k];
        if (client->fd < 0) {
            client->fd = fd;
            client->message = NULL;
            client->sent = 0U;
            client->last = 0U;
            edgeist_net_os_lock(s->lock);
            ++s->connected;
            edgeist_net_os_unlock(s->lock);
            return;
        }
    }
    close(fd); /* all places taken: the client sees its connection closed */
}

/* Reads and drops what a client sent; 0 if it closed its end or the connection failed. */
static int drain(int fd)
{
    uint8_t scratch[64];
    const ssize_t received = recv(fd, scratch, sizeof(scratch), MSG_DONTWAIT);
    return received > 0 || (received < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR));
}

/* One send() of what the client's socket takes now. */
static void send_more(stream_t* s, client_t* client)
{
    message_t* message = client->message;
    const ssize_t sent = send(client->fd, message->bytes + client->sent, message->length - client->sent, MSG_DONTWAIT | MSG_NOSIGNAL);
    if (sent < 0) {
        if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
            drop(s, client);
        }
        return;
    }
    client->sent += (size_t)sent;
    if (client->sent == message->length) {
        edgeist_net_os_lock(s->lock);
        release(message);
        edgeist_net_os_unlock(s->lock);
        client->message = NULL;
        client->sent = 0U;
    }
}

static void stream_task(void* argument)
{
    (void)argument;
    stream_t* s = g_starting;
    for (;;) {
        fd_set readable;
        fd_set writable;
        FD_ZERO(&readable);
        FD_ZERO(&writable);
        FD_SET(s->listener, &readable);
        int highest = s->listener;
        edgeist_net_os_lock(s->lock);
        for (unsigned k = 0; k < EDGEIST_NET_STREAM_CLIENTS; ++k) {
            client_t* client = &s->clients[k];
            if (client->fd < 0) {
                continue;
            }
            /* A client that has finished its last message takes the newest, if that is another. */
            if (client->message == NULL && s->newest != NULL && s->newest->number != client->last) {
                client->message = s->newest;
                ++client->message->references;
                client->sent = 0U;
                client->last = client->message->number;
            }
            FD_SET(client->fd, &readable);
            if (client->message != NULL) {
                FD_SET(client->fd, &writable);
            }
            if (client->fd > highest) {
                highest = client->fd;
            }
        }
        edgeist_net_os_unlock(s->lock);
        struct timeval timeout = { 0, STREAM_WAIT_MS * 1000 };
        if (select(highest + 1, &readable, &writable, NULL, &timeout) <= 0) {
            continue;
        }
        for (unsigned k = 0; k < EDGEIST_NET_STREAM_CLIENTS; ++k) {
            client_t* client = &s->clients[k];
            if (client->fd >= 0 && FD_ISSET(client->fd, &readable) && !drain(client->fd)) {
                drop(s, client);
            }
            if (client->fd >= 0 && client->message != NULL && FD_ISSET(client->fd, &writable)) {
                send_more(s, client);
            }
        }
        if (FD_ISSET(s->listener, &readable)) {
            accept_client(s);
        }
    }
}

/* --- edgeist_net.h ------------------------------------------------------------------------------------------- */

static void copy_name(char target[STREAM_NAME_BYTES], const char* name)
{
    size_t used = 0;
    for (const char* c = name != NULL ? name : ""; *c != '\0' && used + 1U < STREAM_NAME_BYTES; ++c) {
        const char ch = *c;
        if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '-' || ch == '_') {
            target[used++] = ch;
        }
    }
    target[used] = '\0';
    if (used == 0U) {
        memcpy(target, "stream", sizeof("stream"));
    }
}

int edgeist_net_stream_open(const char* name, uint16_t port)
{
    const stream_t* open = stream();
    if (open != NULL) {
        return open->port == port ? 0 : -1;
    }
    if (port == 0U) {
        return -1;
    }
    stream_t* s = calloc(1U, sizeof(*s));
    if (s == NULL) {
        return -1;
    }
    s->lock = edgeist_net_os_mutex(); /* the seam has no way back: a failed open below keeps it */
    s->listener = socket(AF_INET, SOCK_STREAM, 0);
    int ok = s->lock != NULL && s->listener >= 0;
    if (ok) {
        const int one = 1;
        (void)setsockopt(s->listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in address;
        memset(&address, 0, sizeof(address));
        address.sin_family = AF_INET;
        address.sin_port = htons(port);
        address.sin_addr.s_addr = htonl(INADDR_ANY);
        ok = bind(s->listener, (const struct sockaddr*)&address, sizeof(address)) == 0 && listen(s->listener, STREAM_BACKLOG) == 0;
    }
    if (ok) {
        for (unsigned k = 0; k < EDGEIST_NET_STREAM_CLIENTS; ++k) {
            s->clients[k].fd = -1;
        }
        s->port = port;
        copy_name(s->name, name);
        g_starting = s;
        ok = edgeist_net_os_start_services(stream_task) == 0;
    }
    if (!ok) {
        printf("Network: the stream port %u cannot be opened\r\n", (unsigned)port);
        if (s->listener >= 0) {
            close(s->listener);
        }
        free(s);
        return -1;
    }
    __atomic_store_n(&g_stream, s, __ATOMIC_RELEASE);
    printf("Network: stream \"%s\" on TCP port %u\r\n", s->name, (unsigned)port);
    return 0;
}

unsigned edgeist_net_stream_clients(void)
{
    stream_t* s = stream();
    if (s == NULL) {
        return 0U;
    }
    edgeist_net_os_lock(s->lock);
    const unsigned connected = s->connected;
    edgeist_net_os_unlock(s->lock);
    return connected;
}

unsigned edgeist_net_stream_send(const void* head, size_t head_length, const void* body, size_t body_length)
{
    stream_t* s = stream();
    const size_t limit = SIZE_MAX - sizeof(message_t);
    if (s == NULL || body_length > limit || head_length > limit - body_length || head_length + body_length == 0U) {
        return 0U;
    }
    message_t* message = malloc(sizeof(message_t) + head_length + body_length);
    if (message == NULL) {
        return 0U;
    }
    if (head_length > 0U) {
        memcpy(message->bytes, head, head_length);
    }
    if (body_length > 0U) {
        memcpy(message->bytes + head_length, body, body_length);
    }
    message->length = head_length + body_length;
    message->references = 1U; /* the newest */
    edgeist_net_os_lock(s->lock);
    message->number = ++s->numbers;
    if (message->number == 0U) {
        message->number = ++s->numbers;
    }
    message_t* older = s->newest;
    s->newest = message;
    release(older);
    const unsigned connected = s->connected;
    edgeist_net_os_unlock(s->lock);
    return connected;
}

void edgeist_net_stream_describe(char* text, size_t size)
{
    if (size == 0U) {
        return;
    }
    text[0] = '\0';
    const stream_t* s = stream();
    if (s != NULL) {
        snprintf(text, size, " stream=%s:%u", s->name, (unsigned)s->port);
    }
}
