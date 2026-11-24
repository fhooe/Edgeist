/* POSIX networking headers for the socket backends of the network layer on Bouffalo's lwIP
 * (boards/common/network/bouffalo): Picolibc has no networking headers, lwIP has the socket API.
 * Every POSIX networking header of this directory includes this one.
 *
 * - The calls: lwIP 2.1.2 maps socket(), send(), close() and the rest onto its own functions with
 *   function-like macros (LWIP_COMPAT_SOCKETS and LWIP_POSIX_SOCKETS_IO_NAMES, its defaults, which
 *   Bouffalo's lwipopts.h keeps). Such a macro takes every "send(" of a translation unit, also the
 *   members of that name of the cluster transport (posix_tcp.cpp). This header replaces the macros with
 *   functions: inline ones here for the calls Picolibc does not declare, real ones for read(),
 *   write(), close() and fcntl(), which Picolibc declares (unistd.h, fcntl.h): ../edgeist_net_posix.c.
 *   select() stays lwIP's macro (Picolibc declares it too; no Edgeist code has a member of that name).
 * - The order: Picolibc's headers come first. lwIP then takes their fd_set, struct timeval and fcntl
 *   values (it defines its own only where none are there), and a later inclusion of them, which finds
 *   them included already, cannot meet lwIP's macros.
 * - errno: Bouffalo's lwipopts.h defines it as (*__errno()), the function through which Bouffalo's code
 *   reads Picolibc's thread-local errno (the board provides it: sipeed-m0s-dock/startup/syscalls.c).
 *   Here, around lwIP's headers, errno is Picolibc's again, the same int: in C++ a declaration of
 *   __errno() by Picolibc would clash with lwipopts.h's, which has C++ linkage there. */
#ifndef EDGEIST_BOUFFALO_NETINET_IN_H
#define EDGEIST_BOUFFALO_NETINET_IN_H

#include <errno.h>
#include <fcntl.h>
#include <sys/select.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>

#undef errno /* lwipopts.h defines it */
#include "lwip/inet.h"
#include "lwip/sockets.h"
#undef errno
#define errno errno /* as Picolibc's errno.h has it */

#undef accept
#undef bind
#undef shutdown
#undef getpeername
#undef getsockname
#undef setsockopt
#undef getsockopt
#undef connect
#undef listen
#undef recv
#undef recvmsg
#undef recvfrom
#undef send
#undef sendmsg
#undef sendto
#undef socket
#undef poll
#undef inet_ntop
#undef inet_pton
#undef read
#undef readv
#undef write
#undef writev
#undef close
#undef fcntl
#undef ioctl

#ifdef __cplusplus
extern "C" {
#endif

static inline int accept(int s, struct sockaddr* address, socklen_t* length)
{
    return lwip_accept(s, address, length);
}

static inline int bind(int s, const struct sockaddr* address, socklen_t length)
{
    return lwip_bind(s, address, length);
}

static inline int shutdown(int s, int how)
{
    return lwip_shutdown(s, how);
}

static inline int getpeername(int s, struct sockaddr* address, socklen_t* length)
{
    return lwip_getpeername(s, address, length);
}

static inline int getsockname(int s, struct sockaddr* address, socklen_t* length)
{
    return lwip_getsockname(s, address, length);
}

static inline int setsockopt(int s, int level, int name, const void* value, socklen_t length)
{
    return lwip_setsockopt(s, level, name, value, length);
}

static inline int getsockopt(int s, int level, int name, void* value, socklen_t* length)
{
    return lwip_getsockopt(s, level, name, value, length);
}

static inline int connect(int s, const struct sockaddr* address, socklen_t length)
{
    return lwip_connect(s, address, length);
}

static inline int listen(int s, int backlog)
{
    return lwip_listen(s, backlog);
}

static inline ssize_t recv(int s, void* buffer, size_t length, int flags)
{
    return lwip_recv(s, buffer, length, flags);
}

static inline ssize_t recvmsg(int s, struct msghdr* message, int flags)
{
    return lwip_recvmsg(s, message, flags);
}

static inline ssize_t recvfrom(int s, void* buffer, size_t length, int flags, struct sockaddr* from, socklen_t* from_length)
{
    return lwip_recvfrom(s, buffer, length, flags, from, from_length);
}

static inline ssize_t send(int s, const void* data, size_t length, int flags)
{
    return lwip_send(s, data, length, flags);
}

static inline ssize_t sendmsg(int s, const struct msghdr* message, int flags)
{
    return lwip_sendmsg(s, message, flags);
}

static inline ssize_t sendto(int s, const void* data, size_t length, int flags, const struct sockaddr* to, socklen_t to_length)
{
    return lwip_sendto(s, data, length, flags, to, to_length);
}

static inline int socket(int domain, int type, int protocol)
{
    return lwip_socket(domain, type, protocol);
}

static inline int poll(struct pollfd* fds, nfds_t count, int timeout_ms)
{
    return lwip_poll(fds, count, timeout_ms);
}

static inline const char* inet_ntop(int family, const void* address, char* text, socklen_t size)
{
    return lwip_inet_ntop(family, address, text, size);
}

static inline int inet_pton(int family, const char* text, void* address)
{
    return lwip_inet_pton(family, text, address);
}

static inline ssize_t readv(int s, const struct iovec* vector, int count)
{
    return lwip_readv(s, vector, count);
}

static inline ssize_t writev(int s, const struct iovec* vector, int count)
{
    return lwip_writev(s, vector, count);
}

static inline int ioctl(int s, long request, void* argument)
{
    return lwip_ioctl(s, request, argument);
}

#ifdef __cplusplus
}
#endif

#endif /* EDGEIST_BOUFFALO_NETINET_IN_H */
