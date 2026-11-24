/* poll() for the ESP8266 RTOS SDK: its newlib declares the function (sys/poll.h) but has none, and
 * the cluster transport posix_tcp waits on its sockets with it. Built on select(), as ESP-IDF builds
 * its own poll(): readable, writable and errors of up to FD_SETSIZE descriptors; a negative
 * descriptor is skipped, as poll(2) says. Part of the network layer of the ESP8266
 * (edgeist_net_esp8266.c). */
#include <errno.h>
#include <sys/poll.h>
#include <sys/select.h>
#include <sys/time.h>

int poll(struct pollfd* fds, nfds_t nfds, int timeout)
{
    if (fds == NULL && nfds > 0U) {
        errno = EINVAL;
        return -1;
    }
    fd_set readable;
    fd_set writable;
    fd_set failed;
    FD_ZERO(&readable);
    FD_ZERO(&writable);
    FD_ZERO(&failed);
    int highest = -1;
    for (nfds_t i = 0; i < nfds; ++i) {
        fds[i].revents = 0;
        const int fd = fds[i].fd;
        if (fd < 0) {
            continue;
        }
        if (fd >= FD_SETSIZE) {
            fds[i].revents = POLLNVAL;
            continue;
        }
        if ((fds[i].events & (POLLIN | POLLRDNORM | POLLRDBAND)) != 0) {
            FD_SET(fd, &readable);
        }
        if ((fds[i].events & (POLLOUT | POLLWRBAND)) != 0) {
            FD_SET(fd, &writable);
        }
        FD_SET(fd, &failed);
        if (fd > highest) {
            highest = fd;
        }
    }
    struct timeval wait = { timeout / 1000, (timeout % 1000) * 1000 };
    const int ready = select(highest + 1, &readable, &writable, &failed, timeout < 0 ? NULL : &wait);
    if (ready < 0) {
        return -1;
    }
    int count = 0;
    for (nfds_t i = 0; i < nfds; ++i) {
        const int fd = fds[i].fd;
        if (fd < 0 || fd >= FD_SETSIZE) {
            count += fds[i].revents != 0 ? 1 : 0;
            continue;
        }
        if (FD_ISSET(fd, &readable)) {
            fds[i].revents |= (short)(fds[i].events & (POLLIN | POLLRDNORM | POLLRDBAND));
        }
        if (FD_ISSET(fd, &writable)) {
            fds[i].revents |= (short)(fds[i].events & (POLLOUT | POLLWRBAND));
        }
        if (FD_ISSET(fd, &failed)) {
            fds[i].revents |= POLLERR;
        }
        count += fds[i].revents != 0 ? 1 : 0;
    }
    return count;
}
