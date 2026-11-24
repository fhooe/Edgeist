/* Test status lines over UDP (edgeist_net_status() of edgeist_net.h): the receiving side. */
#ifndef EDGEIST_NET_STATUS_H
#define EDGEIST_NET_STATUS_H

#include <stdint.h>

/* Listens on UDP `port` and passes every line received there to board_status_line(). 0, or
   -1 if the port cannot be bound. */
int edgeist_net_status_start(uint16_t port);

#endif
