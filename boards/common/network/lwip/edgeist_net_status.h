/* Status lines and results over UDP (edgeist_net_status() and edgeist_net_result() of edgeist_net.h):
 * the receiving side. */
#ifndef EDGEIST_NET_STATUS_H
#define EDGEIST_NET_STATUS_H

#include <stdint.h>

/* Listens on UDP `port` and passes every line received there to board_status_line(), a result
   to the table of results (edgeist_results.h). 0, or -1 if the port cannot be bound. */
int edgeist_net_status_start(uint16_t port);

/* Call regularly (edgeist_net_poll() does): results that were not heard of leave the table. */
void edgeist_net_status_poll(uint32_t now);

#endif
