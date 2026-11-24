/* Echo service of boards/common/network/lwip (edgeist_net_echo.c); internal to the lwIP
 * variant of edgeist_net.h. */
#ifndef EDGEIST_NET_ECHO_H
#define EDGEIST_NET_ECHO_H

#include <stdint.h>

/* Answers on UDP and TCP `port` with what it receives. 0 on success. */
int edgeist_net_echo_start(uint16_t port);

/* Datagrams and TCP bytes sent back so far. */
void edgeist_net_echo_counters(uint32_t* udp_datagrams, uint32_t* tcp_bytes);

#endif /* EDGEIST_NET_ECHO_H */
