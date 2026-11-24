/* Commands for the application over UDP (edgeist_net_command.c): the receiving side, internal to
 * the lwIP variant of edgeist_net.h. */
#ifndef EDGEIST_NET_COMMAND_H
#define EDGEIST_NET_COMMAND_H

#include <stdint.h>

/* Listens on UDP `port` for command lines. 0, or -1 if the port cannot be bound. */
int edgeist_net_command_start(uint16_t port);

#endif /* EDGEIST_NET_COMMAND_H */
