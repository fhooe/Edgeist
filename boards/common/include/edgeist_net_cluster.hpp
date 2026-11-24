// The transport between the nodes of a cluster, as the firmware's network stack provides it:
// the C++ half of the abstract network layer (edgeist_net.h).
//
// The application asks for a Transport and does not see which one it gets:
//   lwip/    LwipTcpTransport on the lwIP raw API, which runs the stack through edgeist_net_poll()
//            while it waits; static receive buffers of one TCP_WND per peer, sized for
//            EDGEIST_BOARD_NODE_COUNT.
//   espidf/  PosixTcpTransport on the socket API of ESP-IDF's lwIP; the buffers belong to the stack.
// The transports are wire-compatible (doc/transports.md): whether a peer is on WLAN or on
// Ethernet, and which transport it runs, makes no difference to the cluster.
//
// Only a cluster build (EDGEIST_BOARD_NODE_COUNT > 1) defines cluster_transport().
#pragma once

#include "edgeist/distributed/transport.hpp"
#include "edgeist/runtime/status.hpp"

namespace edgeist::net {

// Sets up the cluster transport of this firmware for `cluster` and points `transport` at it.
// Call it once, after edgeist_net_ready(), then transport->connect(). InvalidArgument if the
// table does not pass validate_cluster() or names more nodes than this build was made for.
[[nodiscard]] auto cluster_transport(const distributed::ClusterConfig& cluster, distributed::Transport*& transport) noexcept -> Status;

} // namespace edgeist::net
