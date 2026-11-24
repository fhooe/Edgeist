// edgeist_net_cluster.hpp on a socket API (edgeist_net_sockets.h): the posix_tcp transport on the
// sockets of ESP-IDF's and the ESP8266 RTOS SDK's lwIP, and of the Linux kernel. The stack runs in
// its own tasks (or in the kernel), so the transport needs no poll hook; its buffers are the socket
// buffers of the stack (on Espressif's SDKs CONFIG_LWIP_TCP_WND_DEFAULT,
// CONFIG_LWIP_TCP_SND_BUF_DEFAULT).
#include "edgeist_net_cluster.hpp"

#include "edgeist_board_config.h"

#if EDGEIST_BOARD_NODE_COUNT > 1U

#include "edgeist/distributed/posix_tcp.hpp"

namespace edgeist::net {

namespace {

    distributed::PosixTcpTransport g_transport;

} // namespace

auto cluster_transport(const distributed::ClusterConfig& cluster, distributed::Transport*& transport) noexcept -> Status
{
    if (cluster.peers.size() > EDGEIST_BOARD_NODE_COUNT) {
        return make_status(ErrorCode::InvalidArgument, "the peer table names more nodes than this firmware was built for");
    }
    EDGEIST_RETURN_IF_ERROR(g_transport.init(cluster));
    transport = &g_transport;
    return Status::success();
}

} // namespace edgeist::net

#endif
