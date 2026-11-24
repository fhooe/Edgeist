// edgeist_net_cluster.hpp on lwIP without an RTOS: the lwip_tcp transport, which runs the
// stack through edgeist_net_poll() while it waits and reads the clock of edgeist_board.h.
#include "edgeist_net_cluster.hpp"

#include "edgeist_board_config.h"

#if EDGEIST_BOARD_NODE_COUNT > 1U

#include <array>
#include <cstddef>
#include <cstdint>

#include "edgeist/distributed/lwip_tcp.hpp"
#include "edgeist_board.h"
#include "edgeist_net.h"
#include "lwip/opt.h" // TCP_WND

namespace edgeist::net {

namespace {

    // Receive buffers of the transport: one TCP window per peer (lwip_tcp.hpp).
    std::array<std::byte, (EDGEIST_BOARD_NODE_COUNT - 1U) * TCP_WND> g_rx_storage;
    distributed::LwipTcpTransport g_transport;

    void poll_hook(void* /*context*/)
    {
        edgeist_net_poll();
    }

    std::uint32_t clock_hook(void* /*context*/)
    {
        return board_millis();
    }

} // namespace

auto cluster_transport(const distributed::ClusterConfig& cluster, distributed::Transport*& transport) noexcept -> Status
{
    if (cluster.peers.size() > EDGEIST_BOARD_NODE_COUNT) {
        return make_status(ErrorCode::InvalidArgument, "the peer table names more nodes than this firmware was built for");
    }
    EDGEIST_RETURN_IF_ERROR(
        g_transport.init(cluster, distributed::LwipTcpHooks { poll_hook, clock_hook, nullptr }, ByteSpan(g_rx_storage.data(), g_rx_storage.size())));
    transport = &g_transport;
    return Status::success();
}

} // namespace edgeist::net

#endif
