#pragma once

// TCP transport on BSD sockets: one process per node on Linux and macOS, and the transport
// of the firmware on Espressif's SDKs (ESP-IDF, ESP8266 RTOS SDK), where the sockets are those
// of their lwIP (the cluster transport of boards/common/network/espressif, see
// edgeist_net_cluster.hpp). Wire-compatible with lwip_tcp and w5500, so nodes on WLAN and on
// Ethernet share one cluster.
//
// connect() brings up one TCP connection per pair of nodes: this node listens for
// every peer with a higher index and connects to every peer with a lower index.
// After the TCP handshake the connecting side sends its hello, the listening side
// answers with its own, and both check node index, node count and protocol
// version. A node that is not up yet is retried until the timeout expires, so
// the processes can be started in any order.
//
// A stream that breaks stays down: after a TransportError, call close() and
// connect() again on the nodes involved.
//
// No allocation: the peer table is copied into the object, sockets are polled
// with poll(2).

#include <array>
#include <cstddef>
#include <cstdint>

#include "edgeist/distributed/transport.hpp"

namespace edgeist::distributed {

struct PosixTcpOptions {
    // How long send() may wait for a peer that does not read before the stream is declared broken.
    std::uint32_t send_timeout_ms { 5000 };
    // TCP keepalive on every stream, as in LwipTcpOptions: a stream that has been silent for
    // keepalive_idle_ms is probed every keepalive_interval_ms and declared lost after
    // keepalive_count unanswered probes (the stacks count in whole seconds; rounded up). A peer
    // that was reset answers the first probe with RST. Without it a node that only waits, such
    // as a worker between sessions, never notices that its peer restarted. 0 turns it off.
    std::uint32_t keepalive_idle_ms { 5000 };
    std::uint32_t keepalive_interval_ms { 2000 };
    std::uint32_t keepalive_count { 4 };
};

class PosixTcpTransport final : public Transport {
public:
    PosixTcpTransport() noexcept;
    ~PosixTcpTransport() override;
    PosixTcpTransport(const PosixTcpTransport&) = delete;
    auto operator=(const PosixTcpTransport&) -> PosixTcpTransport& = delete;

    // Copies the peer table. InvalidArgument if validate_cluster() rejects it, the send timeout
    // is 0 or keepalive is on without an interval and a probe count.
    [[nodiscard]] auto init(const ClusterConfig& cluster, PosixTcpOptions options = {}) noexcept -> Status;

    [[nodiscard]] auto self() const noexcept -> NodeIndex override { return self_; }
    [[nodiscard]] auto node_count() const noexcept -> NodeIndex override { return count_; }
    [[nodiscard]] auto connect(std::uint32_t timeout_ms) noexcept -> Status override;
    [[nodiscard]] auto send(NodeIndex peer, ConstByteSpan bytes) noexcept -> Status override;
    [[nodiscard]] auto recv(NodeIndex peer, ByteSpan bytes, std::uint32_t timeout_ms) noexcept -> Status override;
    [[nodiscard]] auto poll_any(std::uint32_t timeout_ms, NodeIndex& peer) noexcept -> Status override;
    auto close() noexcept -> void override;

    [[nodiscard]] auto connected(NodeIndex peer) const noexcept -> bool { return peer < count_ && sockets_[peer] >= 0; }

private:
    [[nodiscard]] auto open_listener() noexcept -> Status;
    [[nodiscard]] auto connect_to(NodeIndex peer, std::uint64_t deadline_ms, bool forever) noexcept -> Status;
    [[nodiscard]] auto accept_peers(std::uint64_t deadline_ms, bool forever) noexcept -> Status;
    [[nodiscard]] auto send_all(int fd, const std::byte* data, std::size_t size, std::uint32_t timeout_ms) noexcept -> Status;
    [[nodiscard]] auto recv_all(int fd, std::byte* data, std::size_t size, std::uint64_t deadline_ms, bool forever) noexcept -> Status;
    auto mark_lost(NodeIndex peer) noexcept -> void;

    std::array<Endpoint, kMaxNodes> endpoints_ {};
    std::array<int, kMaxNodes> sockets_ {};
    std::array<bool, kMaxNodes> lost_ {}; // stream went down and poll_any() has not reported it yet
    PosixTcpOptions options_ {};
    int listener_ { -1 };
    NodeIndex self_ { 0 };
    NodeIndex count_ { 0 };
};

} // namespace edgeist::distributed
