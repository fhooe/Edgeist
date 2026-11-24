#pragma once

// TCP transport on the lwIP raw API, for bare-metal targets without an RTOS
// (NO_SYS = 1). Everything runs in the caller's context: while a call waits, it
// keeps calling LwipTcpHooks::poll, which must run the network stack once
// (hand received frames to lwIP, sys_check_timeouts()). No lwIP call is made
// from an interrupt.
//
// Connection roles are the usual ones: the lower node index listens, the higher
// one connects and retries; both exchange the hello of transport.hpp.
//
// Memory: the peer table and all bookkeeping live in the object; received bytes
// are buffered in `rx_storage`, divided evenly between the peers. Each share must
// hold at least one TCP receive window (TCP_WND), so lwIP never has to hold data
// back. Sending copies into lwIP's send buffer (TCP_SND_BUF).

#include <array>
#include <cstddef>
#include <cstdint>

#include "edgeist/distributed/transport.hpp"

struct tcp_pcb;

namespace edgeist::distributed {

struct LwipTcpHooks {
    // Runs the network stack once. Called in a loop while the transport waits.
    void (*poll)(void* context) { nullptr };
    // Monotonic time in milliseconds (the clock behind lwIP's sys_now()).
    std::uint32_t (*now_ms)(void* context) { nullptr };
    void* context { nullptr };
};

struct LwipTcpOptions {
    // How long send() may wait for space in the send buffer before the stream is declared broken.
    std::uint32_t send_timeout_ms { 5000 };
    // Pause between connection attempts to a peer that is not listening yet.
    std::uint32_t retry_interval_ms { 250 };
    // TCP keepalive on every stream (needs LWIP_TCP_KEEPALIVE): a stream that has been silent
    // for keepalive_idle_ms is probed every keepalive_interval_ms, and declared lost after
    // keepalive_count unanswered probes. A peer that was reset answers the first probe with RST.
    // Without it, a node that only waits (a worker between sessions) never notices that its
    // peer restarted, and the cluster cannot form again (found on boards). 0 turns it off.
    std::uint32_t keepalive_idle_ms { 5000 };
    std::uint32_t keepalive_interval_ms { 2000 };
    std::uint32_t keepalive_count { 4 };
};

class LwipTcpTransport final : public Transport {
public:
    LwipTcpTransport() noexcept = default;
    ~LwipTcpTransport() override;
    LwipTcpTransport(const LwipTcpTransport&) = delete;
    auto operator=(const LwipTcpTransport&) -> LwipTcpTransport& = delete;

    // Copies the peer table. lwip_init() must have been called and the interface with
    // this node's address must be up before connect().
    [[nodiscard]] auto init(const ClusterConfig& cluster, const LwipTcpHooks& hooks, ByteSpan rx_storage, LwipTcpOptions options = {}) noexcept
        -> Status;

    [[nodiscard]] auto self() const noexcept -> NodeIndex override { return self_; }
    [[nodiscard]] auto node_count() const noexcept -> NodeIndex override { return count_; }
    [[nodiscard]] auto connect(std::uint32_t timeout_ms) noexcept -> Status override;
    [[nodiscard]] auto send(NodeIndex peer, ConstByteSpan bytes) noexcept -> Status override;
    [[nodiscard]] auto recv(NodeIndex peer, ByteSpan bytes, std::uint32_t timeout_ms) noexcept -> Status override;
    [[nodiscard]] auto poll_any(std::uint32_t timeout_ms, NodeIndex& peer) noexcept -> Status override;
    auto close() noexcept -> void override;

    // connect() in two parts, for callers that bring up several nodes from one loop:
    // start_connect() opens the listener and the outgoing connections, connect_step()
    // advances them without waiting and sets `complete` once every stream is up.
    [[nodiscard]] auto start_connect() noexcept -> Status;
    [[nodiscard]] auto connect_step(bool& complete) noexcept -> Status;

    [[nodiscard]] auto connected(NodeIndex peer) const noexcept -> bool { return peer < count_ && links_[peer].state == LinkState::Up; }
    // Bytes from `peer` that recv() can return without waiting.
    [[nodiscard]] auto available(NodeIndex peer) const noexcept -> std::size_t { return peer < count_ ? links_[peer].used : 0U; }

    // Used by the lwIP callbacks in lwip_tcp.cpp.
    enum class LinkState : std::uint8_t { Idle,
        Connecting,
        AwaitHello,
        Up,
        Lost };
    struct Link {
        ::tcp_pcb* pcb { nullptr };
        std::byte* ring { nullptr };
        std::size_t capacity { 0 };
        std::size_t head { 0 };
        std::size_t used { 0 };
        std::uint32_t retry_at_ms { 0 }; // valid while wait_retry is set
        LinkState state { LinkState::Idle };
        bool wait_retry { false }; // the last connection attempt failed; try again at retry_at_ms
        bool hello_sent { false };
        bool lost_unreported { false };
        bool failed { false }; // set by the lwIP callbacks: the attempt or the stream broke
    };
    // An accepted connection whose hello has not arrived yet.
    struct Pending {
        ::tcp_pcb* pcb { nullptr };
        std::array<std::byte, kHelloBytes> hello {};
        std::size_t received { 0 };
        std::uint32_t deadline_ms { 0 };
        bool failed { false };
    };

private:
    friend struct LwipTcpAccess;

    [[nodiscard]] auto now() const noexcept -> std::uint32_t { return hooks_.now_ms(hooks_.context); }
    auto run_stack() const noexcept -> void { hooks_.poll(hooks_.context); }
    [[nodiscard]] auto start_outgoing(NodeIndex peer) noexcept -> Status;
    [[nodiscard]] auto write_all(::tcp_pcb* pcb, const std::byte* data, std::size_t size, bool wait) noexcept -> Status;
    auto drop(Link& link, bool report) noexcept -> void;
    auto drop_pending(Pending& pending) noexcept -> void;
    auto take(Link& link, std::byte* destination, std::size_t count) noexcept -> void;

    std::array<Endpoint, kMaxNodes> endpoints_ {};
    std::array<Link, kMaxNodes> links_ {};
    std::array<Pending, kMaxNodes> pending_ {};
    LwipTcpHooks hooks_ {};
    LwipTcpOptions options_ {};
    ::tcp_pcb* listener_ { nullptr };
    Status connect_error_ {}; // why a peer was refused during connect, reported instead of a bare timeout
    NodeIndex self_ { 0 };
    NodeIndex count_ { 0 };
    bool connecting_ { false };
};

} // namespace edgeist::distributed
