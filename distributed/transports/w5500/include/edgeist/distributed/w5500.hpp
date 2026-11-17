#pragma once

// TCP transport on a WIZnet W5500 Ethernet controller (hardwired TCP/IP, SPI),
// the network interface of the pre-v2 boards. It is the old socket layer
// (Allgemein/W5500/Communication/Socket_setup.c) behind the Transport
// interface: one of the chip's eight hardware sockets per peer, non-blocking,
// polled from the caller's context.
//
// The chip is reached through two small interfaces, SpiBus and ChipSelect, so
// the transport contains no HAL calls. It speaks the same TCP streams and hello
// as posix_tcp and lwip_tcp: a W5500 board can share a cluster with them.
//
// Differences from the old layer: addresses, netmask, gateway and MAC come from
// the caller; the lower node index listens and the higher one connects (it was
// decided by index parity); a peer is identified by its hello instead of a
// port number per peer; errors are returned instead of ending in while(1).
//
// One W5500 per firmware: the WIZnet library keeps its state and its SPI
// callbacks in globals.

#include <array>
#include <cstddef>
#include <cstdint>

#include "edgeist/distributed/transport.hpp"

namespace edgeist::distributed {

// SPI master connected to the W5500, configured (mode, bit order, clock) as the chip's data sheet requires.
class SpiBus {
public:
    virtual ~SpiBus() = default;
    // Clocks `count` bytes. `tx` == nullptr sends zeros, `rx` == nullptr discards what is received.
    virtual auto transfer(const std::byte* tx, std::byte* rx, std::size_t count) noexcept -> void = 0;
};

// The chip-select line of the W5500 (active low on the wire; select() asserts it).
class ChipSelect {
public:
    virtual ~ChipSelect() = default;
    virtual auto select() noexcept -> void = 0;
    virtual auto deselect() noexcept -> void = 0;
};

struct W5500Network {
    std::array<std::uint8_t, 6> mac { 0, 0, 0, 0, 0, 0 }; // must be unique on the network
    std::array<std::uint8_t, 4> netmask { 255, 255, 255, 0 };
    std::array<std::uint8_t, 4> gateway { 0, 0, 0, 0 };
};

struct W5500Hooks {
    // Monotonic time in milliseconds, for timeouts.
    std::uint32_t (*now_ms)(void* context) { nullptr };
    void* context { nullptr };
};

struct W5500Options {
    std::uint32_t send_timeout_ms { 5000 }; // how long send() waits for space in the chip's TX buffer
    std::uint32_t retry_interval_ms { 250 }; // pause between connection attempts to a peer that is not listening yet
};

// Eight hardware sockets, one per peer.
inline constexpr NodeIndex kW5500MaxNodes = 9;

class W5500Transport final : public Transport {
public:
    W5500Transport() noexcept = default;
    ~W5500Transport() override;
    W5500Transport(const W5500Transport&) = delete;
    auto operator=(const W5500Transport&) -> W5500Transport& = delete;

    // Resets and configures the chip (2 KiB TX and RX buffer per socket, address of this
    // node from the peer table) and checks that it answers. TransportError if it does not.
    [[nodiscard]] auto init(const ClusterConfig& cluster, SpiBus& spi, ChipSelect& chip_select, const W5500Network& network, const W5500Hooks& hooks,
        W5500Options options = {}) noexcept -> Status;

    [[nodiscard]] auto self() const noexcept -> NodeIndex override { return self_; }
    [[nodiscard]] auto node_count() const noexcept -> NodeIndex override { return count_; }
    [[nodiscard]] auto connect(std::uint32_t timeout_ms) noexcept -> Status override;
    [[nodiscard]] auto send(NodeIndex peer, ConstByteSpan bytes) noexcept -> Status override;
    [[nodiscard]] auto recv(NodeIndex peer, ByteSpan bytes, std::uint32_t timeout_ms) noexcept -> Status override;
    [[nodiscard]] auto poll_any(std::uint32_t timeout_ms, NodeIndex& peer) noexcept -> Status override;
    auto close() noexcept -> void override;

    // Ethernet link state as reported by the chip's PHY.
    [[nodiscard]] auto link_up() const noexcept -> bool;
    [[nodiscard]] auto connected(NodeIndex peer) const noexcept -> bool { return peer < count_ && socket_of_[peer] != kNoSocket; }

private:
    static constexpr std::uint8_t kNoSocket = 0xFF;
    static constexpr std::size_t kSockets = 8;
    enum class SocketState : std::uint8_t { Closed,
        Listening,
        Connecting,
        AwaitHello,
        Up };

    [[nodiscard]] auto now() const noexcept -> std::uint32_t { return hooks_.now_ms(hooks_.context); }
    [[nodiscard]] auto open_listener(std::uint8_t sn) noexcept -> Status;
    [[nodiscard]] auto open_outgoing(std::uint8_t sn, NodeIndex peer) noexcept -> Status;
    [[nodiscard]] auto connect_step(bool& complete) noexcept -> Status;
    [[nodiscard]] auto send_hello(std::uint8_t sn) noexcept -> bool;
    auto shut(std::uint8_t sn) noexcept -> void;
    auto lose(NodeIndex peer) noexcept -> void;

    std::array<Endpoint, kMaxNodes> endpoints_ {};
    std::array<std::uint8_t, kMaxNodes> socket_of_ {}; // hardware socket of each connected peer
    std::array<SocketState, kSockets> state_ {};
    std::array<NodeIndex, kSockets> target_ {}; // outgoing sockets: the peer being connected to
    std::array<std::uint32_t, kSockets> retry_at_ms_ {};
    std::array<bool, kSockets> wait_retry_ {};
    std::array<bool, kMaxNodes> lost_unreported_ {};
    W5500Hooks hooks_ {};
    W5500Options options_ {};
    Status connect_error_ {};
    NodeIndex self_ { 0 };
    NodeIndex count_ { 0 };
    bool initialized_ { false };
};

} // namespace edgeist::distributed
