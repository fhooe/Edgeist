#pragma once

// Byte transport between the nodes of an Edgeist cluster.
//
// A transport gives every node a reliable, ordered byte stream to every other
// node. It knows nothing about the protocol on top (protocol.hpp) and nothing
// about the model. Callers pass in all buffers; a transport never allocates per
// message.
//
// Connection roles are fixed by the node indices: for every pair of nodes the
// one with the lower index listens and the one with the higher index connects.
// The connecting side then sends its hello and the listening side answers with
// its own, so a node is recognised by what it says, not by the address it comes
// from, and both sides notice a peer table that does not match.

#include <array>
#include <cstddef>
#include <cstdint>

#include "edgeist/runtime/span.hpp"
#include "edgeist/runtime/status.hpp"

namespace edgeist::distributed {

using NodeIndex = std::uint8_t;

inline constexpr NodeIndex kMaxNodes = 16;
inline constexpr NodeIndex kNoNode = 0xFF;
inline constexpr std::uint32_t kWaitForever = 0xFFFFFFFFU;

// Exchanged right after a connection is up: "EGHI", node index, node count, protocol version, 0.
inline constexpr std::uint32_t kHelloMagic = 0x49484745U;
inline constexpr std::size_t kHelloBytes = 8;

struct Endpoint {
    std::array<std::uint8_t, 4> ipv4 { 0, 0, 0, 0 };
    std::uint16_t port { 0 };
};

struct Peer {
    NodeIndex node { 0 };
    Endpoint endpoint {};
};

// The same table is given to every node; only `self` differs.
struct ClusterConfig {
    NodeIndex self { 0 };
    ConstSpan<Peer> peers {}; // one entry per node, ordered by node index, including this node
};

// Checks that the table lists nodes 0..n-1 in order, that `self` is one of them and that n <= kMaxNodes.
[[nodiscard]] auto validate_cluster(const ClusterConfig& cluster) noexcept -> Status;

// Fills / checks the 8-byte hello a connecting node sends.
auto encode_hello(std::byte* out, NodeIndex self, NodeIndex node_count) noexcept -> void;
[[nodiscard]] auto decode_hello(const std::byte* in, NodeIndex node_count, NodeIndex& peer) noexcept -> Status;

class Transport {
public:
    virtual ~Transport() = default;

    [[nodiscard]] virtual auto self() const noexcept -> NodeIndex = 0;
    [[nodiscard]] virtual auto node_count() const noexcept -> NodeIndex = 0;

    // Brings up the streams to all peers (listen for higher indices, connect to lower ones).
    // Timeout if a peer does not appear in time.
    [[nodiscard]] virtual auto connect(std::uint32_t timeout_ms) noexcept -> Status = 0;

    // Queues all bytes for `peer`, in order. TransportError when the stream is down.
    [[nodiscard]] virtual auto send(NodeIndex peer, ConstByteSpan bytes) noexcept -> Status = 0;

    // Reads exactly bytes.size() bytes from `peer`. On Timeout or TransportError the stream
    // position is undefined and the caller must treat the link as broken; use poll_any()
    // to wait for the start of a message without that risk.
    [[nodiscard]] virtual auto recv(NodeIndex peer, ByteSpan bytes, std::uint32_t timeout_ms) noexcept -> Status = 0;

    // send() to every peer. All peers are tried; the first failure is returned.
    [[nodiscard]] virtual auto broadcast(ConstByteSpan bytes) noexcept -> Status;

    // Waits until at least one byte from any peer can be read and reports that peer.
    // Timeout if nothing arrives. A stream that went down is reported once as
    // TransportError with `peer` set to the lost node (pending data of other peers is
    // delivered first); later calls ignore that peer, while send() and recv() to it keep
    // failing. `peer` == self() means this node itself is off the network.
    [[nodiscard]] virtual auto poll_any(std::uint32_t timeout_ms, NodeIndex& peer) noexcept -> Status = 0;

    virtual auto close() noexcept -> void = 0;
};

} // namespace edgeist::distributed
