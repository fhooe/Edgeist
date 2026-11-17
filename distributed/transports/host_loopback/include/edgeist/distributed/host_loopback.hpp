#pragma once

// In-process transport for tests: every ordered pair of nodes shares a bounded
// byte queue. Nodes normally run on their own threads; send() blocks while a
// queue is full and recv() blocks until the bytes are there.
//
// LoopbackHub owns the queues (allocated once, at construction) and can inject
// faults: flip a byte of a later send, or take a node off the network.

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

#include "edgeist/distributed/transport.hpp"

namespace edgeist::distributed {

class LoopbackTransport;

class LoopbackHub {
public:
    explicit LoopbackHub(NodeIndex node_count, std::size_t queue_bytes = 64U * 1024U);

    [[nodiscard]] auto node_count() const noexcept -> NodeIndex { return count_; }

    // --- Fault injection ---------------------------------------------------------
    // Both faults apply to the next send() from `from` to `to` whose byte at `match_offset`
    // equals `match_value` (for protocol frames, offset 5 is the message type). A send
    // shorter than `match_offset` never matches.
    // Flips one bit of byte `corrupt_offset` of that send.
    auto corrupt_next(NodeIndex from, NodeIndex to, std::size_t match_offset, std::byte match_value, std::size_t corrupt_offset) noexcept -> void;
    // Silently discards that send (a lost message).
    auto drop_next(NodeIndex from, NodeIndex to, std::size_t match_offset, std::byte match_value) noexcept -> void;
    // Takes a node off the network: its peers see TransportError on every stream to it.
    auto disconnect(NodeIndex node) noexcept -> void;
    // Puts the node back and empties its queues (a reboot with fresh connections).
    auto reconnect(NodeIndex node) noexcept -> void;
    // Total number of send() calls from `from` to `to` so far.
    [[nodiscard]] auto sends(NodeIndex from, NodeIndex to) const noexcept -> std::uint32_t;

private:
    friend class LoopbackTransport;

    struct Queue {
        std::vector<std::byte> ring;
        std::size_t head { 0 };
        std::size_t used { 0 };
        std::uint32_t sends { 0 };
        std::size_t fault_match_offset { 0 };
        std::byte fault_match_value { 0 };
        std::size_t corrupt_offset { 0 };
        bool corrupt_armed { false };
        bool drop_armed { false };
    };

    [[nodiscard]] auto queue(NodeIndex from, NodeIndex to) noexcept -> Queue& { return queues_[static_cast<std::size_t>(from) * count_ + to]; }
    [[nodiscard]] auto queue(NodeIndex from, NodeIndex to) const noexcept -> const Queue& { return queues_[static_cast<std::size_t>(from) * count_ + to]; }

    NodeIndex count_ { 0 };
    std::vector<Queue> queues_;
    std::vector<std::uint8_t> down_;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
};

class LoopbackTransport final : public Transport {
public:
    LoopbackTransport(LoopbackHub& hub, NodeIndex self) noexcept
        : hub_(&hub)
        , self_(self)
    {
    }

    [[nodiscard]] auto self() const noexcept -> NodeIndex override { return self_; }
    [[nodiscard]] auto node_count() const noexcept -> NodeIndex override { return hub_->count_; }
    [[nodiscard]] auto connect(std::uint32_t timeout_ms) noexcept -> Status override;
    [[nodiscard]] auto send(NodeIndex peer, ConstByteSpan bytes) noexcept -> Status override;
    [[nodiscard]] auto recv(NodeIndex peer, ByteSpan bytes, std::uint32_t timeout_ms) noexcept -> Status override;
    [[nodiscard]] auto poll_any(std::uint32_t timeout_ms, NodeIndex& peer) noexcept -> Status override;
    auto close() noexcept -> void override;

private:
    LoopbackHub* hub_ { nullptr };
    NodeIndex self_ { 0 };
    std::array<bool, kMaxNodes> reported_down_ {}; // lost peers already reported by poll_any
};

} // namespace edgeist::distributed
