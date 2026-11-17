#include "edgeist/distributed/host_loopback.hpp"

#include <algorithm>
#include <chrono>

namespace edgeist::distributed {

namespace {

    using Clock = std::chrono::steady_clock;

    [[nodiscard]] auto deadline_after(std::uint32_t timeout_ms) noexcept -> Clock::time_point
    {
        return Clock::now() + std::chrono::milliseconds(timeout_ms);
    }

} // namespace

LoopbackHub::LoopbackHub(NodeIndex node_count, std::size_t queue_bytes)
    : count_(node_count)
    , queues_(static_cast<std::size_t>(node_count) * node_count)
    , down_(node_count, std::uint8_t { 0 })
{
    for (auto& q : queues_) {
        q.ring.resize(queue_bytes); // value-initialised
    }
}

auto LoopbackHub::corrupt_next(NodeIndex from, NodeIndex to, std::size_t match_offset, std::byte match_value, std::size_t corrupt_offset) noexcept -> void
{
    const std::lock_guard<std::mutex> lock(mutex_);
    auto& q = queue(from, to);
    q.corrupt_armed = true;
    q.drop_armed = false;
    q.fault_match_offset = match_offset;
    q.fault_match_value = match_value;
    q.corrupt_offset = corrupt_offset;
}

auto LoopbackHub::drop_next(NodeIndex from, NodeIndex to, std::size_t match_offset, std::byte match_value) noexcept -> void
{
    const std::lock_guard<std::mutex> lock(mutex_);
    auto& q = queue(from, to);
    q.drop_armed = true;
    q.corrupt_armed = false;
    q.fault_match_offset = match_offset;
    q.fault_match_value = match_value;
}

auto LoopbackHub::disconnect(NodeIndex node) noexcept -> void
{
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        down_[node] = 1U;
    }
    changed_.notify_all();
}

auto LoopbackHub::reconnect(NodeIndex node) noexcept -> void
{
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        down_[node] = 0U;
        for (NodeIndex other = 0; other < count_; ++other) {
            for (auto* q : { &queue(node, other), &queue(other, node) }) {
                q->head = 0;
                q->used = 0;
                q->corrupt_armed = false;
                q->drop_armed = false;
            }
        }
    }
    changed_.notify_all();
}

auto LoopbackHub::sends(NodeIndex from, NodeIndex to) const noexcept -> std::uint32_t
{
    const std::lock_guard<std::mutex> lock(mutex_);
    return queue(from, to).sends;
}

auto LoopbackTransport::connect(std::uint32_t timeout_ms) noexcept -> Status
{
    (void)timeout_ms;
    if (self_ >= hub_->count_) {
        return make_status(ErrorCode::InvalidArgument, "loopback node index outside the hub");
    }
    return Status::success();
}

auto LoopbackTransport::send(NodeIndex peer, ConstByteSpan bytes) noexcept -> Status
{
    if (peer >= hub_->count_ || peer == self_) {
        return make_status(ErrorCode::InvalidArgument, "loopback peer index invalid");
    }
    std::unique_lock<std::mutex> lock(hub_->mutex_);
    auto& q = hub_->queue(self_, peer);
    if (bytes.size() > q.ring.size()) {
        return make_status(ErrorCode::BufferTooSmall, "message larger than the loopback queue");
    }
    ++q.sends;
    if (hub_->down_[peer] != 0U || hub_->down_[self_] != 0U) {
        return make_status(ErrorCode::TransportError, "loopback peer is disconnected");
    }
    const bool matches = (q.drop_armed || q.corrupt_armed) && q.fault_match_offset < bytes.size()
        && bytes[q.fault_match_offset] == q.fault_match_value;
    if (matches && q.drop_armed) {
        q.drop_armed = false;
        return Status::success();
    }
    // Wait for room; the reader drains the queue from its own thread.
    hub_->changed_.wait(lock, [&] { return q.ring.size() - q.used >= bytes.size() || hub_->down_[peer] != 0U || hub_->down_[self_] != 0U; });
    if (hub_->down_[peer] != 0U || hub_->down_[self_] != 0U) {
        return make_status(ErrorCode::TransportError, "loopback peer is disconnected");
    }
    const bool corrupt = matches && q.corrupt_armed && q.corrupt_offset < bytes.size();
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        auto value = bytes[i];
        if (corrupt && i == q.corrupt_offset) {
            value ^= std::byte { 0x20 };
        }
        q.ring[(q.head + q.used + i) % q.ring.size()] = value;
    }
    if (corrupt) {
        q.corrupt_armed = false;
    }
    q.used += bytes.size();
    lock.unlock();
    hub_->changed_.notify_all();
    return Status::success();
}

auto LoopbackTransport::recv(NodeIndex peer, ByteSpan bytes, std::uint32_t timeout_ms) noexcept -> Status
{
    if (peer >= hub_->count_ || peer == self_) {
        return make_status(ErrorCode::InvalidArgument, "loopback peer index invalid");
    }
    std::unique_lock<std::mutex> lock(hub_->mutex_);
    auto& q = hub_->queue(peer, self_);
    const auto ready = [&] { return q.used >= bytes.size() || hub_->down_[peer] != 0U || hub_->down_[self_] != 0U; };
    if (timeout_ms == kWaitForever) {
        hub_->changed_.wait(lock, ready);
    } else if (!hub_->changed_.wait_until(lock, deadline_after(timeout_ms), ready)) {
        return make_status(ErrorCode::Timeout, "loopback receive timed out");
    }
    if (q.used < bytes.size()) {
        return make_status(ErrorCode::TransportError, "loopback peer is disconnected");
    }
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = q.ring[(q.head + i) % q.ring.size()];
    }
    q.head = (q.head + bytes.size()) % q.ring.size();
    q.used -= bytes.size();
    lock.unlock();
    hub_->changed_.notify_all();
    return Status::success();
}

auto LoopbackTransport::poll_any(std::uint32_t timeout_ms, NodeIndex& peer) noexcept -> Status
{
    std::unique_lock<std::mutex> lock(hub_->mutex_);
    NodeIndex found = kNoNode;
    NodeIndex lost = kNoNode;
    const auto ready = [&] {
        found = kNoNode;
        lost = kNoNode;
        if (hub_->down_[self_] != 0U) {
            lost = self_;
            return true;
        }
        for (NodeIndex other = 0; other < hub_->count_; ++other) {
            if (other == self_) {
                continue;
            }
            if (hub_->queue(other, self_).used != 0U) {
                found = other;
                return true;
            }
            if (hub_->down_[other] == 0U) {
                reported_down_[other] = false;
            } else if (!reported_down_[other] && lost == kNoNode) {
                lost = other;
            }
        }
        return lost != kNoNode;
    };
    if (timeout_ms == kWaitForever) {
        hub_->changed_.wait(lock, ready);
    } else if (!hub_->changed_.wait_until(lock, deadline_after(timeout_ms), ready)) {
        return make_status(ErrorCode::Timeout, "no loopback data arrived");
    }
    if (found != kNoNode) {
        peer = found;
        return Status::success();
    }
    peer = lost;
    if (lost != self_) {
        reported_down_[lost] = true; // report a lost peer once
    }
    return make_status(ErrorCode::TransportError, "loopback peer is disconnected");
}

auto LoopbackTransport::close() noexcept -> void
{
    hub_->disconnect(self_);
}

} // namespace edgeist::distributed
