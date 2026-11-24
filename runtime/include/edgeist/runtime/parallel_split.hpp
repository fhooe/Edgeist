#pragma once

// The part of a two-thread ParallelExecutor (parallel.hpp) that is the same on every platform:
// the items of a run() are handed out in chunks by an atomic counter, to the calling thread and
// to one helper thread, and a handshake decides whether the caller has to wait for the helper.
// The platform adds the helper thread and two signals, "work posted" to the helper and "helper
// done" back to the caller (platform/esp32: a FreeRTOS task on the other core;
// tests/support/test_executor.cpp: a std::thread):
//
//   caller:  post(...); signal "work posted"; work(); if (caller_must_wait()) wait for "done";
//   helper:  wait for "work posted"; if (helper_joins()) { work(); signal "done"; }
//
// A helper that wakes up too late finds the run closed and goes back to waiting; one that wakes
// up for an old signal while a new run is posted takes part in the new run. Either way the
// caller waits only for a helper that took part in its run, and such a helper signals "done"
// exactly once, after its last chunk. A caller that finishes all chunks before the helper woke
// up does not wait for it at all.
//
// Header only: it needs atomic read-modify-write operations, which a single-core target without
// an executor (the ESP8266) never has to link.

#include <atomic>
#include <cstddef>

#include "edgeist/runtime/parallel.hpp"

namespace edgeist {

class TwoThreadSplit {
public:
    // Caller: describes the run. The helper reads it only after helper_joins().
    auto post(std::size_t count, std::size_t grain, ParallelBody body, void* context) noexcept -> void
    {
        count_ = count;
        grain_ = grain == 0U ? 1U : grain;
        body_ = body;
        context_ = context;
        next_.store(0U, std::memory_order_relaxed);
        state_.store(kPosted, std::memory_order_release);
    }

    // Caller and helper: take chunks until none is left. Each thread takes at most one chunk
    // past the end, so the counter stays below count + 2 * grain.
    auto work() noexcept -> void
    {
        for (;;) {
            const std::size_t begin = next_.fetch_add(grain_, std::memory_order_relaxed);
            if (begin >= count_) {
                return;
            }
            const std::size_t end = count_ - begin > grain_ ? begin + grain_ : count_;
            body_(context_, begin, end);
        }
    }

    // Helper, after "work posted": true when it takes part in the posted run.
    [[nodiscard]] auto helper_joins() noexcept -> bool
    {
        int expected = kPosted;
        return state_.compare_exchange_strong(expected, kJoined, std::memory_order_acq_rel, std::memory_order_relaxed);
    }

    // Caller, after its own work(): closes the run. True when the helper took part and the
    // caller must wait for its "done".
    [[nodiscard]] auto caller_must_wait() noexcept -> bool
    {
        int expected = kPosted;
        return !state_.compare_exchange_strong(expected, kClosed, std::memory_order_acq_rel, std::memory_order_relaxed);
    }

private:
    static constexpr int kClosed = 0;
    static constexpr int kPosted = 1;
    static constexpr int kJoined = 2;

    std::atomic<int> state_ { kClosed };
    std::atomic<std::size_t> next_ { 0 };
    std::size_t count_ { 0 };
    std::size_t grain_ { 1 };
    ParallelBody body_ { nullptr };
    void* context_ { nullptr };
};

} // namespace edgeist
