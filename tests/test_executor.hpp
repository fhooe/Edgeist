// Executors of parallel_for() (edgeist/runtime/parallel.hpp) for the host tests:
//
//   ReversedExecutor  one thread, the chunks in reverse order: a body whose result depends on
//                     the order of the items, or that reads what another item writes, gives
//                     other values than without an executor;
//   ThreadExecutor    the calling thread and a std::thread, with the protocol of the ESP32
//                     (TwoThreadSplit, parallel_split.hpp): what platform/esp32 does, on the host.
//
// By default both split every loop, however small (minimum work 0), into chunks of one item
// (chunk work 1), so that the tests with their small tensors go through the split as well.
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <thread>

#include "edgeist/runtime/parallel.hpp"
#include "edgeist/runtime/parallel_split.hpp"

namespace testsupport {

class ReversedExecutor final : public edgeist::ParallelExecutor {
public:
    explicit ReversedExecutor(std::size_t minimum_work = 0U, std::size_t chunk_work = 1U) noexcept
        : ParallelExecutor(minimum_work, chunk_work)
    {
    }

    // Thread-safe: the tests of a cluster run several runtimes in threads of one process, and
    // each of them reverses its own loops.
    auto run(std::size_t count, std::size_t grain, edgeist::ParallelBody body, void* context) noexcept -> void override
    {
        runs.fetch_add(1U, std::memory_order_relaxed);
        thread_local bool busy = false;
        if (busy) { // a parallel_for() inside a body
            body(context, 0U, count);
            return;
        }
        busy = true;
        const std::size_t step = grain == 0U ? 1U : grain;
        for (std::size_t chunk = (count + step - 1U) / step; chunk-- > 0U;) {
            const std::size_t begin = chunk * step;
            body(context, begin, std::min(count, begin + step));
        }
        busy = false;
    }

    std::atomic<std::size_t> runs { 0 };
};

class ThreadExecutor final : public edgeist::ParallelExecutor {
public:
    explicit ThreadExecutor(std::size_t minimum_work = 0U, std::size_t chunk_work = 1U)
        : ParallelExecutor(minimum_work, chunk_work)
        , helper_([this] { helper_main(); })
    {
    }
    ThreadExecutor(const ThreadExecutor&) = delete;
    auto operator=(const ThreadExecutor&) -> ThreadExecutor& = delete;

    ~ThreadExecutor() override
    {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
            posted_ = true;
        }
        wake_.notify_one();
        helper_.join();
    }

    auto run(std::size_t count, std::size_t grain, edgeist::ParallelBody body, void* context) noexcept -> void override
    {
        if (busy_.exchange(true, std::memory_order_acquire)) { // another caller, or a parallel_for() inside a body
            body(context, 0U, count);
            return;
        }
        split_.post(count, grain, body, context);
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            posted_ = true;
        }
        wake_.notify_one();
        split_.work();
        if (split_.caller_must_wait()) {
            std::unique_lock<std::mutex> lock(mutex_);
            finished_.wait(lock, [this] { return done_; });
            done_ = false;
            joined_runs_.fetch_add(1U, std::memory_order_relaxed);
        }
        busy_.store(false, std::memory_order_release);
    }

    // Runs in which the helper took part.
    [[nodiscard]] auto joined_runs() const noexcept -> std::size_t { return joined_runs_.load(std::memory_order_relaxed); }

private:
    auto helper_main() -> void
    {
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mutex_);
                wake_.wait(lock, [this] { return posted_; });
                posted_ = false; // several signals count as one, as a FreeRTOS task notification
                if (stop_) {
                    return;
                }
            }
            if (!split_.helper_joins()) {
                continue; // woke up too late: the caller has done everything
            }
            split_.work();
            {
                const std::lock_guard<std::mutex> lock(mutex_);
                done_ = true;
            }
            finished_.notify_one();
        }
    }

    edgeist::TwoThreadSplit split_ {};
    std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable finished_;
    bool posted_ { false };
    bool done_ { false };
    bool stop_ { false };
    std::atomic<bool> busy_ { false };
    std::atomic<std::size_t> joined_runs_ { 0 };
    std::thread helper_; // last: started when everything above is constructed
};

} // namespace testsupport
