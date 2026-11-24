#pragma once

// The loops of the kernels on more than one core.
//
// A loop whose work falls into independent items -- the rows of a matrix-vector product, the
// columns of the transposed product, the output channels of a convolution, the parameters an
// optimizer updates -- runs them through parallel_for(). Without an executor, the default and
// the only case on a chip with one core, parallel_for() calls its body once for all items, in the
// calling thread. A board with a second core installs an executor (set_parallel_executor()):
// then the calling thread and a helper on the other core take the items in chunks.
//
// The results do not depend on that. Every item is computed by exactly one thread, with the
// same operations in the same order as without an executor, and writes only outputs of its own;
// a body must therefore give the same result whichever ranges it is called for. The host tests
// run the kernel, layer and training tests once more with an executor that takes the chunks in
// reverse order and once with a second thread (tests/support/test_executor.cpp).
//
// Users: the matrix kernels (kernels.hpp: Linear, LSTM and GRU, forward and backward), the int8
// path of Linear, the forward pass of Conv2d (one item per output channel) and the optimizers
// (one item per parameter). The backward pass of Conv2d stays in one thread: the input gradients
// of all output channels add up in the same elements, in an order that a split by output
// channel would change.
//
// An executor: platform/esp32 (SecondCoreExecutor, a FreeRTOS task on the other core of an
// ESP32); TwoThreadSplit in parallel_split.hpp is the part of a two-thread executor that is the
// same everywhere.

#include <cstddef>
#include <limits>
#include <type_traits>

namespace edgeist {

// The work on the items [begin, end) of a parallel_for().
using ParallelBody = void (*)(void* context, std::size_t begin, std::size_t end) noexcept;

class ParallelExecutor {
public:
    // minimum_work: the work (multiply-adds, or as many simple steps) below which parallel_for()
    // does not hand anything over, because waking the helper would cost more than it saves.
    // chunk_work: the work of a chunk the threads take at a time. Small chunks balance the load
    // when the helper is interrupted (by the network, on an ESP32); each costs an atomic
    // operation and a call.
    constexpr ParallelExecutor(std::size_t minimum_work, std::size_t chunk_work) noexcept
        : minimum_work_(minimum_work)
        , chunk_work_(chunk_work)
    {
    }
    ParallelExecutor(const ParallelExecutor&) = delete;
    auto operator=(const ParallelExecutor&) -> ParallelExecutor& = delete;
    virtual ~ParallelExecutor() = default;

    // Calls body(context, begin, end) for ranges that together cover [0, count) exactly once,
    // normally `grain` items each, from the calling thread and from the helpers, in any order
    // and at the same time, and returns when all calls have returned. An executor that is busy
    // (with a call from another thread, or from inside a body) runs everything in the calling
    // thread.
    virtual auto run(std::size_t count, std::size_t grain, ParallelBody body, void* context) noexcept -> void = 0;

    [[nodiscard]] constexpr auto minimum_work() const noexcept -> std::size_t { return minimum_work_; }
    [[nodiscard]] constexpr auto chunk_work() const noexcept -> std::size_t { return chunk_work_; }

private:
    std::size_t minimum_work_;
    std::size_t chunk_work_;
};

// The executor of parallel_for(), or nullptr for none. Install it before the runtime is used,
// never while a kernel runs; it must outlive its use.
auto set_parallel_executor(ParallelExecutor* executor) noexcept -> void;
[[nodiscard]] auto parallel_executor() noexcept -> ParallelExecutor*;

namespace detail {
    extern ParallelExecutor* g_parallel_executor;

    // True when `count` items of `item_work` each are at least `minimum` work and more than one item.
    [[nodiscard]] constexpr auto worth_splitting(std::size_t count, std::size_t item_work, std::size_t minimum) noexcept -> bool
    {
        if (count < 2U) {
            return false;
        }
        if (item_work != 0U && count > std::numeric_limits<std::size_t>::max() / item_work) {
            return true;
        }
        return count * item_work >= minimum;
    }

    // Items per chunk: as many as make up `chunk_work`, at least one.
    [[nodiscard]] constexpr auto items_per_chunk(std::size_t item_work, std::size_t chunk_work) noexcept -> std::size_t
    {
        return item_work == 0U || item_work >= chunk_work ? 1U : chunk_work / item_work;
    }
} // namespace detail

// Runs body(begin, end) over the items [0, count), each of which costs about `item_work`
// operations: as body(0, count) in the calling thread when no executor is installed or the work
// is below its minimum, else on the executor, in chunks. The body must not throw, and its result
// must not depend on the ranges it is called for (see above).
template <typename Body>
inline auto parallel_for(std::size_t count, std::size_t item_work, Body&& body) noexcept -> void
{
    ParallelExecutor* executor = detail::g_parallel_executor;
    if (executor == nullptr || !detail::worth_splitting(count, item_work, executor->minimum_work())) {
        body(std::size_t { 0 }, count);
        return;
    }
    using Callable = std::remove_reference_t<Body>;
    executor->run(
        count, detail::items_per_chunk(item_work, executor->chunk_work()),
        [](void* context, std::size_t begin, std::size_t end) noexcept { (*static_cast<Callable*>(context))(begin, end); },
        const_cast<void*>(static_cast<const void*>(&body)));
}

} // namespace edgeist
