#include "edgeist/runtime/parallel.hpp"

namespace edgeist {

namespace detail {
    // Set once at start-up (by the firmware of a board with a second core, or by a test), read
    // by every parallel_for(); a plain pointer, so that a target without atomic instructions links
    // the runtime as before.
    ParallelExecutor* g_parallel_executor = nullptr;
} // namespace detail

auto set_parallel_executor(ParallelExecutor* executor) noexcept -> void
{
    detail::g_parallel_executor = executor;
}

auto parallel_executor() noexcept -> ParallelExecutor*
{
    return detail::g_parallel_executor;
}

} // namespace edgeist
