#include "edgeist/platform/esp8266/cycle_timer.hpp"

#include "esp_clk.h"
#include "esp_timer.h"

namespace edgeist::platform::esp8266 {

namespace {

    [[nodiscard]] auto cycle_count() noexcept -> std::uint32_t
    {
        std::uint32_t cycles = 0;
        __asm__ __volatile__("rsr %0, ccount" : "=a"(cycles));
        return cycles;
    }

} // namespace

auto CycleTimer::enable() noexcept -> bool
{
    return true;
}

auto CycleTimer::start() noexcept -> void
{
    start_us_ = esp_timer_get_time();
    start_cycles_ = cycle_count();
}

auto CycleTimer::elapsed_us() const noexcept -> std::uint64_t
{
    return static_cast<std::uint64_t>(esp_timer_get_time() - start_us_);
}

auto CycleTimer::elapsed_cycles() const noexcept -> std::uint64_t
{
    const std::uint32_t cycles = cycle_count() - start_cycles_;
    // The microsecond clock says how many times the 32-bit counter wrapped in between: take the
    // number of wraps that brings the count nearest to the estimate.
    const auto ticks_per_us = static_cast<std::uint64_t>(esp_clk_cpu_freq()) / 1000000U;
    const std::uint64_t estimate = elapsed_us() * ticks_per_us;
    const std::uint64_t below = estimate > cycles ? estimate - cycles : 0U;
    const std::uint64_t wraps = (below + (1ULL << 31U)) >> 32U;
    return (wraps << 32U) + cycles;
}

} // namespace edgeist::platform::esp8266
