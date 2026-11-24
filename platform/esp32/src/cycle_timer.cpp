#include "edgeist/platform/esp32/cycle_timer.hpp"

#include "esp_cpu.h"
#include "esp_rom_sys.h"
#include "esp_timer.h"

namespace edgeist::platform::esp32 {

auto CycleTimer::enable() noexcept -> bool
{
    return true;
}

auto CycleTimer::start() noexcept -> void
{
    start_us_ = esp_timer_get_time();
    start_cycles_ = static_cast<std::uint32_t>(esp_cpu_get_cycle_count());
}

auto CycleTimer::elapsed_us() const noexcept -> std::uint64_t
{
    return static_cast<std::uint64_t>(esp_timer_get_time() - start_us_);
}

auto CycleTimer::elapsed_cycles() const noexcept -> std::uint64_t
{
    const std::uint32_t cycles = static_cast<std::uint32_t>(esp_cpu_get_cycle_count()) - start_cycles_;
    // The microsecond clock says how many times the 32-bit counter wrapped in between: take the
    // number of wraps that brings the count nearest to the estimate.
    const std::uint64_t estimate = elapsed_us() * static_cast<std::uint64_t>(esp_rom_get_cpu_ticks_per_us());
    const std::uint64_t below = estimate > cycles ? estimate - cycles : 0U;
    const std::uint64_t wraps = (below + (1ULL << 31U)) >> 32U;
    return (wraps << 32U) + cycles;
}

} // namespace edgeist::platform::esp32
