#include "edgeist/platform/mcxn/cycle_timer.hpp"

#include "fsl_device_registers.h"

extern "C" uint32_t board_millis(void); // edgeist_board.h

namespace edgeist::platform::mcxn {

auto CycleTimer::enable() noexcept -> bool
{
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT = 0U;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
    return (DWT->CTRL & DWT_CTRL_NOCYCCNT_Msk) == 0U;
}

auto CycleTimer::start() noexcept -> void
{
    start_tick_ms_ = board_millis();
    start_cycles_ = DWT->CYCCNT;
}

auto CycleTimer::elapsed_cycles() const noexcept -> std::uint64_t
{
    const std::uint32_t cycles = DWT->CYCCNT - start_cycles_; // modulo 2^32
    const std::uint32_t ticks_ms = board_millis() - start_tick_ms_;
    // The millisecond tick tells how often the 32-bit counter wrapped; the counter gives the fine part.
    const std::uint64_t coarse = static_cast<std::uint64_t>(ticks_ms) * (SystemCoreClock / 1000U);
    const std::uint64_t wraps = coarse > cycles ? (coarse - cycles + 0x80000000ULL) >> 32U : 0U;
    return (wraps << 32U) + cycles;
}

auto CycleTimer::elapsed_us() const noexcept -> std::uint64_t
{
    const std::uint64_t cycles_per_us = SystemCoreClock / 1000000U;
    return cycles_per_us == 0U ? 0U : elapsed_cycles() / cycles_per_us;
}

} // namespace edgeist::platform::mcxn
