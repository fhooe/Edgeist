#include "edgeist/platform/bl616/cycle_timer.hpp"

#include "edgeist/platform/bl616/bl616_port.h"

namespace edgeist::platform::bl616 {

namespace {

    // The 64-bit counter in two halves: the high half read again tells whether the low half wrapped
    // in between.
    [[nodiscard]] auto read_cycles() noexcept -> std::uint64_t
    {
        std::uint32_t high = 0;
        std::uint32_t low = 0;
        std::uint32_t again = 0;
        do {
            __asm__ volatile("csrr %0, mcycleh" : "=r"(high));
            __asm__ volatile("csrr %0, mcycle" : "=r"(low));
            __asm__ volatile("csrr %0, mcycleh" : "=r"(again));
        } while (high != again);
        return (static_cast<std::uint64_t>(high) << 32U) | low;
    }

} // namespace

auto CycleTimer::enable() noexcept -> bool
{
    // Bit 0 of mcountinhibit stops mcycle; the reset value of the E907 lets it run, but a boot
    // loader may have stopped it.
    __asm__ volatile("csrci mcountinhibit, 1" ::: "memory");
    const std::uint64_t first = read_cycles();
    for (int i = 0; i < 16; ++i) {
        __asm__ volatile("nop");
    }
    return read_cycles() != first;
}

auto CycleTimer::start() noexcept -> void
{
    start_cycles_ = read_cycles();
}

auto CycleTimer::elapsed_cycles() const noexcept -> std::uint64_t
{
    return read_cycles() - start_cycles_;
}

auto CycleTimer::elapsed_us() const noexcept -> std::uint64_t
{
    const std::uint64_t cycles_per_us = bl616_port_core_clock_hz() / 1000000U;
    return cycles_per_us == 0U ? 0U : elapsed_cycles() / cycles_per_us;
}

} // namespace edgeist::platform::bl616
