#pragma once

// Interval timer on the Cortex-M33 cycle counter (DWT->CYCCNT), extended by the board's
// millisecond tick so that intervals longer than one counter wrap (about 28.6 s at 150 MHz)
// stay exact. Same interface as edgeist::platform::stm32h5::CycleTimer.
//
// The MCUXpresso SDK has no global tick like HAL_GetTick(): the timer uses board_millis()
// of edgeist_board.h, which every board provides.

#include <cstdint>

namespace edgeist::platform::mcxn {

class CycleTimer {
public:
    // Enables the cycle counter. Returns false if the core has none.
    static auto enable() noexcept -> bool;

    auto start() noexcept -> void;
    [[nodiscard]] auto elapsed_cycles() const noexcept -> std::uint64_t;
    [[nodiscard]] auto elapsed_us() const noexcept -> std::uint64_t;

private:
    std::uint32_t start_cycles_ { 0 };
    std::uint32_t start_tick_ms_ { 0 };
};

} // namespace edgeist::platform::mcxn
