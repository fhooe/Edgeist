#pragma once

// Interval timer on the Cortex-M7 cycle counter (DWT->CYCCNT), extended by the HAL
// millisecond tick so that intervals longer than one counter wrap (about 19.9 s at 216 MHz)
// are still measured to the cycle. Same interface as edgeist::platform::stm32h5::CycleTimer.

#include <cstdint>

namespace edgeist::platform::stm32f7 {

class CycleTimer {
public:
    // Unlocks and enables the cycle counter. Returns false if the core has none.
    static auto enable() noexcept -> bool;

    auto start() noexcept -> void;
    // CPU cycles / microseconds since start(). Valid while the HAL tick runs.
    [[nodiscard]] auto elapsed_cycles() const noexcept -> std::uint64_t;
    [[nodiscard]] auto elapsed_us() const noexcept -> std::uint64_t;

private:
    std::uint32_t start_cycles_ { 0 };
    std::uint32_t start_tick_ms_ { 0 };
};

} // namespace edgeist::platform::stm32f7
