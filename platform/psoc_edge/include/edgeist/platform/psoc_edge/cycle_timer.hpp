#pragma once

// Interval timer on the Cortex-M55 cycle counter (DWT->CYCCNT), extended by the board's
// millisecond tick (psoc_edge_port.h) so that intervals longer than one counter wrap (about 21 s
// at 200 MHz) are still measured to the cycle.

#include <cstdint>

namespace edgeist::platform::psoc_edge {

class CycleTimer {
public:
    // Enables the cycle counter. Returns false if the core has none.
    static auto enable() noexcept -> bool;

    auto start() noexcept -> void;
    // CPU cycles / microseconds since start(). Valid while the board's tick runs.
    [[nodiscard]] auto elapsed_cycles() const noexcept -> std::uint64_t;
    [[nodiscard]] auto elapsed_us() const noexcept -> std::uint64_t;

private:
    std::uint32_t start_cycles_ { 0 };
    std::uint32_t start_tick_ms_ { 0 };
};

} // namespace edgeist::platform::psoc_edge
