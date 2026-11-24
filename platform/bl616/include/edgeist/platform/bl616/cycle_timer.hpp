#pragma once

// Interval timer on the cycle counter of the RISC-V core of a Bouffalo Lab BL616/BL618 (mcycle and
// mcycleh, 64 bits, read in machine mode): no wrap to account for. Same interface as
// edgeist::platform::stm32f7::CycleTimer.

#include <cstdint>

namespace edgeist::platform::bl616 {

class CycleTimer {
public:
    // Lets the counter run (mcountinhibit) and checks that it counts. Returns false if it does not.
    static auto enable() noexcept -> bool;

    auto start() noexcept -> void;
    // CPU cycles / microseconds since start().
    [[nodiscard]] auto elapsed_cycles() const noexcept -> std::uint64_t;
    [[nodiscard]] auto elapsed_us() const noexcept -> std::uint64_t;

private:
    std::uint64_t start_cycles_ { 0 };
};

} // namespace edgeist::platform::bl616
