#pragma once

// Interval timer of a Linux board on the monotonic clock (clock_gettime(CLOCK_MONOTONIC), to the
// nanosecond). User space cannot read the cycle counter of the core without help from the kernel,
// so the cycles are the time multiplied by the core clock: cpufreq's maximum, which the core runs
// at under the load of the kernels. Same interface as edgeist::platform::esp32::CycleTimer.

#include <cstdint>

namespace edgeist::platform::linux_os {

class CycleTimer {
public:
    // Reads the core clock once; true (the clock always runs).
    static auto enable() noexcept -> bool;

    auto start() noexcept -> void;
    // Cycles (time times the core clock) / microseconds since start().
    [[nodiscard]] auto elapsed_cycles() const noexcept -> std::uint64_t;
    [[nodiscard]] auto elapsed_us() const noexcept -> std::uint64_t;

private:
    [[nodiscard]] auto elapsed_ns() const noexcept -> std::uint64_t;

    std::int64_t start_ns_ { 0 };
};

} // namespace edgeist::platform::linux_os
