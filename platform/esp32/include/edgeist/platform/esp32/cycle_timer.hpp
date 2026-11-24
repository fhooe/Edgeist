#pragma once

// Interval timer on the cycle counter of the core (CCOUNT of the Xtensa ESP32, the performance
// counter of the RISC-V ESP32-C6; esp_cpu_get_cycle_count() reads either), extended by ESP-IDF's
// microsecond clock (esp_timer) so that intervals longer than one counter wrap (about 17.9 s at
// 240 MHz, 26.8 s at 160 MHz) are still measured to the cycle. Same interface as
// edgeist::platform::stm32f7::CycleTimer.
//
// The counter belongs to the core: start() and elapsed_cycles() must run on the same core. The
// firmware runs the application in a task pinned to one core (boards/common/firmware/main_espidf.c).

#include <cstdint>

namespace edgeist::platform::esp32 {

class CycleTimer {
public:
    // The counter always runs on the ESP32; returns true.
    static auto enable() noexcept -> bool;

    auto start() noexcept -> void;
    // CPU cycles / microseconds since start().
    [[nodiscard]] auto elapsed_cycles() const noexcept -> std::uint64_t;
    [[nodiscard]] auto elapsed_us() const noexcept -> std::uint64_t;

private:
    std::uint32_t start_cycles_ { 0 };
    std::int64_t start_us_ { 0 };
};

} // namespace edgeist::platform::esp32
