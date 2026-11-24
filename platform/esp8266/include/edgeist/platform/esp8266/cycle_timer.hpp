#pragma once

// Interval timer on the cycle counter of the ESP8266's Xtensa L106 core (CCOUNT), extended by the
// SDK's microsecond clock (esp_timer) so that intervals longer than one counter wrap (about 26.8 s
// at 160 MHz) are still measured to the cycle. Same interface as
// edgeist::platform::esp32::CycleTimer.

#include <cstdint>

namespace edgeist::platform::esp8266 {

class CycleTimer {
public:
    // The counter always runs; returns true.
    static auto enable() noexcept -> bool;

    auto start() noexcept -> void;
    // CPU cycles / microseconds since start().
    [[nodiscard]] auto elapsed_cycles() const noexcept -> std::uint64_t;
    [[nodiscard]] auto elapsed_us() const noexcept -> std::uint64_t;

private:
    std::uint32_t start_cycles_ { 0 };
    std::int64_t start_us_ { 0 };
};

} // namespace edgeist::platform::esp8266
