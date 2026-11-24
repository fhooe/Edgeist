#include "edgeist/platform/linux/cycle_timer.hpp"

#include <cstdio>
#include <ctime>

namespace edgeist::platform::linux_os {

namespace {

    std::uint64_t g_core_khz = 0U;

    auto now_ns() noexcept -> std::int64_t
    {
        timespec now {};
        clock_gettime(CLOCK_MONOTONIC, &now);
        return static_cast<std::int64_t>(now.tv_sec) * 1000000000LL + now.tv_nsec;
    }

} // namespace

auto CycleTimer::enable() noexcept -> bool
{
    if (g_core_khz == 0U) {
        std::FILE* file = std::fopen("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq", "re");
        unsigned long khz = 0UL;
        if (file != nullptr) {
            if (std::fscanf(file, "%lu", &khz) != 1) {
                khz = 0UL;
            }
            std::fclose(file);
        }
        g_core_khz = khz;
    }
    return true;
}

auto CycleTimer::start() noexcept -> void
{
    start_ns_ = now_ns();
}

auto CycleTimer::elapsed_ns() const noexcept -> std::uint64_t
{
    const std::int64_t elapsed = now_ns() - start_ns_;
    return elapsed > 0 ? static_cast<std::uint64_t>(elapsed) : 0U;
}

auto CycleTimer::elapsed_us() const noexcept -> std::uint64_t
{
    return elapsed_ns() / 1000U;
}

auto CycleTimer::elapsed_cycles() const noexcept -> std::uint64_t
{
    return elapsed_ns() * g_core_khz / 1000000U;
}

} // namespace edgeist::platform::linux_os
