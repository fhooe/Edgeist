#include "app_common.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "edgeist_board.h"
#include "edgeist_net.h"

namespace edgeist::app {

alignas(4) std::array<float, kPixels> g_input;
std::array<float, kMaxClasses> g_output;
std::array<float, kMaxClasses> g_target;

auto blob(const std::uint8_t* first, const std::uint8_t* last) noexcept -> ConstByteSpan
{
    return ConstByteSpan(reinterpret_cast<const std::byte*>(first), static_cast<std::size_t>(last - first));
}

auto print_status(const char* what, Status status) noexcept -> void
{
    const auto code = to_string(status.code);
    std::printf("%s: %.*s: %.*s\r\n", what, static_cast<int>(code.size()), code.data(), static_cast<int>(status.message.size()),
        status.message.data());
}

auto print_milli(const char* label, float value, const char* unit) noexcept -> void
{
    const bool negative = value < 0.0F;
    const auto milli = static_cast<std::uint32_t>((negative ? -value : value) * 1000.0F + 0.5F);
    std::printf("%s%s%lu.%03lu%s", label, negative ? "-" : "", static_cast<unsigned long>(milli / 1000U),
        static_cast<unsigned long>(milli % 1000U), unit);
}

auto halt(const char* what, Status status) noexcept -> void
{
    print_status(what, status);
    std::printf("Edgeist: stopped\r\n");
    board_led(BOARD_LED_OK, 0);
    board_led(BOARD_LED_ERROR, 1);
    for (;;) {
        edgeist_net_poll();
    }
}

auto check(Status status, const char* what) noexcept -> void
{
    if (!status.ok()) {
        halt(what, status);
    }
}

auto Samples::load(std::size_t index) const noexcept -> std::size_t
{
    const auto* record = records.data() + index * kRecordBytes;
    std::memcpy(g_input.data(), record, kPixels * sizeof(float));
    return static_cast<std::size_t>(record[kPixels * sizeof(float)]);
}

auto Samples::set_target(std::size_t label) const noexcept -> void
{
    std::fill(g_target.begin(), g_target.end(), 0.0F);
    g_target[label] = 1.0F;
}

auto Engine::inference(ConstSpan<float> input, Span<float> output) const noexcept -> Status
{
    return coordinator != nullptr ? coordinator->inference(input, output) : runtime->inference(input, output);
}

#if EDGEIST_ENABLE_TRAINING
auto Engine::begin_micro_batch() const noexcept -> Status
{
    return coordinator != nullptr ? coordinator->begin_micro_batch() : runtime->begin_micro_batch();
}

auto Engine::train_sample(ConstSpan<float> input, ConstSpan<float> target, float& loss) const noexcept -> Status
{
    return coordinator != nullptr ? coordinator->train_sample(input, target, &loss) : runtime->train_sample(input, target, &loss);
}

auto Engine::apply_updates(std::uint32_t samples) const noexcept -> Status
{
    return coordinator != nullptr ? coordinator->apply_updates(samples) : runtime->apply_updates(samples);
}
#endif

} // namespace edgeist::app
