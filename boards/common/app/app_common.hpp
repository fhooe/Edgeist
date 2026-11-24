// Shared pieces of the default Edgeist application (boards/common/app): buffers, the
// embedded sample records, status handling and the engine that runs a model either on
// this board or, on node 0 of a cluster, through the coordinator.
//
// Board-independent: the board is reached through edgeist_board.h and edgeist_net.h, the
// Edgeist drivers of the chip through board_platform.hpp (boards/<name>/edgeist).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "board_platform.hpp" // edgeist::board::CycleTimer, edgeist::board::FlashDriver
#include "edgeist/distributed/node.hpp"
#include "edgeist/edgeist.hpp"
#include "edgeist_board_config.h"

namespace edgeist::app {

// A sample record: 784 little-endian float32 pixel values followed by one label byte.
inline constexpr std::size_t kPixels = 784;
inline constexpr std::size_t kRecordBytes = kPixels * sizeof(float) + 1U;
inline constexpr std::size_t kMaxClasses = 64;

using CycleTimer = edgeist::board::CycleTimer;

// Input, output and one-hot target of one sample (app_common.cpp).
extern std::array<float, kPixels> g_input;
extern std::array<float, kMaxClasses> g_output;
extern std::array<float, kMaxClasses> g_target;

[[nodiscard]] auto blob(const std::uint8_t* first, const std::uint8_t* last) noexcept -> ConstByteSpan;

auto print_status(const char* what, Status status) noexcept -> void;
// Prints `value` with three decimals without pulling floating-point printf into the image.
auto print_milli(const char* label, float value, const char* unit) noexcept -> void;
// Stops with the error LED on. The network keeps running so the board still answers a ping.
[[noreturn]] auto halt(const char* what, Status status) noexcept -> void;
auto check(Status status, const char* what) noexcept -> void;

// The embedded sample records (App assets, see assets.S).
struct Samples {
    ConstByteSpan records;
    std::size_t count { 0 };
    std::size_t classes { 0 };

    // Copies record `index` into g_input and returns its label.
    [[nodiscard]] auto load(std::size_t index) const noexcept -> std::size_t;
    // Sets g_target to the one-hot vector of `label`.
    auto set_target(std::size_t label) const noexcept -> void;
};

// Inference and training on this board's runtime or, on node 0 of a cluster, through the coordinator.
struct Engine {
    ModelRuntime* runtime { nullptr };
    distributed::Coordinator* coordinator { nullptr };

    [[nodiscard]] auto inference(ConstSpan<float> input, Span<float> output) const noexcept -> Status;
#if EDGEIST_ENABLE_TRAINING
    [[nodiscard]] auto begin_micro_batch() const noexcept -> Status;
    [[nodiscard]] auto train_sample(ConstSpan<float> input, ConstSpan<float> target, float& loss) const noexcept -> Status;
    [[nodiscard]] auto apply_updates(std::uint32_t samples) const noexcept -> Status;
#endif
};

} // namespace edgeist::app
