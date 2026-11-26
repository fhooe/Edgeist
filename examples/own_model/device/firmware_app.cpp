// The device program as the application of a board firmware (boards/): the same run_model.cpp
// as on the PC, with static buffers, the flash of the board for the checkpoints and its clock.
//
// The firmware of every board calls edgeist_app_run() once, after the board and its console
// are up (boards/common/include/edgeist_app.h). Built with (README.md, "On a microcontroller"):
//
//   cmake --preset nucleo-h563zi-release -B build/own-model-h563
//         -DOWN_MODEL=examples/own_model/vision -C examples/own_model/firmware.cmake
//
// which sets EDGEIST_BOARD_APP=custom, this file and run_model.cpp as EDGEIST_BOARD_APP_SOURCES,
// and the three files of the model as EDGEIST_BOARD_MODEL, _TRAINABLE and _SAMPLES. The firmware
// links them in with boards/common/app/assets.S, as embed.S does on the PC.
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "board_platform.hpp" // edgeist::board::FlashDriver: the flash driver of this board's chip
#include "edgeist_app.h"
#include "edgeist_board.h" // board_millis(), board_led(), board_storage_region()
#include "edgeist_board_config.h" // EDGEIST_BOARD_ARENA_BYTES, EDGEIST_BOARD_TRAINABLE_BYTES: from the build
#include "run_model.hpp"

extern "C" {
// boards/common/app/assets.S: the files the firmware was built with, in flash.
extern const std::uint8_t edgeist_model_start[];
extern const std::uint8_t edgeist_model_end[];
extern const std::uint8_t edgeist_trainable_start[];
extern const std::uint8_t edgeist_trainable_end[];
extern const std::uint8_t edgeist_samples_start[];
extern const std::uint8_t edgeist_samples_end[];
}

namespace {

// All memory of the application, known when the firmware is linked. Nothing is allocated later.
alignas(16) std::array<std::byte, EDGEIST_BOARD_ARENA_BYTES> g_arena; // activations, gradients, optimizer state
alignas(16) std::array<std::byte, EDGEIST_BOARD_TRAINABLE_BYTES> g_weights; // the weights in RAM: the size of model_trainable.hex
std::array<float, 1024> g_input; // the largest model input this build takes
std::array<float, 64> g_output;
std::array<float, 64> g_target;

auto blob(const std::uint8_t* first, const std::uint8_t* last) noexcept -> edgeist::ConstByteSpan
{
    return edgeist::ConstByteSpan(reinterpret_cast<const std::byte*>(first), static_cast<std::size_t>(last - first));
}

auto microseconds() noexcept -> std::uint32_t
{
    return board_millis() * 1000U; // the board's millisecond tick is enough for a mean over the test samples
}

} // namespace

extern "C" void edgeist_app_run(void)
{
    std::printf("\r\nEdgeist %s on %s: a model of your own\r\n", EDGEIST_BOARD_VERSION, board_name());

    own_model::Memory memory;
    memory.weights = edgeist::ByteSpan(g_weights.data(), g_weights.size());
    memory.arena = edgeist::ByteSpan(g_arena.data(), g_arena.size());
    memory.input = edgeist::Span<float>(g_input.data(), g_input.size());
    memory.output = edgeist::Span<float>(g_output.data(), g_output.size());
    memory.target = edgeist::Span<float>(g_target.data(), g_target.size());

    // The checkpoint region of the board: two slots of flash that its linker script or its
    // partition table sets aside. Retrained weights are found there after a reset.
    static edgeist::board::FlashDriver flash;
    const std::uint8_t* region = nullptr;
    std::size_t region_bytes = 0;
    board_storage_region(&region, &region_bytes);
    own_model::Device device;
    if (flash.init(reinterpret_cast<std::uintptr_t>(region), region_bytes).ok()) {
        device.checkpoint_flash = &flash;
    }
    device.microseconds = microseconds;

    const int status = own_model::run(blob(edgeist_model_start, edgeist_model_end), blob(edgeist_trainable_start, edgeist_trainable_end),
        blob(edgeist_samples_start, edgeist_samples_end), memory, device);
    board_led(status == 0 ? BOARD_LED_OK : BOARD_LED_ERROR, 1);
}
