// A model of your own on a device: the calls of Edgeist in the order a device makes them
// (run_model.cpp). The same file is the program on the PC (main_host.cpp) and the application of
// a board firmware (firmware_app.cpp); it knows neither.
#pragma once

#include <cstdint>

#include "edgeist/edgeist.hpp"

namespace own_model {

// All memory of a run. The caller owns it; Edgeist takes its buffers from `arena` during
// ModelRuntime::init and allocates nothing in an inference or a training call.
struct Memory {
    edgeist::ByteSpan weights; // RAM copy of the weights that training changes: the size of model_trainable.hex
    edgeist::ByteSpan arena; // activations, gradients, optimizer state: MemoryPlanner::estimate says how much
    edgeist::Span<float> input; // one model input
    edgeist::Span<float> output; // one model output
    edgeist::Span<float> target; // one target of the training
};

// What the device adds, both optional.
struct Device {
    edgeist::FlashDriver* checkpoint_flash { nullptr }; // where retrained weights survive a reset; nullptr: nowhere
    std::uint32_t (*microseconds)() { nullptr }; // a clock, for the time of an inference; nullptr: not measured
};

struct Result {
    std::uint32_t generation_loaded { 0 }; // of the checkpoint the weights came from; 0: the weights of the firmware
    std::uint32_t generation_committed { 0 }; // of the checkpoint written after the retraining; 0: none
    bool compared_with_pc { false }; // the outputs were compared with those of the PC (only with the weights of the firmware)
    float largest_difference { 0.0F }; // between the outputs of the device and those of the PC, before the retraining
    float metric_before { 0.0F }; // share of the test samples the model gets right, or its mean absolute error
    float metric_after { 0.0F };
    float loss_first_epoch { 0.0F };
    float loss_last_epoch { 0.0F };
    bool classification { true };
};

// Validates the model, plans its memory, runs it on the test samples, retrains it on the
// training samples, runs it again and commits the retrained weights. Prints what it does.
// Returns 0 when every call worked and the device computed what the PC computed. The outputs of
// the PC in the samples belong to the weights the firmware was built with: a device that starts
// from a checkpoint of retrained weights is not compared with them.
[[nodiscard]] auto run(edgeist::ConstByteSpan model, edgeist::ConstByteSpan factory_weights, edgeist::ConstByteSpan samples,
    Memory memory, Device device = {}, Result* result = nullptr) noexcept -> int;

} // namespace own_model
