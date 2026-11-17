#pragma once

// Layer-range ("partition") execution.
//
// A ModelRuntime normally owns every layer of an NMCF model. For distributed
// training and inference it can instead own one contiguous range
// [first_layer, last_layer). Activations enter and leave a partition as
// float32 spans, gradients travel the other way; only the partition that owns
// the model's last layer evaluates the loss. Buffers are planned for the
// layers of the range only.

#include <cstddef>
#include <cstdint>

#include "edgeist/runtime/model_format.hpp"
#include "edgeist/runtime/status.hpp"

namespace edgeist {

inline constexpr std::uint32_t kPartitionEnd = 0xFFFFFFFFU;

struct PartitionConfig {
    std::uint32_t first_layer { 0 };
    std::uint32_t last_layer { kPartitionEnd }; // exclusive; kPartitionEnd means "through the last layer"
};

enum class ForwardMode : std::uint8_t {
    Inference = 0, // inference data type, nothing is retained
    Training = 1,  // training data type, activations/masks are retained for the backward pass
};

struct PartitionRange {
    std::size_t first { 0 };
    std::size_t last { 0 }; // exclusive
    std::size_t input_elements { 0 };
    std::size_t output_elements { 0 };
    bool whole_model { true };
    bool owns_last_layer { true };
};

// Checks the range against the model and fills in sizes. InvalidArgument for an
// empty or out-of-range partition.
[[nodiscard]] auto resolve_partition(const ModelInfo& info, PartitionConfig partition, PartitionRange& out) noexcept -> Status;

// One contiguous block of the trainable image that belongs to a layer.
struct ParameterBlock {
    std::size_t offset { 0 }; // byte offset in the trainable image
    std::size_t bytes { 0 };
    std::size_t layer { 0 };
};

// Enumerates the trainable-image blocks (weights, then bias, per layer) of the layers in
// `range`. Start with cursor = 0 and call until it returns false. Used to synchronise
// the weights a partition owns without sending the whole image.
[[nodiscard]] auto next_parameter_block(const ModelInfo& info, const PartitionRange& range, std::size_t& cursor,
    ParameterBlock& block) noexcept -> bool;

} // namespace edgeist
