#pragma once

// Layer-range ("partition") execution.
//
// A ModelRuntime normally owns every layer of an NMCF model. For distributed
// training and inference it can instead own one contiguous range
// [first_layer, last_layer). Activations enter and leave a partition as
// float32 spans, gradients travel the other way; only the partition that owns
// the model's last layer evaluates the loss. Buffers are planned for the
// layers of the range only.
//
// One tensor crosses a partition boundary: the output of the last layer before
// it. In a model with skip connections a boundary is therefore valid only where
// no layer behind it reads anything older (is_valid_partition_cut). In a plain
// chain every boundary is valid.
//
// A runtime may be given the complete model image or the partition image of its
// range (partition_image.hpp, doc/file_format.md section 3.3), which holds the
// parameters of that range only; the functions below that work on layer headers
// alone (describe_partition, is_valid_partition_cut, next_parameter_block) see
// the whole model in both.

#include <cstddef>
#include <cstdint>

#include "edgeist/runtime/model_format.hpp"
#include "edgeist/runtime/span.hpp"
#include "edgeist/runtime/status.hpp"

namespace edgeist {

inline constexpr std::uint32_t kPartitionEnd = 0xFFFFFFFFU;

struct PartitionConfig {
    std::uint32_t first_layer { 0 };
    std::uint32_t last_layer { kPartitionEnd }; // exclusive; kPartitionEnd means "through the last layer"
};

enum class ForwardMode : std::uint8_t {
    Inference = 0, // inference data type, nothing is retained
    Training = 1, // training data type, activations/masks are retained for the backward pass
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
// empty or out-of-range partition, and for a partition whose first or last boundary
// cuts a skip connection (the message says which of the two it is). A model that the
// runtime does not execute is turned down with the status of that check
// (pending_features.hpp; require_supported_graph and plan_graph in graph_plan.hpp).
//
// A partition image (doc/file_format.md, section 3.3; ModelInfo::partition_image) holds the
// parameters of its own layer range only: for it, every other range is turned down with
// InvalidArgument. ModelRuntime::init and MemoryPlanner::estimate go through this function,
// so a runtime executes exactly the layers whose parameters its image holds.
[[nodiscard]] auto resolve_partition(const ModelInfo& info, PartitionConfig partition, PartitionRange& out) noexcept -> Status;

// The same checks and sizes for a range that another node of a cluster executes: everything
// resolve_partition() checks except that the image holds the parameters of the range. A
// node with a partition image resolves the partition table of its cluster with it
// (validate_partition_table in edgeist/distributed/node.hpp); the layer headers of every
// layer are part of every image.
[[nodiscard]] auto describe_partition(const ModelInfo& info, PartitionConfig partition, PartitionRange& out) noexcept -> Status;

// True when a partition may begin with layer `boundary`, i.e. when the model can be cut
// between layer `boundary - 1` and layer `boundary`: no layer from `boundary` on reads a
// tensor other than the outputs of the layers from `boundary - 1` on. Then the output of
// layer `boundary - 1` is all that the partitions behind the cut need. Boundary 0 (the
// model input) and boundary info.layers.size() (the model output) are always valid; a
// larger value is not. The function looks at the predecessor tables only.
[[nodiscard]] auto is_valid_partition_cut(const ModelInfo& info, std::size_t boundary) noexcept -> bool;

// Lists the valid cuts strictly inside the model (0 < boundary < info.layers.size()) in
// ascending order. `count` is always set to their number. BufferTooSmall, without writing
// to `cuts`, when the span holds fewer entries; pass an empty span to ask for the number.
[[nodiscard]] auto valid_partition_cuts(const ModelInfo& info, Span<std::uint32_t> cuts, std::size_t& count) noexcept -> Status;

// One contiguous block of the trainable image that belongs to a layer.
struct ParameterBlock {
    // Byte offset in the complete trainable image. For a partition image subtract
    // ModelInfo::partition_image.trainable_offset to address its own trainable image.
    std::size_t offset { 0 };
    std::size_t bytes { 0 };
    std::size_t layer { 0 };
};

// Enumerates the trainable-image blocks (weights, then bias, per layer) of the layers in
// `range`. Start with cursor = 0 and call until it returns false. Used to synchronise
// the weights a partition owns without sending the whole image. Works on the layer headers
// alone: a node with a partition image enumerates the blocks of every node.
[[nodiscard]] auto next_parameter_block(const ModelInfo& info, const PartitionRange& range, std::size_t& cursor,
    ParameterBlock& block) noexcept -> bool;

} // namespace edgeist
