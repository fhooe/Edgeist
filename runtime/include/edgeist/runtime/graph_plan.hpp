#pragma once

// Layer graphs: which tensor a layer reads, how long a tensor is needed, and what the
// runtime therefore has to keep. doc/graph_execution.md describes the whole design.
//
// Tensors. A model with L layers has L + 1 tensors. Tensor 0 is the model input and
// tensor i + 1 is the output of layer i; the model output is tensor L. A layer reads the
// tensors that its predecessor table names (LayerInfo::predecessors): one, or two for
// the binary layers. Layers are executed in file order, and a layer only reads tensors
// of earlier layers, so the file order is a topological order of the graph.
//
// Supported graphs (require_supported_graph): every layer but the last has at least one
// reader. A tensor may have any number of readers, so skip connections and parallel
// branches are graphs like any other. The model input is read by layer 0 only; the
// reader of the model format already guarantees that.
//
// Lifetimes (plan_graph). A tensor that only the layer directly behind its producer
// reads never outlives that layer: it travels through the two ping-pong activation
// buffers, as every tensor of a plain chain does. A tensor with a reader further behind
// is *held*: it gets a hold slot from its production to its last reader. Two tensors
// share a slot when the last reader of one runs before the layer that produces the
// other. The backward pass keeps the gradient of a held tensor in a slot of the same
// size for the same span of layers, in which the gradients of all its readers are
// summed. plan_graph assigns the slots in one pass over the layers in reverse order.
//
// The backward pass (BackwardPlan). Training keeps tensors for the backward pass, and the
// backward pass does not always run through all layers of a range: it ends at the first
// layer that the training mode trains (training_plan.hpp). plan_graph is told which layers
// the pass runs through and marks only what these layers need: the copies of their inputs,
// the outputs of those with a fused activation, and the gradient slots of the held tensors
// whose gradient somebody reads.

#include <array>
#include <cstddef>
#include <limits>

#include "edgeist/runtime/model_format.hpp"
#include "edgeist/runtime/partition.hpp"
#include "edgeist/runtime/span.hpp"
#include "edgeist/runtime/status.hpp"

namespace edgeist {

// Tensors that can be held at the same time. A chain needs none, a network of residual
// blocks two; plan_graph, and with it resolve_partition, fails with UnsupportedLayer for a
// layer range that needs more.
inline constexpr std::size_t kMaxHoldSlots = 16;

inline constexpr std::size_t kNoTensorIndex = std::numeric_limits<std::size_t>::max();

// Tensor that layer `layer_index` writes.
[[nodiscard]] constexpr auto output_tensor(std::size_t layer_index) noexcept -> std::size_t
{
    return layer_index + 1U;
}

// Tensor that input `input` (0, or 1 for the second input of a binary layer) of `layer`
// reads.
[[nodiscard]] constexpr auto input_tensor(const LayerInfo& layer, std::size_t input) noexcept -> std::size_t
{
    const auto predecessor = layer.predecessors[input];
    return predecessor == kPredecessorModelInput ? 0U : static_cast<std::size_t>(predecessor) + 1U;
}

// True when `layer` reads `tensor` with any of its inputs.
[[nodiscard]] constexpr auto layer_reads_tensor(const LayerInfo& layer, std::size_t tensor) noexcept -> bool
{
    return input_tensor(layer, 0U) == tensor || (layer_input_count(layer.id) > 1U && input_tensor(layer, 1U) == tensor);
}

// Checks that the predecessor tables describe a graph the runtime executes:
//
// - InvalidModel when a layer names itself, a later layer or (other than layer 0) the
//   model input. ModelView::validate never produces such a ModelInfo.
// - UnsupportedLayer when the output of a layer other than the last one is not read by
//   any layer. Such a layer could not influence the model output.
//
// resolve_partition() calls this, and with it ModelRuntime::init, MemoryPlanner::estimate
// and the distributed nodes.
[[nodiscard]] auto require_supported_graph(const ModelInfo& info) noexcept -> Status;

// The layers of a range that its backward pass is planned for. plan_backward() in
// training_plan.hpp derives it from the training mode; none() and all() are the two plans
// that do not depend on a mode.
struct BackwardPlan {
    // First layer of the range that the pass runs through: it runs from the last layer of
    // the range back to this one. Equal to the end of the range when there is no pass.
    std::size_t first_layer { 0 };
    // False without a backward pass: inference, or a range in front of every trained layer.
    bool runs { false };
    // The pass reaches the first layer of the range, so the gradient at the input of the
    // range exists (backward_partition() can return it).
    bool input_gradient { false };
    // First layer of the model that the training mode trains (the layer count: none).
    std::size_t first_trained { 0 };

    // No backward pass: nothing is saved and no gradient is kept.
    [[nodiscard]] static constexpr auto none(const PartitionRange& range) noexcept -> BackwardPlan
    {
        return BackwardPlan { range.last, false, false, range.last };
    }

    // A pass through all layers of the range.
    [[nodiscard]] static constexpr auto all(const PartitionRange& range) noexcept -> BackwardPlan
    {
        return BackwardPlan { range.first, true, true, range.first };
    }

    // True when the pass runs through layer `layer` (a layer of the range).
    [[nodiscard]] constexpr auto runs_through(std::size_t layer) const noexcept -> bool
    {
        return runs && layer >= first_layer;
    }

    // True when somebody reads the gradient of `tensor` (a tensor of the range): the layer
    // that produced it is part of the pass, or it is the input of the range and the pass
    // gets that far. The gradient at the input of the first layer of a shortened pass is
    // not read by anybody.
    [[nodiscard]] constexpr auto gradient_is_read(std::size_t tensor) const noexcept -> bool
    {
        return runs && (tensor > first_layer || (input_gradient && tensor == first_layer));
    }
};

// Where one tensor of an owned layer range lives. Tensors outside the range keep the
// defaults.
struct TensorPlan {
    // Element count: the output of the producing layer; for the input of the range, what
    // its first layer reads.
    std::size_t elements { 0 };
    // Last layer of the range that reads the tensor; kNoTensorIndex for the output of
    // the range, which no layer of the range reads.
    std::size_t last_reader { kNoTensorIndex };
    // Hold slot of a tensor with a reader behind the layer that directly follows its
    // producer; kNoTensorIndex for a tensor that lives in the ping-pong buffers.
    std::size_t hold_slot { kNoTensorIndex };
    // Training keeps a copy for the backward pass: the tensor is the input of a layer
    // other than Add that the pass runs through, or the output of such a layer with a
    // fused activation (whose derivative is computed from that output). Always false
    // without a backward pass.
    bool saved { false };
    // A held tensor whose gradient the backward pass sums in a gradient slot
    // (BackwardPlan::gradient_is_read). Always false for a tensor that is not held.
    bool gradient_held { false };
};

struct GraphPlan {
    std::size_t hold_slot_count { 0 };
    // Elements of every hold slot: the largest tensor assigned to it.
    std::array<std::size_t, kMaxHoldSlots> hold_slot_elements {};
    std::size_t hold_elements { 0 }; // sum of hold_slot_elements
    std::size_t saved_elements { 0 }; // sum of the elements of the saved tensors
    // Gradient slots, one per hold slot: the largest tensor of the slot whose gradient is
    // held, 0 when the slot has none. With a pass through all layers of the range these
    // are the hold slots themselves.
    std::array<std::size_t, kMaxHoldSlots> gradient_slot_elements {};
    std::size_t gradient_hold_elements { 0 }; // sum of gradient_slot_elements

    // Elements in front of slot `slot` when the slots are laid out one after the other.
    [[nodiscard]] auto hold_slot_offset(std::size_t slot) const noexcept -> std::size_t
    {
        std::size_t offset = 0;
        for (std::size_t i = 0; i < slot && i < hold_slot_count; ++i) {
            offset += hold_slot_elements[i];
        }
        return offset;
    }

    // The same for the gradient slots.
    [[nodiscard]] auto gradient_slot_offset(std::size_t slot) const noexcept -> std::size_t
    {
        std::size_t offset = 0;
        for (std::size_t i = 0; i < slot && i < hold_slot_count; ++i) {
            offset += gradient_slot_elements[i];
        }
        return offset;
    }
};

// Plans the tensors of the layers [range.first, range.last). `range` must name a range
// that resolve_partition() accepts for the same model (it checks the graph and the
// partition boundaries, and calls this function itself to see that the range can be
// planned). `backward` names the layers that the backward pass runs through: the tensors
// to save for it and the gradient slots it needs are marked. The hold slots of the forward
// pass do not depend on it.
//
// `tensors` is either empty, when only the sums in `plan` are wanted, or has one entry
// per tensor of the model (info.layers.size() + 1, indexed by tensor number); entry
// range.first is the input of the range and entry range.last its output.
//
// The function does not allocate. MemoryPlanner::estimate and ModelRuntime::init both
// use it, so the estimate is what init takes from the arena. InvalidArgument for a
// `backward` that does not belong to the range.
[[nodiscard]] auto plan_graph(const ModelInfo& info, const PartitionRange& range, const BackwardPlan& backward, Span<TensorPlan> tensors,
    GraphPlan& plan) noexcept -> Status;
// The same with `training` in place of a plan: a backward pass through all layers of the
// range (BackwardPlan::all), or none (BackwardPlan::none).
[[nodiscard]] auto plan_graph(const ModelInfo& info, const PartitionRange& range, bool training, Span<TensorPlan> tensors,
    GraphPlan& plan) noexcept -> Status;

} // namespace edgeist
