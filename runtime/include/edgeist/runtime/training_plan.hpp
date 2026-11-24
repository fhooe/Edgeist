#pragma once

// Which layers a training mode trains, and where the backward pass of a layer range ends.
//
// ModelRuntime, MemoryPlanner and the plan of the recurrent layers all ask the functions of
// this header, so that what is trained, what is back-propagated through and what is kept in
// memory for it cannot drift apart. doc/on_device_training.md describes the modes.
//
// Trained layers. A layer is trained when it has a trainable parameter block and the mode
// selects it. Frozen blocks (doc/quantisation.md, section 5) are never trained, so a layer
// whose blocks are all frozen counts like a layer without parameters:
//
//   FullTraining          every layer with a trainable block
//   FrozenLayerTraining   those of them at or behind TrainingConfig::frozen_prefix_layers
//   LastLayerTraining     the last layer of the model that has a trainable block, and only
//                         that one
//   InferenceOnly         none
//
// The backward pass of a model runs from its last layer to the first trained layer and
// ends there: nothing in front of that layer needs a gradient.
//
// Memory follows the pass (plan_backward). What a runtime keeps for the backward pass of
// its layer range, the copies of layer inputs, the two gradient buffers, the gradient slots
// of held tensors, the indices of max-pooling and the dropout masks, is planned for the
// layers that the pass runs through and for nothing in front of them:
//
//   a layer in front of the range is trained    the pass runs through all layers of the
//                                               range and delivers the gradient at its
//                                               input to the partition in front
//   the first trained layer lies in the range   the pass runs from the end of the range
//                                               back to that layer
//   it lies behind the range, or there is none  no backward pass: the range keeps nothing
//                                               for one
//
// FullTraining is the exception: it is always planned for a pass through all layers of the
// range, also when the first layers of the model have nothing to train, so that its memory
// plan does not depend on which blocks a model stores as frozen and the gradient at the
// input of the range can always be asked for. LastLayerTraining and FrozenLayerTraining
// get the shortened plan.

#include <cstddef>

#include "edgeist/runtime/graph_plan.hpp"
#include "edgeist/runtime/model_format.hpp"
#include "edgeist/runtime/partition.hpp"
#include "edgeist/runtime/status.hpp"
#include "edgeist/runtime/training_config.hpp"

namespace edgeist {

// True when the training mode of `config` trains the trainable blocks of layer
// `layer_index`. False for a layer without a trainable block and for an index outside the
// model.
[[nodiscard]] auto training_mode_trains_layer(const ModelInfo& info, const TrainingConfig& config, std::size_t layer_index) noexcept -> bool;

// The first layer of the model that the training mode trains; info.layers.size() when it
// trains none (InferenceOnly, or a model without trainable blocks). The backward pass of
// the model ends at this layer.
[[nodiscard]] auto first_trained_layer(const ModelInfo& info, const TrainingConfig& config) noexcept -> std::size_t;

// The layers of `range` that the backward pass of a runtime with this configuration is
// planned for (the table above; BackwardPlan is declared in graph_plan.hpp). `range` must
// come from resolve_partition() for the same model. MemoryPlanner::estimate and
// ModelRuntime::init both plan with it, and the runtime refuses a backward call that would
// need more than the plan.
[[nodiscard]] auto plan_backward(const ModelInfo& info, const PartitionRange& range, const TrainingConfig& config) noexcept -> BackwardPlan;

// Element counts of the buffers that a training runtime keeps beside its tensors
// (plan_graph marks the saved tensors and the gradient slots).
struct BackwardBuffers {
    // Each of the two float32 gradient buffers: the largest input or output of a layer that
    // the pass runs through. The range with the last layer of the model also keeps the
    // model output and the loss gradient there, pass or not.
    std::size_t gradient_elements { 0 };
    // uint32 indices of the MaxPool2d layers: one block per layer that the pass runs
    // through, and one block, as large as the largest of them, that the layers in front of
    // the pass share (their indices are written and never read).
    std::size_t argmax_kept_elements { 0 };
    std::size_t argmax_shared_elements { 0 };
    // One byte per element for the masks of the Dropout layers, in the same way.
    std::size_t dropout_kept_elements { 0 };
    std::size_t dropout_shared_elements { 0 };
};

// Sizes these buffers for `range` and the pass `backward` (from plan_backward for the same
// range). All counts are 0 for a configuration that does not train. OutOfBounds when a
// count overflows; the status of the layer when its shape cannot be evaluated.
[[nodiscard]] auto plan_backward_buffers(const ModelInfo& info, const PartitionRange& range, const TrainingConfig& config,
    const BackwardPlan& backward, BackwardBuffers& buffers) noexcept -> Status;

} // namespace edgeist
