#pragma once

// What a runtime keeps for the LSTM and GRU layers of a layer range, and which training
// configurations are possible with them. doc/recurrent_layers.md describes the design.
//
// A recurrent layer needs three kinds of float32 memory beside its input and output tensors:
//
//   state    h, and c for an LSTM: S * H values per layer (S = 2 for LSTM, 1 for GRU). It
//            lives as long as the runtime (TrainingConfig::recurrent_state_mode says when
//            it is set to zero).
//   scratch  the gate buffer of the layer that is being executed: 4 * H values; a trained
//            layer needs S * H more for the gradient that travels from step to step. One
//            buffer serves all recurrent layers of the range, so it has the size of the
//            largest need.
//   cache    for a recurrent layer that is back-propagated through: what the backward pass
//            of the last min(bptt_window, T) steps needs, (S + 4) * H values per step.
//
// Which layers are back-propagated through follows from the training mode. The backward
// pass of a model runs from the last layer to the first *trained* layer (the first layer
// whose parameters the mode trains) and stops there: nothing in front of that layer needs a
// gradient. A recurrent layer at or behind the first trained layer is therefore passed by
// gradients and needs TrainingConfig::bptt_window > 0; a recurrent layer in front of it is
// frozen and needs neither a window nor a cache.
//
// plan_recurrent_layers() is the one function that turns this into numbers and into the
// status of a configuration that cannot work. MemoryPlanner::estimate and ModelRuntime::init
// both call it, so the estimate is what init takes from the arena, and both reject the same
// configurations.

#include <cstddef>

#include "edgeist/runtime/layers/recurrent_layer.hpp"
#include "edgeist/runtime/model_format.hpp"
#include "edgeist/runtime/partition.hpp"
#include "edgeist/runtime/status.hpp"
#include "edgeist/runtime/training_config.hpp"
#include "edgeist/runtime/training_plan.hpp"

namespace edgeist {

// training_mode_trains_layer() and first_trained_layer(), which say what "trained" means
// for every mode, are declared in training_plan.hpp.

// The kernel's description of a recurrent layer of the model (layers/recurrent_layer.hpp).
[[nodiscard]] auto recurrent_shape(const LayerInfo& layer) noexcept -> layers::RecurrentShape;

// Steps of recurrent layer `layer_index` that are kept for the backward pass: 0 for a layer
// that no gradient passes (inference, or a layer in front of the first trained layer),
// else min(bptt_window, time steps).
[[nodiscard]] auto recurrent_cached_steps(const ModelInfo& info, const TrainingConfig& config, std::size_t layer_index) noexcept -> std::uint32_t;

struct RecurrentPlan {
    std::size_t layers { 0 }; // recurrent layers of the range
    std::size_t state_elements { 0 }; // float32, sum over these layers
    std::size_t scratch_elements { 0 }; // float32, largest need of one of them
    std::size_t cache_elements { 0 }; // float32, sum over the layers that are back-propagated through
};

// Plans the recurrent layers of [range.first, range.last). `range` must come from
// resolve_partition() for the same model.
//
// InvalidArgument when the configuration cannot work for the *model*, whichever range is
// asked for, so that every partition of a model gives the same answer:
//
// - an unknown recurrent_state_mode (a model with recurrent layers only);
// - a training mode that trains a recurrent layer, or a layer in front of one, with
//   bptt_window == 0.
//
// OutOfBounds when an element count overflows. The function does not allocate.
[[nodiscard]] auto plan_recurrent_layers(const ModelInfo& info, const PartitionRange& range, const TrainingConfig& config,
    RecurrentPlan& plan) noexcept -> Status;

} // namespace edgeist
