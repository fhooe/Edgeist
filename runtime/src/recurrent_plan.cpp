#include "edgeist/runtime/recurrent_plan.hpp"

#include <algorithm>

#include "edgeist/runtime/checked_math.hpp"

namespace edgeist {

auto recurrent_shape(const LayerInfo& layer) noexcept -> layers::RecurrentShape
{
    return layers::RecurrentShape { layer.id == LayerId::LSTM ? layers::RecurrentKind::Lstm : layers::RecurrentKind::Gru, layer.input_size,
        layer.hidden_size, layer.time_steps, layer.return_sequences };
}

auto recurrent_cached_steps(const ModelInfo& info, const TrainingConfig& config, std::size_t layer_index) noexcept -> std::uint32_t
{
    if (layer_index >= info.layers.size() || !layer_is_recurrent(info.layers[layer_index].id) || first_trained_layer(info, config) > layer_index) {
        return 0U;
    }
    return layers::RecurrentLayer::cached_steps(info.layers[layer_index].time_steps, config.bptt_window);
}

auto plan_recurrent_layers(const ModelInfo& info, const PartitionRange& range, const TrainingConfig& config, RecurrentPlan& plan) noexcept -> Status
{
    plan = {};
    if (range.first >= range.last || range.last > info.layers.size()) {
        return make_status(ErrorCode::InvalidArgument, "recurrent plan needs a non-empty layer range inside the model");
    }
    // The checks look at the whole model: all partitions of a model accept or reject a
    // configuration together.
    const std::size_t first_trained = first_trained_layer(info, config);
    for (std::size_t i = 0; i < info.layers.size(); ++i) {
        if (!layer_is_recurrent(info.layers[i].id)) {
            continue;
        }
        if (config.recurrent_state_mode != RecurrentStateMode::ResetPerCall && config.recurrent_state_mode != RecurrentStateMode::KeepAcrossCalls) {
            return make_status(ErrorCode::InvalidArgument, "unknown recurrent state mode");
        }
        if (first_trained <= i && config.bptt_window == 0U) {
            return make_status(ErrorCode::InvalidArgument,
                "TrainingConfig::bptt_window is 0, so recurrent layers are frozen and pass no gradient, but the training mode trains a recurrent "
                "layer or a layer in front of one: set bptt_window to the number of time steps to back-propagate through, or train only layers "
                "behind the recurrent layers (LastLayerTraining, or FrozenLayerTraining with frozen_prefix_layers behind them)");
        }
    }

    for (std::size_t i = range.first; i < range.last; ++i) {
        const auto& layer = info.layers[i];
        if (!layer_is_recurrent(layer.id)) {
            continue;
        }
        const auto shape = recurrent_shape(layer);
        const std::size_t steps = recurrent_cached_steps(info, config, i);
        std::size_t cache = 0;
        if (!checked_mul(steps, layers::RecurrentLayer::cache_elements_per_step(shape.kind, shape.hidden_size), cache)
            || !checked_add(plan.cache_elements, cache, plan.cache_elements)
            || !checked_add(plan.state_elements, layers::RecurrentLayer::state_elements(shape.kind, shape.hidden_size), plan.state_elements)) {
            return make_status(ErrorCode::OutOfBounds, "recurrent layer memory estimate overflow");
        }
        const std::size_t scratch = steps != 0U ? layers::RecurrentLayer::backward_scratch_elements(shape.kind, shape.hidden_size)
                                                : layers::RecurrentLayer::forward_scratch_elements(shape.kind, shape.hidden_size);
        plan.scratch_elements = std::max(plan.scratch_elements, scratch);
        ++plan.layers;
    }
    return Status::success();
}

} // namespace edgeist
