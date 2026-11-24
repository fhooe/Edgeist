#include "edgeist/runtime/training_plan.hpp"

#include <algorithm>

#include "edgeist/runtime/checked_math.hpp"

namespace edgeist {

auto training_mode_trains_layer(const ModelInfo& info, const TrainingConfig& config, std::size_t layer_index) noexcept -> bool
{
    if (layer_index >= info.layers.size() || !info.layers[layer_index].has_trainable_params()) {
        return false;
    }
    switch (config.mode) {
    case RuntimeMode::InferenceOnly:
        return false;
    case RuntimeMode::FullTraining:
        return true;
    case RuntimeMode::FrozenLayerTraining:
        return layer_index >= config.frozen_prefix_layers;
    case RuntimeMode::LastLayerTraining:
        // The last layer of the model with a trainable block, and only that one.
        for (std::size_t later = layer_index + 1U; later < info.layers.size(); ++later) {
            if (info.layers[later].has_trainable_params()) {
                return false;
            }
        }
        return true;
    }
    return false;
}

auto first_trained_layer(const ModelInfo& info, const TrainingConfig& config) noexcept -> std::size_t
{
    for (std::size_t i = 0; i < info.layers.size(); ++i) {
        if (training_mode_trains_layer(info, config, i)) {
            return i;
        }
    }
    return info.layers.size();
}

auto plan_backward(const ModelInfo& info, const PartitionRange& range, const TrainingConfig& config) noexcept -> BackwardPlan
{
    BackwardPlan plan = BackwardPlan::none(range);
    plan.first_trained = first_trained_layer(info, config);
    if (config.mode == RuntimeMode::InferenceOnly) {
        return plan;
    }
    if (config.mode == RuntimeMode::FullTraining || plan.first_trained <= range.first) {
        // Through all layers of the range: a layer in front of the range needs the gradient
        // at its input, the first layer of the range is itself the first trained layer, or
        // the mode is FullTraining, which always plans the whole pass.
        plan.first_layer = range.first;
    } else {
        // Back to the first trained layer, or not at all when that layer lies behind the range.
        plan.first_layer = std::min(plan.first_trained, range.last);
    }
    plan.runs = plan.first_layer < range.last;
    plan.input_gradient = plan.runs && plan.first_layer == range.first;
    return plan;
}

auto plan_backward_buffers(const ModelInfo& info, const PartitionRange& range, const TrainingConfig& config, const BackwardPlan& backward,
    BackwardBuffers& buffers) noexcept -> Status
{
    buffers = {};
    if (config.mode == RuntimeMode::InferenceOnly) {
        return Status::success();
    }
    if (range.first >= range.last || range.last > info.layers.size()) {
        return make_status(ErrorCode::InvalidArgument, "backward buffers need a non-empty layer range inside the model");
    }
    for (std::size_t i = range.first; i < range.last; ++i) {
        const auto& layer = info.layers[i];
        std::size_t in_elements = 0;
        std::size_t out_elements = 0;
        EDGEIST_RETURN_IF_ERROR(layer.input_elements(in_elements));
        EDGEIST_RETURN_IF_ERROR(layer.output_elements(out_elements));
        const bool in_pass = backward.runs_through(i);
        if (in_pass) {
            buffers.gradient_elements = std::max({ buffers.gradient_elements, in_elements, out_elements });
        }
        if (layer.id == LayerId::MaxPool2d) {
            if (!in_pass) {
                buffers.argmax_shared_elements = std::max(buffers.argmax_shared_elements, out_elements);
            } else if (!checked_add(buffers.argmax_kept_elements, out_elements, buffers.argmax_kept_elements)) {
                return make_status(ErrorCode::OutOfBounds, "argmax memory estimate overflow");
            }
        }
        if (layer.id == LayerId::Dropout) {
            if (!in_pass) {
                buffers.dropout_shared_elements = std::max(buffers.dropout_shared_elements, in_elements);
            } else if (!checked_add(buffers.dropout_kept_elements, in_elements, buffers.dropout_kept_elements)) {
                return make_status(ErrorCode::OutOfBounds, "dropout mask memory estimate overflow");
            }
        }
    }
    if (range.owns_last_layer) {
        // train_sample() and loss_backward_partition() evaluate the loss there.
        buffers.gradient_elements = std::max(buffers.gradient_elements, range.output_elements);
    }
    return Status::success();
}

} // namespace edgeist
