#include "edgeist/runtime/memory.hpp"
#include "edgeist/runtime/graph_plan.hpp"
#include "edgeist/runtime/optimizers.hpp"
#include "edgeist/runtime/recurrent_plan.hpp"
#include "edgeist/runtime/training_plan.hpp"

#include <sstream>

namespace edgeist {

auto ScratchArena::allocate_bytes(std::size_t bytes, std::byte*& out, std::size_t alignment) noexcept -> Status
{
    const auto aligned = align_up(offset_, alignment);
    std::size_t end = 0;
    if (!checked_add(aligned, bytes, end) || end > buffer_.size()) {
        out = nullptr;
        return make_status(ErrorCode::OutOfMemory, "scratch arena exhausted");
    }
    out = buffer_.data() + aligned;
    offset_ = end;
    if (offset_ > peak_) {
        peak_ = offset_;
    }
    return Status::success();
}

auto MemoryReport::to_json() const -> std::string
{
    std::ostringstream os;
    os << "{\n"
       << "  \"model_flash_bytes\": " << model_flash_bytes << ",\n"
       << "  \"trainable_storage_bytes\": " << trainable_storage_bytes << ",\n"
       << "  \"trainable_sram_bytes\": " << trainable_sram_bytes << ",\n"
       << "  \"persistent_sram_bytes\": " << persistent_sram_bytes << ",\n"
       << "  \"activation_scratch_bytes\": " << activation_scratch_bytes << ",\n"
       << "  \"gradient_bytes\": " << gradient_bytes << ",\n"
       << "  \"optimizer_state_bytes\": " << optimizer_state_bytes << ",\n"
       << "  \"temporary_bytes\": " << temporary_bytes << ",\n"
       << "  \"activation_hold_bytes\": " << activation_hold_bytes << ",\n"
       << "  \"gradient_hold_bytes\": " << gradient_hold_bytes << ",\n"
       << "  \"recurrent_state_bytes\": " << recurrent_state_bytes << ",\n"
       << "  \"bptt_cache_bytes\": " << bptt_cache_bytes << ",\n"
       << "  \"total_peak_sram_bytes\": " << total_peak_sram_bytes << ",\n"
       << "  \"inference_element_bytes\": " << inference_element_bytes << ",\n"
       << "  \"training_element_bytes\": " << training_element_bytes << "\n"
       << "}";
    return os.str();
}

auto MemoryPlanner::estimate(const ModelInfo& info, const TrainingConfig& config, MemoryReport& report) noexcept -> Status
{
    return estimate(info, config, PartitionConfig {}, report);
}

auto MemoryPlanner::estimate(const ModelInfo& info, const TrainingConfig& config, PartitionConfig partition, MemoryReport& report) noexcept -> Status
{
    PartitionRange range;
    EDGEIST_RETURN_IF_ERROR(resolve_partition(info, partition, range));
    report = {};
    report.model_flash_bytes = info.model_bytes;
    report.trainable_storage_bytes = info.trainable_bytes;
    report.trainable_sram_bytes = config.trainable_storage == StorageKind::Sram ? info.trainable_bytes : 0U;
    report.inference_element_bytes = numeric_data_type_bytes(config.inference_data_type);
    report.training_element_bytes = numeric_data_type_bytes(config.training_data_type);

    // Hold slots and saved tensors follow from the lifetimes of the tensors. In a plain
    // chain nothing is held, and the saved tensors are the inputs of the layers that the
    // backward pass runs through (training_plan.hpp): all layers of the range, or those
    // from the first trained layer on. ModelRuntime::init makes the same three plans.
    const BackwardPlan backward = plan_backward(info, range, config);
    GraphPlan graph;
    EDGEIST_RETURN_IF_ERROR(plan_graph(info, range, backward, Span<TensorPlan>(), graph));
    BackwardBuffers buffers;
    EDGEIST_RETURN_IF_ERROR(plan_backward_buffers(info, range, config, backward, buffers));

    std::size_t max_activation_elements = 0;
    const std::size_t saved_activation_elements = graph.saved_elements;
    std::size_t gradient_parameter_elements = 0;
    std::size_t optimizer_parameter_elements = 0;
    std::size_t argmax_elements = 0;
    std::size_t dropout_mask_elements = 0;
    if (!checked_add(buffers.argmax_kept_elements, buffers.argmax_shared_elements, argmax_elements)
        || !checked_add(buffers.dropout_kept_elements, buffers.dropout_shared_elements, dropout_mask_elements)) {
        return make_status(ErrorCode::OutOfBounds, "training buffer memory estimate overflow");
    }

    for (std::size_t i = range.first; i < range.last; ++i) {
        const auto& layer = info.layers[i];
        std::size_t in_elems = 0;
        std::size_t out_elems = 0;
        EDGEIST_RETURN_IF_ERROR(layer.input_elements(in_elems));
        EDGEIST_RETURN_IF_ERROR(layer.output_elements(out_elems));
        if (in_elems > max_activation_elements) {
            max_activation_elements = in_elems;
        }
        if (out_elems > max_activation_elements) {
            max_activation_elements = out_elems;
        }
        if (config.mode != RuntimeMode::InferenceOnly) {
            // Gradients for the trainable blocks of the layers that the mode trains
            // (training_plan.hpp), as ModelRuntime::init allocates them.
            if (training_mode_trains_layer(info, config, i)) {
                gradient_parameter_elements += layer.training_parameter_elements();
            }
        }
    }

    optimizer_parameter_elements = optimizer_state_elements(config.optimizer, gradient_parameter_elements);

    const auto activation_element_bytes = config.mode == RuntimeMode::InferenceOnly
        ? report.inference_element_bytes
        : (report.inference_element_bytes > report.training_element_bytes ? report.inference_element_bytes : report.training_element_bytes);
    std::size_t two_activation_buffers = 0;
    if (!checked_mul(max_activation_elements, 2U * activation_element_bytes, two_activation_buffers)) {
        return make_status(ErrorCode::OutOfBounds, "activation memory estimate overflow");
    }
    report.activation_scratch_bytes = two_activation_buffers;
    if (!checked_mul(graph.hold_elements, activation_element_bytes, report.activation_hold_bytes)) {
        return make_status(ErrorCode::OutOfBounds, "held activation memory estimate overflow");
    }

    if (config.mode != RuntimeMode::InferenceOnly) {
        if (!checked_mul(saved_activation_elements, report.training_element_bytes, report.persistent_sram_bytes)) {
            return make_status(ErrorCode::OutOfBounds, "saved activation memory estimate overflow");
        }
        if (!checked_add(report.persistent_sram_bytes, dropout_mask_elements, report.persistent_sram_bytes)) {
            return make_status(ErrorCode::OutOfBounds, "dropout mask memory estimate overflow");
        }
        if (!checked_mul(gradient_parameter_elements, sizeof(float), report.gradient_bytes)) {
            return make_status(ErrorCode::OutOfBounds, "gradient memory estimate overflow");
        }
        if (!checked_mul(optimizer_parameter_elements, sizeof(float), report.optimizer_state_bytes)) {
            return make_status(ErrorCode::OutOfBounds, "optimizer state memory estimate overflow");
        }
        std::size_t argmax_bytes = 0;
        if (!checked_mul(argmax_elements, sizeof(std::uint32_t), argmax_bytes)) {
            return make_status(ErrorCode::OutOfBounds, "argmax memory estimate overflow");
        }
        report.temporary_bytes += argmax_bytes;
        // Backward gradient propagation remains float32 for stable optimizer math: two
        // buffers for the layers that the backward pass runs through.
        std::size_t grad_io = 0;
        if (!checked_mul(buffers.gradient_elements, 2U * sizeof(float), grad_io)) {
            return make_status(ErrorCode::OutOfBounds, "gradient IO memory estimate overflow");
        }
        report.temporary_bytes += grad_io;
        if (!checked_mul(graph.gradient_hold_elements, sizeof(float), report.gradient_hold_bytes)) {
            return make_status(ErrorCode::OutOfBounds, "held gradient memory estimate overflow");
        }
    }

    report.total_peak_sram_bytes = report.activation_scratch_bytes + report.persistent_sram_bytes
        + report.gradient_bytes + report.optimizer_state_bytes + report.temporary_bytes
        + report.activation_hold_bytes + report.gradient_hold_bytes;

    // Recurrent layers: state, shared gate buffer and BPTT cache, all float32. The same plan
    // tells ModelRuntime::init what to allocate. A model without recurrent layers adds nothing.
    RecurrentPlan recurrent;
    EDGEIST_RETURN_IF_ERROR(plan_recurrent_layers(info, range, config, recurrent));
    std::size_t recurrent_scratch_bytes = 0;
    std::size_t recurrent_total_bytes = 0;
    if (!checked_mul(recurrent.state_elements, sizeof(float), report.recurrent_state_bytes)
        || !checked_mul(recurrent.scratch_elements, sizeof(float), recurrent_scratch_bytes)
        || !checked_mul(recurrent.cache_elements, sizeof(float), report.bptt_cache_bytes)
        || !checked_add(report.recurrent_state_bytes, recurrent_scratch_bytes, recurrent_total_bytes)
        || !checked_add(recurrent_total_bytes, report.bptt_cache_bytes, recurrent_total_bytes)
        || !checked_add(report.total_peak_sram_bytes, recurrent_total_bytes, report.total_peak_sram_bytes)) {
        return make_status(ErrorCode::OutOfBounds, "recurrent layer memory estimate overflow");
    }
    report.persistent_sram_bytes += report.recurrent_state_bytes;
    report.temporary_bytes += recurrent_scratch_bytes;
    return Status::success();
}

} // namespace edgeist
