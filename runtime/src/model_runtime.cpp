#include "edgeist/runtime/model_runtime.hpp"

#include "edgeist/runtime/graph_plan.hpp"
#include "edgeist/runtime/layers.hpp"
#include "edgeist/runtime/losses.hpp"
#include "edgeist/runtime/math.hpp"
#include "edgeist/runtime/model_requirements.hpp"
#include "edgeist/runtime/parallel.hpp"
#include "edgeist/runtime/pending_features.hpp"
#include "edgeist/runtime/recurrent_plan.hpp"
#include "edgeist/runtime/training_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#include "layers/typed_access.hpp"

namespace edgeist {

namespace {
    constexpr std::size_t npos = std::numeric_limits<std::size_t>::max();

    // One optimizer step over a block of parameters, the values the loop of
    // ModelRuntime::apply_typed_optimizer() needs.
    struct OptimizerStep {
        OptimizerKind kind { OptimizerKind::Sgd };
        float learning_rate { 0.0F };
        float momentum { 0.0F };
        float beta1 { 0.0F };
        float beta2 { 0.0F };
        float epsilon { 0.0F };
        float beta1_corr { 1.0F };
        float beta2_corr { 1.0F };
        float learning_scale { 1.0F };
        float clip_factor { 1.0F }; // 1 unless the gradient is clipped
    };

    // The parameters [0, count) of a validated block, read and written through a codec of the
    // kernels (layers/typed_access.hpp: the values of read_typed_value() and write_typed_value()),
    // each updated on its own: shared out to the cores of the board (parallel.hpp). `m` and `v`
    // hold at least `count` values where the optimizer has them.
    template <typename Codec>
    auto apply_step(Codec codec, std::byte* params, const float* grads, float* m, float* v, std::size_t count, const OptimizerStep& s) noexcept -> void
    {
        parallel_for(count, s.kind == OptimizerKind::Adam ? 16U : 4U, [&](std::size_t first, std::size_t last) noexcept {
            for (std::size_t i = first; i < last; ++i) {
                std::byte* at = params + i * codec.bytes();
                float param = codec.load(at);
                const float grad = grads[i] * s.learning_scale * s.clip_factor;
                switch (s.kind) {
                case OptimizerKind::Sgd:
                    param -= s.learning_rate * grad;
                    break;
                case OptimizerKind::Momentum:
                    m[i] = s.momentum * m[i] + grad;
                    param -= s.learning_rate * m[i];
                    break;
                case OptimizerKind::Adam:
                    m[i] = s.beta1 * m[i] + (1.0F - s.beta1) * grad;
                    v[i] = s.beta2 * v[i] + (1.0F - s.beta2) * grad * grad;
                    param -= s.learning_rate * (m[i] / s.beta1_corr) / (std::sqrt(v[i] / s.beta2_corr) + s.epsilon);
                    break;
                }
                codec.store(at, param);
            }
        });
    }

    [[nodiscard]] auto const_bytes_from_mutable(ByteSpan bytes) noexcept -> ConstByteSpan
    {
        return ConstByteSpan(bytes.data(), bytes.size());
    }

    [[nodiscard]] auto byte_span_from_storage(StorageBackend& storage, std::size_t offset_bytes, std::size_t bytes) noexcept -> ByteSpan
    {
        auto* ptr = storage.writable_data(offset_bytes, bytes);
        return ptr == nullptr ? ByteSpan() : ByteSpan(ptr, bytes);
    }

    [[nodiscard]] auto const_byte_span_from_storage(const StorageBackend& storage, std::size_t offset_bytes, std::size_t bytes) noexcept -> ConstByteSpan
    {
        const auto* ptr = storage.readable_data(offset_bytes, bytes);
        return ptr == nullptr ? ConstByteSpan() : ConstByteSpan(ptr, bytes);
    }

    [[nodiscard]] auto layer_elements(const LayerInfo& layer, bool output) noexcept -> std::size_t
    {
        std::size_t elems = 0;
        const auto status = output ? layer.output_elements(elems) : layer.input_elements(elems);
        return status.ok() ? elems : 0U;
    }

    [[nodiscard]] auto trainable_parameter_count(const LayerInfo& layer) noexcept -> std::size_t
    {
        return layer.training_parameter_elements();
    }

    [[nodiscard]] auto supports_runtime_training(LayerId id) noexcept -> bool
    {
        switch (id) {
        case LayerId::Linear:
        case LayerId::Flatten:
        case LayerId::Conv2d:
        case LayerId::Dropout:
        case LayerId::MaxPool2d:
        case LayerId::ReLU:
        case LayerId::Softmax:
        case LayerId::AdaptiveAvgPool1d:
        case LayerId::AdaptiveAvgPool2d:
        case LayerId::BatchNorm1d:
        case LayerId::BatchNorm2d:
        case LayerId::ReLU6:
        case LayerId::Sigmoid:
        case LayerId::Tanh:
        case LayerId::HardSigmoid:
        case LayerId::HardSwish:
        case LayerId::Add:
        case LayerId::Mul:
        case LayerId::LSTM:
        case LayerId::GRU:
            return true;
        }
        return false;
    }

    [[nodiscard]] auto span_bytes_for_elements(std::size_t elements, NumericDataType type) noexcept -> std::size_t
    {
        return elements * numeric_data_type_bytes(type);
    }

    [[nodiscard]] auto const_tensor_subview(ConstTypedTensorView tensor, std::size_t offset, std::size_t elements) noexcept -> ConstTypedTensorView
    {
        return ConstTypedTensorView {
            tensor.bytes.subspan(typed_tensor_bytes(offset, tensor.type), typed_tensor_bytes(elements, tensor.type)),
            tensor.type,
            elements,
            tensor.scale,
            tensor.zero_point,
        };
    }

    [[maybe_unused]] [[nodiscard]] auto mutable_tensor_subview(MutableTypedTensorView tensor, std::size_t offset, std::size_t elements) noexcept -> MutableTypedTensorView
    {
        return MutableTypedTensorView {
            tensor.bytes.subspan(typed_tensor_bytes(offset, tensor.type), typed_tensor_bytes(elements, tensor.type)),
            tensor.type,
            elements,
            tensor.scale,
            tensor.zero_point,
        };
    }

    // True when the model output is the result of a sigmoid: the last layer is a Sigmoid
    // layer or has a fused Sigmoid. SigmoidBinaryCrossEntropy then takes the output as
    // probabilities and hands back the gradient at the input of that sigmoid.
    [[nodiscard]] auto ends_in_sigmoid(const ModelInfo& info) noexcept -> bool
    {
        const auto& last = info.layers.back();
        return last.id == LayerId::Sigmoid || last.activation == ActivationKind::Sigmoid;
    }

    // --- Hardware acceleration (inference_accelerator.hpp) ---------------------------------------
    [[nodiscard]] auto accelerator_supports(const InferenceAccelerator& accelerator, const LinearOperation& operation) noexcept -> bool
    {
        return accelerator.supports_linear(operation);
    }

    [[nodiscard]] auto accelerator_supports(const InferenceAccelerator& accelerator, const Conv2dOperation& operation) noexcept -> bool
    {
        return accelerator.supports_conv2d(operation);
    }

    [[nodiscard]] auto accelerator_compute(InferenceAccelerator& accelerator, const LinearOperation& operation) noexcept -> Status
    {
        return accelerator.linear(operation);
    }

    [[nodiscard]] auto accelerator_compute(InferenceAccelerator& accelerator, const Conv2dOperation& operation) noexcept -> Status
    {
        return accelerator.conv2d(operation);
    }

    // The one place that applies AccelerationPolicy to a Linear or Conv2d layer of a forward
    // pass. `in_hardware` is true afterwards when the accelerator computed the output; otherwise
    // the caller runs the software kernel, unless the status is an error (RequireHardware). A
    // training forward pass and the policy SoftwareOnly leave the accelerator and the counters
    // alone.
    template <typename Operation>
    [[nodiscard]] auto offer_to_accelerator(const TrainingConfig& config, RuntimeStats& stats, bool training, const Operation& operation,
        bool& in_hardware) noexcept -> Status
    {
        in_hardware = false;
        if (training || config.acceleration_policy == AccelerationPolicy::SoftwareOnly) {
            return Status::success();
        }
        const bool required = config.acceleration_policy == AccelerationPolicy::RequireHardware;
        InferenceAccelerator* const accelerator = config.inference_accelerator;
        if (accelerator != nullptr && accelerator->is_available() && accelerator_supports(*accelerator, operation)) {
            const Status status = accelerator_compute(*accelerator, operation);
            if (status.ok()) {
                in_hardware = true;
                ++stats.accelerated_layers;
                return Status::success();
            }
            ++stats.accelerator_errors;
            if (required) {
                return status;
            }
        } else if (required) {
            return make_status(ErrorCode::UnsupportedLayer,
                "AccelerationPolicy::RequireHardware: the accelerator does not support a Linear or Conv2d layer of the model "
                "(PreferHardware runs such a layer in software)");
        }
        // PreferHardware: the software kernel computes the whole output, whatever a failed call left there.
        ++stats.accelerator_fallbacks;
        return Status::success();
    }

#if EDGEIST_ENABLE_TRAINING
    [[nodiscard]] auto apply_gradient_precision(Span<float> values, NumericDataType type, float int8_scale) noexcept -> Status
    {
        if (values.data() == nullptr && values.size() != 0U) {
            return make_status(ErrorCode::NullPointer, "gradient precision span is null");
        }
        if (type == NumericDataType::Float32) {
            return Status::success();
        }
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (type == NumericDataType::Float16) {
                values[i] = float16_bits_to_float32(float32_to_float16_bits(values[i]));
            } else {
                values[i] = dequantize_int8(quantize_int8(values[i], int8_scale), int8_scale);
            }
        }
        return Status::success();
    }
#endif

} // namespace

auto resolve_partition(const ModelInfo& info, PartitionConfig partition, PartitionRange& out) noexcept -> Status
{
    EDGEIST_RETURN_IF_ERROR(describe_partition(info, partition, out));
    // A partition image holds the parameter blocks of its own layers only (doc/file_format.md, section 3.3).
    const auto& image = info.partition_image;
    if (image.partial && (out.first != image.first_layer || out.last != image.last_layer)) {
        return make_status(ErrorCode::InvalidArgument,
            "the model image is a partition image of another layer range: it holds the parameters of its own layers only, and a runtime "
            "executes exactly these (doc/file_format.md, section 3.3)");
    }
    return Status::success();
}

auto describe_partition(const ModelInfo& info, PartitionConfig partition, PartitionRange& out) noexcept -> Status
{
    // Layout-3 features that are parsed but not executed yet (pending_features.hpp). This is
    // the one call that keeps them out of the runtime, the memory planner and the partitions.
    EDGEIST_RETURN_IF_ERROR(pending::require_executable_model(info));
    // Parameter blocks and quantisation parameters that the runtime gives no meaning to (model_requirements.hpp).
    EDGEIST_RETURN_IF_ERROR(require_executable_parameters(info));
    // The same goes for a predecessor table that does not describe an executable graph.
    EDGEIST_RETURN_IF_ERROR(require_supported_graph(info));
    const auto layer_count = info.layers.size();
    const std::size_t first = partition.first_layer;
    const std::size_t last = partition.last_layer == kPartitionEnd ? layer_count : static_cast<std::size_t>(partition.last_layer);
    if (layer_count == 0U || first >= last || last > layer_count) {
        return make_status(ErrorCode::InvalidArgument, "partition must be a non-empty layer range inside the model");
    }
    // Only the output of the layer directly before a boundary crosses it (partition.hpp).
    if (!is_valid_partition_cut(info, first)) {
        return make_status(ErrorCode::InvalidArgument,
            "partition starts inside a skip connection: a layer of it or behind it reads a tensor older than the output of the layer before its first layer");
    }
    if (!is_valid_partition_cut(info, last)) {
        return make_status(ErrorCode::InvalidArgument,
            "partition ends inside a skip connection: a layer behind it reads a tensor older than the output of its last layer");
    }
    out.first = first;
    out.last = last;
    out.whole_model = first == 0U && last == layer_count;
    out.owns_last_layer = last == layer_count;
    if (out.whole_model) {
        EDGEIST_RETURN_IF_ERROR(info.input.elements(out.input_elements));
        EDGEIST_RETURN_IF_ERROR(info.output.elements(out.output_elements));
    } else {
        EDGEIST_RETURN_IF_ERROR(info.layers[first].input_elements(out.input_elements));
        EDGEIST_RETURN_IF_ERROR(info.layers[last - 1U].output_elements(out.output_elements));
    }
    // The tensors of the range can be placed: not more of them are held at once than there are hold slots.
    GraphPlan plan;
    return plan_graph(info, out, false, Span<TensorPlan>(), plan);
}

auto next_parameter_block(const ModelInfo& info, const PartitionRange& range, std::size_t& cursor, ParameterBlock& block) noexcept -> bool
{
    const auto layers_in_range = range.last - range.first;
    while (cursor < 2U * layers_in_range) {
        const auto layer_index = range.first + cursor / 2U;
        const bool bias = (cursor % 2U) != 0U;
        ++cursor;
        if (layer_index >= info.layers.size()) {
            return false;
        }
        const auto& layer = info.layers[layer_index];
        const auto element_bytes = data_encoding_bytes(bias ? layer.bias_encoding : layer.data_encoding);
        const auto elements = bias ? layer.bias_trainable : layer.weights_trainable;
        if (elements == 0U) {
            continue;
        }
        block.offset = bias ? layer.offsets.biasTrainableOffset : layer.offsets.weightsTrainableOffset;
        block.bytes = static_cast<std::size_t>(elements) * element_bytes;
        block.layer = layer_index;
        return true;
    }
    return false;
}

auto ModelRuntime::init(ModelView view, StorageBackend& trainable_storage, ScratchArena& arena,
    TrainingConfig config) -> Status
{
    return init(std::move(view), trainable_storage, arena, config, PartitionConfig {});
}

auto ModelRuntime::init(ModelView view, StorageBackend& trainable_storage, ScratchArena& arena,
    TrainingConfig config, PartitionConfig partition) -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    if (config.mode != RuntimeMode::InferenceOnly) {
        return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
    }
#endif
    EDGEIST_RETURN_IF_ERROR(view.validate());
    view_ = std::move(view);
    trainable_storage_ = &trainable_storage;
    arena_ = &arena;
    config_ = config;
    initialized_ = false;
    forward_pending_ = false;
    stats_ = {};
    arena_->reset();
    // Also turns down what the format allows but the runtime does not execute yet
    // (pending_features.hpp).
    EDGEIST_RETURN_IF_ERROR(resolve_partition(view_.info(), partition, range_));

    // Hardware acceleration of inference (inference_accelerator.hpp). PreferHardware needs
    // nothing: without an accelerator every layer runs in software.
    switch (config_.acceleration_policy) {
    case AccelerationPolicy::SoftwareOnly:
    case AccelerationPolicy::PreferHardware:
        break;
    case AccelerationPolicy::RequireHardware:
        if (config_.inference_accelerator == nullptr || !config_.inference_accelerator->is_available()) {
            return make_status(ErrorCode::NotInitialized,
                "AccelerationPolicy::RequireHardware needs an available accelerator in TrainingConfig::inference_accelerator");
        }
        break;
    default:
        return make_status(ErrorCode::InvalidArgument, "unknown acceleration policy");
    }

    if (config_.mode != RuntimeMode::InferenceOnly && config_.micro_batch_size == 0U) {
        return make_status(ErrorCode::InvalidArgument, "micro_batch_size must be non-zero for training");
    }
    if (config_.mode != RuntimeMode::InferenceOnly && !(config_.gradient_clip_norm >= 0.0F && std::isfinite(config_.gradient_clip_norm))) {
        return make_status(ErrorCode::InvalidArgument, "gradient_clip_norm must be 0 (off) or a positive finite number");
    }
    if (trainable_storage_->size() < view_.info().trainable_bytes) {
        return make_status(ErrorCode::StorageError, "trainable storage is smaller than validated trainable image");
    }
    switch (config_.trainable_storage) {
    case StorageKind::Flash:
        if (config_.mode != RuntimeMode::InferenceOnly) {
            return make_status(ErrorCode::InvalidArgument,
                "StorageKind::Flash is read-only: train on an SRAM copy (CheckpointManager::load_latest) and persist it with commit()");
        }
        break;
    case StorageKind::Sram:
    case StorageKind::External:
        if (config_.mode != RuntimeMode::InferenceOnly && view_.info().trainable_bytes != 0U
            && trainable_storage_->writable_data(0U, view_.info().trainable_bytes) == nullptr) {
            return make_status(ErrorCode::StorageError, "training needs writable trainable storage; the given backend is read-only");
        }
        break;
    default:
        return make_status(ErrorCode::InvalidArgument, "unknown trainable storage kind");
    }
    if (config_.mode != RuntimeMode::InferenceOnly) {
        const bool ends_in_softmax = view_.info().layers.back().id == LayerId::Softmax;
        switch (config_.loss) {
        case LossKind::CrossEntropy:
            if (!ends_in_softmax) {
                return make_status(ErrorCode::InvalidArgument,
                    "LossKind::CrossEntropy expects probabilities: the model must end in a Softmax layer (use SoftmaxCrossEntropy for logits)");
            }
            break;
        case LossKind::SoftmaxCrossEntropy:
        case LossKind::SigmoidBinaryCrossEntropy:
            if (ends_in_softmax) {
                return make_status(ErrorCode::InvalidArgument,
                    "SoftmaxCrossEntropy and SigmoidBinaryCrossEntropy expect logits: the model must not end in a Softmax layer");
            }
            // SigmoidBinaryCrossEntropy on a model that ends in a sigmoid: see loss_gradient_impl.
            break;
        case LossKind::MeanSquaredError:
            break;
        default:
            return make_status(ErrorCode::InvalidArgument, "unknown loss kind");
        }
        EDGEIST_RETURN_IF_ERROR(require_trainable_fused_activations());
    }

    for (const auto& layer : view_.info().layers) {
        if (layer.has_trainable_params() && !is_supported_runtime_encoding(layer.data_encoding)) {
            return make_status(ErrorCode::UnsupportedDataEncoding, "runtime parameter encoding must be int8, fp16, or fp32");
        }
        if (layer.has_params()) {
            EDGEIST_RETURN_IF_ERROR(require_layer_encoding(layer, config_.inference_data_type));
            if (config_.mode != RuntimeMode::InferenceOnly) {
                EDGEIST_RETURN_IF_ERROR(require_layer_encoding(layer, config_.training_data_type));
            }
        }
    }

    EDGEIST_RETURN_IF_ERROR(MemoryPlanner::estimate(view_.info(), config_, partition, stats_.memory));

    // Where the tensors of the owned range live: in the ping-pong buffers or in a hold slot,
    // and which of them training saves. MemoryPlanner::estimate has made the same plan, so
    // stats_.memory is what the allocations below add up to.
    //
    // The backward pass is planned for the layers that it runs through (training_plan.hpp):
    // what is saved, the gradient buffers, the gradient slots, the max-pool indices and the
    // dropout masks follow from that plan.
    backward_ = plan_backward(view_.info(), range_, config_);
    std::vector<TensorPlan> tensors(view_.info().layers.size() + 1U);
    GraphPlan graph;
    EDGEIST_RETURN_IF_ERROR(plan_graph(view_.info(), range_, backward_, Span<TensorPlan>(tensors), graph));
    BackwardBuffers buffers;
    EDGEIST_RETURN_IF_ERROR(plan_backward_buffers(view_.info(), range_, config_, backward_, buffers));

    std::size_t max_activation_elements = 0;
    std::size_t saved_total_bytes = 0;
    std::size_t gradient_total = 0;
    std::size_t optimizer_total_per_state = 0;
    std::size_t max_argmax_elements = 0;
    std::size_t retained_argmax_elements = 0;
    std::size_t dropout_mask_elements = 0;

    saved_offsets_.assign(tensors.size(), npos);
    hold_offsets_.assign(tensors.size(), npos);
    gradient_hold_offsets_.assign(tensors.size(), npos);
    last_readers_.assign(tensors.size(), npos);
    for (std::size_t t = range_.first; t <= range_.last; ++t) {
        last_readers_[t] = tensors[t].last_reader;
        if (tensors[t].hold_slot != kNoTensorIndex) {
            hold_offsets_[t] = graph.hold_slot_offset(tensors[t].hold_slot);
            if (tensors[t].gradient_held) {
                gradient_hold_offsets_[t] = graph.gradient_slot_offset(tensors[t].hold_slot);
            }
        }
        if (tensors[t].saved) {
            saved_offsets_[t] = saved_total_bytes;
            saved_total_bytes += span_bytes_for_elements(tensors[t].elements, config_.training_data_type);
        }
    }
    gradient_offsets_.assign(view_.info().layers.size(), npos);
    optimizer_offsets_.assign(view_.info().layers.size(), npos);
    argmax_offsets_.assign(view_.info().layers.size(), npos);
    dropout_offsets_.assign(view_.info().layers.size(), npos);

    // Buffers are planned for the owned layer range only.
    for (std::size_t i = range_.first; i < range_.last; ++i) {
        const auto& layer = view_.info().layers[i];
        max_activation_elements = std::max(max_activation_elements, layer_elements(layer, false));
        max_activation_elements = std::max(max_activation_elements, layer_elements(layer, true));
        if (layer.id == LayerId::MaxPool2d) {
            max_argmax_elements = std::max(max_argmax_elements, layer_elements(layer, true));
        }
        if (config_.mode != RuntimeMode::InferenceOnly) {
            // Indices and masks are kept per layer where the backward pass reads them.
            if (layer.id == LayerId::MaxPool2d && backward_.runs_through(i)) {
                argmax_offsets_[i] = retained_argmax_elements;
                retained_argmax_elements += layer_elements(layer, true);
            }
            if (layer.id == LayerId::Dropout && backward_.runs_through(i)) {
                dropout_offsets_[i] = dropout_mask_elements;
                dropout_mask_elements += layer_elements(layer, false);
            }
            if (should_train_layer(i)) {
                if (!supports_runtime_training(layer.id)) {
                    return make_status(ErrorCode::UnsupportedLayer, "runtime training does not support this parameterized layer");
                }
                // A frozen block of the layer stays as it is: only its trainable blocks get gradients.
                EDGEIST_RETURN_IF_ERROR(require_trainable_layer(layer));
                EDGEIST_RETURN_IF_ERROR(require_layer_encoding(layer, config_.training_data_type));
                gradient_offsets_[i] = gradient_total;
                optimizer_offsets_[i] = optimizer_total_per_state;
                gradient_total += trainable_parameter_count(layer);
                optimizer_total_per_state += trainable_parameter_count(layer);
            }
        }
    }

    if (config_.mode != RuntimeMode::InferenceOnly) {
        if (retained_argmax_elements != buffers.argmax_kept_elements || dropout_mask_elements != buffers.dropout_kept_elements) {
            return make_status(ErrorCode::InvalidModel, "the plan of the training buffers is inconsistent");
        }
        // The layers in front of the backward pass write their indices and masks in a
        // training forward as well, and nobody reads them: they share one block behind
        // the kept ones.
        for (std::size_t i = range_.first; i < range_.last; ++i) {
            const auto id = view_.info().layers[i].id;
            if (id == LayerId::MaxPool2d && !backward_.runs_through(i)) {
                argmax_offsets_[i] = retained_argmax_elements;
            }
            if (id == LayerId::Dropout && !backward_.runs_through(i)) {
                dropout_offsets_[i] = dropout_mask_elements;
            }
        }
        retained_argmax_elements += buffers.argmax_shared_elements;
        dropout_mask_elements += buffers.dropout_shared_elements;
    }

    const std::size_t activation_element_bytes = config_.mode == RuntimeMode::InferenceOnly
        ? numeric_data_type_bytes(config_.inference_data_type)
        : std::max(numeric_data_type_bytes(config_.inference_data_type), numeric_data_type_bytes(config_.training_data_type));
    const std::size_t activation_bytes = max_activation_elements * activation_element_bytes;
    std::byte* a = nullptr;
    std::byte* b = nullptr;
    EDGEIST_RETURN_IF_ERROR(arena_->allocate_bytes(activation_bytes, a));
    EDGEIST_RETURN_IF_ERROR(arena_->allocate_bytes(activation_bytes, b));
    activation_a_ = ByteSpan(a, activation_bytes);
    activation_b_ = ByteSpan(b, activation_bytes);
    // Hold slots, one behind the other; a plain chain has none and allocates nothing here.
    hold_element_bytes_ = activation_element_bytes;
    activation_hold_ = ByteSpan();
    grad_hold_ = Span<float>();
    if (graph.hold_elements != 0U) {
        const std::size_t hold_bytes = graph.hold_elements * activation_element_bytes;
        std::byte* hold = nullptr;
        EDGEIST_RETURN_IF_ERROR(arena_->allocate_bytes(hold_bytes, hold));
        activation_hold_ = ByteSpan(hold, hold_bytes);
    }

    if (config_.mode != RuntimeMode::InferenceOnly) {
        float* ga = nullptr;
        float* gb = nullptr;
        std::byte* saved = nullptr;
        float* grads = nullptr;
        float* opt1 = nullptr;
        float* opt2 = nullptr;
        std::uint32_t* argmax = nullptr;
        std::uint8_t* dropout_masks = nullptr;
        // Two gradient buffers for the layers of the backward pass, and the slots in which
        // the gradients of held tensors are summed.
        EDGEIST_RETURN_IF_ERROR(arena_->allocate(buffers.gradient_elements, ga));
        EDGEIST_RETURN_IF_ERROR(arena_->allocate(buffers.gradient_elements, gb));
        if (graph.gradient_hold_elements != 0U) {
            float* gh = nullptr;
            EDGEIST_RETURN_IF_ERROR(arena_->allocate(graph.gradient_hold_elements, gh));
            grad_hold_ = Span<float>(gh, graph.gradient_hold_elements);
        }
        EDGEIST_RETURN_IF_ERROR(arena_->allocate_bytes(saved_total_bytes, saved));
        EDGEIST_RETURN_IF_ERROR(arena_->allocate(gradient_total, grads));
        if (config_.optimizer == OptimizerKind::Momentum || config_.optimizer == OptimizerKind::Adam) {
            EDGEIST_RETURN_IF_ERROR(arena_->allocate(optimizer_total_per_state, opt1));
            std::fill(opt1, opt1 + optimizer_total_per_state, 0.0F);
        }
        if (config_.optimizer == OptimizerKind::Adam) {
            EDGEIST_RETURN_IF_ERROR(arena_->allocate(optimizer_total_per_state, opt2));
            std::fill(opt2, opt2 + optimizer_total_per_state, 0.0F);
        }
        EDGEIST_RETURN_IF_ERROR(arena_->allocate(retained_argmax_elements, argmax));
        EDGEIST_RETURN_IF_ERROR(arena_->allocate(dropout_mask_elements, dropout_masks));
        grad_a_ = Span<float>(ga, buffers.gradient_elements);
        grad_b_ = Span<float>(gb, buffers.gradient_elements);
        saved_activations_ = ByteSpan(saved, saved_total_bytes);
        gradients_ = Span<float>(grads, gradient_total);
        opt_state_1_ = Span<float>(opt1, (config_.optimizer == OptimizerKind::Momentum || config_.optimizer == OptimizerKind::Adam) ? optimizer_total_per_state : 0U);
        opt_state_2_ = Span<float>(opt2, config_.optimizer == OptimizerKind::Adam ? optimizer_total_per_state : 0U);
        argmax_ = Span<std::uint32_t>(argmax, retained_argmax_elements);
        dropout_masks_ = Span<std::uint8_t>(dropout_masks, dropout_mask_elements);
        std::fill(gradients_.begin(), gradients_.end(), 0.0F);
    } else if (max_argmax_elements > 0U) {
        std::uint32_t* argmax = nullptr;
        EDGEIST_RETURN_IF_ERROR(arena_->allocate(max_argmax_elements, argmax));
        argmax_ = Span<std::uint32_t>(argmax, max_argmax_elements);
    }

    // State, gate buffer and BPTT cache of the recurrent layers, behind everything else.
    EDGEIST_RETURN_IF_ERROR(init_recurrent_layers());

    rng_state_ = config_.deterministic_seed;
    initialized_ = true;
    return Status::success();
}

auto ModelRuntime::should_train_layer(std::size_t layer_index) const noexcept -> bool
{
    // One definition for the runtime, the memory planner and the plan of the recurrent
    // layers (training_plan.hpp): a layer with a trainable block that the mode selects.
    return training_mode_trains_layer(view_.info(), config_, layer_index);
}

// A fused activation is back-propagated from the layer's stored output, because that is
// all a layer with a fused activation keeps. HardSwish is the one function whose derivative
// needs the value before the activation, so a layer with a fused HardSwish cannot pass a
// gradient on. The check covers the layers that the planned backward pass runs through
// (plan_backward, training_plan.hpp): all owned layers in FullTraining and in a partition
// behind the first trained layer, else the layers from the first trained layer on. A
// caller cannot take the pass further (backward_impl refuses the gradient at the input of a
// range that the plan does not reach), so a fused HardSwish in front of the first trained
// layer, as in the frozen features of a MobileNetV3 whose classifier is retrained, stays
// allowed. A standalone HardSwish layer keeps its input and is trainable.
auto ModelRuntime::require_trainable_fused_activations() const noexcept -> Status
{
    const auto plan = plan_backward(view_.info(), range_, config_);
    for (std::size_t i = range_.first; i < range_.last; ++i) {
        if (plan.runs_through(i) && activation_derivative_needs_input(view_.info().layers[i].activation)) {
            return make_status(ErrorCode::UnsupportedLayer,
                "a layer with a fused HardSwish cannot be trained through: its derivative needs the value before the activation; "
                "use a standalone HardSwish layer behind the layer instead");
        }
    }
    return Status::success();
}

auto ModelRuntime::loss_is_fused_with_final_sigmoid() const noexcept -> bool
{
    return config_.loss == LossKind::SigmoidBinaryCrossEntropy && ends_in_sigmoid(view_.info());
}

auto ModelRuntime::typed_view_for_bytes(ByteSpan bytes, NumericDataType type, std::size_t elements, float scale) noexcept -> MutableTypedTensorView
{
    return MutableTypedTensorView { bytes.subspan(0, typed_tensor_bytes(elements, type)), type, elements, scale };
}

auto ModelRuntime::typed_view_for_bytes(ConstByteSpan bytes, NumericDataType type, std::size_t elements, float scale) const noexcept -> ConstTypedTensorView
{
    return ConstTypedTensorView { bytes.subspan(0, typed_tensor_bytes(elements, type)), type, elements, scale };
}

auto ModelRuntime::tensor_scale(std::size_t tensor) const noexcept -> float
{
    const auto& info = view_.info();
    const float scale = tensor == 0U ? info.input_scale : (tensor <= info.layers.size() ? info.layers[tensor - 1U].output_scale : 0.0F);
    return scale > 0.0F ? scale : config_.quantization.activation_scale;
}

auto ModelRuntime::tensor_zero_point(std::size_t tensor) const noexcept -> std::int32_t
{
    // The reader guarantees a zero point of 0 for a tensor without a scale.
    const auto& info = view_.info();
    if (tensor == 0U) {
        return info.input_zero_point;
    }
    return tensor <= info.layers.size() ? info.layers[tensor - 1U].output_zero_point : 0;
}

auto ModelRuntime::tensor_view(ByteSpan bytes, NumericDataType type, std::size_t elements, std::size_t tensor) const noexcept -> MutableTypedTensorView
{
    return MutableTypedTensorView { bytes.subspan(0, typed_tensor_bytes(elements, type)), type, elements, tensor_scale(tensor), tensor_zero_point(tensor) };
}

auto ModelRuntime::tensor_is_held(std::size_t tensor) const noexcept -> bool
{
    return tensor < hold_offsets_.size() && hold_offsets_[tensor] != npos;
}

auto ModelRuntime::held_tensor(std::size_t tensor, NumericDataType type, std::size_t elements) noexcept -> MutableTypedTensorView
{
    const auto slot = activation_hold_.subspan(hold_offsets_[tensor] * hold_element_bytes_, activation_hold_.size());
    return tensor_view(slot, type, elements, tensor);
}

auto ModelRuntime::gradient_is_held(std::size_t tensor) const noexcept -> bool
{
    return tensor < gradient_hold_offsets_.size() && gradient_hold_offsets_[tensor] != npos;
}

auto ModelRuntime::held_gradient(std::size_t tensor, std::size_t elements) noexcept -> Span<float>
{
    return gradient_is_held(tensor) ? grad_hold_.subspan(gradient_hold_offsets_[tensor], elements) : Span<float>();
}

auto ModelRuntime::saved_tensor(std::size_t tensor, std::size_t elements) const noexcept -> ConstTypedTensorView
{
    if (tensor >= saved_offsets_.size() || saved_offsets_[tensor] == npos) {
        return ConstTypedTensorView {};
    }
    const auto bytes = saved_activations_.subspan(saved_offsets_[tensor], typed_tensor_bytes(elements, config_.training_data_type));
    return ConstTypedTensorView { const_bytes_from_mutable(bytes), config_.training_data_type, elements, tensor_scale(tensor), tensor_zero_point(tensor) };
}

auto ModelRuntime::save_tensor(std::size_t tensor, ConstTypedTensorView value) noexcept -> Status
{
    if (tensor >= saved_offsets_.size() || saved_offsets_[tensor] == npos) {
        return Status::success();
    }
    const auto bytes = typed_tensor_bytes(value.elements, value.type);
    if (saved_offsets_[tensor] > saved_activations_.size() || bytes > saved_activations_.size() - saved_offsets_[tensor] || bytes > value.bytes.size()) {
        return make_status(ErrorCode::BufferTooSmall, "saved activation tensor too small");
    }
    if (bytes != 0U) {
        std::memcpy(saved_activations_.data() + saved_offsets_[tensor], value.bytes.data(), bytes);
    }
    return Status::success();
}

auto ModelRuntime::require_layer_encoding(const LayerInfo& layer, NumericDataType execution_type) const noexcept -> Status
{
    // Frozen blocks are executed like trainable ones, so they have to match as well. The
    // bias may be float32 instead (model_requirements.hpp); the layers read it in its own type.
    if (!layer.has_params()) {
        return Status::success();
    }
    if (data_encoding_to_numeric_type(layer.data_encoding) != execution_type) {
        return make_status(ErrorCode::UnsupportedDataEncoding,
            "selected runtime data type must match the exported parameter encoding; export weights as int8/fp16/fp32 instead of casting float32 at runtime");
    }
    return Status::success();
}

auto ModelRuntime::require_trainable_layer(const LayerInfo& layer) const noexcept -> Status
{
    // Weights with scales of their own are trained for Linear layers (the classifier head of
    // a quantised model). A convolution with such weights can be executed and passes
    // gradients on, but its weights are not updated by this runtime.
    if (layer.id == LayerId::Conv2d && layer.weight_scale_count != 0U && layer.weights_trainable != 0U) {
        return make_status(ErrorCode::UnsupportedLayer,
            "training the weights of a Conv2d layer with weight scales is not supported: freeze them or keep the layer out of the training mode");
    }
    return Status::success();
}

auto ModelRuntime::storage_offset(std::uint32_t elements, std::uint32_t trainable_offset) const noexcept -> std::size_t
{
    // The offsets in the layer headers are offsets in the complete trainable image; the
    // storage holds the trainable image of this model image, which for a partition image
    // begins at partition_image.trainable_offset of the complete one. ModelView::validate
    // checked that every block of a layer the image holds lies there. An empty block has no
    // place: 0.
    return elements != 0U ? static_cast<std::size_t>(trainable_offset) - view_.info().partition_image.trainable_offset : 0U;
}

auto ModelRuntime::layer_param_const_views(const LayerInfo& layer, ParameterConstViews& views) const noexcept -> Status
{
    if (trainable_storage_ == nullptr) {
        return make_status(ErrorCode::NotInitialized, "runtime has no trainable storage");
    }
    if (!view_.info().holds_parameters(layer.layer_nr)) {
        return make_status(ErrorCode::InvalidArgument, "the partition image does not hold the parameters of this layer");
    }
    // A block is frozen (in the bytes of its layer in the model image, read in place) or
    // trainable (in the trainable storage); resolve_partition() turned down a mixture.
    const ConstByteSpan model = view_.model_bytes();
    const auto block = [&](std::uint32_t frozen, std::uint32_t frozen_offset, std::uint32_t trainable, std::uint32_t trainable_offset,
                           DataEncodingId encoding, ConstByteSpan& out) noexcept -> Status {
        const auto bytes = (static_cast<std::size_t>(frozen) + trainable) * data_encoding_bytes(encoding);
        if (frozen != 0U) {
            const std::size_t start = layer.file_offset + frozen_offset;
            if (start > model.size() || bytes > model.size() - start) {
                return make_status(ErrorCode::OutOfBounds, "frozen parameter block outside the model image");
            }
            out = model.subspan(start, bytes);
            return Status::success();
        }
        out = const_byte_span_from_storage(*trainable_storage_, storage_offset(trainable, trainable_offset), bytes);
        if (trainable != 0U && out.data() == nullptr) {
            return make_status(ErrorCode::StorageError, "parameter span outside trainable storage");
        }
        return Status::success();
    };
    ConstByteSpan weights;
    ConstByteSpan bias;
    EDGEIST_RETURN_IF_ERROR(block(layer.weights_frozen, layer.offsets.weightsFrozenOffset, layer.weights_trainable, layer.offsets.weightsTrainableOffset,
        layer.data_encoding, weights));
    EDGEIST_RETURN_IF_ERROR(block(layer.bias_frozen, layer.offsets.biasFrozenOffset, layer.bias_trainable, layer.offsets.biasTrainableOffset,
        layer.bias_encoding, bias));
    views.weights = ConstTypedTensorView { weights, data_encoding_to_numeric_type(layer.data_encoding),
        static_cast<std::size_t>(layer.weights_frozen) + layer.weights_trainable, parameter_scale_for_weights() };
    views.bias = ConstTypedTensorView { bias, data_encoding_to_numeric_type(layer.bias_encoding),
        static_cast<std::size_t>(layer.bias_frozen) + layer.bias_trainable, parameter_scale_for_bias() };
    views.scales = {};
    if (layer.weight_scale_count != 0U) {
        // float32 values in the layer's bytes; ModelView::validate checked where they are and what they hold.
        views.scales = layers::WeightScales { model.data() + layer.file_offset + layer.weight_scales_offset, layer.weight_scale_count };
    }
    return Status::success();
}

auto ModelRuntime::layer_param_mutable_views(const LayerInfo& layer, ParameterMutableViews& views) noexcept -> Status
{
    if (trainable_storage_ == nullptr) {
        return make_status(ErrorCode::NotInitialized, "runtime has no trainable storage");
    }
    if (!view_.info().holds_parameters(layer.layer_nr)) {
        return make_status(ErrorCode::InvalidArgument, "the partition image does not hold the parameters of this layer");
    }
    // Only what lies in the trainable storage can be written: a frozen block stays an empty view.
    const auto w_bytes = static_cast<std::size_t>(layer.weights_trainable) * data_encoding_bytes(layer.data_encoding);
    const auto b_bytes = static_cast<std::size_t>(layer.bias_trainable) * data_encoding_bytes(layer.bias_encoding);
    const auto weights = byte_span_from_storage(*trainable_storage_, storage_offset(layer.weights_trainable, layer.offsets.weightsTrainableOffset), w_bytes);
    const auto bias = byte_span_from_storage(*trainable_storage_, storage_offset(layer.bias_trainable, layer.offsets.biasTrainableOffset), b_bytes);
    if ((layer.weights_trainable > 0U && weights.data() == nullptr) || (layer.bias_trainable > 0U && bias.data() == nullptr)) {
        return make_status(ErrorCode::StorageError, "parameter span outside trainable storage");
    }
    views.weights = MutableTypedTensorView { weights, data_encoding_to_numeric_type(layer.data_encoding), layer.weights_trainable,
        parameter_scale_for_weights() };
    views.bias = MutableTypedTensorView { bias, data_encoding_to_numeric_type(layer.bias_encoding), layer.bias_trainable, parameter_scale_for_bias() };
    views.scales = {};
    if (layer.weight_scale_count != 0U) {
        views.scales = layers::WeightScales { view_.model_bytes().data() + layer.file_offset + layer.weight_scales_offset, layer.weight_scale_count };
    }
    return Status::success();
}

auto ModelRuntime::encode_range_input(ConstSpan<float> input, ConstSpan<std::uint8_t> pixels, MutableTypedTensorView tensor) noexcept -> Status
{
    if (pixels.empty()) {
        return encode_float_span(input, tensor);
    }
    // inference_u8 and train_sample_u8: the int8 value of a pixel is the pixel plus the zero
    // point of the model input. This is what encode_float_span() stores for the float value
    // pixel * inputScale.
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(tensor, "model input tensor invalid"));
    if (tensor.type != NumericDataType::Int8 || pixels.size() < tensor.elements) {
        return make_status(ErrorCode::InvalidArgument, "8-bit input needs an int8 input tensor of its size");
    }
    auto* q = reinterpret_cast<std::int8_t*>(tensor.bytes.data());
    for (std::size_t i = 0; i < tensor.elements; ++i) {
        q[i] = static_cast<std::int8_t>(std::clamp<std::int32_t>(static_cast<std::int32_t>(pixels[i]) + tensor.zero_point, -128, 127));
    }
    return Status::success();
}

auto ModelRuntime::forward_impl(ConstSpan<float> input, Span<float> output, bool training, ActivationTraceBuffer* trace,
    ConstSpan<std::uint8_t> pixels) noexcept -> Status
{
    const std::size_t model_input_elements = range_.input_elements;
    const std::size_t model_output_elements = range_.output_elements;
    if ((pixels.empty() ? input.size() : pixels.size()) < model_input_elements || output.size() < model_output_elements) {
        return make_status(ErrorCode::BufferTooSmall, "model input or output span too small");
    }
    if (trace != nullptr) {
        if (trace->offsets.size() < view_.info().layers.size() + 1U) {
            return make_status(ErrorCode::BufferTooSmall, "activation trace offset span too small");
        }
        trace->layer_count = 0;
        trace->used_values = 0;
    }

    const NumericDataType execution_type = training ? config_.training_data_type : config_.inference_data_type;
    const auto as_const = [](MutableTypedTensorView tensor) noexcept {
        return as_const_view(tensor);
    };
    // Tensor range_.first is the input of the owned range, tensor i + 1 the output of layer i
    // (graph_plan.hpp). A tensor that only the next layer reads alternates between the two
    // activation buffers, and `chain` is the one of these tensors that was written last. A
    // tensor with a later reader is held: it is written to its hold slot and read from there.
    std::size_t chain_tensor = range_.first;
    auto current_mut = tensor_is_held(chain_tensor) ? held_tensor(chain_tensor, execution_type, model_input_elements)
                                                    : tensor_view(activation_a_, execution_type, model_input_elements, chain_tensor);
    EDGEIST_RETURN_IF_ERROR(encode_range_input(input, pixels, current_mut));
    ConstTypedTensorView chain = as_const(current_mut);
    ByteSpan* next_buffer = &activation_b_;
    // A layer input: its hold slot, or the tensor in the activation buffers.
    const auto tensor_for_reading = [&](std::size_t tensor, std::size_t elements, ConstTypedTensorView& out_view) noexcept -> Status {
        if (tensor_is_held(tensor)) {
            out_view = as_const(held_tensor(tensor, execution_type, elements));
            return Status::success();
        }
        if (tensor != chain_tensor) {
            return make_status(ErrorCode::InvalidModel, "a layer input is no longer available: the tensor was not planned to be held");
        }
        if (chain.elements < elements) {
            return make_status(ErrorCode::BufferTooSmall, "internal activation tensor too small");
        }
        out_view = chain;
        return Status::success();
    };
    if (training) {
        // Kept for the backward pass like the layer outputs below (TensorPlan::saved).
        const auto first_input_elements = layer_elements(view_.info().layers[range_.first], false);
        ConstTypedTensorView first_input;
        EDGEIST_RETURN_IF_ERROR(tensor_for_reading(range_.first, first_input_elements, first_input));
        first_input.elements = first_input_elements;
        EDGEIST_RETURN_IF_ERROR(save_tensor(range_.first, first_input));
    }

    for (std::size_t i = range_.first; i < range_.last; ++i) {
        const auto& layer = view_.info().layers[i];
        const auto in_size = layer_elements(layer, false);
        const auto out_size = layer_elements(layer, true);
        const auto out_tensor = output_tensor(i);
        // The (first) input of the layer and the place of its output.
        ConstTypedTensorView current;
        EDGEIST_RETURN_IF_ERROR(tensor_for_reading(input_tensor(layer, 0U), in_size, current));
        auto out = tensor_is_held(out_tensor) ? held_tensor(out_tensor, execution_type, out_size)
                                              : tensor_view(*next_buffer, execution_type, out_size, out_tensor);
        EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(out, "internal output activation tensor too small"));

        switch (layer.id) {
        case LayerId::Linear: {
            EDGEIST_RETURN_IF_ERROR(require_layer_encoding(layer, execution_type));
            ParameterConstViews params;
            EDGEIST_RETURN_IF_ERROR(layer_param_const_views(layer, params));
            const LinearOperation operation { current, params.weights, params.bias, out, layer.input.width, layer.output.width, layer.activation,
                params.scales };
            // An inference offers the layer to the accelerator first (AccelerationPolicy).
            bool in_hardware = false;
            EDGEIST_RETURN_IF_ERROR(offer_to_accelerator(config_, stats_, training, operation, in_hardware));
            if (!in_hardware) {
                EDGEIST_RETURN_IF_ERROR(compute_in_software(operation));
            }
            break;
        }
        case LayerId::ReLU:
        case LayerId::ReLU6:
        case LayerId::Sigmoid:
        case LayerId::Tanh:
        case LayerId::HardSigmoid:
        case LayerId::HardSwish:
            EDGEIST_RETURN_IF_ERROR(layers::ActivationLayer::forward(layer_activation_kind(layer.id), current, out));
            break;
        case LayerId::Softmax:
            EDGEIST_RETURN_IF_ERROR(layers::SoftmaxLayer::forward(current, out));
            break;
        case LayerId::Flatten:
            EDGEIST_RETURN_IF_ERROR(layers::FlattenLayer::forward(current, out));
            break;
        case LayerId::MaxPool2d: {
            layers::Pool2DParams params { layer.input.channels, layer.input.height, layer.input.width, layer.output.height,
                layer.output.width, layer.kernel[0], layer.kernel[1], layer.kernel[2], layer.kernel[3], layer.kernel[4], layer.kernel[5],
                layer.dilation[0], layer.dilation[1] };
            const auto argmax_offset = training ? argmax_offsets_[i] : 0U;
            EDGEIST_RETURN_IF_ERROR(layers::MaxPool2DLayer::forward(current, out,
                Span<std::uint32_t>(argmax_.data() + argmax_offset, out_size), params));
            break;
        }
        case LayerId::AdaptiveAvgPool1d:
            EDGEIST_RETURN_IF_ERROR(layers::AdaptiveAvgPool1DLayer::forward(current, out,
                layer.input.channels, layer.input.width, layer.output.width));
            break;
        case LayerId::AdaptiveAvgPool2d:
            EDGEIST_RETURN_IF_ERROR(layers::AdaptiveAvgPool2DLayer::forward(current, out,
                layer.input.channels, layer.input.height, layer.input.width, layer.output.height, layer.output.width));
            break;
        case LayerId::Conv2d: {
            EDGEIST_RETURN_IF_ERROR(require_layer_encoding(layer, execution_type));
            ParameterConstViews params_view;
            EDGEIST_RETURN_IF_ERROR(layer_param_const_views(layer, params_view));
            layers::Conv2DParams params { layer.input.channels, layer.output.channels, layer.input.height, layer.input.width,
                layer.output.height, layer.output.width, layer.kernel[0], layer.kernel[1], layer.kernel[2], layer.kernel[3],
                layer.kernel[4], layer.kernel[5], layer.dilation[0], layer.dilation[1], layer.groups, layer.activation };
            const Conv2dOperation operation { current, params_view.weights, params_view.bias, out, params, params_view.scales };
            // An inference offers the layer to the accelerator first (AccelerationPolicy).
            bool in_hardware = false;
            EDGEIST_RETURN_IF_ERROR(offer_to_accelerator(config_, stats_, training, operation, in_hardware));
            if (!in_hardware) {
                EDGEIST_RETURN_IF_ERROR(compute_in_software(operation));
            }
            break;
        }
        case LayerId::BatchNorm1d:
        case LayerId::BatchNorm2d: {
            EDGEIST_RETURN_IF_ERROR(require_layer_encoding(layer, execution_type));
            ParameterConstViews params;
            EDGEIST_RETURN_IF_ERROR(layer_param_const_views(layer, params));
            const auto channels = layer.batch_norm_channels();
            const auto gamma = const_tensor_subview(params.weights, 0U, channels);
            const auto mean = const_tensor_subview(params.weights, channels, channels);
            const auto beta = const_tensor_subview(params.bias, 0U, channels);
            const auto variance = const_tensor_subview(params.bias, channels, channels);
            EDGEIST_RETURN_IF_ERROR(layers::BatchNormLayer::forward(current, gamma, beta, mean, variance, out, 1.0e-5F));
            break;
        }
        case LayerId::Dropout:
            if (training) {
                EDGEIST_RETURN_IF_ERROR(layers::DropoutLayer::forward_training(current, out,
                    Span<std::uint8_t>(dropout_masks_.data() + dropout_offsets_[i], in_size), layer.dropout_rate, rng_state_));
            } else {
                EDGEIST_RETURN_IF_ERROR(layers::DropoutLayer::forward_inference(current, out));
            }
            break;
        case LayerId::Add: {
            ConstTypedTensorView first = current;
            first.elements = in_size;
            ConstTypedTensorView second;
            EDGEIST_RETURN_IF_ERROR(tensor_for_reading(input_tensor(layer, 1U), layer.second_input_elements, second));
            second.elements = layer.second_input_elements;
            EDGEIST_RETURN_IF_ERROR(layers::AddLayer::forward(first, second, out, layer.activation));
            break;
        }
        case LayerId::Mul: {
            // The second input has the element count of the first or one value per channel
            // (a squeeze-and-excitation scale): model_format.cpp checks that.
            ConstTypedTensorView first = current;
            first.elements = in_size;
            ConstTypedTensorView second;
            EDGEIST_RETURN_IF_ERROR(tensor_for_reading(input_tensor(layer, 1U), layer.second_input_elements, second));
            second.elements = layer.second_input_elements;
            EDGEIST_RETURN_IF_ERROR(layers::MulLayer::forward(first, second, out, layer.input.channels, layer.activation));
            break;
        }
        case LayerId::LSTM:
        case LayerId::GRU:
            EDGEIST_RETURN_IF_ERROR(recurrent_forward(i, current, out, execution_type, training));
            break;
        }
        if (layer_observer_ != nullptr) {
            layer_observer_(layer_observer_context_, i);
        }

        if (trace != nullptr) {
            if (trace->used_values > trace->values.size() || out_size > trace->values.size() - trace->used_values) {
                return make_status(ErrorCode::BufferTooSmall, "activation trace value span too small");
            }
            trace->offsets[i] = trace->used_values;
            EDGEIST_RETURN_IF_ERROR(decode_to_float_span(as_const(out), Span<float>(trace->values.data() + trace->used_values, out_size)));
            trace->used_values += static_cast<std::uint32_t>(out_size);
            trace->layer_count = static_cast<std::uint32_t>(i + 1U);
            trace->offsets[i + 1U] = trace->used_values;
        }

        if (training) {
            EDGEIST_RETURN_IF_ERROR(save_tensor(out_tensor, as_const(out)));
        }
        if (!tensor_is_held(out_tensor)) {
            chain = as_const(out);
            chain_tensor = out_tensor;
            next_buffer = (next_buffer == &activation_a_) ? &activation_b_ : &activation_a_;
        }
    }

    // The output of the range is the output of its last layer. No layer of the range reads
    // it, so it is never held.
    if (chain_tensor != range_.last) {
        return make_status(ErrorCode::InvalidModel, "the output of the last layer is not available: the tensor plan is inconsistent");
    }
    EDGEIST_RETURN_IF_ERROR(decode_to_float_span(chain, output));
    return Status::success();
}

auto ModelRuntime::inference(ConstSpan<float> input, Span<float> output) noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "runtime not initialized");
    }
    if (!range_.whole_model) {
        return make_status(ErrorCode::InvalidArgument, "runtime owns a layer range; use forward_partition");
    }
    return forward_impl(input, output, false, nullptr);
}

auto ModelRuntime::inference_with_trace(ConstSpan<float> input, Span<float> output, ActivationTraceBuffer& trace) noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "runtime not initialized");
    }
    if (!range_.whole_model) {
        return make_status(ErrorCode::InvalidArgument, "runtime owns a layer range; use forward_partition");
    }
    return forward_impl(input, output, false, &trace);
}

auto ModelRuntime::require_u8_inference() const noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "runtime not initialized");
    }
    return require_u8_input(config_.inference_data_type, false);
}

auto ModelRuntime::require_u8_input(NumericDataType execution_type, bool training) const noexcept -> Status
{
    if (!range_.whole_model) {
        return make_status(ErrorCode::InvalidArgument,
            training ? "runtime owns a layer range; train_sample_u8 needs the whole model" : "runtime owns a layer range; inference_u8 needs the whole model");
    }
    if (execution_type != NumericDataType::Int8) {
        return make_status(ErrorCode::InvalidArgument,
            training ? "train_sample_u8 needs int8 as training data type" : "inference_u8 needs int8 as inference data type");
    }
    if (!(view_.info().input_scale > 0.0F)) {
        return make_status(ErrorCode::InvalidArgument,
            training ? "train_sample_u8 needs a model that specifies its input scale (inputScale)"
                     : "inference_u8 needs a model that specifies its input scale (inputScale)");
    }
    return Status::success();
}

auto ModelRuntime::inference_u8(ConstSpan<std::uint8_t> input, Span<float> output) noexcept -> Status
{
    EDGEIST_RETURN_IF_ERROR(require_u8_inference());
    if (input.data() == nullptr || input.size() < range_.input_elements) {
        return make_status(ErrorCode::BufferTooSmall, "model input or output span too small");
    }
    return forward_impl(ConstSpan<float>(), output, false, nullptr, input);
}

auto ModelRuntime::inference_u8_with_trace(ConstSpan<std::uint8_t> input, Span<float> output, ActivationTraceBuffer& trace) noexcept -> Status
{
    EDGEIST_RETURN_IF_ERROR(require_u8_inference());
    if (input.data() == nullptr || input.size() < range_.input_elements) {
        return make_status(ErrorCode::BufferTooSmall, "model input or output span too small");
    }
    return forward_impl(ConstSpan<float>(), output, false, &trace, input);
}

auto ModelRuntime::begin_micro_batch() noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#endif
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "runtime not initialized");
    }
    if (config_.mode == RuntimeMode::InferenceOnly) {
        return make_status(ErrorCode::DisabledFeature, "training disabled by runtime mode");
    }
    std::fill(gradients_.begin(), gradients_.end(), 0.0F);
    forward_pending_ = false;
    return Status::success();
}

auto ModelRuntime::train_sample(ConstSpan<float> input, ConstSpan<float> expected_output, float* loss_out) noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    (void)input;
    (void)expected_output;
    (void)loss_out;
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    if (!range_.whole_model) {
        return make_status(ErrorCode::InvalidArgument, "runtime owns a layer range; use forward_partition and backward_partition");
    }
    EDGEIST_RETURN_IF_ERROR(require_training_ready());
    // This forward and backward replace what an earlier forward_partition() retained.
    forward_pending_ = false;
    EDGEIST_RETURN_IF_ERROR(forward_impl(input, Span<float>(grad_b_.data(), range_.output_elements), true, nullptr));
    EDGEIST_RETURN_IF_ERROR(loss_gradient_impl(expected_output, loss_out));
    return backward_impl(Span<float>());
#endif
}

auto ModelRuntime::train_sample_u8(ConstSpan<std::uint8_t> input, ConstSpan<float> expected_output, float* loss_out) noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    (void)input;
    (void)expected_output;
    (void)loss_out;
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    EDGEIST_RETURN_IF_ERROR(require_training_ready());
    EDGEIST_RETURN_IF_ERROR(require_u8_input(config_.training_data_type, true));
    if (input.data() == nullptr || input.size() < range_.input_elements) {
        return make_status(ErrorCode::BufferTooSmall, "model input or output span too small");
    }
    // As train_sample(), with the pixels written into the int8 input tensor directly.
    forward_pending_ = false;
    EDGEIST_RETURN_IF_ERROR(forward_impl(ConstSpan<float>(), Span<float>(grad_b_.data(), range_.output_elements), true, nullptr, input));
    EDGEIST_RETURN_IF_ERROR(loss_gradient_impl(expected_output, loss_out));
    return backward_impl(Span<float>());
#endif
}

auto ModelRuntime::require_training_ready() const noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "runtime not initialized");
    }
    if (config_.mode == RuntimeMode::InferenceOnly) {
        return make_status(ErrorCode::DisabledFeature, "training disabled by runtime mode");
    }
    for (std::size_t i = range_.first; i < range_.last; ++i) {
        if (!supports_runtime_training(view_.info().layers[i].id)) {
            return make_status(ErrorCode::UnsupportedLayer, "the model contains a layer type that the runtime cannot train");
        }
    }
    return Status::success();
#endif
}

// Expects the prediction of the preceding training forward in grad_b_; leaves the loss
// gradient in grad_a_.
auto ModelRuntime::loss_gradient_impl(ConstSpan<float> expected_output, float* loss_out) noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    (void)expected_output;
    (void)loss_out;
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    const std::size_t out_elems = range_.output_elements;
    Span<float> prediction(grad_b_.data(), out_elems);
    if (expected_output.size() < out_elems) {
        return make_status(ErrorCode::BufferTooSmall, "expected output too small");
    }
    float loss = 0.0F;
    if (loss_is_fused_with_final_sigmoid()) {
        // The model already applied the sigmoid: the loss takes its probabilities, and the
        // gradient is the one at the sigmoid's input (backward_impl skips its derivative).
        EDGEIST_RETURN_IF_ERROR(losses::sigmoid_bce_value_from_probabilities(ConstSpan<float>(prediction.data(), out_elems), expected_output, loss));
        EDGEIST_RETURN_IF_ERROR(losses::sigmoid_bce_gradient_from_probabilities(ConstSpan<float>(prediction.data(), out_elems), expected_output,
            Span<float>(grad_a_.data(), out_elems)));
    } else {
        EDGEIST_RETURN_IF_ERROR(losses::value(config_.loss, ConstSpan<float>(prediction.data(), out_elems), expected_output, loss));
        EDGEIST_RETURN_IF_ERROR(losses::gradient(config_.loss, ConstSpan<float>(prediction.data(), out_elems), expected_output,
            Span<float>(grad_a_.data(), out_elems)));
    }
    if (loss_out != nullptr) {
        *loss_out = loss;
    }
    stats_.last_loss = loss;
    return apply_gradient_precision(Span<float>(grad_a_.data(), out_elems), config_.training_data_type, config_.quantization.gradient_scale);
#endif
}

// Expects the gradient at the output of the owned range in grad_a_.
auto ModelRuntime::backward_impl(Span<float> grad_out) noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    (void)grad_out;
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    const std::size_t out_elems = range_.output_elements;
    if (grad_out.data() != nullptr && grad_out.size() < range_.input_elements) {
        return make_status(ErrorCode::BufferTooSmall, "partition input gradient span too small");
    }
    // Gradients mirror the tensors of forward_impl. The gradient of a tensor that only the
    // next layer reads alternates between grad_a_ and grad_b_; chain_grad is the one of the
    // two that was written last. The gradient of a held tensor is the sum of what all its
    // readers pass back: it is collected in the tensor's slot of grad_hold_
    // (add_input_gradient) and is complete when the loop reaches the layer that produced the
    // tensor, because all readers of a tensor come behind its producer.
    Span<float> chain_grad = grad_a_;
    // Where the pass ends. Nothing in front of the first trained layer of the model needs a
    // gradient, so the pass stops at that layer (or does not run at all when the layer lies
    // behind this range), unless the caller asks for the gradient at the input of the range.
    // The layers that are left out computed gradients that nobody read.
    const bool input_gradient_wanted = grad_out.data() != nullptr;
    const std::size_t first_trained_in_range = std::clamp(first_trained_layer_, range_.first, range_.last);
    const std::size_t stop = input_gradient_wanted ? range_.first : first_trained_in_range;
    // A recurrent layer in front of the first trained layer is frozen and keeps no cache for
    // back-propagation through time: the caller cannot have a gradient that would pass it.
    // (Checked before any layer accumulates a gradient.)
    for (std::size_t idx = stop; idx < first_trained_in_range; ++idx) {
        if (layer_is_recurrent(view_.info().layers[idx].id)) {
            return make_status(ErrorCode::InvalidArgument,
                "the gradient at the partition input was asked for, but it would have to pass a recurrent layer that the training mode does not "
                "train: such a layer keeps no cache for back-propagation through time");
        }
    }
    // Memory is planned for the pass that training needs (training_plan.hpp). The layers in
    // front of it kept nothing for a backward pass, so the gradient at the input of the
    // range exists only when the planned pass reaches the first owned layer.
    if (stop < backward_.first_layer) {
        return make_status(ErrorCode::InvalidArgument,
            "the gradient at the input of this layer range was asked for, but no backward pass is planned through its first layers: the training "
            "mode trains nothing in front of them, so their inputs are not kept (LastLayerTraining and FrozenLayerTraining plan the pass from "
            "the first trained layer on; FullTraining plans it through all layers)");
    }
    if (stop < range_.last && out_elems > chain_grad.size()) {
        return make_status(ErrorCode::BufferTooSmall, "gradient buffer too small for the partition output");
    }

    for (std::size_t idx = range_.last; idx-- > stop;) {
        const auto& layer = view_.info().layers[idx];
        const auto in_size = layer_elements(layer, false);
        const auto out_size = layer_elements(layer, true);
        const auto in_tensor = input_tensor(layer, 0U);
        const auto out_tensor = output_tensor(idx);
        // The saved (first) input of the layer; empty for a layer that needs none (Add).
        const ConstTypedTensorView saved = saved_tensor(in_tensor, in_size);
        // The gradient at the layer output, and the gradient buffer it does not occupy: the
        // layer writes the gradient at its input there.
        const Span<float> output_grad = tensor_is_held(out_tensor) ? held_gradient(out_tensor, out_size) : chain_grad.subspan(0U, out_size);
        const ConstSpan<float> current_grad(output_grad.data(), output_grad.size());
        const Span<float> scratch = chain_grad.data() == grad_a_.data() ? grad_b_ : grad_a_;
        if (current_grad.size() < out_size || scratch.size() < in_size) {
            return make_status(ErrorCode::BufferTooSmall, "gradient buffer too small for a layer");
        }
        Span<float> dst(scratch.data(), in_size);
        // The loss gradient of a fused loss is already the one at the input of the model's
        // final Softmax or sigmoid; that function passes it through.
        const bool last_model_layer = idx + 1U == view_.info().layers.size();
        const bool sigmoid_fused_with_loss = last_model_layer && loss_is_fused_with_final_sigmoid();

        if (layer.activation != ActivationKind::None && !sigmoid_fused_with_loss) {
            // In place: current_grad becomes the gradient at the value before the activation.
            EDGEIST_RETURN_IF_ERROR(fused_activation_backward(idx, output_grad));
        }

        if (layer.id == LayerId::Add) {
            // A sum passes the gradient at its result on to both inputs unchanged.
            EDGEIST_RETURN_IF_ERROR(apply_gradient_precision(output_grad, config_.training_data_type, config_.quantization.gradient_scale));
            const auto second_tensor = input_tensor(layer, 1U);
            EDGEIST_RETURN_IF_ERROR(add_input_gradient(in_tensor, idx, current_grad, true, scratch, chain_grad));
            EDGEIST_RETURN_IF_ERROR(add_input_gradient(second_tensor, idx, current_grad, second_tensor != in_tensor, scratch, chain_grad));
            continue;
        }

        if (layer.id == LayerId::Mul) {
            EDGEIST_RETURN_IF_ERROR(mul_backward(idx, output_grad, scratch, chain_grad));
            continue;
        }

        // Every other layer has one input: it writes the gradient at that input to dst.
        switch (layer.id) {
        case LayerId::Softmax:
            if (idx + 1U == view_.info().layers.size() && config_.loss == LossKind::CrossEntropy) {
                // Fused Softmax + cross-entropy: losses::gradient already returned p - t at the logits.
                std::copy(current_grad.begin(), current_grad.begin() + out_size, dst.begin());
            } else {
                EDGEIST_RETURN_IF_ERROR(layers::SoftmaxLayer::backward_from_input(saved, current_grad, dst));
            }
            break;
        case LayerId::ReLU:
        case LayerId::ReLU6:
        case LayerId::Sigmoid:
        case LayerId::Tanh:
        case LayerId::HardSigmoid:
        case LayerId::HardSwish:
            if (layer.id == LayerId::Sigmoid && sigmoid_fused_with_loss) {
                // Final Sigmoid + SigmoidBinaryCrossEntropy: the gradient is already the one at the logits.
                std::copy(current_grad.begin(), current_grad.begin() + out_size, dst.begin());
            } else {
                EDGEIST_RETURN_IF_ERROR(layers::ActivationLayer::backward(layer_activation_kind(layer.id), saved, current_grad, dst));
            }
            break;
        case LayerId::Flatten:
            EDGEIST_RETURN_IF_ERROR(layers::FlattenLayer::backward(current_grad, dst));
            break;
        case LayerId::AdaptiveAvgPool1d:
            EDGEIST_RETURN_IF_ERROR(layers::AdaptiveAvgPool1DLayer::backward(current_grad, dst,
                layer.input.channels, layer.input.width, layer.output.width));
            break;
        case LayerId::AdaptiveAvgPool2d:
            EDGEIST_RETURN_IF_ERROR(layers::AdaptiveAvgPool2DLayer::backward(current_grad, dst,
                layer.input.channels, layer.input.height, layer.input.width, layer.output.height, layer.output.width));
            break;
        case LayerId::Dropout:
            EDGEIST_RETURN_IF_ERROR(layers::DropoutLayer::backward(current_grad,
                ConstSpan<std::uint8_t>(dropout_masks_.data() + dropout_offsets_[idx], in_size), dst, layer.dropout_rate));
            break;
        case LayerId::MaxPool2d: {
            layers::Pool2DParams params { layer.input.channels, layer.input.height, layer.input.width, layer.output.height,
                layer.output.width, layer.kernel[0], layer.kernel[1], layer.kernel[2], layer.kernel[3], layer.kernel[4], layer.kernel[5],
                layer.dilation[0], layer.dilation[1] };
            EDGEIST_RETURN_IF_ERROR(layers::MaxPool2DLayer::backward(current_grad,
                ConstSpan<std::uint32_t>(argmax_.data() + argmax_offsets_[idx], out_size), dst, params));
            break;
        }
        case LayerId::Conv2d: {
            ParameterConstViews params_view;
            EDGEIST_RETURN_IF_ERROR(layer_param_const_views(layer, params_view));
            layers::Conv2DParams params { layer.input.channels, layer.output.channels, layer.input.height, layer.input.width,
                layer.output.height, layer.output.width, layer.kernel[0], layer.kernel[1], layer.kernel[2], layer.kernel[3],
                layer.kernel[4], layer.kernel[5], layer.dilation[0], layer.dilation[1], layer.groups };
            // Gradients for the blocks that are trained: none for a frozen block or a layer outside the training mode.
            const bool train_this_layer = should_train_layer(idx) && gradient_offsets_[idx] != npos;
            const layers::ParameterGradients which { train_this_layer && layer.weights_trainable != 0U, train_this_layer && layer.bias_trainable != 0U };
            Span<float> gw;
            Span<float> gb;
            if (train_this_layer) {
                gw = Span<float>(gradients_.data() + gradient_offsets_[idx], layer.trained_weight_elements());
                gb = Span<float>(gradients_.data() + gradient_offsets_[idx] + layer.trained_weight_elements(), layer.trained_bias_elements());
            }
            EDGEIST_RETURN_IF_ERROR(layers::Conv2DLayer::backward(saved, current_grad, params_view.weights, dst, gw, gb, params, true, which,
                params_view.scales));
            EDGEIST_RETURN_IF_ERROR(apply_gradient_precision(gw, config_.training_data_type, config_.quantization.gradient_scale));
            EDGEIST_RETURN_IF_ERROR(apply_gradient_precision(gb, config_.training_data_type, config_.quantization.gradient_scale));
            break;
        }
        case LayerId::BatchNorm1d:
        case LayerId::BatchNorm2d: {
            ParameterConstViews params;
            EDGEIST_RETURN_IF_ERROR(layer_param_const_views(layer, params));
            const auto channels = layer.batch_norm_channels();
            const auto gamma = const_tensor_subview(params.weights, 0U, channels);
            const auto mean = const_tensor_subview(params.weights, channels, channels);
            const auto variance = const_tensor_subview(params.bias, channels, channels);
            // gamma is trained with the weight block, beta with the bias block; a frozen block gets no gradient.
            const bool train_this_layer = should_train_layer(idx) && gradient_offsets_[idx] != npos;
            const layers::ParameterGradients which { train_this_layer && layer.weights_trainable != 0U, train_this_layer && layer.bias_trainable != 0U };
            Span<float> grad_gamma;
            Span<float> grad_beta;
            if (train_this_layer) {
                grad_gamma = Span<float>(gradients_.data() + gradient_offsets_[idx], layer.trained_weight_elements());
                grad_beta = Span<float>(gradients_.data() + gradient_offsets_[idx] + layer.trained_weight_elements(), layer.trained_bias_elements());
            }
            EDGEIST_RETURN_IF_ERROR(layers::BatchNormLayer::backward_affine(saved, current_grad, gamma, mean, variance,
                dst, grad_gamma, grad_beta, 1.0e-5F, true, which));
            EDGEIST_RETURN_IF_ERROR(apply_gradient_precision(grad_gamma, config_.training_data_type, config_.quantization.gradient_scale));
            EDGEIST_RETURN_IF_ERROR(apply_gradient_precision(grad_beta, config_.training_data_type, config_.quantization.gradient_scale));
            break;
        }
        case LayerId::Linear: {
            ParameterConstViews params;
            EDGEIST_RETURN_IF_ERROR(layer_param_const_views(layer, params));
            // As for Conv2d. Without any parameter gradient this is the input gradient W^T g alone.
            const bool train_this_layer = should_train_layer(idx) && gradient_offsets_[idx] != npos;
            const layers::ParameterGradients which { train_this_layer && layer.weights_trainable != 0U, train_this_layer && layer.bias_trainable != 0U };
            Span<float> gw;
            Span<float> gb;
            if (train_this_layer) {
                gw = Span<float>(gradients_.data() + gradient_offsets_[idx], layer.trained_weight_elements());
                gb = Span<float>(gradients_.data() + gradient_offsets_[idx] + layer.trained_weight_elements(), layer.trained_bias_elements());
            }
            EDGEIST_RETURN_IF_ERROR(layers::LinearLayer::backward(saved, current_grad, params.weights, dst, gw, gb,
                layer.input.width, layer.output.width, true, which, params.scales));
            EDGEIST_RETURN_IF_ERROR(apply_gradient_precision(gw, config_.training_data_type, config_.quantization.gradient_scale));
            EDGEIST_RETURN_IF_ERROR(apply_gradient_precision(gb, config_.training_data_type, config_.quantization.gradient_scale));
            break;
        }
        case LayerId::LSTM:
        case LayerId::GRU:
            // The gradient at the input is read by the layer that produced the input, if the
            // pass gets that far, or by the caller.
            EDGEIST_RETURN_IF_ERROR(recurrent_backward(idx, saved, current_grad, dst, input_gradient_wanted || in_tensor > stop));
            break;
        default:
            return make_status(ErrorCode::UnsupportedLayer, "unsupported training layer encountered");
        }
        EDGEIST_RETURN_IF_ERROR(apply_gradient_precision(Span<float>(dst.data(), in_size), config_.training_data_type, config_.quantization.gradient_scale));
        EDGEIST_RETURN_IF_ERROR(add_input_gradient(in_tensor, idx, ConstSpan<float>(dst.data(), in_size), true, scratch, chain_grad));
    }

    if (grad_out.data() != nullptr) {
        // The gradient at the input of the range: tensor range_.first.
        const Span<float> input_grad = tensor_is_held(range_.first) ? held_gradient(range_.first, range_.input_elements) : chain_grad;
        if (input_grad.size() < range_.input_elements) {
            return make_status(ErrorCode::BufferTooSmall, "gradient buffer too small for the partition input");
        }
        std::copy(input_grad.begin(), input_grad.begin() + range_.input_elements, grad_out.begin());
    }
    ++stats_.trained_samples;
    return Status::success();
#endif
}

// Backward pass of the Mul layer `idx`: `output_grad` is the gradient at its result (at the
// value before a fused activation). Each input gets the output gradient times the other
// input, which plan_graph saved for both inputs of a Mul (TensorPlan::saved); the share of a
// second input with one value per channel is summed over the channel.
//
// Every share is computed in `scratch` and handed to add_input_gradient(). At most one of the
// two inputs is not held (only the layer directly behind its producer can read a tensor
// that is not held); its share is added last, because add_input_gradient() leaves it in
// `scratch` as the new chain_grad. The shares of held inputs are added to their slots in
// grad_hold_ first, and `scratch` is free again afterwards. A layer that reads the same
// tensor twice passes back the sum of both shares at once.
auto ModelRuntime::mul_backward(std::size_t idx, Span<float> output_grad, Span<float> scratch, Span<float>& chain_grad) noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    (void)idx;
    (void)output_grad;
    (void)scratch;
    (void)chain_grad;
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    const auto& layer = view_.info().layers[idx];
    const auto first_tensor = input_tensor(layer, 0U);
    const auto second_tensor = input_tensor(layer, 1U);
    const std::size_t elements = output_grad.size();
    const std::size_t second_elements = layer.second_input_elements;
    const std::size_t channels = layer.input.channels;
    const ConstSpan<float> grad(output_grad.data(), elements);
    if (scratch.size() < elements) {
        return make_status(ErrorCode::BufferTooSmall, "gradient buffer too small for a mul layer");
    }
    const ConstTypedTensorView first = saved_tensor(first_tensor, elements);
    const ConstTypedTensorView second = saved_tensor(second_tensor, second_elements);
    if (first.elements != elements || second.elements != second_elements) {
        return make_status(ErrorCode::InvalidModel, "the inputs of a mul layer were not saved: the tensor plan is inconsistent");
    }
    const auto pass_back = [&](std::size_t tensor, std::size_t count) noexcept -> Status {
        const Span<float> share(scratch.data(), count);
        EDGEIST_RETURN_IF_ERROR(apply_gradient_precision(share, config_.training_data_type, config_.quantization.gradient_scale));
        return add_input_gradient(tensor, idx, ConstSpan<float>(share.data(), count), true, scratch, chain_grad);
    };
    if (first_tensor == second_tensor) {
        EDGEIST_RETURN_IF_ERROR(layers::MulLayer::backward_square(grad, first, Span<float>(scratch.data(), elements)));
        return pass_back(first_tensor, elements);
    }
    const auto first_share = [&]() noexcept -> Status {
        EDGEIST_RETURN_IF_ERROR(layers::MulLayer::backward_first(grad, second, channels, Span<float>(scratch.data(), elements)));
        return pass_back(first_tensor, elements);
    };
    const auto second_share = [&]() noexcept -> Status {
        EDGEIST_RETURN_IF_ERROR(layers::MulLayer::backward_second(grad, first, channels, Span<float>(scratch.data(), second_elements)));
        return pass_back(second_tensor, second_elements);
    };
    if (tensor_is_held(first_tensor)) {
        EDGEIST_RETURN_IF_ERROR(first_share());
        return second_share();
    }
    EDGEIST_RETURN_IF_ERROR(second_share());
    return first_share();
#endif
}

// Fused activation of layer `idx`: turns `grad`, the gradient at the layer output, into the
// gradient at the value before the activation, in place. The derivative is computed from
// the output the layer stored in the preceding training forward, and this function is the
// one place that knows where that output is:
//
// - the last layer of the owned range: the float32 copy of the range output that
//   forward_impl leaves in grad_b_ (train_sample and forward_partition both pass grad_b_
//   as the output span). backward_impl starts with the gradient in grad_a_ and writes the
//   first input gradient to grad_b_ only after this call, so the copy is still intact.
// - every other layer: the copy of its output tensor in saved_activations_, in the
//   training data type. plan_graph saves the output of every layer with a fused activation
//   (TensorPlan::saved), whoever reads it: the next layer, a later layer, several layers,
//   or an Add as first or second input. In a chain this is the saved input of layer idx + 1.
auto ModelRuntime::fused_activation_backward(std::size_t idx, Span<float> grad) noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    (void)idx;
    (void)grad;
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    const auto kind = view_.info().layers[idx].activation;
    const auto out_size = grad.size();
    const ConstSpan<float> grad_in(grad.data(), out_size);
    if (idx + 1U == range_.last) {
        return activations::apply_derivative(kind, ConstSpan<float>(grad_b_.data(), out_size), grad_in, grad);
    }
    const ConstTypedTensorView stored = saved_tensor(output_tensor(idx), out_size);
    if (stored.elements != out_size) {
        return make_status(ErrorCode::InvalidModel, "the output of a layer with a fused activation was not saved: the tensor plan is inconsistent");
    }
    return activations::apply_derivative(kind, stored, grad_in, grad);
#endif
}

// One reader's share of the gradient of `tensor`: `contribution` is the gradient that layer
// `reader` computed at this input, already in the gradient precision of the training data
// type (apply_gradient_precision), as every gradient that a layer passes back. Where the sum
// of all shares is kept:
//
// - a tensor that is not held has one reader, the layer behind its producer (or one Add
//   that reads it with both inputs). Its gradient goes to `scratch`, the gradient buffer
//   that the reader's own output gradient does not occupy, and chain_grad then names that
//   buffer. `contribution` may already be `scratch`: the layers other than Add write there.
// - a held tensor has its slot in grad_hold_. Its last reader, which backward_impl meets
//   first, overwrites the slot; every other reader adds to it.
//
// first_of_reader is false for the second input of an Add that reads the same tensor
// twice: the share is then added to the first one. A sum of two shares is brought to the
// gradient precision again, so a stored gradient always has it.
auto ModelRuntime::add_input_gradient(std::size_t tensor, std::size_t reader, ConstSpan<float> contribution, bool first_of_reader,
    Span<float> scratch, Span<float>& chain_grad) noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    (void)tensor;
    (void)reader;
    (void)contribution;
    (void)first_of_reader;
    (void)scratch;
    (void)chain_grad;
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    const bool held = tensor_is_held(tensor);
    if (held && !gradient_is_held(tensor)) {
        // The tensor was produced in front of the planned backward pass: nobody reads the
        // sum of its gradients, and no slot is kept for it.
        return Status::success();
    }
    const Span<float> sum = held ? held_gradient(tensor, contribution.size()) : scratch.subspan(0U, contribution.size());
    if (sum.size() < contribution.size()) {
        return make_status(ErrorCode::BufferTooSmall, "gradient buffer too small for a layer input");
    }
    const bool accumulate = !first_of_reader || (held && last_readers_[tensor] != reader);
    EDGEIST_RETURN_IF_ERROR(layers::AddLayer::backward(contribution, sum, accumulate));
    if (!held) {
        chain_grad = scratch;
    }
    return accumulate ? apply_gradient_precision(sum, config_.training_data_type, config_.quantization.gradient_scale) : Status::success();
#endif
}

auto ModelRuntime::forward_partition(ConstSpan<float> input, Span<float> activation_out, ForwardMode mode) noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "runtime not initialized");
    }
    if (mode == ForwardMode::Inference) {
        return forward_impl(input, activation_out, false, nullptr);
    }
#if !EDGEIST_ENABLE_TRAINING
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    EDGEIST_RETURN_IF_ERROR(require_training_ready());
    if (activation_out.size() < range_.output_elements) {
        return make_status(ErrorCode::BufferTooSmall, "partition activation output span too small");
    }
    forward_pending_ = false;
    if (grad_b_.size() < range_.output_elements) {
        // No backward pass is planned for this range and it does not evaluate the loss, so
        // it has no gradient buffers and nobody reads a copy of its output.
        EDGEIST_RETURN_IF_ERROR(forward_impl(input, activation_out, true, nullptr));
    } else {
        // The output is kept in grad_b_ as well: the last partition evaluates the loss on it,
        // and the derivative of a fused activation of the last owned layer is computed from it.
        EDGEIST_RETURN_IF_ERROR(forward_impl(input, Span<float>(grad_b_.data(), range_.output_elements), true, nullptr));
        std::copy(grad_b_.begin(), grad_b_.begin() + range_.output_elements, activation_out.begin());
    }
    forward_pending_ = true;
    return Status::success();
#endif
}

auto ModelRuntime::backward_partition(ConstSpan<float> grad_in, Span<float> grad_out) noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    (void)grad_in;
    (void)grad_out;
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    EDGEIST_RETURN_IF_ERROR(require_training_ready());
    if (!forward_pending_) {
        return make_status(ErrorCode::InvalidArgument, "backward_partition needs a preceding forward_partition in training mode");
    }
    // A partition in front of every trained layer has no backward pass (backward_impl): it
    // may be called without a gradient, to close the pending forward and count the sample.
    const bool no_gradient_needed = grad_in.empty() && grad_out.data() == nullptr && !needs_output_gradient();
    if (!no_gradient_needed && (grad_in.data() == nullptr || grad_in.size() < range_.output_elements)) {
        return make_status(ErrorCode::BufferTooSmall, "partition output gradient span too small");
    }
    forward_pending_ = false;
    // A range without a planned backward pass has no gradient buffers; backward_impl has
    // nothing to do there, or says that the gradient at the input was not planned.
    if (!no_gradient_needed && grad_a_.size() >= range_.output_elements) {
        std::copy(grad_in.begin(), grad_in.begin() + range_.output_elements, grad_a_.begin());
    }
    return backward_impl(grad_out);
#endif
}

auto ModelRuntime::loss_backward_partition(ConstSpan<float> expected_output, Span<float> grad_out, float* loss_out) noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    (void)expected_output;
    (void)grad_out;
    (void)loss_out;
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    EDGEIST_RETURN_IF_ERROR(require_training_ready());
    if (!range_.owns_last_layer) {
        return make_status(ErrorCode::InvalidArgument, "only the partition that owns the last layer computes the loss");
    }
    if (!forward_pending_) {
        return make_status(ErrorCode::InvalidArgument, "loss_backward_partition needs a preceding forward_partition in training mode");
    }
    forward_pending_ = false;
    EDGEIST_RETURN_IF_ERROR(loss_gradient_impl(expected_output, loss_out));
    return backward_impl(grad_out);
#endif
}

auto ModelRuntime::apply_typed_optimizer(MutableTypedTensorView params, ConstSpan<float> grads, OptimizerStateView state,
    float learning_scale) noexcept -> Status
{
    if (params.elements != grads.size()) {
        return make_status(ErrorCode::ShapeMismatch, "optimizer parameter/gradient size mismatch");
    }
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(params, "optimizer typed parameter tensor invalid"));
    if (grads.data() == nullptr && grads.size() != 0U) {
        return make_status(ErrorCode::NullPointer, "optimizer gradients are null");
    }
    const std::uint32_t t = state.timestep == 0 ? 1U : state.timestep;
    const float beta1_corr = math::one_minus_power(config_.beta1, t);
    const float beta2_corr = math::one_minus_power(config_.beta2, t);
    if (config_.optimizer == OptimizerKind::Adam && (beta1_corr == 0.0F || beta2_corr == 0.0F)) {
        return make_status(ErrorCode::NumericError, "Adam bias correction underflow");
    }

    if (params.elements == 0U) {
        return Status::success();
    }
    if (config_.optimizer == OptimizerKind::Momentum && state.momentum_or_m.size() < params.elements) {
        return make_status(ErrorCode::BufferTooSmall, "momentum state too small");
    }
    if (config_.optimizer == OptimizerKind::Adam && (state.momentum_or_m.size() < params.elements || state.velocity_or_v.size() < params.elements)) {
        return make_status(ErrorCode::BufferTooSmall, "adam state too small");
    }

    // The view is valid and the state large enough: nothing below can fail. Every parameter gets
    // the operations of the loop this was, param -= learning rate * (its update), in the same order.
    OptimizerStep step;
    step.kind = config_.optimizer;
    step.learning_rate = config_.learning_rate;
    step.momentum = config_.momentum;
    step.beta1 = config_.beta1;
    step.beta2 = config_.beta2;
    step.epsilon = config_.epsilon;
    step.beta1_corr = beta1_corr;
    step.beta2_corr = beta2_corr;
    step.learning_scale = learning_scale;
    step.clip_factor = gradient_clip_factor_;
    float* m = state.momentum_or_m.data();
    float* v = state.velocity_or_v.data();
    std::byte* data = params.bytes.data();
    switch (params.type) {
    case NumericDataType::Float32:
        apply_step(layers::detail::Fp32Codec(), data, grads.data(), m, v, params.elements, step);
        break;
    case NumericDataType::Float16:
        apply_step(layers::detail::Fp16Codec(), data, grads.data(), m, v, params.elements, step);
        break;
    case NumericDataType::Int8:
        apply_step(layers::detail::codec_of<layers::detail::Int8Codec>(params), data, grads.data(), m, v, params.elements, step);
        break;
    }
    return Status::success();
}

auto ModelRuntime::apply_typed_optimizer(MutableTypedTensorView params, layers::WeightScales scales, ConstSpan<float> grads,
    OptimizerStateView state, float learning_scale) noexcept -> Status
{
    if (scales.empty() || params.type != NumericDataType::Int8) {
        return apply_typed_optimizer(params, grads, state, learning_scale);
    }
    if (scales.count == 1U) {
        params.scale = scales.at(0U);
        return apply_typed_optimizer(params, grads, state, learning_scale);
    }
    // One scale per output channel: the weights of a channel are a contiguous run of the block.
    if (params.elements % scales.count != 0U || params.elements != grads.size()) {
        return make_status(ErrorCode::ShapeMismatch, "weight block does not divide into its output channels");
    }
    const std::size_t per_channel = params.elements / scales.count;
    for (std::size_t channel = 0; channel < scales.count; ++channel) {
        const std::size_t first = channel * per_channel;
        auto block = mutable_tensor_subview(params, first, per_channel);
        block.scale = scales.at(channel);
        OptimizerStateView block_state {};
        block_state.timestep = state.timestep;
        block_state.momentum_or_m = state.momentum_or_m.subspan(first, per_channel);
        block_state.velocity_or_v = state.velocity_or_v.subspan(first, per_channel);
        EDGEIST_RETURN_IF_ERROR(apply_typed_optimizer(block, grads.subspan(first, per_channel), block_state, learning_scale));
    }
    return Status::success();
}

auto ModelRuntime::apply_updates(std::uint32_t accumulated_samples) noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    (void)accumulated_samples;
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    float clip_factor = 1.0F;
    if (initialized_ && config_.mode != RuntimeMode::InferenceOnly && accumulated_samples != 0U && config_.gradient_clip_norm > 0.0F) {
        // The norm is taken over all trained layers of the model, and this runtime only has
        // the gradients of its own.
        if (!range_.whole_model) {
            return make_status(ErrorCode::InvalidArgument,
                "gradient clipping needs the gradients of the whole model: with partitions, sum them with gradient_square_sum() over all "
                "partitions and call apply_clipped_updates() (the distributed Coordinator does this)");
        }
        float square_sum = 0.0F;
        EDGEIST_RETURN_IF_ERROR(gradient_square_sum(accumulated_samples, square_sum));
        clip_factor = gradient_clip_factor(config_.gradient_clip_norm, square_sum);
    }
    return apply_clipped_updates(accumulated_samples, clip_factor);
#endif
}

auto ModelRuntime::gradient_square_sum(std::uint32_t accumulated_samples, float& sum) const noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    (void)accumulated_samples;
    (void)sum;
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "runtime not initialized");
    }
    if (config_.mode == RuntimeMode::InferenceOnly) {
        return make_status(ErrorCode::DisabledFeature, "training disabled by runtime mode");
    }
    if (accumulated_samples == 0U) {
        return make_status(ErrorCode::InvalidArgument, "cannot average gradients over zero samples");
    }
    // gradients_ holds the blocks of the trained layers of the range in layer order, weights
    // before bias, without gaps.
    const float scale = 1.0F / static_cast<float>(accumulated_samples);
    float running = sum;
    for (const float gradient : gradients_) {
        const float averaged = gradient * scale;
        running += averaged * averaged;
    }
    sum = running;
    return Status::success();
#endif
}

auto ModelRuntime::gradient_clip_factor(float clip_norm, float square_sum) noexcept -> float
{
    // torch.nn.utils.clip_grad_norm_: max_norm / (total_norm + 1e-6), at most 1. A norm that
    // is not a number leaves the gradient as it is.
    const float factor = clip_norm / (std::sqrt(square_sum) + 1.0e-6F);
    return factor < 1.0F ? factor : 1.0F;
}

auto ModelRuntime::apply_clipped_updates(std::uint32_t accumulated_samples, float clip_factor) noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    (void)accumulated_samples;
    (void)clip_factor;
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "runtime not initialized");
    }
    if (config_.mode == RuntimeMode::InferenceOnly) {
        return make_status(ErrorCode::DisabledFeature, "training disabled by runtime mode");
    }
    if (accumulated_samples == 0U) {
        return make_status(ErrorCode::InvalidArgument, "cannot apply updates for zero samples");
    }
    if (!(clip_factor >= 0.0F && clip_factor <= 1.0F)) {
        return make_status(ErrorCode::InvalidArgument, "gradient clip factor must be between 0 and 1");
    }
    gradient_clip_factor_ = clip_factor;
    const float scale = 1.0F / static_cast<float>(accumulated_samples);
    // The number of this optimizer step, counted from 1 since init(): Adam's time step. It is
    // counted, not derived from the samples trained so far, so that micro batches of different
    // sizes, samples of a micro batch that was given up, and partitions that count samples
    // differently all get the step number that the moments have actually seen.
    const std::uint32_t step = stats_.optimizer_steps == std::numeric_limits<std::uint32_t>::max() ? stats_.optimizer_steps : stats_.optimizer_steps + 1U;

    for (std::size_t i = 0; i < view_.info().layers.size(); ++i) {
        const auto& layer = view_.info().layers[i];
        if (!should_train_layer(i) || gradient_offsets_[i] == npos) {
            continue;
        }
        ParameterMutableViews params;
        EDGEIST_RETURN_IF_ERROR(layer_param_mutable_views(layer, params));
        // What is updated: the trainable blocks (for BatchNorm their first half, gamma and
        // beta). A frozen block has no elements here, no gradient and no optimizer state.
        const bool batch_norm = layer.id == LayerId::BatchNorm1d || layer.id == LayerId::BatchNorm2d;
        const auto weight_elements = layer.trained_weight_elements();
        const auto bias_elements = layer.trained_bias_elements();
        auto weights = batch_norm ? mutable_tensor_subview(params.weights, 0U, weight_elements) : params.weights;
        auto bias = batch_norm ? mutable_tensor_subview(params.bias, 0U, bias_elements) : params.bias;
        Span<float> gw(gradients_.data() + gradient_offsets_[i], weight_elements);
        Span<float> gb(gradients_.data() + gradient_offsets_[i] + weight_elements, bias_elements);
        const auto state_offset = optimizer_offsets_[i];
        OptimizerStateView state_w {};
        OptimizerStateView state_b {};
        state_w.timestep = step;
        state_b.timestep = step;
        if (config_.optimizer == OptimizerKind::Momentum) {
            state_w.momentum_or_m = Span<float>(opt_state_1_.data() + state_offset, weight_elements);
            state_b.momentum_or_m = Span<float>(opt_state_1_.data() + state_offset + weight_elements, bias_elements);
        } else if (config_.optimizer == OptimizerKind::Adam) {
            state_w.momentum_or_m = Span<float>(opt_state_1_.data() + state_offset, weight_elements);
            state_w.velocity_or_v = Span<float>(opt_state_2_.data() + state_offset, weight_elements);
            state_b.momentum_or_m = Span<float>(opt_state_1_.data() + state_offset + weight_elements, bias_elements);
            state_b.velocity_or_v = Span<float>(opt_state_2_.data() + state_offset + weight_elements, bias_elements);
        }
        if (weight_elements != 0U) {
            EDGEIST_RETURN_IF_ERROR(apply_typed_optimizer(weights, params.scales, ConstSpan<float>(gw.data(), gw.size()), state_w, scale));
        }
        if (bias_elements != 0U) {
            EDGEIST_RETURN_IF_ERROR(apply_typed_optimizer(bias, ConstSpan<float>(gb.data(), gb.size()), state_b, scale));
        }
    }

    // The step counts once every layer has taken it. A runtime without trained layers of its
    // own (a partition in front of the first trained layer) counts as well, so that the
    // partitions of a model agree on the number.
    stats_.optimizer_steps = step;
    return Status::success();
#endif
}

// --- Recurrent layers ----------------------------------------------------------------------------

auto ModelRuntime::init_recurrent_layers() noexcept -> Status
{
    const auto& info = view_.info();
    recurrent_state_ = Span<float>();
    recurrent_scratch_ = Span<float>();
    bptt_cache_ = Span<float>();
    recurrent_state_offsets_.assign(info.layers.size(), npos);
    bptt_cache_offsets_.assign(info.layers.size(), npos);
    first_trained_layer_ = first_trained_layer(info, config_);

    // MemoryPlanner::estimate has made the same plan (and has turned down a configuration
    // that cannot work), so stats_.memory covers what is allocated here.
    RecurrentPlan plan;
    EDGEIST_RETURN_IF_ERROR(plan_recurrent_layers(info, range_, config_, plan));
    if (plan.layers == 0U) {
        return Status::success();
    }
    float* state = nullptr;
    float* scratch = nullptr;
    EDGEIST_RETURN_IF_ERROR(arena_->allocate(plan.state_elements, state));
    EDGEIST_RETURN_IF_ERROR(arena_->allocate(plan.scratch_elements, scratch));
    recurrent_state_ = Span<float>(state, plan.state_elements);
    recurrent_scratch_ = Span<float>(scratch, plan.scratch_elements);
    std::fill(recurrent_state_.begin(), recurrent_state_.end(), 0.0F);
    if (plan.cache_elements != 0U) {
        float* cache = nullptr;
        EDGEIST_RETURN_IF_ERROR(arena_->allocate(plan.cache_elements, cache));
        bptt_cache_ = Span<float>(cache, plan.cache_elements);
    }

    std::size_t state_offset = 0;
    std::size_t cache_offset = 0;
    for (std::size_t i = range_.first; i < range_.last; ++i) {
        const auto& layer = info.layers[i];
        if (!layer_is_recurrent(layer.id)) {
            continue;
        }
        const auto shape = recurrent_shape(layer);
        recurrent_state_offsets_[i] = state_offset;
        state_offset += layers::RecurrentLayer::state_elements(shape.kind, shape.hidden_size);
        const std::size_t steps = recurrent_cached_steps(info, config_, i);
        if (steps != 0U) {
            bptt_cache_offsets_[i] = cache_offset;
            cache_offset += steps * layers::RecurrentLayer::cache_elements_per_step(shape.kind, shape.hidden_size);
        }
    }
    if (state_offset != plan.state_elements || cache_offset != plan.cache_elements) {
        return make_status(ErrorCode::InvalidModel, "the plan of the recurrent layers is inconsistent");
    }
    return Status::success();
}

auto ModelRuntime::reset_state() noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "runtime not initialized");
    }
    std::fill(recurrent_state_.begin(), recurrent_state_.end(), 0.0F);
    return Status::success();
}

auto ModelRuntime::recurrent_forward(std::size_t idx, ConstTypedTensorView input, MutableTypedTensorView output, NumericDataType execution_type,
    bool training) noexcept -> Status
{
    const auto& layer = view_.info().layers[idx];
    if (idx >= recurrent_state_offsets_.size() || recurrent_state_offsets_[idx] == npos) {
        return make_status(ErrorCode::InvalidModel, "a recurrent layer has no state: the plan of the recurrent layers is inconsistent");
    }
    EDGEIST_RETURN_IF_ERROR(require_layer_encoding(layer, execution_type));
    ParameterConstViews params;
    EDGEIST_RETURN_IF_ERROR(layer_param_const_views(layer, params));
    const auto shape = recurrent_shape(layer);
    const Span<float> state = recurrent_state_.subspan(recurrent_state_offsets_[idx], layers::RecurrentLayer::state_elements(shape.kind, shape.hidden_size));
    if (config_.recurrent_state_mode == RecurrentStateMode::ResetPerCall) {
        // Every call is a sequence of its own.
        std::fill(state.begin(), state.end(), 0.0F);
    }
    // A training forward keeps the last steps for the backward pass, if a gradient will pass.
    const std::uint32_t steps
        = (training && bptt_cache_offsets_[idx] != npos) ? layers::RecurrentLayer::cached_steps(layer.time_steps, config_.bptt_window) : 0U;
    const Span<float> cache = steps == 0U
        ? Span<float>()
        : bptt_cache_.subspan(bptt_cache_offsets_[idx], steps * layers::RecurrentLayer::cache_elements_per_step(shape.kind, shape.hidden_size));
    return layers::RecurrentLayer::forward(shape, input, params.weights, params.bias, state, recurrent_scratch_, output, cache, steps);
}

auto ModelRuntime::recurrent_backward(std::size_t idx, ConstTypedTensorView saved_input, ConstSpan<float> grad_output, Span<float> grad_input,
    bool input_gradient) noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    (void)idx;
    (void)saved_input;
    (void)grad_output;
    (void)grad_input;
    (void)input_gradient;
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    const auto& layer = view_.info().layers[idx];
    if (idx >= bptt_cache_offsets_.size() || bptt_cache_offsets_[idx] == npos) {
        // backward_impl only comes here for a recurrent layer at or behind the first trained layer.
        return make_status(ErrorCode::InvalidModel, "a recurrent layer in the backward pass has no cache: the plan of the recurrent layers is inconsistent");
    }
    ParameterConstViews params;
    EDGEIST_RETURN_IF_ERROR(layer_param_const_views(layer, params));
    const auto shape = recurrent_shape(layer);
    const std::uint32_t steps = layers::RecurrentLayer::cached_steps(layer.time_steps, config_.bptt_window);
    const auto cache = bptt_cache_.subspan(bptt_cache_offsets_[idx], steps * layers::RecurrentLayer::cache_elements_per_step(shape.kind, shape.hidden_size));
    // As for Linear and Conv2d: gradients for the blocks that are trained. A layer behind the
    // first trained layer whose blocks are frozen, or that the mode does not train, only
    // passes the gradient on.
    const bool train_this_layer = should_train_layer(idx) && gradient_offsets_[idx] != npos;
    const layers::ParameterGradients which { train_this_layer && layer.weights_trainable != 0U, train_this_layer && layer.bias_trainable != 0U };
    Span<float> gw;
    Span<float> gb;
    if (train_this_layer) {
        gw = Span<float>(gradients_.data() + gradient_offsets_[idx], layer.trained_weight_elements());
        gb = Span<float>(gradients_.data() + gradient_offsets_[idx] + layer.trained_weight_elements(), layer.trained_bias_elements());
    }
    EDGEIST_RETURN_IF_ERROR(layers::RecurrentLayer::backward(shape, saved_input, grad_output, params.weights,
        ConstSpan<float>(cache.data(), cache.size()), steps, recurrent_scratch_, grad_input, gw, gb, true, input_gradient, which));
    EDGEIST_RETURN_IF_ERROR(apply_gradient_precision(gw, config_.training_data_type, config_.quantization.gradient_scale));
    return apply_gradient_precision(gb, config_.training_data_type, config_.quantization.gradient_scale);
#endif
}

} // namespace edgeist
