#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "edgeist/runtime/graph_plan.hpp"
#include "edgeist/runtime/layers/common.hpp"
#include "edgeist/runtime/memory.hpp"
#include "edgeist/runtime/model_format.hpp"
#include "edgeist/runtime/optimizers.hpp"
#include "edgeist/runtime/partition.hpp"
#include "edgeist/runtime/storage.hpp"
#include "edgeist/runtime/training_config.hpp"

namespace edgeist {

struct RuntimeStats {
    // Samples whose backward pass this runtime completed since init(). A statistic: nothing
    // is computed from it.
    std::uint32_t trained_samples { 0 };
    // Optimizer steps this runtime applied since init(): the calls of apply_updates() and
    // apply_clipped_updates() that returned success. Step number optimizer_steps + 1 is the
    // time step t of Adam's bias correction in the next call. The count belongs to the
    // optimizer state (momentum, Adam moments): it lives in RAM, starts at 0 with every
    // init(), and neither a checkpoint nor CheckpointManager::load_latest() changes it.
    std::uint32_t optimizer_steps { 0 };
    float last_loss { 0.0F };
    MemoryReport memory {};
    // --- Hardware acceleration (inference_accelerator.hpp), counted since init() --------------
    // Statistics: nothing is computed from them. A layer counts once per inference that
    // executes it. With AccelerationPolicy::SoftwareOnly, and for every training forward pass,
    // all three stay as they are.
    // Linear and Conv2d layers that the accelerator computed.
    std::uint32_t accelerated_layers { 0 };
    // Linear and Conv2d layers that ran in software although the policy asked for hardware
    // (PreferHardware): no accelerator, not available, layer not supported, or a failed call.
    std::uint32_t accelerator_fallbacks { 0 };
    // Calls of the accelerator that returned an error.
    std::uint32_t accelerator_errors { 0 };
};

struct ActivationTraceBuffer {
    // values stores decoded float32 layer outputs for diagnostics only. Runtime
    // activations remain in the selected typed scratch buffers.
    Span<float> values {};
    Span<std::uint32_t> offsets {};
    std::uint32_t layer_count { 0 };
    std::uint32_t used_values { 0 };
};

class ModelRuntime {
public:
    ModelRuntime() = default;

    [[nodiscard]] auto init(ModelView view, StorageBackend& trainable_storage, ScratchArena& arena,
        TrainingConfig config) -> Status;
    // Same, but the runtime owns only the layers [partition.first_layer, partition.last_layer).
    // Buffers are planned for that range. Use forward_partition/backward_partition afterwards;
    // inference() and train_sample() need the whole model.
    [[nodiscard]] auto init(ModelView view, StorageBackend& trainable_storage, ScratchArena& arena,
        TrainingConfig config, PartitionConfig partition) -> Status;

    [[nodiscard]] auto inference(ConstSpan<float> input, Span<float> output) noexcept -> Status;
    [[nodiscard]] auto inference_with_trace(ConstSpan<float> input, Span<float> output, ActivationTraceBuffer& trace) noexcept -> Status;
    // Inference on 8-bit values (pixels) without a float copy of the input. Needs int8 as
    // inference data type and a model that gives its input scale (inputScale != 0), else
    // InvalidArgument. Element i of the first activation buffer becomes
    //   clamp(input[i] + inputZeroPoint, -128, 127)
    // and everything behind that is inference(): the result is exactly that of inference()
    // on the float values input[i] * inputScale. The model's input scale is therefore the
    // real value of one input step, and a mean/std normalisation belongs into the first
    // layer (doc/quantisation.md). `input` holds the elements in the order of the model
    // input (channel major).
    [[nodiscard]] auto inference_u8(ConstSpan<std::uint8_t> input, Span<float> output) noexcept -> Status;
    [[nodiscard]] auto inference_u8_with_trace(ConstSpan<std::uint8_t> input, Span<float> output, ActivationTraceBuffer& trace) noexcept -> Status;

    // Profiling: `observer` is called with `context` and the index of the layer each time the
    // forward pass (inference or training) has computed a layer, before its output is traced or
    // saved; nullptr (the default) turns it off. For tools that time the layers
    // (examples/camera/classify.cpp --layers). It must not call into the runtime.
    using LayerObserver = void (*)(void* context, std::size_t layer) noexcept;
    auto set_layer_observer(LayerObserver observer, void* context) noexcept -> void
    {
        layer_observer_ = observer;
        layer_observer_context_ = context;
    }

    [[nodiscard]] auto begin_micro_batch() noexcept -> Status;
    [[nodiscard]] auto train_sample(ConstSpan<float> input, ConstSpan<float> expected_output, float* loss_out = nullptr) noexcept -> Status;
    // train_sample() on 8-bit values (pixels) without a float copy of the input: the
    // counterpart of inference_u8(), with the same contract. Needs int8 as training data
    // type and a model that gives its input scale, else InvalidArgument; the runtime must
    // own the whole model. Element i of the input tensor becomes
    //   clamp(input[i] + inputZeroPoint, -128, 127)
    // and everything behind that is train_sample(): losses, gradients and updates are
    // exactly those of train_sample() on the float values input[i] * inputScale. An 8-bit
    // camera frame is trained on as it is; the float copy that train_sample() needs would
    // be four times its size.
    [[nodiscard]] auto train_sample_u8(ConstSpan<std::uint8_t> input, ConstSpan<float> expected_output, float* loss_out = nullptr) noexcept -> Status;
    // One optimizer step with the gradients accumulated since begin_micro_batch(), divided by
    // `accumulated_samples` (the number of samples of this micro batch; it may differ from
    // batch to batch, for example for a shorter last batch of an epoch). Every successful
    // call is one step: Adam's time step is the number of the step since init(), whatever
    // the sizes of the micro batches were (RuntimeStats::optimizer_steps).
    [[nodiscard]] auto apply_updates(std::uint32_t accumulated_samples) noexcept -> Status;

    // --- Recurrent layers and gradient clipping (doc/recurrent_layers.md) ----------------
    // Sets the hidden and cell state of every recurrent layer this runtime owns to zero.
    // Always allowed after init, in every state mode and for every model; with
    // RecurrentStateMode::ResetPerCall, or without recurrent layers, it changes no result.
    // It does not touch a training forward that waits for its backward pass.
    [[nodiscard]] auto reset_state() noexcept -> Status;
    // Gradient clipping of a model that is spread over partitions (apply_updates() does
    // these two steps itself for a runtime that owns the whole model):
    // gradient_square_sum() continues `sum` with the squares of this runtime's averaged
    // gradients (accumulated gradient / accumulated_samples), element by element in the
    // order of the layers, in float32; call it for the partitions in the order of their
    // layers, starting with sum = 0. gradient_clip_factor() turns the sum over all
    // partitions into the factor min(1, clip_norm / (sqrt(sum) + 1e-6)), and
    // apply_clipped_updates() is apply_updates() with every averaged gradient multiplied by
    // the given factor (between 0 and 1) instead of one computed from this runtime's
    // gradients alone.
    [[nodiscard]] auto gradient_square_sum(std::uint32_t accumulated_samples, float& sum) const noexcept -> Status;
    [[nodiscard]] static auto gradient_clip_factor(float clip_norm, float square_sum) noexcept -> float;
    [[nodiscard]] auto apply_clipped_updates(std::uint32_t accumulated_samples, float clip_factor) noexcept -> Status;

    // --- Partitioned execution (see partition.hpp) -------------------------------
    // Runs the owned layers on `input` (partition_input_elements() values) and writes
    // partition_output_elements() values to `activation_out`. ForwardMode::Training
    // retains what the backward pass needs and must be followed by exactly one
    // backward_partition() or loss_backward_partition() call.
    [[nodiscard]] auto forward_partition(ConstSpan<float> input, Span<float> activation_out,
        ForwardMode mode = ForwardMode::Inference) noexcept -> Status;
    // Back-propagates `grad_in` (gradient at the partition output) through the owned
    // layers, accumulates parameter gradients and writes the gradient at the partition
    // input to `grad_out`. `grad_out` may be empty when the caller does not need it: the
    // pass then ends at the first trained layer of the model, because nothing in front of
    // that layer needs a gradient (see needs_output_gradient() below). A partition that
    // lies entirely in front of it has no backward pass and may be called with an empty
    // `grad_in` as well.
    //
    // Asking for `grad_out` runs the pass through all owned layers, which the runtime must
    // have been planned for (provides_input_gradient() below): always when a layer in front
    // of the partition is trained, when the first owned layer is the first trained layer,
    // and in FullTraining. Otherwise the layers in front of the first trained layer kept
    // nothing for a backward pass and the call fails with InvalidArgument; it also fails
    // with InvalidArgument when a recurrent layer in front of the first trained layer is in
    // the way (such a layer is frozen and keeps no BPTT cache). The pending forward is used
    // up in both cases; repeat it and call without `grad_out`.
    [[nodiscard]] auto backward_partition(ConstSpan<float> grad_in, Span<float> grad_out) noexcept -> Status;
    // For the partition that owns the model's last layer: evaluates the configured loss
    // on the output of the preceding training forward, then back-propagates as above.
    [[nodiscard]] auto loss_backward_partition(ConstSpan<float> expected_output, Span<float> grad_out,
        float* loss_out = nullptr) noexcept -> Status;

    // Where the backward pass of the model ends (training_plan.hpp): nothing in front of the
    // first trained layer needs a gradient. train_sample(), backward_partition() and
    // loss_backward_partition() stop there unless the caller asks for the gradient at the
    // partition input. Both answers are the same on every partition of a model.
    // True when a layer of this partition or in front of it is trained: the backward pass
    // of this partition has work to do and needs the gradient at the partition output.
    [[nodiscard]] auto needs_output_gradient() const noexcept -> bool { return first_trained_layer_ < range_.last; }
    // True when a layer in front of this partition is trained: the partition before it
    // needs the gradient at this partition's input.
    [[nodiscard]] auto input_gradient_is_needed() const noexcept -> bool { return first_trained_layer_ < range_.first; }
    // True when backward_partition() and loss_backward_partition() can return the gradient
    // at the input of this partition: the backward pass is planned through all owned layers
    // (training_plan.hpp). Always true where input_gradient_is_needed() is.
    [[nodiscard]] auto provides_input_gradient() const noexcept -> bool { return backward_.input_gradient; }

    [[nodiscard]] auto partition() const noexcept -> const PartitionRange& { return range_; }
    [[nodiscard]] auto partition_input_elements() const noexcept -> std::size_t { return range_.input_elements; }
    [[nodiscard]] auto partition_output_elements() const noexcept -> std::size_t { return range_.output_elements; }
    // State of the dropout mask generator. Partitions hand it along with the activations
    // so that a distributed run draws the same masks as a single device.
    [[nodiscard]] auto dropout_rng_state() const noexcept -> std::uint32_t { return rng_state_; }
    auto set_dropout_rng_state(std::uint32_t state) noexcept -> void { rng_state_ = state; }

    [[nodiscard]] auto stats() const noexcept -> const RuntimeStats& { return stats_; }
    [[nodiscard]] auto model_view() const noexcept -> const ModelView& { return view_; }
    [[nodiscard]] auto training_config() const noexcept -> const TrainingConfig& { return config_; }
    [[nodiscard]] auto memory_report() const noexcept -> const MemoryReport& { return stats_.memory; }

private:
    // The parameter blocks of a layer for reading: each one in the trainable storage, or,
    // when it is frozen, in place in the model image. The bias has its own encoding.
    struct ParameterConstViews {
        ConstTypedTensorView weights {};
        ConstTypedTensorView bias {};
        layers::WeightScales scales {}; // weight scales of the layer in the model image, if it has any
    };

    // The trainable parameter blocks of a layer for writing; a frozen block is an empty view.
    struct ParameterMutableViews {
        MutableTypedTensorView weights {};
        MutableTypedTensorView bias {};
        layers::WeightScales scales {};
    };

    [[nodiscard]] auto should_train_layer(std::size_t layer_index) const noexcept -> bool;

    // --- Tensors of the layer graph (graph_plan.hpp) ---------------------------------------
    // Tensor 0 is the model input, tensor i + 1 the output of layer i. These functions are
    // the one place that knows where a tensor of the owned range lives; forward_impl,
    // backward_impl and fused_activation_backward ask them instead of assuming that a layer
    // reads the layer before it.

    // int8 scale and zero point of a tensor: what the model gives for it (inputScale and
    // inputZeroPoint for tensor 0, the trailer of layer i for tensor i + 1), or
    // QuantizationConfig::activation_scale and 0 when the model gives no scale.
    [[nodiscard]] auto tensor_scale(std::size_t tensor) const noexcept -> float;
    [[nodiscard]] auto tensor_zero_point(std::size_t tensor) const noexcept -> std::int32_t;
    // `bytes` as tensor number `tensor` of `elements` values, with its scale and zero point.
    [[nodiscard]] auto tensor_view(ByteSpan bytes, NumericDataType type, std::size_t elements, std::size_t tensor) const noexcept -> MutableTypedTensorView;
    // True for a tensor with a reader behind the layer that follows its producer: it lives in
    // a hold slot instead of the ping-pong buffers, and so does its gradient.
    [[nodiscard]] auto tensor_is_held(std::size_t tensor) const noexcept -> bool;
    // Hold slot of a held tensor in activation_hold_, as a tensor of `elements` values.
    [[nodiscard]] auto held_tensor(std::size_t tensor, NumericDataType type, std::size_t elements) noexcept -> MutableTypedTensorView;
    // True for a held tensor whose gradient is summed in a slot of grad_hold_: the backward
    // pass that the runtime is planned for reads it (BackwardPlan::gradient_is_read).
    [[nodiscard]] auto gradient_is_held(std::size_t tensor) const noexcept -> bool;
    // Slot of the gradient of such a tensor in grad_hold_; empty for any other tensor.
    [[nodiscard]] auto held_gradient(std::size_t tensor, std::size_t elements) noexcept -> Span<float>;
    // Copy of a tensor that the last training forward kept in saved_activations_ (training
    // data type). The view is empty when the tensor is not saved: check elements.
    [[nodiscard]] auto saved_tensor(std::size_t tensor, std::size_t elements) const noexcept -> ConstTypedTensorView;
    // Training forward: keeps a copy of `tensor` if the backward pass needs one.
    [[nodiscard]] auto save_tensor(std::size_t tensor, ConstTypedTensorView value) noexcept -> Status;
    // `pixels`, when not empty, is the model input as 8-bit values (inference_u8, train_sample_u8); `input` is then not looked at.
    [[nodiscard]] auto forward_impl(ConstSpan<float> input, Span<float> output, bool training, ActivationTraceBuffer* trace,
        ConstSpan<std::uint8_t> pixels = {}) noexcept -> Status;
    // Writes the input of the owned range into its first tensor: float values in the tensor's type, or 8-bit values as int8.
    [[nodiscard]] auto encode_range_input(ConstSpan<float> input, ConstSpan<std::uint8_t> pixels, MutableTypedTensorView tensor) noexcept -> Status;
    [[nodiscard]] auto require_u8_inference() const noexcept -> Status;
    // What both 8-bit entry points need of the model and of the data type of their pass.
    [[nodiscard]] auto require_u8_input(NumericDataType execution_type, bool training) const noexcept -> Status;
    [[nodiscard]] auto require_training_ready() const noexcept -> Status;
    [[nodiscard]] auto loss_gradient_impl(ConstSpan<float> expected_output, float* loss_out) noexcept -> Status;
    [[nodiscard]] auto backward_impl(Span<float> grad_out) noexcept -> Status;
    // grad (gradient at the output of layer idx) *= derivative of the layer's fused activation, from its stored output.
    [[nodiscard]] auto fused_activation_backward(std::size_t idx, Span<float> grad) noexcept -> Status;
    // Adds `contribution`, the gradient that layer `reader` passes to its input `tensor`, to
    // the gradient of that tensor. The comment at its definition says where the sum is kept.
    [[nodiscard]] auto add_input_gradient(std::size_t tensor, std::size_t reader, ConstSpan<float> contribution, bool first_of_reader,
        Span<float> scratch, Span<float>& chain_grad) noexcept -> Status;
    // Passes the gradient at the result of Mul layer idx back to both of its inputs.
    [[nodiscard]] auto mul_backward(std::size_t idx, Span<float> output_grad, Span<float> scratch, Span<float>& chain_grad) noexcept -> Status;
    // Where a trainable block of `elements` values at `trainable_offset` (an offset in the
    // complete trainable image, as the layer header gives it) lies in the trainable storage.
    [[nodiscard]] auto storage_offset(std::uint32_t elements, std::uint32_t trainable_offset) const noexcept -> std::size_t;
    [[nodiscard]] auto layer_param_const_views(const LayerInfo& layer, ParameterConstViews& views) const noexcept -> Status;
    [[nodiscard]] auto layer_param_mutable_views(const LayerInfo& layer, ParameterMutableViews& views) noexcept -> Status;
    [[nodiscard]] auto require_layer_encoding(const LayerInfo& layer, NumericDataType execution_type) const noexcept -> Status;
    // UnsupportedLayer when the planned backward pass runs through a layer with a fused
    // activation that cannot be back-propagated (HardSwish).
    [[nodiscard]] auto require_trainable_fused_activations() const noexcept -> Status;
    // True for SigmoidBinaryCrossEntropy on a model that ends in a Sigmoid layer or a fused Sigmoid.
    [[nodiscard]] auto loss_is_fused_with_final_sigmoid() const noexcept -> bool;
    [[nodiscard]] auto typed_view_for_bytes(ByteSpan bytes, NumericDataType type, std::size_t elements, float scale) noexcept -> MutableTypedTensorView;
    [[nodiscard]] auto typed_view_for_bytes(ConstByteSpan bytes, NumericDataType type, std::size_t elements, float scale) const noexcept -> ConstTypedTensorView;
    [[nodiscard]] auto parameter_scale_for_weights() const noexcept -> float { return config_.quantization.weight_scale; }
    [[nodiscard]] auto parameter_scale_for_bias() const noexcept -> float { return config_.quantization.bias_scale; }
    [[nodiscard]] auto apply_typed_optimizer(MutableTypedTensorView params, ConstSpan<float> grads, OptimizerStateView state,
        float learning_scale) noexcept -> Status;
    // The same for a weight block with one scale per output channel: channel by channel, each with its scale.
    [[nodiscard]] auto apply_typed_optimizer(MutableTypedTensorView params, layers::WeightScales scales, ConstSpan<float> grads,
        OptimizerStateView state, float learning_scale) noexcept -> Status;
    // What init() requires of a layer that the training mode trains (doc/quantisation.md).
    [[nodiscard]] auto require_trainable_layer(const LayerInfo& layer) const noexcept -> Status;
    // --- Recurrent layers (recurrent_plan.hpp, layers/recurrent_layer.hpp) ---------------------
    // Allocates state, gate buffer and BPTT cache of the recurrent layers of the owned range
    // and records where the backward pass of the model ends. Called at the end of init().
    [[nodiscard]] auto init_recurrent_layers() noexcept -> Status;
    // Forward pass of recurrent layer `idx` from `input` to `output`; a training forward
    // also fills the layer's BPTT cache.
    [[nodiscard]] auto recurrent_forward(std::size_t idx, ConstTypedTensorView input, MutableTypedTensorView output,
        NumericDataType execution_type, bool training) noexcept -> Status;
    // Truncated back-propagation through recurrent layer `idx`: accumulates its parameter
    // gradients and writes the gradient at its input to grad_input (zeros when
    // input_gradient is false: nobody reads it then).
    [[nodiscard]] auto recurrent_backward(std::size_t idx, ConstTypedTensorView saved_input, ConstSpan<float> grad_output, Span<float> grad_input,
        bool input_gradient) noexcept -> Status;

    ModelView view_ {};
    StorageBackend* trainable_storage_ { nullptr };
    ScratchArena* arena_ { nullptr };
    TrainingConfig config_ {};
    RuntimeStats stats_ {};

    ByteSpan activation_a_ {};
    ByteSpan activation_b_ {};
    ByteSpan activation_hold_ {}; // hold slots of the tensors that are read behind the next layer
    ByteSpan saved_activations_ {};
    Span<float> grad_a_ {};
    Span<float> grad_b_ {};
    Span<float> grad_hold_ {}; // hold slots in which the gradients of these tensors are summed
    Span<float> gradients_ {};
    Span<float> opt_state_1_ {};
    Span<float> opt_state_2_ {};
    Span<std::uint32_t> argmax_ {};
    Span<std::uint8_t> dropout_masks_ {};
    Span<float> recurrent_state_ {}; // h (and c) of the recurrent layers of the owned range, one after the other
    Span<float> recurrent_scratch_ {}; // gate buffer shared by these layers
    Span<float> bptt_cache_ {}; // per-step values of the recurrent layers that are back-propagated through

    // Per tensor of the model (layer count + 1 entries); npos where it does not apply.
    std::vector<std::size_t> saved_offsets_; // byte offsets into saved_activations_
    std::vector<std::size_t> hold_offsets_; // element offsets of the hold slot in activation_hold_
    std::vector<std::size_t> gradient_hold_offsets_; // element offsets of the gradient slot in grad_hold_
    std::vector<std::size_t> last_readers_; // last layer of the owned range that reads the tensor
    std::size_t hold_element_bytes_ { 0 }; // bytes per element of activation_hold_
    // Per layer of the model.
    std::vector<std::size_t> gradient_offsets_; // float element offsets into gradients_
    std::vector<std::size_t> optimizer_offsets_; // float element offsets into optimizer state
    std::vector<std::size_t> argmax_offsets_; // uint32 element offsets into retained max-pool indices
    std::vector<std::size_t> dropout_offsets_; // byte offsets into retained dropout masks
    std::vector<std::size_t> recurrent_state_offsets_; // float element offsets into recurrent_state_
    std::vector<std::size_t> bptt_cache_offsets_; // float element offsets into bptt_cache_
    // First layer of the model that the training mode trains (layer count: none). The
    // backward pass ends there.
    std::size_t first_trained_layer_ { 0 };
    // The layers of the owned range that the backward pass is planned for: what init()
    // allocated for it (training_plan.hpp).
    BackwardPlan backward_ {};
    float gradient_clip_factor_ { 1.0F }; // factor of the optimizer step that is being applied
    std::uint32_t rng_state_ { 0 };
    PartitionRange range_ {};
    bool forward_pending_ { false }; // a training forward is waiting for its backward pass
    bool initialized_ { false };
    LayerObserver layer_observer_ { nullptr };
    void* layer_observer_context_ { nullptr };
};

} // namespace edgeist
