#pragma once

#include <cstdint>

#include "edgeist/runtime/inference_accelerator.hpp"
#include "edgeist/runtime/numeric.hpp"

namespace edgeist {

enum class RuntimeMode : std::uint8_t {
    InferenceOnly = 0,
    FullTraining,
    LastLayerTraining,
    FrozenLayerTraining,
};

enum class OptimizerKind : std::uint8_t {
    Sgd = 0,
    Momentum,
    Adam,
};

// Where the trainable image handed to ModelRuntime::init lives.
//
// Sram      Writable SRAM working copy (CheckpointManager::load_latest). Required for
//           training; counted in MemoryReport::trainable_sram_bytes.
// Flash     Read-only image used in place (factory image or CheckpointManager::map_latest).
//           Inference only: init rejects training modes with InvalidArgument.
// External  Writable memory outside the internal SRAM budget; training allowed.
enum class StorageKind : std::uint8_t {
    Sram = 0,
    Flash,
    External,
};

// Loss applied to the model output during training.
//
// CrossEntropy               expects probabilities: the model must end in Softmax.
// SoftmaxCrossEntropy        expects logits: the model must not end in Softmax.
// SigmoidBinaryCrossEntropy  expects logits, or the output of a final sigmoid: the model
//                            must not end in Softmax. When it ends in a Sigmoid layer or
//                            in a layer with a fused Sigmoid, the loss is evaluated on
//                            these probabilities and its gradient is taken at the input
//                            of the sigmoid, so the sigmoid is applied once either way.
// MeanSquaredError           accepts any output.
//
// ModelRuntime::init rejects a mismatch with InvalidArgument when a training
// mode is selected. See losses.hpp for formulas and reductions.
enum class LossKind : std::uint8_t {
    CrossEntropy = 0,
    SoftmaxCrossEntropy,
    MeanSquaredError,
    SigmoidBinaryCrossEntropy,
};

// What the hidden state (and the cell state) of LSTM and GRU layers is at the start of a call.
// A call is one forward pass of a runtime over its layers: inference(),
// inference_with_trace(), train_sample(), or forward_partition() in either mode. See
// doc/recurrent_layers.md.
//
// ResetPerCall     Every call starts from a zero state: a call is one complete sequence.
// KeepAcrossCalls  A call starts from the state the previous call of the same runtime left,
//                  whether that was an inference or a training call, until
//                  ModelRuntime::reset_state() sets it to zero. The state carries over,
//                  the gradient does not: a training call treats the state it starts from
//                  as a constant.
enum class RecurrentStateMode : std::uint8_t {
    ResetPerCall = 0,
    KeepAcrossCalls,
};

struct TrainingConfig {
    RuntimeMode mode { RuntimeMode::InferenceOnly };
    OptimizerKind optimizer { OptimizerKind::Sgd };
    LossKind loss { LossKind::CrossEntropy };
    StorageKind trainable_storage { StorageKind::Sram };
    NumericDataType inference_data_type { NumericDataType::Float32 };
    NumericDataType training_data_type { NumericDataType::Float32 };
    QuantizationConfig quantization {};
    float learning_rate { 0.001F };
    float momentum { 0.9F };
    float beta1 { 0.9F };
    float beta2 { 0.999F };
    float epsilon { 1.0e-8F };
    std::uint32_t micro_batch_size { 1 };
    std::uint32_t frozen_prefix_layers { 0 };
    std::uint32_t deterministic_seed { 0xC0FFEEU };
    bool deterministic_math { true };
    bool allow_init_allocation { true };
    // Softmax, CrossEntropy, and optimizer state stay float32 even when lower
    // precision is selected. This mirrors common embedded training practice:
    // quantize inference-heavy tensors while keeping numerically sensitive math stable.
    bool keep_loss_and_optimizer_fp32 { true };

    // --- Recurrent layers and gradient clipping (doc/recurrent_layers.md) ---------------
    // State of LSTM and GRU layers at the start of a call; see RecurrentStateMode.
    RecurrentStateMode recurrent_state_mode { RecurrentStateMode::ResetPerCall };
    // Truncated back-propagation through time. 0: recurrent layers cannot be trained and no
    // gradient passes through them; ModelRuntime::init rejects a training mode that would
    // train a recurrent layer or a layer in front of one. K > 0: the backward pass covers the
    // last K steps of a sequence (K >= time steps: all of them). Ignored by models without
    // recurrent layers.
    std::uint32_t bptt_window { 0 };
    // 0: off. Above 0: before the optimizer step, the gradient of a micro batch (the sum
    // over its samples divided by their number, all trained layers of the model together)
    // is multiplied by min(1, gradient_clip_norm / (norm + 1e-6)), norm being its L2 norm, so
    // that the norm does not exceed this value. Applies to every model.
    float gradient_clip_norm { 0.0F };

    // --- Hardware acceleration of inference (inference_accelerator.hpp) -------------------
    // What an inference does with its Linear and Conv2d layers; see AccelerationPolicy. With
    // the default, SoftwareOnly, the accelerator below is not asked and the results are the
    // bits of the software kernels. Training runs in software under every policy.
    AccelerationPolicy acceleration_policy { AccelerationPolicy::SoftwareOnly };
    // The accelerator of the policies PreferHardware and RequireHardware; nullptr: none. It is
    // not owned and must outlive the runtime. It changes nothing in the memory plan: an
    // accelerator brings its own working memory.
    InferenceAccelerator* inference_accelerator { nullptr };
};

} // namespace edgeist
