#pragma once

#include <cstdint>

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
// SigmoidBinaryCrossEntropy  expects logits: the model must not end in Softmax.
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
};

} // namespace edgeist
