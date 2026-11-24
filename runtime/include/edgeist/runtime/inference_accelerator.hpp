#pragma once

// Hardware acceleration of inference (doc/hardware_acceleration.md).
//
// The forward pass of an inference can hand its Linear and Conv2d layers to an accelerator, a
// neural processing unit of the chip for example. The runtime knows the interface below and
// nothing about any hardware: an implementation lives with the drivers of its chip
// (platform/<family>), and the application passes it in TrainingConfig::inference_accelerator.
//
// Off by default. The kernels of the runtime compute the same bits on the PC and on every
// board (their own elementary functions, one order of summation). An accelerator rounds
// in its own way, so its results are close to those bits and not equal to them. Whoever compares
// a board with the PC bit for bit (examples/train_compare, the single-process check of a
// cluster) runs with AccelerationPolicy::SoftwareOnly, or compares with a tolerance.
//
// Only inference is offered: inference(), inference_u8(), their traced variants and
// forward_partition() in ForwardMode::Inference. A training forward pass, the backward pass and
// the optimizer always run in software, whatever the policy says: the backward pass reads what
// the forward pass stored, and both have to come from the same arithmetic.

#include <cstdint>

#include "edgeist/runtime/activations.hpp"
#include "edgeist/runtime/layers/common.hpp"
#include "edgeist/runtime/layers/conv2d_layer.hpp"
#include "edgeist/runtime/layers/linear_layer.hpp"
#include "edgeist/runtime/numeric.hpp"
#include "edgeist/runtime/status.hpp"

namespace edgeist {

// What ModelRuntime does with the Linear and Conv2d layers of an inference.
//
// SoftwareOnly     The kernels of the runtime, always. The accelerator is not asked, even when
//                  one is given. The default: results are the same bits everywhere.
// PreferHardware   A layer that the accelerator takes runs there; every other one runs in
//                  software: when no accelerator is given, when it is not available, when it
//                  does not support the layer, and when it fails while computing it. The model
//                  always runs.
// RequireHardware  A Linear or Conv2d layer that does not run in the accelerator is an error:
//                  ModelRuntime::init fails with NotInitialized without an available
//                  accelerator, and an inference fails with UnsupportedLayer at the first such
//                  layer that the accelerator does not support, or with the status of the
//                  accelerator when it fails. For measurements, and for an application that
//                  must notice when a layer leaves the hardware.
//
// The policy speaks about Linear and Conv2d layers. All other layers (activations, pooling, Add,
// Mul, Softmax, recurrent layers, ...) run in software under every policy.
enum class AccelerationPolicy : std::uint8_t {
    SoftwareOnly = 0,
    PreferHardware,
    RequireHardware,
};

// One Linear layer of a forward pass: the arguments of layers::LinearLayer::forward(), which
// defines what the layer computes (doc/quantisation.md, section 1.4 for int8).
struct LinearOperation {
    ConstTypedTensorView input {}; // at least input_size elements, with scale and zero point of its tensor
    ConstTypedTensorView weights {}; // output_size rows of input_size values
    ConstTypedTensorView bias {}; // output_size values, in its own type (float32, or the type of the weights)
    MutableTypedTensorView output {}; // room for output_size elements, with scale and zero point of its tensor
    std::uint32_t input_size { 0 };
    std::uint32_t output_size { 0 };
    ActivationKind activation { ActivationKind::None }; // fused activation
    // Weight scales of an int8 layer: none (the scale of `weights`), one for the layer, or one per
    // output row. WeightScales::of_channel(row, weights.scale) is the scale of a row in every case.
    layers::WeightScales scales {};
};

// One Conv2d layer of a forward pass: the arguments of layers::Conv2DLayer::forward(). Tensors
// are stored channel major (channel, row, column), weights as
// (output channel, input channel of the group, kernel row, kernel column).
struct Conv2dOperation {
    ConstTypedTensorView input {};
    ConstTypedTensorView weights {};
    ConstTypedTensorView bias {}; // channels_out values, in its own type
    MutableTypedTensorView output {};
    layers::Conv2DParams params {}; // shape, padding, stride, dilation, groups and the fused activation
    layers::WeightScales scales {}; // none, one for the layer, or one per output channel
};

// The kernels of the runtime on an operation: what an accelerator has to come close to, and
// what the runtime computes when the accelerator does not take the layer.
[[nodiscard]] inline auto compute_in_software(const LinearOperation& operation) noexcept -> Status
{
    return layers::LinearLayer::forward(operation.input, operation.weights, operation.bias, operation.output, operation.input_size,
        operation.output_size, operation.activation, operation.scales);
}

[[nodiscard]] inline auto compute_in_software(const Conv2dOperation& operation) noexcept -> Status
{
    return layers::Conv2DLayer::forward(operation.input, operation.weights, operation.bias, operation.output, operation.params, operation.scales);
}

// An accelerator for the Linear and Conv2d layers of an inference.
//
// For every such layer the runtime asks supports_*() and, if the answer is yes, calls the
// function of the same operation. That function either writes all output elements and returns
// success, or returns an error; after an error the runtime treats the output tensor as undefined
// (PreferHardware computes it again in software). The input, weight and bias tensors are never
// written. A call returns when the layer is computed: the runtime calls from the thread of the
// forward pass, one layer at a time, and one accelerator can serve several runtimes as long as
// their forward passes do not run at the same time.
//
// supports_*() must be cheap and must not change anything that a later call depends on: the
// runtime asks once per layer and inference.
//
// The object must outlive every ModelRuntime that was initialised with it.
class InferenceAccelerator {
public:
    InferenceAccelerator() = default;
    InferenceAccelerator(const InferenceAccelerator&) = delete;
    auto operator=(const InferenceAccelerator&) -> InferenceAccelerator& = delete;
    virtual ~InferenceAccelerator() = default;

    // True when the hardware is initialised and can take layers.
    [[nodiscard]] virtual auto is_available() const noexcept -> bool = 0;

    [[nodiscard]] virtual auto supports_linear(const LinearOperation& operation) const noexcept -> bool = 0;
    [[nodiscard]] virtual auto linear(const LinearOperation& operation) noexcept -> Status = 0;

    [[nodiscard]] virtual auto supports_conv2d(const Conv2dOperation& operation) const noexcept -> bool = 0;
    [[nodiscard]] virtual auto conv2d(const Conv2dOperation& operation) noexcept -> Status = 0;
};

} // namespace edgeist
