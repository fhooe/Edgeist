#pragma once

#include <cstdint>

#include "edgeist/runtime/layers/common.hpp"

namespace edgeist::layers {

class LinearLayer final {
public:
    // output = activation(weights * input + bias). The fused `activation` is applied to the
    // float result of every output element before it is stored in the output tensor's type:
    // in fp32 this gives the bits of a standalone activation layer behind the Linear layer,
    // in fp16 and int8 the value is not rounded to the tensor type in between.
    //
    // int8 (doc/quantisation.md): input and output elements stand for
    // (q - zero_point) * scale of their views. `scales` gives int8 weights one scale for the
    // layer or one per output row instead of the scale of the weight view. With int8 input,
    // weights and output an output element is
    //   quantize_int8(activation(acc_q * input scale * weight scale + bias), output scale, output zero point)
    // with acc_q the integer sum of (x_q - input zero point) * w_q of its row.
    [[nodiscard]] static auto forward(ConstTypedTensorView input, ConstTypedTensorView weights, ConstTypedTensorView bias,
        MutableTypedTensorView output, std::uint32_t input_size, std::uint32_t output_size,
        ActivationKind activation = ActivationKind::None, WeightScales scales = {}) noexcept -> Status;

    // Backward pass of the affine part. For a layer with a fused activation, `grad_output`
    // is the gradient at the value *before* the activation: the caller multiplies the
    // gradient at the layer output by the derivative first (activations::apply_derivative
    // with the stored layer output as reference; ModelRuntime does this).
    [[nodiscard]] static auto backward(ConstTypedTensorView input, ConstSpan<float> grad_output, ConstTypedTensorView weights,
        Span<float> grad_input, Span<float> grad_weights, Span<float> grad_bias,
        std::uint32_t input_size, std::uint32_t output_size, bool accumulate) noexcept -> Status;

    // The same with the gradients of weights and bias chosen separately (a block that is
    // frozen or not trained gets none: its span is not touched and may be empty) and with
    // the weight scales of a quantised layer. grad_input is always computed. int8 tensors
    // enter the gradients as real numbers: an input as (q - zero_point) * scale, a weight
    // as q * scale of its row.
    [[nodiscard]] static auto backward(ConstTypedTensorView input, ConstSpan<float> grad_output, ConstTypedTensorView weights,
        Span<float> grad_input, Span<float> grad_weights, Span<float> grad_bias,
        std::uint32_t input_size, std::uint32_t output_size, bool accumulate, ParameterGradients gradients, WeightScales scales = {}) noexcept
        -> Status;
};

} // namespace edgeist::layers
