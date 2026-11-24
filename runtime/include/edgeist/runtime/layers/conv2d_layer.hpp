#pragma once

#include <cstdint>

#include "edgeist/runtime/layers/common.hpp"

namespace edgeist::layers {

// The loop nest a convolution runs through. Depthwise and pointwise convolution are not
// layer types of their own: they are parameter combinations of Conv2d, and the path is
// chosen from Conv2DParams alone (see doc/convolution.md). The paths differ in speed only;
// all three compute bit-identical results.
enum class Conv2DPath : std::uint8_t {
    // Any groups, kernel, padding, stride and dilation.
    Generic = 0,
    // One input channel per group (groups == channels_in), with any channel multiplier
    // (channels_out / groups), kernel, padding, stride and dilation.
    Depthwise = 1,
    // 1x1 kernel without padding whose output positions all lie inside the input,
    // (output - 1) * stride < input in both directions; any groups and stride. Takes
    // precedence over Depthwise.
    Pointwise = 2,
};

class Conv2DLayer final {
public:
    // params.activation is the fused activation: applied to the float result of every
    // output element before it is stored in the output tensor's type (see LinearLayer).
    //
    // input, weights and output of one type (fp32, fp16 or int8) run a loop written for that
    // type; int8 accumulates in int32 and converts once per output element. The bias may
    // have any type. Other combinations of types are computed in float from the decoded
    // values. The tensors must not overlap.
    //
    // int8 (doc/quantisation.md): input and output elements stand for
    // (q - zero_point) * scale of their views; a padded position is the real number 0.
    // `scales` gives int8 weights one scale for the layer or one per output channel instead
    // of the scale of the weight view. An output element is
    //   quantize_int8(activation(acc_q * input scale * weight scale + bias), output scale, output zero point)
    // with acc_q the integer sum of (x_q - input zero point) * w_q over its taps. The sum is
    // kept in int32, or in int64 when a layer has so many taps per output element that
    // int32 could overflow (more than 65793, or 131071 with the input zero point 0).
    [[nodiscard]] static auto forward(ConstTypedTensorView input, ConstTypedTensorView weights, ConstTypedTensorView bias,
        MutableTypedTensorView output, const Conv2DParams& params, WeightScales scales = {}) noexcept -> Status;

    // Backward pass of the convolution itself; params.activation is not looked at. For a
    // layer with a fused activation, `grad_output` is the gradient at the value *before*
    // the activation (the caller applies the derivative first, as for LinearLayer).
    //
    // grad_input is overwritten. grad_weights and grad_bias are added to with `accumulate`
    // and overwritten without; with compute_parameter_gradients == false they are not
    // touched and may be empty. The spans must not overlap each other or the tensors.
    [[nodiscard]] static auto backward(ConstTypedTensorView input, ConstSpan<float> grad_output, ConstTypedTensorView weights,
        Span<float> grad_input, Span<float> grad_weights, Span<float> grad_bias,
        const Conv2DParams& params, bool accumulate, bool compute_parameter_gradients = true) noexcept -> Status;

    // The same with the gradients of weights and bias chosen separately (a block that is
    // frozen or not trained gets none: its span is not touched and may be empty) and with
    // the weight scales of a quantised layer. int8 tensors enter the gradients as real
    // numbers: an input as (q - zero_point) * scale, a weight as q * scale of its channel.
    [[nodiscard]] static auto backward(ConstTypedTensorView input, ConstSpan<float> grad_output, ConstTypedTensorView weights,
        Span<float> grad_input, Span<float> grad_weights, Span<float> grad_bias,
        const Conv2DParams& params, bool accumulate, ParameterGradients gradients, WeightScales scales = {}) noexcept -> Status;

    // The path forward() and backward() take for these parameters. Parameters that the
    // layer rejects give Generic.
    [[nodiscard]] static auto path(const Conv2DParams& params) noexcept -> Conv2DPath;
};

} // namespace edgeist::layers
