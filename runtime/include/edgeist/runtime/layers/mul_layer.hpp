#pragma once

#include "edgeist/runtime/layers/common.hpp"

namespace edgeist::layers {

// Element-wise product of two tensors (layer id 18), as in the squeeze-and-excitation block
// of MobileNetV3: the first input is a channel-major tensor of `channels` x S elements
// (S = elements / channels), the second input either has the same element count or holds
// one value per channel, which then scales every element of its channel.
class MulLayer final {
public:
    // output[i] = activation(first[i] * second[j]) with j = i for a second input of the
    // output's element count and j = i / S for one value per channel. Every element is
    // decoded with the scale of its own view, the product is formed in float32 and the
    // fused `activation` is applied to it before it is stored in the output tensor's type
    // (as in AddLayer).
    //
    // ShapeMismatch unless `first` and `output` have the same element count, `channels`
    // divides it, and `second` has that element count or `channels` elements. The views may
    // have different data types. `first` and `second` may be the same tensor, and `output`
    // may be the same memory as `first` (same data type): an element is read before it is
    // written. `output` must not overlap a per-channel `second`.
    [[nodiscard]] static auto forward(ConstTypedTensorView first, ConstTypedTensorView second, MutableTypedTensorView output, std::size_t channels,
        ActivationKind activation = ActivationKind::None) noexcept -> Status;

    // Gradient at the first input: grad_first[i] = grad_output[i] * second[j] (j as in
    // forward). `second` is the second input of the forward pass. For a layer with a fused
    // activation, `grad_output` is the gradient at the value before the activation (the
    // caller applies the derivative first). grad_first may be the same span as grad_output.
    [[nodiscard]] static auto backward_first(ConstSpan<float> grad_output, ConstTypedTensorView second, std::size_t channels, Span<float> grad_first) noexcept
        -> Status;

    // Gradient at the second input. Same element count: grad_second[i] = grad_output[i] *
    // first[i]. One value per channel: grad_second[c] is the sum over the S elements of
    // channel c of grad_output[i] * first[i], summed in element order. `first` is the first
    // input of the forward pass. grad_second has exactly the element count of the second
    // input (ShapeMismatch otherwise), which tells the two cases apart; it may start at
    // grad_output (an element of grad_output is read before its place is written).
    [[nodiscard]] static auto backward_second(ConstSpan<float> grad_output, ConstTypedTensorView first, std::size_t channels, Span<float> grad_second) noexcept
        -> Status;

    // Gradient at the input of a layer that multiplies a tensor with itself (both inputs are
    // the same tensor x, so the second has the element count of the first):
    // grad_x[i] = 2 * grad_output[i] * x[i], the sum of the two shares. grad_x may be the
    // same span as grad_output.
    [[nodiscard]] static auto backward_square(ConstSpan<float> grad_output, ConstTypedTensorView x, Span<float> grad_x) noexcept -> Status;
};

} // namespace edgeist::layers
