#pragma once

#include "edgeist/runtime/layers/common.hpp"

namespace edgeist::layers {

// Element-wise sum of two tensors with the same element count (layer id 17).
class AddLayer final {
public:
    // output[i] = activation(first[i] + second[i]). Every element is decoded with the scale
    // of its own view, the sum is formed in float32, and the fused `activation` is applied
    // to that sum before it is stored in the output tensor's type (as in LinearLayer: in
    // fp32 the bits of a standalone activation layer behind the Add, in fp16 and int8
    // without rounding the sum to the tensor type in between).
    //
    // ShapeMismatch unless the three views have the same element count. The views may have
    // different data types. `first` and `second` may be the same tensor, and `output` may
    // be the same memory as an input of the same data type: an element is read before it
    // is written.
    [[nodiscard]] static auto forward(ConstTypedTensorView first, ConstTypedTensorView second, MutableTypedTensorView output,
        ActivationKind activation = ActivationKind::None) noexcept -> Status;

    // Gradient at one input. A sum passes the gradient at its result on unchanged, so both
    // inputs get `grad_output`; call this once per input. For a layer with a fused
    // activation, `grad_output` is the gradient at the value *before* the activation (the
    // caller applies the derivative first, as for LinearLayer).
    //
    // accumulate = false: grad_input[i] = grad_output[i]
    // accumulate = true:  grad_input[i] += grad_output[i]   (an input that already holds
    //                     the gradient of another consumer, or the same tensor read twice)
    //
    // grad_input may be the same span as grad_output.
    [[nodiscard]] static auto backward(ConstSpan<float> grad_output, Span<float> grad_input, bool accumulate) noexcept -> Status;
};

} // namespace edgeist::layers
