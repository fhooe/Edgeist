#pragma once

#include "edgeist/runtime/activations.hpp"

namespace edgeist::layers {

// Standalone element-wise activation layer (ReLU, ReLU6, Sigmoid, Tanh, HardSigmoid,
// HardSwish), parameterised by the function. The functions, their derivatives and the
// convention at the kinks are defined in activations.hpp.
class ActivationLayer final {
public:
    // output[i] = f(input[i]) in the execution type of the views (fp32, fp16 or int8).
    // Works in place when both views have the same data type.
    [[nodiscard]] static auto forward(ActivationKind kind, ConstTypedTensorView input, MutableTypedTensorView output) noexcept -> Status;

    // grad_input[i] = grad_output[i] * f'(x[i]) from the saved layer *input* x, which is
    // what ModelRuntime retains for every layer. Where the derivative is defined on the
    // output, f(x) is recomputed in float32, so the layer needs no buffer of its own.
    // grad_input may be the same span as grad_output.
    [[nodiscard]] static auto backward(ActivationKind kind, ConstTypedTensorView saved_input, ConstSpan<float> grad_output,
        Span<float> grad_input) noexcept -> Status;
};

} // namespace edgeist::layers
