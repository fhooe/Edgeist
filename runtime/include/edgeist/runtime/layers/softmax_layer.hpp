#pragma once

#include "edgeist/runtime/layers/common.hpp"

namespace edgeist::layers {

class SoftmaxLayer final {
public:
    [[nodiscard]] static auto forward(ConstTypedTensorView input, MutableTypedTensorView output) noexcept -> Status;
    // Jacobian-vector product dx_i = y_i * (g_i - sum_j g_j * y_j) from the Softmax output y.
    [[nodiscard]] static auto backward(ConstSpan<float> softmax_output, ConstSpan<float> grad_output, Span<float> grad_input) noexcept -> Status;
    // Same product, with y recomputed from the saved layer input so no extra buffer is needed.
    // grad_output and grad_input must not alias.
    [[nodiscard]] static auto backward_from_input(ConstTypedTensorView saved_input, ConstSpan<float> grad_output, Span<float> grad_input) noexcept -> Status;
};


} // namespace edgeist::layers
