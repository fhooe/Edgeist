#pragma once

#include "edgeist/runtime/layers/common.hpp"

namespace edgeist::layers {

// ReLU as its own class for existing callers; a thin wrapper over
// ActivationLayer with ActivationKind::ReLU.
class ReLULayer final {
public:
    [[nodiscard]] static auto forward(ConstTypedTensorView input, MutableTypedTensorView output) noexcept -> Status;
    [[nodiscard]] static auto backward(ConstTypedTensorView saved_input, ConstSpan<float> grad_output, Span<float> grad_input) noexcept -> Status;
};

} // namespace edgeist::layers
