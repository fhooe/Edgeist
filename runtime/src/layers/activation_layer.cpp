#include "edgeist/runtime/layers/activation_layer.hpp"

namespace edgeist::layers {

auto ActivationLayer::forward(ActivationKind kind, ConstTypedTensorView input, MutableTypedTensorView output) noexcept -> Status
{
    return activations::apply(kind, input, output);
}

auto ActivationLayer::backward(ActivationKind kind, ConstTypedTensorView saved_input, ConstSpan<float> grad_output,
    Span<float> grad_input) noexcept -> Status
{
    return activations::apply_derivative_from_input(kind, saved_input, grad_output, grad_input);
}

} // namespace edgeist::layers
