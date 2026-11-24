#include "edgeist/runtime/layers/relu_layer.hpp"

#include "edgeist/runtime/layers/activation_layer.hpp"

namespace edgeist::layers {

auto ReLULayer::forward(ConstTypedTensorView input, MutableTypedTensorView output) noexcept -> Status
{
    return ActivationLayer::forward(ActivationKind::ReLU, input, output);
}

auto ReLULayer::backward(ConstTypedTensorView saved_input, ConstSpan<float> grad_output, Span<float> grad_input) noexcept -> Status
{
    return ActivationLayer::backward(ActivationKind::ReLU, saved_input, grad_output, grad_input);
}

} // namespace edgeist::layers
