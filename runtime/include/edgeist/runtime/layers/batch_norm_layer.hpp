#pragma once

#include "edgeist/runtime/layers/common.hpp"

namespace edgeist::layers {

class BatchNormLayer final {
public:
    [[nodiscard]] static auto forward(ConstTypedTensorView input, ConstTypedTensorView gamma, ConstTypedTensorView beta,
        ConstTypedTensorView mean, ConstTypedTensorView variance, MutableTypedTensorView output, float epsilon) noexcept -> Status;

    [[nodiscard]] static auto backward_affine(ConstTypedTensorView input, ConstSpan<float> grad_output, ConstTypedTensorView gamma,
        ConstTypedTensorView mean, ConstTypedTensorView variance, Span<float> grad_input, Span<float> grad_gamma,
        Span<float> grad_beta, float epsilon, bool accumulate, bool compute_parameter_gradients = true) noexcept -> Status;

    // The same with the gradients of gamma (`gradients.weights`) and beta (`gradients.bias`)
    // chosen separately: gamma lies in the weight block of the layer and beta in its bias
    // block, and a block that is frozen or not trained gets no gradient. The span of a
    // gradient that is not computed is not touched and may be empty.
    [[nodiscard]] static auto backward_affine(ConstTypedTensorView input, ConstSpan<float> grad_output, ConstTypedTensorView gamma,
        ConstTypedTensorView mean, ConstTypedTensorView variance, Span<float> grad_input, Span<float> grad_gamma,
        Span<float> grad_beta, float epsilon, bool accumulate, ParameterGradients gradients) noexcept -> Status;
};

} // namespace edgeist::layers
