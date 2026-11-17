#pragma once

#include <string_view>

#include "edgeist/runtime/span.hpp"
#include "edgeist/runtime/status.hpp"
#include "edgeist/runtime/training_config.hpp"

namespace edgeist {

[[nodiscard]] constexpr auto loss_kind_name(LossKind kind) noexcept -> std::string_view
{
    switch (kind) {
    case LossKind::CrossEntropy:
        return "cross-entropy";
    case LossKind::SoftmaxCrossEntropy:
        return "softmax-cross-entropy";
    case LossKind::MeanSquaredError:
        return "mse";
    case LossKind::SigmoidBinaryCrossEntropy:
        return "sigmoid-bce";
    }
    return "unknown";
}

// True when the loss consumes raw logits, i.e. the model must not end in Softmax.
[[nodiscard]] constexpr auto loss_expects_logits(LossKind kind) noexcept -> bool
{
    return kind == LossKind::SoftmaxCrossEntropy || kind == LossKind::SigmoidBinaryCrossEntropy;
}

// True when the loss consumes probabilities, i.e. the model must end in Softmax.
[[nodiscard]] constexpr auto loss_expects_probabilities(LossKind kind) noexcept -> bool
{
    return kind == LossKind::CrossEntropy;
}

[[nodiscard]] auto parse_loss_kind(std::string_view name, LossKind& out) noexcept -> Status;

namespace losses {

    // Loss of one sample. `prediction` is the model output, `target` the expected
    // output; `target` must be at least as long as `prediction`.
    //
    // Reductions (same as the pre-v2 loss_function.h):
    //   CrossEntropy               -sum_i t_i * log(clamp(p_i, 1e-7, 1))
    //   SoftmaxCrossEntropy        -sum_i t_i * log_softmax(z)_i              (log-sum-exp, max logit subtracted)
    //   MeanSquaredError           (1/n) * sum_i (y_i - t_i)^2
    //   SigmoidBinaryCrossEntropy  (1/n) * sum_i max(z_i, 0) - z_i * t_i + log1p(exp(-|z_i|))
    //
    // Averaging over a micro-batch is done by ModelRuntime::apply_updates.
    [[nodiscard]] auto value(LossKind kind, ConstSpan<float> prediction, ConstSpan<float> target, float& loss) noexcept -> Status;

    // Gradient of `value` for one sample, written to `grad` (same length as `prediction`).
    //
    //   SoftmaxCrossEntropy        softmax(z) - t              w.r.t. the logits
    //   MeanSquaredError           2 * (y - t) / n             w.r.t. the prediction
    //   SigmoidBinaryCrossEntropy  (sigmoid(z) - t) / n        w.r.t. the logits
    //   CrossEntropy               p - t                       w.r.t. the logits of the final Softmax
    //
    // CrossEntropy is fused with the Softmax layer that produced `prediction`: the
    // result is already the gradient at the Softmax *input*, so that layer must pass
    // it through unchanged. Every other loss returns the gradient at the model output.
    [[nodiscard]] auto gradient(LossKind kind, ConstSpan<float> prediction, ConstSpan<float> target, Span<float> grad) noexcept -> Status;

} // namespace losses

} // namespace edgeist
