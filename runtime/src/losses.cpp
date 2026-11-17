#include "edgeist/runtime/losses.hpp"

#include "edgeist/runtime/layers/cross_entropy_loss.hpp"

#include <cmath>

namespace edgeist {

auto parse_loss_kind(std::string_view name, LossKind& out) noexcept -> Status
{
    if (name == "cross-entropy" || name == "ce" || name == "cross_entropy") {
        out = LossKind::CrossEntropy;
        return Status::success();
    }
    if (name == "softmax-cross-entropy" || name == "softmax-ce" || name == "softmax_cross_entropy") {
        out = LossKind::SoftmaxCrossEntropy;
        return Status::success();
    }
    if (name == "mse" || name == "mean-squared-error") {
        out = LossKind::MeanSquaredError;
        return Status::success();
    }
    if (name == "sigmoid-bce" || name == "bce" || name == "sigmoid_bce") {
        out = LossKind::SigmoidBinaryCrossEntropy;
        return Status::success();
    }
    return make_status(ErrorCode::InvalidArgument, "unknown loss; use cross-entropy, softmax-cross-entropy, mse, or sigmoid-bce");
}

namespace losses {

    namespace {

        [[nodiscard]] auto check_spans(ConstSpan<float> prediction, ConstSpan<float> target) noexcept -> Status
        {
            if (prediction.data() == nullptr || target.data() == nullptr) {
                return make_status(ErrorCode::NullPointer, "loss span is null");
            }
            if (prediction.empty()) {
                return make_status(ErrorCode::InvalidArgument, "loss prediction is empty");
            }
            if (target.size() < prediction.size()) {
                return make_status(ErrorCode::BufferTooSmall, "loss target too small");
            }
            return Status::success();
        }

        // max_i z_i and log(sum_i exp(z_i - max)); the usual overflow-free log-sum-exp split.
        [[nodiscard]] auto log_sum_exp(ConstSpan<float> logits, float& max_logit, float& log_sum) noexcept -> Status
        {
            max_logit = logits[0];
            for (std::size_t i = 1; i < logits.size(); ++i) {
                if (logits[i] > max_logit) {
                    max_logit = logits[i];
                }
            }
            float sum = 0.0F;
            for (std::size_t i = 0; i < logits.size(); ++i) {
                sum += std::exp(logits[i] - max_logit);
            }
            if (!std::isfinite(sum) || sum <= 0.0F) {
                return make_status(ErrorCode::NumericError, "softmax cross entropy normalization failed");
            }
            log_sum = std::log(sum);
            return Status::success();
        }

        [[nodiscard]] auto stable_sigmoid(float z) noexcept -> float
        {
            if (z >= 0.0F) {
                return 1.0F / (1.0F + std::exp(-z));
            }
            const float e = std::exp(z);
            return e / (1.0F + e);
        }

    } // namespace

    auto value(LossKind kind, ConstSpan<float> prediction, ConstSpan<float> target, float& loss) noexcept -> Status
    {
        EDGEIST_RETURN_IF_ERROR(check_spans(prediction, target));
        const auto n = prediction.size();
        loss = 0.0F;
        switch (kind) {
        case LossKind::CrossEntropy:
            return layers::CrossEntropyLoss::loss(prediction, target, loss);
        case LossKind::SoftmaxCrossEntropy: {
            float max_logit = 0.0F;
            float log_sum = 0.0F;
            EDGEIST_RETURN_IF_ERROR(log_sum_exp(prediction, max_logit, log_sum));
            for (std::size_t i = 0; i < n; ++i) {
                loss -= target[i] * ((prediction[i] - max_logit) - log_sum);
            }
            break;
        }
        case LossKind::MeanSquaredError: {
            for (std::size_t i = 0; i < n; ++i) {
                const float diff = prediction[i] - target[i];
                loss += diff * diff;
            }
            loss /= static_cast<float>(n);
            break;
        }
        case LossKind::SigmoidBinaryCrossEntropy: {
            for (std::size_t i = 0; i < n; ++i) {
                const float z = prediction[i];
                loss += (z > 0.0F ? z : 0.0F) - z * target[i] + std::log1p(std::exp(-std::fabs(z)));
            }
            loss /= static_cast<float>(n);
            break;
        }
        default:
            return make_status(ErrorCode::InvalidArgument, "unknown loss kind");
        }
        if (!std::isfinite(loss)) {
            return make_status(ErrorCode::NumericError, "loss produced a non-finite value");
        }
        return Status::success();
    }

    auto gradient(LossKind kind, ConstSpan<float> prediction, ConstSpan<float> target, Span<float> grad) noexcept -> Status
    {
        EDGEIST_RETURN_IF_ERROR(check_spans(prediction, target));
        if (grad.data() == nullptr) {
            return make_status(ErrorCode::NullPointer, "loss gradient span is null");
        }
        if (grad.size() < prediction.size()) {
            return make_status(ErrorCode::BufferTooSmall, "loss gradient span too small");
        }
        const auto n = prediction.size();
        switch (kind) {
        case LossKind::CrossEntropy:
            return layers::CrossEntropyLoss::gradient(prediction, target, grad);
        case LossKind::SoftmaxCrossEntropy: {
            float max_logit = 0.0F;
            float log_sum = 0.0F;
            EDGEIST_RETURN_IF_ERROR(log_sum_exp(prediction, max_logit, log_sum));
            for (std::size_t i = 0; i < n; ++i) {
                grad[i] = std::exp((prediction[i] - max_logit) - log_sum) - target[i];
            }
            return Status::success();
        }
        case LossKind::MeanSquaredError: {
            const float scale = 2.0F / static_cast<float>(n);
            for (std::size_t i = 0; i < n; ++i) {
                grad[i] = scale * (prediction[i] - target[i]);
            }
            return Status::success();
        }
        case LossKind::SigmoidBinaryCrossEntropy: {
            const float scale = 1.0F / static_cast<float>(n);
            for (std::size_t i = 0; i < n; ++i) {
                grad[i] = scale * (stable_sigmoid(prediction[i]) - target[i]);
            }
            return Status::success();
        }
        }
        return make_status(ErrorCode::InvalidArgument, "unknown loss kind");
    }

} // namespace losses

} // namespace edgeist
