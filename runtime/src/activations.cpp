#include "edgeist/runtime/activations.hpp"

#include "edgeist/runtime/math.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace edgeist::activations {

namespace {

    // --- Scalar definitions (the only place where the functions are written down) -----

    [[nodiscard]] inline auto relu_value(float x) noexcept -> float
    {
        return x > 0.0F ? x : 0.0F;
    }

    [[nodiscard]] inline auto relu6_value(float x) noexcept -> float
    {
        return x > 0.0F ? (x < 6.0F ? x : 6.0F) : 0.0F;
    }

    // exp() is only ever called with a non-positive argument, so it cannot overflow.
    [[nodiscard]] inline auto sigmoid_value(float x) noexcept -> float
    {
        if (x >= 0.0F) {
            return 1.0F / (1.0F + math::exp(-x));
        }
        const float e = math::exp(x);
        return e / (1.0F + e);
    }

    [[nodiscard]] inline auto tanh_value(float x) noexcept -> float
    {
        return math::tanh(x);
    }

    [[nodiscard]] inline auto hard_sigmoid_value(float x) noexcept -> float
    {
        return relu6_value(x + 3.0F) / 6.0F;
    }

    [[nodiscard]] inline auto hard_swish_value(float x) noexcept -> float
    {
        return x * relu6_value(x + 3.0F) / 6.0F;
    }

    [[nodiscard]] inline auto relu_slope(float y) noexcept -> float
    {
        return y > 0.0F ? 1.0F : 0.0F;
    }

    [[nodiscard]] inline auto relu6_slope(float y) noexcept -> float
    {
        return (y > 0.0F && y < 6.0F) ? 1.0F : 0.0F;
    }

    [[nodiscard]] inline auto sigmoid_slope(float y) noexcept -> float
    {
        return y * (1.0F - y);
    }

    [[nodiscard]] inline auto tanh_slope(float y) noexcept -> float
    {
        return 1.0F - y * y;
    }

    [[nodiscard]] inline auto hard_sigmoid_slope(float y) noexcept -> float
    {
        return (y > 0.0F && y < 1.0F) ? (1.0F / 6.0F) : 0.0F;
    }

    [[nodiscard]] inline auto hard_swish_slope(float x) noexcept -> float
    {
        if (x < -3.0F) {
            return 0.0F;
        }
        if (x <= 3.0F) {
            return x / 3.0F + 0.5F;
        }
        return 1.0F;
    }

    // --- Element loops -------------------------------------------------------------------
    //
    // `in`/`out` and `reference`/`grad_output`/`grad_input` may be the same memory: every
    // element is read before it is written. The callers pass a lambda per function, so each
    // function gets its own loop with a direct call.

    template <typename Function>
    inline auto map_values(const float* in, float* out, std::size_t count, Function function) noexcept -> void
    {
        for (std::size_t i = 0; i < count; ++i) {
            out[i] = function(in[i]);
        }
    }

    template <typename Slope>
    inline auto map_gradients(const float* reference, const float* grad_output, float* grad_input, std::size_t count, Slope slope) noexcept -> void
    {
        for (std::size_t i = 0; i < count; ++i) {
            const float d = slope(reference[i]);
            const float g = grad_output[i];
            // A zero slope blocks the gradient completely: +0 even for a negative, infinite or NaN g.
            grad_input[i] = d == 0.0F ? 0.0F : g * d;
        }
    }

    [[nodiscard]] constexpr auto is_known(ActivationKind kind) noexcept -> bool
    {
        ActivationKind ignored = ActivationKind::None;
        return known_activation_kind(static_cast<std::uint8_t>(kind), ignored);
    }

    // Unchecked dispatch; the caller has validated the kind and the pointers.
    auto values_unchecked(ActivationKind kind, const float* in, float* out, std::size_t count) noexcept -> void
    {
        switch (kind) {
        case ActivationKind::None:
            if (in != out && count != 0U) {
                std::memmove(out, in, count * sizeof(float));
            }
            return;
        case ActivationKind::ReLU:
            map_values(in, out, count, [](float x) noexcept { return relu_value(x); });
            return;
        case ActivationKind::ReLU6:
            map_values(in, out, count, [](float x) noexcept { return relu6_value(x); });
            return;
        case ActivationKind::Sigmoid:
            map_values(in, out, count, [](float x) noexcept { return sigmoid_value(x); });
            return;
        case ActivationKind::Tanh:
            map_values(in, out, count, [](float x) noexcept { return tanh_value(x); });
            return;
        case ActivationKind::HardSigmoid:
            map_values(in, out, count, [](float x) noexcept { return hard_sigmoid_value(x); });
            return;
        case ActivationKind::HardSwish:
            map_values(in, out, count, [](float x) noexcept { return hard_swish_value(x); });
            return;
        }
    }

    auto gradients_unchecked(ActivationKind kind, const float* reference, const float* grad_output, float* grad_input,
        std::size_t count) noexcept -> void
    {
        switch (kind) {
        case ActivationKind::None:
            if (grad_output != grad_input && count != 0U) {
                std::memmove(grad_input, grad_output, count * sizeof(float));
            }
            return;
        case ActivationKind::ReLU:
            map_gradients(reference, grad_output, grad_input, count, [](float r) noexcept { return relu_slope(r); });
            return;
        case ActivationKind::ReLU6:
            map_gradients(reference, grad_output, grad_input, count, [](float r) noexcept { return relu6_slope(r); });
            return;
        case ActivationKind::Sigmoid:
            map_gradients(reference, grad_output, grad_input, count, [](float r) noexcept { return sigmoid_slope(r); });
            return;
        case ActivationKind::Tanh:
            map_gradients(reference, grad_output, grad_input, count, [](float r) noexcept { return tanh_slope(r); });
            return;
        case ActivationKind::HardSigmoid:
            map_gradients(reference, grad_output, grad_input, count, [](float r) noexcept { return hard_sigmoid_slope(r); });
            return;
        case ActivationKind::HardSwish:
            map_gradients(reference, grad_output, grad_input, count, [](float r) noexcept { return hard_swish_slope(r); });
            return;
        }
    }

    // --- Argument checks -------------------------------------------------------------------

    [[nodiscard]] auto check_value_spans(ConstSpan<float> input, Span<float> output) noexcept -> Status
    {
        if (input.empty()) {
            return Status::success();
        }
        if (input.data() == nullptr || output.data() == nullptr) {
            return make_status(ErrorCode::NullPointer, "activation span is null");
        }
        if (output.size() < input.size()) {
            return make_status(ErrorCode::BufferTooSmall, "activation output span too small");
        }
        return Status::success();
    }

    [[nodiscard]] auto check_gradient_spans(std::size_t count, ConstSpan<float> grad_output, Span<float> grad_input) noexcept -> Status
    {
        if (count == 0U) {
            return Status::success();
        }
        if (grad_output.data() == nullptr || grad_input.data() == nullptr) {
            return make_status(ErrorCode::NullPointer, "activation gradient span is null");
        }
        if (grad_output.size() < count) {
            return make_status(ErrorCode::BufferTooSmall, "activation grad_output span too small");
        }
        if (grad_input.size() < count) {
            return make_status(ErrorCode::BufferTooSmall, "activation grad_input span too small");
        }
        return Status::success();
    }

    [[nodiscard]] auto values_checked(ActivationKind kind, ConstSpan<float> input, Span<float> output) noexcept -> Status
    {
        EDGEIST_RETURN_IF_ERROR(check_value_spans(input, output));
        values_unchecked(kind, input.data(), output.data(), input.size());
        return Status::success();
    }

    [[nodiscard]] auto gradients_checked(ActivationKind kind, ConstSpan<float> reference, ConstSpan<float> grad_output,
        Span<float> grad_input) noexcept -> Status
    {
        if (reference.data() == nullptr && !reference.empty()) {
            return make_status(ErrorCode::NullPointer, "activation reference span is null");
        }
        EDGEIST_RETURN_IF_ERROR(check_gradient_spans(reference.size(), grad_output, grad_input));
        gradients_unchecked(kind, reference.data(), grad_output.data(), grad_input.data(), reference.size());
        return Status::success();
    }

    // --- Typed tensors ---------------------------------------------------------------------
    //
    // Typed tensors are processed in chunks through a float32 buffer on the stack, so the
    // float kernels above are the only implementation of the functions. The element
    // codecs are those of read_typed_value/write_typed_value without the per-element checks;
    // the views are validated once before the loops.

    constexpr std::size_t kChunkElements = 32;

    auto decode_chunk(ConstTypedTensorView tensor, std::size_t offset, std::size_t count, float* out) noexcept -> void
    {
        switch (tensor.type) {
        case NumericDataType::Float32:
            std::memcpy(out, tensor.bytes.data() + offset * sizeof(float), count * sizeof(float));
            return;
        case NumericDataType::Float16:
            for (std::size_t i = 0; i < count; ++i) {
                std::uint16_t bits = 0;
                std::memcpy(&bits, tensor.bytes.data() + (offset + i) * sizeof(bits), sizeof(bits));
                out[i] = float16_bits_to_float32(bits);
            }
            return;
        case NumericDataType::Int8: {
            const auto* data = reinterpret_cast<const std::int8_t*>(tensor.bytes.data()) + offset;
            for (std::size_t i = 0; i < count; ++i) {
                out[i] = dequantize_int8(data[i], tensor.scale, tensor.zero_point);
            }
            return;
        }
        }
    }

    auto encode_chunk(const float* in, MutableTypedTensorView tensor, std::size_t offset, std::size_t count) noexcept -> void
    {
        switch (tensor.type) {
        case NumericDataType::Float32:
            std::memcpy(tensor.bytes.data() + offset * sizeof(float), in, count * sizeof(float));
            return;
        case NumericDataType::Float16:
            for (std::size_t i = 0; i < count; ++i) {
                const std::uint16_t bits = float32_to_float16_bits(in[i]);
                std::memcpy(tensor.bytes.data() + (offset + i) * sizeof(bits), &bits, sizeof(bits));
            }
            return;
        case NumericDataType::Int8: {
            auto* data = reinterpret_cast<std::int8_t*>(tensor.bytes.data()) + offset;
            for (std::size_t i = 0; i < count; ++i) {
                data[i] = quantize_int8(in[i], tensor.scale, tensor.zero_point);
            }
            return;
        }
        }
    }

    // ReLU and ReLU6 on int8 values that share scale and zero point never leave the integer
    // grid: clamp(q, zero_point, quantize(6)) equals quantize(f(dequantize(q))). `lower` is the
    // zero point (the real number 0), `upper` the stored value of 6 or the end of the range.
    // Input and output with different scales or zero points take the float path below.
    auto clamp_int8(ConstTypedTensorView input, MutableTypedTensorView output, std::int8_t lower, std::int8_t upper) noexcept -> void
    {
        const auto* in = reinterpret_cast<const std::int8_t*>(input.bytes.data());
        auto* out = reinterpret_cast<std::int8_t*>(output.bytes.data());
        for (std::size_t i = 0; i < input.elements; ++i) {
            const std::int8_t q = in[i];
            out[i] = q > lower ? (q < upper ? q : upper) : lower;
        }
    }

    [[nodiscard]] auto typed_gradients(ActivationKind kind, bool reference_is_input, ConstTypedTensorView reference,
        ConstSpan<float> grad_output, Span<float> grad_input) noexcept -> Status
    {
        if (!is_known(kind)) {
            return make_status(ErrorCode::InvalidArgument, "unknown activation kind");
        }
        EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(reference, "activation reference tensor invalid"));
        EDGEIST_RETURN_IF_ERROR(check_gradient_spans(reference.elements, grad_output, grad_input));
        if (kind == ActivationKind::None) {
            gradients_unchecked(kind, nullptr, grad_output.data(), grad_input.data(), reference.elements);
            return Status::success();
        }
        // The slope functions take the output, except the one of HardSwish.
        const bool recompute_output = reference_is_input && !activation_derivative_needs_input(kind);

        float buffer[kChunkElements];
        for (std::size_t offset = 0; offset < reference.elements; offset += kChunkElements) {
            const auto count = std::min(kChunkElements, reference.elements - offset);
            decode_chunk(reference, offset, count, buffer);
            if (recompute_output) {
                values_unchecked(kind, buffer, buffer, count);
            }
            gradients_unchecked(kind, buffer, grad_output.data() + offset, grad_input.data() + offset, count);
        }
        return Status::success();
    }

} // namespace

// --- Scalar helpers ---------------------------------------------------------------------

auto relu(float x) noexcept -> float
{
    return relu_value(x);
}

auto relu6(float x) noexcept -> float
{
    return relu6_value(x);
}

auto sigmoid(float x) noexcept -> float
{
    return sigmoid_value(x);
}

auto tanh(float x) noexcept -> float
{
    return tanh_value(x);
}

auto hard_sigmoid(float x) noexcept -> float
{
    return hard_sigmoid_value(x);
}

auto hard_swish(float x) noexcept -> float
{
    return hard_swish_value(x);
}

auto relu_derivative(float y) noexcept -> float
{
    return relu_slope(y);
}

auto relu6_derivative(float y) noexcept -> float
{
    return relu6_slope(y);
}

auto sigmoid_derivative(float y) noexcept -> float
{
    return sigmoid_slope(y);
}

auto tanh_derivative(float y) noexcept -> float
{
    return tanh_slope(y);
}

auto hard_sigmoid_derivative(float y) noexcept -> float
{
    return hard_sigmoid_slope(y);
}

auto hard_swish_derivative(float x) noexcept -> float
{
    return hard_swish_slope(x);
}

auto value(ActivationKind kind, float x) noexcept -> float
{
    switch (kind) {
    case ActivationKind::None:
        return x;
    case ActivationKind::ReLU:
        return relu_value(x);
    case ActivationKind::ReLU6:
        return relu6_value(x);
    case ActivationKind::Sigmoid:
        return sigmoid_value(x);
    case ActivationKind::Tanh:
        return tanh_value(x);
    case ActivationKind::HardSigmoid:
        return hard_sigmoid_value(x);
    case ActivationKind::HardSwish:
        return hard_swish_value(x);
    }
    return x;
}

auto derivative(ActivationKind kind, float reference) noexcept -> float
{
    switch (kind) {
    case ActivationKind::None:
        return 1.0F;
    case ActivationKind::ReLU:
        return relu_slope(reference);
    case ActivationKind::ReLU6:
        return relu6_slope(reference);
    case ActivationKind::Sigmoid:
        return sigmoid_slope(reference);
    case ActivationKind::Tanh:
        return tanh_slope(reference);
    case ActivationKind::HardSigmoid:
        return hard_sigmoid_slope(reference);
    case ActivationKind::HardSwish:
        return hard_swish_slope(reference);
    }
    return 1.0F;
}

// --- float32 span kernels ------------------------------------------------------------------

auto relu(ConstSpan<float> input, Span<float> output) noexcept -> Status
{
    return values_checked(ActivationKind::ReLU, input, output);
}

auto relu6(ConstSpan<float> input, Span<float> output) noexcept -> Status
{
    return values_checked(ActivationKind::ReLU6, input, output);
}

auto sigmoid(ConstSpan<float> input, Span<float> output) noexcept -> Status
{
    return values_checked(ActivationKind::Sigmoid, input, output);
}

auto tanh(ConstSpan<float> input, Span<float> output) noexcept -> Status
{
    return values_checked(ActivationKind::Tanh, input, output);
}

auto hard_sigmoid(ConstSpan<float> input, Span<float> output) noexcept -> Status
{
    return values_checked(ActivationKind::HardSigmoid, input, output);
}

auto hard_swish(ConstSpan<float> input, Span<float> output) noexcept -> Status
{
    return values_checked(ActivationKind::HardSwish, input, output);
}

auto relu_derivative(ConstSpan<float> output, ConstSpan<float> grad_output, Span<float> grad_input) noexcept -> Status
{
    return gradients_checked(ActivationKind::ReLU, output, grad_output, grad_input);
}

auto relu6_derivative(ConstSpan<float> output, ConstSpan<float> grad_output, Span<float> grad_input) noexcept -> Status
{
    return gradients_checked(ActivationKind::ReLU6, output, grad_output, grad_input);
}

auto sigmoid_derivative(ConstSpan<float> output, ConstSpan<float> grad_output, Span<float> grad_input) noexcept -> Status
{
    return gradients_checked(ActivationKind::Sigmoid, output, grad_output, grad_input);
}

auto tanh_derivative(ConstSpan<float> output, ConstSpan<float> grad_output, Span<float> grad_input) noexcept -> Status
{
    return gradients_checked(ActivationKind::Tanh, output, grad_output, grad_input);
}

auto hard_sigmoid_derivative(ConstSpan<float> output, ConstSpan<float> grad_output, Span<float> grad_input) noexcept -> Status
{
    return gradients_checked(ActivationKind::HardSigmoid, output, grad_output, grad_input);
}

auto hard_swish_derivative(ConstSpan<float> input, ConstSpan<float> grad_output, Span<float> grad_input) noexcept -> Status
{
    return gradients_checked(ActivationKind::HardSwish, input, grad_output, grad_input);
}

auto apply(ActivationKind kind, ConstSpan<float> input, Span<float> output) noexcept -> Status
{
    if (!is_known(kind)) {
        return make_status(ErrorCode::InvalidArgument, "unknown activation kind");
    }
    return values_checked(kind, input, output);
}

auto apply_derivative(ActivationKind kind, ConstSpan<float> reference, ConstSpan<float> grad_output, Span<float> grad_input) noexcept -> Status
{
    if (!is_known(kind)) {
        return make_status(ErrorCode::InvalidArgument, "unknown activation kind");
    }
    return gradients_checked(kind, reference, grad_output, grad_input);
}

// --- Typed tensor kernels --------------------------------------------------------------------

auto apply(ActivationKind kind, ConstTypedTensorView input, MutableTypedTensorView output) noexcept -> Status
{
    if (!is_known(kind)) {
        return make_status(ErrorCode::InvalidArgument, "unknown activation kind");
    }
    if (output.elements != input.elements) {
        return make_status(ErrorCode::ShapeMismatch, "activation input/output element counts must match");
    }
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(input, "activation input tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(output, "activation output tensor invalid"));

    if (input.type == NumericDataType::Int8 && output.type == NumericDataType::Int8 && input.scale == output.scale
        && input.zero_point == output.zero_point) {
        const auto zero = static_cast<std::int8_t>(input.zero_point); // validated: an int8 value
        if (kind == ActivationKind::ReLU) {
            clamp_int8(input, output, zero, std::int8_t { 127 });
            return Status::success();
        }
        if (kind == ActivationKind::ReLU6) {
            clamp_int8(input, output, zero, quantize_int8(6.0F, input.scale, input.zero_point));
            return Status::success();
        }
    }

    float buffer[kChunkElements];
    for (std::size_t offset = 0; offset < input.elements; offset += kChunkElements) {
        const auto count = std::min(kChunkElements, input.elements - offset);
        decode_chunk(input, offset, count, buffer);
        values_unchecked(kind, buffer, buffer, count);
        encode_chunk(buffer, output, offset, count);
    }
    return Status::success();
}

auto apply_derivative(ActivationKind kind, ConstTypedTensorView reference, ConstSpan<float> grad_output, Span<float> grad_input) noexcept -> Status
{
    return typed_gradients(kind, false, reference, grad_output, grad_input);
}

auto apply_derivative_from_input(ActivationKind kind, ConstTypedTensorView input, ConstSpan<float> grad_output, Span<float> grad_input) noexcept -> Status
{
    return typed_gradients(kind, true, input, grad_output, grad_input);
}

} // namespace edgeist::activations
