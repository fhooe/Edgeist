#include "edgeist/runtime/layers/mul_layer.hpp"

#include "typed_access.hpp"

#include <cstdint>

namespace edgeist::layers {

namespace {

    // Checks the shapes of a Mul and returns how many consecutive elements of the first input
    // share one value of the second (1 for the same element count, S for one value per channel).
    [[nodiscard]] auto shared_run(std::size_t elements, std::size_t second_elements, std::size_t channels, std::size_t& run) noexcept -> Status
    {
        if (channels == 0U || elements == 0U || elements % channels != 0U) {
            return make_status(ErrorCode::ShapeMismatch, "mul elements must be a non-zero multiple of its channels");
        }
        if (second_elements != elements && second_elements != channels) {
            return make_status(ErrorCode::ShapeMismatch, "mul second input must have the elements of the first input or one value per channel");
        }
        run = elements / second_elements;
        return Status::success();
    }

    template <typename FirstCodec, typename SecondCodec, typename OutputCodec>
    auto forward_loop(const FirstCodec& a, const SecondCodec& b, const OutputCodec& o, ConstTypedTensorView first, ConstTypedTensorView second,
        MutableTypedTensorView output, std::size_t run, ActivationKind activation) noexcept -> void
    {
        const bool fused = activation != ActivationKind::None;
        const std::byte* in = first.bytes.data();
        std::byte* out = output.bytes.data();
        for (std::size_t g = 0; g < second.elements; ++g) {
            const float factor = b.load(second.bytes.data() + g * b.bytes());
            for (std::size_t k = 0; k < run; ++k) {
                const float product = a.load(in) * factor;
                o.store(out, fused ? activations::value(activation, product) : product);
                in += a.bytes();
                out += o.bytes();
            }
        }
    }

    [[nodiscard]] auto check_span(ConstSpan<float> grad_output, Span<float> grad, std::size_t needed, const char* message) noexcept -> Status
    {
        if ((grad_output.data() == nullptr && !grad_output.empty()) || (grad.data() == nullptr && needed != 0U)) {
            return make_status(ErrorCode::NullPointer, "mul backward span is null");
        }
        return require_span_size(grad.size(), needed, message);
    }

} // namespace

auto MulLayer::forward(ConstTypedTensorView first, ConstTypedTensorView second, MutableTypedTensorView output, std::size_t channels,
    ActivationKind activation) noexcept -> Status
{
    ActivationKind known = ActivationKind::None;
    if (!known_activation_kind(static_cast<std::uint8_t>(activation), known)) {
        return make_status(ErrorCode::InvalidArgument, "mul fused activation is not an ActivationKind");
    }
    if (first.elements != output.elements) {
        return make_status(ErrorCode::ShapeMismatch, "mul first input and output must have the same element count");
    }
    std::size_t run = 0;
    EDGEIST_RETURN_IF_ERROR(shared_run(output.elements, second.elements, channels, run));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(first, "mul first input tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(second, "mul second input tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(output, "mul output tensor invalid"));

    // One loop per execution type when all three tensors have it, which is what the runtime passes.
    if (first.type == output.type && second.type == output.type) {
        switch (output.type) {
        case NumericDataType::Float32:
            forward_loop(detail::Fp32Codec {}, detail::Fp32Codec {}, detail::Fp32Codec {}, first, second, output, run, activation);
            return Status::success();
        case NumericDataType::Float16:
            forward_loop(detail::Fp16Codec {}, detail::Fp16Codec {}, detail::Fp16Codec {}, first, second, output, run, activation);
            return Status::success();
        case NumericDataType::Int8:
            forward_loop(detail::Int8Codec(first.type, first.scale, first.zero_point), detail::Int8Codec(second.type, second.scale, second.zero_point),
                detail::Int8Codec(output.type, output.scale, output.zero_point), first, second, output, run, activation);
            return Status::success();
        }
    }
    forward_loop(detail::AnyCodec(first.type, first.scale, first.zero_point), detail::AnyCodec(second.type, second.scale, second.zero_point),
        detail::AnyCodec(output.type, output.scale, output.zero_point), first, second, output, run, activation);
    return Status::success();
}

auto MulLayer::backward_first(ConstSpan<float> grad_output, ConstTypedTensorView second, std::size_t channels, Span<float> grad_first) noexcept -> Status
{
    std::size_t run = 0;
    EDGEIST_RETURN_IF_ERROR(shared_run(grad_output.size(), second.elements, channels, run));
    EDGEIST_RETURN_IF_ERROR(check_span(grad_output, grad_first, grad_output.size(), "mul backward grad_first too small"));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(second, "mul backward second input tensor invalid"));
    const detail::AnyCodec b(second.type, second.scale, second.zero_point);
    std::size_t i = 0;
    for (std::size_t g = 0; g < second.elements; ++g) {
        const float factor = b.load(second.bytes.data() + g * b.bytes());
        for (std::size_t k = 0; k < run; ++k, ++i) {
            grad_first[i] = grad_output[i] * factor;
        }
    }
    return Status::success();
}

auto MulLayer::backward_second(ConstSpan<float> grad_output, ConstTypedTensorView first, std::size_t channels, Span<float> grad_second) noexcept -> Status
{
    if (first.elements != grad_output.size()) {
        return make_status(ErrorCode::ShapeMismatch, "mul backward first input and output gradient must have the same element count");
    }
    // grad_second has exactly the element count of the second input, which tells the two cases apart.
    const std::size_t second_elements = grad_second.size();
    std::size_t run = 0;
    EDGEIST_RETURN_IF_ERROR(shared_run(grad_output.size(), second_elements, channels, run));
    EDGEIST_RETURN_IF_ERROR(check_span(grad_output, grad_second, second_elements, "mul backward grad_second too small"));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(first, "mul backward first input tensor invalid"));
    const detail::AnyCodec a(first.type, first.scale, first.zero_point);
    std::size_t i = 0;
    for (std::size_t g = 0; g < second_elements; ++g) {
        // Summed in float32 in element order, the order of the reference implementations. The
        // sum starts with the first product (not with +0.0), so that a second input of the
        // first one's size gets exactly grad_output[i] * first[i], a negative zero included.
        float sum = grad_output[i] * a.load(first.bytes.data() + i * a.bytes());
        ++i;
        for (std::size_t k = 1; k < run; ++k, ++i) {
            sum += grad_output[i] * a.load(first.bytes.data() + i * a.bytes());
        }
        grad_second[g] = sum;
    }
    return Status::success();
}

auto MulLayer::backward_square(ConstSpan<float> grad_output, ConstTypedTensorView x, Span<float> grad_x) noexcept -> Status
{
    if (x.elements != grad_output.size()) {
        return make_status(ErrorCode::ShapeMismatch, "mul backward input and output gradient must have the same element count");
    }
    EDGEIST_RETURN_IF_ERROR(check_span(grad_output, grad_x, grad_output.size(), "mul backward grad_x too small"));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(x, "mul backward input tensor invalid"));
    const detail::AnyCodec codec(x.type, x.scale, x.zero_point);
    for (std::size_t i = 0; i < grad_output.size(); ++i) {
        const float share = grad_output[i] * codec.load(x.bytes.data() + i * codec.bytes());
        grad_x[i] = share + share;
    }
    return Status::success();
}

} // namespace edgeist::layers
