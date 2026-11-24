#include "edgeist/runtime/layers/add_layer.hpp"

#include "typed_access.hpp"

#include <cstdint>

namespace edgeist::layers {

auto AddLayer::forward(ConstTypedTensorView first, ConstTypedTensorView second, MutableTypedTensorView output, ActivationKind activation) noexcept -> Status
{
    ActivationKind known = ActivationKind::None;
    if (!known_activation_kind(static_cast<std::uint8_t>(activation), known)) {
        return make_status(ErrorCode::InvalidArgument, "add fused activation is not an ActivationKind");
    }
    if (first.elements != output.elements || second.elements != output.elements) {
        return make_status(ErrorCode::ShapeMismatch, "add inputs and output must have the same element count");
    }
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(first, "add first input tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(second, "add second input tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(output, "add output tensor invalid"));
    const bool fused = activation != ActivationKind::None;
    const auto elements = output.elements;

    // One loop per execution type when all three tensors have it, which is what the runtime
    // passes. The arithmetic is that of read_typed_value/write_typed_value below.
    if (first.type == output.type && second.type == output.type) {
        switch (output.type) {
        case NumericDataType::Float32:
            for (std::size_t i = 0; i < elements; ++i) {
                const float sum = detail::Fp32Codec::load(first.bytes.data() + i * sizeof(float))
                    + detail::Fp32Codec::load(second.bytes.data() + i * sizeof(float));
                detail::Fp32Codec::store(output.bytes.data() + i * sizeof(float), fused ? activations::value(activation, sum) : sum);
            }
            return Status::success();
        case NumericDataType::Float16:
            for (std::size_t i = 0; i < elements; ++i) {
                const float sum = detail::Fp16Codec::load(first.bytes.data() + i * sizeof(std::uint16_t))
                    + detail::Fp16Codec::load(second.bytes.data() + i * sizeof(std::uint16_t));
                detail::Fp16Codec::store(output.bytes.data() + i * sizeof(std::uint16_t), fused ? activations::value(activation, sum) : sum);
            }
            return Status::success();
        case NumericDataType::Int8: {
            const auto* a = reinterpret_cast<const std::int8_t*>(first.bytes.data());
            const auto* b = reinterpret_cast<const std::int8_t*>(second.bytes.data());
            auto* out = reinterpret_cast<std::int8_t*>(output.bytes.data());
            for (std::size_t i = 0; i < elements; ++i) {
                const float sum = dequantize_int8(a[i], first.scale, first.zero_point) + dequantize_int8(b[i], second.scale, second.zero_point);
                out[i] = quantize_int8(fused ? activations::value(activation, sum) : sum, output.scale, output.zero_point);
            }
            return Status::success();
        }
        }
    }

    for (std::size_t i = 0; i < elements; ++i) {
        float a = 0.0F;
        float b = 0.0F;
        EDGEIST_RETURN_IF_ERROR(read_typed_value(first, i, a));
        EDGEIST_RETURN_IF_ERROR(read_typed_value(second, i, b));
        const float sum = a + b;
        EDGEIST_RETURN_IF_ERROR(write_typed_value(output, i, fused ? activations::value(activation, sum) : sum));
    }
    return Status::success();
}

auto AddLayer::backward(ConstSpan<float> grad_output, Span<float> grad_input, bool accumulate) noexcept -> Status
{
    if ((grad_output.data() == nullptr || grad_input.data() == nullptr) && !grad_output.empty()) {
        return make_status(ErrorCode::NullPointer, "add backward span is null");
    }
    EDGEIST_RETURN_IF_ERROR(require_span_size(grad_input.size(), grad_output.size(), "add backward grad_input too small"));
    if (accumulate) {
        for (std::size_t i = 0; i < grad_output.size(); ++i) {
            grad_input[i] += grad_output[i];
        }
    } else if (grad_input.data() != grad_output.data()) {
        for (std::size_t i = 0; i < grad_output.size(); ++i) {
            grad_input[i] = grad_output[i];
        }
    }
    return Status::success();
}

} // namespace edgeist::layers
