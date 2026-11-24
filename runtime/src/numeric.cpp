#include "edgeist/runtime/numeric.hpp"
#include "edgeist/runtime/float_bits.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace edgeist {

namespace {
    // One element of a tensor, two or four bytes: the compiler's own copy where there is one, which
    // stays inline also under -fno-builtin-memcpy (ESP-IDF), where std::memcpy is a call.
    inline auto copy_element(void* to, const void* from, std::size_t bytes) noexcept -> void
    {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_memcpy(to, from, bytes);
#else
        std::memcpy(to, from, bytes);
#endif
    }

    [[nodiscard]] auto span_has_bytes(ConstByteSpan bytes, std::size_t needed) noexcept -> bool
    {
        return bytes.size() >= needed && (needed == 0U || bytes.data() != nullptr);
    }

    [[nodiscard]] auto span_has_bytes(ByteSpan bytes, std::size_t needed) noexcept -> bool
    {
        return bytes.size() >= needed && (needed == 0U || bytes.data() != nullptr);
    }
} // namespace

auto parse_numeric_data_type(std::string_view name, NumericDataType& out) noexcept -> Status
{
    if (name == "fp32" || name == "float32" || name == "f32") {
        out = NumericDataType::Float32;
        return Status::success();
    }
    if (name == "fp16" || name == "float16" || name == "half" || name == "f16") {
        out = NumericDataType::Float16;
        return Status::success();
    }
    if (name == "int8" || name == "i8" || name == "qint8") {
        out = NumericDataType::Int8;
        return Status::success();
    }
    return make_status(ErrorCode::InvalidArgument, "unknown numeric data type; use int8, fp16, or fp32");
}

auto float32_to_float16_bits(float value) noexcept -> std::uint16_t
{
    const std::uint32_t f = float_to_bits(value);
    const std::uint32_t sign = (f >> 16U) & 0x8000U;
    const std::uint32_t exponent = (f >> 23U) & 0xFFU;
    const std::uint32_t mantissa = f & 0x7FFFFFU;

    if (exponent == 0xFFU) {
        if (mantissa == 0U) {
            return static_cast<std::uint16_t>(sign | 0x7C00U);
        }
        return static_cast<std::uint16_t>(sign | 0x7E00U);
    }

    const int new_exponent = static_cast<int>(exponent) - 127 + 15;
    if (new_exponent >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }
    if (new_exponent <= 0) {
        if (new_exponent < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        std::uint32_t subnormal = mantissa | 0x800000U;
        const int shift = 14 - new_exponent;
        std::uint32_t half_mantissa = subnormal >> static_cast<std::uint32_t>(shift);
        const std::uint32_t round_bit = (subnormal >> static_cast<std::uint32_t>(shift - 1)) & 1U;
        half_mantissa += round_bit;
        return static_cast<std::uint16_t>(sign | half_mantissa);
    }

    std::uint32_t half_exponent = static_cast<std::uint32_t>(new_exponent) << 10U;
    std::uint32_t half_mantissa = mantissa >> 13U;
    const std::uint32_t round_bit = (mantissa >> 12U) & 1U;
    half_mantissa += round_bit;
    if (half_mantissa == 0x400U) {
        half_mantissa = 0U;
        half_exponent += 0x400U;
        if (half_exponent >= 0x7C00U) {
            return static_cast<std::uint16_t>(sign | 0x7C00U);
        }
    }
    return static_cast<std::uint16_t>(sign | half_exponent | half_mantissa);
}

auto float16_bits_to_float32(std::uint16_t bits) noexcept -> float
{
    const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000U) << 16U;
    std::uint32_t exponent = (bits >> 10U) & 0x1FU;
    std::uint32_t mantissa = bits & 0x03FFU;

    if (exponent == 0U) {
        if (mantissa == 0U) {
            return bits_to_float(sign);
        }
        exponent = 1U;
        while ((mantissa & 0x0400U) == 0U) {
            mantissa <<= 1U;
            --exponent;
        }
        mantissa &= 0x03FFU;
    } else if (exponent == 0x1FU) {
        return bits_to_float(sign | 0x7F800000U | (mantissa << 13U));
    }

    const std::uint32_t out_exponent = (exponent + (127U - 15U)) << 23U;
    const std::uint32_t out_mantissa = mantissa << 13U;
    return bits_to_float(sign | out_exponent | out_mantissa);
}

auto quantize_int8(float value, float scale) noexcept -> std::int8_t
{
    return quantize_int8(value, scale, 0);
}

auto dequantize_int8(std::int8_t value, float scale) noexcept -> float
{
    return dequantize_int8(value, scale, 0);
}

// The zero point is added after the rounding. The sum is formed in float32: the rounded
// quotient is an integer, so the sum is exact wherever the clamp does not decide anyway
// (|quotient| < 2^24), and an infinite quotient stays infinite and saturates.
auto quantize_int8(float value, float scale, std::int32_t zero_point) noexcept -> std::int8_t
{
    const float zero = static_cast<float>(zero_point);
    if (!std::isfinite(value) || !std::isfinite(scale) || scale <= 0.0F) {
        return static_cast<std::int8_t>(std::clamp(zero, -128.0F, 127.0F));
    }
    const float quantized = std::round(value / scale) + zero;
    const float clamped = std::clamp(quantized, -128.0F, 127.0F);
    return static_cast<std::int8_t>(clamped);
}

auto dequantize_int8(std::int8_t value, float scale, std::int32_t zero_point) noexcept -> float
{
    if (!std::isfinite(scale) || scale <= 0.0F) {
        return 0.0F;
    }
    // 64 bits: the difference is exact for every zero point, also one outside int8.
    return static_cast<float>(static_cast<std::int64_t>(value) - zero_point) * scale;
}

auto validate_typed_tensor(ConstTypedTensorView tensor, const char* name) noexcept -> Status
{
    const auto elem_bytes = numeric_data_type_bytes(tensor.type);
    if (elem_bytes == 0U) {
        return make_status(ErrorCode::UnsupportedDataEncoding, name);
    }
    const auto needed = tensor.elements * elem_bytes;
    if (!span_has_bytes(tensor.bytes, needed)) {
        return make_status(ErrorCode::BufferTooSmall, name);
    }
    if (tensor.type == NumericDataType::Int8 && (!std::isfinite(tensor.scale) || tensor.scale <= 0.0F)) {
        return make_status(ErrorCode::NumericError, "int8 tensor scale must be finite and positive");
    }
    if (tensor.type == NumericDataType::Int8 && (tensor.zero_point < -128 || tensor.zero_point > 127)) {
        return make_status(ErrorCode::NumericError, "int8 tensor zero point must be between -128 and 127");
    }
    return Status::success();
}

auto validate_typed_tensor(MutableTypedTensorView tensor, const char* name) noexcept -> Status
{
    const auto elem_bytes = numeric_data_type_bytes(tensor.type);
    if (elem_bytes == 0U) {
        return make_status(ErrorCode::UnsupportedDataEncoding, name);
    }
    const auto needed = tensor.elements * elem_bytes;
    if (!span_has_bytes(tensor.bytes, needed)) {
        return make_status(ErrorCode::BufferTooSmall, name);
    }
    if (tensor.type == NumericDataType::Int8 && (!std::isfinite(tensor.scale) || tensor.scale <= 0.0F)) {
        return make_status(ErrorCode::NumericError, "int8 tensor scale must be finite and positive");
    }
    if (tensor.type == NumericDataType::Int8 && (tensor.zero_point < -128 || tensor.zero_point > 127)) {
        return make_status(ErrorCode::NumericError, "int8 tensor zero point must be between -128 and 127");
    }
    return Status::success();
}

auto read_typed_value(ConstTypedTensorView tensor, std::size_t index, float& out) noexcept -> Status
{
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(tensor, "typed tensor read outside storage"));
    if (index >= tensor.elements) {
        return make_status(ErrorCode::OutOfBounds, "typed tensor read index outside element count");
    }
    switch (tensor.type) {
    case NumericDataType::Float32: {
        float value = 0.0F;
        copy_element(&value, tensor.bytes.data() + index * sizeof(float), sizeof(value));
        out = value;
        return Status::success();
    }
    case NumericDataType::Float16: {
        std::uint16_t value = 0;
        copy_element(&value, tensor.bytes.data() + index * sizeof(std::uint16_t), sizeof(value));
        out = float16_bits_to_float32(value);
        return Status::success();
    }
    case NumericDataType::Int8: {
        const auto* data = reinterpret_cast<const std::int8_t*>(tensor.bytes.data());
        out = dequantize_int8(data[index], tensor.scale, tensor.zero_point);
        return Status::success();
    }
    }
    return make_status(ErrorCode::UnsupportedDataEncoding, "unsupported typed tensor read type");
}

auto write_typed_value(MutableTypedTensorView tensor, std::size_t index, float value) noexcept -> Status
{
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(tensor, "typed tensor write outside storage"));
    if (index >= tensor.elements) {
        return make_status(ErrorCode::OutOfBounds, "typed tensor write index outside element count");
    }
    switch (tensor.type) {
    case NumericDataType::Float32:
        copy_element(tensor.bytes.data() + index * sizeof(float), &value, sizeof(value));
        return Status::success();
    case NumericDataType::Float16: {
        const std::uint16_t value16 = float32_to_float16_bits(value);
        copy_element(tensor.bytes.data() + index * sizeof(std::uint16_t), &value16, sizeof(value16));
        return Status::success();
    }
    case NumericDataType::Int8: {
        auto* data = reinterpret_cast<std::int8_t*>(tensor.bytes.data());
        data[index] = quantize_int8(value, tensor.scale, tensor.zero_point);
        return Status::success();
    }
    }
    return make_status(ErrorCode::UnsupportedDataEncoding, "unsupported typed tensor write type");
}

// The two spans of a model's input and output: the view is validated once, and then every element
// gets what write_typed_value() / read_typed_value() would give it, which cannot fail for a valid
// view and an index below its element count. (Checking the view again for each of the 784 values
// of an MNIST image took more time on an ESP32 than the matrix product of the layer.)
auto encode_float_span(ConstSpan<float> input, MutableTypedTensorView output) noexcept -> Status
{
    if (input.size() < output.elements) {
        return make_status(ErrorCode::BufferTooSmall, "input float span too small for typed encode");
    }
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(output, "typed encode output span too small"));
    if (output.elements == 0U) {
        return Status::success();
    }
    std::byte* out = output.bytes.data();
    switch (output.type) {
    case NumericDataType::Float32:
        std::memcpy(out, input.data(), output.elements * sizeof(float));
        return Status::success();
    case NumericDataType::Float16:
        for (std::size_t i = 0; i < output.elements; ++i) {
            const std::uint16_t bits = float32_to_float16_bits(input[i]);
            copy_element(out + i * sizeof(bits), &bits, sizeof(bits));
        }
        return Status::success();
    case NumericDataType::Int8: {
        auto* data = reinterpret_cast<std::int8_t*>(out);
        for (std::size_t i = 0; i < output.elements; ++i) {
            data[i] = quantize_int8(input[i], output.scale, output.zero_point);
        }
        return Status::success();
    }
    }
    return make_status(ErrorCode::UnsupportedDataEncoding, "unsupported typed tensor write type");
}

auto decode_to_float_span(ConstTypedTensorView input, Span<float> output) noexcept -> Status
{
    if (output.size() < input.elements) {
        return make_status(ErrorCode::BufferTooSmall, "output float span too small for typed decode");
    }
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(input, "typed decode input span too small"));
    if (input.elements == 0U) {
        return Status::success();
    }
    const std::byte* in = input.bytes.data();
    switch (input.type) {
    case NumericDataType::Float32:
        std::memcpy(output.data(), in, input.elements * sizeof(float));
        return Status::success();
    case NumericDataType::Float16:
        for (std::size_t i = 0; i < input.elements; ++i) {
            std::uint16_t bits = 0;
            copy_element(&bits, in + i * sizeof(bits), sizeof(bits));
            output[i] = float16_bits_to_float32(bits);
        }
        return Status::success();
    case NumericDataType::Int8: {
        const auto* data = reinterpret_cast<const std::int8_t*>(in);
        for (std::size_t i = 0; i < input.elements; ++i) {
            output[i] = dequantize_int8(data[i], input.scale, input.zero_point);
        }
        return Status::success();
    }
    }
    return make_status(ErrorCode::UnsupportedDataEncoding, "unsupported typed tensor read type");
}

auto copy_typed_tensor(ConstTypedTensorView input, MutableTypedTensorView output) noexcept -> Status
{
    if (input.type != output.type || input.elements != output.elements) {
        return make_status(ErrorCode::InvalidArgument, "typed tensor copy requires identical type and element count");
    }
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(input, "typed tensor copy input invalid"));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(output, "typed tensor copy output invalid"));
    const auto bytes = typed_tensor_bytes(input.elements, input.type);
    if (bytes != 0U) {
        std::memcpy(output.bytes.data(), input.bytes.data(), bytes);
    }
    return Status::success();
}

} // namespace edgeist
