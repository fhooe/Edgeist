#pragma once

// Element access to typed tensors without per-element checks, for the inner loops of the
// layer kernels (private to runtime/src/layers; not installed).
//
// read_typed_value()/write_typed_value() validate the whole tensor view for every element.
// A kernel validates its views once with validate_typed_tensor() and then reads and writes
// through one of the codecs below. Every codec produces exactly the values of
// read_typed_value()/write_typed_value() for a valid view:
//
//   Fp32Codec   the four bytes of a float32, copied (the data need not be aligned: parameter
//               blocks sit at arbitrary offsets of a model image)
//   Fp16Codec   float16_bits_to_float32() / float32_to_float16_bits(); reading a zero or a
//               normal number is done in place (tests/test_conv_groups.cpp compares all
//               65536 bit patterns with the function)
//   Int8Codec   float(q - zero_point) * scale / quantize_int8(value, scale, zero_point); the
//               scale of a valid view is finite and positive, so the check of
//               dequantize_int8() cannot fail
//   AnyCodec    one of the three, chosen per element from the view's type; for combinations
//               of types that have no loop of their own (not forced inline: it is not for
//               the paths that matter)
//
// A codec is constructed from a tensor view and addresses elements by byte pointer;
// bytes() is the distance between two elements. with_scale() gives the codec of the same
// tensor with another int8 scale, for weights with one scale per output channel; it changes
// nothing for the float types.

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "edgeist/runtime/activations.hpp"
#include "edgeist/runtime/layers/common.hpp"
#include "edgeist/runtime/numeric.hpp"

// Puts a small function of an inner loop into its caller, whatever the optimisation level.
// The firmware is built for size (-Os), and there a compiler does not inline a function with
// several callers on its own: the loops would call a function for every row of a kernel and
// for every element they store. A compiler without such an attribute gets a plain `inline`;
// the code is the same, only slower.
#if defined(__GNUC__) || defined(__clang__)
#define EDGEIST_LAYER_INLINE [[gnu::always_inline]] inline
#elif defined(_MSC_VER)
#define EDGEIST_LAYER_INLINE __forceinline
#else
#define EDGEIST_LAYER_INLINE inline
#endif

// The element copies of the codecs are four or two bytes long and must not cost a function call.
// ESP-IDF compiles with -fno-builtin-memcpy, which turns every memcpy into a call; the compiler's
// own __builtin_memcpy is expanded inline all the same. EDGEIST_COPY is that copy.
#if defined(__GNUC__) || defined(__clang__)
#define EDGEIST_COPY __builtin_memcpy
#else
#define EDGEIST_COPY std::memcpy
#endif

// Aligned float access: a target that cannot load a word from an unaligned address (Xtensa: the
// ESP32 and the ESP8266) copies a float of unknown alignment byte by byte. The codec then tests
// the address and copies an aligned element with one 32-bit load or store, which is what every
// element of a tensor at an aligned address gets; other addresses keep the byte copy. The bytes
// are the same either way. Other targets load unaligned words themselves (Cortex-M, RISC-V, x86)
// and need no test. EDGEIST_ALIGNED_FLOAT_ACCESS=1 or 0 on the compiler's command line overrides
// the choice (the host tests build the runtime once with it, see tests/CMakeLists.txt).
#ifndef EDGEIST_ALIGNED_FLOAT_ACCESS
#if defined(__XTENSA__)
#define EDGEIST_ALIGNED_FLOAT_ACCESS 1
#else
#define EDGEIST_ALIGNED_FLOAT_ACCESS 0
#endif
#endif
#if EDGEIST_ALIGNED_FLOAT_ACCESS && !(defined(__GNUC__) || defined(__clang__))
#error "EDGEIST_ALIGNED_FLOAT_ACCESS needs __builtin_assume_aligned (GCC, Clang)"
#endif

namespace edgeist::layers::detail {

struct Fp32Codec {
    constexpr Fp32Codec() noexcept = default;
    constexpr explicit Fp32Codec(NumericDataType /*type*/, float /*scale*/, std::int32_t /*zero_point*/ = 0) noexcept { }

    [[nodiscard]] static constexpr auto bytes() noexcept -> std::size_t { return sizeof(float); }
    [[nodiscard]] constexpr auto with_scale(float /*scale*/) const noexcept -> Fp32Codec { return *this; }

    [[nodiscard]] EDGEIST_LAYER_INLINE static auto load(const std::byte* at) noexcept -> float
    {
        float value = 0.0F;
#if EDGEIST_ALIGNED_FLOAT_ACCESS
        if (reinterpret_cast<std::uintptr_t>(at) % alignof(float) == 0U) {
            EDGEIST_COPY(&value, __builtin_assume_aligned(at, alignof(float)), sizeof(value));
            return value;
        }
#endif
        EDGEIST_COPY(&value, at, sizeof(value));
        return value;
    }

    EDGEIST_LAYER_INLINE static auto store(std::byte* at, float value) noexcept -> void
    {
#if EDGEIST_ALIGNED_FLOAT_ACCESS
        if (reinterpret_cast<std::uintptr_t>(at) % alignof(float) == 0U) {
            EDGEIST_COPY(__builtin_assume_aligned(at, alignof(float)), &value, sizeof(value));
            return;
        }
#endif
        EDGEIST_COPY(at, &value, sizeof(value));
    }
};

struct Fp16Codec {
    constexpr Fp16Codec() noexcept = default;
    constexpr explicit Fp16Codec(NumericDataType /*type*/, float /*scale*/, std::int32_t /*zero_point*/ = 0) noexcept { }

    [[nodiscard]] static constexpr auto bytes() noexcept -> std::size_t { return sizeof(std::uint16_t); }
    [[nodiscard]] constexpr auto with_scale(float /*scale*/) const noexcept -> Fp16Codec { return *this; }

    // float16_bits_to_float32() without the call for what a tensor consists of: a zero or a
    // normal number, whose three fields only move to their float32 places. Subnormal numbers,
    // infinities and NaNs go through the function itself.
    [[nodiscard]] EDGEIST_LAYER_INLINE static auto load(const std::byte* at) noexcept -> float
    {
        std::uint16_t bits = 0;
        EDGEIST_COPY(&bits, at, sizeof(bits));
        const std::uint32_t exponent = (bits >> 10U) & 0x1FU;
        const std::uint32_t mantissa = bits & 0x03FFU;
        std::uint32_t out = static_cast<std::uint32_t>(bits & 0x8000U) << 16U;
        if (exponent != 0U && exponent != 0x1FU) {
            out |= ((exponent + (127U - 15U)) << 23U) | (mantissa << 13U);
        } else if (exponent != 0U || mantissa != 0U) {
            return float16_bits_to_float32(bits);
        }
        float value = 0.0F;
        EDGEIST_COPY(&value, &out, sizeof(value));
        return value;
    }

    EDGEIST_LAYER_INLINE static auto store(std::byte* at, float value) noexcept -> void
    {
        const std::uint16_t bits = float32_to_float16_bits(value);
        EDGEIST_COPY(at, &bits, sizeof(bits));
    }
};

struct Int8Codec {
    float scale { 1.0F };
    std::int32_t zero_point { 0 };

    constexpr Int8Codec() noexcept = default;
    constexpr explicit Int8Codec(NumericDataType /*type*/, float scale_, std::int32_t zero_point_ = 0) noexcept
        : scale(scale_)
        , zero_point(zero_point_)
    {
    }

    [[nodiscard]] static constexpr auto bytes() noexcept -> std::size_t { return sizeof(std::int8_t); }
    [[nodiscard]] constexpr auto with_scale(float scale_) const noexcept -> Int8Codec { return Int8Codec(NumericDataType::Int8, scale_, zero_point); }

    [[nodiscard]] EDGEIST_LAYER_INLINE auto load(const std::byte* at) const noexcept -> float
    {
        return static_cast<float>(static_cast<std::int32_t>(*reinterpret_cast<const std::int8_t*>(at)) - zero_point) * scale;
    }

    EDGEIST_LAYER_INLINE auto store(std::byte* at, float value) const noexcept -> void
    {
        *reinterpret_cast<std::int8_t*>(at) = quantize_int8(value, scale, zero_point);
    }
};

struct AnyCodec {
    NumericDataType type { NumericDataType::Float32 };
    float scale { 1.0F };
    std::int32_t zero_point { 0 };

    constexpr AnyCodec() noexcept = default;
    constexpr explicit AnyCodec(NumericDataType type_, float scale_, std::int32_t zero_point_ = 0) noexcept
        : type(type_)
        , scale(scale_)
        , zero_point(zero_point_)
    {
    }

    [[nodiscard]] constexpr auto bytes() const noexcept -> std::size_t { return numeric_data_type_bytes(type); }
    [[nodiscard]] constexpr auto with_scale(float scale_) const noexcept -> AnyCodec { return AnyCodec(type, scale_, zero_point); }

    [[nodiscard]] auto load(const std::byte* at) const noexcept -> float
    {
        switch (type) {
        case NumericDataType::Float32:
            return Fp32Codec::load(at);
        case NumericDataType::Float16:
            return Fp16Codec::load(at);
        case NumericDataType::Int8:
            return Int8Codec(type, scale, zero_point).load(at);
        }
        return 0.0F;
    }

    auto store(std::byte* at, float value) const noexcept -> void
    {
        switch (type) {
        case NumericDataType::Float32:
            Fp32Codec::store(at, value);
            return;
        case NumericDataType::Float16:
            Fp16Codec::store(at, value);
            return;
        case NumericDataType::Int8:
            Int8Codec(type, scale, zero_point).store(at, value);
            return;
        }
    }
};

// Element `index` of a validated view, whatever its type: read_typed_value() without the checks.
[[nodiscard]] inline auto load_element(ConstTypedTensorView tensor, std::size_t index) noexcept -> float
{
    const AnyCodec codec(tensor.type, tensor.scale, tensor.zero_point);
    return codec.load(tensor.bytes.data() + index * codec.bytes());
}

// What an int8 layer needs to turn its integer accumulator into an output value
// (doc/quantisation.md). The accumulator is the sum of (x_q - input_zero_point) * w_q over
// the taps of one output element; with x = (x_q - input_zero_point) * input_scale and
// w = w_q * weight_scale_of(channel) it stands for the real sum of x * w divided by the two
// scales. Each layer type has exactly one function that uses this struct:
// conv_int8_output() in conv2d_layer.cpp and linear_int8_output() in linear_layer.cpp.
//
// The scales and zero points of input and output are those of the tensor views; the weight
// scale is the one of the weight view unless the layer has weight scales of its own, one for
// the layer or one per output channel.
struct Int8Rescale {
    float input_scale { 1.0F };
    float weight_scale { 1.0F }; // of the weight view: used without `scales`
    float output_scale { 1.0F };
    ActivationKind activation { ActivationKind::None }; // fused activation, applied to the float value
    std::int32_t input_zero_point { 0 };
    std::int32_t output_zero_point { 0 };
    WeightScales scales {}; // validated by the layer

    [[nodiscard]] EDGEIST_LAYER_INLINE auto weight_scale_of(std::uint32_t out_channel) const noexcept -> float
    {
        return scales.of_channel(out_channel, weight_scale);
    }
};

template <typename Codec>
[[nodiscard]] constexpr auto codec_of(ConstTypedTensorView tensor) noexcept -> Codec
{
    return Codec(tensor.type, tensor.scale, tensor.zero_point);
}

template <typename Codec>
[[nodiscard]] constexpr auto codec_of(MutableTypedTensorView tensor) noexcept -> Codec
{
    return Codec(tensor.type, tensor.scale, tensor.zero_point);
}

} // namespace edgeist::layers::detail
