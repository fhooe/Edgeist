#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#include "edgeist/runtime/activations.hpp"
#include "edgeist/runtime/numeric.hpp"
#include "edgeist/runtime/span.hpp"
#include "edgeist/runtime/status.hpp"

namespace edgeist::layers {

struct Conv2DParams {
    std::uint32_t channels_in { 1 };
    std::uint32_t channels_out { 1 };
    std::uint32_t input_h { 1 };
    std::uint32_t input_w { 1 };
    std::uint32_t output_h { 1 };
    std::uint32_t output_w { 1 };
    std::uint32_t kernel_h { 1 };
    std::uint32_t kernel_w { 1 };
    std::uint32_t pad_h { 0 };
    std::uint32_t pad_w { 0 };
    std::uint32_t stride_h { 1 };
    std::uint32_t stride_w { 1 };
    std::uint32_t dilation_h { 1 };
    std::uint32_t dilation_w { 1 };
    std::uint32_t groups { 1 };
    // Fused activation: applied to the float result of every output element before it is
    // stored in the output tensor's type. Used by forward only; see Conv2DLayer::backward.
    ActivationKind activation { ActivationKind::None };
};

struct Pool2DParams {
    std::uint32_t channels { 1 };
    std::uint32_t input_h { 1 };
    std::uint32_t input_w { 1 };
    std::uint32_t output_h { 1 };
    std::uint32_t output_w { 1 };
    std::uint32_t kernel_h { 1 };
    std::uint32_t kernel_w { 1 };
    std::uint32_t pad_h { 0 };
    std::uint32_t pad_w { 0 };
    std::uint32_t stride_h { 1 };
    std::uint32_t stride_w { 1 };
    std::uint32_t dilation_h { 1 };
    std::uint32_t dilation_w { 1 };
};

// Weight scales of a quantised Linear or Conv2d layer (doc/quantisation.md): an int8 weight q
// of output channel c (output row c of a Linear layer) stands for q * scale[c]. The scales
// are float32 values as a model image stores them: little endian and at any address, so
// they are read byte-wise and can stay in flash.
//
//   count == 0    no scales: the weights use the scale of their tensor view
//   count == 1    one scale for all weights of the layer
//   otherwise     one scale per output channel; count must be the number of output channels
//
// Scales only apply to int8 weights; a layer rejects them for weights of another type.
struct WeightScales {
    const std::byte* data { nullptr };
    std::size_t count { 0 };

    [[nodiscard]] constexpr auto empty() const noexcept -> bool { return count == 0U; }
    [[nodiscard]] constexpr auto per_channel() const noexcept -> bool { return count > 1U; }
    // Scale `index` (< count). The compiler's own copy where there is one: inline also under
    // -fno-builtin-memcpy (ESP-IDF), where std::memcpy is a call.
    [[nodiscard]] auto at(std::size_t index) const noexcept -> float
    {
        float scale = 0.0F;
#if defined(__GNUC__) || defined(__clang__)
        __builtin_memcpy(&scale, data + index * sizeof(float), sizeof(scale));
#else
        std::memcpy(&scale, data + index * sizeof(float), sizeof(scale));
#endif
        return scale;
    }
    // The scale of output channel `channel`; `fallback` without scales.
    [[nodiscard]] auto of_channel(std::size_t channel, float fallback) const noexcept -> float
    {
        return count == 0U ? fallback : at(count == 1U ? 0U : channel);
    }
};

// InvalidArgument unless `scales` is empty or holds one scale or `channels` scales, all of
// them positive finite numbers, for weights of type int8.
[[nodiscard]] auto validate_weight_scales(WeightScales scales, std::size_t channels, NumericDataType weight_type) noexcept -> Status;

// Which parameter gradients a backward pass computes. A parameter block that is not
// trained (frozen in the model image, or left out by the training mode) gets no gradient;
// its gradient span is then not looked at and may be empty.
struct ParameterGradients {
    bool weights { true };
    bool bias { true };

    [[nodiscard]] constexpr auto any() const noexcept -> bool { return weights || bias; }
    [[nodiscard]] static constexpr auto all() noexcept -> ParameterGradients { return { true, true }; }
    [[nodiscard]] static constexpr auto none() noexcept -> ParameterGradients { return { false, false }; }
};

[[nodiscard]] auto require_span_size(std::size_t actual, std::size_t needed, const char* message) noexcept -> Status;
[[nodiscard]] auto input_index(std::uint32_t c, std::uint32_t y, std::uint32_t x, std::uint32_t height, std::uint32_t width) noexcept -> std::size_t;
[[nodiscard]] auto conv_weight_index(std::uint32_t oc, std::uint32_t ic_per_group, std::uint32_t ky, std::uint32_t kx,
    std::uint32_t channels_per_group, std::uint32_t kernel_h, std::uint32_t kernel_w) noexcept -> std::size_t;

} // namespace edgeist::layers
