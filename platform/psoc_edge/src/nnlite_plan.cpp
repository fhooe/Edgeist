#include "edgeist/platform/psoc_edge/nnlite_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

// The hardware-independent half of the NNLite backend: see the header. Nothing here touches a
// register, so the file is also compiled into tests/test_psoc_nnlite.cpp on the host.

namespace edgeist::platform::psoc_edge::nnlite {

namespace {
    // Widths of the register fields of MXNNLITE 2.0 (cyip_mxnnlite_2_0_v2.h, cy_nnlite.c).
    constexpr std::uint64_t kField16 = 0xFFFFU; // stride times channels
    constexpr std::uint64_t kField17 = 0x1FFFFU; // width times channels, height, channels, kernel height, output size
    constexpr std::uint64_t kField18 = 0x3FFFFU; // kernel width times channels, repeats, weights per fetch
    constexpr std::uint64_t kArgument8 = 0xFFU; // padding and stride are 8-bit arguments of the driver
    // More elements than this in one tensor are not planned: the buffer sizes stay far inside 32 bits.
    constexpr std::uint64_t kMostElements = 1ULL << 28U;

    [[nodiscard]] constexpr auto align_up(std::size_t bytes) noexcept -> std::size_t
    {
        return (bytes + kCacheLine - 1U) & ~(kCacheLine - 1U);
    }

    [[nodiscard]] auto valid_scale(float scale) noexcept -> bool
    {
        return std::isfinite(scale) && scale > 0.0F;
    }

    [[nodiscard]] auto holds_int8(ConstTypedTensorView tensor, std::size_t elements) noexcept -> bool
    {
        return tensor.type == NumericDataType::Int8 && tensor.bytes.data() != nullptr && tensor.bytes.size() >= elements;
    }

    [[nodiscard]] auto as_int8(ConstTypedTensorView tensor) noexcept -> const std::int8_t*
    {
        return reinterpret_cast<const std::int8_t*>(tensor.bytes.data());
    }

    // The shape of a Linear layer as the NPU sees it: one row of input_size activations, fetched
    // once per output with the weights of that output.
    [[nodiscard]] auto shape_linear(std::uint32_t input_size, std::uint32_t output_size, LayerPlan& plan) noexcept -> Refusal
    {
        if (input_size == 0U || output_size == 0U || input_size > kField17 || output_size > kField18) {
            return Refusal::Shape;
        }
        if (static_cast<std::uint64_t>(input_size) * output_size > kMostElements) {
            return Refusal::Shape;
        }
        plan = LayerPlan {};
        plan.fetch = Fetch::ChannelMinor;
        plan.input_width = input_size;
        plan.input_height = 1U;
        plan.input_channels = 1U;
        plan.filter_width = input_size;
        plan.filter_height = 1U;
        plan.repeats = output_size;
        plan.stride_width = 0U;
        plan.stride_height = 1U;
        plan.weights_per_fetch = input_size;
        plan.output_width = 1U;
        plan.output_height = 1U;
        plan.output_channels_register = 1U;
        plan.channels_out = output_size;
        plan.input_elements = input_size;
        plan.weight_elements = static_cast<std::size_t>(input_size) * output_size;
        plan.output_elements = output_size;
        return Refusal::None;
    }

    // The shape of a convolution: one group (every footprint against every filter) or depthwise
    // (every channel against its own kernel).
    [[nodiscard]] auto shape_conv2d(const layers::Conv2DParams& p, LayerPlan& plan) noexcept -> Refusal
    {
        if (p.channels_in == 0U || p.channels_out == 0U || p.input_h == 0U || p.input_w == 0U || p.output_h == 0U || p.output_w == 0U || p.kernel_h == 0U
            || p.kernel_w == 0U || p.stride_h == 0U || p.stride_w == 0U || p.groups == 0U) {
            return Refusal::Shape;
        }
        if (p.dilation_h != 1U || p.dilation_w != 1U) {
            return Refusal::Dilation;
        }
        const bool depthwise = p.groups > 1U && p.groups == p.channels_in && p.channels_out == p.channels_in;
        if (p.groups != 1U && !depthwise) {
            return Refusal::Groups;
        }
        const std::uint64_t cin = p.channels_in;
        const std::uint64_t kernel_plane = static_cast<std::uint64_t>(p.kernel_h) * p.kernel_w;
        if (cin > kField17 || p.input_h > kField17 || p.kernel_h > kField17 || p.output_w > kField17 || p.output_h > kField17 || p.input_w * cin > kField17
            || p.kernel_w * cin > kField18 || p.stride_w * cin > kField16 || p.stride_w > kArgument8 || p.stride_h > kArgument8 || p.pad_w > kArgument8
            || p.pad_h > kArgument8 || p.pad_w * cin > kField17 || kernel_plane * cin > kField18 || p.channels_out > (depthwise ? kField17 : kField18)) {
            return Refusal::Shape;
        }
        const std::uint64_t input_elements = cin * p.input_h * p.input_w;
        const std::uint64_t output_elements = static_cast<std::uint64_t>(p.channels_out) * p.output_h * p.output_w;
        const std::uint64_t weight_elements = static_cast<std::uint64_t>(p.channels_out) * (cin / p.groups) * kernel_plane;
        if (input_elements > kMostElements || output_elements > kMostElements || weight_elements > kMostElements) {
            return Refusal::Shape;
        }
        plan = LayerPlan {};
        plan.fetch = depthwise ? Fetch::DepthwiseStriped : Fetch::ChannelMinor;
        plan.input_width = p.input_w;
        plan.input_height = p.input_h;
        plan.input_channels = p.channels_in;
        plan.filter_width = p.kernel_w;
        plan.filter_height = p.kernel_h;
        plan.repeats = depthwise ? 1U : p.channels_out;
        plan.pad_width = p.pad_w;
        plan.pad_height = p.pad_h;
        plan.stride_width = p.stride_w;
        plan.stride_height = p.stride_h;
        plan.weights_per_fetch = static_cast<std::uint32_t>(kernel_plane * cin);
        plan.output_width = p.output_w;
        plan.output_height = p.output_h;
        plan.output_channels_register = depthwise ? p.channels_out : 1U;
        plan.channels_out = p.channels_out;
        plan.input_elements = static_cast<std::size_t>(input_elements);
        plan.weight_elements = static_cast<std::size_t>(weight_elements);
        plan.output_elements = static_cast<std::size_t>(output_elements);
        return Refusal::None;
    }

    // What both layer kinds share once the shape is planned: the types, the zero points, the
    // clamp of the fused activation, and for every output channel a multiplier and a bias that the
    // NPU can hold.
    [[nodiscard]] auto plan_arithmetic(ConstTypedTensorView input, ConstTypedTensorView weights, ConstTypedTensorView bias, MutableTypedTensorView output,
        ActivationKind activation, layers::WeightScales scales, LayerPlan& plan) noexcept -> Refusal
    {
        if (!holds_int8(input, plan.input_elements) || !holds_int8(weights, plan.weight_elements)
            || !holds_int8(as_const_view(output), plan.output_elements)) {
            return Refusal::DataType;
        }
        if (input.zero_point < -128 || input.zero_point > 127 || output.zero_point < -128 || output.zero_point > 127) {
            return Refusal::ZeroPoint;
        }
        if (!valid_scale(input.scale) || !valid_scale(output.scale) || !layers::validate_weight_scales(scales, plan.channels_out, weights.type).ok()) {
            return Refusal::Scale;
        }
        if (!clip_range(activation, output.scale, output.zero_point, plan.clip_min, plan.clip_max)) {
            return Refusal::Activation;
        }
        plan.input_offset = -input.zero_point;
        plan.pad_value = static_cast<std::int16_t>(input.zero_point);
        plan.output_offset = output.zero_point;
        for (std::uint32_t channel = 0; channel < plan.channels_out; ++channel) {
            const float weight_scale = scales.of_channel(channel, weights.scale);
            if (!valid_scale(weight_scale)) {
                return Refusal::Scale;
            }
            const float multiplier = output_multiplier(input.scale, weight_scale, output.scale);
            if (!(multiplier >= kSmallestMultiplier && multiplier <= kLargestMultiplier)) {
                return Refusal::Scale;
            }
            float value = 0.0F;
            if (!read_typed_value(bias, channel, value).ok()) {
                return Refusal::DataType; // a bias tensor that does not hold the channel
            }
            std::int32_t units = 0;
            if (!bias_in_accumulator_units(value, input.scale, weight_scale, units)) {
                return Refusal::Bias;
            }
        }
        return Refusal::None;
    }

    [[nodiscard]] auto stage_arithmetic(ConstTypedTensorView input, ConstTypedTensorView weights, ConstTypedTensorView bias, MutableTypedTensorView output,
        layers::WeightScales scales, const LayerPlan& plan, std::int32_t* bias_units, float* multipliers) noexcept -> bool
    {
        for (std::uint32_t channel = 0; channel < plan.channels_out; ++channel) {
            const float weight_scale = scales.of_channel(channel, weights.scale);
            multipliers[channel] = output_multiplier(input.scale, weight_scale, output.scale);
            float value = 0.0F;
            if (!read_typed_value(bias, channel, value).ok() || !bias_in_accumulator_units(value, input.scale, weight_scale, bias_units[channel])) {
                return false;
            }
        }
        // The NPU fetches the bias four values at a time.
        for (std::uint32_t channel = plan.channels_out; channel % kDepthwiseStripe != 0U; ++channel) {
            bias_units[channel] = 0;
        }
        return true;
    }

    // Channel major (channel, row, column) to channel minor (row, column, channel) and back.
    auto to_channel_minor(const std::int8_t* from, std::int8_t* to, std::size_t channels, std::size_t plane) noexcept -> void
    {
        if (channels == 1U || plane == 1U) {
            std::memcpy(to, from, channels * plane);
            return;
        }
        for (std::size_t channel = 0; channel < channels; ++channel) {
            const std::int8_t* source = from + channel * plane;
            std::int8_t* target = to + channel;
            for (std::size_t position = 0; position < plane; ++position) {
                target[position * channels] = source[position];
            }
        }
    }

    auto to_channel_major(const std::int8_t* from, std::int8_t* to, std::size_t channels, std::size_t plane) noexcept -> void
    {
        if (channels == 1U || plane == 1U) {
            std::memcpy(to, from, channels * plane);
            return;
        }
        for (std::size_t channel = 0; channel < channels; ++channel) {
            const std::int8_t* source = from + channel;
            std::int8_t* target = to + channel * plane;
            for (std::size_t position = 0; position < plane; ++position) {
                target[position] = source[position * channels];
            }
        }
    }

    [[nodiscard]] auto round_half_away(double value) noexcept -> double
    {
        return value < 0.0 ? -std::floor(-value + 0.5) : std::floor(value + 0.5);
    }

    // To the nearest integer, an exact half upwards: how the NPU rounds acc * multiplier.
    [[nodiscard]] auto round_half_up(double value) noexcept -> double
    {
        return std::floor(value + 0.5);
    }
} // namespace

auto refusal_text(Refusal refusal) noexcept -> const char*
{
    switch (refusal) {
    case Refusal::None:
        return "planned";
    case Refusal::DataType:
        return "input, weights and output are not all int8";
    case Refusal::Activation:
        return "the fused activation is not None, ReLU or ReLU6";
    case Refusal::Dilation:
        return "dilation";
    case Refusal::Groups:
        return "groups other than 1 and other than depthwise with one output channel per input channel";
    case Refusal::Shape:
        return "a dimension is 0 or beyond a register field of NNLite";
    case Refusal::ZeroPoint:
        return "a zero point outside the int8 range";
    case Refusal::Scale:
        return "a scale is not positive and finite, or a multiplier is outside [2^-24, 1]";
    case Refusal::Bias:
        return "a bias value does not fit into 32 bits of accumulator units";
    }
    return "unknown";
}

auto output_multiplier(float input_scale, float weight_scale, float output_scale) noexcept -> float
{
    return static_cast<float>(static_cast<double>(input_scale) * static_cast<double>(weight_scale) / static_cast<double>(output_scale));
}

auto multiplier_as_used(float multiplier) noexcept -> double
{
    if (!(multiplier > 0.0F) || !std::isfinite(multiplier)) {
        return 0.0;
    }
    int exponent = 0;
    const double mantissa = std::frexp(static_cast<double>(multiplier), &exponent); // in [0.5, 1)
    return std::ldexp(round_half_away(mantissa * 65536.0) / 65536.0, exponent);
}

auto bias_in_accumulator_units(float bias, float input_scale, float weight_scale, std::int32_t& units) noexcept -> bool
{
    const double unit = static_cast<double>(input_scale) * static_cast<double>(weight_scale);
    if (!std::isfinite(bias) || !(unit > 0.0)) {
        return false;
    }
    const double rounded = round_half_away(static_cast<double>(bias) / unit);
    if (!(rounded >= static_cast<double>(std::numeric_limits<std::int32_t>::min()) && rounded <= static_cast<double>(std::numeric_limits<std::int32_t>::max()))) {
        return false;
    }
    units = static_cast<std::int32_t>(rounded);
    return true;
}

auto clip_range(ActivationKind activation, float output_scale, std::int32_t output_zero_point, std::int16_t& clip_min, std::int16_t& clip_max) noexcept
    -> bool
{
    // quantize_int8() is monotone, so the stored value of activation(v) is the stored value of v
    // clamped to the stored values of the bounds of the activation.
    switch (activation) {
    case ActivationKind::None:
        clip_min = -128;
        clip_max = 127;
        return true;
    case ActivationKind::ReLU:
        clip_min = quantize_int8(0.0F, output_scale, output_zero_point);
        clip_max = 127;
        return true;
    case ActivationKind::ReLU6:
        clip_min = quantize_int8(0.0F, output_scale, output_zero_point);
        clip_max = quantize_int8(6.0F, output_scale, output_zero_point);
        return true;
    default:
        return false;
    }
}

auto plan_linear(const LinearOperation& operation, LayerPlan& plan) noexcept -> Refusal
{
    const Refusal shape = shape_linear(operation.input_size, operation.output_size, plan);
    if (shape != Refusal::None) {
        return shape;
    }
    return plan_arithmetic(operation.input, operation.weights, operation.bias, operation.output, operation.activation, operation.scales, plan);
}

auto plan_conv2d(const Conv2dOperation& operation, LayerPlan& plan) noexcept -> Refusal
{
    const Refusal shape = shape_conv2d(operation.params, plan);
    if (shape != Refusal::None) {
        return shape;
    }
    return plan_arithmetic(operation.input, operation.weights, operation.bias, operation.output, operation.params.activation, operation.scales, plan);
}

auto regions_of(const LayerPlan& plan) noexcept -> Regions
{
    // Bias and multipliers in front of the weights, a guard behind the activations and behind the
    // weights: the header says why.
    const std::size_t bias_values = (static_cast<std::size_t>(plan.channels_out) + kDepthwiseStripe - 1U) / kDepthwiseStripe * kDepthwiseStripe;
    Regions regions;
    regions.input = 0U;
    regions.bias = regions.input + align_up(plan.input_elements) + kGuard;
    regions.multipliers = regions.bias + align_up(bias_values * sizeof(std::int32_t));
    regions.weights = regions.multipliers + align_up(static_cast<std::size_t>(plan.channels_out) * sizeof(float));
    regions.parameters_end = regions.weights + align_up(plan.weight_elements);
    regions.output = regions.parameters_end + kGuard;
    regions.output_bytes = align_up(plan.output_elements);
    regions.total = regions.output + regions.output_bytes;
    return regions;
}

auto workspace_bytes(const ModelInfo& model) noexcept -> std::size_t
{
    std::size_t bytes = 0;
    for (const auto& layer : model.layers) {
        LayerPlan plan;
        Refusal shape = Refusal::Shape;
        if (layer.id == LayerId::Linear) {
            shape = shape_linear(layer.input.width, layer.output.width, plan);
        } else if (layer.id == LayerId::Conv2d) {
            const layers::Conv2DParams params { layer.input.channels, layer.output.channels, layer.input.height, layer.input.width, layer.output.height,
                layer.output.width, layer.kernel[0], layer.kernel[1], layer.kernel[2], layer.kernel[3], layer.kernel[4], layer.kernel[5], layer.dilation[0],
                layer.dilation[1], layer.groups, layer.activation };
            shape = shape_conv2d(params, plan);
        }
        if (shape == Refusal::None) {
            bytes = std::max(bytes, regions_of(plan).total);
        }
    }
    return bytes;
}

auto stage_input(const LinearOperation& operation, const LayerPlan& plan, std::int8_t* input) noexcept -> void
{
    std::memcpy(input, operation.input.bytes.data(), plan.input_elements);
}

auto stage_input(const Conv2dOperation& operation, const LayerPlan& plan, std::int8_t* input) noexcept -> void
{
    to_channel_minor(as_int8(operation.input), input, plan.input_channels, static_cast<std::size_t>(plan.input_height) * plan.input_width);
}

auto stage_weights(const LinearOperation& operation, const LayerPlan& plan, std::int8_t* weights) noexcept -> void
{
    // Row major, one row per output: what the NPU reads.
    std::memcpy(weights, operation.weights.bytes.data(), plan.weight_elements);
}

auto stage_weights(const Conv2dOperation& operation, const LayerPlan& plan, std::int8_t* weights) noexcept -> void
{
    const std::int8_t* from = as_int8(operation.weights);
    const std::size_t kernel_plane = static_cast<std::size_t>(plan.filter_height) * plan.filter_width;
    if (plan.fetch == Fetch::ChannelMinor) {
        // (output channel, input channel, row, column) to (output channel, row, column, input channel).
        const std::size_t channels = plan.input_channels;
        const std::size_t per_filter = kernel_plane * channels;
        if (channels == 1U || kernel_plane == 1U) {
            std::memcpy(weights, from, plan.weight_elements);
            return;
        }
        for (std::size_t filter = 0; filter < plan.channels_out; ++filter) {
            to_channel_minor(from + filter * per_filter, weights + filter * per_filter, channels, kernel_plane);
        }
        return;
    }
    // Depthwise: (channel, row, column) to stripes of kDepthwiseStripe channels, each stored
    // (row, column, channel of the stripe); the last stripe holds the channels that are left.
    const std::size_t channels = plan.channels_out;
    for (std::size_t first = 0; first < channels; first += kDepthwiseStripe) {
        const std::size_t width = std::min<std::size_t>(kDepthwiseStripe, channels - first);
        to_channel_minor(from + first * kernel_plane, weights + first * kernel_plane, width, kernel_plane);
    }
}

auto stage_parameters(const LinearOperation& operation, const LayerPlan& plan, std::int32_t* bias, float* multipliers) noexcept -> bool
{
    return stage_arithmetic(operation.input, operation.weights, operation.bias, operation.output, operation.scales, plan, bias, multipliers);
}

auto stage_parameters(const Conv2dOperation& operation, const LayerPlan& plan, std::int32_t* bias, float* multipliers) noexcept -> bool
{
    return stage_arithmetic(operation.input, operation.weights, operation.bias, operation.output, operation.scales, plan, bias, multipliers);
}

auto store_output(const LinearOperation& operation, const LayerPlan& plan, const std::int8_t* output) noexcept -> void
{
    std::memcpy(operation.output.bytes.data(), output, plan.output_elements);
}

auto store_output(const Conv2dOperation& operation, const LayerPlan& plan, const std::int8_t* output) noexcept -> void
{
    to_channel_major(output, reinterpret_cast<std::int8_t*>(operation.output.bytes.data()), plan.channels_out,
        static_cast<std::size_t>(plan.output_height) * plan.output_width);
}

auto reference_compute(const LayerPlan& plan, const std::int8_t* input, const std::int8_t* weights, const std::int32_t* bias, const float* multipliers,
    std::int8_t* output) noexcept -> void
{
    const std::int64_t channels = plan.input_channels;
    const std::int64_t kernel_plane = static_cast<std::int64_t>(plan.filter_height) * plan.filter_width;
    // An activation of the footprint at (row, column) of output position (oy, ox), with the offset; pad_value outside the input.
    const auto activation = [&](std::uint32_t oy, std::uint32_t ox, std::uint32_t ky, std::uint32_t kx, std::int64_t channel) noexcept -> std::int64_t {
        const std::int64_t row = static_cast<std::int64_t>(oy) * plan.stride_height + ky - plan.pad_height;
        const std::int64_t column = static_cast<std::int64_t>(ox) * plan.stride_width + kx - plan.pad_width;
        const bool inside = row >= 0 && row < static_cast<std::int64_t>(plan.input_height) && column >= 0 && column < static_cast<std::int64_t>(plan.input_width);
        const std::int64_t value = inside ? input[(row * plan.input_width + column) * channels + channel] : plan.pad_value;
        return value + plan.input_offset;
    };
    const auto store = [&](std::int64_t acc, std::uint32_t channel) noexcept -> std::int8_t {
        const double scaled = round_half_up(static_cast<double>(acc) * multiplier_as_used(multipliers[channel]));
        const double stored = std::clamp(scaled + static_cast<double>(plan.output_offset), static_cast<double>(plan.clip_min), static_cast<double>(plan.clip_max));
        return static_cast<std::int8_t>(stored);
    };
    std::int8_t* out = output;
    for (std::uint32_t oy = 0; oy < plan.output_height; ++oy) {
        for (std::uint32_t ox = 0; ox < plan.output_width; ++ox) {
            for (std::uint32_t oc = 0; oc < plan.channels_out; ++oc) {
                std::int64_t acc = bias[oc];
                if (plan.fetch == Fetch::ChannelMinor) {
                    const std::int8_t* w = weights + static_cast<std::int64_t>(oc) * plan.weights_per_fetch;
                    for (std::uint32_t ky = 0; ky < plan.filter_height; ++ky) {
                        for (std::uint32_t kx = 0; kx < plan.filter_width; ++kx) {
                            for (std::int64_t ic = 0; ic < channels; ++ic) {
                                acc += activation(oy, ox, ky, kx, ic) * *w++;
                            }
                        }
                    }
                } else {
                    const std::int64_t first = oc - oc % kDepthwiseStripe;
                    const std::int64_t width = std::min<std::int64_t>(kDepthwiseStripe, static_cast<std::int64_t>(plan.channels_out) - first);
                    const std::int8_t* stripe = weights + first * kernel_plane;
                    for (std::uint32_t ky = 0; ky < plan.filter_height; ++ky) {
                        for (std::uint32_t kx = 0; kx < plan.filter_width; ++kx) {
                            acc += activation(oy, ox, ky, kx, oc) * stripe[(static_cast<std::int64_t>(ky) * plan.filter_width + kx) * width + (oc - first)];
                        }
                    }
                }
                *out++ = store(acc, oc);
            }
        }
    }
}

} // namespace edgeist::platform::psoc_edge::nnlite
