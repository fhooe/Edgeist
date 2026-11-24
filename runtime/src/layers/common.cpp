#include "edgeist/runtime/layers/common.hpp"

#include <cmath>

namespace edgeist::layers {

auto validate_weight_scales(WeightScales scales, std::size_t channels, NumericDataType weight_type) noexcept -> Status
{
    if (scales.count == 0U) {
        return Status::success();
    }
    if (weight_type != NumericDataType::Int8) {
        return make_status(ErrorCode::InvalidArgument, "weight scales apply to int8 weights only");
    }
    if (scales.data == nullptr) {
        return make_status(ErrorCode::NullPointer, "weight scales are null");
    }
    if (scales.count != 1U && scales.count != channels) {
        return make_status(ErrorCode::InvalidArgument, "weight scales must be one value or one per output channel");
    }
    for (std::size_t i = 0; i < scales.count; ++i) {
        const float scale = scales.at(i);
        if (!std::isfinite(scale) || scale <= 0.0F) {
            return make_status(ErrorCode::NumericError, "weight scales must be finite and positive");
        }
    }
    return Status::success();
}

auto require_span_size(std::size_t actual, std::size_t needed, const char* message) noexcept -> Status
{
    if (actual < needed) {
        return make_status(ErrorCode::BufferTooSmall, message);
    }
    return Status::success();
}

auto input_index(std::uint32_t c, std::uint32_t y, std::uint32_t x, std::uint32_t height, std::uint32_t width) noexcept -> std::size_t
{
    return (static_cast<std::size_t>(c) * height + y) * width + x;
}

auto conv_weight_index(std::uint32_t oc, std::uint32_t ic_per_group, std::uint32_t ky, std::uint32_t kx,
    std::uint32_t channels_per_group, std::uint32_t kernel_h, std::uint32_t kernel_w) noexcept -> std::size_t
{
    return ((static_cast<std::size_t>(oc) * channels_per_group + ic_per_group) * kernel_h + ky) * kernel_w + kx;
}

} // namespace edgeist::layers
