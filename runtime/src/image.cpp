#include "edgeist/runtime/image.hpp"

#include <algorithm>
#include <cstdint>

namespace edgeist::image {

namespace {

    constexpr std::size_t kMaxSide = 65535U;

    // Where output pixel `index` of `out` samples a crop of `crop` pixels: the first and second source
    // pixel (relative to the crop) and the weight of the second in 1/65536.
    struct Tap {
        std::size_t first;
        std::size_t second;
        std::uint64_t fraction;
    };

    auto tap(std::size_t index, std::size_t out, std::size_t crop) noexcept -> Tap
    {
        // 64 bits also where size_t has 32 (the Raspberry Pi): (2 x 223 + 1) x 288 x 65536 needs 34.
        const auto numerator = static_cast<std::int64_t>((2ULL * index + 1ULL) * static_cast<std::uint64_t>(crop) * 65536ULL);
        std::int64_t position = numerator / static_cast<std::int64_t>(2ULL * out) - 32768;
        position = std::max<std::int64_t>(position, 0);
        auto first = static_cast<std::size_t>(position >> 16);
        const auto fraction = static_cast<std::uint64_t>(position & 0xFFFF);
        const std::size_t second = std::min(first + 1U, crop - 1U);
        first = std::min(first, crop - 1U);
        return Tap { first, second, fraction };
    }

} // namespace

auto center_crop(const Rgb8View& source, std::size_t out_width, std::size_t out_height) noexcept -> Crop
{
    Crop crop;
    if (source.width == 0U || source.height == 0U || out_width == 0U || out_height == 0U) {
        return crop;
    }
    const std::uint64_t width = source.width;
    const std::uint64_t height = source.height;
    if (width * out_height >= height * out_width) {
        crop.height = source.height;
        crop.width = std::max<std::size_t>(1U, static_cast<std::size_t>(height * out_width / out_height));
    } else {
        crop.width = source.width;
        crop.height = std::max<std::size_t>(1U, static_cast<std::size_t>(width * out_height / out_width));
    }
    crop.left = (source.width - crop.width) / 2U;
    crop.top = (source.height - crop.height) / 2U;
    return crop;
}

auto center_crop_resize(const Rgb8View& source, std::size_t out_width, std::size_t out_height, Span<std::uint8_t> planes) noexcept -> Status
{
    if (source.pixels == nullptr || source.width == 0U || source.height == 0U || out_width == 0U || out_height == 0U) {
        return make_status(ErrorCode::InvalidArgument, "center_crop_resize: empty image or output");
    }
    if (source.width > kMaxSide || source.height > kMaxSide || out_width > kMaxSide || out_height > kMaxSide) {
        return make_status(ErrorCode::InvalidArgument, "center_crop_resize: a side above 65535 pixels");
    }
    const std::size_t stride = source.stride == 0U ? source.width * 3U : source.stride;
    if (stride < source.width * 3U) {
        return make_status(ErrorCode::InvalidArgument, "center_crop_resize: stride below three bytes per pixel");
    }
    const std::size_t plane = out_width * out_height;
    if (planes.size() != 3U * plane) {
        return make_status(ErrorCode::ShapeMismatch, "center_crop_resize: the output must have 3 x height x width bytes");
    }
    const Crop crop = center_crop(source, out_width, out_height);
    for (std::size_t y = 0; y < out_height; ++y) {
        const Tap row = tap(y, out_height, crop.height);
        const std::uint8_t* upper = source.pixels + (crop.top + row.first) * stride;
        const std::uint8_t* lower = source.pixels + (crop.top + row.second) * stride;
        for (std::size_t x = 0; x < out_width; ++x) {
            const Tap column = tap(x, out_width, crop.width);
            const std::size_t left = (crop.left + column.first) * 3U;
            const std::size_t right = (crop.left + column.second) * 3U;
            for (std::size_t c = 0; c < 3U; ++c) {
                const std::uint64_t top = upper[left + c] * (65536U - column.fraction) + upper[right + c] * column.fraction;
                const std::uint64_t bottom = lower[left + c] * (65536U - column.fraction) + lower[right + c] * column.fraction;
                const std::uint64_t value = (top * (65536U - row.fraction) + bottom * row.fraction + (1ULL << 31U)) >> 32U;
                planes[c * plane + y * out_width + x] = static_cast<std::uint8_t>(value);
            }
        }
    }
    return Status::success();
}

auto pixels_to_float(ConstSpan<std::uint8_t> planes, Span<float> input) noexcept -> Status
{
    if (planes.size() != input.size()) {
        return make_status(ErrorCode::ShapeMismatch, "pixels_to_float: the input of the model has another size");
    }
    for (std::size_t i = 0; i < planes.size(); ++i) {
        input[i] = static_cast<float>(planes[i]);
    }
    return Status::success();
}

} // namespace edgeist::image
