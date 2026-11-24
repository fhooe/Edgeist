// edgeist::image (edgeist/runtime/image.hpp): the crop and scaling of a camera frame into the input of a
// camera model. The results are bytes the Python reference of examples/camera/make_models.py
// (crop_resize) computes as well: the hashes below are its output for the same pseudo-random images,
// so the PC, the boards and the exporter see the same pixels.
#include "test_support.hpp"

#include <cstdint>
#include <vector>

namespace {

using namespace testsupport;
using edgeist::ConstSpan;
using edgeist::Span;
namespace image = edgeist::image;

auto lcg_image(std::size_t width, std::size_t height, std::uint32_t seed) -> std::vector<std::uint8_t>
{
    std::vector<std::uint8_t> pixels(width * height * 3U);
    std::uint32_t x = seed;
    for (auto& value : pixels) {
        x = x * 1664525U + 1013904223U;
        value = static_cast<std::uint8_t>(x >> 24U);
    }
    return pixels;
}

auto fnv1a(const std::vector<std::uint8_t>& bytes) -> std::uint64_t
{
    std::uint64_t hash = 14695981039346656037ULL;
    for (const auto b : bytes) {
        hash = (hash ^ b) * 1099511628211ULL;
    }
    return hash;
}

auto resize(const std::vector<std::uint8_t>& rgb, std::size_t width, std::size_t height, std::size_t out_width, std::size_t out_height)
    -> std::vector<std::uint8_t>
{
    std::vector<std::uint8_t> planes(3U * out_width * out_height);
    EXPECT_OK(image::center_crop_resize(image::Rgb8View { rgb.data(), width, height, 0U }, out_width, out_height, Span<std::uint8_t>(planes.data(), planes.size())));
    return planes;
}

void test_same_bytes_as_the_python_reference()
{
    struct Case {
        std::size_t width, height, out_width, out_height;
        std::uint32_t seed;
        std::uint64_t hash;
    };
    const Case cases[] = {
        { 37, 23, 16, 16, 1, 0xac5025784d4ee1a8ULL }, // landscape: crop 23 x 23 from x = 7, scale down
        { 5, 3, 8, 8, 2, 0x114d409ce150d06eULL }, // scale up
        { 384, 288, 224, 224, 3, 0x679d4315b28243a7ULL }, // the camera frame of the Raspberry Pi Zero W for MobileNet
        { 64, 48, 20, 30, 4, 0x146f18c8bfba7c02ULL }, // portrait output: crop 32 x 48
    };
    for (const auto& c : cases) {
        const auto planes = resize(lcg_image(c.width, c.height, c.seed), c.width, c.height, c.out_width, c.out_height);
        EXPECT_EQ(fnv1a(planes), c.hash);
    }
}

void test_same_size_is_the_identity()
{
    const std::size_t width = 7;
    const std::size_t height = 5;
    const auto rgb = lcg_image(width, height, 9);
    const auto planes = resize(rgb, width, height, width, height);
    for (std::size_t y = 0; y < height; ++y) {
        for (std::size_t x = 0; x < width; ++x) {
            for (std::size_t c = 0; c < 3U; ++c) {
                EXPECT_EQ(planes[c * width * height + y * width + x], rgb[(y * width + x) * 3U + c]);
            }
        }
    }
}

void test_crop_and_constant_colour()
{
    // 8 x 4, output 2 x 2: the crop is the middle 4 x 4.
    const auto crop = image::center_crop(image::Rgb8View { nullptr, 8, 4, 0 }, 2, 2);
    EXPECT_EQ(crop.left, 2U);
    EXPECT_EQ(crop.top, 0U);
    EXPECT_EQ(crop.width, 4U);
    EXPECT_EQ(crop.height, 4U);
    std::vector<std::uint8_t> rgb(8U * 4U * 3U);
    for (std::size_t i = 0; i < 8U * 4U; ++i) {
        rgb[i * 3U] = 10U;
        rgb[i * 3U + 1U] = 200U;
        rgb[i * 3U + 2U] = 255U;
    }
    const auto planes = resize(rgb, 8, 4, 2, 2);
    for (std::size_t i = 0; i < 4U; ++i) {
        EXPECT_EQ(planes[i], 10U);
        EXPECT_EQ(planes[4U + i], 200U);
        EXPECT_EQ(planes[8U + i], 255U);
    }
}

void test_stride()
{
    // The same image with 5 bytes of padding after every row gives the same planes.
    const std::size_t width = 37;
    const std::size_t height = 23;
    const auto rgb = lcg_image(width, height, 1);
    const std::size_t stride = width * 3U + 5U;
    std::vector<std::uint8_t> padded(stride * height, 0xEE);
    for (std::size_t y = 0; y < height; ++y) {
        std::copy_n(rgb.begin() + static_cast<std::ptrdiff_t>(y * width * 3U), width * 3U, padded.begin() + static_cast<std::ptrdiff_t>(y * stride));
    }
    std::vector<std::uint8_t> planes(3U * 16U * 16U);
    EXPECT_OK(image::center_crop_resize(image::Rgb8View { padded.data(), width, height, stride }, 16, 16, Span<std::uint8_t>(planes.data(), planes.size())));
    EXPECT_EQ(fnv1a(planes), 0xac5025784d4ee1a8ULL);
}

void test_errors()
{
    const auto rgb = lcg_image(4, 4, 1);
    std::vector<std::uint8_t> planes(3U * 2U * 2U);
    const Span<std::uint8_t> out(planes.data(), planes.size());
    EXPECT_CODE(image::center_crop_resize(image::Rgb8View { rgb.data(), 4, 4, 0 }, 3, 2, out), edgeist::ErrorCode::ShapeMismatch);
    EXPECT_CODE(image::center_crop_resize(image::Rgb8View { nullptr, 4, 4, 0 }, 2, 2, out), edgeist::ErrorCode::InvalidArgument);
    EXPECT_CODE(image::center_crop_resize(image::Rgb8View { rgb.data(), 0, 4, 0 }, 2, 2, out), edgeist::ErrorCode::InvalidArgument);
    EXPECT_CODE(image::center_crop_resize(image::Rgb8View { rgb.data(), 4, 4, 11 }, 2, 2, out), edgeist::ErrorCode::InvalidArgument);
    std::vector<float> input(planes.size() + 1U);
    EXPECT_CODE(image::pixels_to_float(ConstSpan<std::uint8_t>(planes.data(), planes.size()), Span<float>(input.data(), input.size())),
        edgeist::ErrorCode::ShapeMismatch);
}

void test_pixels_to_float()
{
    const std::vector<std::uint8_t> planes { 0, 1, 127, 128, 255 };
    std::vector<float> input(planes.size());
    EXPECT_OK(image::pixels_to_float(ConstSpan<std::uint8_t>(planes.data(), planes.size()), Span<float>(input.data(), input.size())));
    for (std::size_t i = 0; i < planes.size(); ++i) {
        EXPECT_EQ(input[i], static_cast<float>(planes[i]));
    }
}

} // namespace

int main()
{
    RUN_TEST(test_same_bytes_as_the_python_reference);
    RUN_TEST(test_same_size_is_the_identity);
    RUN_TEST(test_crop_and_constant_colour);
    RUN_TEST(test_stride);
    RUN_TEST(test_errors);
    RUN_TEST(test_pixels_to_float);
    return testsupport::finish("Edgeist image input");
}
