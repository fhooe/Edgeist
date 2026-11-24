#pragma once

// Images as the input of a model: what a camera board does with a frame before the model sees it
// (boards/common/app/app_camera.cpp, examples/camera/classify.cpp).
//
// A camera model takes the pixels of an image as 3 x H x W values 0..255, the colour planes R, G and
// B one after the other (the layout of the model input, channel-major); its first layer holds the
// normalisation of the network (examples/camera/make_models.py). center_crop_resize() makes that
// input from a frame of any size: it cuts the largest centred rectangle of the model's aspect ratio
// and scales it bilinearly. It computes in integers only (16.16 fixed point, rounded half up), so the
// PC, every board and the Python reference of make_models.py give the same bytes for the same frame.
//
// A float model takes the pixel values as floats (pixels_to_float()); an int8 model takes the
// bytes themselves (ModelRuntime::inference_u8).

#include <cstddef>
#include <cstdint>

#include "edgeist/runtime/span.hpp"
#include "edgeist/runtime/status.hpp"

namespace edgeist::image {

// An 8-bit RGB image: rows from the top, three bytes per pixel (R, G, B), `stride` bytes from one
// row to the next (0: width * 3).
struct Rgb8View {
    const std::uint8_t* pixels { nullptr };
    std::size_t width { 0 };
    std::size_t height { 0 };
    std::size_t stride { 0 };
};

// The rectangle of `source` that center_crop_resize() uses for an output of out_width x out_height.
struct Crop {
    std::size_t left { 0 };
    std::size_t top { 0 };
    std::size_t width { 0 };
    std::size_t height { 0 };
};
[[nodiscard]] auto center_crop(const Rgb8View& source, std::size_t out_width, std::size_t out_height) noexcept -> Crop;

// Writes the planes of the model input (3 x out_height x out_width bytes) from the centred crop of
// `source` (center_crop()), scaled bilinearly. The position of output pixel x in the crop is
// (x + 1/2) * crop / out - 1/2 (the centres of the pixels line up, as in PIL and OpenCV), clamped to
// the crop (a smaller crop is scaled up the same way). InvalidArgument for an empty image or output,
// a stride below width * 3 or sizes above 65535; ShapeMismatch if `planes` does not have
// 3 * out_width * out_height bytes.
[[nodiscard]] auto center_crop_resize(const Rgb8View& source, std::size_t out_width, std::size_t out_height, Span<std::uint8_t> planes) noexcept
    -> Status;

// The pixel values as floats, for a float camera model: input[i] = planes[i]. ShapeMismatch if the
// sizes differ.
[[nodiscard]] auto pixels_to_float(ConstSpan<std::uint8_t> planes, Span<float> input) noexcept -> Status;

} // namespace edgeist::image
