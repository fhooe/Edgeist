#pragma once

// Reader for the dataset files written by nmcm_packer: a sequence of records, each
// 784 little-endian float32 pixel values followed by one uint8 label (3137 bytes).

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "edgeist/edgeist.hpp"

namespace edgeist::desktop {

inline constexpr std::size_t kMnistPixels = 28U * 28U;
inline constexpr std::size_t kMnistRecordBytes = kMnistPixels * sizeof(float) + 1U;

class MnistDataset {
public:
    // Reads the whole file. A missing file, an empty file or a file whose size is not a
    // whole number of records is an error; `error` then says what is wrong.
    [[nodiscard]] auto load(const std::string& path, std::string& error) -> Status;

    [[nodiscard]] auto size() const noexcept -> std::size_t { return labels_.size(); }
    [[nodiscard]] auto image(std::size_t index) const noexcept -> ConstSpan<float>
    {
        return ConstSpan<float>(pixels_.data() + index * kMnistPixels, kMnistPixels);
    }
    [[nodiscard]] auto label(std::size_t index) const noexcept -> std::uint8_t { return labels_[index]; }

private:
    std::vector<float> pixels_;
    std::vector<std::uint8_t> labels_;
};

} // namespace edgeist::desktop
