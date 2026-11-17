#include "mnist_dataset.hpp"

#include <bit>
#include <cstring>
#include <fstream>

namespace edgeist::desktop {

auto MnistDataset::load(const std::string& path, std::string& error) -> Status
{
    pixels_.clear();
    labels_.clear();
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "failed to open dataset file: " + path;
        return make_status(ErrorCode::StorageError, "failed to open dataset file");
    }
    in.seekg(0, std::ios::end);
    const auto file_size = static_cast<std::size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    if (file_size == 0U) {
        error = "dataset file is empty: " + path;
        return make_status(ErrorCode::InvalidArgument, "dataset file is empty");
    }
    if (file_size % kMnistRecordBytes != 0U) {
        // The pre-v2 loader stopped silently at a short record; a damaged file must not pass as a smaller dataset.
        error = "truncated record in " + path + ": " + std::to_string(file_size) + " bytes is "
            + std::to_string(file_size / kMnistRecordBytes) + " records of " + std::to_string(kMnistRecordBytes) + " bytes plus "
            + std::to_string(file_size % kMnistRecordBytes) + " stray bytes";
        return make_status(ErrorCode::InvalidArgument, "dataset file ends in a truncated record");
    }

    const auto records = file_size / kMnistRecordBytes;
    pixels_.resize(records * kMnistPixels);
    labels_.resize(records);
    std::vector<char> record(kMnistRecordBytes);
    for (std::size_t r = 0; r < records; ++r) {
        in.read(record.data(), static_cast<std::streamsize>(record.size()));
        if (!in) {
            error = "failed to read record " + std::to_string(r) + " of " + path;
            pixels_.clear();
            labels_.clear();
            return make_status(ErrorCode::StorageError, "failed to read dataset record");
        }
        auto* dst = pixels_.data() + r * kMnistPixels;
        if constexpr (std::endian::native == std::endian::little) {
            std::memcpy(dst, record.data(), kMnistPixels * sizeof(float));
        } else {
            for (std::size_t i = 0; i < kMnistPixels; ++i) {
                std::uint32_t bits = 0;
                for (std::size_t b = 0; b < 4U; ++b) {
                    bits |= static_cast<std::uint32_t>(static_cast<unsigned char>(record[i * 4U + b])) << (8U * b);
                }
                std::memcpy(dst + i, &bits, sizeof(bits));
            }
        }
        labels_[r] = static_cast<std::uint8_t>(record[kMnistPixels * sizeof(float)]);
    }
    return Status::success();
}

} // namespace edgeist::desktop
