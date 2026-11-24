#include "edgeist/platform/linux/flash_driver.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace edgeist::platform::linux_os {

namespace {

    // The line of /proc/self/maps whose mapping holds [start, start + bytes): the file and the offset
    // of `start` in it. false if there is none or it is not a shared mapping of a file.
    auto find_mapping(std::uintptr_t start, std::size_t bytes, char* path, std::size_t path_size, long long& offset) noexcept -> bool
    {
        std::FILE* maps = std::fopen("/proc/self/maps", "re");
        if (maps == nullptr) {
            return false;
        }
        std::array<char, 768> line {};
        bool found = false;
        while (!found && std::fgets(line.data(), static_cast<int>(line.size()), maps) != nullptr) {
            std::uintmax_t first = 0U;
            std::uintmax_t last = 0U;
            std::uintmax_t file_offset = 0U;
            char permissions[8] = {};
            int name_at = 0;
            if (std::sscanf(line.data(), "%jx-%jx %7s %jx %*s %*s %n", &first, &last, permissions, &file_offset, &name_at) < 4) {
                continue;
            }
            if (start < first || start >= last || bytes > last - start) {
                continue;
            }
            found = true;
            const char* name = line.data() + name_at;
            const std::size_t length = std::strcspn(name, "\n");
            if (permissions[3] != 's' || name[0] != '/' || length == 0U || length >= path_size) {
                std::fclose(maps);
                return false;
            }
            std::memcpy(path, name, length);
            path[length] = '\0';
            offset = static_cast<long long>(file_offset + (start - first));
        }
        std::fclose(maps);
        return found;
    }

} // namespace

LinuxFlashDriver::~LinuxFlashDriver()
{
    if (fd_ >= 0) {
        ::close(fd_);
    }
}

auto LinuxFlashDriver::init(std::uintptr_t region_start, std::size_t region_bytes) noexcept -> Status
{
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    mapped_ = nullptr;
    path_[0] = '\0';
    if (region_start == 0U || region_bytes == 0U) {
        return make_status(ErrorCode::InvalidArgument, "no checkpoint region: the board has no storage file (board_storage_region())");
    }
    if (region_bytes % kSectorBytes != 0U) {
        return make_status(ErrorCode::InvalidArgument, "checkpoint region must consist of whole 4 KiB sectors");
    }
    long long offset = 0;
    if (!find_mapping(region_start, region_bytes, path_, sizeof(path_), offset)) {
        path_[0] = '\0';
        return make_status(ErrorCode::InvalidArgument, "checkpoint region is not one shared mapping of a file");
    }
    fd_ = ::open(path_, O_RDWR | O_CLOEXEC);
    struct stat status {};
    if (fd_ < 0 || ::fstat(fd_, &status) != 0 || !S_ISREG(status.st_mode)
        || static_cast<unsigned long long>(status.st_size) < static_cast<unsigned long long>(offset) + region_bytes) {
        return make_status(ErrorCode::StorageError, "the storage file of the checkpoints cannot be opened for writing");
    }
    geometry_ = FlashGeometry { 0U, region_bytes, kSectorBytes, kProgramBytes, std::byte { 0xFF } };
    mapped_ = reinterpret_cast<const std::byte*>(region_start);
    file_offset_ = offset;
    return Status::success();
}

auto LinuxFlashDriver::in_range(std::size_t offset, std::size_t bytes) const noexcept -> bool
{
    return offset <= geometry_.size_bytes && bytes <= geometry_.size_bytes - offset;
}

auto LinuxFlashDriver::write_through(std::size_t offset, const std::byte* data, std::size_t bytes) noexcept -> bool
{
    std::size_t done = 0U;
    while (done < bytes) {
        const ssize_t written = ::pwrite(fd_, data + done, bytes - done, static_cast<off_t>(file_offset_ + static_cast<long long>(offset + done)));
        if (written <= 0) {
            return false;
        }
        done += static_cast<std::size_t>(written);
    }
    return true;
}

auto LinuxFlashDriver::erase(std::size_t first_sector, std::size_t sector_count) noexcept -> Status
{
    if (fd_ < 0) {
        return make_status(ErrorCode::NotInitialized, "flash driver not initialized");
    }
    const std::size_t sectors = geometry_.size_bytes / kSectorBytes;
    if (first_sector > sectors || sector_count > sectors - first_sector) {
        return make_status(ErrorCode::OutOfBounds, "erase beyond the checkpoint region");
    }
    static const auto erased = [] {
        std::array<std::byte, kSectorBytes> sector {};
        sector.fill(std::byte { 0xFF });
        return sector;
    }();
    for (std::size_t k = 0; k < sector_count; ++k) {
        if (!write_through((first_sector + k) * kSectorBytes, erased.data(), erased.size())) {
            return make_status(ErrorCode::StorageError, "erasing the storage file failed");
        }
    }
    if (sector_count > 0U && ::fdatasync(fd_) != 0) {
        return make_status(ErrorCode::StorageError, "erasing the storage file failed");
    }
    return Status::success();
}

auto LinuxFlashDriver::program(std::size_t offset, ConstByteSpan data) noexcept -> Status
{
    if (fd_ < 0) {
        return make_status(ErrorCode::NotInitialized, "flash driver not initialized");
    }
    if (offset % kProgramBytes != 0U || data.size() % kProgramBytes != 0U) {
        return make_status(ErrorCode::InvalidArgument, "flash program offset and length must be multiples of 4 bytes");
    }
    if (!in_range(offset, data.size())) {
        return make_status(ErrorCode::OutOfBounds, "program beyond the checkpoint region");
    }
    // NOR flash clears bits only: what is stored becomes stored & data. In pieces of one sector, so
    // that data may come from the mapped region itself.
    std::array<std::byte, kSectorBytes> piece {};
    for (std::size_t done = 0; done < data.size(); done += piece.size()) {
        const std::size_t bytes = std::min(piece.size(), data.size() - done);
        for (std::size_t i = 0; i < bytes; ++i) {
            piece[i] = mapped_[offset + done + i] & data[done + i];
        }
        if (!write_through(offset + done, piece.data(), bytes)) {
            return make_status(ErrorCode::StorageError, "programming the storage file failed");
        }
    }
    if (!data.empty() && ::fdatasync(fd_) != 0) {
        return make_status(ErrorCode::StorageError, "programming the storage file failed");
    }
    return Status::success();
}

auto LinuxFlashDriver::read(std::size_t offset, ByteSpan destination) const noexcept -> Status
{
    if (fd_ < 0) {
        return make_status(ErrorCode::NotInitialized, "flash driver not initialized");
    }
    if (!in_range(offset, destination.size())) {
        return make_status(ErrorCode::OutOfBounds, "read beyond the checkpoint region");
    }
    if (!destination.empty()) {
        std::memcpy(destination.data(), mapped_ + offset, destination.size());
    }
    return Status::success();
}

auto LinuxFlashDriver::mapped(std::size_t offset, std::size_t bytes) const noexcept -> const std::byte*
{
    if (fd_ < 0 || !in_range(offset, bytes)) {
        return nullptr;
    }
    return mapped_ + offset;
}

} // namespace edgeist::platform::linux_os
