#include "edgeist/platform/psoc_edge/qspi_nor_flash_driver.hpp"

#include <array>
#include <cstring>

#include "edgeist/platform/psoc_edge/psoc_edge_port.h"

namespace edgeist::platform::psoc_edge {

auto QspiNorFlashDriver::init(std::uintptr_t region_start, std::size_t region_bytes) noexcept -> Status
{
    initialized_ = false;
    if (region_start < kMappedBase + kFirstUniformOffset || region_start - kMappedBase > kFlashBytes || region_bytes == 0U
        || region_bytes > kFlashBytes - (region_start - kMappedBase) || (region_start - kMappedBase) % kSectorBytes != 0U
        || region_bytes % (2U * kSectorBytes) != 0U) {
        return make_status(ErrorCode::InvalidArgument, "checkpoint region must be an even number of 256 KiB sectors inside the QSPI flash");
    }
    if (board_qspi_init() != 0) {
        return make_status(ErrorCode::StorageError, "QSPI flash does not get ready");
    }
    flash_offset_ = static_cast<std::uint32_t>(region_start - kMappedBase);
    geometry_ = FlashGeometry {};
    geometry_.base_address = region_start;
    geometry_.size_bytes = region_bytes;
    geometry_.sector_bytes = kSectorBytes;
    geometry_.program_bytes = kProgramBytes;
    geometry_.erased_value = std::byte { 0xFF };
    initialized_ = true;
    return Status::success();
}

auto QspiNorFlashDriver::erase(std::size_t first_sector, std::size_t sector_count) noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "flash driver not initialized");
    }
    const std::size_t sectors = geometry_.size_bytes / geometry_.sector_bytes;
    if (sector_count == 0U || first_sector >= sectors || sector_count > sectors - first_sector) {
        return make_status(ErrorCode::OutOfBounds, "erase range outside the checkpoint region");
    }
    for (std::size_t i = 0; i < sector_count; ++i) {
        const auto offset = static_cast<std::uint32_t>(flash_offset_ + (first_sector + i) * kSectorBytes);
        if (board_qspi_erase_sector(offset) != 0) {
            return make_status(ErrorCode::StorageError, "QSPI sector erase failed");
        }
    }
    return Status::success();
}

auto QspiNorFlashDriver::program(std::size_t offset, ConstByteSpan data) noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "flash driver not initialized");
    }
    if (offset > geometry_.size_bytes || data.size() > geometry_.size_bytes - offset) {
        return make_status(ErrorCode::OutOfBounds, "program range outside the checkpoint region");
    }
    if (offset % kProgramBytes != 0U || data.size() % kProgramBytes != 0U) {
        return make_status(ErrorCode::InvalidArgument, "programmed in whole 16-byte units");
    }
    // The data may lie in the flash itself (the factory image of the assets), which cannot be read
    // while the flash programs: copy through a small buffer in RAM.
    std::array<std::uint8_t, 256> chunk {};
    for (std::size_t done = 0; done < data.size();) {
        const std::size_t length = data.size() - done < chunk.size() ? data.size() - done : chunk.size();
        std::memcpy(chunk.data(), data.data() + done, length);
        if (board_qspi_program(static_cast<std::uint32_t>(flash_offset_ + offset + done), chunk.data(), static_cast<std::uint32_t>(length)) != 0) {
            return make_status(ErrorCode::StorageError, "QSPI program failed");
        }
        done += length;
    }
    return Status::success();
}

auto QspiNorFlashDriver::read(std::size_t offset, ByteSpan destination) const noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "flash driver not initialized");
    }
    if (offset > geometry_.size_bytes || destination.size() > geometry_.size_bytes - offset) {
        return make_status(ErrorCode::OutOfBounds, "read range outside the checkpoint region");
    }
    std::memcpy(destination.data(), reinterpret_cast<const void*>(geometry_.base_address + offset), destination.size());
    return Status::success();
}

auto QspiNorFlashDriver::mapped(std::size_t offset, std::size_t bytes) const noexcept -> const std::byte*
{
    if (!initialized_ || offset > geometry_.size_bytes || bytes > geometry_.size_bytes - offset) {
        return nullptr;
    }
    return reinterpret_cast<const std::byte*>(geometry_.base_address + offset);
}

} // namespace edgeist::platform::psoc_edge
