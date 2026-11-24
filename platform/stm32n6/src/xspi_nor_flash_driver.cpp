#include "edgeist/platform/stm32n6/xspi_nor_flash_driver.hpp"

#include <array>
#include <cstring>

#include "edgeist/platform/stm32n6/nor_port.h"

namespace edgeist::platform::stm32n6 {

auto XspiNorFlashDriver::init(std::uintptr_t region_start, std::size_t region_bytes) noexcept -> Status
{
    initialized_ = false;
    if (region_start < kMappedBase || region_start - kMappedBase > kFlashBytes || region_bytes == 0U
        || region_bytes > kFlashBytes - (region_start - kMappedBase) || (region_start - kMappedBase) % kSectorBytes != 0U
        || region_bytes % (2U * kSectorBytes) != 0U) {
        return make_status(ErrorCode::InvalidArgument, "checkpoint region must be an even number of 4 KiB blocks inside the NOR flash");
    }
    if (board_nor_init() != 0) {
        return make_status(ErrorCode::StorageError, "external NOR flash does not start");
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

auto XspiNorFlashDriver::erase(std::size_t first_sector, std::size_t sector_count) noexcept -> Status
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
        if (board_nor_erase_4k(offset) != 0) {
            return make_status(ErrorCode::StorageError, "NOR block erase failed");
        }
    }
    return Status::success();
}

auto XspiNorFlashDriver::program(std::size_t offset, ConstByteSpan data) noexcept -> Status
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
    // The BSP wants a writable buffer; copy through a small one.
    std::array<std::uint8_t, 256> chunk {};
    for (std::size_t done = 0; done < data.size();) {
        const std::size_t length = data.size() - done < chunk.size() ? data.size() - done : chunk.size();
        std::memcpy(chunk.data(), data.data() + done, length);
        if (board_nor_program(static_cast<std::uint32_t>(flash_offset_ + offset + done), chunk.data(), static_cast<std::uint32_t>(length)) != 0) {
            return make_status(ErrorCode::StorageError, "NOR program failed");
        }
        done += length;
    }
    return Status::success();
}

auto XspiNorFlashDriver::read(std::size_t offset, ByteSpan destination) const noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "flash driver not initialized");
    }
    if (offset > geometry_.size_bytes || destination.size() > geometry_.size_bytes - offset) {
        return make_status(ErrorCode::OutOfBounds, "read range outside the checkpoint region");
    }
    if (board_nor_read(static_cast<std::uint32_t>(flash_offset_ + offset), reinterpret_cast<std::uint8_t*>(destination.data()),
            static_cast<std::uint32_t>(destination.size()))
        != 0) {
        return make_status(ErrorCode::StorageError, "NOR read failed");
    }
    return Status::success();
}

auto XspiNorFlashDriver::mapped(std::size_t offset, std::size_t bytes) const noexcept -> const std::byte*
{
    (void)offset;
    (void)bytes;
    return nullptr; // the flash runs in indirect mode while the firmware writes checkpoints
}

} // namespace edgeist::platform::stm32n6
