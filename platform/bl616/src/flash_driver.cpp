#include "edgeist/platform/bl616/flash_driver.hpp"

#include <array>
#include <cstring>

#include "edgeist/platform/bl616/bl616_port.h"
#include "edgeist/platform/bl616/flash_layout.hpp"

namespace edgeist::platform::bl616 {

namespace {

    // Data are programmed from a buffer in RAM: while the flash controller programs, the flash is not
    // readable, so the data must not come from the XIP window (a checkpoint can be written from the
    // factory image in flash). 256 bytes: one page of the flash.
    constexpr std::size_t kChunkBytes = 256U;

} // namespace

auto Bl616FlashDriver::init(std::uintptr_t region_start, std::size_t region_bytes) noexcept -> Status
{
    initialized_ = false;
    if (region_start == 0U || region_bytes == 0U) {
        return make_status(ErrorCode::InvalidArgument, "no checkpoint region: the linker script reserves none");
    }
    const XipMapping mapping { bl616_port_flash_image_offset(), bl616_port_flash_bytes() };
    if (region_start > 0xFFFFFFFFU || region_bytes > 0xFFFFFFFFU
        || !region_valid(mapping, static_cast<std::uint32_t>(region_start), static_cast<std::uint32_t>(region_bytes))) {
        return make_status(ErrorCode::InvalidArgument, "checkpoint region must be whole 4 KiB sectors of the flash in the XIP window");
    }
    geometry_ = FlashGeometry {};
    geometry_.base_address = region_start;
    geometry_.size_bytes = region_bytes;
    geometry_.sector_bytes = kSectorBytes;
    geometry_.program_bytes = kProgramBytes;
    geometry_.erased_value = std::byte { 0xFF };
    flash_offset_ = flash_offset_of(mapping, static_cast<std::uint32_t>(region_start));
    initialized_ = true;
    return Status::success();
}

auto Bl616FlashDriver::in_range(std::size_t offset, std::size_t bytes) const noexcept -> bool
{
    return offset <= geometry_.size_bytes && bytes <= geometry_.size_bytes - offset;
}

auto Bl616FlashDriver::erase(std::size_t first_sector, std::size_t sector_count) noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "flash driver not initialized");
    }
    const std::size_t sectors = geometry_.size_bytes / kSectorBytes;
    if (first_sector > sectors || sector_count > sectors - first_sector) {
        return make_status(ErrorCode::OutOfBounds, "erase beyond the checkpoint region");
    }
    if (sector_count == 0U) {
        return Status::success();
    }
    const auto offset = static_cast<std::uint32_t>(flash_offset_ + first_sector * kSectorBytes);
    const auto bytes = static_cast<std::uint32_t>(sector_count * kSectorBytes);
    if (bl616_port_flash_erase(offset, bytes) != 0) {
        return make_status(ErrorCode::StorageError, "flash erase failed");
    }
    return Status::success();
}

auto Bl616FlashDriver::program(std::size_t offset, ConstByteSpan data) noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "flash driver not initialized");
    }
    if (offset % kProgramBytes != 0U || data.size() % kProgramBytes != 0U) {
        return make_status(ErrorCode::InvalidArgument, "flash program offset and length must be multiples of 4 bytes");
    }
    if (!in_range(offset, data.size())) {
        return make_status(ErrorCode::OutOfBounds, "program beyond the checkpoint region");
    }
    std::array<std::uint8_t, kChunkBytes> chunk {};
    for (std::size_t done = 0; done < data.size();) {
        // Chunks end on page boundaries of the flash, so no program command crosses one.
        const std::size_t target = flash_offset_ + offset + done;
        const std::size_t page_left = kChunkBytes - target % kChunkBytes;
        const std::size_t bytes = data.size() - done < page_left ? data.size() - done : page_left;
        std::memcpy(chunk.data(), data.data() + done, bytes);
        if (bl616_port_flash_program(static_cast<std::uint32_t>(target), chunk.data(), static_cast<std::uint32_t>(bytes)) != 0) {
            return make_status(ErrorCode::StorageError, "flash program failed");
        }
        done += bytes;
    }
    return Status::success();
}

auto Bl616FlashDriver::read(std::size_t offset, ByteSpan destination) const noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "flash driver not initialized");
    }
    if (!in_range(offset, destination.size())) {
        return make_status(ErrorCode::OutOfBounds, "read beyond the checkpoint region");
    }
    if (!destination.empty()) {
        std::memcpy(destination.data(), reinterpret_cast<const std::byte*>(geometry_.base_address) + offset, destination.size());
    }
    return Status::success();
}

auto Bl616FlashDriver::mapped(std::size_t offset, std::size_t bytes) const noexcept -> const std::byte*
{
    if (!initialized_ || !in_range(offset, bytes)) {
        return nullptr;
    }
    return reinterpret_cast<const std::byte*>(geometry_.base_address) + offset;
}

} // namespace edgeist::platform::bl616
