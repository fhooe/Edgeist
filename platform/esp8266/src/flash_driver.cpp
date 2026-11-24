#include "edgeist/platform/esp8266/flash_driver.hpp"

#include "spi_flash.h"

namespace edgeist::platform::esp8266 {

namespace {

    constexpr std::size_t kSectorBytes = SPI_FLASH_SEC_SIZE;
    constexpr std::size_t kProgramBytes = 4U;

} // namespace

auto Esp8266FlashDriver::init(std::uintptr_t region_start, std::size_t region_bytes) noexcept -> Status
{
    initialized_ = false;
    if (region_start == 0U || region_bytes == 0U) {
        return make_status(ErrorCode::InvalidArgument, "no checkpoint region: the board maps no storage partition (partitions.csv)");
    }
    const std::uintptr_t first = spi_flash_cache2phys(reinterpret_cast<const void*>(region_start));
    if (first == SPI_FLASH_CACHE2PHYS_FAIL) {
        return make_status(ErrorCode::InvalidArgument, "checkpoint region is not mapped flash");
    }
    const std::uintptr_t last = spi_flash_cache2phys(reinterpret_cast<const void*>(region_start + region_bytes - 1U));
    if (last != first + region_bytes - 1U) {
        return make_status(ErrorCode::InvalidArgument, "checkpoint region is not mapped in one piece");
    }
    if (first % kSectorBytes != 0U || region_bytes % kSectorBytes != 0U) {
        return make_status(ErrorCode::InvalidArgument, "checkpoint region must consist of whole 4 KiB flash sectors");
    }
    geometry_ = FlashGeometry { first, region_bytes, kSectorBytes, kProgramBytes, std::byte { 0xFF } };
    mapped_ = reinterpret_cast<const std::byte*>(region_start);
    flash_offset_ = first;
    initialized_ = true;
    return Status::success();
}

auto Esp8266FlashDriver::in_range(std::size_t offset, std::size_t bytes) const noexcept -> bool
{
    return offset <= geometry_.size_bytes && bytes <= geometry_.size_bytes - offset;
}

auto Esp8266FlashDriver::erase(std::size_t first_sector, std::size_t sector_count) noexcept -> Status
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
    if (spi_flash_erase_range(flash_offset_ + first_sector * kSectorBytes, sector_count * kSectorBytes) != ESP_OK) {
        return make_status(ErrorCode::StorageError, "flash erase failed");
    }
    return Status::success();
}

auto Esp8266FlashDriver::program(std::size_t offset, ConstByteSpan data) noexcept -> Status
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
    if (data.empty()) {
        return Status::success();
    }
    if (spi_flash_write(flash_offset_ + offset, data.data(), data.size()) != ESP_OK) {
        return make_status(ErrorCode::StorageError, "flash program failed");
    }
    return Status::success();
}

auto Esp8266FlashDriver::read(std::size_t offset, ByteSpan destination) const noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "flash driver not initialized");
    }
    if (!in_range(offset, destination.size())) {
        return make_status(ErrorCode::OutOfBounds, "read beyond the checkpoint region");
    }
    if (!destination.empty() && spi_flash_read(flash_offset_ + offset, destination.data(), destination.size()) != ESP_OK) {
        return make_status(ErrorCode::StorageError, "flash read failed");
    }
    return Status::success();
}

auto Esp8266FlashDriver::mapped(std::size_t offset, std::size_t bytes) const noexcept -> const std::byte*
{
    if (!initialized_ || !in_range(offset, bytes)) {
        return nullptr;
    }
    return mapped_ + offset;
}

} // namespace edgeist::platform::esp8266
