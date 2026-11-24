#include "edgeist/platform/stm32f2/flash_driver.hpp"

#include <cstring>

#include "edgeist/platform/stm32f2/flash_layout.hpp"
#include "stm32f2xx_hal.h"

namespace edgeist::platform::stm32f2 {

namespace {

    [[nodiscard]] auto device_layout() noexcept -> FlashLayout
    {
        const std::uint32_t kib = *reinterpret_cast<const volatile std::uint16_t*>(FLASHSIZE_BASE);
        return FlashLayout { FLASH_BASE, kib * 1024U };
    }

    // Reads after an erase or a program must see the flash, not what the data cache of the ART
    // accelerator still holds for these addresses. The Cortex-M3 itself has no data cache.
    auto invalidate_caches() noexcept -> void
    {
        const bool enabled = READ_BIT(FLASH->ACR, FLASH_ACR_DCEN) != 0U;
        __HAL_FLASH_DATA_CACHE_DISABLE();
        __HAL_FLASH_DATA_CACHE_RESET();
        if (enabled) {
            __HAL_FLASH_DATA_CACHE_ENABLE();
        }
    }

    constexpr std::uint32_t kAllErrors = FLASH_FLAG_OPERR | FLASH_FLAG_WRPERR | FLASH_FLAG_PGAERR | FLASH_FLAG_PGPERR | FLASH_FLAG_PGSERR;

} // namespace

auto Stm32F2FlashDriver::init(std::uintptr_t region_start, std::size_t region_bytes) noexcept -> Status
{
    initialized_ = false;
    Sector first {};
    std::uint32_t count = 0;
    if (region_start > 0xFFFFFFFFU || region_bytes > 0xFFFFFFFFU
        || !region_sectors(device_layout(), static_cast<std::uint32_t>(region_start), static_cast<std::uint32_t>(region_bytes), first, count)) {
        return make_status(ErrorCode::InvalidArgument, "checkpoint region must be whole flash sectors of one size");
    }
    geometry_ = FlashGeometry {};
    geometry_.base_address = region_start;
    geometry_.size_bytes = region_bytes;
    geometry_.sector_bytes = first.bytes;
    geometry_.program_bytes = kWordBytes;
    geometry_.erased_value = std::byte { 0xFF };
    first_hal_sector_ = first.number;
    initialized_ = true;
    return Status::success();
}

auto Stm32F2FlashDriver::erase(std::size_t first_sector, std::size_t sector_count) noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "flash driver not initialized");
    }
    const std::size_t sectors = geometry_.size_bytes / geometry_.sector_bytes;
    if (sector_count == 0U || first_sector >= sectors || sector_count > sectors - first_sector) {
        return make_status(ErrorCode::OutOfBounds, "erase range outside the checkpoint region");
    }
    if (HAL_FLASH_Unlock() != HAL_OK) {
        return make_status(ErrorCode::StorageError, "flash unlock failed");
    }
    __HAL_FLASH_CLEAR_FLAG(kAllErrors);
    FLASH_EraseInitTypeDef request {};
    request.TypeErase = FLASH_TYPEERASE_SECTORS;
    request.Sector = first_hal_sector_ + static_cast<std::uint32_t>(first_sector);
    request.NbSectors = static_cast<std::uint32_t>(sector_count);
    request.VoltageRange = FLASH_VOLTAGE_RANGE_3;
    std::uint32_t failed_sector = 0;
    const bool ok = HAL_FLASHEx_Erase(&request, &failed_sector) == HAL_OK;
    (void)HAL_FLASH_Lock();
    invalidate_caches();
    return ok ? Status::success() : make_status(ErrorCode::StorageError, "flash sector erase failed");
}

auto Stm32F2FlashDriver::program(std::size_t offset, ConstByteSpan data) noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "flash driver not initialized");
    }
    if (offset > geometry_.size_bytes || data.size() > geometry_.size_bytes - offset) {
        return make_status(ErrorCode::OutOfBounds, "program range outside the checkpoint region");
    }
    if (offset % kWordBytes != 0U || data.size() % kWordBytes != 0U) {
        return make_status(ErrorCode::InvalidArgument, "flash is programmed in whole words (4 bytes)");
    }
    if (HAL_FLASH_Unlock() != HAL_OK) {
        return make_status(ErrorCode::StorageError, "flash unlock failed");
    }
    __HAL_FLASH_CLEAR_FLAG(kAllErrors);
    Status status = Status::success();
    for (std::size_t done = 0; done < data.size() && status.ok(); done += kWordBytes) {
        std::uint32_t word = 0;
        std::memcpy(&word, data.data() + done, kWordBytes);
        const auto address = static_cast<std::uint32_t>(geometry_.base_address + offset + done);
        if (HAL_FLASH_Program(FLASH_TYPEPROGRAM_WORD, address, word) != HAL_OK) {
            status = make_status(ErrorCode::StorageError, "flash word programming failed");
        }
    }
    (void)HAL_FLASH_Lock();
    invalidate_caches();
    return status;
}

auto Stm32F2FlashDriver::read(std::size_t offset, ByteSpan destination) const noexcept -> Status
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

auto Stm32F2FlashDriver::mapped(std::size_t offset, std::size_t bytes) const noexcept -> const std::byte*
{
    if (!initialized_ || offset > geometry_.size_bytes || bytes > geometry_.size_bytes - offset) {
        return nullptr;
    }
    return reinterpret_cast<const std::byte*>(geometry_.base_address + offset);
}

} // namespace edgeist::platform::stm32f2
