#include "edgeist/platform/stm32h5/flash_driver.hpp"

#include <array>
#include <cstring>

#include "edgeist/platform/stm32h5/flash_layout.hpp"
#include "stm32h5xx_hal.h"

namespace edgeist::platform::stm32h5 {

namespace {

    volatile std::uint32_t g_ecc_errors = 0;

    [[nodiscard]] auto device_layout() noexcept -> FlashLayout
    {
        // FLASH_BANK_SIZE reads the flash size register of the chip, so this is not a constant expression.
        return FlashLayout { FLASH_BASE, FLASH_BANK_SIZE, FLASH_SECTOR_SIZE, FLASH_SECTOR_NB };
    }

    // With the SWAP_BANK option bit set, bank 2 is mapped at the lower addresses.
    [[nodiscard]] auto hal_bank(bool second_bank) noexcept -> std::uint32_t
    {
        const bool swapped = READ_BIT(FLASH->OPTSR_CUR, FLASH_OPTSR_SWAP_BANK) != 0U;
        return (second_bank != swapped) ? FLASH_BANK_2 : FLASH_BANK_1;
    }

    // Flash is read through the instruction cache as well; drop what it holds for the area just changed.
    auto invalidate_cache() noexcept -> void
    {
#if defined(HAL_ICACHE_MODULE_ENABLED)
        if (HAL_ICACHE_IsEnabled() != 0U) {
            (void)HAL_ICACHE_Invalidate();
        }
#endif
    }

} // namespace

auto Stm32H5FlashDriver::init(std::uintptr_t region_start, std::size_t region_bytes) noexcept -> Status
{
    initialized_ = false;
    const auto layout = device_layout();
    if (region_start > 0xFFFFFFFFU || region_bytes > 0xFFFFFFFFU
        || !region_valid(layout, static_cast<std::uint32_t>(region_start), static_cast<std::uint32_t>(region_bytes))) {
        return make_status(ErrorCode::InvalidArgument, "checkpoint region must be sector aligned and inside the user flash");
    }
    geometry_ = FlashGeometry {};
    geometry_.base_address = region_start;
    geometry_.size_bytes = region_bytes;
    geometry_.sector_bytes = layout.sector_bytes;
    geometry_.program_bytes = kQuadWordBytes;
    geometry_.erased_value = std::byte { 0xFF };
    g_ecc_errors = 0;
    initialized_ = true;
    return Status::success();
}

auto Stm32H5FlashDriver::erase(std::size_t first_sector, std::size_t sector_count) noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "flash driver not initialized");
    }
    const std::size_t sectors = geometry_.size_bytes / geometry_.sector_bytes;
    if (sector_count == 0U || first_sector >= sectors || sector_count > sectors - first_sector) {
        return make_status(ErrorCode::OutOfBounds, "erase range outside the checkpoint region");
    }
    std::array<EraseRun, 2> runs {};
    const auto address = static_cast<std::uint32_t>(geometry_.base_address + first_sector * geometry_.sector_bytes);
    const auto run_count = plan_erase(device_layout(), address, static_cast<std::uint32_t>(sector_count), runs);
    if (run_count == 0U) {
        return make_status(ErrorCode::OutOfBounds, "erase range outside the user flash");
    }
    if (HAL_FLASH_Unlock() != HAL_OK) {
        return make_status(ErrorCode::StorageError, "flash unlock failed");
    }
    __HAL_FLASH_CLEAR_FLAG(FLASH_FLAG_ALL_ERRORS);
    Status status = Status::success();
    for (std::size_t i = 0; i < run_count && status.ok(); ++i) {
        FLASH_EraseInitTypeDef request {};
        request.TypeErase = FLASH_TYPEERASE_SECTORS;
        request.Banks = hal_bank(runs[i].second_bank);
        request.Sector = runs[i].first_sector;
        request.NbSectors = runs[i].count;
        std::uint32_t failed_sector = 0;
        if (HAL_FLASHEx_Erase(&request, &failed_sector) != HAL_OK) {
            status = make_status(ErrorCode::StorageError, "flash sector erase failed");
        }
    }
    (void)HAL_FLASH_Lock();
    invalidate_cache();
    return status;
}

auto Stm32H5FlashDriver::program(std::size_t offset, ConstByteSpan data) noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "flash driver not initialized");
    }
    if (offset > geometry_.size_bytes || data.size() > geometry_.size_bytes - offset) {
        return make_status(ErrorCode::OutOfBounds, "program range outside the checkpoint region");
    }
    if (offset % kQuadWordBytes != 0U || data.size() % kQuadWordBytes != 0U) {
        return make_status(ErrorCode::InvalidArgument, "flash is programmed in whole quad-words (16 bytes)");
    }
    if (HAL_FLASH_Unlock() != HAL_OK) {
        return make_status(ErrorCode::StorageError, "flash unlock failed");
    }
    __HAL_FLASH_CLEAR_FLAG(FLASH_FLAG_ALL_ERRORS);
    Status status = Status::success();
    for (std::size_t done = 0; done < data.size() && status.ok(); done += kQuadWordBytes) {
        // The HAL reads the source as four 32-bit words: give it an aligned copy.
        alignas(4) std::array<std::uint32_t, 4> quad_word {};
        std::memcpy(quad_word.data(), data.data() + done, kQuadWordBytes);
        const auto address = static_cast<std::uint32_t>(geometry_.base_address + offset + done);
        if (HAL_FLASH_Program(FLASH_TYPEPROGRAM_QUADWORD, address, reinterpret_cast<std::uint32_t>(quad_word.data())) != HAL_OK) {
            status = make_status(ErrorCode::StorageError, "flash quad-word programming failed");
        }
    }
    (void)HAL_FLASH_Lock();
    invalidate_cache();
    return status;
}

auto Stm32H5FlashDriver::read(std::size_t offset, ByteSpan destination) const noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "flash driver not initialized");
    }
    if (offset > geometry_.size_bytes || destination.size() > geometry_.size_bytes - offset) {
        return make_status(ErrorCode::OutOfBounds, "read range outside the checkpoint region");
    }
    const std::uint32_t errors_before = g_ecc_errors;
    std::memcpy(destination.data(), reinterpret_cast<const void*>(geometry_.base_address + offset), destination.size());
    if (g_ecc_errors != errors_before) {
        // The data cannot be trusted; the caller's CRC check would say the same.
        return make_status(ErrorCode::StorageError, "flash ECC error while reading (interrupted programming?)");
    }
    return Status::success();
}

auto Stm32H5FlashDriver::mapped(std::size_t offset, std::size_t bytes) const noexcept -> const std::byte*
{
    if (!initialized_ || offset > geometry_.size_bytes || bytes > geometry_.size_bytes - offset) {
        return nullptr;
    }
    return reinterpret_cast<const std::byte*>(geometry_.base_address + offset);
}

auto Stm32H5FlashDriver::ecc_errors() const noexcept -> std::uint32_t
{
    return g_ecc_errors;
}

} // namespace edgeist::platform::stm32h5

extern "C" int stm32h5_flash_nmi_handler(void)
{
    if (READ_BIT(FLASH->ECCDETR, FLASH_ECCR_ECCD) == 0U) {
        return 0;
    }
    edgeist::platform::stm32h5::g_ecc_errors = edgeist::platform::stm32h5::g_ecc_errors + 1U;
    // Same sequence as HAL_FLASHEx_ECCD_IRQHandler(): writing 1 clears the flag and the recorded address.
    SET_BIT(FLASH->ECCDETR, FLASH_ECCR_ECCD);
    return 1;
}
