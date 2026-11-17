#pragma once

// Address arithmetic for the STM32H5 user flash: two banks of equal size, each a
// run of equally sized sectors, erased sector by sector and programmed in
// quad-words (128 bit). Pure functions, so they can be tested on the host; the
// values for a concrete chip come from the HAL headers (see flash_driver.cpp).

#include <array>
#include <cstddef>
#include <cstdint>

namespace edgeist::platform::stm32h5 {

inline constexpr std::size_t kQuadWordBytes = 16; // FLASH_TYPEPROGRAM_QUADWORD programs 128 bits

struct FlashLayout {
    std::uint32_t base { 0 };             // FLASH_BASE
    std::uint32_t bank_bytes { 0 };       // FLASH_BANK_SIZE
    std::uint32_t sector_bytes { 0 };     // FLASH_SECTOR_SIZE
    std::uint32_t sectors_per_bank { 0 }; // FLASH_SECTOR_NB
};

// Sectors [first_sector, first_sector + count) of one bank. `second_bank` is false for the
// bank mapped at the lower addresses, true for the one above it.
struct EraseRun {
    bool second_bank { false };
    std::uint32_t first_sector { 0 };
    std::uint32_t count { 0 };
};

[[nodiscard]] constexpr auto layout_valid(const FlashLayout& layout) noexcept -> bool
{
    return layout.sector_bytes != 0U && layout.sectors_per_bank != 0U && layout.bank_bytes / layout.sector_bytes == layout.sectors_per_bank
        && layout.bank_bytes % layout.sector_bytes == 0U && layout.sector_bytes % kQuadWordBytes == 0U;
}

// True if [address, address + bytes) lies inside the two banks and starts and ends on sector boundaries.
[[nodiscard]] constexpr auto region_valid(const FlashLayout& layout, std::uint32_t address, std::uint32_t bytes) noexcept -> bool
{
    if (!layout_valid(layout) || bytes == 0U || address < layout.base) {
        return false;
    }
    const std::uint64_t offset = static_cast<std::uint64_t>(address) - layout.base;
    return offset % layout.sector_bytes == 0U && bytes % layout.sector_bytes == 0U && offset + bytes <= 2ULL * layout.bank_bytes;
}

// Splits `sector_count` sectors starting at `address` into one erase request per bank.
// Returns the number of runs (1 or 2), or 0 if the range is not valid.
[[nodiscard]] constexpr auto plan_erase(const FlashLayout& layout, std::uint32_t address, std::uint32_t sector_count,
    std::array<EraseRun, 2>& runs) noexcept -> std::size_t
{
    if (sector_count == 0U || sector_count > 2U * layout.sectors_per_bank || !region_valid(layout, address, sector_count * layout.sector_bytes)) {
        return 0;
    }
    const std::uint32_t first = (address - layout.base) / layout.sector_bytes; // 0 .. 2 * sectors_per_bank - 1
    std::size_t used = 0;
    if (first < layout.sectors_per_bank) {
        const std::uint32_t in_first_bank = sector_count < layout.sectors_per_bank - first ? sector_count : layout.sectors_per_bank - first;
        runs[used++] = EraseRun { false, first, in_first_bank };
        if (in_first_bank < sector_count) {
            runs[used++] = EraseRun { true, 0U, sector_count - in_first_bank };
        }
    } else {
        runs[used++] = EraseRun { true, first - layout.sectors_per_bank, sector_count };
    }
    return used;
}

} // namespace edgeist::platform::stm32h5
