#pragma once

// Sector map of the STM32F7 user flash (STM32F76x/F77x, RM0410 section 3.3): sectors of
// different sizes, and two organisations chosen by the option bit nDBANK.
//
//   single bank (nDBANK = 1, the default):  4 x 32 KiB, 1 x 128 KiB, then 256 KiB sectors
//   dual bank   (nDBANK = 0):   per bank    4 x 16 KiB, 1 x  64 KiB, then 128 KiB sectors;
//                                           bank 2 starts in the middle, sectors 12..23
//
// For the 2 MiB devices that is sectors 0..11 (single) or 0..23 (dual). Pure functions, so
// they can be tested on the host; the driver reads size and organisation from the chip.

#include <cstddef>
#include <cstdint>

namespace edgeist::platform::stm32f7 {

inline constexpr std::size_t kWordBytes = 4; // FLASH_TYPEPROGRAM_WORD at 2.7 .. 3.6 V

struct FlashLayout {
    std::uint32_t base { 0 }; // FLASH_BASE (0x08000000, the AXIM mapping)
    std::uint32_t total_bytes { 0 }; // from the flash size register
    bool dual_bank { false }; // FLASH_OPTCR nDBANK == 0
};

// One sector: HAL sector number (FLASH_SECTOR_n), absolute address and size.
struct Sector {
    std::uint32_t number { 0 };
    std::uint32_t address { 0 };
    std::uint32_t bytes { 0 };
};

// The 1 MiB and 2 MiB devices; the sector scheme above fills them exactly.
[[nodiscard]] constexpr auto layout_valid(const FlashLayout& layout) noexcept -> bool
{
    return layout.total_bytes == 0x100000U || layout.total_bytes == 0x200000U;
}

// Sector `index` (0-based, in address order) of the device; false past the end.
[[nodiscard]] constexpr auto sector_by_index(const FlashLayout& layout, std::uint32_t index, Sector& sector) noexcept -> bool
{
    if (!layout_valid(layout)) {
        return false;
    }
    const std::uint32_t unit = layout.dual_bank ? 0x4000U : 0x8000U; // the small sectors
    const std::uint32_t bank_bytes = layout.dual_bank ? layout.total_bytes / 2U : layout.total_bytes;
    // Sectors of one bank: 4 x unit, 1 x 4 units, then 8 units each.
    const std::uint32_t per_bank = 5U + (bank_bytes - 8U * unit) / (8U * unit);
    const std::uint32_t banks = layout.dual_bank ? 2U : 1U;
    if (index >= per_bank * banks) {
        return false;
    }
    const std::uint32_t bank = index / per_bank;
    const std::uint32_t in_bank = index % per_bank;
    std::uint32_t offset = 0;
    std::uint32_t bytes = 0;
    if (in_bank < 4U) {
        offset = in_bank * unit;
        bytes = unit;
    } else if (in_bank == 4U) {
        offset = 4U * unit;
        bytes = 4U * unit;
    } else {
        offset = 8U * unit + (in_bank - 5U) * 8U * unit;
        bytes = 8U * unit;
    }
    // The HAL numbers the sectors of bank 2 from 12, whatever the device size.
    sector.number = bank * 12U + in_bank;
    sector.address = layout.base + bank * bank_bytes + offset;
    sector.bytes = bytes;
    return true;
}

// The checkpoint region [address, address + bytes) as a run of sectors of one size, which is
// what edgeist::FlashGeometry describes: the HAL number of its first sector, the sector size
// and the count. False if the region does not start and end on sector boundaries, mixes
// sector sizes, crosses into the other bank or lies outside the flash.
[[nodiscard]] constexpr auto region_sectors(const FlashLayout& layout, std::uint32_t address, std::uint32_t bytes, Sector& first,
    std::uint32_t& count) noexcept -> bool
{
    if (!layout_valid(layout) || bytes == 0U || address < layout.base) {
        return false;
    }
    const std::uint64_t end = static_cast<std::uint64_t>(address) + bytes;
    Sector sector {};
    bool started = false;
    std::uint32_t found = 0;
    for (std::uint32_t index = 0; sector_by_index(layout, index, sector); ++index) {
        if (!started) {
            if (sector.address == address) {
                started = true;
                first = sector;
            } else {
                continue;
            }
        }
        if (sector.bytes != first.bytes || sector.number / 12U != first.number / 12U) {
            return false; // mixed sizes or a second bank
        }
        ++found;
        const std::uint64_t sector_end = static_cast<std::uint64_t>(sector.address) + sector.bytes;
        if (sector_end == end) {
            count = found;
            return true;
        }
        if (sector_end > end) {
            return false; // ends inside a sector
        }
    }
    return false;
}

} // namespace edgeist::platform::stm32f7
