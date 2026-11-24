#pragma once

// Sector map of the STM32F2 user flash (STM32F205/F207/F215/F217, RM0033 section 2.3.3):
//
//   sectors 0..3   16 KiB each   0x08000000 .. 0x0800FFFF
//   sector  4      64 KiB        0x08010000 .. 0x0801FFFF
//   sectors 5..    128 KiB each  from 0x08020000 to the end of the flash
//
// One bank, no option for another organisation. Devices have 128 KiB to 1 MiB, so up to
// sector 11. Pure functions, so they can be tested on the host; the driver reads the size from
// the chip.

#include <cstddef>
#include <cstdint>

namespace edgeist::platform::stm32f2 {

inline constexpr std::size_t kWordBytes = 4; // FLASH_TYPEPROGRAM_WORD at 2.7 .. 3.6 V

struct FlashLayout {
    std::uint32_t base { 0 }; // FLASH_BASE (0x08000000)
    std::uint32_t total_bytes { 0 }; // from the flash size register
};

// One sector: HAL sector number (FLASH_SECTOR_n), absolute address and size.
struct Sector {
    std::uint32_t number { 0 };
    std::uint32_t address { 0 };
    std::uint32_t bytes { 0 };
};

// 128 KiB, then 256 KiB to 1 MiB in steps of 128 KiB: what the sector scheme above fills.
[[nodiscard]] constexpr auto layout_valid(const FlashLayout& layout) noexcept -> bool
{
    return layout.total_bytes >= 0x20000U && layout.total_bytes <= 0x100000U && layout.total_bytes % 0x20000U == 0U;
}

// Sector `index` (0-based, in address order) of the device; false past the end.
[[nodiscard]] constexpr auto sector_by_index(const FlashLayout& layout, std::uint32_t index, Sector& sector) noexcept -> bool
{
    if (!layout_valid(layout)) {
        return false;
    }
    const std::uint32_t count = 5U + (layout.total_bytes - 0x20000U) / 0x20000U;
    if (index >= count) {
        return false;
    }
    std::uint32_t offset = 0;
    std::uint32_t bytes = 0;
    if (index < 4U) {
        offset = index * 0x4000U;
        bytes = 0x4000U;
    } else if (index == 4U) {
        offset = 0x10000U;
        bytes = 0x10000U;
    } else {
        offset = 0x20000U + (index - 5U) * 0x20000U;
        bytes = 0x20000U;
    }
    sector.number = index;
    sector.address = layout.base + offset;
    sector.bytes = bytes;
    return true;
}

// The checkpoint region [address, address + bytes) as a run of sectors of one size, which is
// what edgeist::FlashGeometry describes: the HAL number of its first sector, the sector size
// and the count. False if the region does not start and end on sector boundaries, mixes sector
// sizes or lies outside the flash.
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
        if (sector.bytes != first.bytes) {
            return false; // mixed sizes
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

} // namespace edgeist::platform::stm32f2
