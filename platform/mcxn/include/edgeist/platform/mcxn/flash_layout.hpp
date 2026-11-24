#pragma once

// Geometry of the internal flash of the NXP MCX N94x/N54x (MCXN947: 2 MiB at 0x00000000, two
// blocks of 1 MiB, 8 KiB sectors, programmed in 16-byte phrases; reference manual, FMU
// chapter; MCXN947_cm33_core0_features.h: FSL_FEATURE_FLASH_PFLASH_*). Pure functions, so
// they can be tested on the host; the driver passes the values of the chip.

#include <cstddef>
#include <cstdint>

namespace edgeist::platform::mcxn {

inline constexpr std::size_t kPhraseBytes = 16; // smallest unit the FMU programs (ECC is per phrase)

struct FlashLayout {
    std::uint32_t base { 0 }; // 0x00000000
    std::uint32_t total_bytes { 0 }; // 0x200000 on the MCXN947
    std::uint32_t block_bytes { 0 }; // 0x100000: the flash blocks (read while write between them)
    std::uint32_t sector_bytes { 0 }; // 0x2000
};

[[nodiscard]] constexpr auto layout_valid(const FlashLayout& layout) noexcept -> bool
{
    return layout.sector_bytes != 0U && layout.block_bytes != 0U && layout.total_bytes != 0U && layout.block_bytes % layout.sector_bytes == 0U
        && layout.total_bytes % layout.block_bytes == 0U && layout.sector_bytes % kPhraseBytes == 0U;
}

// True if [address, address + bytes) is whole sectors inside one flash block. One block keeps
// the code that runs during an erase (the other block) readable.
[[nodiscard]] constexpr auto region_valid(const FlashLayout& layout, std::uint32_t address, std::uint32_t bytes) noexcept -> bool
{
    if (!layout_valid(layout) || bytes == 0U || address < layout.base) {
        return false;
    }
    const std::uint64_t offset = static_cast<std::uint64_t>(address) - layout.base;
    const std::uint64_t end = offset + bytes;
    if (offset % layout.sector_bytes != 0U || bytes % layout.sector_bytes != 0U || end > layout.total_bytes) {
        return false;
    }
    return offset / layout.block_bytes == (end - 1U) / layout.block_bytes;
}

// The block that holds `address` (0 or 1 on the MCXN947); the region must be valid.
[[nodiscard]] constexpr auto block_of(const FlashLayout& layout, std::uint32_t address) noexcept -> std::uint32_t
{
    return (address - layout.base) / layout.block_bytes;
}

} // namespace edgeist::platform::mcxn
