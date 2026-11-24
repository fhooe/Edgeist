#pragma once

// Geometry of the SPI NOR flash of a Bouffalo Lab BL616/BL618 and of the window through which the
// core reads it (XIP). The flash controller maps the flash, from the image offset of the boot header
// on (BL616 reference manual, "SF_Ctrl": flash image offset; the boot ROM sets it from the header's
// group_image_offset), at 0xA0000000 behind the cache. A checkpoint region in the firmware's linker
// script is therefore an address in that window; erasing and programming need its offset in the
// flash. Pure functions, so they can be tested on the host; the driver passes the values the board
// reads from the chip.

#include <cstddef>
#include <cstdint>

namespace edgeist::platform::bl616 {

inline constexpr std::uint32_t kXipBase = 0xA0000000U; // start of the flash window (bank 1 of the SF controller)
inline constexpr std::uint32_t kXipWindowBytes = 0x04000000U; // 64 MiB of address space, of which the flash fills its size
inline constexpr std::uint32_t kSectorBytes = 4096U; // erase unit of the SPI NOR flash
inline constexpr std::size_t kProgramBytes = 4U; // the driver programs whole words (the flash itself takes bytes, in 256-byte pages)

struct XipMapping {
    std::uint32_t image_offset { 0 }; // flash offset that appears at kXipBase (0x1000 with the boot header of the M0S Dock)
    std::uint32_t flash_bytes { 0 }; // size of the flash (4 MiB on the M0S module)
};

[[nodiscard]] constexpr auto mapping_valid(const XipMapping& mapping) noexcept -> bool
{
    return mapping.flash_bytes != 0U && mapping.flash_bytes % kSectorBytes == 0U && mapping.flash_bytes <= kXipWindowBytes
        && mapping.image_offset % kSectorBytes == 0U && mapping.image_offset < mapping.flash_bytes;
}

// Offset in the flash of an address in the XIP window (the window starts at the image offset).
[[nodiscard]] constexpr auto flash_offset_of(const XipMapping& mapping, std::uint32_t address) noexcept -> std::uint32_t
{
    return address - kXipBase + mapping.image_offset;
}

// True if [address, address + bytes) of the XIP window covers whole sectors of the flash: the start
// on a sector boundary, no wrap, inside the window and inside the flash behind the image offset.
[[nodiscard]] constexpr auto region_valid(const XipMapping& mapping, std::uint32_t address, std::uint32_t bytes) noexcept -> bool
{
    if (!mapping_valid(mapping) || bytes == 0U || address < kXipBase) {
        return false;
    }
    const std::uint64_t window_offset = static_cast<std::uint64_t>(address) - kXipBase;
    const std::uint64_t flash_offset = window_offset + mapping.image_offset;
    const std::uint64_t flash_end = flash_offset + bytes;
    return flash_offset % kSectorBytes == 0U && bytes % kSectorBytes == 0U && window_offset + bytes <= kXipWindowBytes
        && flash_end <= mapping.flash_bytes;
}

} // namespace edgeist::platform::bl616
