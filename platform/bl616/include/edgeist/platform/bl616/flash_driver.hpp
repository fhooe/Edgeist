#pragma once

// edgeist::FlashDriver for the SPI NOR flash of a Bouffalo Lab BL616/BL618, the chip's only
// non-volatile memory beside its eFuses. Used by CheckpointManager for the A/B checkpoint slots,
// which the board's linker script reserves at the end of the flash (__edgeist_checkpoint_start/_end,
// an address range in the XIP window).
//
// The driver takes that range, so a checkpoint can be read in place as on the other bare-metal
// boards, and translates it to flash offsets for erasing and programming (flash_layout.hpp). The
// board does the flash operations (bl616_port.h): they run from RAM with the interrupts off, since
// the code that runs elsewhere is fetched from the same flash, and the board invalidates the cache
// over the range afterwards. Erase unit: the 4 KiB sector; program unit: 4 bytes. The SPI flash has
// no ECC: ecc_errors() always reads 0; a slot whose programming was cut off is recognised by its CRC.

#include <cstddef>
#include <cstdint>

#include "edgeist/runtime/checkpoint.hpp"

namespace edgeist::platform::bl616 {

class Bl616FlashDriver final : public FlashDriver {
public:
    // The checkpoint region as an address range of the XIP window. InvalidArgument if it is not whole
    // flash sectors inside the flash behind the image offset.
    [[nodiscard]] auto init(std::uintptr_t region_start, std::size_t region_bytes) noexcept -> Status;

    [[nodiscard]] auto geometry() const noexcept -> FlashGeometry override { return geometry_; }
    [[nodiscard]] auto erase(std::size_t first_sector, std::size_t sector_count) noexcept -> Status override;
    [[nodiscard]] auto program(std::size_t offset, ConstByteSpan data) noexcept -> Status override;
    [[nodiscard]] auto read(std::size_t offset, ByteSpan destination) const noexcept -> Status override;
    // The region is mapped: a checkpoint can be used in place (CheckpointManager::map_latest).
    [[nodiscard]] auto mapped(std::size_t offset, std::size_t bytes) const noexcept -> const std::byte* override;

    // Same interface as the STM32 drivers; the SPI flash has no ECC.
    [[nodiscard]] auto ecc_errors() const noexcept -> std::uint32_t { return 0U; }

private:
    [[nodiscard]] auto in_range(std::size_t offset, std::size_t bytes) const noexcept -> bool;

    FlashGeometry geometry_ {};
    std::uint32_t flash_offset_ { 0 }; // flash offset of region offset 0
    bool initialized_ { false };
};

} // namespace edgeist::platform::bl616
