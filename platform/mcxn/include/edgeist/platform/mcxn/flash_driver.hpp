#pragma once

// edgeist::FlashDriver for the internal flash of NXP MCX N94x devices. Used by
// CheckpointManager for the A/B checkpoint slots.
//
// Erase: FLASH_Erase() of the flash driver in the boot ROM (MCUXpresso SDK romapi).
// Program: the FMU "program phrase" command directly, 16 bytes at a time. The ROM's
//   FLASH_Program() refuses writes that do not start on a 128-byte page (found on the board:
//   kStatus_FLASH_AlignmentError), while CheckpointManager writes header, payload and commit
//   marker separately. Every phrase is programmed once between two erases (the ECC unit).
// Read: a plain copy with the bus fault on multi-bit ECC errors switched off for its duration.
//   On this chip such an error on a data read is a bus fault (not an NMI as on the STM32H5), and
//   a slot whose programming was cut off by a reset can hold such phrases; the ROM's FLASH_Read()
//   faults as well (seen on the board). The FMU flags the event (FSTAT DFDIF): read() then fails
//   and ecc_errors() counts it, and the slot's CRC rejects it. mapped() returns nullptr, so
//   checkpoints are always read through read(), never used in place.
//
// After an erase or a program the flash caches (LPCAC, FMU flash cache) are cleared.

#include <cstddef>
#include <cstdint>

#include "edgeist/runtime/checkpoint.hpp"

namespace edgeist::platform::mcxn {

class McxnFlashDriver final : public FlashDriver {
public:
    // The region reserved for checkpoints (see the board's linker script): whole 8 KiB sectors
    // inside one flash block. InvalidArgument otherwise; StorageError if the ROM driver fails.
    [[nodiscard]] auto init(std::uintptr_t region_start, std::size_t region_bytes) noexcept -> Status;

    [[nodiscard]] auto geometry() const noexcept -> FlashGeometry override { return geometry_; }
    [[nodiscard]] auto erase(std::size_t first_sector, std::size_t sector_count) noexcept -> Status override;
    [[nodiscard]] auto program(std::size_t offset, ConstByteSpan data) noexcept -> Status override;
    [[nodiscard]] auto read(std::size_t offset, ByteSpan destination) const noexcept -> Status override;
    [[nodiscard]] auto mapped(std::size_t offset, std::size_t bytes) const noexcept -> const std::byte* override;

    // Reads of the region that the ROM refused because of an uncorrectable ECC error.
    [[nodiscard]] auto ecc_errors() const noexcept -> std::uint32_t { return ecc_errors_; }

private:
    FlashGeometry geometry_ {};
    bool initialized_ { false };
    mutable std::uint32_t ecc_errors_ { 0 };
};

} // namespace edgeist::platform::mcxn
