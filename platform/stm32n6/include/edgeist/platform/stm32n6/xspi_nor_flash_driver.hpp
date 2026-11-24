#pragma once

// edgeist::FlashDriver for checkpoints in the external NOR flash of an STM32N6 board.
//
// The STM32N657 has no internal flash; the NUCLEO-N657X0-Q has a 64 MiB octal NOR flash on
// XSPI2 (memory-mapped at 0x70000000). The board provides erase, program and read through
// nor_port.h; this driver adds what CheckpointManager expects of a FlashDriver.
//
// The region is given by its memory-mapped address (the linker symbols of the board), so that
// the application is the same as on boards with internal flash; the driver turns it into a
// flash offset. Sectors are the 4 KiB erase blocks of the NOR flash; the program unit is 16
// bytes (the flash itself can program single bytes; 16 keeps every write inside one page).
// Reads go through the board in indirect mode, so mapped() returns nullptr. NOR flash has no
// ECC here: an interrupted commit is recognised by the CRC alone; ecc_errors() reads 0.

#include <cstddef>
#include <cstdint>

#include "edgeist/runtime/checkpoint.hpp"

namespace edgeist::platform::stm32n6 {

class XspiNorFlashDriver final : public FlashDriver {
public:
    static constexpr std::uintptr_t kMappedBase = 0x70000000U; // XSPI2 memory-mapped region
    static constexpr std::size_t kFlashBytes = 64U * 1024U * 1024U;
    static constexpr std::size_t kSectorBytes = 4096; // erase block
    static constexpr std::size_t kProgramBytes = 16;

    // The checkpoint region (memory-mapped addresses): whole 4 KiB blocks, an even number of
    // them, inside the flash. InvalidArgument otherwise; StorageError if the flash does not start.
    [[nodiscard]] auto init(std::uintptr_t region_start, std::size_t region_bytes) noexcept -> Status;

    [[nodiscard]] auto geometry() const noexcept -> FlashGeometry override { return geometry_; }
    [[nodiscard]] auto erase(std::size_t first_sector, std::size_t sector_count) noexcept -> Status override;
    [[nodiscard]] auto program(std::size_t offset, ConstByteSpan data) noexcept -> Status override;
    [[nodiscard]] auto read(std::size_t offset, ByteSpan destination) const noexcept -> Status override;
    [[nodiscard]] auto mapped(std::size_t offset, std::size_t bytes) const noexcept -> const std::byte* override;

    [[nodiscard]] auto ecc_errors() const noexcept -> std::uint32_t { return 0U; }

private:
    FlashGeometry geometry_ {};
    std::uint32_t flash_offset_ { 0 };
    bool initialized_ { false };
};

} // namespace edgeist::platform::stm32n6
