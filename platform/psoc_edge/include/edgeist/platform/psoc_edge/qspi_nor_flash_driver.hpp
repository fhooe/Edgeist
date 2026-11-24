#pragma once

// edgeist::FlashDriver for checkpoints in the external QSPI NOR flash of a PSOC Edge board.
//
// The PSOC Edge E84 keeps its programs in an external flash (the KIT_PSE84_AI: 64 MiB S25HS512T
// on SMIF0, memory-mapped at 0x60000000); its RRAM is small and belongs to the boot firmware. The
// board provides erase and program through psoc_edge_port.h; this driver adds what
// CheckpointManager expects of a FlashDriver.
//
// The region is given by its memory-mapped address (the linker symbols of the board), so that
// the application is the same as on boards with internal flash; the driver turns it into a
// flash offset. Sectors are the 256 KiB erase sectors of the flash; the program unit is 16 bytes
// (the flash itself can program single bytes; 16 keeps every write inside one page). The flash
// stays memory-mapped between writes: reads and mapped() go through the memory map. NOR flash has
// no ECC here: an interrupted commit is recognised by the CRC alone; ecc_errors() reads 0.

#include <cstddef>
#include <cstdint>

#include "edgeist/runtime/checkpoint.hpp"

namespace edgeist::platform::psoc_edge {

class QspiNorFlashDriver final : public FlashDriver {
public:
    static constexpr std::uintptr_t kMappedBase = 0x60000000U; // SMIF0, non-secure alias
    static constexpr std::size_t kFlashBytes = 64U * 1024U * 1024U;
    static constexpr std::size_t kSectorBytes = 256U * 1024U; // erase sector above the first 256 KiB
    static constexpr std::size_t kFirstUniformOffset = 256U * 1024U; // below: 4 KiB and 128 KiB sectors
    static constexpr std::size_t kProgramBytes = 16;

    // The checkpoint region (memory-mapped addresses): whole 256 KiB sectors, an even number of
    // them, inside the uniform part of the flash. InvalidArgument otherwise; StorageError if the
    // flash does not get ready.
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

} // namespace edgeist::platform::psoc_edge
