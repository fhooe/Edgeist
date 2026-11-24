#pragma once

// edgeist::FlashDriver for a Linux board: the checkpoint slots in a file that stands in for the flash
// partition of a microcontroller board. The board maps the file read-only into the address space
// (board_storage_region() of edgeist_board.h, boards/common/drivers/linux_board), so that a
// checkpoint can be read in place as on the other boards, and a stray write of the application
// faults instead of changing a checkpoint. The driver finds the file behind the mapping
// (/proc/self/maps, as the ESP32 driver finds the flash behind its cache mapping) and writes it
// through a descriptor of its own; the mapping sees every write at once (one page cache).
//
// The file behaves like NOR flash: erase sets whole 4 KiB sectors to 0xFF, programming can only
// clear bits (the stored byte becomes stored & data) in units of 4 bytes. Every erase and every
// program is on the storage device before it returns (fdatasync), so a checkpoint that the
// CheckpointManager committed survives a power cut; a commit that was cut off is recognised by its
// CRC, as on the boards. ecc_errors() always reads 0.

#include <cstddef>
#include <cstdint>

#include "edgeist/runtime/checkpoint.hpp"

namespace edgeist::platform::linux_os {

class LinuxFlashDriver final : public FlashDriver {
public:
    LinuxFlashDriver() = default;
    LinuxFlashDriver(const LinuxFlashDriver&) = delete;
    auto operator=(const LinuxFlashDriver&) -> LinuxFlashDriver& = delete;
    ~LinuxFlashDriver() override;

    // The region reserved for checkpoints, as the board mapped it: InvalidArgument if it is empty,
    // not one shared mapping of a regular file or not whole sectors; StorageError if the file cannot
    // be opened for writing.
    [[nodiscard]] auto init(std::uintptr_t region_start, std::size_t region_bytes) noexcept -> Status;

    [[nodiscard]] auto geometry() const noexcept -> FlashGeometry override { return geometry_; }
    [[nodiscard]] auto erase(std::size_t first_sector, std::size_t sector_count) noexcept -> Status override;
    [[nodiscard]] auto program(std::size_t offset, ConstByteSpan data) noexcept -> Status override;
    [[nodiscard]] auto read(std::size_t offset, ByteSpan destination) const noexcept -> Status override;
    // The file is mapped: a checkpoint can be used in place (CheckpointManager::map_latest).
    [[nodiscard]] auto mapped(std::size_t offset, std::size_t bytes) const noexcept -> const std::byte* override;

    // Same interface as the drivers of the microcontrollers; a file has no ECC.
    [[nodiscard]] auto ecc_errors() const noexcept -> std::uint32_t { return 0U; }
    // The file behind the region, for the log ("" before init()).
    [[nodiscard]] auto path() const noexcept -> const char* { return path_; }

    static constexpr std::size_t kSectorBytes = 4096U;
    static constexpr std::size_t kProgramBytes = 4U;

private:
    [[nodiscard]] auto in_range(std::size_t offset, std::size_t bytes) const noexcept -> bool;
    [[nodiscard]] auto write_through(std::size_t offset, const std::byte* data, std::size_t bytes) noexcept -> bool;

    FlashGeometry geometry_ {};
    const std::byte* mapped_ { nullptr };
    long long file_offset_ { 0 }; // offset of the region in the file
    int fd_ { -1 };
    char path_[256] {};
};

} // namespace edgeist::platform::linux_os
