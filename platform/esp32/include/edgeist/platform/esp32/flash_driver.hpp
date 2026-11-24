#pragma once

// edgeist::FlashDriver for the SPI flash of an ESP32-family chip (ESP32, ESP32-C6, ...), on
// ESP-IDF's esp_flash API. Used by
// CheckpointManager for the A/B checkpoint slots, which live in a data partition of the
// board's partition table (boards/<name>/partitions.csv); the board maps that partition into
// the address space (board_storage_region() of edgeist_board.h).
//
// The driver takes the mapped region, so a checkpoint can be read in place as on the
// bare-metal boards, and translates it to the flash offsets for erasing and programming.
// Erase unit: the 4 KiB sector; program unit: 4 bytes. esp_flash flushes the cache of mapped
// flash after every erase and write, so reads through the mapping see the new contents. ESP-IDF
// refuses writes into the running application or the partition table. The SPI flash has no
// ECC: ecc_errors() always reads 0; a slot whose programming was cut off is recognised by its CRC.

#include <cstddef>
#include <cstdint>

#include "edgeist/runtime/checkpoint.hpp"

namespace edgeist::platform::esp32 {

class Esp32FlashDriver final : public FlashDriver {
public:
    // The region reserved for checkpoints, as mapped into the address space (esp_partition_mmap).
    // InvalidArgument if it is empty, not mapped flash, not mapped in one piece or not whole sectors.
    [[nodiscard]] auto init(std::uintptr_t region_start, std::size_t region_bytes) noexcept -> Status;

    [[nodiscard]] auto geometry() const noexcept -> FlashGeometry override { return geometry_; }
    [[nodiscard]] auto erase(std::size_t first_sector, std::size_t sector_count) noexcept -> Status override;
    [[nodiscard]] auto program(std::size_t offset, ConstByteSpan data) noexcept -> Status override;
    [[nodiscard]] auto read(std::size_t offset, ByteSpan destination) const noexcept -> Status override;
    // The partition is mapped: a checkpoint can be used in place (CheckpointManager::map_latest).
    [[nodiscard]] auto mapped(std::size_t offset, std::size_t bytes) const noexcept -> const std::byte* override;

    // Same interface as the STM32 drivers; the SPI flash has no ECC.
    [[nodiscard]] auto ecc_errors() const noexcept -> std::uint32_t { return 0U; }

private:
    [[nodiscard]] auto in_range(std::size_t offset, std::size_t bytes) const noexcept -> bool;

    FlashGeometry geometry_ {};
    const std::byte* mapped_ { nullptr };
    std::size_t flash_offset_ { 0 }; // flash address of offset 0
    bool initialized_ { false };
};

} // namespace edgeist::platform::esp32
