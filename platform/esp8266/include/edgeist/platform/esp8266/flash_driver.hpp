#pragma once

// edgeist::FlashDriver for the SPI flash of the ESP8266, on the spi_flash API of the ESP8266
// RTOS SDK. Used by CheckpointManager for the A/B checkpoint slots, which live in a data partition
// of the board's partition table (boards/<name>/partitions.csv); the board passes where the cache
// maps that partition (board_storage_region() of edgeist_board.h). The cache of the ESP8266 maps
// one window of the flash (1 MiB, the one of the application) at 0x40200000: the partition must
// lie in it.
//
// The driver translates the mapped region to the flash offsets for erasing, programming and
// reading. Reads go to the flash with spi_flash_read(), not through the cache: the cache
// answers only 32-bit loads, the SDK emulates every narrower one in an exception handler, and a
// copy byte by byte would pay that for each byte. Erase unit: the 4 KiB sector; program unit: 4
// bytes. spi_flash_write() takes data from anywhere, also from mapped flash. The SPI flash has no
// ECC: ecc_errors() always reads 0; a slot whose programming was cut off is recognised by its CRC.

#include <cstddef>
#include <cstdint>

#include "edgeist/runtime/checkpoint.hpp"

namespace edgeist::platform::esp8266 {

class Esp8266FlashDriver final : public FlashDriver {
public:
    // The region reserved for checkpoints, at the address where the cache maps it. InvalidArgument
    // if it is empty, not mapped flash, not mapped in one piece or not whole sectors.
    [[nodiscard]] auto init(std::uintptr_t region_start, std::size_t region_bytes) noexcept -> Status;

    [[nodiscard]] auto geometry() const noexcept -> FlashGeometry override { return geometry_; }
    [[nodiscard]] auto erase(std::size_t first_sector, std::size_t sector_count) noexcept -> Status override;
    [[nodiscard]] auto program(std::size_t offset, ConstByteSpan data) noexcept -> Status override;
    [[nodiscard]] auto read(std::size_t offset, ByteSpan destination) const noexcept -> Status override;
    // The partition is mapped: a checkpoint can be used in place (CheckpointManager::map_latest),
    // with 32-bit aligned loads (or the SDK's emulation of narrower ones).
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

} // namespace edgeist::platform::esp8266
