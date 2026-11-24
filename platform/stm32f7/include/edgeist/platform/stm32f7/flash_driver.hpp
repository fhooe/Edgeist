#pragma once

// edgeist::FlashDriver for the internal flash of STM32F76x/F77x devices, on top of the ST
// HAL. Used by CheckpointManager for the A/B checkpoint slots.
//
// Sector map and bank organisation are read from the chip (flash size register, option bit
// nDBANK); the checkpoint region must consist of sectors of one size in one bank (see
// flash_layout.hpp). The program unit is the 32-bit word of
// HAL_FLASH_Program(FLASH_TYPEPROGRAM_WORD).
//
// The flash is read through the ART accelerator and, on the AXIM path at 0x08000000, the L1
// data cache of the Cortex-M7: both are cleaned up after every erase and program so that
// reads see the new contents. The STM32F7 flash has no ECC; a slot whose programming was cut
// off is recognised by its CRC alone, and ecc_errors() always reads 0.

#include <cstddef>
#include <cstdint>

#include "edgeist/runtime/checkpoint.hpp"

namespace edgeist::platform::stm32f7 {

class Stm32F7FlashDriver final : public FlashDriver {
public:
    // The region reserved for checkpoints (see the board's linker script). InvalidArgument if
    // it is not a run of equally sized sectors in one bank.
    [[nodiscard]] auto init(std::uintptr_t region_start, std::size_t region_bytes) noexcept -> Status;

    [[nodiscard]] auto geometry() const noexcept -> FlashGeometry override { return geometry_; }
    [[nodiscard]] auto erase(std::size_t first_sector, std::size_t sector_count) noexcept -> Status override;
    [[nodiscard]] auto program(std::size_t offset, ConstByteSpan data) noexcept -> Status override;
    [[nodiscard]] auto read(std::size_t offset, ByteSpan destination) const noexcept -> Status override;
    // The flash is memory mapped: a checkpoint can be used in place (CheckpointManager::map_latest).
    [[nodiscard]] auto mapped(std::size_t offset, std::size_t bytes) const noexcept -> const std::byte* override;

    // Same interface as the STM32H5 driver; the STM32F7 flash has no ECC.
    [[nodiscard]] auto ecc_errors() const noexcept -> std::uint32_t { return 0U; }

private:
    FlashGeometry geometry_ {};
    std::uint32_t first_hal_sector_ { 0 };
    bool initialized_ { false };
};

} // namespace edgeist::platform::stm32f7
