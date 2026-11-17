#pragma once

// edgeist::FlashDriver for the internal flash of STM32H5 devices, on top of the
// ST HAL. Used by CheckpointManager for the A/B checkpoint slots.
//
// Geometry is taken from the HAL/CMSIS device header at compile time
// (FLASH_BASE, FLASH_BANK_SIZE, FLASH_SECTOR_SIZE, FLASH_SECTOR_NB) and the
// program unit is the quad-word (16 bytes) that HAL_FLASH_Program() writes.
//
// Reading flash that was left half-programmed by a power loss can raise a
// double ECC error, which the STM32H5 reports as an NMI. Call
// stm32h5_flash_nmi_handler() from NMI_Handler() so that such a read returns
// instead of halting; the checkpoint CRCs then reject the damaged slot.

#include <cstddef>
#include <cstdint>

#include "edgeist/runtime/checkpoint.hpp"

namespace edgeist::platform::stm32h5 {

class Stm32H5FlashDriver final : public FlashDriver {
public:
    // The region reserved for checkpoints (see the board's linker script). It must start
    // and end on a sector boundary inside the user flash. InvalidArgument otherwise.
    [[nodiscard]] auto init(std::uintptr_t region_start, std::size_t region_bytes) noexcept -> Status;

    [[nodiscard]] auto geometry() const noexcept -> FlashGeometry override { return geometry_; }
    [[nodiscard]] auto erase(std::size_t first_sector, std::size_t sector_count) noexcept -> Status override;
    [[nodiscard]] auto program(std::size_t offset, ConstByteSpan data) noexcept -> Status override;
    [[nodiscard]] auto read(std::size_t offset, ByteSpan destination) const noexcept -> Status override;
    // The flash is memory mapped: a checkpoint can be used in place (CheckpointManager::map_latest).
    [[nodiscard]] auto mapped(std::size_t offset, std::size_t bytes) const noexcept -> const std::byte* override;

    // Double ECC errors seen while reading the region since init().
    [[nodiscard]] auto ecc_errors() const noexcept -> std::uint32_t;

private:
    FlashGeometry geometry_ {};
    bool initialized_ { false };
};

} // namespace edgeist::platform::stm32h5

extern "C" {
// Call from NMI_Handler(). Returns 1 if the NMI was a flash double ECC error (the flag
// is cleared and execution may continue), 0 if the NMI has another cause.
int stm32h5_flash_nmi_handler(void);
}
