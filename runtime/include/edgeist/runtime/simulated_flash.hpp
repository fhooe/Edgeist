#pragma once

// RAM-backed FlashDriver for host tests, the desktop CLI and CI.
//
// It behaves like program-once NOR flash with ECC (STM32H5/H7 style):
//   - erase works on whole sectors and sets every byte to the erased value;
//   - program offsets and lengths must be multiples of the program granularity;
//   - a program unit can be written only once between erases.
// Power loss can be injected at any byte of an erase or program operation.

#include <cstddef>
#include <cstdint>
#include <vector>

#include "edgeist/runtime/checkpoint.hpp"

namespace edgeist {

class SimulatedFlashDriver final : public FlashDriver {
public:
    // Allocates at construction only. `size_bytes` must be a multiple of `sector_bytes`,
    // `sector_bytes` a multiple of `program_bytes`.
    SimulatedFlashDriver(std::size_t size_bytes, std::size_t sector_bytes, std::size_t program_bytes,
        std::byte erased_value = std::byte { 0xFF });

    [[nodiscard]] auto geometry() const noexcept -> FlashGeometry override;
    [[nodiscard]] auto erase(std::size_t first_sector, std::size_t sector_count) noexcept -> Status override;
    [[nodiscard]] auto program(std::size_t offset, ConstByteSpan data) noexcept -> Status override;
    [[nodiscard]] auto read(std::size_t offset, ByteSpan destination) const noexcept -> Status override;
    [[nodiscard]] auto mapped(std::size_t offset, std::size_t bytes) const noexcept -> const std::byte* override;

    // --- Fault injection -------------------------------------------------------
    // Cut power after `bytes` more bytes have been erased or programmed. A sector (erase)
    // or program unit (program) that was interrupted part-way is left with undefined
    // content; a cut that falls exactly between two units leaves the next one untouched.
    // Every later call fails with StorageError until power_cycle().
    auto arm_power_loss(std::size_t bytes) noexcept -> void;
    // "Reboot": clears the power-off state and any armed fault. Flash content is kept.
    auto power_cycle() noexcept -> void;
    [[nodiscard]] auto powered() const noexcept -> bool { return powered_; }
    // Bytes erased plus bytes programmed since construction or reset_counters().
    [[nodiscard]] auto bytes_touched() const noexcept -> std::size_t { return bytes_touched_; }
    auto reset_counters() noexcept -> void { bytes_touched_ = 0; }
    [[nodiscard]] auto erase_count(std::size_t sector) const noexcept -> std::uint32_t;

    // Raw content, e.g. to persist it in a file or to corrupt bytes in a test.
    [[nodiscard]] auto image() noexcept -> ByteSpan { return ByteSpan(data_.data(), data_.size()); }
    [[nodiscard]] auto image() const noexcept -> ConstByteSpan { return ConstByteSpan(data_.data(), data_.size()); }
    // Replaces the content (sizes must match) and treats every non-erased unit as programmed.
    [[nodiscard]] auto load_image(ConstByteSpan content) noexcept -> Status;

private:
    [[nodiscard]] auto consume_budget(std::size_t wanted) noexcept -> std::size_t;
    auto scramble(std::size_t begin, std::size_t end) noexcept -> void;

    std::vector<std::byte> data_;
    std::vector<std::uint8_t> unit_programmed_;
    std::vector<std::uint32_t> erase_counts_;
    std::size_t sector_bytes_ { 0 };
    std::size_t program_bytes_ { 0 };
    std::byte erased_value_ { 0xFF };
    std::size_t bytes_touched_ { 0 };
    std::size_t power_budget_ { 0 };
    std::uint32_t noise_state_ { 0x9E3779B9U };
    bool fault_armed_ { false };
    bool powered_ { true };
    bool geometry_valid_ { false };
};

} // namespace edgeist
