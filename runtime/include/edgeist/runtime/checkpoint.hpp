#pragma once

// Power-fail-safe persistence of the trainable image.
//
// Training always runs on an SRAM copy. CheckpointManager writes that copy to
// one of two flash slots (A/B) with a header, verifies it by reading it back
// and only then marks it valid. The factory image stays untouched in read-only
// memory and is the fallback whenever no valid slot matches the model.
//
// The container is separate from the NMCF model format and documented in
// doc/checkpointing.md.

#include <cstddef>
#include <cstdint>

#include "edgeist/runtime/span.hpp"
#include "edgeist/runtime/status.hpp"

namespace edgeist {

// CRC-32 (IEEE 802.3, reflected, init/xorout 0xFFFFFFFF). Pass the previous
// result as `crc` to continue over several buffers.
[[nodiscard]] auto crc32(ConstByteSpan data, std::uint32_t crc = 0U) noexcept -> std::uint32_t;

// Identifies an NMCF fixed image so a checkpoint cannot be loaded against a different model.
[[nodiscard]] auto model_fingerprint(ConstByteSpan nmcf_fixed_image) noexcept -> std::uint32_t;

struct FlashGeometry {
    std::size_t base_address { 0 };   // absolute address of offset 0 (informational; 0 for simulated flash)
    std::size_t size_bytes { 0 };     // size of the region handled by the driver
    std::size_t sector_bytes { 0 };   // erase granularity
    std::size_t program_bytes { 0 };  // program granularity; offsets and lengths must be multiples of it
    std::byte erased_value { 0xFF };  // value of every byte after an erase
};

// Chip-independent flash access. Offsets are relative to the start of the
// region the driver was created for; sectors are numbered from 0 in that region.
class FlashDriver {
public:
    virtual ~FlashDriver() = default;
    [[nodiscard]] virtual auto geometry() const noexcept -> FlashGeometry = 0;
    [[nodiscard]] virtual auto erase(std::size_t first_sector, std::size_t sector_count) noexcept -> Status = 0;
    // `offset` and `data.size()` must be multiples of geometry().program_bytes and the range must be erased.
    [[nodiscard]] virtual auto program(std::size_t offset, ConstByteSpan data) noexcept -> Status = 0;
    [[nodiscard]] virtual auto read(std::size_t offset, ByteSpan destination) const noexcept -> Status = 0;
    // Direct pointer for memory-mapped flash, nullptr when the device cannot be read in place.
    [[nodiscard]] virtual auto mapped(std::size_t offset, std::size_t bytes) const noexcept -> const std::byte*
    {
        (void)offset;
        (void)bytes;
        return nullptr;
    }
};

inline constexpr std::uint32_t kCheckpointMagic = 0x50434745U;       // "EGCP"
inline constexpr std::uint32_t kCheckpointMarkerMagic = 0x4B4F4745U; // "EGOK"
inline constexpr std::uint16_t kCheckpointFormatVersion = 1;
inline constexpr std::size_t kCheckpointHeaderBytes = 64;
inline constexpr std::size_t kCheckpointMarkerBytes = 16;
inline constexpr std::size_t kCheckpointMaxProgramBytes = 64;

enum class CheckpointSource : std::uint8_t {
    Factory = 0,
    SlotA = 1,
    SlotB = 2,
};

struct CheckpointInfo {
    CheckpointSource source { CheckpointSource::Factory };
    std::uint32_t sequence { 0 };       // 0 for the factory image, otherwise the monotonic commit counter
    std::uint32_t payload_bytes { 0 };
};

class CheckpointManager {
public:
    // `flash` covers exactly the checkpoint region (two slots). `factory_image` is the
    // read-only trainable image shipped with the firmware. `fingerprint` comes from
    // model_fingerprint() of the NMCF fixed image.
    CheckpointManager(FlashDriver& flash, ConstByteSpan factory_image, std::uint32_t fingerprint) noexcept
        : flash_(&flash)
        , factory_(factory_image)
        , fingerprint_(fingerprint)
    {
    }

    // Validates the geometry and scans both slots. Must be called once before anything else.
    [[nodiscard]] auto init() noexcept -> Status;

    // Copies the newest valid checkpoint whose fingerprint matches into `destination`
    // (the SRAM working copy). Falls back to the factory image. `destination` must have
    // exactly the size of the factory image.
    [[nodiscard]] auto load_latest(ByteSpan destination, CheckpointInfo* info = nullptr) noexcept -> Status;

    // Read-only view of the same image without copying, for execute-in-place inference
    // (StorageKind::Flash). Needs a memory-mapped FlashDriver unless the factory image is selected.
    [[nodiscard]] auto map_latest(ConstByteSpan& image, CheckpointInfo* info = nullptr) noexcept -> Status;

    // Copies the factory image into `destination`. Checkpoints are left alone; call
    // commit() to make the factory weights the newest checkpoint or erase_checkpoints()
    // to drop all retrained weights.
    [[nodiscard]] auto restore_factory(ByteSpan destination) const noexcept -> Status;

    // Erases both slots (oldest first), after which load_latest() returns the factory image.
    [[nodiscard]] auto erase_checkpoints() noexcept -> Status;

    // prepare() + finalize(): writes `image` to the inactive slot, verifies it and marks it valid.
    [[nodiscard]] auto commit(ConstByteSpan image, CheckpointInfo* info = nullptr) noexcept -> Status;

    // Two-phase variant used by the distributed commit. prepare() erases the inactive
    // slot, writes header and payload and verifies them, but leaves the slot unmarked:
    // load_latest() keeps returning the previous checkpoint. `sequence` must be greater
    // than latest().sequence.
    [[nodiscard]] auto prepare(ConstByteSpan image, std::uint32_t sequence) noexcept -> Status;
    // Marks the prepared slot valid and verifies the marker.
    [[nodiscard]] auto finalize() noexcept -> Status;
    // Forgets the prepared slot. Nothing is written; the next prepare() erases it.
    auto discard_prepared() noexcept -> void { prepared_slot_ = kNoSlot; }

    [[nodiscard]] auto latest() const noexcept -> CheckpointInfo { return latest_; }
    // Sequence of a verified but unmarked slot (also found by init() after a reboot), 0 if none.
    [[nodiscard]] auto prepared_sequence() const noexcept -> std::uint32_t
    {
        return prepared_slot_ == kNoSlot ? 0U : slots_[prepared_slot_].sequence;
    }
    [[nodiscard]] auto next_sequence() const noexcept -> std::uint32_t;
    [[nodiscard]] auto slot_bytes() const noexcept -> std::size_t { return slot_bytes_; }
    // Largest trainable image a slot can hold.
    [[nodiscard]] auto payload_capacity() const noexcept -> std::size_t
    {
        return slot_bytes_ > payload_offset_ ? slot_bytes_ - payload_offset_ : 0U;
    }

private:
    static constexpr std::size_t kNoSlot = 2;

    enum class SlotState : std::uint8_t { Invalid, Prepared, Valid };

    struct Slot {
        SlotState state { SlotState::Invalid };
        std::uint32_t sequence { 0 };
        std::uint32_t payload_bytes { 0 };
        std::uint32_t payload_crc { 0 };
        std::uint32_t header_crc { 0 };
    };

    [[nodiscard]] auto scan_slot(std::size_t index, Slot& slot) const noexcept -> Status;
    [[nodiscard]] auto payload_matches(std::size_t index, const Slot& slot) const noexcept -> bool;
    [[nodiscard]] auto verify_region(std::size_t offset, ConstByteSpan expected) const noexcept -> Status;
    [[nodiscard]] auto program_padded(std::size_t offset, ConstByteSpan data) noexcept -> Status;
    auto refresh_latest() noexcept -> void;

    FlashDriver* flash_ { nullptr };
    ConstByteSpan factory_ {};
    std::uint32_t fingerprint_ { 0 };
    FlashGeometry geometry_ {};
    std::size_t slot_bytes_ { 0 };
    std::size_t marker_offset_ { 0 };
    std::size_t payload_offset_ { 0 };
    Slot slots_[2] {};
    CheckpointInfo latest_ {};
    std::size_t latest_slot_ { kNoSlot };
    std::size_t prepared_slot_ { kNoSlot };
    bool initialized_ { false };
};

} // namespace edgeist
