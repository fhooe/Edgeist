#include "edgeist/runtime/checkpoint.hpp"

#include "edgeist/runtime/checked_math.hpp"

#include <algorithm>
#include <array>
#include <cstring>

namespace edgeist {

namespace {

    // Half-byte table for the reflected polynomial 0xEDB88320: 64 bytes of flash instead of 1 KiB.
    constexpr std::array<std::uint32_t, 16> kCrcNibbleTable {
        0x00000000U,
        0x1DB71064U,
        0x3B6E20C8U,
        0x26D930ACU,
        0x76DC4190U,
        0x6B6B51F4U,
        0x4DB26158U,
        0x5005713CU,
        0xEDB88320U,
        0xF00F9344U,
        0xD6D6A3E8U,
        0xCB61B38CU,
        0x9B64C2B0U,
        0x86D3D2D4U,
        0xA00AE278U,
        0xBDBDF21CU,
    };

    constexpr std::size_t kChunkBytes = 128;

    // Header field offsets (little-endian). See doc/checkpointing.md.
    constexpr std::size_t kOffMagic = 0;
    constexpr std::size_t kOffVersion = 4;
    constexpr std::size_t kOffHeaderBytes = 6;
    constexpr std::size_t kOffSequence = 8;
    constexpr std::size_t kOffPayloadBytes = 12;
    constexpr std::size_t kOffPayloadCrc = 16;
    constexpr std::size_t kOffFingerprint = 20;
    constexpr std::size_t kOffPayloadOffset = 24;
    constexpr std::size_t kOffMarkerOffset = 28;
    constexpr std::size_t kOffHeaderCrc = 60;

    auto put_u16(std::byte* p, std::uint16_t v) noexcept -> void
    {
        p[0] = static_cast<std::byte>(v & 0xFFU);
        p[1] = static_cast<std::byte>((v >> 8U) & 0xFFU);
    }

    auto put_u32(std::byte* p, std::uint32_t v) noexcept -> void
    {
        for (std::size_t i = 0; i < 4U; ++i) {
            p[i] = static_cast<std::byte>((v >> (8U * i)) & 0xFFU);
        }
    }

    [[nodiscard]] auto get_u16(const std::byte* p) noexcept -> std::uint16_t
    {
        return static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[0]) | static_cast<std::uint16_t>(static_cast<std::uint16_t>(p[1]) << 8U));
    }

    [[nodiscard]] auto get_u32(const std::byte* p) noexcept -> std::uint32_t
    {
        std::uint32_t v = 0;
        for (std::size_t i = 0; i < 4U; ++i) {
            v |= static_cast<std::uint32_t>(p[i]) << (8U * i);
        }
        return v;
    }

    auto encode_marker(std::byte* out, std::uint32_t sequence, std::uint32_t header_crc) noexcept -> void
    {
        put_u32(out, kCheckpointMarkerMagic);
        put_u32(out + 4, sequence);
        put_u32(out + 8, header_crc);
        put_u32(out + 12, ~sequence);
    }

    [[nodiscard]] auto is_power_of_two(std::size_t value) noexcept -> bool
    {
        return value != 0U && (value & (value - 1U)) == 0U;
    }

} // namespace

auto crc32(ConstByteSpan data, std::uint32_t crc) noexcept -> std::uint32_t
{
    crc = ~crc;
    for (std::size_t i = 0; i < data.size(); ++i) {
        crc ^= static_cast<std::uint32_t>(data[i]);
        crc = kCrcNibbleTable[crc & 0x0FU] ^ (crc >> 4U);
        crc = kCrcNibbleTable[crc & 0x0FU] ^ (crc >> 4U);
    }
    return ~crc;
}

auto model_fingerprint(ConstByteSpan nmcf_fixed_image) noexcept -> std::uint32_t
{
    return crc32(nmcf_fixed_image);
}

auto CheckpointManager::init() noexcept -> Status
{
    initialized_ = false;
    if (flash_ == nullptr) {
        return make_status(ErrorCode::NullPointer, "checkpoint manager has no flash driver");
    }
    // An empty trainable image is allowed: a node of a cluster whose partition trains nothing
    // still keeps checkpoint generations, with payloads of 0 bytes, so that it takes part in
    // the two-phase commit of its cluster (doc/checkpointing.md).
    if (factory_.data() == nullptr && !factory_.empty()) {
        return make_status(ErrorCode::InvalidArgument, "factory trainable image is null");
    }
    geometry_ = flash_->geometry();
    if (geometry_.sector_bytes == 0U || !is_power_of_two(geometry_.program_bytes)
        || geometry_.program_bytes > kCheckpointMaxProgramBytes || geometry_.sector_bytes % geometry_.program_bytes != 0U) {
        return make_status(ErrorCode::InvalidArgument, "unsupported flash geometry for checkpoints");
    }
    const auto sectors = geometry_.size_bytes / geometry_.sector_bytes;
    if (sectors < 2U) {
        return make_status(ErrorCode::InvalidArgument, "checkpoint region needs at least two erase sectors");
    }
    slot_bytes_ = (sectors / 2U) * geometry_.sector_bytes;
    marker_offset_ = align_up(kCheckpointHeaderBytes, geometry_.program_bytes);
    payload_offset_ = marker_offset_ + align_up(kCheckpointMarkerBytes, geometry_.program_bytes);
    if (slot_bytes_ <= payload_offset_ || align_up(factory_.size(), geometry_.program_bytes) > slot_bytes_ - payload_offset_) {
        return make_status(ErrorCode::BufferTooSmall, "checkpoint slot is too small for the trainable image");
    }

    for (std::size_t i = 0; i < 2U; ++i) {
        EDGEIST_RETURN_IF_ERROR(scan_slot(i, slots_[i]));
    }
    refresh_latest();
    prepared_slot_ = kNoSlot;
    for (std::size_t i = 0; i < 2U; ++i) {
        if (slots_[i].state != SlotState::Prepared) {
            continue;
        }
        if (slots_[i].sequence > latest_.sequence && (prepared_slot_ == kNoSlot || slots_[i].sequence > slots_[prepared_slot_].sequence)) {
            prepared_slot_ = i;
        } else {
            slots_[i].state = SlotState::Invalid;
        }
    }
    initialized_ = true;
    return Status::success();
}

auto CheckpointManager::scan_slot(std::size_t index, Slot& slot) const noexcept -> Status
{
    slot = Slot {};
    const auto base = index * slot_bytes_;
    std::array<std::byte, kCheckpointHeaderBytes> header {};
    if (!flash_->read(base, ByteSpan(header.data(), header.size())).ok()) {
        // Unreadable header (flash with ECC reports a half-programmed word as a read error):
        // the slot holds no usable checkpoint and is erased by the next commit that uses it.
        return Status::success();
    }
    const auto header_crc = crc32(ConstByteSpan(header.data(), kOffHeaderCrc));
    if (get_u32(header.data() + kOffMagic) != kCheckpointMagic
        || get_u16(header.data() + kOffVersion) != kCheckpointFormatVersion
        || get_u16(header.data() + kOffHeaderBytes) != kCheckpointHeaderBytes
        || get_u32(header.data() + kOffHeaderCrc) != header_crc
        || get_u32(header.data() + kOffFingerprint) != fingerprint_
        || get_u32(header.data() + kOffPayloadBytes) != factory_.size()
        || get_u32(header.data() + kOffPayloadOffset) != payload_offset_
        || get_u32(header.data() + kOffMarkerOffset) != marker_offset_
        || get_u32(header.data() + kOffSequence) == 0U) {
        return Status::success(); // not a checkpoint for this model: slot stays Invalid
    }
    slot.sequence = get_u32(header.data() + kOffSequence);
    slot.payload_bytes = get_u32(header.data() + kOffPayloadBytes);
    slot.payload_crc = get_u32(header.data() + kOffPayloadCrc);
    slot.header_crc = header_crc;

    std::array<std::byte, kCheckpointMarkerBytes> marker {};
    std::array<std::byte, kCheckpointMarkerBytes> expected {};
    if (!flash_->read(base + marker_offset_, ByteSpan(marker.data(), marker.size())).ok()) {
        return Status::success(); // unreadable marker: the commit was cut off while writing it
    }
    encode_marker(expected.data(), slot.sequence, slot.header_crc);
    const bool marked = std::memcmp(marker.data(), expected.data(), marker.size()) == 0;
    const bool unmarked = std::all_of(marker.begin(), marker.end(), [this](std::byte b) { return b == geometry_.erased_value; });
    if (!marked && !unmarked) {
        return Status::success(); // torn marker write
    }
    if (!payload_matches(index, slot)) {
        return Status::success();
    }
    slot.state = marked ? SlotState::Valid : SlotState::Prepared;
    return Status::success();
}

auto CheckpointManager::payload_matches(std::size_t index, const Slot& slot) const noexcept -> bool
{
    const auto base = index * slot_bytes_ + payload_offset_;
    std::array<std::byte, kChunkBytes> chunk {};
    std::uint32_t crc = 0;
    for (std::size_t done = 0; done < slot.payload_bytes;) {
        const auto count = std::min<std::size_t>(chunk.size(), slot.payload_bytes - done);
        if (!flash_->read(base + done, ByteSpan(chunk.data(), count)).ok()) {
            return false;
        }
        crc = crc32(ConstByteSpan(chunk.data(), count), crc);
        done += count;
    }
    return crc == slot.payload_crc;
}

auto CheckpointManager::refresh_latest() noexcept -> void
{
    latest_slot_ = kNoSlot;
    latest_ = CheckpointInfo { CheckpointSource::Factory, 0U, static_cast<std::uint32_t>(factory_.size()) };
    for (std::size_t i = 0; i < 2U; ++i) {
        if (slots_[i].state == SlotState::Valid && slots_[i].sequence > latest_.sequence) {
            latest_slot_ = i;
            latest_ = CheckpointInfo { i == 0U ? CheckpointSource::SlotA : CheckpointSource::SlotB, slots_[i].sequence, slots_[i].payload_bytes };
        }
    }
}

auto CheckpointManager::next_sequence() const noexcept -> std::uint32_t
{
    std::uint32_t highest = latest_.sequence;
    for (const auto& slot : slots_) {
        if (slot.state != SlotState::Invalid && slot.sequence > highest) {
            highest = slot.sequence;
        }
    }
    return highest + 1U;
}

auto CheckpointManager::load_latest(ByteSpan destination, CheckpointInfo* info) noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "checkpoint manager not initialized");
    }
    if (destination.data() == nullptr && !destination.empty()) {
        return make_status(ErrorCode::NullPointer, "checkpoint destination is null");
    }
    if (destination.size() != factory_.size()) {
        return make_status(ErrorCode::InvalidArgument, "checkpoint destination must have the size of the trainable image");
    }
    // Flash may have degraded since init(): re-check the CRC on the copy and fall back slot by slot.
    while (latest_slot_ != kNoSlot) {
        const auto base = latest_slot_ * slot_bytes_ + payload_offset_;
        const auto status = destination.empty() ? Status::success() : flash_->read(base, destination);
        if (status.ok() && crc32(ConstByteSpan(destination.data(), destination.size())) == slots_[latest_slot_].payload_crc) {
            if (info != nullptr) {
                *info = latest_;
            }
            return Status::success();
        }
        slots_[latest_slot_].state = SlotState::Invalid;
        refresh_latest();
    }
    if (!factory_.empty()) {
        std::memcpy(destination.data(), factory_.data(), factory_.size());
    }
    if (info != nullptr) {
        *info = latest_;
    }
    return Status::success();
}

auto CheckpointManager::map_latest(ConstByteSpan& image, CheckpointInfo* info) noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "checkpoint manager not initialized");
    }
    while (latest_slot_ != kNoSlot) {
        const auto base = latest_slot_ * slot_bytes_ + payload_offset_;
        if (slots_[latest_slot_].payload_bytes == 0U) {
            image = ConstByteSpan();
            if (info != nullptr) {
                *info = latest_;
            }
            return Status::success();
        }
        const auto* mapped = flash_->mapped(base, slots_[latest_slot_].payload_bytes);
        if (mapped == nullptr) {
            return make_status(ErrorCode::DisabledFeature, "flash driver is not memory mapped; copy with load_latest instead");
        }
        const ConstByteSpan view(mapped, slots_[latest_slot_].payload_bytes);
        if (crc32(view) == slots_[latest_slot_].payload_crc) {
            image = view;
            if (info != nullptr) {
                *info = latest_;
            }
            return Status::success();
        }
        slots_[latest_slot_].state = SlotState::Invalid;
        refresh_latest();
    }
    image = factory_;
    if (info != nullptr) {
        *info = latest_;
    }
    return Status::success();
}

auto CheckpointManager::restore_factory(ByteSpan destination) const noexcept -> Status
{
    if (destination.data() == nullptr && !destination.empty()) {
        return make_status(ErrorCode::NullPointer, "factory restore destination is null");
    }
    if (destination.size() != factory_.size()) {
        return make_status(ErrorCode::InvalidArgument, "factory restore destination must have the size of the trainable image");
    }
    if (!factory_.empty()) {
        std::memcpy(destination.data(), factory_.data(), factory_.size());
    }
    return Status::success();
}

auto CheckpointManager::erase_checkpoints() noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "checkpoint manager not initialized");
    }
    // Oldest first: a power loss in between leaves the newest checkpoint in place
    // instead of resurrecting an older one.
    const std::size_t newest = latest_slot_ == kNoSlot ? 0U : latest_slot_;
    const std::size_t order[2] = { newest == 0U ? 1U : 0U, newest };
    const auto slot_sectors = slot_bytes_ / geometry_.sector_bytes;
    prepared_slot_ = kNoSlot;
    for (const auto index : order) {
        slots_[index].state = SlotState::Invalid;
        refresh_latest();
        EDGEIST_RETURN_IF_ERROR(flash_->erase(index * slot_sectors, slot_sectors));
    }
    return Status::success();
}

auto CheckpointManager::program_padded(std::size_t offset, ConstByteSpan data) noexcept -> Status
{
    const auto unit = geometry_.program_bytes;
    const auto whole = (data.size() / unit) * unit;
    if (whole != 0U) {
        EDGEIST_RETURN_IF_ERROR(flash_->program(offset, data.subspan(0, whole)));
    }
    if (whole != data.size()) {
        std::array<std::byte, kCheckpointMaxProgramBytes> tail {};
        std::fill(tail.begin(), tail.end(), geometry_.erased_value);
        std::memcpy(tail.data(), data.data() + whole, data.size() - whole);
        EDGEIST_RETURN_IF_ERROR(flash_->program(offset + whole, ConstByteSpan(tail.data(), unit)));
    }
    return Status::success();
}

auto CheckpointManager::verify_region(std::size_t offset, ConstByteSpan expected) const noexcept -> Status
{
    std::array<std::byte, kChunkBytes> chunk {};
    for (std::size_t done = 0; done < expected.size();) {
        const auto count = std::min<std::size_t>(chunk.size(), expected.size() - done);
        EDGEIST_RETURN_IF_ERROR(flash_->read(offset + done, ByteSpan(chunk.data(), count)));
        if (std::memcmp(chunk.data(), expected.data() + done, count) != 0) {
            return make_status(ErrorCode::ChecksumMismatch, "flash read-back does not match the data written");
        }
        done += count;
    }
    return Status::success();
}

auto CheckpointManager::prepare(ConstByteSpan image, std::uint32_t sequence) noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "checkpoint manager not initialized");
    }
    if (image.data() == nullptr && !image.empty()) {
        return make_status(ErrorCode::NullPointer, "checkpoint image is null");
    }
    if (image.size() != factory_.size()) {
        return make_status(ErrorCode::InvalidArgument, "checkpoint image must have the size of the trainable image");
    }
    if (sequence == 0U || sequence <= latest_.sequence) {
        return make_status(ErrorCode::InvalidArgument, "checkpoint sequence must be greater than the latest committed one");
    }

    const std::size_t target = latest_slot_ == 0U ? 1U : 0U;
    const auto base = target * slot_bytes_;
    prepared_slot_ = kNoSlot;
    slots_[target] = Slot {};

    const auto slot_sectors = slot_bytes_ / geometry_.sector_bytes;
    const auto used_bytes = payload_offset_ + align_up(image.size(), geometry_.program_bytes);
    const auto used_sectors = (used_bytes + geometry_.sector_bytes - 1U) / geometry_.sector_bytes;
    EDGEIST_RETURN_IF_ERROR(flash_->erase(target * slot_sectors, used_sectors));

    std::array<std::byte, kCheckpointHeaderBytes> header {};
    const auto payload_crc = crc32(image);
    put_u32(header.data() + kOffMagic, kCheckpointMagic);
    put_u16(header.data() + kOffVersion, kCheckpointFormatVersion);
    put_u16(header.data() + kOffHeaderBytes, static_cast<std::uint16_t>(kCheckpointHeaderBytes));
    put_u32(header.data() + kOffSequence, sequence);
    put_u32(header.data() + kOffPayloadBytes, static_cast<std::uint32_t>(image.size()));
    put_u32(header.data() + kOffPayloadCrc, payload_crc);
    put_u32(header.data() + kOffFingerprint, fingerprint_);
    put_u32(header.data() + kOffPayloadOffset, static_cast<std::uint32_t>(payload_offset_));
    put_u32(header.data() + kOffMarkerOffset, static_cast<std::uint32_t>(marker_offset_));
    const auto header_crc = crc32(ConstByteSpan(header.data(), kOffHeaderCrc));
    put_u32(header.data() + kOffHeaderCrc, header_crc);

    EDGEIST_RETURN_IF_ERROR(program_padded(base, ConstByteSpan(header.data(), header.size())));
    EDGEIST_RETURN_IF_ERROR(program_padded(base + payload_offset_, image));
    EDGEIST_RETURN_IF_ERROR(verify_region(base, ConstByteSpan(header.data(), header.size())));
    EDGEIST_RETURN_IF_ERROR(verify_region(base + payload_offset_, image));

    slots_[target].state = SlotState::Prepared;
    slots_[target].sequence = sequence;
    slots_[target].payload_bytes = static_cast<std::uint32_t>(image.size());
    slots_[target].payload_crc = payload_crc;
    slots_[target].header_crc = header_crc;
    prepared_slot_ = target;
    return Status::success();
}

auto CheckpointManager::finalize() noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "checkpoint manager not initialized");
    }
    if (prepared_slot_ == kNoSlot) {
        return make_status(ErrorCode::InvalidArgument, "no prepared checkpoint to finalize");
    }
    const auto target = prepared_slot_;
    const auto base = target * slot_bytes_;
    std::array<std::byte, kCheckpointMarkerBytes> marker {};
    encode_marker(marker.data(), slots_[target].sequence, slots_[target].header_crc);
    prepared_slot_ = kNoSlot;
    // Until the marker reads back correctly the slot counts as invalid.
    slots_[target].state = SlotState::Invalid;
    EDGEIST_RETURN_IF_ERROR(program_padded(base + marker_offset_, ConstByteSpan(marker.data(), marker.size())));
    EDGEIST_RETURN_IF_ERROR(verify_region(base + marker_offset_, ConstByteSpan(marker.data(), marker.size())));
    slots_[target].state = SlotState::Valid;
    refresh_latest();
    return Status::success();
}

auto CheckpointManager::commit(ConstByteSpan image, CheckpointInfo* info) noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "checkpoint manager not initialized");
    }
    EDGEIST_RETURN_IF_ERROR(prepare(image, next_sequence()));
    EDGEIST_RETURN_IF_ERROR(finalize());
    if (info != nullptr) {
        *info = latest_;
    }
    return Status::success();
}

} // namespace edgeist
