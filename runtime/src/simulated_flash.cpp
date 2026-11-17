#include "edgeist/runtime/simulated_flash.hpp"

#include <algorithm>
#include <cstring>

namespace edgeist {

SimulatedFlashDriver::SimulatedFlashDriver(std::size_t size_bytes, std::size_t sector_bytes, std::size_t program_bytes, std::byte erased_value)
    : sector_bytes_(sector_bytes)
    , program_bytes_(program_bytes)
    , erased_value_(erased_value)
{
    geometry_valid_ = sector_bytes != 0U && program_bytes != 0U && size_bytes != 0U
        && size_bytes % sector_bytes == 0U && sector_bytes % program_bytes == 0U;
    if (geometry_valid_) {
        data_.assign(size_bytes, erased_value);
        unit_programmed_.assign(size_bytes / program_bytes, std::uint8_t { 0 });
        erase_counts_.assign(size_bytes / sector_bytes, 0U);
    }
}

auto SimulatedFlashDriver::geometry() const noexcept -> FlashGeometry
{
    return FlashGeometry { 0U, data_.size(), sector_bytes_, program_bytes_, erased_value_ };
}

auto SimulatedFlashDriver::arm_power_loss(std::size_t bytes) noexcept -> void
{
    fault_armed_ = true;
    power_budget_ = bytes;
}

auto SimulatedFlashDriver::power_cycle() noexcept -> void
{
    fault_armed_ = false;
    power_budget_ = 0;
    powered_ = true;
}

auto SimulatedFlashDriver::erase_count(std::size_t sector) const noexcept -> std::uint32_t
{
    return sector < erase_counts_.size() ? erase_counts_[sector] : 0U;
}

auto SimulatedFlashDriver::consume_budget(std::size_t wanted) noexcept -> std::size_t
{
    if (!fault_armed_) {
        bytes_touched_ += wanted;
        return wanted;
    }
    const auto granted = std::min(wanted, power_budget_);
    power_budget_ -= granted;
    bytes_touched_ += granted;
    if (granted < wanted) {
        powered_ = false;
    }
    return granted;
}

auto SimulatedFlashDriver::scramble(std::size_t begin, std::size_t end) noexcept -> void
{
    for (std::size_t i = begin; i < end && i < data_.size(); ++i) {
        noise_state_ = noise_state_ * 1664525U + 1013904223U;
        data_[i] = static_cast<std::byte>((noise_state_ >> 24U) & 0xFFU);
    }
}

auto SimulatedFlashDriver::erase(std::size_t first_sector, std::size_t sector_count) noexcept -> Status
{
    if (!geometry_valid_) {
        return make_status(ErrorCode::InvalidArgument, "simulated flash geometry is invalid");
    }
    if (!powered_) {
        return make_status(ErrorCode::StorageError, "simulated flash is powered off");
    }
    const auto sectors = erase_counts_.size();
    if (first_sector > sectors || sector_count > sectors - first_sector) {
        return make_status(ErrorCode::OutOfBounds, "flash erase outside the device");
    }
    for (std::size_t sector = first_sector; sector < first_sector + sector_count; ++sector) {
        const auto begin = sector * sector_bytes_;
        const auto granted = consume_budget(sector_bytes_);
        if (granted == 0U) {
            // Power went away between two operations: this sector was never touched.
            return make_status(ErrorCode::StorageError, "simulated power loss before erase");
        }
        ++erase_counts_[sector];
        std::fill(data_.begin() + static_cast<std::ptrdiff_t>(begin), data_.begin() + static_cast<std::ptrdiff_t>(begin + granted), erased_value_);
        if (granted < sector_bytes_) {
            // Interrupted erase: the rest of the sector is in an undefined state and must be erased again.
            scramble(begin + granted, begin + sector_bytes_);
            for (std::size_t unit = begin / program_bytes_; unit < (begin + sector_bytes_) / program_bytes_; ++unit) {
                unit_programmed_[unit] = 1U;
            }
            return make_status(ErrorCode::StorageError, "simulated power loss during erase");
        }
        for (std::size_t unit = begin / program_bytes_; unit < (begin + sector_bytes_) / program_bytes_; ++unit) {
            unit_programmed_[unit] = 0U;
        }
    }
    return Status::success();
}

auto SimulatedFlashDriver::program(std::size_t offset, ConstByteSpan data) noexcept -> Status
{
    if (!geometry_valid_) {
        return make_status(ErrorCode::InvalidArgument, "simulated flash geometry is invalid");
    }
    if (!powered_) {
        return make_status(ErrorCode::StorageError, "simulated flash is powered off");
    }
    if (data.size() == 0U) {
        return Status::success();
    }
    if (data.data() == nullptr) {
        return make_status(ErrorCode::NullPointer, "flash program source is null");
    }
    if (offset % program_bytes_ != 0U || data.size() % program_bytes_ != 0U) {
        return make_status(ErrorCode::InvalidArgument, "flash program offset and length must match the program granularity");
    }
    if (offset > data_.size() || data.size() > data_.size() - offset) {
        return make_status(ErrorCode::OutOfBounds, "flash program outside the device");
    }
    for (std::size_t done = 0; done < data.size(); done += program_bytes_) {
        const auto unit = (offset + done) / program_bytes_;
        if (unit_programmed_[unit] != 0U) {
            return make_status(ErrorCode::StorageError, "flash program unit was not erased");
        }
        const auto granted = consume_budget(program_bytes_);
        if (granted == 0U) {
            // Power went away between two operations: this unit was never touched.
            return make_status(ErrorCode::StorageError, "simulated power loss before program");
        }
        unit_programmed_[unit] = 1U;
        std::memcpy(data_.data() + offset + done, data.data() + done, granted);
        if (granted < program_bytes_) {
            // Interrupted program: the remaining bytes of this unit are unreliable.
            scramble(offset + done + granted, offset + done + program_bytes_);
            return make_status(ErrorCode::StorageError, "simulated power loss during program");
        }
    }
    return Status::success();
}

auto SimulatedFlashDriver::read(std::size_t offset, ByteSpan destination) const noexcept -> Status
{
    if (!powered_) {
        return make_status(ErrorCode::StorageError, "simulated flash is powered off");
    }
    if (destination.size() == 0U) {
        return Status::success();
    }
    if (destination.data() == nullptr) {
        return make_status(ErrorCode::NullPointer, "flash read destination is null");
    }
    if (offset > data_.size() || destination.size() > data_.size() - offset) {
        return make_status(ErrorCode::OutOfBounds, "flash read outside the device");
    }
    std::memcpy(destination.data(), data_.data() + offset, destination.size());
    return Status::success();
}

auto SimulatedFlashDriver::mapped(std::size_t offset, std::size_t bytes) const noexcept -> const std::byte*
{
    if (!powered_ || offset > data_.size() || bytes > data_.size() - offset) {
        return nullptr;
    }
    return data_.data() + offset;
}

auto SimulatedFlashDriver::load_image(ConstByteSpan content) noexcept -> Status
{
    if (!geometry_valid_ || content.size() != data_.size() || content.data() == nullptr) {
        return make_status(ErrorCode::InvalidArgument, "simulated flash image size does not match the device");
    }
    std::memcpy(data_.data(), content.data(), content.size());
    for (std::size_t unit = 0; unit < unit_programmed_.size(); ++unit) {
        const auto begin = data_.begin() + static_cast<std::ptrdiff_t>(unit * program_bytes_);
        const bool erased = std::all_of(begin, begin + static_cast<std::ptrdiff_t>(program_bytes_),
            [this](std::byte b) { return b == erased_value_; });
        unit_programmed_[unit] = erased ? std::uint8_t { 0 } : std::uint8_t { 1 };
    }
    return Status::success();
}

} // namespace edgeist
