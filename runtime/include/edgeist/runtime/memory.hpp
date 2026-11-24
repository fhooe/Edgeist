#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "edgeist/runtime/model_format.hpp"
#include "edgeist/runtime/partition.hpp"
#include "edgeist/runtime/span.hpp"
#include "edgeist/runtime/status.hpp"
#include "edgeist/runtime/training_config.hpp"

namespace edgeist {

class ScratchArena {
public:
    explicit ScratchArena(ByteSpan buffer) noexcept
        : buffer_(buffer)
    {
    }

    auto reset() noexcept -> void
    {
        offset_ = 0;
        peak_ = 0;
    }

    template <typename T>
    [[nodiscard]] auto allocate(std::size_t count, T*& out, std::size_t alignment = alignof(T)) noexcept -> Status
    {
        std::size_t bytes = 0;
        if (!checked_mul(count, sizeof(T), bytes)) {
            return make_status(ErrorCode::OutOfBounds, "arena allocation size overflow");
        }
        const auto aligned = align_up(offset_, alignment);
        std::size_t end = 0;
        if (!checked_add(aligned, bytes, end) || end > buffer_.size()) {
            out = nullptr;
            return make_status(ErrorCode::OutOfMemory, "scratch arena exhausted");
        }
        out = reinterpret_cast<T*>(buffer_.data() + aligned);
        offset_ = end;
        if (offset_ > peak_) {
            peak_ = offset_;
        }
        return Status::success();
    }

    [[nodiscard]] auto allocate_bytes(std::size_t bytes, std::byte*& out, std::size_t alignment = alignof(std::max_align_t)) noexcept -> Status;
    [[nodiscard]] auto capacity() const noexcept -> std::size_t { return buffer_.size(); }
    [[nodiscard]] auto used() const noexcept -> std::size_t { return offset_; }
    [[nodiscard]] auto peak() const noexcept -> std::size_t { return peak_; }

private:
    ByteSpan buffer_ {};
    std::size_t offset_ { 0 };
    std::size_t peak_ { 0 };
};

struct MemoryReport {
    std::size_t model_flash_bytes { 0 };
    std::size_t trainable_storage_bytes { 0 };
    // SRAM taken by the trainable working copy: trainable_storage_bytes for StorageKind::Sram,
    // 0 when the image is read in place from flash or lives in external memory.
    // Not included in total_peak_sram_bytes, which keeps its pre-existing meaning.
    std::size_t trainable_sram_bytes { 0 };
    // Training: what the backward pass keeps follows the pass (training_plan.hpp,
    // doc/on_device_training.md). FullTraining plans it through all layers of the range,
    // LastLayerTraining and FrozenLayerTraining from the first trained layer on.
    // persistent_sram_bytes: the saved tensors and the dropout masks (and the state of
    // recurrent layers); temporary_bytes: the two float32 gradient buffers and the max-pool
    // indices (and the gate buffer of recurrent layers).
    std::size_t persistent_sram_bytes { 0 };
    std::size_t activation_scratch_bytes { 0 };
    std::size_t gradient_bytes { 0 };
    std::size_t optimizer_state_bytes { 0 };
    std::size_t temporary_bytes { 0 };
    // Models with skip connections (graph_plan.hpp, doc/graph_execution.md); both are 0 for
    // a plain chain and both are part of total_peak_sram_bytes.
    // Hold slots of the tensors that are read behind the layer that follows their producer,
    // in the element size of the activation buffers.
    std::size_t activation_hold_bytes { 0 };
    // Training: float32 slots in which the gradients of these tensors are summed, for the
    // tensors whose gradient the backward pass reads (training_plan.hpp).
    std::size_t gradient_hold_bytes { 0 };
    // Models with LSTM or GRU layers (recurrent_plan.hpp, doc/recurrent_layers.md); both are
    // 0 for every other model.
    // float32 hidden and cell state of the recurrent layers of the owned range. Kept between
    // calls, so it is also part of persistent_sram_bytes (and through it of the total).
    std::size_t recurrent_state_bytes { 0 };
    // Training with TrainingConfig::bptt_window > 0: float32 values that the backward pass of
    // the recurrent layers needs per cached time step. Part of total_peak_sram_bytes.
    // (The gate buffer that the recurrent layers share is part of temporary_bytes.)
    std::size_t bptt_cache_bytes { 0 };
    std::size_t total_peak_sram_bytes { 0 };
    std::size_t inference_element_bytes { 4 };
    std::size_t training_element_bytes { 4 };

    [[nodiscard]] auto to_json() const -> std::string;
};

class MemoryPlanner {
public:
    [[nodiscard]] static auto estimate(const ModelInfo& info, const TrainingConfig& config, MemoryReport& report) noexcept -> Status;
    // Same for a runtime that owns only the layer range `partition` (see partition.hpp).
    [[nodiscard]] static auto estimate(const ModelInfo& info, const TrainingConfig& config, PartitionConfig partition, MemoryReport& report) noexcept -> Status;
};

} // namespace edgeist
