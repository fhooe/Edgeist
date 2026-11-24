// On-device retraining over the embedded samples and the checkpoint commit that makes
// its result survive a reset (boards/common/app/retraining.cpp).
#pragma once

#include "app_common.hpp"

namespace edgeist::app {

#if EDGEIST_ENABLE_TRAINING
// EDGEIST_BOARD_TRAIN_EPOCHS epochs of micro-batches of EDGEIST_BOARD_BATCH_SIZE samples;
// prints the mean loss and the time per sample of every epoch.
auto retrain(const Engine& engine, const Samples& samples) noexcept -> void;

// Writes the trained weights (the SRAM working copy) as a new checkpoint generation into
// the next A/B slot and prints which one and how long it took.
auto commit_checkpoint(CheckpointManager& checkpoints, ConstByteSpan weights) noexcept -> void;
#endif

[[nodiscard]] auto source_name(CheckpointSource source) noexcept -> const char*;

} // namespace edgeist::app
