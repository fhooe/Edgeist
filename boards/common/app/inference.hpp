// Inference over the embedded samples (boards/common/app/inference.cpp).
#pragma once

#include "app_common.hpp"

namespace edgeist::app {

// Runs every sample through `engine` and prints one line per sample and a summary:
// accuracy, mean loss, mean and worst time per sample. `label` names the run
// ("before training", ...). Stops the application on an error.
auto evaluate(const Engine& engine, const Samples& samples, LossKind loss_kind, const char* label) noexcept -> void;

} // namespace edgeist::app
