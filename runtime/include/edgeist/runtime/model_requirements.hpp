#pragma once

// What this runtime requires of a valid model before it executes it, as far as
// quantisation and parameter blocks are concerned (doc/quantisation.md).
//
// These are not pending features (pending_features.hpp) but rules of the runtime: the
// format allows more than the runtime gives a meaning to. resolve_partition() calls
// require_executable_parameters(), and through resolve_partition() so do
// ModelRuntime::init, MemoryPlanner::estimate and the distributed nodes: a model that
// breaks a rule is turned down before any buffer is planned, with a Status that names it.
//
// Parameter blocks (require_supported_parameter_blocks):
//
//   - A weight block or a bias block is entirely trainable (it lies in the trainable
//     image) or entirely frozen (it lies in the model image and is read in place). The two
//     blocks of a layer are independent. A block that is split into a frozen and a
//     trainable part is rejected: the format does not say which values are the frozen ones.
//     This holds for every layer with parameters, LSTM and GRU included: their weight block
//     is W_ih followed by W_hh, their bias block b_ih followed by b_hh.
//
// Quantisation (require_supported_quantisation). Every scale is optional per tensor and
// per layer; what is not given comes from QuantizationConfig. Rejected is what would have
// no defined meaning:
//
//   - weight scales on a layer other than Linear and Conv2d;
//   - weight scales for weights that are not stored as int8;
//   - weight scales together with a bias that is not stored as float32 (an int8 bias would
//     need a scale of its own);
//   - a bias in another encoding than the weights, unless it is float32, and any such
//     difference on a layer other than Linear and Conv2d;
//   - scales of any kind in a model with LSTM or GRU layers, which are not quantised.

#include "edgeist/runtime/model_format.hpp"
#include "edgeist/runtime/status.hpp"

namespace edgeist {

// UnsupportedLayer for a parameter block with a frozen and a trainable part.
[[nodiscard]] auto require_supported_parameter_blocks(const ModelInfo& info) noexcept -> Status;

// UnsupportedLayer or UnsupportedDataEncoding for quantisation parameters that the runtime
// gives no meaning to (the list above).
[[nodiscard]] auto require_supported_quantisation(const ModelInfo& info) noexcept -> Status;

// Both, in this order.
[[nodiscard]] auto require_executable_parameters(const ModelInfo& info) noexcept -> Status;

// True when the model gives a scale for its input, for the output of a layer or for the
// weights of a layer.
[[nodiscard]] auto model_specifies_scales(const ModelInfo& info) noexcept -> bool;

} // namespace edgeist
