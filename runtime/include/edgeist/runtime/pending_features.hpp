#pragma once

// Features of model-format layout 3 that the reader accepts (ModelView::validate) but that
// this runtime does not execute yet.
//
// Each reject_* function is the only place that turns one feature down. The work that
// implements a feature deletes its function and its line in require_executable_model();
// nothing else in the runtime repeats these checks.
//
//   function                   rejects                                  lifted by (doc/next_version_plan.md)
//   (none at present)
//
// Mul layers were the last entry (reject_mul_layers); they are executed since the
// squeeze-and-excitation blocks of MobileNetV3 (layers/mul_layer.hpp).
//
// require_executable_model() runs all of them. resolve_partition() calls it, and through
// resolve_partition() so do ModelRuntime::init, MemoryPlanner::estimate and the distributed
// nodes: none of them plans buffers or partitions for a model the runtime could not run.
//
// Add layers and predecessor tables other than the plain chain are executed since work
// package 3 (graph execution). What remains unsupported about graphs is not pending but
// a property of the runtime, and is checked by require_supported_graph() in graph_plan.hpp.
//
// Quantisation stored in the model (scales, zero points, a float32 bias) and frozen
// parameter blocks are executed since work package 7. What the runtime does not give a
// meaning to there is checked by require_executable_parameters() in model_requirements.hpp.
//
// LSTM and GRU layers are executed since work package 6 (recurrent layers). Which training
// configurations they allow is checked by plan_recurrent_layers() in recurrent_plan.hpp.

#include "edgeist/runtime/model_format.hpp"
#include "edgeist/runtime/status.hpp"

namespace edgeist::pending {

// All of the above, in this order: the first feature found decides the message. With no
// pending feature it accepts every model that ModelView::validate accepted.
[[nodiscard]] auto require_executable_model(const ModelInfo& info) noexcept -> Status;

} // namespace edgeist::pending
