#pragma once

// The device side of "train on the PC and on the device, then compare".
//
// run_case() takes the four files of a case as memory spans (model image, trainable
// image, data set, recipe), evaluates the model on the evaluation split, trains it as the
// recipe says, evaluates again and reports everything as a text log (text.hpp): the
// configuration, the memory plan, the loss of every step, the accuracy before and after,
// the model outputs for the evaluation samples and the trained parameters. The host
// executable (host/main.cpp) and the NUCLEO-H563ZI firmware
// (boards/common/app/app_train_compare.cpp) call this one function; what the host
// program logs is what the same code logs on the microcontroller, bit for bit (the runtime's
// exp(), log() and tanh() are its own, edgeist/runtime/math.hpp).
//
// Memory: the caller provides all of it in a Workspace. Nothing is allocated in the
// evaluation and training loops. As everywhere in Edgeist, ModelInfo and ModelRuntime
// keep per-layer tables in std::vector, filled once at start-up. No exceptions, no RTTI.
//
// Built without training support (EDGEIST_ENABLE_TRAINING=OFF) the function evaluates
// the model before training and says in the log that training is compiled out.
//
// Distributed: with RunOptions::cluster, run_case() is node 0 of a cluster and computes
// through an edgeist::distributed::Coordinator instead of a local runtime; every other node
// runs a CaseWorker with the same recipe and partition table. Every node may hold the
// partition image of its own layers instead of the complete images (doc/file_format.md,
// section 3.3; split_case.py writes them): then the model can be larger than any one node, and
// node 0 reads the trained parameters for its log from the nodes that trained them. The log is
// the same, so compare.py compares a cluster with the PC exactly like one device (fp32 cases).

#include <cstddef>
#include <cstdint>
#include <optional>

#include "edgeist/distributed/node.hpp"
#include "edgeist/runtime/memory.hpp"
#include "edgeist/runtime/model_format.hpp"
#include "edgeist/runtime/model_runtime.hpp"
#include "edgeist/runtime/partition.hpp"
#include "edgeist/runtime/span.hpp"
#include "edgeist/runtime/status.hpp"
#include "edgeist/runtime/storage.hpp"
#include "edgeist/runtime/training_config.hpp"

#include "train_compare/text.hpp"

namespace edgeist::train_compare {

// Version of the log format, written in the first line.
inline constexpr std::uint32_t kLogFormat = 1;

// The files of a case, as export_case.py writes them. On a microcontroller they lie in flash.
struct CaseFiles {
    ConstByteSpan model; // model.hex, or the partition image of the node (nodes/node<k>/model.hex)
    ConstByteSpan trainable; // model_trainable.hex, the weights training starts from (of a partition image: its window)
    ConstByteSpan dataset; // dataset.bin
    ConstByteSpan recipe; // recipe.bin
};

// All writable memory of a run.
struct Workspace {
    // Activations, gradients and optimizer state of the runtime, and in front of them the
    // float32 buffers for one sample, one output and one target. Requirements::arena_bytes
    // says how much a case needs.
    ByteSpan arena;
    // Working copy of the trainable image; at least as large as CaseFiles::trainable.
    ByteSpan weights;
    // One log line; at least kMinLineChars characters.
    Span<char> line;
};

// Optional clock for the "time" lines of the log: microseconds since any fixed moment.
// The lines report the time spent in the calls of the runtime (inference; train_sample and
// apply_updates), without loading samples and writing the log. Without a clock there are
// no such lines, and the log of a case is the same text on every run.
using ClockMicros = std::uint64_t (*)(void* context) noexcept;

// Optional progress lines for a status display (on a board: edgeist_net_status(), shown by
// the MCBSTM32F200): short German text, a few per run.
using StatusLine = void (*)(void* context, const char* text) noexcept;

// A distributed run: run_case() is node 0 of a cluster whose transport is connected.
struct ClusterRun {
    distributed::Transport* transport { nullptr };
    // One entry per node, contiguous from layer 0 to the last layer, cut only where the
    // model allows it (not inside a skip connection).
    ConstSpan<PartitionConfig> partitions {};
    std::uint32_t io_timeout_ms { 2000 };
};

struct RunOptions {
    bool log_outputs { true }; // "out" lines: model outputs of every evaluation sample
    bool log_parameters { true }; // "p" lines: trained parameters
    bool plan_only { false }; // stop after the memory plan: nothing is executed
    ClockMicros clock { nullptr };
    void* clock_context { nullptr };
    const ClusterRun* cluster { nullptr }; // distributed run (node 0); nullptr: one device
    StatusLine status { nullptr };
    void* status_context { nullptr };
};

// What a case needs, from its files alone.
struct Requirements {
    MemoryReport memory {}; // the runtime's plan for the recipe
    std::size_t sample_buffer_bytes { 0 }; // input, output and target buffer
    std::size_t arena_bytes { 0 }; // memory.total_peak_sram_bytes + sample buffers + alignment reserve
    std::size_t weights_bytes { 0 }; // size of the trainable image
    std::size_t flash_bytes { 0 }; // the four files together
};

// Numbers for the caller's own report; the log holds all of them and more.
struct RunSummary {
    std::uint32_t eval_count { 0 };
    std::uint32_t correct_before { 0 };
    std::uint32_t correct_after { 0 };
    std::uint32_t steps { 0 }; // optimizer steps that were executed
    float first_step_loss { 0.0F };
    float last_step_loss { 0.0F };
    std::size_t arena_peak_bytes { 0 }; // of the runtime's part of the arena, plus the sample buffers
    bool trained { false };
};

// Parses and checks the four files and plans the memory. Executes nothing. With the
// partition image of one node (doc/file_format.md, section 3.3) the plan is that of its layers.
[[nodiscard]] auto case_requirements(const CaseFiles& files, Requirements& out) -> Status;

// What node `node` of a distributed run with this partition table needs, from the model image
// and the recipe (the data set is not looked at): the runtime's plan for its layers, and in
// arena_bytes also the buffers of the protocol (Node::arena_bytes) and, on node 0, the sample
// buffers of the coordinator. weights_bytes is the trainable image of the node: the window of
// its layers in the complete trainable image (with a complete model image as well).
[[nodiscard]] auto node_requirements(const CaseFiles& files, ConstSpan<PartitionConfig> partitions, std::size_t node, Requirements& out) -> Status;

// Runs the case and writes the log to `sink`. On an error the log ends with an "error"
// line and "end status=failed", and the Status is returned.
[[nodiscard]] auto run_case(const CaseFiles& files, const Workspace& workspace, LineSink& sink, const RunOptions& options = {},
    RunSummary* summary = nullptr) -> Status;

// A worker node of a distributed run (node 1, 2, ... of the partition table). It needs the
// model, the trainable image and the recipe of the case, not the data set (CaseFiles::dataset
// may be empty), and sets up the runtime of its own partition with the training
// configuration of the recipe, which the coordinator checks at the start of a session.
// Workspace::line is not used.
class CaseWorker {
public:
    CaseWorker() = default;
    CaseWorker(const CaseWorker&) = delete;
    auto operator=(const CaseWorker&) -> CaseWorker& = delete;

    [[nodiscard]] auto init(const CaseFiles& files, const Workspace& workspace, distributed::Transport& transport,
        ConstSpan<PartitionConfig> partitions, std::uint32_t io_timeout_ms = 2000) -> Status;
    // Serves the coordinator until a session ends (success) or a stream to the coordinator
    // is lost or nothing arrives for `idle_timeout_ms` (the error).
    [[nodiscard]] auto serve(std::uint32_t idle_timeout_ms) -> Status;
    [[nodiscard]] auto stats() const noexcept -> const distributed::NodeStats& { return worker_.stats(); }
    [[nodiscard]] auto partition() const noexcept -> PartitionConfig { return partition_; }
    // Peak use of the workspace arena: what this node needs on a board.
    [[nodiscard]] auto arena_peak() const noexcept -> std::size_t { return arena_.has_value() ? arena_->peak() : 0U; }

private:
    TrainingConfig config_ {};
    PartitionConfig partition_ {};
    distributed::NodeConfig node_config_ {};
    std::optional<ScratchArena> arena_;
    std::optional<SramStorage> storage_;
    ModelRuntime runtime_;
    distributed::Worker worker_;
};

} // namespace edgeist::train_compare
