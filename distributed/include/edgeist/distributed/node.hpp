#pragma once

// Coordinator and worker roles of a layer-partitioned model.
//
// Node k owns partition k of one NMCF model (a contiguous layer range, see
// edgeist/runtime/partition.hpp). Activations travel along the chain
// 0 -> 1 -> ... -> N-1 and gradients travel back, as in the pre-v2
// Train(..., Start, Stop, com_t*) design. Node 0 is the coordinator: it owns the
// input, the training loop and every control decision. All other nodes are
// workers that answer requests.
//
// A node holds either the complete NMCF image and the complete trainable image, or
// the *partition image* of its own layers (doc/file_format.md, section 3.3): the
// headers of all layers, the parameter blocks of its own layers, and as trainable
// image its window of the complete one. Every node trains only the parameters of
// its own layers; a cluster may mix both kinds of image. With complete images the
// coordinator collects each partition's parameters before a checkpoint is committed
// and (by default) distributes the complete image, so every node persists the same
// model. With partition images every node persists the parameters it holds, and
// the coordinator reads the parameters of the others where they are
// (Coordinator::read_trainable). The commit itself is a two-phase commit over
// CheckpointManager::prepare()/finalize().
//
// Nothing here allocates after init(): the frame buffer and the float work
// buffers come from the ScratchArena passed to init().

#include <array>
#include <cstddef>
#include <cstdint>

#include "edgeist/distributed/protocol.hpp"
#include "edgeist/distributed/transport.hpp"
#include "edgeist/runtime/checkpoint.hpp"
#include "edgeist/runtime/memory.hpp"
#include "edgeist/runtime/model_runtime.hpp"
#include "edgeist/runtime/partition.hpp"

namespace edgeist::distributed {

struct NodeConfig {
    // Partition of every node, indexed by node index. The ranges must be contiguous,
    // start at layer 0 and end at the last layer. Must outlive the node.
    ConstSpan<PartitionConfig> partitions {};
    // Time to wait for the answer to a control message, and per remaining hop of the chain.
    std::uint32_t io_timeout_ms { 2000 };
    // Time to wait for answers that involve flash (Prepare, Commit, rollback).
    std::uint32_t flash_timeout_ms { 30000 };
    // Time start_session() waits for each worker's SessionAck. A worker answers only once its
    // streams to all other nodes are up; after a node restarted, the workers finish connecting
    // among themselves a few seconds after the coordinator's own streams are up.
    std::uint32_t session_timeout_ms { 30000 };
    // true: before a commit every node receives the complete trainable image, so each
    // board stores the whole model (legacy UpdateFlash behaviour) and any node can repair
    // another one. Needs complete images on every node: Node::init refuses it for a node
    // with a partition image, and such a worker refuses a session that asks for it.
    // false: workers only persist the parameters they trained.
    bool sync_full_image { true };
};

// Contiguous, complete and inside the model? InvalidArgument otherwise. Works with the
// description of a complete image and of a partition image alike (describe_partition).
[[nodiscard]] auto validate_partition_table(const ModelInfo& info, ConstSpan<PartitionConfig> partitions) noexcept -> Status;

struct NodeStats {
    std::uint32_t frames_sent { 0 };
    std::uint32_t frames_received { 0 };
    std::uint32_t errors_reported { 0 }; // Error frames this node sent
    std::uint32_t remote_errors { 0 }; // Error frames this node received
    NodeIndex last_error_origin { kNoNode }; // node named by the last Error frame received
    Status last_request_error {}; // worker: why it last answered a request with Error
};

class Node {
public:
    // `runtime` must already be initialised with partitions[transport.self()], and
    // `trainable_image` must be the SRAM image its storage backend uses: the complete
    // trainable image, or, with a partition image, the window of the node's partition
    // (possibly empty). `arena` may be the runtime's arena (call this after
    // ModelRuntime::init, which resets it). `checkpoints` is optional; without it
    // Prepare/Commit/rollback report DisabledFeature.
    [[nodiscard]] auto init(Transport& transport, ModelRuntime& runtime, ByteSpan trainable_image, const NodeConfig& config,
        ScratchArena& arena, CheckpointManager* checkpoints = nullptr) noexcept -> Status;

    [[nodiscard]] auto stats() const noexcept -> const NodeStats& { return stats_; }
    [[nodiscard]] auto session_active() const noexcept -> bool { return session_active_; }
    // True when this node holds a partition image: the parameters of its own layers only.
    [[nodiscard]] auto holds_partition_image() const noexcept -> bool { return partial_image_; }
    // Bytes init() takes from the arena for a node with this partition table.
    [[nodiscard]] static auto arena_bytes(const ModelInfo& info, ConstSpan<PartitionConfig> partitions, NodeIndex self,
        std::size_t& bytes) noexcept -> Status;

protected:
    Node() = default;

    [[nodiscard]] auto payload() const noexcept -> std::byte* { return frame_.data() + kFrameHeaderBytes; }
    [[nodiscard]] auto send(NodeIndex peer, MessageType type, std::uint32_t sequence, std::size_t payload_bytes) noexcept -> Status;
    [[nodiscard]] auto receive(NodeIndex peer, std::uint32_t timeout_ms, FrameHeader& header) noexcept -> Status;
    // Receives a frame and requires `expected` with `sequence`. An Error frame becomes the
    // status the remote node reported.
    [[nodiscard]] auto expect(NodeIndex peer, MessageType expected, std::uint32_t sequence, std::uint32_t timeout_ms,
        FrameHeader& header) noexcept -> Status;
    [[nodiscard]] auto send_ack(NodeIndex peer, MessageType acknowledged, std::uint32_t sequence, std::uint32_t value) noexcept -> Status;
    auto send_error(NodeIndex peer, std::uint32_t sequence, Status status, MessageType failed) noexcept -> void;
    [[nodiscard]] auto reload_from_checkpoint() noexcept -> Status;
    [[nodiscard]] auto chain_timeout() const noexcept -> std::uint32_t;
    // The bytes [offset, offset + bytes) of the complete trainable image in this node's image
    // (empty span when the image does not hold them). Offsets on the wire and in the layer
    // headers are offsets in the complete trainable image.
    [[nodiscard]] auto image_range(std::size_t offset, std::size_t bytes) const noexcept -> ByteSpan;

    Transport* transport_ { nullptr };
    ModelRuntime* runtime_ { nullptr };
    CheckpointManager* checkpoints_ { nullptr };
    ByteSpan image_ {};
    NodeConfig config_ {};
    ByteSpan frame_ {};
    Span<float> in_ {};
    Span<float> out_ {};
    Span<float> target_ {};
    std::array<PartitionRange, kMaxNodes> ranges_ {};
    // Window of every node's partition in the complete trainable image (trainable_window()):
    // the bytes that node trains.
    std::array<std::size_t, kMaxNodes> window_offsets_ {};
    std::array<std::size_t, kMaxNodes> window_bytes_ {};
    std::size_t image_offset_ { 0 }; // where image_ lies in the complete trainable image
    std::size_t complete_trainable_bytes_ { 0 };
    std::size_t model_output_elements_ { 0 };
    std::size_t chunk_bytes_ { 0 };
    std::uint32_t fingerprint_ { 0 };
    std::uint32_t config_hash_ { 0 };
    NodeIndex self_ { 0 };
    NodeIndex count_ { 0 };
    NodeStats stats_ {};
    NodeIndex relay_origin_ { kNoNode }; // origin of a downstream error that is being passed on
    bool session_active_ { false };
    bool partial_image_ { false };
    bool windows_known_ { false }; // window_offsets_ and window_bytes_ hold the windows of the table
    bool initialized_ { false };
};

class Coordinator final : public Node {
public:
    Coordinator() = default;

    // Handshake with every worker (model fingerprint, training configuration, partition
    // table), reset of all gradient accumulators and reconciliation of checkpoint
    // generations left over from an interrupted commit.
    [[nodiscard]] auto start_session() noexcept -> Status;
    [[nodiscard]] auto end_session() noexcept -> Status;

    // Same meaning as the ModelRuntime calls of the same name, executed across all nodes.
    [[nodiscard]] auto begin_micro_batch() noexcept -> Status;
    [[nodiscard]] auto train_sample(ConstSpan<float> input, ConstSpan<float> expected_output, float* loss_out = nullptr) noexcept -> Status;
    [[nodiscard]] auto apply_updates(std::uint32_t accumulated_samples) noexcept -> Status;
    [[nodiscard]] auto inference(ConstSpan<float> input, Span<float> output) noexcept -> Status;
    // ModelRuntime::reset_state() on every node: the hidden and cell state of all recurrent
    // layers of the model becomes zero. The state itself never leaves the node that owns the
    // layer. Needs a session; works for inference and training sessions and in every state mode.
    [[nodiscard]] auto reset_state() noexcept -> Status;

    // Collects the parameters each worker trained into this node's trainable image and,
    // with NodeConfig::sync_full_image, gives every worker the complete image. Needs the
    // complete trainable image on this node: InvalidArgument when it holds a partition
    // image (read_trainable() reads the parameters of the others instead).
    [[nodiscard]] auto sync_weights() noexcept -> Status;
    // Copies the bytes [offset, offset + destination.size()) of the complete trainable image
    // from the node that trains them: from this node's image, or from the worker whose
    // partition's window holds them (ReadTrainable, chunk by chunk). The range must lie in
    // the window of one node (trainable_window()); InvalidArgument otherwise. This is how a
    // coordinator with a partition image reads the trained parameters of the other nodes,
    // piece by piece and without a copy of the complete image. Needs a session.
    [[nodiscard]] auto read_trainable(std::size_t offset, ByteSpan destination) noexcept -> Status;
    // Writes the bytes [offset, offset + bytes) of this node's trainable image to the workers
    // whose images hold them: to every worker with NodeConfig::sync_full_image, else to the
    // worker in whose window they lie. This is for parameters that did not come from this
    // session's training: the factory weights again, or weights a tool put into this node's
    // image. Needs a session and the complete trainable image on this node (InvalidArgument with
    // a partition image). The optimizer state of the nodes stays as it is.
    [[nodiscard]] auto push_trainable(std::size_t offset, std::size_t bytes) noexcept -> Status;
    // Bytes of the complete trainable image of the model.
    [[nodiscard]] auto complete_trainable_bytes() const noexcept -> std::size_t { return complete_trainable_bytes_; }
    // A two-phase commit: all nodes switch to the new checkpoint generation or none does.
    // When this node holds the complete trainable image, sync_weights() runs first, so its
    // checkpoint holds the complete trained model; otherwise every node commits the
    // parameters it holds.
    [[nodiscard]] auto commit() noexcept -> Status;
    // Discards the current micro-batch on every node. With `rollback_weights` (forced
    // after a failed apply_updates) every node also reloads its last committed checkpoint.
    [[nodiscard]] auto abort(bool rollback_weights = false) noexcept -> Status;

    // Checkpoint generation all nodes agreed on (0: factory weights).
    [[nodiscard]] auto generation() const noexcept -> std::uint32_t { return generation_; }
    [[nodiscard]] auto needs_abort() const noexcept -> bool { return needs_abort_; }

private:
    [[nodiscard]] auto require_ready() const noexcept -> Status;
    [[nodiscard]] auto broadcast_and_collect(MessageType type, std::size_t payload_bytes, std::uint32_t timeout_ms) noexcept -> Status;
    [[nodiscard]] auto request_ack(NodeIndex worker, MessageType type, std::size_t payload_bytes, std::uint32_t timeout_ms) noexcept -> Status;
    // ReadTrainable of the bytes [offset, offset + destination.size()) of the complete
    // trainable image from `worker`, into `destination`.
    [[nodiscard]] auto pull_range(NodeIndex worker, std::size_t offset, ByteSpan destination) noexcept -> Status;
    // Pulls into / pushes from this node's own image.
    [[nodiscard]] auto pull_into_image(NodeIndex worker, std::size_t offset, std::size_t bytes) noexcept -> Status;
    [[nodiscard]] auto push_range(NodeIndex worker, std::size_t offset, std::size_t bytes) noexcept -> Status;
    [[nodiscard]] auto reconcile_generations() noexcept -> Status;
    [[nodiscard]] auto two_phase_commit(std::uint32_t sequence) noexcept -> Status;
    [[nodiscard]] auto fail(Status status) noexcept -> Status;

    std::array<std::uint32_t, kMaxNodes> worker_latest_ {};
    std::array<std::uint32_t, kMaxNodes> worker_prepared_ {};
    std::uint32_t sequence_ { 0 };
    std::uint32_t generation_ { 0 };
    bool training_session_ { false };
    bool needs_abort_ { false };
    bool weights_diverged_ { false };
};

class Worker final : public Node {
public:
    Worker() = default;

    // Waits up to `timeout_ms` for one request and handles it. A request that fails is
    // answered with an Error frame and its status is returned as well. Timeout means
    // that nothing arrived (or, for a chained request, that the next node did not answer).
    [[nodiscard]] auto serve_once(std::uint32_t timeout_ms) noexcept -> Status;
    // Serves requests until the coordinator ends the session (success), the stream to the
    // coordinator breaks (TransportError) or nothing arrives for `idle_timeout_ms`
    // (Timeout). Requests that fail are reported to the requester and do not end the
    // loop; neither does the loss of a neighbour in the chain.
    [[nodiscard]] auto serve(std::uint32_t idle_timeout_ms) noexcept -> Status;
    [[nodiscard]] auto session_ended() const noexcept -> bool { return session_ended_; }

private:
    [[nodiscard]] auto step(std::uint32_t timeout_ms, bool& link_event) noexcept -> Status;
    [[nodiscard]] auto dispatch(NodeIndex peer, const FrameHeader& header) noexcept -> Status;
    [[nodiscard]] auto on_start_session(const FrameHeader& header) noexcept -> Status;
    [[nodiscard]] auto on_train(const FrameHeader& header) noexcept -> Status;
    [[nodiscard]] auto on_inference(const FrameHeader& header) noexcept -> Status;
    [[nodiscard]] auto on_begin_batch(const FrameHeader& header) noexcept -> Status;
    [[nodiscard]] auto on_update(const FrameHeader& header) noexcept -> Status;
    [[nodiscard]] auto on_reset_state(const FrameHeader& header) noexcept -> Status;
    [[nodiscard]] auto on_gradient_norm(const FrameHeader& header) noexcept -> Status;
    [[nodiscard]] auto on_read_trainable(const FrameHeader& header) noexcept -> Status;
    [[nodiscard]] auto on_write_trainable(const FrameHeader& header) noexcept -> Status;
    [[nodiscard]] auto on_prepare(const FrameHeader& header) noexcept -> Status;
    [[nodiscard]] auto on_commit(const FrameHeader& header) noexcept -> Status;
    [[nodiscard]] auto on_abort(const FrameHeader& header) noexcept -> Status;

    std::uint32_t last_sequence_ { 0 };
    NodeIndex lost_peer_ { kNoNode };
    bool training_session_ { false };
    bool prepared_in_session_ { false };
    bool session_ended_ { false };
};

} // namespace edgeist::distributed
