#include "edgeist/distributed/node.hpp"

#include "edgeist/runtime/partition_image.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace edgeist::distributed {

namespace {

    constexpr std::size_t kMinChunkBytes = 256;
    constexpr std::size_t kFloatBytes = sizeof(float);

    struct BufferPlan {
        std::size_t frame_bytes { 0 };
        std::size_t chunk_bytes { 0 };
        std::size_t in_elements { 0 };
        std::size_t out_elements { 0 };
        std::size_t target_elements { 0 };
    };

    [[nodiscard]] auto resolve_table(const ModelInfo& info, ConstSpan<PartitionConfig> partitions,
        std::array<PartitionRange, kMaxNodes>& ranges) noexcept -> Status
    {
        if (partitions.data() == nullptr || partitions.empty() || partitions.size() > kMaxNodes) {
            return make_status(ErrorCode::InvalidArgument, "partition table needs one entry per node (1 to 16 nodes)");
        }
        std::size_t expected_first = 0;
        for (std::size_t i = 0; i < partitions.size(); ++i) {
            // Every node resolves the whole table, a node with a partition image as well: the
            // ranges of the others need the layer headers only. ModelRuntime::init has resolved
            // the node's own range with resolve_partition().
            EDGEIST_RETURN_IF_ERROR(describe_partition(info, partitions[i], ranges[i]));
            if (ranges[i].first != expected_first) {
                return make_status(ErrorCode::InvalidArgument, "partitions must be contiguous and start at layer 0");
            }
            expected_first = ranges[i].last;
        }
        if (!ranges[partitions.size() - 1U].owns_last_layer) {
            return make_status(ErrorCode::InvalidArgument, "the last partition must end at the last layer of the model");
        }
        return Status::success();
    }

    // Largest payload node `node` ever sends or receives, apart from weight chunks.
    [[nodiscard]] auto payload_capacity(const std::array<PartitionRange, kMaxNodes>& ranges, std::size_t count, std::size_t node) noexcept -> std::size_t
    {
        const auto widest = std::max(ranges[node].input_elements, ranges[node].output_elements);
        const auto target_elements = ranges[count - 1U].output_elements;
        return std::max({
            kTrainFixedBytes + kFloatBytes * (widest + target_elements),
            kBackwardFixedBytes + kFloatBytes * widest,
            kInferenceFixedBytes + kFloatBytes * std::max(widest, target_elements),
            kTrainableFixedBytes + kMinChunkBytes,
            kStartSessionBytes,
        });
    }

    [[nodiscard]] auto plan_buffers(const std::array<PartitionRange, kMaxNodes>& ranges, std::size_t count, NodeIndex self) noexcept -> BufferPlan
    {
        BufferPlan plan;
        plan.in_elements = ranges[self].input_elements;
        plan.out_elements = ranges[self].output_elements;
        plan.target_elements = ranges[count - 1U].output_elements;
        const auto payload = payload_capacity(ranges, count, self);
        plan.frame_bytes = kFrameHeaderBytes + payload;
        // A weight chunk must fit the frame buffer of every node, and all nodes must agree
        // on its size without negotiating: the smallest buffer in the cluster decides.
        std::size_t smallest = payload;
        for (std::size_t node = 0; node < count; ++node) {
            smallest = std::min(smallest, payload_capacity(ranges, count, node));
        }
        plan.chunk_bytes = smallest - kTrainableFixedBytes;
        return plan;
    }

    [[nodiscard]] auto error_code_from_wire(std::uint32_t value) noexcept -> ErrorCode
    {
        if (value == 0U || value > static_cast<std::uint32_t>(ErrorCode::ChecksumMismatch)) {
            return ErrorCode::ProtocolError;
        }
        return static_cast<ErrorCode>(value);
    }

    [[nodiscard]] auto as_const(ByteSpan bytes) noexcept -> ConstByteSpan
    {
        return ConstByteSpan(bytes.data(), bytes.size());
    }

    [[nodiscard]] auto as_const(Span<float> values) noexcept -> ConstSpan<float>
    {
        return ConstSpan<float>(values.data(), values.size());
    }

} // namespace

auto validate_partition_table(const ModelInfo& info, ConstSpan<PartitionConfig> partitions) noexcept -> Status
{
    std::array<PartitionRange, kMaxNodes> ranges {};
    return resolve_table(info, partitions, ranges);
}

auto Node::arena_bytes(const ModelInfo& info, ConstSpan<PartitionConfig> partitions, NodeIndex self, std::size_t& bytes) noexcept -> Status
{
    std::array<PartitionRange, kMaxNodes> ranges {};
    EDGEIST_RETURN_IF_ERROR(resolve_table(info, partitions, ranges));
    if (self >= partitions.size()) {
        return make_status(ErrorCode::InvalidArgument, "node index is not in the partition table");
    }
    const auto plan = plan_buffers(ranges, partitions.size(), self);
    bytes = plan.frame_bytes + kFloatBytes * (plan.in_elements + plan.out_elements + plan.target_elements) + 4U * alignof(std::max_align_t);
    return Status::success();
}

auto Node::init(Transport& transport, ModelRuntime& runtime, ByteSpan trainable_image, const NodeConfig& config,
    ScratchArena& arena, CheckpointManager* checkpoints) noexcept -> Status
{
    initialized_ = false;
    session_active_ = false;
    const auto& info = runtime.model_view().info();
    if (info.layers.empty()) {
        return make_status(ErrorCode::NotInitialized, "the runtime must be initialised before the node");
    }
    self_ = transport.self();
    count_ = transport.node_count();
    if (count_ == 0U || count_ > kMaxNodes || self_ >= count_) {
        return make_status(ErrorCode::InvalidArgument, "transport reports an invalid node index or node count");
    }
    if (config.partitions.size() != count_) {
        return make_status(ErrorCode::InvalidArgument, "partition table must have one entry per node of the transport");
    }
    EDGEIST_RETURN_IF_ERROR(resolve_table(info, config.partitions, ranges_));
    if (runtime.partition().first != ranges_[self_].first || runtime.partition().last != ranges_[self_].last) {
        return make_status(ErrorCode::InvalidArgument, "the runtime was initialised with a different partition than the table assigns to this node");
    }
    if ((trainable_image.data() == nullptr && !trainable_image.empty()) || trainable_image.size() != info.trainable_bytes) {
        return make_status(ErrorCode::InvalidArgument,
            "trainable image must be the SRAM image of the node's model image: the complete one, or the window of a partition image");
    }
    if (info.partition_image.partial && config.sync_full_image) {
        return make_status(ErrorCode::InvalidArgument,
            "a node with a partition image holds the parameters of its own layers only: set NodeConfig::sync_full_image to false");
    }
    if (config.io_timeout_ms == 0U || config.flash_timeout_ms == 0U || config.session_timeout_ms == 0U) {
        return make_status(ErrorCode::InvalidArgument, "node timeouts must be non-zero");
    }
    // Which bytes of the complete trainable image each node trains. A partition image always
    // has windows (ModelView::validate checked its own); a complete image whose trainable blocks
    // are not stored in the order of the layers has none, and then read_trainable() is not
    // available, which nothing else needs.
    windows_known_ = true;
    for (std::size_t node = 0; node < count_ && windows_known_; ++node) {
        windows_known_ = trainable_window(info, ranges_[node].first, ranges_[node].last, window_offsets_[node], window_bytes_[node]).ok();
        // Every parameter block of the node's layers lies in its window (then, the windows lying
        // one behind the other, every other block outside of it).
        std::size_t cursor = 0;
        ParameterBlock block;
        while (windows_known_ && next_parameter_block(info, ranges_[node], cursor, block)) {
            windows_known_ = block.offset >= window_offsets_[node] && block.offset - window_offsets_[node] <= window_bytes_[node]
                && block.bytes <= window_bytes_[node] - (block.offset - window_offsets_[node]);
        }
    }
    if (!windows_known_ && info.partition_image.partial) {
        return make_status(ErrorCode::InvalidModel, "the trainable windows of the partition table cannot be determined");
    }

    const auto plan = plan_buffers(ranges_, count_, self_);
    std::byte* frame = nullptr;
    float* in = nullptr;
    float* out = nullptr;
    float* target = nullptr;
    EDGEIST_RETURN_IF_ERROR(arena.allocate_bytes(plan.frame_bytes, frame));
    EDGEIST_RETURN_IF_ERROR(arena.allocate(plan.in_elements, in));
    EDGEIST_RETURN_IF_ERROR(arena.allocate(plan.out_elements, out));
    EDGEIST_RETURN_IF_ERROR(arena.allocate(plan.target_elements, target));
    frame_ = ByteSpan(frame, plan.frame_bytes);
    in_ = Span<float>(in, plan.in_elements);
    out_ = Span<float>(out, plan.out_elements);
    target_ = Span<float>(target, plan.target_elements);
    chunk_bytes_ = plan.chunk_bytes;
    model_output_elements_ = plan.target_elements;

    transport_ = &transport;
    runtime_ = &runtime;
    checkpoints_ = checkpoints;
    image_ = trainable_image;
    image_offset_ = info.partition_image.trainable_offset;
    complete_trainable_bytes_ = info.partition_image.complete_trainable_bytes;
    partial_image_ = info.partition_image.partial;
    config_ = config;
    // The identity of the complete model: nodes with complete images and nodes with partition
    // images of the same model agree on it.
    fingerprint_ = complete_model_fingerprint(info, runtime.model_view().model_bytes());
    config_hash_ = training_config_hash(runtime.training_config());
    stats_ = {};
    initialized_ = true;
    return Status::success();
}

auto Node::send(NodeIndex peer, MessageType type, std::uint32_t sequence, std::size_t payload_bytes) noexcept -> Status
{
    const FrameHeader header { type, self_, sequence, static_cast<std::uint32_t>(payload_bytes) };
    EDGEIST_RETURN_IF_ERROR(send_frame(*transport_, peer, frame_, header));
    ++stats_.frames_sent;
    return Status::success();
}

auto Node::receive(NodeIndex peer, std::uint32_t timeout_ms, FrameHeader& header) noexcept -> Status
{
    EDGEIST_RETURN_IF_ERROR(recv_frame(*transport_, peer, frame_, timeout_ms, header));
    ++stats_.frames_received;
    return Status::success();
}

auto Node::expect(NodeIndex peer, MessageType expected, std::uint32_t sequence, std::uint32_t timeout_ms, FrameHeader& header) noexcept -> Status
{
    EDGEIST_RETURN_IF_ERROR(receive(peer, timeout_ms, header));
    if (header.type == MessageType::Error) {
        if (header.payload_bytes != kErrorBytes) {
            return make_status(ErrorCode::ProtocolError, "malformed Error message");
        }
        ++stats_.remote_errors;
        stats_.last_error_origin = static_cast<NodeIndex>(payload()[4]);
        relay_origin_ = stats_.last_error_origin;
        return make_status(error_code_from_wire(get_u32(payload())), "a remote node reported an error");
    }
    if (header.type != expected) {
        return make_status(ErrorCode::ProtocolError, "unexpected message type in reply");
    }
    if (header.sequence != sequence) {
        return make_status(ErrorCode::ProtocolError, "reply does not belong to the pending request");
    }
    return Status::success();
}

auto Node::send_ack(NodeIndex peer, MessageType acknowledged, std::uint32_t sequence, std::uint32_t value) noexcept -> Status
{
    put_u32(payload(), static_cast<std::uint32_t>(acknowledged));
    put_u32(payload() + 4, value);
    return send(peer, MessageType::Ack, sequence, kAckBytes);
}

auto Node::send_error(NodeIndex peer, std::uint32_t sequence, Status status, MessageType failed) noexcept -> void
{
    // An error that came from further down the chain keeps the node that raised it.
    const NodeIndex origin = relay_origin_ != kNoNode ? relay_origin_ : self_;
    relay_origin_ = kNoNode;
    put_u32(payload(), static_cast<std::uint32_t>(status.code));
    payload()[4] = static_cast<std::byte>(origin);
    payload()[5] = static_cast<std::byte>(failed);
    payload()[6] = std::byte { 0 };
    payload()[7] = std::byte { 0 };
    if (send(peer, MessageType::Error, sequence, kErrorBytes).ok()) {
        ++stats_.errors_reported;
    }
}

auto Node::reload_from_checkpoint() noexcept -> Status
{
    if (checkpoints_ == nullptr) {
        return make_status(ErrorCode::DisabledFeature, "node has no checkpoint manager to roll back to");
    }
    return checkpoints_->load_latest(image_);
}

auto Node::image_range(std::size_t offset, std::size_t bytes) const noexcept -> ByteSpan
{
    if (offset < image_offset_ || offset - image_offset_ > image_.size() || bytes > image_.size() - (offset - image_offset_)) {
        return ByteSpan();
    }
    return image_.subspan(offset - image_offset_, bytes);
}

auto Node::chain_timeout() const noexcept -> std::uint32_t
{
    const std::uint32_t hops = static_cast<std::uint32_t>(count_ - 1U - self_);
    const std::uint64_t total = static_cast<std::uint64_t>(config_.io_timeout_ms) * (hops == 0U ? 1U : hops);
    return total >= kWaitForever ? kWaitForever - 1U : static_cast<std::uint32_t>(total);
}

// --- Coordinator ---------------------------------------------------------------

auto Coordinator::require_ready() const noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "coordinator not initialized");
    }
    if (!session_active_) {
        return make_status(ErrorCode::NotInitialized, "no session: call start_session() first");
    }
    if (needs_abort_) {
        return make_status(ErrorCode::InvalidArgument, "the previous operation failed: call abort() before continuing");
    }
    return Status::success();
}

auto Coordinator::fail(Status status) noexcept -> Status
{
    needs_abort_ = true;
    return status;
}

auto Coordinator::broadcast_and_collect(MessageType type, std::size_t payload_bytes, std::uint32_t timeout_ms) noexcept -> Status
{
    if (count_ == 1U) {
        return Status::success();
    }
    ++sequence_;
    const FrameHeader header { type, self_, sequence_, static_cast<std::uint32_t>(payload_bytes) };
    EDGEIST_RETURN_IF_ERROR(finish_frame(frame_, header));
    // broadcast() tries every worker, and every worker is asked for its answer even after
    // a failure, so no stream is left with an unread reply.
    Status first = transport_->broadcast(ConstByteSpan(frame_.data(), kFrameHeaderBytes + payload_bytes));
    stats_.frames_sent += static_cast<std::uint32_t>(count_ - 1U);
    for (NodeIndex worker = 1; worker < count_; ++worker) {
        FrameHeader reply;
        const auto status = expect(worker, MessageType::Ack, sequence_, timeout_ms, reply);
        if (!status.ok() && first.ok()) {
            first = status;
        }
    }
    return first;
}

auto Coordinator::request_ack(NodeIndex worker, MessageType type, std::size_t payload_bytes, std::uint32_t timeout_ms) noexcept -> Status
{
    ++sequence_;
    EDGEIST_RETURN_IF_ERROR(send(worker, type, sequence_, payload_bytes));
    FrameHeader reply;
    return expect(worker, MessageType::Ack, sequence_, timeout_ms, reply);
}

auto Coordinator::pull_range(NodeIndex worker, std::size_t offset, ByteSpan destination) noexcept -> Status
{
    const std::size_t bytes = destination.size();
    if (offset > complete_trainable_bytes_ || bytes > complete_trainable_bytes_ - offset) {
        return make_status(ErrorCode::OutOfBounds, "weight range outside the complete trainable image");
    }
    for (std::size_t done = 0; done < bytes;) {
        const auto count = std::min(chunk_bytes_, bytes - done);
        ++sequence_;
        put_u32(payload(), static_cast<std::uint32_t>(offset + done));
        put_u32(payload() + 4, static_cast<std::uint32_t>(count));
        EDGEIST_RETURN_IF_ERROR(send(worker, MessageType::ReadTrainable, sequence_, kTrainableFixedBytes));
        FrameHeader reply;
        EDGEIST_RETURN_IF_ERROR(expect(worker, MessageType::TrainableData, sequence_, config_.io_timeout_ms, reply));
        if (reply.payload_bytes != kTrainableFixedBytes + count || get_u32(payload()) != offset + done || get_u32(payload() + 4) != count) {
            return make_status(ErrorCode::ProtocolError, "TrainableData does not match the requested range");
        }
        std::memcpy(destination.data() + done, payload() + kTrainableFixedBytes, count);
        done += count;
    }
    return Status::success();
}

auto Coordinator::pull_into_image(NodeIndex worker, std::size_t offset, std::size_t bytes) noexcept -> Status
{
    const auto target = image_range(offset, bytes);
    if (bytes != 0U && target.data() == nullptr) {
        return make_status(ErrorCode::OutOfBounds, "weight range outside the trainable image of this node");
    }
    return pull_range(worker, offset, target);
}

auto Coordinator::push_range(NodeIndex worker, std::size_t offset, std::size_t bytes) noexcept -> Status
{
    const auto source = image_range(offset, bytes);
    if (bytes != 0U && source.data() == nullptr) {
        return make_status(ErrorCode::OutOfBounds, "weight range outside the trainable image of this node");
    }
    for (std::size_t done = 0; done < bytes;) {
        const auto count = std::min(chunk_bytes_, bytes - done);
        put_u32(payload(), static_cast<std::uint32_t>(offset + done));
        put_u32(payload() + 4, static_cast<std::uint32_t>(count));
        std::memcpy(payload() + kTrainableFixedBytes, source.data() + done, count);
        EDGEIST_RETURN_IF_ERROR(request_ack(worker, MessageType::WriteTrainable, kTrainableFixedBytes + count, config_.io_timeout_ms));
        done += count;
    }
    return Status::success();
}

auto Coordinator::read_trainable(std::size_t offset, ByteSpan destination) noexcept -> Status
{
    EDGEIST_RETURN_IF_ERROR(require_ready());
    const std::size_t bytes = destination.size();
    if (bytes != 0U && destination.data() == nullptr) {
        return make_status(ErrorCode::NullPointer, "destination of read_trainable is null");
    }
    if (offset > complete_trainable_bytes_ || bytes > complete_trainable_bytes_ - offset) {
        return make_status(ErrorCode::OutOfBounds, "weight range outside the complete trainable image");
    }
    if (bytes == 0U) {
        return Status::success();
    }
    if (!windows_known_) {
        return make_status(ErrorCode::InvalidArgument,
            "the trainable image is not stored in the order of the layers: the nodes have no windows to read from (use sync_weights())");
    }
    // The node whose window holds the range trains these bytes; the windows of the table lie one
    // behind the other (trainable_window()).
    for (NodeIndex node = 0; node < count_; ++node) {
        const auto first = window_offsets_[node];
        if (offset < first || offset - first >= window_bytes_[node]) {
            continue;
        }
        if (bytes > window_bytes_[node] - (offset - first)) {
            return make_status(ErrorCode::InvalidArgument, "the range of read_trainable crosses the windows of two nodes");
        }
        if (node == self_) {
            const auto source = image_range(offset, bytes);
            if (source.data() == nullptr) {
                return make_status(ErrorCode::OutOfBounds, "weight range outside the trainable image of this node");
            }
            std::memcpy(destination.data(), source.data(), bytes);
            return Status::success();
        }
        const auto status = pull_range(node, offset, destination);
        return status.ok() ? status : fail(status);
    }
    return make_status(ErrorCode::InvalidArgument, "the range of read_trainable lies in no window of the partition table");
}

auto Coordinator::push_trainable(std::size_t offset, std::size_t bytes) noexcept -> Status
{
    EDGEIST_RETURN_IF_ERROR(require_ready());
    if (partial_image_) {
        return make_status(ErrorCode::InvalidArgument, "this node holds a partition image: it has no parameters of the other nodes to write");
    }
    if (offset > complete_trainable_bytes_ || bytes > complete_trainable_bytes_ - offset) {
        return make_status(ErrorCode::OutOfBounds, "weight range outside the complete trainable image");
    }
    if (!config_.sync_full_image && !windows_known_) {
        return make_status(ErrorCode::InvalidArgument,
            "the trainable image is not stored in the order of the layers: the nodes have no windows to write to (use sync_full_image)");
    }
    for (NodeIndex worker = 1; worker < count_; ++worker) {
        std::size_t first = offset;
        std::size_t last = offset + bytes;
        if (!config_.sync_full_image) {
            // A worker keeps only its own window current: the part of the range that lies in it.
            first = std::max(first, window_offsets_[worker]);
            last = std::min(last, window_offsets_[worker] + window_bytes_[worker]);
        }
        if (first >= last) {
            continue;
        }
        const auto status = push_range(worker, first, last - first);
        if (!status.ok()) {
            return fail(status);
        }
    }
    return Status::success();
}

auto Coordinator::start_session() noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "coordinator not initialized");
    }
    session_active_ = false;
    needs_abort_ = false;
    weights_diverged_ = false;
    training_session_ = runtime_->training_config().mode != RuntimeMode::InferenceOnly;
    worker_latest_.fill(0U);
    worker_prepared_.fill(0U);

    for (NodeIndex worker = 1; worker < count_; ++worker) {
        ++sequence_;
        auto* p = payload();
        put_u32(p, fingerprint_);
        put_u32(p + 4, config_hash_);
        put_u32(p + 8, static_cast<std::uint32_t>(ranges_[worker].first));
        put_u32(p + 12, static_cast<std::uint32_t>(ranges_[worker].last));
        const std::uint32_t flags = (training_session_ ? kSessionFlagTraining : 0U) | (config_.sync_full_image ? kSessionFlagCompleteImages : 0U);
        put_u32(p + 16, static_cast<std::uint32_t>(count_) | (flags << 8U));
        EDGEIST_RETURN_IF_ERROR(send(worker, MessageType::StartSession, sequence_, kStartSessionBytes));
        FrameHeader reply;
        EDGEIST_RETURN_IF_ERROR(expect(worker, MessageType::SessionAck, sequence_, config_.session_timeout_ms, reply));
        if (reply.payload_bytes != kSessionAckBytes) {
            return make_status(ErrorCode::ProtocolError, "malformed SessionAck");
        }
        worker_latest_[worker] = get_u32(payload());
        worker_prepared_[worker] = get_u32(payload() + 4);
    }
#if EDGEIST_ENABLE_TRAINING
    if (training_session_) {
        EDGEIST_RETURN_IF_ERROR(runtime_->begin_micro_batch());
    }
#endif
    session_active_ = true;
    const auto status = reconcile_generations();
    if (!status.ok()) {
        session_active_ = false;
    }
    return status;
}

// Brings all nodes to one checkpoint generation after an interrupted commit.
auto Coordinator::reconcile_generations() noexcept -> Status
{
    const std::uint32_t own_latest = checkpoints_ != nullptr ? checkpoints_->latest().sequence : 0U;
    if (checkpoints_ != nullptr) {
        // A prepared slot of the coordinator never reached the commit point: drop it.
        checkpoints_->discard_prepared();
    }
    for (NodeIndex worker = 1; worker < count_; ++worker) {
        if (worker_prepared_[worker] == 0U) {
            continue;
        }
        if (checkpoints_ != nullptr && worker_prepared_[worker] == own_latest && worker_latest_[worker] < own_latest) {
            // The coordinator committed this generation, the worker missed the Commit: roll forward.
            put_u32(payload(), own_latest);
            EDGEIST_RETURN_IF_ERROR(request_ack(worker, MessageType::Commit, kSequenceBytes, config_.flash_timeout_ms));
            worker_latest_[worker] = own_latest;
        } else {
            put_u32(payload(), 0U);
            EDGEIST_RETURN_IF_ERROR(request_ack(worker, MessageType::Abort, kAbortBytes, config_.io_timeout_ms));
        }
        worker_prepared_[worker] = 0U;
    }

    std::uint32_t highest = own_latest;
    NodeIndex source = 0;
    for (NodeIndex worker = 1; worker < count_; ++worker) {
        if (worker_latest_[worker] > highest) {
            highest = worker_latest_[worker];
            source = worker;
        }
    }
    bool diverged = own_latest != highest;
    for (NodeIndex worker = 1; worker < count_; ++worker) {
        diverged = diverged || worker_latest_[worker] != highest;
    }
    generation_ = highest;
    if (!diverged) {
        return Status::success();
    }

    // Repair: the newest complete image wins and becomes a fresh generation on every node.
    if (checkpoints_ == nullptr) {
        return make_status(ErrorCode::ProtocolError, "nodes are at different checkpoint generations and the coordinator has no checkpoint manager");
    }
    if (!config_.sync_full_image) {
        return make_status(ErrorCode::ProtocolError, "nodes are at different checkpoint generations and full-image sync is disabled");
    }
    // sync_full_image: every node holds the complete trainable image (Node::init, StartSession).
    if (source != 0U) {
        EDGEIST_RETURN_IF_ERROR(pull_into_image(source, image_offset_, image_.size()));
    }
    for (NodeIndex worker = 1; worker < count_; ++worker) {
        if (worker != source) {
            EDGEIST_RETURN_IF_ERROR(push_range(worker, image_offset_, image_.size()));
        }
    }
    return two_phase_commit(highest + 1U);
}

auto Coordinator::end_session() noexcept -> Status
{
    if (!initialized_ || !session_active_) {
        return make_status(ErrorCode::NotInitialized, "no session to end");
    }
    const auto status = broadcast_and_collect(MessageType::EndSession, 0U, config_.io_timeout_ms);
    session_active_ = false;
    return status;
}

auto Coordinator::begin_micro_batch() noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    EDGEIST_RETURN_IF_ERROR(require_ready());
    auto status = broadcast_and_collect(MessageType::BeginBatch, 0U, config_.io_timeout_ms);
    if (!status.ok()) {
        return fail(status);
    }
    status = runtime_->begin_micro_batch();
    return status.ok() ? status : fail(status);
#endif
}

auto Coordinator::train_sample(ConstSpan<float> input, ConstSpan<float> expected_output, float* loss_out) noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    (void)input;
    (void)expected_output;
    (void)loss_out;
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    EDGEIST_RETURN_IF_ERROR(require_ready());
    if (input.size() < ranges_[0].input_elements) {
        return make_status(ErrorCode::BufferTooSmall, "model input span too small");
    }
    if (expected_output.size() < model_output_elements_) {
        return make_status(ErrorCode::BufferTooSmall, "expected output too small");
    }
    auto status = runtime_->forward_partition(input, out_, ForwardMode::Training);
    if (!status.ok()) {
        return fail(status);
    }
    if (count_ == 1U) {
        status = runtime_->loss_backward_partition(expected_output, Span<float>(), loss_out);
        return status.ok() ? status : fail(status);
    }

    const auto out_elements = ranges_[0].output_elements;
    ++sequence_;
    auto* p = payload();
    put_u32(p, runtime_->dropout_rng_state());
    put_u32(p + 4, static_cast<std::uint32_t>(out_elements));
    put_u32(p + 8, static_cast<std::uint32_t>(model_output_elements_));
    put_f32_array(p + kTrainFixedBytes, as_const(out_));
    put_f32_array(p + kTrainFixedBytes + kFloatBytes * out_elements, ConstSpan<float>(expected_output.data(), model_output_elements_));
    status = send(1U, MessageType::Train, sequence_, kTrainFixedBytes + kFloatBytes * (out_elements + model_output_elements_));
    if (!status.ok()) {
        return fail(status);
    }
    FrameHeader reply;
    status = expect(1U, MessageType::Backward, sequence_, chain_timeout(), reply);
    if (!status.ok()) {
        return fail(status);
    }
    // The node behind sends the gradient only if this partition has a backward pass.
    const auto gradient_elements = runtime_->needs_output_gradient() ? out_elements : 0U;
    if (reply.payload_bytes != kBackwardFixedBytes + kFloatBytes * gradient_elements || get_u32(p + 8) != gradient_elements) {
        return fail(make_status(ErrorCode::ProtocolError, "Backward does not carry the gradient of this partition's output"));
    }
    const float loss = get_f32(p);
    runtime_->set_dropout_rng_state(get_u32(p + 4));
    get_f32_array(p + kBackwardFixedBytes, out_.subspan(0U, gradient_elements));
    status = runtime_->backward_partition(as_const(out_).subspan(0U, gradient_elements), Span<float>());
    if (!status.ok()) {
        return fail(status);
    }
    if (loss_out != nullptr) {
        *loss_out = loss;
    }
    return Status::success();
#endif
}

auto Coordinator::apply_updates(std::uint32_t accumulated_samples) noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    (void)accumulated_samples;
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    EDGEIST_RETURN_IF_ERROR(require_ready());
    if (accumulated_samples == 0U) {
        return make_status(ErrorCode::InvalidArgument, "cannot apply updates for zero samples");
    }
    // Gradient clipping: the norm is taken over the gradients of all nodes. The sum of the
    // squares travels from node to node in the order of the layers, so that it is formed in
    // the order in which a single device forms it.
    float clip_factor = 1.0F;
    const float clip_norm = runtime_->training_config().gradient_clip_norm;
    if (clip_norm > 0.0F) {
        float square_sum = 0.0F;
        auto norm_status = runtime_->gradient_square_sum(accumulated_samples, square_sum);
        for (NodeIndex worker = 1; worker < count_ && norm_status.ok(); ++worker) {
            put_u32(payload(), accumulated_samples);
            put_f32(payload() + 4, square_sum);
            norm_status = request_ack(worker, MessageType::GradientNorm, kGradientNormBytes, config_.io_timeout_ms);
            if (norm_status.ok()) {
                square_sum = get_f32(payload() + 4); // the value of the Ack
            }
        }
        if (!norm_status.ok()) {
            return fail(norm_status); // no node has applied anything yet
        }
        clip_factor = ModelRuntime::gradient_clip_factor(clip_norm, square_sum);
    }
    put_u32(payload(), accumulated_samples);
    put_f32(payload() + 4, clip_factor);
    auto status = broadcast_and_collect(MessageType::Update, kUpdateBytes, config_.io_timeout_ms);
    if (status.ok()) {
        status = runtime_->apply_clipped_updates(accumulated_samples, clip_factor);
    }
    if (!status.ok()) {
        // Some nodes may have applied the step and others not: only a rollback is safe now.
        weights_diverged_ = true;
        return fail(status);
    }
    return Status::success();
#endif
}

auto Coordinator::inference(ConstSpan<float> input, Span<float> output) noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "coordinator not initialized");
    }
    if (!session_active_) {
        return make_status(ErrorCode::NotInitialized, "no session: call start_session() first");
    }
    if (output.size() < model_output_elements_) {
        return make_status(ErrorCode::BufferTooSmall, "model output span too small");
    }
    if (count_ == 1U) {
        return runtime_->forward_partition(input, output, ForwardMode::Inference);
    }
    EDGEIST_RETURN_IF_ERROR(runtime_->forward_partition(input, out_, ForwardMode::Inference));
    const auto out_elements = ranges_[0].output_elements;
    ++sequence_;
    auto* p = payload();
    put_u32(p, static_cast<std::uint32_t>(out_elements));
    put_f32_array(p + kInferenceFixedBytes, as_const(out_));
    EDGEIST_RETURN_IF_ERROR(send(1U, MessageType::Inference, sequence_, kInferenceFixedBytes + kFloatBytes * out_elements));
    FrameHeader reply;
    EDGEIST_RETURN_IF_ERROR(expect(1U, MessageType::InferenceResult, sequence_, chain_timeout(), reply));
    if (reply.payload_bytes != kInferenceFixedBytes + kFloatBytes * model_output_elements_ || get_u32(p) != model_output_elements_) {
        return make_status(ErrorCode::ProtocolError, "InferenceResult does not carry the model output");
    }
    get_f32_array(p + kInferenceFixedBytes, Span<float>(output.data(), model_output_elements_));
    return Status::success();
}

auto Coordinator::reset_state() noexcept -> Status
{
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "coordinator not initialized");
    }
    if (!session_active_) {
        return make_status(ErrorCode::NotInitialized, "no session: call start_session() first");
    }
    // Every node that answers is reset, and so is this one; the first failure is reported.
    const auto remote = broadcast_and_collect(MessageType::ResetState, 0U, config_.io_timeout_ms);
    const auto local = runtime_->reset_state();
    return remote.ok() ? local : remote;
}

auto Coordinator::sync_weights() noexcept -> Status
{
    EDGEIST_RETURN_IF_ERROR(require_ready());
    if (partial_image_) {
        return make_status(ErrorCode::InvalidArgument,
            "this node holds a partition image: it has no room for the parameters of the other nodes (read them with read_trainable())");
    }
    const auto& info = runtime_->model_view().info();
    for (NodeIndex worker = 1; worker < count_; ++worker) {
        std::size_t cursor = 0;
        ParameterBlock block;
        while (next_parameter_block(info, ranges_[worker], cursor, block)) {
            EDGEIST_RETURN_IF_ERROR(pull_into_image(worker, block.offset, block.bytes));
        }
    }
    if (!config_.sync_full_image) {
        return Status::success();
    }
    for (NodeIndex worker = 1; worker < count_; ++worker) {
        for (NodeIndex owner = 0; owner < count_; ++owner) {
            if (owner == worker) {
                continue;
            }
            std::size_t cursor = 0;
            ParameterBlock block;
            while (next_parameter_block(info, ranges_[owner], cursor, block)) {
                EDGEIST_RETURN_IF_ERROR(push_range(worker, block.offset, block.bytes));
            }
        }
    }
    return Status::success();
}

auto Coordinator::two_phase_commit(std::uint32_t sequence) noexcept -> Status
{
    if (checkpoints_ == nullptr) {
        return make_status(ErrorCode::DisabledFeature, "coordinator has no checkpoint manager");
    }
    // Phase 1: every node writes and verifies the new image without marking it valid.
    EDGEIST_RETURN_IF_ERROR(checkpoints_->prepare(as_const(image_), sequence));
    put_u32(payload(), sequence);
    auto status = broadcast_and_collect(MessageType::Prepare, kSequenceBytes, config_.flash_timeout_ms);
    if (status.ok()) {
        // Commit point: once the coordinator's marker is on flash the generation is decided.
        status = checkpoints_->finalize();
    }
    if (!status.ok()) {
        checkpoints_->discard_prepared();
        put_u32(payload(), 0U);
        (void)broadcast_and_collect(MessageType::Abort, kAbortBytes, config_.io_timeout_ms);
        return status;
    }
    generation_ = sequence;
    // Phase 2: tell the workers. A worker that misses this keeps its prepared slot and is
    // rolled forward by the next start_session().
    put_u32(payload(), sequence);
    status = broadcast_and_collect(MessageType::Commit, kSequenceBytes, config_.flash_timeout_ms);
    if (status.ok()) {
        for (NodeIndex worker = 1; worker < count_; ++worker) {
            worker_latest_[worker] = sequence;
        }
    }
    return status;
}

auto Coordinator::commit() noexcept -> Status
{
    EDGEIST_RETURN_IF_ERROR(require_ready());
    if (checkpoints_ == nullptr) {
        return make_status(ErrorCode::DisabledFeature, "coordinator has no checkpoint manager");
    }
    if (!partial_image_) {
        // The coordinator's checkpoint holds the complete trained model.
        EDGEIST_RETURN_IF_ERROR(sync_weights());
    }
    std::uint32_t sequence = std::max(checkpoints_->next_sequence(), generation_ + 1U);
    for (NodeIndex worker = 1; worker < count_; ++worker) {
        sequence = std::max(sequence, worker_latest_[worker] + 1U);
    }
    return two_phase_commit(sequence);
}

auto Coordinator::abort(bool rollback_weights) noexcept -> Status
{
    if (!initialized_ || !session_active_) {
        return make_status(ErrorCode::NotInitialized, "no session to abort");
    }
    const bool rollback = rollback_weights || weights_diverged_;
    Status first = Status::success();
    if (checkpoints_ != nullptr) {
        checkpoints_->discard_prepared();
    }
#if EDGEIST_ENABLE_TRAINING
    if (training_session_) {
        first = runtime_->begin_micro_batch();
    }
#endif
    if (rollback && first.ok()) {
        first = reload_from_checkpoint();
    }
    put_u32(payload(), rollback ? kAbortFlagRollback : 0U);
    const auto remote = broadcast_and_collect(MessageType::Abort, kAbortBytes, rollback ? config_.flash_timeout_ms : config_.io_timeout_ms);
    if (first.ok() && remote.ok()) {
        needs_abort_ = false;
        weights_diverged_ = false;
    }
    return first.ok() ? remote : first;
}

// --- Worker ----------------------------------------------------------------------

auto Worker::step(std::uint32_t timeout_ms, bool& link_event) noexcept -> Status
{
    link_event = true;
    if (!initialized_) {
        return make_status(ErrorCode::NotInitialized, "worker not initialized");
    }
    NodeIndex peer = kNoNode;
    lost_peer_ = kNoNode;
    auto status = transport_->poll_any(timeout_ms, peer);
    if (!status.ok()) {
        lost_peer_ = status.code == ErrorCode::TransportError ? peer : kNoNode;
        return status;
    }
    if (peer >= count_) {
        return make_status(ErrorCode::TransportError, "transport reported data from an unknown peer");
    }
    lost_peer_ = peer;
    FrameHeader header;
    status = receive(peer, config_.io_timeout_ms, header);
    if (status.code == ErrorCode::ChecksumMismatch) {
        // The frame was read completely, so the stream is still aligned: tell the sender.
        link_event = false;
        stats_.last_request_error = status;
        send_error(peer, header.sequence, status, header.type);
        return status;
    }
    if (!status.ok()) {
        // The stream position is unknown now; never report this as an idle timeout.
        return status.code == ErrorCode::Timeout ? make_status(ErrorCode::TransportError, "peer stopped in the middle of a frame") : status;
    }
    link_event = false;
    relay_origin_ = kNoNode;
    status = dispatch(peer, header);
    if (!status.ok()) {
        stats_.last_request_error = status;
        send_error(peer, header.sequence, status, header.type);
    }
    return status;
}

auto Worker::serve_once(std::uint32_t timeout_ms) noexcept -> Status
{
    bool link_event = false;
    return step(timeout_ms, link_event);
}

auto Worker::serve(std::uint32_t idle_timeout_ms) noexcept -> Status
{
    session_ended_ = false;
    for (;;) {
        bool link_event = false;
        const auto status = step(idle_timeout_ms, link_event);
        if (session_ended_) {
            return Status::success();
        }
        if (link_event) {
            // Losing a neighbour of the chain is not fatal for the worker: requests that need
            // it fail and are reported, and the coordinator can still abort or end the session.
            const bool neighbour_lost = status.code == ErrorCode::TransportError && lost_peer_ != kNoNode && lost_peer_ != 0U && lost_peer_ != self_;
            if (!neighbour_lost) {
                return status; // idle for too long, or the coordinator / this node is off the network
            }
        }
        // A request that failed was answered with an Error frame; the coordinator decides what happens next.
    }
}

auto Worker::dispatch(NodeIndex peer, const FrameHeader& header) noexcept -> Status
{
    const bool from_coordinator = peer == 0U;
    const bool from_predecessor = static_cast<NodeIndex>(peer + 1U) == self_;
    if (header.type == MessageType::StartSession) {
        if (!from_coordinator) {
            return make_status(ErrorCode::ProtocolError, "only the coordinator starts a session");
        }
        return on_start_session(header);
    }
    if (!session_active_) {
        return make_status(ErrorCode::NotInitialized, "request outside a session");
    }
    if (header.sequence <= last_sequence_) {
        return make_status(ErrorCode::ProtocolError, "stale or duplicated request");
    }
    last_sequence_ = header.sequence;

    switch (header.type) {
    case MessageType::Train:
        return from_predecessor ? on_train(header) : make_status(ErrorCode::ProtocolError, "Train must come from the previous node of the chain");
    case MessageType::Inference:
        return from_predecessor ? on_inference(header) : make_status(ErrorCode::ProtocolError, "Inference must come from the previous node of the chain");
    default:
        break;
    }
    if (!from_coordinator) {
        return make_status(ErrorCode::ProtocolError, "control messages must come from the coordinator");
    }
    switch (header.type) {
    case MessageType::BeginBatch:
        return on_begin_batch(header);
    case MessageType::Update:
        return on_update(header);
    case MessageType::ResetState:
        return on_reset_state(header);
    case MessageType::GradientNorm:
        return on_gradient_norm(header);
    case MessageType::ReadTrainable:
        return on_read_trainable(header);
    case MessageType::WriteTrainable:
        return on_write_trainable(header);
    case MessageType::Prepare:
        return on_prepare(header);
    case MessageType::Commit:
        return on_commit(header);
    case MessageType::Abort:
        return on_abort(header);
    case MessageType::EndSession:
        EDGEIST_RETURN_IF_ERROR(send_ack(0U, MessageType::EndSession, header.sequence, 0U));
        session_active_ = false;
        session_ended_ = true;
        return Status::success();
    default:
        break;
    }
    return make_status(ErrorCode::ProtocolError, "unexpected message type");
}

auto Worker::on_start_session(const FrameHeader& header) noexcept -> Status
{
    session_active_ = false;
    if (header.payload_bytes != kStartSessionBytes) {
        return make_status(ErrorCode::ProtocolError, "malformed StartSession");
    }
    const auto* p = payload();
    const auto packed = get_u32(p + 16);
    const bool training = ((packed >> 8U) & kSessionFlagTraining) != 0U;
    const bool complete_images = ((packed >> 8U) & kSessionFlagCompleteImages) != 0U;
    if (get_u32(p) != fingerprint_) {
        return make_status(ErrorCode::InvalidModel, "this node holds a different model than the coordinator");
    }
    if (complete_images && partial_image_) {
        return make_status(ErrorCode::InvalidArgument,
            "this node holds a partition image, and the coordinator synchronises complete images (NodeConfig::sync_full_image)");
    }
    if (get_u32(p + 4) != config_hash_) {
        return make_status(ErrorCode::InvalidArgument, "training configuration differs from the coordinator's");
    }
    if (get_u32(p + 8) != ranges_[self_].first || get_u32(p + 12) != ranges_[self_].last || (packed & 0xFFU) != count_) {
        return make_status(ErrorCode::InvalidArgument, "partition table differs from the coordinator's");
    }
    if (training) {
#if EDGEIST_ENABLE_TRAINING
        EDGEIST_RETURN_IF_ERROR(runtime_->begin_micro_batch());
#else
        return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#endif
    }
    training_session_ = training;
    prepared_in_session_ = false;
    session_ended_ = false;
    last_sequence_ = header.sequence;
    put_u32(payload(), checkpoints_ != nullptr ? checkpoints_->latest().sequence : 0U);
    put_u32(payload() + 4, checkpoints_ != nullptr ? checkpoints_->prepared_sequence() : 0U);
    EDGEIST_RETURN_IF_ERROR(send(0U, MessageType::SessionAck, header.sequence, kSessionAckBytes));
    session_active_ = true;
    return Status::success();
}

auto Worker::on_train(const FrameHeader& header) noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    (void)header;
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    const auto in_elements = ranges_[self_].input_elements;
    const auto out_elements = ranges_[self_].output_elements;
    auto* p = payload();
    if (header.payload_bytes != kTrainFixedBytes + kFloatBytes * (in_elements + model_output_elements_)
        || get_u32(p + 4) != in_elements || get_u32(p + 8) != model_output_elements_) {
        return make_status(ErrorCode::ProtocolError, "Train does not match the input of this partition");
    }
    runtime_->set_dropout_rng_state(get_u32(p));
    get_f32_array(p + kTrainFixedBytes, in_);
    get_f32_array(p + kTrainFixedBytes + kFloatBytes * in_elements, target_);
    EDGEIST_RETURN_IF_ERROR(runtime_->forward_partition(as_const(in_), out_, ForwardMode::Training));

    float loss = 0.0F;
    std::uint32_t rng_state = runtime_->dropout_rng_state();
    // The gradient at this partition's input is computed and sent back only if a layer in
    // front of this partition is trained (ModelRuntime::input_gradient_is_needed).
    const auto returned_elements = runtime_->input_gradient_is_needed() ? in_elements : 0U;
    const Span<float> returned = returned_elements != 0U ? in_ : Span<float>();
    if (ranges_[self_].owns_last_layer) {
        // Loss and gradient exist only here, on the node with the last layer.
        EDGEIST_RETURN_IF_ERROR(runtime_->loss_backward_partition(as_const(target_), returned, &loss));
    } else {
        const auto next = static_cast<NodeIndex>(self_ + 1U);
        put_u32(p, rng_state);
        put_u32(p + 4, static_cast<std::uint32_t>(out_elements));
        put_u32(p + 8, static_cast<std::uint32_t>(model_output_elements_));
        put_f32_array(p + kTrainFixedBytes, as_const(out_));
        put_f32_array(p + kTrainFixedBytes + kFloatBytes * out_elements, as_const(target_));
        EDGEIST_RETURN_IF_ERROR(send(next, MessageType::Train, header.sequence, kTrainFixedBytes + kFloatBytes * (out_elements + model_output_elements_)));
        FrameHeader reply;
        EDGEIST_RETURN_IF_ERROR(expect(next, MessageType::Backward, header.sequence, chain_timeout(), reply));
        const auto gradient_elements = runtime_->needs_output_gradient() ? out_elements : 0U;
        if (reply.payload_bytes != kBackwardFixedBytes + kFloatBytes * gradient_elements || get_u32(p + 8) != gradient_elements) {
            return make_status(ErrorCode::ProtocolError, "Backward does not carry the gradient of this partition's output");
        }
        loss = get_f32(p);
        rng_state = get_u32(p + 4);
        get_f32_array(p + kBackwardFixedBytes, out_.subspan(0U, gradient_elements));
        EDGEIST_RETURN_IF_ERROR(runtime_->backward_partition(as_const(out_).subspan(0U, gradient_elements), returned));
    }
    put_f32(p, loss);
    put_u32(p + 4, rng_state);
    put_u32(p + 8, static_cast<std::uint32_t>(returned_elements));
    put_f32_array(p + kBackwardFixedBytes, as_const(in_).subspan(0U, returned_elements));
    return send(static_cast<NodeIndex>(self_ - 1U), MessageType::Backward, header.sequence, kBackwardFixedBytes + kFloatBytes * returned_elements);
#endif
}

auto Worker::on_inference(const FrameHeader& header) noexcept -> Status
{
    const auto in_elements = ranges_[self_].input_elements;
    const auto out_elements = ranges_[self_].output_elements;
    auto* p = payload();
    if (header.payload_bytes != kInferenceFixedBytes + kFloatBytes * in_elements || get_u32(p) != in_elements) {
        return make_status(ErrorCode::ProtocolError, "Inference does not match the input of this partition");
    }
    get_f32_array(p + kInferenceFixedBytes, in_);
    EDGEIST_RETURN_IF_ERROR(runtime_->forward_partition(as_const(in_), out_, ForwardMode::Inference));
    std::size_t result_bytes = kInferenceFixedBytes + kFloatBytes * out_elements;
    put_u32(p, static_cast<std::uint32_t>(out_elements));
    put_f32_array(p + kInferenceFixedBytes, as_const(out_));
    if (!ranges_[self_].owns_last_layer) {
        const auto next = static_cast<NodeIndex>(self_ + 1U);
        EDGEIST_RETURN_IF_ERROR(send(next, MessageType::Inference, header.sequence, result_bytes));
        FrameHeader reply;
        EDGEIST_RETURN_IF_ERROR(expect(next, MessageType::InferenceResult, header.sequence, chain_timeout(), reply));
        // The model output is relayed unchanged towards node 0.
        result_bytes = reply.payload_bytes;
    }
    return send(static_cast<NodeIndex>(self_ - 1U), MessageType::InferenceResult, header.sequence, result_bytes);
}

auto Worker::on_begin_batch(const FrameHeader& header) noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    (void)header;
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    EDGEIST_RETURN_IF_ERROR(runtime_->begin_micro_batch());
    return send_ack(0U, MessageType::BeginBatch, header.sequence, 0U);
#endif
}

auto Worker::on_update(const FrameHeader& header) noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    (void)header;
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    if (header.payload_bytes != kUpdateBytes) {
        return make_status(ErrorCode::ProtocolError, "malformed Update");
    }
    const auto samples = get_u32(payload());
    // The coordinator has computed the clip factor from the gradients of all nodes (1: no clipping).
    EDGEIST_RETURN_IF_ERROR(runtime_->apply_clipped_updates(samples, get_f32(payload() + 4)));
    return send_ack(0U, MessageType::Update, header.sequence, samples);
#endif
}

auto Worker::on_reset_state(const FrameHeader& header) noexcept -> Status
{
    if (header.payload_bytes != 0U) {
        return make_status(ErrorCode::ProtocolError, "malformed ResetState");
    }
    EDGEIST_RETURN_IF_ERROR(runtime_->reset_state());
    return send_ack(0U, MessageType::ResetState, header.sequence, 0U);
}

auto Worker::on_gradient_norm(const FrameHeader& header) noexcept -> Status
{
#if !EDGEIST_ENABLE_TRAINING
    (void)header;
    return make_status(ErrorCode::DisabledFeature, "training was disabled at compile time");
#else
    if (header.payload_bytes != kGradientNormBytes) {
        return make_status(ErrorCode::ProtocolError, "malformed GradientNorm");
    }
    // Continue the sum with the gradients of this node's layers and hand it back, bit for bit.
    float square_sum = get_f32(payload() + 4);
    EDGEIST_RETURN_IF_ERROR(runtime_->gradient_square_sum(get_u32(payload()), square_sum));
    std::uint32_t bits = 0;
    std::memcpy(&bits, &square_sum, sizeof(bits));
    return send_ack(0U, MessageType::GradientNorm, header.sequence, bits);
#endif
}

auto Worker::on_read_trainable(const FrameHeader& header) noexcept -> Status
{
    if (header.payload_bytes != kTrainableFixedBytes) {
        return make_status(ErrorCode::ProtocolError, "malformed ReadTrainable");
    }
    // Offsets in the complete trainable image; this node answers for the bytes its image holds.
    const std::size_t offset = get_u32(payload());
    const std::size_t bytes = get_u32(payload() + 4);
    const auto source = image_range(offset, bytes);
    if (bytes > chunk_bytes_ || (bytes != 0U && source.data() == nullptr)) {
        return make_status(ErrorCode::OutOfBounds, "requested weight range is outside the trainable image of this node or larger than a chunk");
    }
    if (bytes != 0U) {
        std::memcpy(payload() + kTrainableFixedBytes, source.data(), bytes);
    }
    return send(0U, MessageType::TrainableData, header.sequence, kTrainableFixedBytes + bytes);
}

auto Worker::on_write_trainable(const FrameHeader& header) noexcept -> Status
{
    if (header.payload_bytes < kTrainableFixedBytes) {
        return make_status(ErrorCode::ProtocolError, "malformed WriteTrainable");
    }
    const std::size_t offset = get_u32(payload());
    const std::size_t bytes = get_u32(payload() + 4);
    if (header.payload_bytes != kTrainableFixedBytes + bytes) {
        return make_status(ErrorCode::ProtocolError, "WriteTrainable length does not match its payload");
    }
    const auto target = image_range(offset, bytes);
    if (bytes != 0U && target.data() == nullptr) {
        return make_status(ErrorCode::OutOfBounds, "weight range is outside the trainable image of this node");
    }
    if (bytes != 0U) {
        std::memcpy(target.data(), payload() + kTrainableFixedBytes, bytes);
    }
    return send_ack(0U, MessageType::WriteTrainable, header.sequence, static_cast<std::uint32_t>(bytes));
}

auto Worker::on_prepare(const FrameHeader& header) noexcept -> Status
{
    if (header.payload_bytes != kSequenceBytes) {
        return make_status(ErrorCode::ProtocolError, "malformed Prepare");
    }
    if (checkpoints_ == nullptr) {
        return make_status(ErrorCode::DisabledFeature, "node has no checkpoint manager");
    }
    const auto sequence = get_u32(payload());
    EDGEIST_RETURN_IF_ERROR(checkpoints_->prepare(as_const(image_), sequence));
    prepared_in_session_ = true;
    return send_ack(0U, MessageType::Prepare, header.sequence, sequence);
}

auto Worker::on_commit(const FrameHeader& header) noexcept -> Status
{
    if (header.payload_bytes != kSequenceBytes) {
        return make_status(ErrorCode::ProtocolError, "malformed Commit");
    }
    if (checkpoints_ == nullptr) {
        return make_status(ErrorCode::DisabledFeature, "node has no checkpoint manager");
    }
    const auto sequence = get_u32(payload());
    if (checkpoints_->prepared_sequence() == sequence) {
        EDGEIST_RETURN_IF_ERROR(checkpoints_->finalize());
        if (!prepared_in_session_) {
            // Roll-forward after a reboot: the SRAM copy still holds older weights.
            EDGEIST_RETURN_IF_ERROR(reload_from_checkpoint());
        }
    } else if (checkpoints_->latest().sequence != sequence) {
        return make_status(ErrorCode::InvalidArgument, "no prepared checkpoint with this sequence");
    }
    prepared_in_session_ = false;
    return send_ack(0U, MessageType::Commit, header.sequence, sequence);
}

auto Worker::on_abort(const FrameHeader& header) noexcept -> Status
{
    if (header.payload_bytes != kAbortBytes) {
        return make_status(ErrorCode::ProtocolError, "malformed Abort");
    }
    const auto flags = get_u32(payload());
    if (checkpoints_ != nullptr) {
        checkpoints_->discard_prepared();
    }
    prepared_in_session_ = false;
#if EDGEIST_ENABLE_TRAINING
    if (training_session_) {
        EDGEIST_RETURN_IF_ERROR(runtime_->begin_micro_batch());
    }
#endif
    if ((flags & kAbortFlagRollback) != 0U) {
        EDGEIST_RETURN_IF_ERROR(reload_from_checkpoint());
    }
    return send_ack(0U, MessageType::Abort, header.sequence, flags);
}

} // namespace edgeist::distributed
