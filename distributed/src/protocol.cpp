#include "edgeist/distributed/protocol.hpp"

#include "edgeist/runtime/checkpoint.hpp"
#include "edgeist/runtime/float_bits.hpp"

#include <array>
#include <cstring>

namespace edgeist::distributed {

auto validate_cluster(const ClusterConfig& cluster) noexcept -> Status
{
    const auto count = cluster.peers.size();
    if (cluster.peers.data() == nullptr || count == 0U || count > kMaxNodes) {
        return make_status(ErrorCode::InvalidArgument, "cluster needs between 1 and 16 nodes");
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (cluster.peers[i].node != i) {
            return make_status(ErrorCode::InvalidArgument, "cluster peers must be listed in node-index order starting at 0");
        }
    }
    if (cluster.self >= count) {
        return make_status(ErrorCode::InvalidArgument, "cluster self index is not in the peer table");
    }
    return Status::success();
}

auto encode_hello(std::byte* out, NodeIndex self, NodeIndex node_count) noexcept -> void
{
    put_u32(out, kHelloMagic);
    out[4] = static_cast<std::byte>(self);
    out[5] = static_cast<std::byte>(node_count);
    out[6] = static_cast<std::byte>(kProtocolVersion);
    out[7] = std::byte { 0 };
}

auto decode_hello(const std::byte* in, NodeIndex node_count, NodeIndex& peer) noexcept -> Status
{
    if (get_u32(in) != kHelloMagic || static_cast<std::uint8_t>(in[6]) != kProtocolVersion) {
        return make_status(ErrorCode::ProtocolError, "peer did not send a valid hello");
    }
    if (static_cast<NodeIndex>(in[5]) != node_count) {
        return make_status(ErrorCode::ProtocolError, "peer was configured with a different node count");
    }
    peer = static_cast<NodeIndex>(in[4]);
    if (peer >= node_count) {
        return make_status(ErrorCode::ProtocolError, "peer announced a node index outside the cluster");
    }
    return Status::success();
}

auto Transport::broadcast(ConstByteSpan bytes) noexcept -> Status
{
    const auto count = node_count();
    Status first = Status::success();
    for (NodeIndex peer = 0; peer < count; ++peer) {
        if (peer == self()) {
            continue;
        }
        const auto status = send(peer, bytes);
        if (!status.ok() && first.ok()) {
            first = status;
        }
    }
    return first;
}

auto message_type_name(MessageType type) noexcept -> const char*
{
    switch (type) {
    case MessageType::StartSession:
        return "StartSession";
    case MessageType::SessionAck:
        return "SessionAck";
    case MessageType::EndSession:
        return "EndSession";
    case MessageType::Train:
        return "Train";
    case MessageType::Backward:
        return "Backward";
    case MessageType::Inference:
        return "Inference";
    case MessageType::InferenceResult:
        return "InferenceResult";
    case MessageType::BeginBatch:
        return "BeginBatch";
    case MessageType::Update:
        return "Update";
    case MessageType::ResetState:
        return "ResetState";
    case MessageType::GradientNorm:
        return "GradientNorm";
    case MessageType::Ack:
        return "Ack";
    case MessageType::Error:
        return "Error";
    case MessageType::ReadTrainable:
        return "ReadTrainable";
    case MessageType::TrainableData:
        return "TrainableData";
    case MessageType::WriteTrainable:
        return "WriteTrainable";
    case MessageType::Prepare:
        return "Prepare";
    case MessageType::Commit:
        return "Commit";
    case MessageType::Abort:
        return "Abort";
    }
    return "Unknown";
}

auto put_u32(std::byte* p, std::uint32_t value) noexcept -> void
{
    for (std::size_t i = 0; i < 4U; ++i) {
        p[i] = static_cast<std::byte>((value >> (8U * i)) & 0xFFU);
    }
}

auto get_u32(const std::byte* p) noexcept -> std::uint32_t
{
    std::uint32_t value = 0;
    for (std::size_t i = 0; i < 4U; ++i) {
        value |= static_cast<std::uint32_t>(p[i]) << (8U * i);
    }
    return value;
}

auto put_f32(std::byte* p, float value) noexcept -> void
{
    put_u32(p, float_to_bits(value));
}

auto get_f32(const std::byte* p) noexcept -> float
{
    return bits_to_float(get_u32(p));
}

auto put_f32_array(std::byte* p, ConstSpan<float> values) noexcept -> void
{
    if constexpr (kLittleEndianTarget) {
        if (!values.empty()) {
            std::memcpy(p, values.data(), values.size() * sizeof(float));
        }
    } else {
        for (std::size_t i = 0; i < values.size(); ++i) {
            put_f32(p + i * sizeof(float), values[i]);
        }
    }
}

auto get_f32_array(const std::byte* p, Span<float> values) noexcept -> void
{
    if constexpr (kLittleEndianTarget) {
        if (!values.empty()) {
            std::memcpy(values.data(), p, values.size() * sizeof(float));
        }
    } else {
        for (std::size_t i = 0; i < values.size(); ++i) {
            values[i] = get_f32(p + i * sizeof(float));
        }
    }
}

namespace {

    auto write_header(std::byte* out, const FrameHeader& header) noexcept -> void
    {
        put_u32(out, kFrameMagic);
        out[4] = static_cast<std::byte>(kProtocolVersion);
        out[5] = static_cast<std::byte>(header.type);
        out[6] = static_cast<std::byte>(header.sender);
        out[7] = std::byte { 0 };
        put_u32(out + 8, header.sequence);
        put_u32(out + 12, header.payload_bytes);
    }

} // namespace

auto finish_frame(ByteSpan frame, const FrameHeader& header) noexcept -> Status
{
    if (frame.data() == nullptr || frame.size() < kFrameHeaderBytes || header.payload_bytes > frame.size() - kFrameHeaderBytes) {
        return make_status(ErrorCode::BufferTooSmall, "frame buffer too small for the message");
    }
    write_header(frame.data(), header);
    const auto crc = crc32(ConstByteSpan(frame.data() + kFrameHeaderBytes, header.payload_bytes), crc32(ConstByteSpan(frame.data(), 16U)));
    put_u32(frame.data() + 16, crc);
    return Status::success();
}

auto send_frame(Transport& transport, NodeIndex peer, ByteSpan buffer, const FrameHeader& header) noexcept -> Status
{
    EDGEIST_RETURN_IF_ERROR(finish_frame(buffer, header));
    return transport.send(peer, ConstByteSpan(buffer.data(), kFrameHeaderBytes + header.payload_bytes));
}

auto recv_frame(Transport& transport, NodeIndex peer, ByteSpan buffer, std::uint32_t timeout_ms, FrameHeader& header) noexcept -> Status
{
    if (buffer.data() == nullptr || buffer.size() < kFrameHeaderBytes) {
        return make_status(ErrorCode::BufferTooSmall, "frame buffer too small for a header");
    }
    EDGEIST_RETURN_IF_ERROR(transport.recv(peer, ByteSpan(buffer.data(), kFrameHeaderBytes), timeout_ms));
    if (get_u32(buffer.data()) != kFrameMagic) {
        return make_status(ErrorCode::ProtocolError, "frame magic mismatch");
    }
    if (static_cast<std::uint8_t>(buffer[4]) != kProtocolVersion) {
        return make_status(ErrorCode::ProtocolError, "unsupported protocol version");
    }
    header.type = static_cast<MessageType>(buffer[5]);
    header.sender = static_cast<NodeIndex>(buffer[6]);
    header.sequence = get_u32(buffer.data() + 8);
    header.payload_bytes = get_u32(buffer.data() + 12);
    if (header.payload_bytes > buffer.size() - kFrameHeaderBytes) {
        return make_status(ErrorCode::ProtocolError, "frame payload larger than the receive buffer");
    }
    if (header.payload_bytes != 0U) {
        EDGEIST_RETURN_IF_ERROR(transport.recv(peer, ByteSpan(buffer.data() + kFrameHeaderBytes, header.payload_bytes), timeout_ms));
    }
    const auto crc = crc32(ConstByteSpan(buffer.data() + kFrameHeaderBytes, header.payload_bytes), crc32(ConstByteSpan(buffer.data(), 16U)));
    if (crc != get_u32(buffer.data() + 16)) {
        return make_status(ErrorCode::ChecksumMismatch, "frame CRC mismatch");
    }
    if (header.sender != peer) {
        return make_status(ErrorCode::ProtocolError, "frame sender does not match the stream it arrived on");
    }
    return Status::success();
}

auto training_config_hash(const TrainingConfig& config) noexcept -> std::uint32_t
{
    std::array<std::byte, 96> bytes {};
    std::size_t at = 0;
    auto add_u32 = [&](std::uint32_t value) {
        put_u32(bytes.data() + at, value);
        at += 4U;
    };
    auto add_f32 = [&](float value) { add_u32(float_to_bits(value)); };
    add_u32(static_cast<std::uint32_t>(config.mode));
    add_u32(static_cast<std::uint32_t>(config.optimizer));
    add_u32(static_cast<std::uint32_t>(config.loss));
    add_u32(static_cast<std::uint32_t>(config.inference_data_type));
    add_u32(static_cast<std::uint32_t>(config.training_data_type));
    add_u32(config.frozen_prefix_layers);
    add_u32(config.deterministic_seed);
    add_f32(config.learning_rate);
    add_f32(config.momentum);
    add_f32(config.beta1);
    add_f32(config.beta2);
    add_f32(config.epsilon);
    add_f32(config.quantization.activation_scale);
    add_f32(config.quantization.weight_scale);
    add_f32(config.quantization.bias_scale);
    add_f32(config.quantization.gradient_scale);
    add_u32(static_cast<std::uint32_t>(config.recurrent_state_mode));
    add_u32(config.bptt_window);
    add_f32(config.gradient_clip_norm);
    return crc32(ConstByteSpan(bytes.data(), at));
}

} // namespace edgeist::distributed
