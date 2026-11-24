#pragma once

// Wire protocol of edgeist::distributed. Layouts, state machine and timeouts are
// described in doc/distributed_protocol.md; this header is the single source of
// the constants.
//
// Every message is one frame: a 20-byte header followed by `payload_bytes` bytes.
// All integers and floats are little-endian.
//
//   offset size field
//   0      4    magic            0x50444745 ("EGDP")
//   4      1    protocol version 2
//   5      1    message type     MessageType
//   6      1    sender           node index
//   7      1    flags            0
//   8      4    sequence         operation counter chosen by the coordinator; replies echo it
//   12     4    payload_bytes
//   16     4    crc32            CRC-32 of header bytes 0..15 followed by the payload

#include <cstddef>
#include <cstdint>

#include "edgeist/distributed/transport.hpp"
#include "edgeist/runtime/span.hpp"
#include "edgeist/runtime/status.hpp"
#include "edgeist/runtime/training_config.hpp"

namespace edgeist::distributed {

inline constexpr std::uint32_t kFrameMagic = 0x50444745U;
// Version 2 (recurrent layers): ResetState and GradientNorm are new, Update carries the clip
// factor, and Backward carries no gradient when nothing in front of the sender is trained.
inline constexpr std::uint8_t kProtocolVersion = 2;
inline constexpr std::size_t kFrameHeaderBytes = 20;

enum class MessageType : std::uint8_t {
    // Session (legacy Start_Training / end of the command loop)
    StartSession = 0x01, // coordinator -> worker
    SessionAck = 0x02, // worker -> coordinator
    EndSession = 0x03, // coordinator -> worker, answered with Ack

    // Data path along the chain 0 -> 1 -> ... -> N-1 and back (legacy Train / Backward)
    Train = 0x10, // activations + expected output
    Backward = 0x11, // loss + gradient at the sender's input (no gradient when no layer in front of the sender is trained)
    Inference = 0x12, // activations
    InferenceResult = 0x13, // model output, relayed back to node 0

    // Batch control (legacy initGradients / Update(batchsize))
    BeginBatch = 0x20,
    Update = 0x21, // accumulated samples + gradient clip factor
    // Recurrent layers and gradient clipping (doc/recurrent_layers.md)
    ResetState = 0x22, // coordinator -> worker: set the state of the recurrent layers to zero; answered with Ack
    GradientNorm = 0x23, // coordinator -> worker: continue the sum of squared gradients; the Ack value carries the sum

    // Generic replies
    Ack = 0x30,
    Error = 0x31,

    // Weight synchronisation (legacy Write_Flash / Finished_Write_Flash / New_Sender / End_Update)
    ReadTrainable = 0x40,
    TrainableData = 0x41,
    WriteTrainable = 0x42,

    // Two-phase checkpoint commit (legacy Safe_and_Swap)
    Prepare = 0x50,
    Commit = 0x51,
    Abort = 0x52,
};

[[nodiscard]] auto message_type_name(MessageType type) noexcept -> const char*;

// Payload sizes without their variable part.
inline constexpr std::size_t kStartSessionBytes = 20;
inline constexpr std::size_t kSessionAckBytes = 8;
inline constexpr std::size_t kTrainFixedBytes = 12; // rng state, activation count, target count
inline constexpr std::size_t kBackwardFixedBytes = 12; // loss, rng state, gradient count
inline constexpr std::size_t kInferenceFixedBytes = 4; // value count
inline constexpr std::size_t kUpdateBytes = 8; // accumulated samples, clip factor (f32)
inline constexpr std::size_t kGradientNormBytes = 8; // accumulated samples, sum of squares so far (f32)
inline constexpr std::size_t kAckBytes = 8; // acknowledged type, value
inline constexpr std::size_t kErrorBytes = 8; // error code, origin node, failed type
inline constexpr std::size_t kTrainableFixedBytes = 8; // offset, length
inline constexpr std::size_t kSequenceBytes = 4; // Prepare / Commit
inline constexpr std::size_t kAbortBytes = 4; // flags

inline constexpr std::uint32_t kSessionFlagTraining = 1U << 0U;
// The coordinator synchronises complete trainable images (NodeConfig::sync_full_image); a
// worker with a partition image refuses such a session. Older nodes ignore the bit.
inline constexpr std::uint32_t kSessionFlagCompleteImages = 1U << 1U;
inline constexpr std::uint32_t kAbortFlagRollback = 1U << 0U; // reload weights from the last committed checkpoint

struct FrameHeader {
    MessageType type { MessageType::Ack };
    NodeIndex sender { 0 };
    std::uint32_t sequence { 0 };
    std::uint32_t payload_bytes { 0 };
};

// Little-endian field access.
auto put_u32(std::byte* p, std::uint32_t value) noexcept -> void;
[[nodiscard]] auto get_u32(const std::byte* p) noexcept -> std::uint32_t;
auto put_f32(std::byte* p, float value) noexcept -> void;
[[nodiscard]] auto get_f32(const std::byte* p) noexcept -> float;
auto put_f32_array(std::byte* p, ConstSpan<float> values) noexcept -> void;
auto get_f32_array(const std::byte* p, Span<float> values) noexcept -> void;

// Completes a frame in place. `frame` holds kFrameHeaderBytes of space followed by the
// payload the caller already wrote; the header (including the CRC) is filled in.
[[nodiscard]] auto finish_frame(ByteSpan frame, const FrameHeader& header) noexcept -> Status;

// Sends a complete frame from `buffer` (header space + `header.payload_bytes` payload).
[[nodiscard]] auto send_frame(Transport& transport, NodeIndex peer, ByteSpan buffer, const FrameHeader& header) noexcept -> Status;

// Receives one frame from `peer` into `buffer`. The payload starts at buffer[kFrameHeaderBytes].
// ProtocolError: bad magic/version/sender or a payload larger than the buffer.
// ChecksumMismatch: CRC failure (the frame was consumed completely, the stream stays aligned).
[[nodiscard]] auto recv_frame(Transport& transport, NodeIndex peer, ByteSpan buffer, std::uint32_t timeout_ms,
    FrameHeader& header) noexcept -> Status;

// Stable hash of the TrainingConfig fields every node of a session must agree on.
[[nodiscard]] auto training_config_hash(const TrainingConfig& config) noexcept -> std::uint32_t;

} // namespace edgeist::distributed
