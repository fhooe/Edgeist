// Pieces of the sensor application (app_sensors.cpp) that say where its samples come from, and
// that need neither a board nor a network: the datagram a sensor node sends for every sample, the
// samples of such a node that wait for the clock of the board that processes them, and the two
// build settings that name the channels and the sources. tests/test_sensor_streams.cpp runs them
// on the PC.
//
// A board of a sensor application has one of two jobs. A *source* (EDGEIST_BOARD_SENSOR_ROLE=
// source) reads its sensors and sends every sample to another board; it runs no model. A *node*
// runs the model, or its layers of it: it takes the samples of its own sensors, of sources, or
// of both, and builds the windows the model sees.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

#include "edgeist/edgeist.hpp"

namespace edgeist::app {

inline constexpr std::size_t kSourceMaxChannels = 16; // of one board: EDGEIST_SENSOR_MAX_CHANNELS
inline constexpr std::size_t kSourceNameBytes = 8; // of the name a source sends its samples under
inline constexpr std::size_t kMaxSources = 4; // sources of the samples of one node

// --- The datagram of one sample ----------------------------------------------------------------
//
//   Offset  Bytes
//     0       4    "EGSM"
//     4       1    version (1)
//     5       1    n: the number of channels (1 to 16)
//     6       2    flags; bit 0: a sensor could not be read for this sample
//     8       4    sequence: one more with every sample of the source
//    12       4    time of the sample on the source's clock, in ms
//    16       8    name of the source (ASCII, filled up with zero bytes)
//    24      4n    the value of every channel, float32, in the unit of the channel
//    24+4n   4n    the typical magnitude of every channel: the receiver divides by it
//
// All numbers are little-endian. A datagram describes itself: the receiver needs no table of the
// source's channels, and a source that is flashed with other sensors is taken as it comes.
inline constexpr std::uint32_t kSampleMagic = 0x4D534745U; // "EGSM" in the order of the bytes
inline constexpr std::uint8_t kSampleVersion = 1;
inline constexpr std::size_t kSampleHeaderBytes = 24;
inline constexpr std::uint16_t kSampleFlagReadError = 1U;

[[nodiscard]] constexpr auto sample_datagram_bytes(std::size_t channels) noexcept -> std::size_t
{
    return kSampleHeaderBytes + 2U * channels * sizeof(float);
}

inline constexpr std::size_t kSampleMaxBytes = sample_datagram_bytes(kSourceMaxChannels);

struct SampleHeader {
    std::uint8_t channels { 0 };
    std::uint16_t flags { 0 };
    std::uint32_t sequence { 0 };
    std::uint32_t time_ms { 0 };
    std::array<char, kSourceNameBytes + 1U> name {}; // NUL-terminated
};

namespace detail {

    inline auto put_u16(std::byte* at, std::uint16_t value) noexcept -> void
    {
        at[0] = static_cast<std::byte>(value & 0xFFU);
        at[1] = static_cast<std::byte>(value >> 8U);
    }

    inline auto put_u32(std::byte* at, std::uint32_t value) noexcept -> void
    {
        for (std::size_t i = 0; i < 4U; ++i) {
            at[i] = static_cast<std::byte>((value >> (8U * i)) & 0xFFU);
        }
    }

    [[nodiscard]] inline auto get_u16(const std::byte* at) noexcept -> std::uint16_t
    {
        return static_cast<std::uint16_t>(static_cast<std::uint16_t>(at[0]) | (static_cast<std::uint16_t>(at[1]) << 8U));
    }

    [[nodiscard]] inline auto get_u32(const std::byte* at) noexcept -> std::uint32_t
    {
        std::uint32_t value = 0;
        for (std::size_t i = 0; i < 4U; ++i) {
            value |= static_cast<std::uint32_t>(at[i]) << (8U * i);
        }
        return value;
    }

    inline auto put_f32(std::byte* at, float value) noexcept -> void
    {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        put_u32(at, bits);
    }

    [[nodiscard]] inline auto get_f32(const std::byte* at) noexcept -> float
    {
        const std::uint32_t bits = get_u32(at);
        float value = 0.0F;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

} // namespace detail

// Writes the datagram of one sample into `datagram` and returns its length; 0 if it does not
// fit, or the sample has no channel or more than 16. `values` and `scales` have one element per
// channel. A name longer than 8 bytes is cut.
[[nodiscard]] inline auto encode_sample(ByteSpan datagram, std::string_view name, std::uint32_t sequence, std::uint32_t time_ms, std::uint16_t flags,
    ConstSpan<float> values, ConstSpan<float> scales) noexcept -> std::size_t
{
    const std::size_t channels = values.size();
    const std::size_t bytes = sample_datagram_bytes(channels);
    if (channels == 0U || channels > kSourceMaxChannels || scales.size() != channels || datagram.size() < bytes) {
        return 0U;
    }
    std::byte* at = datagram.data();
    detail::put_u32(at, kSampleMagic);
    at[4] = static_cast<std::byte>(kSampleVersion);
    at[5] = static_cast<std::byte>(channels);
    detail::put_u16(at + 6, flags);
    detail::put_u32(at + 8, sequence);
    detail::put_u32(at + 12, time_ms);
    for (std::size_t i = 0; i < kSourceNameBytes; ++i) {
        at[16U + i] = i < name.size() ? static_cast<std::byte>(name[i]) : std::byte { 0 };
    }
    for (std::size_t c = 0; c < channels; ++c) {
        detail::put_f32(at + kSampleHeaderBytes + c * sizeof(float), values[c]);
        detail::put_f32(at + kSampleHeaderBytes + (channels + c) * sizeof(float), scales[c]);
    }
    return bytes;
}

// Reads the datagram of one sample: its header, and its channels into the first elements of
// `values` and `scales` (each with room for 16). False for anything else: another magic or
// version, a length that does not fit its channel count.
[[nodiscard]] inline auto decode_sample(ConstByteSpan datagram, SampleHeader& header, Span<float> values, Span<float> scales) noexcept -> bool
{
    if (datagram.size() < kSampleHeaderBytes) {
        return false;
    }
    const std::byte* at = datagram.data();
    const auto channels = static_cast<std::size_t>(at[5]);
    if (detail::get_u32(at) != kSampleMagic || static_cast<std::uint8_t>(at[4]) != kSampleVersion || channels == 0U || channels > kSourceMaxChannels
        || datagram.size() != sample_datagram_bytes(channels) || values.size() < channels || scales.size() < channels) {
        return false;
    }
    header.channels = static_cast<std::uint8_t>(channels);
    header.flags = detail::get_u16(at + 6);
    header.sequence = detail::get_u32(at + 8);
    header.time_ms = detail::get_u32(at + 12);
    header.name.fill('\0');
    for (std::size_t i = 0; i < kSourceNameBytes; ++i) {
        const char c = static_cast<char>(at[16U + i]);
        if (c == '\0') {
            break;
        }
        header.name[i] = c;
    }
    for (std::size_t c = 0; c < channels; ++c) {
        values[c] = detail::get_f32(at + kSampleHeaderBytes + c * sizeof(float));
        scales[c] = detail::get_f32(at + kSampleHeaderBytes + (channels + c) * sizeof(float));
    }
    return true;
}

// --- The samples of a source that wait for the clock of the node --------------------------------
//
// A source samples on its own clock and the network delays its datagrams by varying times; the
// node builds its windows on its own clock, one sample of every source per tick. Between the two
// stands this queue: push() takes a sample as it arrives, pop() gives the node the oldest one
// that waits. When none waits (a datagram is late or lost) the node gets the newest sample
// again; when more than kKeep wait (the source's clock runs ahead, or a burst came after a pause)
// the oldest ones go, so that the node never lags behind a source by more than kKeep samples.
class SampleFifo {
public:
    static constexpr std::size_t kDepth = 8;
    static constexpr std::size_t kKeep = 3;

    // Empties the queue for a source of `channels` channels and sets every counter to 0.
    auto reset(std::size_t channels) noexcept -> void
    {
        *this = SampleFifo {};
        channels_ = channels <= kSourceMaxChannels ? channels : kSourceMaxChannels;
    }

    // A sample that arrived at `now_ms` of the node's clock. `sequence` tells what was lost on the
    // way; a sample that comes after a newer one is left out, and a sequence that starts again
    // (the source was reset) is taken as a new start.
    auto push(std::uint32_t sequence, ConstSpan<float> values, std::uint32_t now_ms) noexcept -> void
    {
        if (values.size() != channels_ || channels_ == 0U) {
            ++mismatched_;
            return;
        }
        if (received_ != 0U) {
            const std::uint32_t expected = last_sequence_ + 1U;
            if (sequence != expected) {
                const std::uint32_t ahead = sequence - expected; // modulo 2^32
                if (ahead < 0x80000000U) {
                    lost_ += ahead;
                } else if (expected - sequence <= kDepth) {
                    ++late_; // overtaken on the way by a newer one
                    return;
                }
                // else: the source started again; nothing to count
            }
        }
        last_sequence_ = sequence;
        last_ms_ = now_ms;
        ++received_;
        if (used_ == kDepth) {
            first_ = (first_ + 1U) % kDepth; // full: the oldest one goes
            --used_;
            ++skipped_;
        }
        const std::size_t slot = (first_ + used_) % kDepth;
        for (std::size_t c = 0; c < channels_; ++c) {
            samples_[slot * kSourceMaxChannels + c] = values[c];
        }
        ++used_;
    }

    // The sample of the next tick into `values` (one element per channel). True: one that waited.
    // False: none waited, `values` is the newest sample again (zeros before the first one).
    auto pop(Span<float> values) noexcept -> bool
    {
        while (used_ > kKeep + 1U) {
            first_ = (first_ + 1U) % kDepth;
            --used_;
            ++skipped_;
        }
        const bool fresh = used_ != 0U;
        if (fresh) {
            for (std::size_t c = 0; c < channels_; ++c) {
                newest_[c] = samples_[first_ * kSourceMaxChannels + c];
            }
            first_ = (first_ + 1U) % kDepth;
            --used_;
        } else if (received_ != 0U) {
            ++repeated_;
        }
        for (std::size_t c = 0; c < channels_ && c < values.size(); ++c) {
            values[c] = newest_[c];
        }
        return fresh;
    }

    // Whether a sample arrived within the last `timeout_ms`.
    [[nodiscard]] auto alive(std::uint32_t now_ms, std::uint32_t timeout_ms) const noexcept -> bool
    {
        return received_ != 0U && now_ms - last_ms_ <= timeout_ms;
    }

    [[nodiscard]] auto channels() const noexcept -> std::size_t { return channels_; }
    [[nodiscard]] auto waiting() const noexcept -> std::size_t { return used_; }
    [[nodiscard]] auto received() const noexcept -> std::uint32_t { return received_; }
    [[nodiscard]] auto lost() const noexcept -> std::uint32_t { return lost_; } // gaps of the sequence
    [[nodiscard]] auto late() const noexcept -> std::uint32_t { return late_; } // arrived after a newer one: left out
    [[nodiscard]] auto repeated() const noexcept -> std::uint32_t { return repeated_; } // ticks without a new sample
    [[nodiscard]] auto skipped() const noexcept -> std::uint32_t { return skipped_; } // samples the node did not take
    [[nodiscard]] auto mismatched() const noexcept -> std::uint32_t { return mismatched_; } // another channel count
    [[nodiscard]] auto last_ms() const noexcept -> std::uint32_t { return last_ms_; }

private:
    std::array<float, kDepth * kSourceMaxChannels> samples_ {};
    std::array<float, kSourceMaxChannels> newest_ {};
    std::size_t channels_ { 0 };
    std::size_t first_ { 0 };
    std::size_t used_ { 0 };
    std::uint32_t last_sequence_ { 0 };
    std::uint32_t last_ms_ { 0 };
    std::uint32_t received_ { 0 };
    std::uint32_t lost_ { 0 };
    std::uint32_t late_ { 0 };
    std::uint32_t repeated_ { 0 };
    std::uint32_t skipped_ { 0 };
    std::uint32_t mismatched_ { 0 };
};

// --- The build settings that name channels and sources ------------------------------------------

namespace detail {

    // The next entry of a list separated by ',' (blanks around an entry do not count); false at the end.
    [[nodiscard]] inline auto next_entry(std::string_view& rest, std::string_view& entry) noexcept -> bool
    {
        while (!rest.empty()) {
            const auto comma = rest.find(',');
            entry = rest.substr(0, comma);
            rest = comma == std::string_view::npos ? std::string_view {} : rest.substr(comma + 1U);
            while (!entry.empty() && (entry.front() == ' ' || entry.front() == '\t')) {
                entry.remove_prefix(1);
            }
            while (!entry.empty() && (entry.back() == ' ' || entry.back() == '\t')) {
                entry.remove_suffix(1);
            }
            if (!entry.empty()) {
                return true;
            }
        }
        return false;
    }

} // namespace detail

// The channels of a board that the application uses (EDGEIST_BOARD_SENSOR_CHANNELS): `list`
// names them, separated by ','; an empty list takes all. `name_of(i)` is the name of channel i
// of the board (a std::string_view), which has `available` channels. Writes the indices of the
// chosen channels into `picked`, in the order of the board whatever the order of the list, and
// returns how many they are. 0 with `unknown` set: the list names a channel the board does not
// have (or names one twice).
template <typename NameOf>
[[nodiscard]] auto pick_channels(std::string_view list, std::size_t available, NameOf&& name_of, Span<std::uint8_t> picked, std::string_view& unknown) noexcept
    -> std::size_t
{
    unknown = {};
    std::array<bool, kSourceMaxChannels> chosen {};
    available = available <= kSourceMaxChannels ? available : kSourceMaxChannels;
    bool any = false;
    std::string_view rest = list;
    std::string_view entry;
    while (detail::next_entry(rest, entry)) {
        any = true;
        bool found = false;
        for (std::size_t i = 0; i < available; ++i) {
            if (entry == name_of(i)) {
                found = !chosen[i];
                chosen[i] = true;
                break;
            }
        }
        if (!found) {
            unknown = entry;
            return 0U;
        }
    }
    std::size_t count = 0;
    for (std::size_t i = 0; i < available && count < picked.size(); ++i) {
        if (!any || chosen[i]) {
            picked[count++] = static_cast<std::uint8_t>(i);
        }
    }
    return count;
}

// One source of the samples of a node.
struct SourceSpec {
    bool local { false }; // the sensors of this board; else a board that sends its samples
    std::array<char, kSourceNameBytes + 1U> name {}; // of a remote source: the name its datagrams carry
    std::size_t channels { 0 }; // of a remote source; the local one learns them from its sensors
};

// The sources of a node (EDGEIST_BOARD_SENSOR_SOURCES), separated by ',' and in the order their
// channels have in the model input: "local" for the sensors of this board, "<name>:<channels>"
// for a source that sends its samples under that name, as "local,psoc:6". An empty list is
// "local". False: an entry is neither, a name is longer than 8 characters or used twice, the
// channels are not 1 to 16, or there are more sources than `specs` holds.
[[nodiscard]] inline auto parse_sources(std::string_view list, Span<SourceSpec> specs, std::size_t& count) noexcept -> bool
{
    count = 0;
    std::string_view rest = list;
    std::string_view entry;
    while (detail::next_entry(rest, entry)) {
        if (count == specs.size()) {
            return false;
        }
        SourceSpec spec;
        if (entry == "local") {
            spec.local = true;
        } else {
            const auto colon = entry.find(':');
            if (colon == std::string_view::npos || colon == 0U || colon > kSourceNameBytes) {
                return false;
            }
            const std::string_view digits = entry.substr(colon + 1U);
            if (digits.empty() || digits.size() > 2U) {
                return false;
            }
            std::size_t channels = 0;
            for (const char c : digits) {
                if (c < '0' || c > '9') {
                    return false;
                }
                channels = channels * 10U + static_cast<std::size_t>(c - '0');
            }
            if (channels == 0U || channels > kSourceMaxChannels) {
                return false;
            }
            spec.channels = channels;
            std::memcpy(spec.name.data(), entry.data(), colon);
        }
        for (std::size_t i = 0; i < count; ++i) {
            if (specs[i].local == spec.local && std::string_view(specs[i].name.data()) == std::string_view(spec.name.data())) {
                return false;
            }
        }
        specs[count++] = spec;
    }
    if (count == 0U) {
        if (specs.empty()) {
            return false;
        }
        specs[0] = SourceSpec {};
        specs[0].local = true;
        count = 1;
    }
    return true;
}

} // namespace edgeist::app
