#pragma once

// The text log of the device program, one record per line.
//
// Every line starts with "@tc " and a tag, followed by fields "key=value" separated by
// single spaces:
//
//   @tc step index=3 loss=2.218750e+00 loss_bits=400e0000
//
// A value contains no space. The only exception is the last field of an "error" line
// (message=...), which runs to the end of the line. A float32 value is written twice: as
// a decimal number with seven significant digits for reading, and as "<key>_bits", the
// eight hexadecimal digits of its IEEE-754 bit pattern, which is what a comparison uses.
// Lists of floats ("bits=") hold bit patterns only, separated by commas.
//
// The lines are built without printf, without the heap and without floating-point
// arithmetic, so the same code runs on the host and on a microcontroller whose printf has
// no float support. A LineSink receives each finished line without a line terminator and sends it
// wherever the platform logs to (a file, a UART).
//
// LineWriter keeps a CRC-32 (the zlib polynomial) over every line it has sent, each
// followed by one '\n' whatever the sink appends. The last line of a log carries that
// value, so a capture with a lost or damaged line is recognised.

#include <cstddef>
#include <cstdint>
#include <string_view>

#include "edgeist/runtime/span.hpp"

namespace edgeist::train_compare {

inline constexpr std::string_view kLinePrefix = "@tc ";
// Characters a line buffer must hold; the longest lines are the lists of 16 bit patterns.
inline constexpr std::size_t kMinLineChars = 256;
// Floats per "out" line and parameter bytes per "p" line.
inline constexpr std::size_t kFloatsPerLine = 16;
inline constexpr std::size_t kHexBytesPerLine = 32;

class LineSink {
public:
    // `text` holds `length` characters and no line terminator; it is not zero terminated.
    virtual auto write_line(const char* text, std::size_t length) noexcept -> void = 0;

protected:
    ~LineSink() = default;
};

// Writes `value` as [-]d.dddddde[+-]dd (seven significant digits, correctly rounded: the
// text printf("%.6e") gives), or "nan", "inf", "-inf". Needs 14 characters; returns the
// number written, 0 if `out` is too small. Integer arithmetic only.
[[nodiscard]] auto format_float(float value, Span<char> out) noexcept -> std::size_t;

// The IEEE-754 bit pattern of a float32 value.
[[nodiscard]] auto float_bits(float value) noexcept -> std::uint32_t;

class LineWriter {
public:
    LineWriter(Span<char> buffer, LineSink& sink) noexcept
        : buffer_(buffer)
        , sink_(&sink)
    {
    }

    // Starts a line: "@tc <tag>".
    auto begin(std::string_view tag) noexcept -> LineWriter&;
    // Appends " key=value".
    auto text(std::string_view key, std::string_view value) noexcept -> LineWriter&;
    auto number(std::string_view key, std::uint64_t value) noexcept -> LineWriter&;
    // The same for a value that can be negative: " key=-128".
    auto integer(std::string_view key, std::int64_t value) noexcept -> LineWriter&;
    auto hex32(std::string_view key, std::uint32_t value) noexcept -> LineWriter&;
    // Appends " key=<decimal> key_bits=<hex>".
    auto real(std::string_view key, float value) noexcept -> LineWriter&;
    // Appends " key=" and then the bit patterns of `values`, separated by commas.
    auto float_list(std::string_view key, ConstSpan<float> values) noexcept -> LineWriter&;
    // Appends " key=" and then two hexadecimal digits per byte.
    auto hex_bytes(std::string_view key, ConstByteSpan bytes) noexcept -> LineWriter&;
    // Appends " a x b x c" style dimensions: " key=3x32x32".
    auto dimensions(std::string_view key, std::uint32_t a, std::uint32_t b, std::uint32_t c) noexcept -> LineWriter&;
    // Sends the line to the sink and adds it to the CRC.
    auto end() noexcept -> void;

    // CRC-32 of all lines sent so far, each followed by '\n'.
    [[nodiscard]] auto crc() const noexcept -> std::uint32_t { return crc_; }
    [[nodiscard]] auto lines() const noexcept -> std::uint32_t { return lines_; }
    // True once a line did not fit into the buffer and was cut off.
    [[nodiscard]] auto overflowed() const noexcept -> bool { return overflowed_; }

private:
    auto put(char c) noexcept -> void;
    auto put(std::string_view text) noexcept -> void;
    auto put_unsigned(std::uint64_t value) noexcept -> void;
    auto put_hex(std::uint32_t value, unsigned digits) noexcept -> void;
    auto key(std::string_view name) noexcept -> void;

    Span<char> buffer_ {};
    LineSink* sink_ { nullptr };
    std::size_t used_ { 0 };
    std::uint32_t crc_ { 0 };
    std::uint32_t lines_ { 0 };
    bool overflowed_ { false };
};

} // namespace edgeist::train_compare
