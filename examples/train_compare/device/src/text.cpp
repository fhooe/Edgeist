#include "train_compare/text.hpp"

#include <cmath>
#include <cstring>

#include "edgeist/runtime/checkpoint.hpp"

namespace edgeist::train_compare {

namespace {
    constexpr char kHexDigits[] = "0123456789abcdef";
    constexpr std::size_t kFloatChars = 14; // -d.dddddde+dd
} // namespace

auto float_bits(float value) noexcept -> std::uint32_t
{
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

auto format_float(float value, Span<char> out) noexcept -> std::size_t
{
    if (out.size() < kFloatChars) {
        return 0;
    }
    std::size_t at = 0;
    const auto put = [&](std::string_view text) noexcept {
        for (const char c : text) {
            out[at++] = c;
        }
    };
    if (std::isnan(value)) {
        put("nan");
        return at;
    }
    if (std::signbit(value)) {
        out[at++] = '-';
        value = -value;
    }
    if (std::isinf(value)) {
        put("inf");
        return at;
    }
    // Integer arithmetic only. With m the 24-bit mantissa, value = m * 2^e; the loops turn
    // that into x * 10^k with a 64-bit x that keeps at least 56 significant bits, and
    // `sticky` remembers whether any bit was dropped on the way. Rounding x to seven
    // decimal digits, with ties to even, then gives the digits printf("%.6e") prints.
    const std::uint32_t bits = float_bits(value);
    std::uint64_t x = bits & 0x007FFFFFU;
    int e = static_cast<int>((bits >> 23U) & 0xFFU);
    if (e == 0) {
        e = -149; // subnormal
    } else {
        x |= 0x00800000U;
        e -= 150;
    }
    int exponent = 0;
    std::uint32_t digits = 0;
    if (x != 0U) {
        int k = 0;
        bool sticky = false;
        while (e > 0) {
            if ((x >> 63U) != 0U) {
                sticky = sticky || x % 10U != 0U;
                x /= 10U;
                ++k;
            } else {
                x <<= 1U;
                --e;
            }
        }
        while (e < 0) {
            if (x <= UINT64_MAX / 10U) {
                x *= 10U;
                --k;
            } else {
                sticky = sticky || (x & 1U) != 0U;
                x >>= 1U;
                ++e;
            }
        }
        std::uint64_t divisor = 1;
        while (x / divisor >= 10000000U) {
            divisor *= 10U;
            ++k;
        }
        std::uint64_t quotient = x / divisor;
        const std::uint64_t remainder = x % divisor;
        const std::uint64_t half = divisor / 2U;
        if (divisor > 1U && (remainder > half || (remainder == half && (sticky || (quotient & 1U) != 0U)))) {
            ++quotient;
        }
        if (quotient >= 10000000U) { // rounded up to 10.00000
            quotient /= 10U;
            ++k;
        }
        while (quotient < 1000000U) { // an exact value with fewer than seven digits
            quotient *= 10U;
            --k;
        }
        digits = static_cast<std::uint32_t>(quotient);
        exponent = k + 6;
    }
    char text[7];
    for (std::size_t i = 7; i-- > 0U;) {
        text[i] = static_cast<char>('0' + digits % 10U);
        digits /= 10U;
    }
    out[at++] = text[0];
    out[at++] = '.';
    for (std::size_t i = 1; i < 7U; ++i) {
        out[at++] = text[i];
    }
    out[at++] = 'e';
    out[at++] = exponent < 0 ? '-' : '+';
    const auto magnitude = static_cast<unsigned>(exponent < 0 ? -exponent : exponent);
    out[at++] = static_cast<char>('0' + magnitude / 10U);
    out[at++] = static_cast<char>('0' + magnitude % 10U);
    return at;
}

auto LineWriter::put(char c) noexcept -> void
{
    if (used_ < buffer_.size()) {
        buffer_[used_++] = c;
    } else {
        overflowed_ = true;
    }
}

auto LineWriter::put(std::string_view text) noexcept -> void
{
    for (const char c : text) {
        put(c);
    }
}

auto LineWriter::put_unsigned(std::uint64_t value) noexcept -> void
{
    char digits[20];
    std::size_t count = 0;
    do {
        digits[count++] = static_cast<char>('0' + value % 10U);
        value /= 10U;
    } while (value != 0U);
    while (count > 0U) {
        put(digits[--count]);
    }
}

auto LineWriter::put_hex(std::uint32_t value, unsigned digits) noexcept -> void
{
    for (unsigned i = digits; i-- > 0U;) {
        put(kHexDigits[(value >> (4U * i)) & 0x0FU]);
    }
}

auto LineWriter::key(std::string_view name) noexcept -> void
{
    put(' ');
    put(name);
    put('=');
}

auto LineWriter::begin(std::string_view tag) noexcept -> LineWriter&
{
    used_ = 0;
    put(kLinePrefix);
    put(tag);
    return *this;
}

auto LineWriter::text(std::string_view name, std::string_view value) noexcept -> LineWriter&
{
    key(name);
    put(value);
    return *this;
}

auto LineWriter::number(std::string_view name, std::uint64_t value) noexcept -> LineWriter&
{
    key(name);
    put_unsigned(value);
    return *this;
}

auto LineWriter::integer(std::string_view name, std::int64_t value) noexcept -> LineWriter&
{
    key(name);
    if (value < 0) {
        put('-');
        // The magnitude without the overflow of -value for the smallest int64.
        put_unsigned(~static_cast<std::uint64_t>(value) + 1U);
    } else {
        put_unsigned(static_cast<std::uint64_t>(value));
    }
    return *this;
}

auto LineWriter::hex32(std::string_view name, std::uint32_t value) noexcept -> LineWriter&
{
    key(name);
    put_hex(value, 8U);
    return *this;
}

auto LineWriter::real(std::string_view name, float value) noexcept -> LineWriter&
{
    char decimal[kFloatChars];
    const auto length = format_float(value, Span<char>(decimal, sizeof(decimal)));
    key(name);
    put(std::string_view(decimal, length));
    put(' ');
    put(name);
    put("_bits=");
    put_hex(float_bits(value), 8U);
    return *this;
}

auto LineWriter::float_list(std::string_view name, ConstSpan<float> values) noexcept -> LineWriter&
{
    key(name);
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0U) {
            put(',');
        }
        put_hex(float_bits(values[i]), 8U);
    }
    return *this;
}

auto LineWriter::hex_bytes(std::string_view name, ConstByteSpan bytes) noexcept -> LineWriter&
{
    key(name);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        put_hex(static_cast<std::uint32_t>(bytes[i]), 2U);
    }
    return *this;
}

auto LineWriter::dimensions(std::string_view name, std::uint32_t a, std::uint32_t b, std::uint32_t c) noexcept -> LineWriter&
{
    key(name);
    put_unsigned(a);
    put('x');
    put_unsigned(b);
    put('x');
    put_unsigned(c);
    return *this;
}

auto LineWriter::end() noexcept -> void
{
    const ConstByteSpan line(reinterpret_cast<const std::byte*>(buffer_.data()), used_);
    const std::byte newline[] { static_cast<std::byte>('\n') };
    crc_ = crc32(ConstByteSpan(newline, 1U), crc32(line, crc_));
    ++lines_;
    sink_->write_line(buffer_.data(), used_);
    used_ = 0;
}

} // namespace edgeist::train_compare
