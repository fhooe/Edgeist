#pragma once

// The bit pattern of a float32 and back, and the byte order of the target: what C++20's
// std::bit_cast and std::endian (<bit>) give, here for every compiler the runtime is built with,
// also those whose library has neither (the GCC 8 of the ESP8266, boards/heltec-wifi-kit-8).
// A memcpy of four bytes compiles to a register move.

#include <cstdint>
#include <cstring>

namespace edgeist {

static_assert(sizeof(float) == sizeof(std::uint32_t), "float must be IEEE 754 binary32");

// The compiler's own copy where there is one: it stays a register move also under
// -fno-builtin-memcpy (ESP-IDF), where std::memcpy is a call.
[[nodiscard]] inline auto float_to_bits(float value) noexcept -> std::uint32_t
{
    std::uint32_t bits = 0;
#if defined(__GNUC__) || defined(__clang__)
    __builtin_memcpy(&bits, &value, sizeof(bits));
#else
    std::memcpy(&bits, &value, sizeof(bits));
#endif
    return bits;
}

[[nodiscard]] inline auto bits_to_float(std::uint32_t bits) noexcept -> float
{
    float value = 0.0F;
#if defined(__GNUC__) || defined(__clang__)
    __builtin_memcpy(&value, &bits, sizeof(value));
#else
    std::memcpy(&value, &bits, sizeof(value));
#endif
    return value;
}

// True when the target stores the least significant byte first. Code that is only fast on such a
// target asks this; its other branch must be right on any byte order.
#if defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__)
inline constexpr bool kLittleEndianTarget = __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__;
#elif defined(_MSC_VER)
inline constexpr bool kLittleEndianTarget = true; // every target of MSVC is little-endian
#else
inline constexpr bool kLittleEndianTarget = false;
#endif

} // namespace edgeist
