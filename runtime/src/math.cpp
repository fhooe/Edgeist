#include "edgeist/runtime/math.hpp"

#include <cmath>
#include <cstdint>
#include <limits>

#include "edgeist/runtime/float_bits.hpp"

// The constants were computed with mpmath at 256 bits and rounded to float32 to nearest; they
// are written as hexadecimal floating-point literals, which are exact. Every operation below
// is one float32 operation; the library is built with -ffp-contract=off, so no compiler fuses
// a multiplication and an addition (that would change the bits on targets with FMA).

namespace edgeist::math {

#if EDGEIST_DETERMINISTIC_MATH

namespace {

    constexpr float kInfinity = std::numeric_limits<float>::infinity();
    constexpr float kQuietNaN = std::numeric_limits<float>::quiet_NaN();

    // 2^n for n in [-126, 127], exact.
    [[nodiscard]] inline auto power_of_two(std::int32_t n) noexcept -> float
    {
        return bits_to_float(static_cast<std::uint32_t>(n + 127) << 23U);
    }

    // --- exp ---------------------------------------------------------------------------------
    //
    // x = k ln2/32 + r with k = round(32 x / ln 2) and |r| <= ln2/64 (plus a little from
    // rounding 32 x / ln 2), so exp(x) = 2^m 2^(j/32) exp(r) with k = 32 m + j. r comes from
    // Cody and Waite's two-part constant: ln2/32 = kLn2NHi + kLn2NLo, where kLn2NHi has 11
    // significant bits, so that k kLn2NHi is exact for |k| <= 4801 and x - k kLn2NHi is exact
    // (Sterbenz). exp(r) - 1 is its series up to r^4 (the rest is below 2^-35). 2^(j/32) is
    // the sum of a pair of floats from the table, which keeps its error far below one ulp;
    // the result is formed as hi + (hi p + lo), with one rounding at the end.

    constexpr float kInvLn2N = 0x1.715476p+5F; // 32 / ln 2
    constexpr float kLn2NHi = 0x1.63p-6F; // ln 2 / 32, 11 significant bits
    constexpr float kLn2NLo = -0x1.bd0106p-18F; // ln 2 / 32 - kLn2NHi
    constexpr float kShift = 0x1.8p+23F; // adding 1.5 * 2^23 rounds to an integer
    constexpr std::uint32_t kShiftBits = 0x4B400000U;
    constexpr float kC3 = 0x1.555556p-3F; // 1/6
    constexpr float kC4 = 0x1.555556p-5F; // 1/24
    constexpr float kExpOverflow = 0x1.62e42ep+6F; // the largest x whose exp(x) is finite
    constexpr float kExpUnderflow = -0x1.9fe368p+6F; // the smallest x with exp(x) > 2^-150

    // 2^(j/32), j = 0..31: the float32 nearest to it and the float32 nearest to the rest.
    constexpr float kExp2Table[64] = {
        0x1p+0F, 0.0F,
        0x1.059b0ep+0F, -0x1.9d4f52p-25F,
        0x1.0b5586p+0F, 0x1.9f3122p-25F,
        0x1.11301ep+0F, -0x1.fdb496p-25F,
        0x1.172b84p+0F, -0x1.c15742p-27F,
        0x1.1d4874p+0F, -0x1.d2e8cap-25F,
        0x1.2387a6p+0F, 0x1.ceac48p-25F,
        0x1.29e9ep+0F, -0x1.5c0424p-25F,
        0x1.306fep+0F, 0x1.4636e2p-25F,
        0x1.371a74p+0F, -0x1.18aac6p-25F,
        0x1.3dea64p+0F, 0x1.824684p-25F,
        0x1.44e086p+0F, 0x1.8624b4p-30F,
        0x1.4bfdaep+0F, -0x1.593abcp-25F,
        0x1.5342b6p+0F, -0x1.2c561p-25F,
        0x1.5ab07ep+0F, -0x1.5bd5ecp-27F,
        0x1.6247ecp+0F, -0x1.f8b55p-25F,
        0x1.6a09e6p+0F, 0x1.9fcef4p-26F,
        0x1.71f75ep+0F, 0x1.1d8beep-25F,
        0x1.7a1148p+0F, -0x1.829fdp-25F,
        0x1.82589ap+0F, -0x1.accc7cp-26F,
        0x1.8ace54p+0F, 0x1.15506ep-27F,
        0x1.93737cp+0F, -0x1.e64744p-25F,
        0x1.9c4918p+0F, 0x1.51f848p-27F,
        0x1.a5503cp+0F, -0x1.b83b54p-25F,
        0x1.ae89fap+0F, -0x1.a94b14p-26F,
        0x1.b7f77p+0F, -0x1.a09438p-25F,
        0x1.c199bep+0F, -0x1.3d56b2p-27F,
        0x1.cb720ep+0F, -0x1.8837ccp-27F,
        0x1.d5818ep+0F, -0x1.822dbcp-27F,
        0x1.dfc974p+0F, -0x1.908c94p-25F,
        0x1.ea4afap+0F, 0x1.52486cp-27F,
        0x1.f50766p+0F, -0x1.246ebp-26F,
    };

    // exp(x) = 2^m (hi + lo) before the last rounding, for x in [kExpUnderflow, kExpOverflow].
    struct ExpParts {
        float hi;
        float lo;
        std::int32_t m;
    };

    [[nodiscard]] inline auto exp_parts(float x) noexcept -> ExpParts
    {
        const float shifted = x * kInvLn2N + kShift;
        const auto k = static_cast<std::int32_t>(float_to_bits(shifted) - kShiftBits);
        const float kf = shifted - kShift;
        const float r = (x - kf * kLn2NHi) - kf * kLn2NLo;
        const float p = r + (r * r) * (0.5F + r * (kC3 + r * kC4));
        const auto j = 2U * (static_cast<std::uint32_t>(k) & 31U);
        const float hi = kExp2Table[j];
        return { hi, hi * p + kExp2Table[j + 1U], k >> 5 };
    }

    // a * b = p + e exactly (Dekker; without FMA): a and b are split into halves of 12 bits.
    inline void two_product(float a, float b, float& p, float& e) noexcept
    {
        constexpr float kSplitter = 4097.0F; // 2^12 + 1
        p = a * b;
        const float ca = kSplitter * a;
        const float a_hi = ca - (ca - a);
        const float a_lo = a - a_hi;
        const float cb = kSplitter * b;
        const float b_hi = cb - (cb - b);
        const float b_lo = b - b_hi;
        e = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    }

    // --- log ---------------------------------------------------------------------------------
    //
    // x = 2^k (1 + f) with 1 + f in [sqrt(2)/2, sqrt(2)), and log(1 + f) = 2 atanh(s) with
    // s = f / (2 + f), |s| <= 0.1716: = f - (f^2/2 - s (f^2/2 + R)), R = sum 2 s^(2n) / (2n + 1)
    // to n = 5 (the rest is below 2^-31 of the result). k ln 2 is added in two parts; kLn2Hi
    // has 16 significant bits, so k kLn2Hi is exact.

    constexpr float kLn2Hi = 0x1.62e4p-1F;
    constexpr float kLn2Lo = 0x1.7f7d1cp-20F;
    constexpr float kLg1 = 0x1.555556p-1F; // 2/3
    constexpr float kLg2 = 0x1.99999ap-2F; // 2/5
    constexpr float kLg3 = 0x1.24924ap-2F; // 2/7
    constexpr float kLg4 = 0x1.c71c72p-3F; // 2/9
    constexpr float kLg5 = 0x1.745d18p-3F; // 2/11
    constexpr float kTwoTo25 = 0x1p+25F;
    constexpr std::uint32_t kSqrt2Mantissa = 0x003504F3U; // the mantissa bits of the float below sqrt(2)
    constexpr float kSqrtHalfMinusOne = -0x1.2bec32p-2F; // the float above sqrt(2)/2 - 1
    constexpr float kSqrt2MinusOne = 0x1.a82798p-2F; // the float below sqrt(2) - 1

    // k ln 2 + log(1 + f) + low, for f in [sqrt(2)/2 - 1, sqrt(2) - 1); low is a correction much
    // smaller than an ulp of the result, added among the small parts (log1p's rounding error).
    [[nodiscard]] inline auto log_reduced(float f, std::int32_t k, float low) noexcept -> float
    {
        const float s = f / (2.0F + f);
        const float z = s * s;
        const float w = z * z;
        const float r = z * (kLg1 + w * (kLg3 + w * kLg5)) + w * (kLg2 + w * kLg4);
        const float hfsq = 0.5F * f * f;
        const auto kf = static_cast<float>(k);
        return kf * kLn2Hi - ((hfsq - (s * (hfsq + r) + (kf * kLn2Lo + low))) - f);
    }

    // x = 2^k (1 + f) for a positive normal x: k, and f in [sqrt(2)/2 - 1, sqrt(2) - 1), exactly.
    inline void split_log_argument(std::uint32_t bits, std::int32_t& k, float& f) noexcept
    {
        const std::uint32_t mantissa = bits & 0x007FFFFFU;
        // 0x00800000 when 1.mantissa >= sqrt(2): then 1 + f is half of it, and k one larger.
        const std::uint32_t halve = (mantissa + (0x00800000U - kSqrt2Mantissa)) & 0x00800000U;
        k += static_cast<std::int32_t>(bits >> 23U) - 127 + static_cast<std::int32_t>(halve >> 23U);
        f = bits_to_float(mantissa | (halve ^ 0x3F800000U)) - 1.0F;
    }

    // --- tanh --------------------------------------------------------------------------------
    //
    // Below 0.55: tanh(x) = x + x u P(u), u = x^2, with P the near-minimax polynomial of degree 6
    // for (tanh(x)/x - 1)/u on [0, 0.3025] (Chebyshev fit, mpmath). From 0.55 on, where tanh(x)
    // >= 0.5: 1 - 2 / (exp(2x) + 1). From 9.0109 on, tanh(x) rounds to 1.

    constexpr float kTanhSplit = 0x1.19999ap-1F; // 0.55
    constexpr float kTanhOne = 0x1.205968p+3F; // the smallest x with tanh(x) rounding to 1
    constexpr float kTanhTiny = 0x1p-12F; // below, tanh(x) rounds to x
    constexpr float kT0 = -0x1.555556p-2F;
    constexpr float kT1 = 0x1.11111p-3F;
    constexpr float kT2 = -0x1.ba1b3cp-5F;
    constexpr float kT3 = 0x1.663f2cp-6F;
    constexpr float kT4 = -0x1.2136fep-7F;
    constexpr float kT5 = 0x1.be44c4p-9F;
    constexpr float kT6 = -0x1.fa3d1cp-11F;

} // namespace

auto exp(float x) noexcept -> float
{
    if (!(x <= kExpOverflow)) {
        return std::isnan(x) ? x : kInfinity;
    }
    if (x < kExpUnderflow) {
        return 0.0F;
    }
    const ExpParts parts = exp_parts(x);
    const float y = parts.hi + parts.lo;
    const std::int32_t m = parts.m;
    if (m > 127) {
        return (y * 2.0F) * power_of_two(127);
    }
    if (m >= -125) {
        return y * power_of_two(m);
    }
    return (y * power_of_two(m + 64)) * power_of_two(-64); // subnormal: rounded once, here
}

auto log(float x) noexcept -> float
{
    std::uint32_t bits = float_to_bits(x);
    std::int32_t k = 0;
    if (bits < 0x00800000U || bits >= 0x7F800000U) {
        const std::uint32_t magnitude = bits & 0x7FFFFFFFU;
        if (magnitude == 0U) {
            return -kInfinity;
        }
        if (magnitude > 0x7F800000U) {
            return x;
        }
        if ((bits >> 31U) != 0U) {
            return kQuietNaN;
        }
        if (bits == 0x7F800000U) {
            return x;
        }
        x *= kTwoTo25; // subnormal: into the normal range, exactly
        bits = float_to_bits(x);
        k = -25;
    }
    float f = 0.0F;
    split_log_argument(bits, k, f);
    return log_reduced(f, k, 0.0F);
}

auto log1p(float x) noexcept -> float
{
    const std::uint32_t bits = float_to_bits(x);
    if ((bits & 0x7FFFFFFFU) > 0x7F800000U || bits == 0x7F800000U) {
        return x; // NaN, +infinity
    }
    if (!(x > -1.0F)) {
        return x == -1.0F ? -kInfinity : kQuietNaN;
    }
    if (x > kSqrtHalfMinusOne && x < kSqrt2MinusOne) {
        if (x == 0.0F) {
            return x; // keeps the sign of a zero
        }
        return log_reduced(x, 0, 0.0F); // 1 + x in the reduced range: f = x, no rounding
    }
    // u = 1 + x rounded; c = (1 + x) - u exactly (u - 1 is exact for u <= 2, u - x for u > 2),
    // and log(1 + x) = log(u) + c/u to far below an ulp.
    const float u = 1.0F + x;
    const float c = u <= 2.0F ? x - (u - 1.0F) : 1.0F - (u - x);
    std::int32_t k = 0;
    float f = 0.0F;
    split_log_argument(float_to_bits(u), k, f);
    return log_reduced(f, k, c / u);
}

auto tanh(float x) noexcept -> float
{
    const std::uint32_t bits = float_to_bits(x);
    const std::uint32_t sign = bits & 0x80000000U;
    const float a = bits_to_float(bits & 0x7FFFFFFFU);
    float t = 1.0F;
    if (!(a < kTanhOne)) {
        if (std::isnan(a)) {
            return x;
        }
    } else if (a >= kTanhSplit) {
        // 1 - 2 / (e + 1), e = exp(2a) = 2^m (hi + lo) unrounded (m in [1, 26]). e + 1 is kept as
        // an exact sum of two floats, the quotient's rounding error is recovered from the exact
        // product d (e + 1), and so is that of 1 - d: only the last addition rounds.
        const ExpParts e = exp_parts(a + a);
        const float scale = power_of_two(e.m);
        const float big = e.hi * scale;
        const float small = e.lo * scale;
        const float s = big + 1.0F;
        const float low = (1.0F - (s - big)) + small; // the rounding error of big + 1, exactly, plus small
        const float sum = s + low; // e + 1 = sum + sum_err
        const float sum_err = low - (sum - s);
        const float d = 2.0F / sum;
        float p = 0.0F;
        float p_err = 0.0F;
        two_product(d, sum, p, p_err);
        const float d_err = (((2.0F - p) - p_err) - d * sum_err) / sum; // 2 / (e + 1) = d + d_err
        const float t0 = 1.0F - d;
        const float t0_err = (1.0F - t0) - d; // 1 - d = t0 + t0_err
        t = t0 + (t0_err - d_err);
    } else if (a < kTanhTiny) {
        return x;
    } else {
        const float u = a * a;
        const float p = kT0 + u * (kT1 + u * (kT2 + u * (kT3 + u * (kT4 + u * (kT5 + u * kT6)))));
        t = a + a * (u * p);
    }
    return bits_to_float(float_to_bits(t) | sign);
}

#else

auto exp(float x) noexcept -> float
{
    return std::exp(x);
}

auto log(float x) noexcept -> float
{
    return std::log(x);
}

auto log1p(float x) noexcept -> float
{
    return std::log1p(x);
}

auto tanh(float x) noexcept -> float
{
    return std::tanh(x);
}

#endif

auto one_minus_power(float base, std::uint32_t n) noexcept -> float
{
    double power = 1.0;
    double square = static_cast<double>(base);
    while (n != 0U) {
        if ((n & 1U) != 0U) {
            power *= square;
        }
        n >>= 1U;
        if (n != 0U) {
            square *= square;
        }
    }
    return static_cast<float>(1.0 - power);
}

} // namespace edgeist::math
