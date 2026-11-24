// The runtime's elementary functions (edgeist/runtime/math.hpp): special values, the accuracy
// against float64 references on a sample of every range, and a digest of the bits of fixed
// arguments that is the same on every platform: the point of these functions is that a board
// computes what the PC computes. A platform whose compiler or FPU gives other bits (a fused
// multiply-add, flushed subnormals) fails test_same_bits_on_every_platform.
//
// Every float32 argument was checked once (2026-11-23, x86-64; the program is described in
// doc/testing.md, section 7): exp at most 0.537 ulp (0.755 ulp for subnormal results), 0.05 %
// of the results not correctly rounded; log 0.840 ulp, 0.63 %; log1p 0.840 ulp, 0.4 %; tanh
// 0.816 ulp, 0.02 %. The bounds below are those maxima.
#include "test_support.hpp"

#include "edgeist/runtime/float_bits.hpp"
#include "edgeist/runtime/math.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>

namespace {

namespace em = edgeist::math;
using edgeist::bits_to_float;
using edgeist::float_to_bits;

constexpr float kInf = std::numeric_limits<float>::infinity();

// The ulp of the float32 nearest to v.
auto ulp_at(double v) -> double
{
    v = std::fabs(v);
    if (v < 0x1p-126) {
        return 0x1p-149;
    }
    int exponent = 0;
    (void)std::frexp(v, &exponent);
    return std::ldexp(1.0, exponent - 24);
}

auto is_nan(float x) -> bool
{
    return std::isnan(x);
}

auto same_bits(float a, float b) -> bool
{
    return float_to_bits(a) == float_to_bits(b);
}

void test_special_values()
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    EXPECT_TRUE(is_nan(em::exp(nan)) && is_nan(em::log(nan)) && is_nan(em::log1p(nan)) && is_nan(em::tanh(nan)));
    EXPECT_TRUE(em::exp(kInf) == kInf && same_bits(em::exp(-kInf), 0.0F));
    EXPECT_TRUE(em::exp(0.0F) == 1.0F && em::exp(-0.0F) == 1.0F);
    EXPECT_TRUE(em::exp(88.72283172607421875F) < kInf && em::exp(88.72283935546875F) == kInf);
    EXPECT_TRUE(em::exp(-103.97207641601562F) > 0.0F && same_bits(em::exp(-103.97208404541016F), 0.0F));
    EXPECT_TRUE(em::exp(-87.5F) > 0.0F && em::exp(-87.5F) < 0x1p-126F); // a subnormal result
    EXPECT_TRUE(em::exp(1.0F) == 2.71828182845904523536F);

    EXPECT_TRUE(em::log(0.0F) == -kInf && em::log(-0.0F) == -kInf);
    EXPECT_TRUE(is_nan(em::log(-1.0F)) && is_nan(em::log(-kInf)) && is_nan(em::log(-0x1p-149F)));
    EXPECT_TRUE(em::log(kInf) == kInf && same_bits(em::log(1.0F), 0.0F));
    EXPECT_TRUE(em::log(2.0F) == 0.693147180559945309417F);
    EXPECT_TRUE(em::log(0x1p-149F) == static_cast<float>(-149.0 * 0.693147180559945309417)); // the smallest subnormal

    EXPECT_TRUE(em::log1p(-1.0F) == -kInf && is_nan(em::log1p(-1.5F)) && is_nan(em::log1p(-kInf)));
    EXPECT_TRUE(em::log1p(kInf) == kInf);
    EXPECT_TRUE(same_bits(em::log1p(0.0F), 0.0F) && same_bits(em::log1p(-0.0F), -0.0F));
    EXPECT_TRUE(em::log1p(0x1p-30F) == 0x1p-30F);

    EXPECT_TRUE(same_bits(em::tanh(0.0F), 0.0F) && same_bits(em::tanh(-0.0F), -0.0F));
    EXPECT_TRUE(em::tanh(kInf) == 1.0F && em::tanh(-kInf) == -1.0F && em::tanh(20.0F) == 1.0F && em::tanh(-20.0F) == -1.0F);
    EXPECT_TRUE(em::tanh(0x1p-20F) == 0x1p-20F);
    for (const float x : { 0.3F, 0.55F, 0.7F, 2.0F, 8.9F }) {
        EXPECT_TRUE(same_bits(em::tanh(-x), -em::tanh(x))); // odd
    }
}

struct Range {
    const char* name;
    std::uint32_t first;
    std::uint32_t last;
    double bound;
};

// Every 257th float32 of each range; the error in ulps against the float64 function.
void check_accuracy(const char* function, const std::function<float(float)>& ours, const std::function<double(double)>& reference,
    std::initializer_list<Range> ranges)
{
    for (const auto& range : ranges) {
        double worst = 0.0;
        float worst_x = 0.0F;
        std::uint64_t count = 0;
        for (std::uint64_t bits = range.first; bits <= range.last; bits += 257U) {
            const float x = bits_to_float(static_cast<std::uint32_t>(bits));
            const double exact = reference(static_cast<double>(x));
            const double error = std::fabs(static_cast<double>(ours(x)) - exact) / ulp_at(exact);
            if (error > worst) {
                worst = error;
                worst_x = x;
            }
            ++count;
        }
        if (!(worst <= range.bound)) {
            char detail[160];
            std::snprintf(detail, sizeof(detail), "%s %s: %.4f ulp at %a (bound %.3f, %llu arguments)", function, range.name, worst,
                static_cast<double>(worst_x), range.bound, static_cast<unsigned long long>(count));
            testsupport::fail("accuracy", __FILE__, __LINE__, detail);
        }
    }
}

void test_accuracy()
{
    check_accuracy("exp", em::exp, [](double x) { return std::exp(x); },
        { { "[0, 88.72]", 0x00000000U, 0x42B17217U, 0.537 }, { "[-87.33, -0]", 0x80000000U, 0xC2AEAC4FU, 0.537 },
            { "subnormal results", 0xC2AEAC50U, 0xC2CFF1B4U, 0.755 } });
    check_accuracy("log", em::log, [](double x) { return std::log(x); }, { { "x > 0", 0x00000001U, 0x7F7FFFFFU, 0.840 } });
    check_accuracy("log1p", em::log1p, [](double x) { return std::log1p(x); },
        { { "(-1, 0]", 0x80000000U, 0xBF7FFFFFU, 0.840 }, { "x > 0", 0x00000001U, 0x7F7FFFFFU, 0.840 } });
    check_accuracy("tanh", em::tanh, [](double x) { return std::tanh(x); },
        { { "x >= 0", 0x00000000U, 0x7F7FFFFFU, 0.816 }, { "x < 0", 0x80000000U, 0xFF7FFFFFU, 0.816 } });
}

// FNV-1a over the bits of the results of fixed arguments. The value is the same on every
// platform; it changes only when an algorithm or a constant of math.cpp changes.
void test_same_bits_on_every_platform()
{
#if EDGEIST_DETERMINISTIC_MATH
    std::uint64_t digest = 14695981039346656037ULL;
    const auto add = [&digest](float value) {
        std::uint32_t bits = float_to_bits(value);
        for (int i = 0; i < 4; ++i) {
            digest = (digest ^ (bits & 0xFFU)) * 1099511628211ULL;
            bits >>= 8U;
        }
    };
    std::uint32_t state = 12345U;
    const auto next = [&state] {
        state = state * 1664525U + 1013904223U;
        return state;
    };
    // Arguments with random mantissas and signs, their exponents in the range where each
    // function does more than return a constant.
    const auto argument = [&next](int lowest_exponent, int highest_exponent, bool both_signs) {
        const std::uint32_t r = next();
        const auto exponent = static_cast<std::uint32_t>(lowest_exponent + static_cast<int>(r % static_cast<std::uint32_t>(highest_exponent - lowest_exponent + 1)));
        const std::uint32_t sign = both_signs ? (next() & 0x80000000U) : 0U;
        return bits_to_float(sign | ((exponent + 127U) << 23U) | (next() & 0x007FFFFFU));
    };
    for (int i = 0; i < 4096; ++i) {
        add(em::exp(argument(-30, 6, true)));
        add(em::log(argument(-149 + 23, 127, false)));
        add(em::log(bits_to_float(next() & 0x007FFFFFU))); // subnormal arguments
        add(em::log1p(argument(-30, 1, true) * 0.49F));
        add(em::log1p(argument(-2, 40, false)));
        add(em::tanh(argument(-14, 3, true)));
        // 1 - (1 + i % 100) / 1024: the product is exact, so no contraction can change the base.
        add(em::one_minus_power(1.0F - static_cast<float>(1 + i % 100) * 0x1p-10F, static_cast<std::uint32_t>(i) + 1U));
    }
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(digest));
    std::printf("digest of the math functions: %s\n", text);
    // Recorded on x86-64 with GCC 14 and Clang 19 at -O0 to -O3 -march=native (all with
    // -ffp-contract=off; with contraction the digest is another), 2026-11-23.
    EXPECT_TRUE(std::string(text) == "e385b68db39db122");
#endif
}

void test_one_minus_power()
{
    EXPECT_TRUE(em::one_minus_power(0.9F, 0U) == 0.0F);
    EXPECT_TRUE(em::one_minus_power(0.9F, 1U) == static_cast<float>(1.0 - static_cast<double>(0.9F)));
    EXPECT_TRUE(em::one_minus_power(0.999F, 2U) == static_cast<float>(1.0 - static_cast<double>(0.999F) * static_cast<double>(0.999F)));
    EXPECT_TRUE(em::one_minus_power(0.5F, 200U) == 1.0F);
    for (const std::uint32_t n : { 3U, 10U, 77U, 1000U, 12345U, 1000000U }) {
        for (const float base : { 0.9F, 0.99F, 0.999F, 0.9999F }) {
            const double exact = 1.0 - std::pow(static_cast<double>(base), static_cast<double>(n));
            EXPECT_TRUE(std::fabs(static_cast<double>(em::one_minus_power(base, n)) - exact) <= 0.5001 * ulp_at(exact));
        }
    }
}

} // namespace

int main()
{
    RUN_TEST(test_special_values);
    RUN_TEST(test_accuracy);
    RUN_TEST(test_same_bits_on_every_platform);
    RUN_TEST(test_one_minus_power);
    return testsupport::finish("Edgeist math");
}
