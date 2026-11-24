// Random tensors and bit-exact comparisons for the tests that compare one implementation of a
// kernel with another (tests/test_conv_groups.cpp, tests/test_matrix_kernels.cpp).
#pragma once

#include "test_support.hpp"

#include <cstdint>

namespace testsupport {

using edgeist::ConstTypedTensorView;
using edgeist::MutableTypedTensorView;
using edgeist::NumericDataType;

inline auto bits_of(float value) -> std::uint32_t
{
    std::uint32_t out = 0;
    std::memcpy(&out, &value, sizeof(out));
    return out;
}

inline void expect_same_bits(const std::vector<float>& actual, const std::vector<float>& expected, const std::string& name)
{
    if (actual.size() != expected.size()) {
        fail("vector sizes match", __FILE__, __LINE__, name);
        return;
    }
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (bits_of(actual[i]) != bits_of(expected[i])) {
            fail("vector element has the same bits", __FILE__, __LINE__,
                name + "[" + std::to_string(i) + "] " + std::to_string(actual[i]) + " vs " + std::to_string(expected[i]));
            return;
        }
    }
}

inline auto type_name(NumericDataType type) -> std::string
{
    return std::string(edgeist::numeric_data_type_name(type));
}

// xorshift64*: the same numbers on every platform.
class Rng {
public:
    explicit Rng(std::uint64_t seed)
        : state_(seed * 0x9E3779B97F4A7C15ULL + 0x1234567ULL)
    {
    }

    auto next() -> std::uint64_t
    {
        state_ ^= state_ >> 12U;
        state_ ^= state_ << 25U;
        state_ ^= state_ >> 27U;
        return state_ * 0x2545F4914F6CDD1DULL;
    }

    // Uniform in [low, high].
    auto range(std::uint32_t low, std::uint32_t high) -> std::uint32_t
    {
        return low + static_cast<std::uint32_t>((next() >> 20U) % (static_cast<std::uint64_t>(high) - low + 1U));
    }

    auto chance(std::uint32_t percent) -> bool
    {
        return range(1, 100) <= percent;
    }

    template <typename T, std::size_t N>
    auto pick(const std::array<T, N>& values) -> T
    {
        return values[range(0, static_cast<std::uint32_t>(N - 1U))];
    }

    // Finite values of both signs between -4 and 4, some of them zero or small.
    auto value() -> float
    {
        const auto kind = range(0, 19);
        if (kind == 0U) {
            return 0.0F;
        }
        const float magnitude = static_cast<float>(range(1, 4000)) / (kind == 1U ? 997000.0F : 997.0F);
        return chance(50) ? magnitude : -magnitude;
    }

private:
    std::uint64_t state_;
};

inline constexpr std::array<float, 5> kScales { 1.0F / 64.0F, 1.0F / 63.0F, 0.013F, 0.25F, 1.0F };

// A tensor with random content in its own allocation. `shift` puts the data at an odd
// address: parameter blocks in a model image are not aligned.
struct Tensor {
    NumericDataType type { NumericDataType::Float32 };
    float scale { 1.0F };
    std::size_t elements { 0 };
    std::size_t shift { 0 };
    std::vector<std::byte> storage;

    Tensor(Rng& rng, NumericDataType type_, std::size_t elements_)
        : type(type_)
        , scale(type_ == NumericDataType::Int8 ? rng.pick(kScales) : 1.0F)
        , elements(elements_)
        , shift(rng.chance(50) ? 1U : 0U)
        , storage(shift + edgeist::typed_tensor_bytes(elements_, type_))
    {
        for (std::size_t i = 0; i < elements; ++i) {
            if (type == NumericDataType::Int8) {
                storage[shift + i] = static_cast<std::byte>(rng.range(0, 255)); // every int8 value, also -128
            } else if (type == NumericDataType::Float16) {
                const auto bits = edgeist::float32_to_float16_bits(rng.value());
                std::memcpy(storage.data() + shift + 2U * i, &bits, sizeof(bits));
            } else {
                const float value = rng.value();
                std::memcpy(storage.data() + shift + 4U * i, &value, sizeof(value));
            }
        }
    }

    [[nodiscard]] auto bytes() const -> std::size_t { return storage.size() - shift; }
    [[nodiscard]] auto view() const -> ConstTypedTensorView
    {
        return { edgeist::ConstByteSpan(storage.data() + shift, bytes()), type, elements, scale };
    }
    [[nodiscard]] auto mutable_view() -> MutableTypedTensorView
    {
        return { edgeist::ByteSpan(storage.data() + shift, bytes()), type, elements, scale };
    }
};

inline auto random_floats(Rng& rng, std::size_t count) -> std::vector<float>
{
    std::vector<float> values(count);
    for (auto& value : values) {
        value = rng.value();
    }
    return values;
}

// Comparisons with a reference implementation: the same status, the same bytes, the same bits.
inline void expect_same_status(edgeist::Status actual, edgeist::Status expected, const std::string& what)
{
    if (actual.code != expected.code || actual.message != expected.message) {
        fail("status equals the reference", __FILE__, __LINE__, what + ": " + status_text(actual) + " vs " + status_text(expected));
    }
}

inline void expect_same_bytes(const std::vector<std::byte>& actual, const std::vector<std::byte>& expected, const std::string& what)
{
    if (actual != expected) {
        std::size_t first = 0;
        while (first < actual.size() && first < expected.size() && actual[first] == expected[first]) {
            ++first;
        }
        fail("bytes equal the reference", __FILE__, __LINE__, what + ", first difference at byte " + std::to_string(first));
    }
}

inline void expect_same_floats(const std::vector<float>& actual, const std::vector<float>& expected, const std::string& what)
{
    if (actual.size() != expected.size() || (!actual.empty() && std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)) != 0)) {
        expect_same_bits(actual, expected, what);
    }
}

} // namespace testsupport
