// Graph execution: the Add and Mul layers, models with skip connections against tools/golden_graph.py
// and against equivalent chains, memory planning by tensor lifetime, training with gradients
// summed at forks, and partitions that respect skip connections (doc/graph_execution.md).
#include "test_support.hpp"

#include "edgeist/distributed/host_loopback.hpp"
#include "edgeist/distributed/node.hpp"
#include "edgeist/runtime/graph_plan.hpp"

#include <cstdint>
#include <memory>
#include <thread>
#include <utility>

namespace {

using namespace testsupport;
using edgeist::ActivationKind;
using edgeist::ConstSpan;
using edgeist::ConstTypedTensorView;
using edgeist::DataEncodingId;
using edgeist::ErrorCode;
using edgeist::MutableTypedTensorView;
using edgeist::NumericDataType;
using edgeist::Span;
namespace act = edgeist::activations;

const std::array<ActivationKind, 7> kActivations { ActivationKind::None, ActivationKind::ReLU, ActivationKind::ReLU6, ActivationKind::Sigmoid,
    ActivationKind::Tanh, ActivationKind::HardSigmoid, ActivationKind::HardSwish };
const std::array<NumericDataType, 3> kTypes { NumericDataType::Float32, NumericDataType::Float16, NumericDataType::Int8 };

// --- Small helpers -------------------------------------------------------------------------

auto bits_of(float value) -> std::uint32_t
{
    std::uint32_t out = 0;
    std::memcpy(&out, &value, sizeof(out));
    return out;
}

void expect_same_bits(const std::vector<float>& actual, const std::vector<float>& expected, const std::string& name)
{
    if (actual.size() != expected.size()) {
        fail("vector sizes match", __FILE__, __LINE__, name);
        return;
    }
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (bits_of(actual[i]) != bits_of(expected[i])) {
            fail("vector element has the same bits", __FILE__, __LINE__,
                name + "[" + std::to_string(i) + "] " + std::to_string(actual[i]) + " vs " + std::to_string(expected[i]));
        }
    }
}

auto const_view(const std::vector<std::byte>& bytes, NumericDataType type, float scale) -> ConstTypedTensorView
{
    return { edgeist::ConstByteSpan(bytes.data(), bytes.size()), type, bytes.size() / edgeist::numeric_data_type_bytes(type), scale };
}

auto mutable_view(std::vector<std::byte>& bytes, NumericDataType type, float scale) -> MutableTypedTensorView
{
    return { edgeist::ByteSpan(bytes.data(), bytes.size()), type, bytes.size() / edgeist::numeric_data_type_bytes(type), scale };
}

auto encode(const std::vector<float>& values, NumericDataType type, float scale) -> std::vector<std::byte>
{
    std::vector<std::byte> bytes(edgeist::typed_tensor_bytes(values.size(), type));
    EXPECT_OK(edgeist::encode_float_span(ConstSpan<float>(values), mutable_view(bytes, type, scale)));
    return bytes;
}

auto decode(const std::vector<std::byte>& bytes, NumericDataType type, float scale) -> std::vector<float>
{
    std::vector<float> values(bytes.size() / edgeist::numeric_data_type_bytes(type));
    EXPECT_OK(edgeist::decode_to_float_span(const_view(bytes, type, scale), Span<float>(values)));
    return values;
}

// --- The Add kernel --------------------------------------------------------------------------

void test_add_kernel_forward()
{
    const std::size_t elements = 40; // more than one chunk of the typed activation kernels
    auto a = exact_inputs(elements, 2);
    auto b = exact_inputs(elements, 7);
    for (std::size_t i = 0; i < elements; ++i) {
        a[i] *= 4.0F; // sums between -8 and 8: every region of every activation
        b[i] *= 4.0F;
    }
    for (const auto type : kTypes) {
        const float scale = 1.0F / 32.0F; // int8 holds up to 127/32: the largest inputs and sums saturate
        const auto first = encode(a, type, scale);
        const auto second = encode(b, type, scale);
        // The float sums of the stored inputs, not yet rounded to the output type.
        const auto stored_a = decode(first, type, scale);
        const auto stored_b = decode(second, type, scale);
        std::vector<float> sums(elements, 0.0F);
        bool positive = false;
        bool negative = false;
        bool saturates = false;
        for (std::size_t i = 0; i < elements; ++i) {
            sums[i] = stored_a[i] + stored_b[i];
            positive = positive || sums[i] > 0.0F;
            negative = negative || sums[i] < 0.0F;
            saturates = saturates || std::fabs(sums[i]) > 127.0F * scale;
        }
        EXPECT_TRUE(positive && negative && saturates);

        std::vector<std::byte> plain(first.size());
        EXPECT_OK(edgeist::layers::AddLayer::forward(const_view(first, type, scale), const_view(second, type, scale), mutable_view(plain, type, scale)));
        EXPECT_TRUE(plain == encode(sums, type, scale)); // int8: the sum saturates like every stored value

        for (const auto kind : kActivations) {
            std::vector<std::byte> fused(first.size());
            EXPECT_OK(
                edgeist::layers::AddLayer::forward(const_view(first, type, scale), const_view(second, type, scale), mutable_view(fused, type, scale), kind));
            // The activation of the float sum, stored once in the tensor's type ...
            std::vector<float> expected(elements, 0.0F);
            EXPECT_OK(act::apply(kind, ConstSpan<float>(sums), Span<float>(expected)));
            EXPECT_TRUE(fused == encode(expected, type, scale));
            if (type == NumericDataType::Float32) {
                // ... which in fp32 is what a standalone activation layer makes of the plain sum.
                std::vector<std::byte> standalone(plain.size());
                EXPECT_OK(edgeist::layers::ActivationLayer::forward(kind, const_view(plain, type, scale), mutable_view(standalone, type, scale)));
                EXPECT_TRUE(fused == standalone);
            }
            // The same tensor as both inputs, and the output in place of the first input.
            std::vector<float> doubled(elements, 0.0F);
            for (std::size_t i = 0; i < elements; ++i) {
                doubled[i] = act::value(kind, stored_a[i] + stored_a[i]);
            }
            std::vector<std::byte> twice(first.size());
            EXPECT_OK(
                edgeist::layers::AddLayer::forward(const_view(first, type, scale), const_view(first, type, scale), mutable_view(twice, type, scale), kind));
            EXPECT_TRUE(twice == encode(doubled, type, scale));
            auto in_place = first;
            EXPECT_OK(edgeist::layers::AddLayer::forward(const_view(in_place, type, scale), const_view(second, type, scale),
                mutable_view(in_place, type, scale), kind));
            EXPECT_TRUE(in_place == fused);
        }
    }

    // "Applied to the float sum" matters below fp32: with inputs whose sum the output type
    // cannot hold, rounding the sum to that type before the activation gives other values.
    // fp16 inputs of different magnitude, and int8 inputs on a finer grid than the output.
    for (const auto type : { NumericDataType::Float16, NumericDataType::Int8 }) {
        const float input_scale = 1.0F / 64.0F;
        const float output_scale = 1.0F / 8.0F;
        std::vector<float> fine_a(elements, 0.0F);
        std::vector<float> fine_b(elements, 0.0F);
        for (std::size_t i = 0; i < elements; ++i) {
            fine_a[i] = 0.09F * (static_cast<float>(i) - 20.0F);
            fine_b[i] = 0.0123F * static_cast<float>((i * 7U) % 13U) - 0.05F;
        }
        const auto first = encode(fine_a, type, input_scale);
        const auto second = encode(fine_b, type, input_scale);
        const auto stored_a = decode(first, type, input_scale);
        const auto stored_b = decode(second, type, input_scale);
        std::vector<float> sums(elements, 0.0F);
        for (std::size_t i = 0; i < elements; ++i) {
            sums[i] = stored_a[i] + stored_b[i];
        }
        const auto rounded_sums = decode(encode(sums, type, output_scale), type, output_scale);
        std::size_t telling = 0;
        for (const auto kind : kActivations) {
            std::vector<std::byte> fused(edgeist::typed_tensor_bytes(elements, type));
            EXPECT_OK(edgeist::layers::AddLayer::forward(const_view(first, type, input_scale), const_view(second, type, input_scale),
                mutable_view(fused, type, output_scale), kind));
            std::vector<float> expected(elements, 0.0F);
            EXPECT_OK(act::apply(kind, ConstSpan<float>(sums), Span<float>(expected)));
            EXPECT_TRUE(fused == encode(expected, type, output_scale));
            std::vector<float> rounded_first(elements, 0.0F);
            EXPECT_OK(act::apply(kind, ConstSpan<float>(rounded_sums), Span<float>(rounded_first)));
            telling += fused != encode(rounded_first, type, output_scale) ? 1U : 0U;
        }
        EXPECT_TRUE(telling >= 2U);
    }

    // Every view is decoded and encoded with its own scale and type: int8 inputs with two
    // scales, and inputs and output of three different types.
    const std::vector<float> x { 0.5F, -1.25F, 3.0F, -0.75F };
    const std::vector<float> y { 1.5F, 0.25F, -2.0F, -0.5F };
    const auto x8 = encode(x, NumericDataType::Int8, 1.0F / 32.0F);
    const auto y8 = encode(y, NumericDataType::Int8, 1.0F / 16.0F);
    std::vector<std::byte> sum8(4);
    EXPECT_OK(edgeist::layers::AddLayer::forward(const_view(x8, NumericDataType::Int8, 1.0F / 32.0F), const_view(y8, NumericDataType::Int8, 1.0F / 16.0F),
        mutable_view(sum8, NumericDataType::Int8, 1.0F / 8.0F)));
    expect_vectors_close(decode(sum8, NumericDataType::Int8, 1.0F / 8.0F), { 2.0F, -1.0F, 1.0F, -1.25F }, 0.0, "int8 add with three scales");
    const auto x16 = encode(x, NumericDataType::Float16, 1.0F);
    std::vector<std::byte> mixed(4U * sizeof(float));
    EXPECT_OK(edgeist::layers::AddLayer::forward(const_view(x16, NumericDataType::Float16, 1.0F), const_view(y8, NumericDataType::Int8, 1.0F / 16.0F),
        mutable_view(mixed, NumericDataType::Float32, 1.0F), ActivationKind::ReLU));
    expect_vectors_close(decode(mixed, NumericDataType::Float32, 1.0F), { 2.0F, 0.0F, 1.0F, 0.0F }, 0.0, "add of fp16 and int8 into fp32");

    // Element counts must agree; an unknown activation is an error, not "none".
    const auto three = encode({ 1.0F, 2.0F, 3.0F }, NumericDataType::Float32, 1.0F);
    const auto four = encode(x, NumericDataType::Float32, 1.0F);
    std::vector<std::byte> out(4U * sizeof(float));
    EXPECT_CODE(edgeist::layers::AddLayer::forward(const_view(four, NumericDataType::Float32, 1.0F), const_view(three, NumericDataType::Float32, 1.0F),
                    mutable_view(out, NumericDataType::Float32, 1.0F)),
        ErrorCode::ShapeMismatch);
    EXPECT_CODE(edgeist::layers::AddLayer::forward(const_view(three, NumericDataType::Float32, 1.0F), const_view(four, NumericDataType::Float32, 1.0F),
                    mutable_view(out, NumericDataType::Float32, 1.0F)),
        ErrorCode::ShapeMismatch);
    EXPECT_CODE(edgeist::layers::AddLayer::forward(const_view(four, NumericDataType::Float32, 1.0F), const_view(four, NumericDataType::Float32, 1.0F),
                    mutable_view(out, NumericDataType::Float32, 1.0F), static_cast<ActivationKind>(7)),
        ErrorCode::InvalidArgument);
    auto short_view = const_view(four, NumericDataType::Float32, 1.0F);
    short_view.bytes = short_view.bytes.subspan(0, 8);
    EXPECT_CODE(edgeist::layers::AddLayer::forward(short_view, const_view(four, NumericDataType::Float32, 1.0F), mutable_view(out, NumericDataType::Float32, 1.0F)),
        ErrorCode::BufferTooSmall);
    EXPECT_OK(edgeist::layers::AddLayer::forward(ConstTypedTensorView {}, ConstTypedTensorView {}, MutableTypedTensorView {})); // nothing to add
}

void test_add_kernel_backward()
{
    const std::vector<float> grad { 0.5F, -1.0F, 0.0F, 2.25F };
    std::vector<float> first(4, 9.0F);
    EXPECT_OK(edgeist::layers::AddLayer::backward(ConstSpan<float>(grad), Span<float>(first), false));
    expect_same_bits(first, grad, "add backward passes the gradient on");
    // A second reader of the same tensor adds its share.
    EXPECT_OK(edgeist::layers::AddLayer::backward(ConstSpan<float>(grad), Span<float>(first), true));
    expect_same_bits(first, { 1.0F, -2.0F, 0.0F, 4.5F }, "add backward accumulates");
    // In place: nothing to copy, and x += x.
    auto same = grad;
    EXPECT_OK(edgeist::layers::AddLayer::backward(ConstSpan<float>(same), Span<float>(same), false));
    expect_same_bits(same, grad, "add backward in place");
    EXPECT_OK(edgeist::layers::AddLayer::backward(ConstSpan<float>(same), Span<float>(same), true));
    expect_same_bits(same, { 1.0F, -2.0F, 0.0F, 4.5F }, "add backward accumulates in place");
    // A longer destination keeps its tail.
    std::vector<float> longer(6, 7.0F);
    EXPECT_OK(edgeist::layers::AddLayer::backward(ConstSpan<float>(grad), Span<float>(longer), false));
    expect_same_bits(longer, { 0.5F, -1.0F, 0.0F, 2.25F, 7.0F, 7.0F }, "add backward writes grad_output.size() elements");

    EXPECT_CODE(edgeist::layers::AddLayer::backward(ConstSpan<float>(grad), Span<float>(first.data(), 3), false), ErrorCode::BufferTooSmall);
    EXPECT_CODE(edgeist::layers::AddLayer::backward(ConstSpan<float>(grad), Span<float>(), false), ErrorCode::NullPointer);
    EXPECT_CODE(edgeist::layers::AddLayer::backward(ConstSpan<float>(nullptr, 4), Span<float>(first), true), ErrorCode::NullPointer);
    EXPECT_OK(edgeist::layers::AddLayer::backward(ConstSpan<float>(), Span<float>(), true));
}

// --- The Mul kernel --------------------------------------------------------------------------

void test_mul_kernel()
{
    using edgeist::layers::MulLayer;
    const std::size_t channels = 4;
    const std::size_t elements = 40; // 4 channels of 10
    const std::size_t run = elements / channels;
    auto a = exact_inputs(elements, 3);
    auto b = exact_inputs(elements, 5);
    auto s = exact_inputs(channels, 9);
    for (auto& v : a) {
        v *= 4.0F;
    }
    for (auto& v : b) {
        v *= 2.0F;
    }
    for (const auto type : kTypes) {
        const float scale = 1.0F / 16.0F;
        const auto first = encode(a, type, scale);
        const auto second = encode(b, type, scale);
        const auto per_channel = encode(s, type, scale);
        const auto stored_a = decode(first, type, scale);
        const auto stored_b = decode(second, type, scale);
        const auto stored_s = decode(per_channel, type, scale);
        for (const auto activation : kActivations) {
            const std::string tag = std::string(edgeist::numeric_data_type_name(type)) + " activation " + std::to_string(static_cast<int>(activation));
            // Same size: the float product of the stored inputs, activated, rounded once to the output type.
            std::vector<float> expected(elements);
            for (std::size_t i = 0; i < elements; ++i) {
                const float product = stored_a[i] * stored_b[i];
                expected[i] = activation == ActivationKind::None ? product : act::value(activation, product);
            }
            std::vector<std::byte> out(first.size());
            EXPECT_OK(MulLayer::forward(const_view(first, type, scale), const_view(second, type, scale), mutable_view(out, type, scale), channels, activation));
            expect_same_bits(decode(out, type, scale), decode(encode(expected, type, scale), type, scale), "mul same size " + tag);
            // One value per channel scales the 10 elements of its channel.
            for (std::size_t i = 0; i < elements; ++i) {
                const float product = stored_a[i] * stored_s[i / run];
                expected[i] = activation == ActivationKind::None ? product : act::value(activation, product);
            }
            EXPECT_OK(
                MulLayer::forward(const_view(first, type, scale), const_view(per_channel, type, scale), mutable_view(out, type, scale), channels, activation));
            expect_same_bits(decode(out, type, scale), decode(encode(expected, type, scale), type, scale), "mul per channel " + tag);
            // In place over the first input.
            auto in_place = first;
            EXPECT_OK(MulLayer::forward(const_view(in_place, type, scale), const_view(per_channel, type, scale), mutable_view(in_place, type, scale),
                channels, activation));
            expect_same_bits(decode(in_place, type, scale), decode(out, type, scale), "mul in place " + tag);
        }
    }

    // Mixed types take the generic path and give the same values.
    {
        const auto first = encode(a, NumericDataType::Float32, 1.0F);
        const auto second = encode(s, NumericDataType::Float16, 1.0F);
        std::vector<std::byte> out(edgeist::typed_tensor_bytes(elements, NumericDataType::Float32));
        EXPECT_OK(MulLayer::forward(const_view(first, NumericDataType::Float32, 1.0F), const_view(second, NumericDataType::Float16, 1.0F),
            mutable_view(out, NumericDataType::Float32, 1.0F), channels));
        const auto stored_s = decode(second, NumericDataType::Float16, 1.0F);
        std::vector<float> expected(elements);
        for (std::size_t i = 0; i < elements; ++i) {
            expected[i] = a[i] * stored_s[i / run];
        }
        expect_same_bits(decode(out, NumericDataType::Float32, 1.0F), expected, "mul of mixed types");
    }

    // Backward: each input gets the output gradient times the other input; a per-channel
    // value sums the products of its channel in element order.
    const auto fa = encode(a, NumericDataType::Float32, 1.0F);
    const auto fb = encode(b, NumericDataType::Float32, 1.0F);
    const auto fs = encode(s, NumericDataType::Float32, 1.0F);
    const auto g = exact_inputs(elements, 11);
    std::vector<float> grad(elements);
    EXPECT_OK(MulLayer::backward_first(ConstSpan<float>(g), const_view(fb, NumericDataType::Float32, 1.0F), channels, Span<float>(grad)));
    for (std::size_t i = 0; i < elements; ++i) {
        EXPECT_TRUE(bits_of(grad[i]) == bits_of(g[i] * b[i]));
    }
    EXPECT_OK(MulLayer::backward_first(ConstSpan<float>(g), const_view(fs, NumericDataType::Float32, 1.0F), channels, Span<float>(grad)));
    for (std::size_t i = 0; i < elements; ++i) {
        EXPECT_TRUE(bits_of(grad[i]) == bits_of(g[i] * s[i / run]));
    }
    EXPECT_OK(MulLayer::backward_second(ConstSpan<float>(g), const_view(fa, NumericDataType::Float32, 1.0F), channels, Span<float>(grad)));
    for (std::size_t i = 0; i < elements; ++i) {
        EXPECT_TRUE(bits_of(grad[i]) == bits_of(g[i] * a[i]));
    }
    std::vector<float> grad_s(channels);
    EXPECT_OK(MulLayer::backward_second(ConstSpan<float>(g), const_view(fa, NumericDataType::Float32, 1.0F), channels, Span<float>(grad_s)));
    for (std::size_t c = 0; c < channels; ++c) {
        float sum = g[c * run] * a[c * run];
        for (std::size_t k = 1; k < run; ++k) {
            sum += g[c * run + k] * a[c * run + k];
        }
        EXPECT_TRUE(bits_of(grad_s[c]) == bits_of(sum));
    }
    // In place: the gradient at the second input may start at the output gradient.
    auto shared = g;
    EXPECT_OK(MulLayer::backward_second(ConstSpan<float>(shared), const_view(fa, NumericDataType::Float32, 1.0F), channels, Span<float>(shared.data(), channels)));
    expect_same_bits(std::vector<float>(shared.begin(), shared.begin() + static_cast<std::ptrdiff_t>(channels)), grad_s, "mul backward_second in place");
    EXPECT_OK(MulLayer::backward_square(ConstSpan<float>(g), const_view(fa, NumericDataType::Float32, 1.0F), Span<float>(grad)));
    for (std::size_t i = 0; i < elements; ++i) {
        EXPECT_TRUE(bits_of(grad[i]) == bits_of(g[i] * a[i] + g[i] * a[i]));
    }

    // Shapes and arguments.
    std::vector<std::byte> out(fa.size());
    const auto out_view = mutable_view(out, NumericDataType::Float32, 1.0F);
    const auto fa_view = const_view(fa, NumericDataType::Float32, 1.0F);
    EXPECT_CODE(MulLayer::forward(fa_view, const_view(fs, NumericDataType::Float32, 1.0F), out_view, 3), ErrorCode::ShapeMismatch);
    EXPECT_CODE(MulLayer::forward(fa_view, const_view(fs, NumericDataType::Float32, 1.0F), out_view, 0), ErrorCode::ShapeMismatch);
    EXPECT_CODE(MulLayer::forward(fa_view, const_view(fs, NumericDataType::Float32, 1.0F), out_view, 8), ErrorCode::ShapeMismatch);
    EXPECT_CODE(MulLayer::forward(fa_view, const_view(fs, NumericDataType::Float32, 1.0F), mutable_view(out, NumericDataType::Float16, 1.0F), channels),
        ErrorCode::ShapeMismatch);
    EXPECT_CODE(MulLayer::forward(fa_view, const_view(fs, NumericDataType::Float32, 1.0F), out_view, channels, static_cast<ActivationKind>(42)),
        ErrorCode::InvalidArgument);
    EXPECT_CODE(MulLayer::backward_second(ConstSpan<float>(g), fa_view, channels, Span<float>(grad_s.data(), 3)), ErrorCode::ShapeMismatch);
    EXPECT_CODE(MulLayer::backward_first(ConstSpan<float>(g), const_view(fs, NumericDataType::Float32, 1.0F), channels, Span<float>(grad.data(), 8)),
        ErrorCode::BufferTooSmall);
    EXPECT_CODE(MulLayer::backward_square(ConstSpan<float>(g), const_view(fs, NumericDataType::Float32, 1.0F), Span<float>(grad)), ErrorCode::ShapeMismatch);
}

// --- Networks ----------------------------------------------------------------------------------

struct Network {
    const char* name; // key in tools/golden_graph.py
    std::vector<LayerSpec> spec;
    edgeist::LossKind loss;
    TargetMode targets;
    std::vector<DataEncodingId> golden_types; // execution types below fp32 with a golden reference
};

// NETWORKS of tools/golden_graph.py, layer by layer.
auto golden_networks() -> const std::vector<Network>&
{
    using enum ActivationKind;
    const std::vector<DataEncodingId> both { DataEncodingId::Float16, DataEncodingId::Int8 };
    static const std::vector<Network> all {
        // A residual block of Linear layers: x + f(x).
        { "res_linear", { linear(4, 8).fused(ReLU), linear(8, 8).fused(ReLU), linear(8, 8), add(8, 0, 2), linear(8, 3) },
            edgeist::LossKind::SoftmaxCrossEntropy, TargetMode::OneHot, both },
        // MobileNetV2-like block with groups = 1: stem, expand 1x1, 3x3, project 1x1, Add.
        { "res_conv",
            { conv2d(1, 2, 2, 2, 3, 1, 1), conv2d(2, 4, 2, 2, 1, 0, 1).fused(ReLU6), conv2d(4, 4, 2, 2, 3, 1, 1).fused(ReLU6), conv2d(4, 2, 2, 2, 1, 0, 1),
                add(8, 0, 3, 2), flatten(8), linear(8, 3) },
            edgeist::LossKind::MeanSquaredError, TargetMode::Regression, { DataEncodingId::Int8 } },
        // Two residual blocks in a row. The skip is the first input of one Add and the second of the other.
        { "res_double",
            { linear(4, 8).fused(ReLU), linear(8, 8).fused(Tanh), linear(8, 8), add(8, 0, 2), linear(8, 8).fused(ReLU), linear(8, 8), add(8, 5, 3),
                linear(8, 3), softmax(3) },
            edgeist::LossKind::CrossEntropy, TargetMode::OneHot, {} },
        // The Add has a fused ReLU.
        { "add_relu", { linear(4, 8), linear(8, 8).fused(Tanh), linear(8, 8), add(8, 0, 2).fused(ReLU), linear(8, 3) }, edgeist::LossKind::MeanSquaredError,
            TargetMode::Regression, both },
        // The output of layer 0 has three readers: layers 1, 2 and 4.
        { "three_readers", { linear(4, 8).fused(ReLU), linear(8, 8).fused(Tanh), add(8, 0, 1), linear(8, 8), add(8, 0, 3), linear(8, 3) },
            edgeist::LossKind::MeanSquaredError, TargetMode::Regression, both },
        // Two branches from layer 0; layer 1 is read by the Add only, two layers later.
        { "branches", { linear(4, 8).fused(ReLU), linear(8, 6).fused(Tanh), linear(8, 6).after({ 0 }), add(6, 1, 2), linear(6, 3) },
            edgeist::LossKind::MeanSquaredError, TargetMode::Regression, both },
        // Layer 2 reads the output of layer 0 with both inputs, and layer 1 reads it as well.
        { "read_twice", { linear(4, 8).fused(ReLU), linear(8, 8).fused(Tanh), add(8, 0, 0), add(8, 1, 2), linear(8, 3) },
            edgeist::LossKind::MeanSquaredError, TargetMode::Regression, both },
        // The Add is the last layer; its fused Sigmoid meets the binary cross-entropy.
        { "add_output", { linear(4, 3), linear(3, 3).fused(Tanh), add(3, 0, 1).fused(Sigmoid) }, edgeist::LossKind::SigmoidBinaryCrossEntropy,
            TargetMode::Binary, both },
        // An excitation of Linear layers, x * hard_sigmoid(W x + b): the first input of the Mul is held.
        { "se_linear", { linear(4, 8).fused(ReLU), linear(8, 8).fused(HardSigmoid), mul(8, 8, 0, 1), linear(8, 3) }, edgeist::LossKind::MeanSquaredError,
            TargetMode::Regression, both },
        // The gate is held, the first input comes from the layer in front; the Mul has a fused Tanh.
        { "gate_first", { linear(4, 8).fused(Sigmoid), linear(8, 8).fused(ReLU), mul(8, 8, 1, 0).fused(Tanh), linear(8, 3) },
            edgeist::LossKind::MeanSquaredError, TargetMode::Regression, both },
        // Squeeze-and-excitation as in MobileNetV3: one value per channel scales the 2 channels of 2x2.
        { "se_conv",
            { conv2d(1, 2, 2, 2, 3, 1, 1).fused(ReLU), conv2d(2, 2, 2, 2, 2, 0, 1).fused(HardSigmoid), mul(8, 2, 0, 1, 2), flatten(8), linear(8, 3) },
            edgeist::LossKind::SoftmaxCrossEntropy, TargetMode::OneHot, both },
        // The per-channel scale is held, the scaled tensor comes from the layer in front; a residual Add around the block.
        { "se_residual",
            { conv2d(1, 2, 2, 2, 3, 1, 1).fused(ReLU6), conv2d(2, 2, 2, 2, 2, 0, 1).fused(HardSigmoid), conv2d(2, 2, 2, 2, 3, 1, 1).after({ 0 }),
                mul(8, 2, 2, 1, 2), add(8, 0, 3, 2), flatten(8), linear(8, 3) },
            edgeist::LossKind::MeanSquaredError, TargetMode::Regression, both },
        // A tensor multiplied with itself: directly behind its producer, and as a held tensor.
        { "square", { linear(4, 8).fused(Tanh), mul(8, 8, 0, 0), linear(8, 8).fused(ReLU), mul(8, 8, 1, 1), add(8, 2, 3), linear(8, 3) },
            edgeist::LossKind::MeanSquaredError, TargetMode::Regression, both },
    };
    return all;
}

auto network(const char* name) -> const Network&
{
    for (const auto& net : golden_networks()) {
        if (std::strcmp(name, net.name) == 0) {
            return net;
        }
    }
    fail("network exists", __FILE__, __LINE__, name);
    return golden_networks().front();
}

// A convolutional block with everything that keeps state per layer: a Dropout layer inside
// the block, a fused activation on the Add, a MaxPool behind it. No golden case; used where
// a graph is compared with itself (partitions, memory).
const std::vector<LayerSpec> kPooledBlock { conv2d(1, 2, 4, 4, 3, 1, 1), conv2d(2, 4, 4, 4, 1, 0, 1).fused(ActivationKind::ReLU6), dropout(64, 0.25F),
    conv2d(4, 2, 4, 4, 3, 1, 1), add(32, 0, 3, 2).fused(ActivationKind::ReLU), maxpool2d(2, 4, 4, 2, 2), flatten(8), linear(8, 3), softmax(3) };

// The golden networks and a few more graphs for the tests that compare a model with itself.
auto all_networks() -> std::vector<Network>
{
    auto nets = golden_networks();
    nets.push_back({ "pooled_block", kPooledBlock, edgeist::LossKind::CrossEntropy, TargetMode::OneHot, {} });
    // An Add that reads the tensor in front of it twice, also as the first layer of a partition.
    nets.push_back({ "add_twice", { linear(4, 8).fused(ActivationKind::ReLU), add(8, 0, 0), linear(8, 3) }, edgeist::LossKind::MeanSquaredError,
        TargetMode::Regression, {} });
    // Standalone activation, normalisation and pooling layers inside and around a block, and
    // a branch on the skip path (as in a block that changes the tensor size).
    nets.push_back({ "mixed_block",
        { conv2d(1, 2, 4, 4, 3, 1, 1), relu(32), batchnorm2d(2, 16), conv2d(2, 2, 4, 4, 3, 1, 1), tanh_layer(32), conv2d(2, 4, 4, 4, 1, 0, 2),
            conv2d(2, 4, 4, 4, 1, 0, 2).after({ 2 }), add(16, 5, 6, 4), hard_swish(16), adaptive_avgpool2d(4, 2, 2, 1, 1), flatten(4), linear(4, 3) },
        edgeist::LossKind::SoftmaxCrossEntropy, TargetMode::OneHot, {} });
    return nets;
}

auto type_name(DataEncodingId encoding) -> std::string
{
    return std::string(edgeist::numeric_data_type_name(edgeist::data_encoding_to_numeric_type(encoding)));
}

const std::array<DataEncodingId, 3> kEncodings { DataEncodingId::Float32, DataEncodingId::Float16, DataEncodingId::Int8 };

auto inference_config(DataEncodingId encoding) -> edgeist::TrainingConfig
{
    TrainSetup setup;
    setup.encoding = encoding;
    auto config = make_training_config(setup);
    config.mode = edgeist::RuntimeMode::InferenceOnly;
    return config;
}

auto info_of(const BuiltModel& built) -> edgeist::ModelInfo
{
    edgeist::ModelInfo info;
    EXPECT_OK(edgeist::validate_model(model_span(built), trainable_span(built), &info));
    return info;
}

auto info_of(const std::vector<LayerSpec>& spec) -> edgeist::ModelInfo
{
    return info_of(build_model(spec));
}

auto valid_cuts(const edgeist::ModelInfo& info) -> std::vector<std::uint32_t>
{
    std::size_t count = 0;
    EXPECT_CODE(edgeist::valid_partition_cuts(info, Span<std::uint32_t>(), count), count == 0U ? ErrorCode::Ok : ErrorCode::BufferTooSmall);
    std::vector<std::uint32_t> cuts(count, 0U);
    EXPECT_OK(edgeist::valid_partition_cuts(info, Span<std::uint32_t>(cuts.data(), cuts.size()), count));
    EXPECT_EQ(count, cuts.size());
    return cuts;
}

// Every way to run the model on two partitions, and the finest partitioning there is.
auto valid_splits(const std::vector<LayerSpec>& spec) -> std::vector<std::vector<std::uint32_t>>
{
    const auto cuts = valid_cuts(info_of(spec));
    std::vector<std::vector<std::uint32_t>> splits;
    std::vector<std::uint32_t> finest { 0U };
    for (const auto cut : cuts) {
        splits.push_back({ 0U, cut });
        finest.push_back(cut);
    }
    if (cuts.size() > 1U) {
        splits.push_back(finest);
    }
    return splits;
}

auto split_name(const std::vector<std::uint32_t>& starts) -> std::string
{
    std::string name = "partitions starting at";
    for (const auto start : starts) {
        name += " " + std::to_string(start);
    }
    return name;
}

using Partitions = std::vector<std::unique_ptr<LocalPartition>>;

auto make_local_partitions(const BuiltModel& built, const edgeist::TrainingConfig& config, const std::vector<std::uint32_t>& starts) -> Partitions
{
    Partitions nodes;
    for (const auto& partition : make_partitions(starts)) {
        nodes.push_back(std::make_unique<LocalPartition>(built, config, partition));
    }
    return nodes;
}

auto chain_inference(Partitions& nodes, const std::vector<float>& input) -> std::vector<float>
{
    std::vector<float> activation = input;
    for (auto& node : nodes) {
        std::vector<float> next(node->runtime.partition_output_elements(), 0.0F);
        EXPECT_OK(node->runtime.forward_partition(ConstSpan<float>(activation), Span<float>(next)));
        activation = std::move(next);
    }
    return activation;
}

auto run_inference(const BuiltModel& built, const edgeist::TrainingConfig& config, const std::vector<std::size_t>& samples,
    const std::vector<std::uint32_t>& starts = { 0 }) -> std::vector<float>
{
    auto nodes = make_local_partitions(built, config, starts);
    std::vector<float> all;
    for (const auto sample : samples) {
        const auto input = exact_inputs(built.input_elements, sample);
        std::vector<float> output(built.output_elements, 0.0F);
        if (nodes.size() == 1U) {
            EXPECT_OK(nodes[0]->runtime.inference(ConstSpan<float>(input), Span<float>(output)));
        } else {
            output = chain_inference(nodes, input);
        }
        all.insert(all.end(), output.begin(), output.end());
    }
    return all;
}

auto run_inference(const std::vector<LayerSpec>& spec, DataEncodingId encoding, const std::vector<std::size_t>& samples,
    const std::vector<std::uint32_t>& starts = { 0 }) -> std::vector<float>
{
    return run_inference(build_model(spec, encoding), inference_config(encoding), samples, starts);
}

auto init_status(const BuiltModel& built, const edgeist::TrainingConfig& config, edgeist::PartitionConfig partition = {}) -> edgeist::Status
{
    std::vector<std::byte> scratch(1U << 18U);
    edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
    auto trainable = built.trainable;
    edgeist::SramStorage storage { edgeist::ByteSpan(trainable.data(), trainable.size()) };
    edgeist::ModelRuntime runtime;
    return runtime.init(edgeist::ModelView { model_span(built), trainable_span(built) }, storage, arena, config, partition);
}

void expect_status(edgeist::Status status, ErrorCode code, const std::string& message_part, const std::string& name)
{
    if (status.code != code || status.message.find(message_part) == std::string_view::npos) {
        fail("status has the expected code and message", __FILE__, __LINE__, name + ": " + status_text(status) + ", expected " + std::string(edgeist::to_string(code)) + " with \"" + message_part + "\"");
    }
}

// --- Tensor lifetimes and partition cuts -----------------------------------------------------------

struct Planned {
    edgeist::GraphPlan plan;
    std::vector<edgeist::TensorPlan> tensors;
    edgeist::Status status;
};

auto plan_of(const edgeist::ModelInfo& info, edgeist::PartitionConfig partition, bool training) -> Planned
{
    Planned planned;
    edgeist::PartitionRange range;
    planned.status = edgeist::resolve_partition(info, partition, range);
    if (!planned.status.ok()) {
        return planned;
    }
    planned.tensors.assign(info.layers.size() + 1U, edgeist::TensorPlan {});
    planned.status = edgeist::plan_graph(info, range, training, Span<edgeist::TensorPlan>(planned.tensors.data(), planned.tensors.size()), planned.plan);
    // The sums do not depend on whether the tensors are recorded.
    edgeist::GraphPlan sums;
    EXPECT_CODE(edgeist::plan_graph(info, range, training, Span<edgeist::TensorPlan>(), sums), planned.status.code);
    EXPECT_EQ(sums.hold_elements, planned.plan.hold_elements);
    EXPECT_EQ(sums.saved_elements, planned.plan.saved_elements);
    EXPECT_EQ(sums.hold_slot_count, planned.plan.hold_slot_count);
    return planned;
}

auto plan_of(const std::vector<LayerSpec>& spec, bool training = true, edgeist::PartitionConfig partition = {}) -> Planned
{
    return plan_of(info_of(spec), partition, training);
}

constexpr std::size_t kNone = edgeist::kNoTensorIndex;

void test_tensor_lifetimes_of_a_chain()
{
    // Nothing is held; training saves the input of every layer, i.e. every tensor but the output.
    const std::vector<LayerSpec> chain { linear(6, 8), relu(8), linear(8, 6).fused(ActivationKind::Tanh), linear(6, 4), softmax(4) };
    for (const bool training : { false, true }) {
        const auto planned = plan_of(chain, training);
        EXPECT_OK(planned.status);
        EXPECT_EQ(planned.plan.hold_slot_count, 0U);
        EXPECT_EQ(planned.plan.hold_elements, 0U);
        EXPECT_EQ(planned.plan.saved_elements, training ? 6U + 8U + 8U + 6U + 4U : 0U);
        const std::array<std::size_t, 6> elements { 6, 8, 8, 6, 4, 4 };
        for (std::size_t t = 0; t < planned.tensors.size(); ++t) {
            EXPECT_EQ(planned.tensors[t].elements, elements[t]);
            EXPECT_EQ(planned.tensors[t].hold_slot, kNone);
            EXPECT_EQ(planned.tensors[t].last_reader, t < 5U ? t : kNone); // layer t reads tensor t
            EXPECT_TRUE(planned.tensors[t].saved == (training && t < 5U));
        }
    }
    // A layer range: its input is tensor `first`, and its output is not saved either.
    const auto part = plan_of(chain, true, edgeist::PartitionConfig { 1, 3 });
    EXPECT_OK(part.status);
    EXPECT_EQ(part.plan.saved_elements, 8U + 8U);
    EXPECT_TRUE(part.tensors[1].saved && part.tensors[2].saved && !part.tensors[3].saved);
    EXPECT_EQ(part.tensors[3].last_reader, kNone);
    EXPECT_EQ(part.tensors[0].elements, 0U); // outside the range: untouched
    EXPECT_EQ(part.tensors[4].elements, 0U);
}

void test_tensor_lifetimes_of_residual_blocks()
{
    // One block. Tensor 1 (the output of layer 0) is read by layer 1 and by the Add, layer 3.
    {
        const auto planned = plan_of(network("res_linear").spec);
        EXPECT_OK(planned.status);
        EXPECT_EQ(planned.plan.hold_slot_count, 1U);
        EXPECT_EQ(planned.plan.hold_elements, 8U);
        const auto& t = planned.tensors;
        EXPECT_EQ(t[1].hold_slot, 0U);
        EXPECT_EQ(t[1].last_reader, 3U);
        for (const std::size_t other : { 0U, 2U, 3U, 4U, 5U }) {
            EXPECT_EQ(t[other].hold_slot, kNone);
        }
        EXPECT_EQ(t[3].last_reader, 3U);
        // Saved: the inputs of the Linear layers (tensors 0, 1, 2, 4). Tensor 3 is only an
        // input of the Add and comes from a layer without fused activation: not saved.
        EXPECT_TRUE(t[0].saved && t[1].saved && t[2].saved && !t[3].saved && t[4].saved && !t[5].saved);
        EXPECT_EQ(planned.plan.saved_elements, 4U + 8U + 8U + 8U);
        EXPECT_EQ(plan_of(network("res_linear").spec, false).plan.saved_elements, 0U);
        EXPECT_EQ(plan_of(network("res_linear").spec, false).plan.hold_elements, 8U);
    }
    // The output of a layer with a fused activation is saved even when only an Add reads it:
    // the derivative of the activation is computed from it. Here that is tensor 3.
    {
        const auto planned = plan_of({ linear(4, 8), linear(8, 8), linear(8, 8).fused(ActivationKind::Tanh), add(8, 0, 2), linear(8, 3) });
        EXPECT_TRUE(planned.tensors[3].saved);
        EXPECT_EQ(planned.plan.saved_elements, 4U + 8U + 8U + 8U + 8U);
        // And so is the output of an Add with a fused activation, whoever reads it.
        const auto fused_add = plan_of({ linear(4, 8), linear(8, 8), add(8, 0, 1).fused(ActivationKind::ReLU), add(8, 2, 2), linear(8, 3) });
        EXPECT_TRUE(fused_add.tensors[3].saved); // read by the second Add only
        EXPECT_TRUE(!fused_add.tensors[2].saved); // output of a plain Linear layer, read by the first Add only
        EXPECT_EQ(fused_add.tensors[3].hold_slot, kNone); // one reader, directly behind: not held
        // The last layer of the range keeps its output elsewhere (the float copy for the loss).
        const auto last = plan_of(network("add_output").spec);
        EXPECT_TRUE(!last.tensors[3].saved);
    }
    // Blocks in a row: the Add of a block reads the held tensor of that block while it writes
    // the tensor that the next block holds, so two slots alternate. A third block uses the
    // first slot again.
    {
        const std::vector<LayerSpec> three { linear(4, 8), linear(8, 8), linear(8, 8), add(8, 0, 2), linear(8, 8), linear(8, 8), add(8, 3, 5), linear(8, 8),
            linear(8, 8), add(8, 6, 8), linear(8, 3) };
        const auto planned = plan_of(three);
        EXPECT_OK(planned.status);
        EXPECT_EQ(planned.plan.hold_slot_count, 2U);
        EXPECT_EQ(planned.plan.hold_elements, 16U);
        const auto& t = planned.tensors;
        EXPECT_TRUE(t[1].hold_slot != kNone && t[4].hold_slot != kNone && t[7].hold_slot != kNone);
        EXPECT_TRUE(t[1].hold_slot != t[4].hold_slot);
        EXPECT_TRUE(t[4].hold_slot != t[7].hold_slot);
        EXPECT_EQ(t[1].hold_slot, t[7].hold_slot);
        EXPECT_EQ(t[1].last_reader, 3U);
        EXPECT_EQ(t[4].last_reader, 6U);
        EXPECT_EQ(t[7].last_reader, 9U);
    }
    // Blocks with a layer in between share one slot, sized by the larger tensor, in either order.
    for (const bool large_first : { false, true }) {
        const std::uint32_t a = large_first ? 12U : 8U;
        const std::uint32_t b = large_first ? 8U : 12U;
        const std::vector<LayerSpec> apart { linear(4, a), linear(a, a), linear(a, a), add(a, 0, 2), linear(a, b), linear(b, b), linear(b, b), add(b, 4, 6),
            linear(b, 3) };
        const auto planned = plan_of(apart);
        EXPECT_OK(planned.status);
        EXPECT_EQ(planned.plan.hold_slot_count, 1U);
        EXPECT_EQ(planned.plan.hold_elements, 12U);
        EXPECT_EQ(planned.tensors[1].hold_slot, 0U);
        EXPECT_EQ(planned.tensors[5].hold_slot, 0U);
        EXPECT_EQ(planned.plan.hold_slot_offset(0), 0U);
    }
    // A skip inside a skip, twice: an 8-element tensor around a 4-element one (layers 6 to
    // 11), and in front of it a 4-element tensor around an 8-element one (layers 0 to 5).
    // Each pair needs two slots at once, and the front pair uses the slots of the back pair
    // by size: 8 + 4 elements in total, not 8 + 8.
    {
        const std::vector<LayerSpec> nested { linear(4, 4), linear(4, 8), linear(8, 8), add(8, 1, 2), linear(8, 4), add(4, 0, 4), linear(4, 8), linear(8, 4),
            linear(4, 4), add(4, 7, 8), linear(4, 8), add(8, 6, 10), linear(8, 3) };
        const auto planned = plan_of(nested);
        EXPECT_OK(planned.status);
        EXPECT_EQ(planned.plan.hold_slot_count, 2U);
        EXPECT_EQ(planned.plan.hold_elements, 12U);
        const auto& t = planned.tensors;
        EXPECT_TRUE(t[1].hold_slot != kNone && t[2].hold_slot != kNone && t[7].hold_slot != kNone && t[8].hold_slot != kNone);
        EXPECT_TRUE(t[1].hold_slot != t[2].hold_slot);
        EXPECT_TRUE(t[7].hold_slot != t[8].hold_slot);
        EXPECT_EQ(t[1].hold_slot, t[8].hold_slot); // the 4-element tensors
        EXPECT_EQ(t[2].hold_slot, t[7].hold_slot); // the 8-element tensors
        EXPECT_EQ(planned.plan.hold_slot_elements[t[1].hold_slot], 4U);
        EXPECT_EQ(planned.plan.hold_slot_elements[t[2].hold_slot], 8U);
        EXPECT_EQ(t[1].last_reader, 5U);
        EXPECT_EQ(t[2].last_reader, 3U);
        EXPECT_EQ(t[7].last_reader, 11U);
        EXPECT_EQ(t[8].last_reader, 9U);
        // The slots lie one behind the other.
        EXPECT_EQ(planned.plan.hold_slot_offset(0), 0U);
        EXPECT_EQ(planned.plan.hold_slot_offset(1), planned.plan.hold_slot_elements[0]);
    }
    // Three readers: one slot, kept until the last of them.
    {
        const auto planned = plan_of(network("three_readers").spec);
        EXPECT_EQ(planned.plan.hold_slot_count, 1U);
        EXPECT_EQ(planned.tensors[1].last_reader, 4U);
        EXPECT_EQ(planned.tensors[1].hold_slot, 0U);
    }
    // Two branches: tensor 1 is read by layers 1 and 2, tensor 2 by the Add (layer 3) only.
    // Both are held while layer 2 runs.
    {
        const auto planned = plan_of(network("branches").spec);
        EXPECT_EQ(planned.plan.hold_slot_count, 2U);
        EXPECT_EQ(planned.plan.hold_elements, 8U + 6U);
        EXPECT_EQ(planned.tensors[1].last_reader, 2U);
        EXPECT_EQ(planned.tensors[2].last_reader, 3U);
        EXPECT_EQ(planned.tensors[3].hold_slot, kNone);
    }
    // In a partition that starts at the block, the held tensor is the input of the partition.
    {
        const auto planned = plan_of(network("res_linear").spec, true, edgeist::PartitionConfig { 1, 4 });
        EXPECT_OK(planned.status);
        EXPECT_EQ(planned.tensors[1].hold_slot, 0U);
        EXPECT_EQ(planned.tensors[1].last_reader, 3U);
        EXPECT_TRUE(planned.tensors[1].saved && planned.tensors[2].saved && !planned.tensors[3].saved && !planned.tensors[4].saved);
        // The partition behind the block holds nothing.
        EXPECT_EQ(plan_of(network("res_linear").spec, true, edgeist::PartitionConfig { 4, 5 }).plan.hold_elements, 0U);
        EXPECT_EQ(plan_of(network("res_linear").spec, true, edgeist::PartitionConfig { 0, 1 }).plan.hold_elements, 0U);
    }
}

// `skips` tensors that are all held while one layer runs: a chain of skips + 1 layers,
// then one Add per skip that reads the previous result and one layer of the chain.
auto overlapping_skips(std::uint32_t skips) -> std::vector<LayerSpec>
{
    std::vector<LayerSpec> spec;
    for (std::uint32_t i = 0; i <= skips; ++i) {
        spec.push_back(linear(4, 4));
    }
    for (std::uint32_t k = 0; k < skips; ++k) {
        spec.push_back(add(4, static_cast<std::uint16_t>(skips + k), static_cast<std::uint16_t>(k)));
    }
    return spec;
}

void test_graph_plan_limits_and_arguments()
{
    // kMaxHoldSlots tensors at once are planned and executed; one more is turned down by
    // everything that plans the model.
    const auto most = static_cast<std::uint32_t>(edgeist::kMaxHoldSlots);
    const auto at_limit = plan_of(overlapping_skips(most));
    EXPECT_OK(at_limit.status);
    EXPECT_EQ(at_limit.plan.hold_slot_count, edgeist::kMaxHoldSlots);
    EXPECT_EQ(at_limit.plan.hold_elements, edgeist::kMaxHoldSlots * 4U);
    const auto built = build_model(overlapping_skips(most));
    LocalPartition node(built, inference_config(DataEncodingId::Float32), edgeist::PartitionConfig {});
    EXPECT_EQ(node.runtime.memory_report().activation_hold_bytes, edgeist::kMaxHoldSlots * 4U * sizeof(float));
    std::vector<float> output(4, 0.0F);
    EXPECT_OK(node.runtime.inference(ConstSpan<float>(exact_inputs(4, 0)), Span<float>(output)));

    const auto too_many = build_model(overlapping_skips(most + 1U));
    const auto info = info_of(too_many);
    EXPECT_OK(edgeist::require_supported_graph(info)); // the graph as such is fine
    edgeist::PartitionRange range;
    range.first = 0;
    range.last = info.layers.size();
    edgeist::GraphPlan plan;
    expect_status(edgeist::plan_graph(info, range, false, Span<edgeist::TensorPlan>(), plan), ErrorCode::UnsupportedLayer, "more tensors at the same time",
        "plan_graph");
    expect_status(edgeist::resolve_partition(info, edgeist::PartitionConfig {}, range), ErrorCode::UnsupportedLayer, "more tensors at the same time",
        "resolve_partition");
    const auto whole = make_partitions({ 0U });
    expect_status(edgeist::distributed::validate_partition_table(info, ConstSpan<edgeist::PartitionConfig>(whole.data(), whole.size())),
        ErrorCode::UnsupportedLayer, "more tensors at the same time", "partition table");
    edgeist::MemoryReport report;
    expect_status(edgeist::MemoryPlanner::estimate(info, inference_config(DataEncodingId::Float32), report), ErrorCode::UnsupportedLayer,
        "more tensors at the same time", "estimate");
    expect_status(init_status(too_many, inference_config(DataEncodingId::Float32)), ErrorCode::UnsupportedLayer, "more tensors at the same time", "init");
    // A partition that owns none of the skips is planned.
    EXPECT_OK(edgeist::resolve_partition(info, edgeist::PartitionConfig { 0, 1 }, range));
    EXPECT_OK(edgeist::MemoryPlanner::estimate(info, inference_config(DataEncodingId::Float32), edgeist::PartitionConfig { 0, 1 }, report));
    EXPECT_EQ(report.activation_hold_bytes, 0U);

    // Arguments.
    const auto small = info_of(network("res_linear").spec);
    EXPECT_OK(edgeist::resolve_partition(small, edgeist::PartitionConfig {}, range));
    std::vector<edgeist::TensorPlan> tensors(small.layers.size(), edgeist::TensorPlan {}); // one entry short
    EXPECT_CODE(edgeist::plan_graph(small, range, true, Span<edgeist::TensorPlan>(tensors.data(), tensors.size()), plan), ErrorCode::BufferTooSmall);
    edgeist::PartitionRange empty;
    EXPECT_CODE(edgeist::plan_graph(small, empty, true, Span<edgeist::TensorPlan>(), plan), ErrorCode::InvalidArgument);
    edgeist::PartitionRange beyond = range;
    beyond.last = small.layers.size() + 1U;
    EXPECT_CODE(edgeist::plan_graph(small, beyond, true, Span<edgeist::TensorPlan>(), plan), ErrorCode::InvalidArgument);
    // A range that resolve_partition would not have accepted (it cuts the skip) is not planned.
    edgeist::PartitionRange inside = range;
    inside.first = 2;
    EXPECT_CODE(edgeist::plan_graph(small, inside, true, Span<edgeist::TensorPlan>(), plan), ErrorCode::InvalidArgument);
}

void test_valid_partition_cuts()
{
    // A chain can be cut anywhere.
    const auto chain = info_of({ linear(6, 8), relu(8), linear(8, 6), relu(6), linear(6, 4), softmax(4) });
    EXPECT_TRUE((valid_cuts(chain) == std::vector<std::uint32_t> { 1, 2, 3, 4, 5 }));
    EXPECT_TRUE(valid_cuts(info_of({ linear(4, 3) })).empty());

    struct Expected {
        const char* name;
        std::vector<std::uint32_t> cuts;
    };
    // A cut is valid where no layer behind it reads anything older than the output of the
    // layer before it: in front of a block (its input is that output), not inside it.
    const std::vector<Expected> expected {
        { "res_linear", { 1, 4 } },
        { "res_conv", { 1, 5, 6 } },
        { "res_double", { 1, 4, 7, 8 } },
        { "add_relu", { 1, 4 } },
        { "three_readers", { 1, 5 } },
        { "branches", { 1, 4 } },
        { "read_twice", { 1, 4 } },
        { "add_output", { 1 } },
    };
    for (const auto& e : expected) {
        const auto info = info_of(network(e.name).spec);
        const auto cuts = valid_cuts(info);
        if (cuts != e.cuts) {
            fail("valid cuts are the expected ones", __FILE__, __LINE__, e.name);
        }
        const auto layer_count = info.layers.size();
        for (std::size_t boundary = 0; boundary <= layer_count + 2U; ++boundary) {
            const bool inner = std::find(cuts.begin(), cuts.end(), static_cast<std::uint32_t>(boundary)) != cuts.end();
            const bool valid = inner || boundary == 0U || boundary == layer_count; // the ends of the model
            EXPECT_TRUE(edgeist::is_valid_partition_cut(info, boundary) == valid);
        }
        // Too small a span: the count is reported, nothing is written.
        std::array<std::uint32_t, 1> one { 99U };
        std::size_t count = 0;
        if (cuts.size() > 1U) {
            EXPECT_CODE(edgeist::valid_partition_cuts(info, Span<std::uint32_t>(one), count), ErrorCode::BufferTooSmall);
            EXPECT_EQ(count, cuts.size());
            EXPECT_EQ(one[0], 99U);
        }
        // A larger span is fine; only `count` entries are written.
        std::array<std::uint32_t, 16> many {};
        many.fill(77U);
        EXPECT_OK(edgeist::valid_partition_cuts(info, Span<std::uint32_t>(many), count));
        EXPECT_EQ(count, cuts.size());
        EXPECT_EQ(many[count], 77U);
    }
    EXPECT_TRUE((valid_cuts(info_of(kPooledBlock)) == std::vector<std::uint32_t> { 1, 5, 6, 7, 8 }));
    // A model without layers has no cuts and no valid boundary but 0.
    edgeist::ModelInfo empty;
    std::size_t count = 5;
    EXPECT_OK(edgeist::valid_partition_cuts(empty, Span<std::uint32_t>(), count));
    EXPECT_EQ(count, 0U);
    EXPECT_TRUE(edgeist::is_valid_partition_cut(empty, 0) && !edgeist::is_valid_partition_cut(empty, 1));
}

void test_cuts_through_a_skip_are_rejected()
{
    for (const auto& net : golden_networks()) {
        const auto built = build_model(net.spec);
        const auto info = info_of(built);
        const auto layer_count = static_cast<std::uint32_t>(info.layers.size());
        const auto config = inference_config(DataEncodingId::Float32);
        for (std::uint32_t boundary = 1; boundary < layer_count; ++boundary) {
            const std::string name = std::string(net.name) + " cut at " + std::to_string(boundary);
            const edgeist::PartitionConfig front { 0, boundary };
            const edgeist::PartitionConfig back { boundary, edgeist::kPartitionEnd };
            edgeist::PartitionRange range;
            edgeist::MemoryReport report;
            if (edgeist::is_valid_partition_cut(info, boundary)) {
                EXPECT_OK(edgeist::resolve_partition(info, front, range));
                EXPECT_EQ(range.output_elements, edgeist::tensor_elements_or_zero(info.layers[boundary - 1U].output));
                EXPECT_OK(edgeist::resolve_partition(info, back, range));
                EXPECT_EQ(range.input_elements, edgeist::tensor_elements_or_zero(info.layers[boundary - 1U].output));
                EXPECT_OK(edgeist::MemoryPlanner::estimate(info, config, front, report));
                EXPECT_OK(edgeist::MemoryPlanner::estimate(info, config, back, report));
                EXPECT_OK(init_status(built, config, front));
                EXPECT_OK(init_status(built, config, back));
                continue;
            }
            // The partition in front of the cut ends inside the skip, the one behind it starts inside.
            expect_status(edgeist::resolve_partition(info, front, range), ErrorCode::InvalidArgument, "ends inside a skip connection", name);
            expect_status(edgeist::resolve_partition(info, back, range), ErrorCode::InvalidArgument, "starts inside a skip connection", name);
            expect_status(edgeist::MemoryPlanner::estimate(info, config, front, report), ErrorCode::InvalidArgument, "skip connection", name + " estimate");
            expect_status(edgeist::MemoryPlanner::estimate(info, config, back, report), ErrorCode::InvalidArgument, "skip connection", name + " estimate");
            expect_status(init_status(built, config, front), ErrorCode::InvalidArgument, "skip connection", name + " init");
            expect_status(init_status(built, config, back), ErrorCode::InvalidArgument, "skip connection", name + " init");
            // The distributed nodes resolve their table with the same function.
            const auto table = make_partitions({ 0U, boundary });
            const ConstSpan<edgeist::PartitionConfig> partitions(table.data(), table.size());
            expect_status(edgeist::distributed::validate_partition_table(info, partitions), ErrorCode::InvalidArgument, "skip connection", name + " table");
            std::size_t bytes = 0;
            expect_status(edgeist::distributed::Node::arena_bytes(info, partitions, 0, bytes), ErrorCode::InvalidArgument, "skip connection",
                name + " node arena");
        }
        // An empty range stays the error it was, wherever it lies.
        edgeist::PartitionRange range;
        expect_status(edgeist::resolve_partition(info, edgeist::PartitionConfig { 2, 2 }, range), ErrorCode::InvalidArgument, "non-empty layer range", net.name);
    }
    // A partition in the middle: both of its ends are checked.
    const auto info = info_of(network("res_double").spec);
    edgeist::PartitionRange range;
    EXPECT_OK(edgeist::resolve_partition(info, edgeist::PartitionConfig { 1, 4 }, range)); // the first block
    EXPECT_OK(edgeist::resolve_partition(info, edgeist::PartitionConfig { 4, 7 }, range)); // the second block
    EXPECT_OK(edgeist::resolve_partition(info, edgeist::PartitionConfig { 1, 7 }, range));
    expect_status(edgeist::resolve_partition(info, edgeist::PartitionConfig { 1, 5 }, range), ErrorCode::InvalidArgument, "ends inside", "1..5");
    expect_status(edgeist::resolve_partition(info, edgeist::PartitionConfig { 2, 4 }, range), ErrorCode::InvalidArgument, "starts inside", "2..4");
    expect_status(edgeist::resolve_partition(info, edgeist::PartitionConfig { 2, 6 }, range), ErrorCode::InvalidArgument, "starts inside", "2..6");
}

// --- Graphs that are not executed --------------------------------------------------------------------

void test_unsupported_and_invalid_graphs_are_rejected()
{
    const auto config = inference_config(DataEncodingId::Float32);
    // The output of a layer that nobody reads: valid as a format, not executed. (Layer 2 of
    // the first model, layers 1 and 2 of the second, which is written in layout 2.)
    BuildOptions layout2;
    layout2.layout = edgeist::kFormatLayout2;
    const std::array<BuiltModel, 3> unread { build_model({ linear(4, 6), relu(6), linear(6, 6), relu(6).after({ 1 }), linear(6, 3) }),
        build_model({ linear(4, 6), relu(6), linear(6, 6), relu(6).after({ 0 }), linear(6, 3) }, layout2),
        build_model({ linear(4, 6), linear(6, 6), add(6, 0, 0), linear(6, 3) }) };
    for (const auto& built : unread) {
        const auto info = info_of(built);
        expect_status(edgeist::require_supported_graph(info), ErrorCode::UnsupportedLayer, "not read by any later layer", "require_supported_graph");
        edgeist::PartitionRange range;
        expect_status(edgeist::resolve_partition(info, edgeist::PartitionConfig {}, range), ErrorCode::UnsupportedLayer, "not read by any later layer",
            "resolve_partition");
        expect_status(edgeist::resolve_partition(info, edgeist::PartitionConfig { 0, 1 }, range), ErrorCode::UnsupportedLayer, "not read by any later layer",
            "resolve_partition of a range");
        edgeist::MemoryReport report;
        expect_status(edgeist::MemoryPlanner::estimate(info, config, report), ErrorCode::UnsupportedLayer, "not read by any later layer", "estimate");
        expect_status(init_status(built, config), ErrorCode::UnsupportedLayer, "not read by any later layer", "init");
        expect_status(init_status(built, config, edgeist::PartitionConfig { 0, 1 }), ErrorCode::UnsupportedLayer, "not read by any later layer",
            "init of a partition");
        const auto table = make_partitions({ 0U, 1U });
        expect_status(edgeist::distributed::validate_partition_table(info, ConstSpan<edgeist::PartitionConfig>(table.data(), table.size())),
            ErrorCode::UnsupportedLayer, "not read by any later layer", "partition table");
    }
    // Every executable network passes, of course, and so does the model with the most skips.
    for (const auto& net : golden_networks()) {
        EXPECT_OK(edgeist::require_supported_graph(info_of(net.spec)));
    }
    EXPECT_OK(edgeist::require_supported_graph(info_of(kPooledBlock)));

    // Mul layers are executed: of the same size and with one value per channel.
    EXPECT_OK(init_status(build_model({ linear(4, 6), relu(6), linear(6, 6), mul(6, 6, 0, 2), linear(6, 3) }), config));
    EXPECT_OK(init_status(build_model({ linear(4, 6), relu(6), linear(6, 2), mul(6, 2, 1, 2, 2), linear(6, 3) }), config));

    // What the reader of the format rejects never reaches the runtime.
    expect_status(init_status(build_model({ linear(4, 8), relu(8), linear(8, 8), add(8, 0, 3), linear(8, 3) }), config), ErrorCode::InvalidModel,
        "current or future layer", "add reads itself");
    expect_status(init_status(build_model({ linear(4, 8), relu(8), linear(8, 8), add(8, 0, 4), linear(8, 3) }), config), ErrorCode::InvalidModel,
        "current or future layer", "add reads a later layer");
    expect_status(init_status(build_model({ add(4, 0, 0), linear(4, 3) }), config), ErrorCode::InvalidModel, "cannot be a binary layer",
        "add as the first layer");
    expect_status(init_status(build_model({ linear(4, 8), relu(8), linear(8, 8), add(8, 0, 2).after({ 2 }), linear(8, 3) }), config), ErrorCode::InvalidModel,
        "exactly two predecessors", "add with one predecessor");
    expect_status(init_status(build_model({ linear(4, 8), relu(8), linear(8, 8), add(8, 0, 2).after({ 0, 1, 2 }), linear(8, 3) }), config),
        ErrorCode::InvalidModel, "exactly two predecessors", "add with three predecessors");
    expect_status(init_status(build_model({ linear(4, 8), relu(8), linear(8, 6), add(8, 0, 2), linear(8, 3) }), config), ErrorCode::ShapeMismatch,
        "output of its predecessor", "add of tensors with different sizes");
    expect_status(init_status(build_model({ linear(4, 8), relu(8), linear(8, 8), relu(8).after({ 1, 2 }), linear(8, 3) }), config), ErrorCode::InvalidModel,
        "at most one predecessor", "unary layer with two predecessors");

    // A ModelInfo that does not come from the reader is checked as well.
    auto info = info_of(network("res_linear").spec);
    EXPECT_OK(edgeist::require_supported_graph(info));
    auto broken = info;
    broken.layers[3].predecessors[1] = 3; // the Add reads itself
    EXPECT_CODE(edgeist::require_supported_graph(broken), ErrorCode::InvalidModel);
    broken = info;
    broken.layers[2].predecessors[0] = edgeist::kPredecessorModelInput; // a second reader of the model input
    EXPECT_CODE(edgeist::require_supported_graph(broken), ErrorCode::InvalidModel);
    broken = info;
    broken.layers[0].predecessors[0] = 0; // layer 0 reads a layer
    EXPECT_CODE(edgeist::require_supported_graph(broken), ErrorCode::InvalidModel);
    edgeist::PartitionRange range;
    EXPECT_CODE(edgeist::resolve_partition(broken, edgeist::PartitionConfig {}, range), ErrorCode::InvalidModel);
}

// --- Inference -------------------------------------------------------------------------------------

void test_graph_inference_python_golden()
{
    const auto golden = run_python_case("graph_inference");
    for (const auto& net : golden_networks()) {
        const std::string name = net.name;
        const auto fp32 = run_inference(net.spec, DataEncodingId::Float32, { 0, 1, 2 });
        expect_vector_near(fp32, require_key(golden, name + "_fp32"), 1.0e-6, name + " fp32");
        for (const auto encoding : net.golden_types) {
            const std::string key = name + "_" + type_name(encoding);
            std::vector<std::size_t> samples;
            for (const double sample : require_key(golden, key + "_samples")) {
                samples.push_back(static_cast<std::size_t>(sample));
            }
            EXPECT_EQ(samples.size(), 3U);
            // Exact: the golden model only uses samples without a value on a rounding tie.
            const auto typed = run_inference(net.spec, encoding, samples);
            expect_vector_near(typed, require_key(golden, key), 1.0e-6, key);
            // The lower precision is in effect.
            const auto reference = run_inference(net.spec, DataEncodingId::Float32, samples);
            bool differs = false;
            for (std::size_t i = 0; i < typed.size() && i < reference.size(); ++i) {
                differs = differs || typed[i] != reference[i];
            }
            EXPECT_TRUE(differs);
        }
    }
}

void test_graph_inference_with_trace()
{
    const auto golden = run_python_case("graph_inference");
    for (const auto& net : golden_networks()) {
        const auto built = build_model(net.spec);
        const auto info = info_of(built);
        LocalPartition node(built, inference_config(DataEncodingId::Float32), edgeist::PartitionConfig {});
        const auto input = exact_inputs(built.input_elements, 0);
        std::vector<float> output(built.output_elements, 0.0F);
        std::vector<float> values(512, 0.0F);
        std::vector<std::uint32_t> offsets(net.spec.size() + 1U, 0U);
        edgeist::ActivationTraceBuffer trace { Span<float>(values), Span<std::uint32_t>(offsets), 0U, 0U };
        EXPECT_OK(node.runtime.inference_with_trace(ConstSpan<float>(input), Span<float>(output), trace));
        EXPECT_EQ(trace.layer_count, net.spec.size());
        // One entry per layer in layer order, whichever buffer or hold slot its output lives in.
        std::uint32_t expected_offset = 0;
        for (std::size_t i = 0; i < info.layers.size(); ++i) {
            EXPECT_EQ(offsets[i], expected_offset);
            expected_offset += static_cast<std::uint32_t>(edgeist::tensor_elements_or_zero(info.layers[i].output));
        }
        EXPECT_EQ(offsets[info.layers.size()], expected_offset);
        EXPECT_EQ(trace.used_values, expected_offset);
        values.resize(trace.used_values);
        expect_vector_near(values, require_key(golden, std::string(net.name) + "_trace"), 1.0e-6, std::string(net.name) + " trace");
        // The traced run computes what the plain run computes.
        std::vector<float> plain(built.output_elements, 0.0F);
        EXPECT_OK(node.runtime.inference(ConstSpan<float>(input), Span<float>(plain)));
        expect_same_bits(output, plain, std::string(net.name) + " traced output");
        expect_same_bits(std::vector<float>(values.end() - static_cast<std::ptrdiff_t>(built.output_elements), values.end()), plain,
            std::string(net.name) + " last trace entry");
        // A second call gives the same values: nothing of the first one is left in a hold slot.
        std::vector<float> again(512, 0.0F);
        edgeist::ActivationTraceBuffer second { Span<float>(again), Span<std::uint32_t>(offsets), 0U, 0U };
        EXPECT_OK(node.runtime.inference_with_trace(ConstSpan<float>(exact_inputs(built.input_elements, 5)), Span<float>(output), second));
        EXPECT_OK(node.runtime.inference_with_trace(ConstSpan<float>(input), Span<float>(output), second));
        again.resize(second.used_values);
        expect_same_bits(again, values, std::string(net.name) + " trace of a repeated call");
        // Too small a trace buffer is an error, not an overflow.
        std::vector<float> few(3, 0.0F);
        edgeist::ActivationTraceBuffer small { Span<float>(few), Span<std::uint32_t>(offsets), 0U, 0U };
        EXPECT_CODE(node.runtime.inference_with_trace(ConstSpan<float>(input), Span<float>(output), small), ErrorCode::BufferTooSmall);
    }
}

void test_graph_inference_in_partitions()
{
    auto nets = all_networks();
    std::size_t splits_run = 0;
    for (const auto& net : nets) {
        for (const auto encoding : kEncodings) {
            const auto built = build_model(net.spec, encoding);
            const auto config = inference_config(encoding);
            const std::vector<std::size_t> samples { 0, 1, 2, 3 };
            const auto single = run_inference(built, config, samples);
            for (const auto& starts : valid_splits(net.spec)) {
                // The same kernels on the same values: every cut gives the bits of the single runtime.
                expect_same_bits(run_inference(built, config, samples, starts), single, std::string(net.name) + " " + type_name(encoding) + ", " + split_name(starts));
                ++splits_run;
            }
        }
    }
    EXPECT_TRUE(splits_run >= 3U * 20U);
}

void test_lower_precision_stays_close_to_fp32()
{
    // No golden numbers for the convolutional block in fp16 (see TYPED_NETWORKS in the golden
    // model): the fp16 and int8 results must lie within the resolution of the type around fp32.
    for (const auto* spec : { &network("res_conv").spec, &network("res_double").spec, &kPooledBlock }) {
        const std::vector<std::size_t> samples { 0, 1, 2, 3, 4, 5 };
        const auto fp32 = run_inference(*spec, DataEncodingId::Float32, samples);
        const auto fp16 = run_inference(*spec, DataEncodingId::Float16, samples);
        const auto int8 = run_inference(*spec, DataEncodingId::Int8, samples);
        expect_vectors_close(fp16, fp32, 2.0e-3, "fp16 close to fp32");
        expect_vectors_close(int8, fp32, 0.15, "int8 close to fp32");
        bool fp16_differs = false;
        bool int8_differs = false;
        for (std::size_t i = 0; i < fp32.size(); ++i) {
            fp16_differs = fp16_differs || fp16[i] != fp32[i];
            int8_differs = int8_differs || int8[i] != fp32[i];
        }
        EXPECT_TRUE(fp16_differs && int8_differs);
    }
}

void test_a_runtime_can_be_initialised_again()
{
    // One ModelRuntime and one arena, for a graph, a chain, another graph and the first one
    // again: nothing of the plan of the model before is left over.
    const std::array<BuiltModel, 3> models { build_model(network("res_double").spec), build_model({ linear(4, 8), relu(8), linear(8, 3) }),
        build_model(network("branches").spec) };
    std::vector<edgeist::TrainingConfig> configs { inference_config(DataEncodingId::Float32) };
#if EDGEIST_ENABLE_TRAINING
    TrainSetup training;
    training.loss = edgeist::LossKind::MeanSquaredError;
    training.optimizer = edgeist::OptimizerKind::Adam;
    configs.push_back(make_training_config(training));
#endif
    std::vector<std::byte> scratch(1U << 16U);
    edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
    edgeist::ModelRuntime runtime;
    for (const auto& config : configs) {
        for (const std::size_t index : { 0U, 1U, 2U, 0U, 2U, 1U }) {
            const auto& built = models[index];
            auto trainable = built.trainable;
            edgeist::SramStorage storage { edgeist::ByteSpan(trainable.data(), trainable.size()) };
            EXPECT_OK(runtime.init(edgeist::ModelView { model_span(built), trainable_span(built) }, storage, arena, config));
            LocalPartition fresh(built, config, edgeist::PartitionConfig {});
            EXPECT_EQ(arena.used(), fresh.arena.used());
            EXPECT_TRUE(runtime.memory_report().to_json() == fresh.runtime.memory_report().to_json());
            const auto input = exact_inputs(built.input_elements, index);
            std::vector<float> output(built.output_elements, 0.0F);
            std::vector<float> expected(built.output_elements, 0.0F);
#if EDGEIST_ENABLE_TRAINING
            if (config.mode != edgeist::RuntimeMode::InferenceOnly) {
                const auto target = exact_targets(built.output_elements, index, TargetMode::Regression);
                float loss = 0.0F;
                float expected_loss = 0.0F;
                EXPECT_OK(runtime.begin_micro_batch());
                EXPECT_OK(fresh.runtime.begin_micro_batch());
                EXPECT_OK(runtime.train_sample(ConstSpan<float>(input), ConstSpan<float>(target), &loss));
                EXPECT_OK(fresh.runtime.train_sample(ConstSpan<float>(input), ConstSpan<float>(target), &expected_loss));
                EXPECT_OK(runtime.apply_updates(1));
                EXPECT_OK(fresh.runtime.apply_updates(1));
                EXPECT_EQ(bits_of(loss), bits_of(expected_loss));
                EXPECT_TRUE(trainable == fresh.trainable);
            }
#endif
            EXPECT_OK(runtime.inference(ConstSpan<float>(input), Span<float>(output)));
            EXPECT_OK(fresh.runtime.inference(ConstSpan<float>(input), Span<float>(expected)));
            expect_same_bits(output, expected, "re-initialised runtime, model " + std::to_string(index));
        }
    }
}

// --- A graph and the chain that computes the same ------------------------------------------------------

auto scaled(std::vector<float> values, float factor) -> std::vector<float>
{
    for (auto& value : values) {
        value *= factor;
    }
    return values;
}

void test_graph_inference_equals_the_equivalent_chain()
{
    const std::vector<std::size_t> samples { 0, 1, 2, 3, 4, 5, 6, 7 };

    // Add(x, x) is 2x: the chain whose first layer has doubled weights and bias computes the
    // same. Doubling commutes with rounding to fp16; in int8 it does not, so int8 is left to
    // the next pair.
    const std::vector<LayerSpec> twice { linear(4, 8).fused(ActivationKind::ReLU), add(8, 0, 0), linear(8, 3) };
    const std::vector<LayerSpec> doubled { linear(4, 8).fused(ActivationKind::ReLU).with_weights(scaled(exact_params(32, 1), 2.0F)).with_bias(scaled(exact_params(8, 2), 2.0F)),
        linear(8, 3) };
    for (const auto encoding : { DataEncodingId::Float32, DataEncodingId::Float16 }) {
        expect_same_bits(run_inference(twice, encoding, samples), run_inference(doubled, encoding, samples), "Add(x, x) vs doubled layer, " + type_name(encoding));
    }

    // x + f(x) with f = 0 is x: the block with a branch of zero weights against the chain
    // without the block, in every execution type.
    const std::vector<float> zeros_w(64, 0.0F);
    const std::vector<float> zeros_b(8, 0.0F);
    const std::vector<LayerSpec> zero_branch { linear(4, 8).fused(ActivationKind::ReLU), linear(8, 8).with_weights(zeros_w).with_bias(zeros_b), add(8, 0, 1),
        linear(8, 3) };
    const std::vector<LayerSpec> without { linear(4, 8).fused(ActivationKind::ReLU), linear(8, 3).with_weights(exact_params(24, 5)).with_bias(exact_params(3, 6)) };
    for (const auto encoding : kEncodings) {
        expect_same_bits(run_inference(zero_branch, encoding, samples), run_inference(without, encoding, samples),
            "zero branch vs no branch, " + type_name(encoding));
    }
    // The same with the operands of the Add exchanged, and with the skip on a later layer.
    auto exchanged = zero_branch;
    exchanged[2] = add(8, 1, 0);
    expect_same_bits(run_inference(exchanged, DataEncodingId::Float32, samples), run_inference(without, DataEncodingId::Float32, samples), "Add(f(x), x)");

    // An identity branch is the tensor itself: Add(x, Flatten(x)) is Add(x, x), bit for bit.
    const std::vector<LayerSpec> identity_branch { linear(4, 8).fused(ActivationKind::ReLU), flatten(8), add(8, 0, 1), linear(8, 3) };
    for (const auto encoding : kEncodings) {
        expect_same_bits(run_inference(identity_branch, encoding, samples), run_inference(twice, encoding, samples),
            "identity branch vs Add(x, x), " + type_name(encoding));
    }

    // A fused activation of the Add is, in fp32, a standalone activation layer behind it.
    struct Kind {
        ActivationKind kind;
        LayerSpec (*standalone)(std::uint32_t);
    };
    const std::array<Kind, 6> kinds { { { ActivationKind::ReLU, relu }, { ActivationKind::ReLU6, relu6 }, { ActivationKind::Sigmoid, sigmoid },
        { ActivationKind::Tanh, tanh_layer }, { ActivationKind::HardSigmoid, hard_sigmoid }, { ActivationKind::HardSwish, hard_swish } } };
    for (const auto& k : kinds) {
        const std::vector<LayerSpec> fused { linear(4, 8), linear(8, 8).fused(ActivationKind::Tanh), linear(8, 8), add(8, 0, 2).fused(k.kind), linear(8, 3) };
        const std::vector<LayerSpec> standalone { linear(4, 8), linear(8, 8).fused(ActivationKind::Tanh), linear(8, 8), add(8, 0, 2), k.standalone(8),
            linear(8, 3) };
        for (const float input_scale : { 1.0F, 16.0F }) { // 16: into the saturated regions
            const auto run = [input_scale](const std::vector<LayerSpec>& spec) {
                const auto built = build_model(spec);
                LocalPartition node(built, inference_config(DataEncodingId::Float32), edgeist::PartitionConfig {});
                std::vector<float> all;
                for (std::size_t sample = 0; sample < 6; ++sample) {
                    std::vector<float> output(built.output_elements, 0.0F);
                    EXPECT_OK(node.runtime.inference(ConstSpan<float>(scaled(exact_inputs(built.input_elements, sample), input_scale)), Span<float>(output)));
                    all.insert(all.end(), output.begin(), output.end());
                }
                return all;
            };
            expect_same_bits(run(fused), run(standalone), "fused activation of an Add vs standalone layer");
        }
    }
}

// --- Memory ------------------------------------------------------------------------------------------

// What MemoryPlanner::estimate reported and ModelRuntime::init allocated before the runtime
// executed graphs, written down once more: two activation buffers of the largest tensor of
// the range, the saved input of every layer, and so on, in the order of the allocations.
//
// One thing has changed since, on purpose: the memory for the backward pass follows the pass
// (training_plan.hpp). FullTraining plans it through all layers of the range, so its plans
// are what they were. LastLayerTraining and FrozenLayerTraining plan it from the first
// trained layer on (or through the whole range when a layer in front of the range is
// trained): inputs are saved, gradient buffers sized and pooling indices and dropout masks
// kept per layer for these layers only; the layers in front of them share one block for the
// indices and one for the masks.
struct OldPlan {
    std::size_t activation { 0 };
    std::size_t persistent { 0 };
    std::size_t gradient { 0 };
    std::size_t optimizer { 0 };
    std::size_t temporary { 0 };
    std::size_t total { 0 };
    std::size_t arena { 0 }; // bytes init took from the arena, including its padding
};

auto plan_the_old_way(const edgeist::ModelInfo& info, const edgeist::TrainingConfig& config, edgeist::PartitionConfig partition) -> OldPlan
{
    const std::size_t first = partition.first_layer;
    const std::size_t last = partition.last_layer == edgeist::kPartitionEnd ? info.layers.size() : partition.last_layer;
    const bool training = config.mode != edgeist::RuntimeMode::InferenceOnly;
    // The first layer of the model that the mode trains, and with it the first layer of the
    // range that the backward pass is planned for.
    std::size_t last_with_parameters = info.layers.size();
    for (std::size_t i = 0; i < info.layers.size(); ++i) {
        last_with_parameters = info.layers[i].has_trainable_params() ? i : last_with_parameters;
    }
    const auto is_trained = [&](std::size_t i) {
        return info.layers[i].has_trainable_params()
            && (config.mode == edgeist::RuntimeMode::FullTraining
                || (config.mode == edgeist::RuntimeMode::FrozenLayerTraining && i >= config.frozen_prefix_layers)
                || (config.mode == edgeist::RuntimeMode::LastLayerTraining && i == last_with_parameters));
    };
    std::size_t first_trained = info.layers.size();
    for (std::size_t i = info.layers.size(); training && i-- > 0;) {
        first_trained = is_trained(i) ? i : first_trained;
    }
    std::size_t pass_first = last;
    if (training) {
        pass_first = (config.mode == edgeist::RuntimeMode::FullTraining || first_trained <= first) ? first : std::min(first_trained, last);
    }

    std::size_t largest = 0;
    std::size_t largest_gradient = 0;
    std::size_t saved = 0;
    std::size_t parameters = 0;
    std::size_t argmax = 0;
    std::size_t shared_argmax = 0;
    std::size_t largest_argmax = 0;
    std::size_t masks = 0;
    std::size_t shared_masks = 0;
    for (std::size_t i = first; i < last; ++i) {
        const auto& layer = info.layers[i];
        const auto in = edgeist::tensor_elements_or_zero(layer.input);
        const auto out = edgeist::tensor_elements_or_zero(layer.output);
        largest = std::max({ largest, in, out });
        if (layer.id == edgeist::LayerId::MaxPool2d) {
            largest_argmax = std::max(largest_argmax, out);
        }
        if (!training) {
            continue;
        }
        if (is_trained(i)) {
            parameters += layer.training_parameter_elements();
        }
        if (i + 1U == info.layers.size()) {
            largest_gradient = std::max(largest_gradient, out); // the model output and the loss gradient
        }
        const bool pool = layer.id == edgeist::LayerId::MaxPool2d;
        const bool drop = layer.id == edgeist::LayerId::Dropout;
        if (i >= pass_first) {
            saved += in;
            largest_gradient = std::max({ largest_gradient, in, out });
            argmax += pool ? out : 0U;
            masks += drop ? in : 0U;
        } else {
            shared_argmax = std::max(shared_argmax, pool ? out : 0U);
            shared_masks = std::max(shared_masks, drop ? in : 0U);
        }
    }
    argmax += shared_argmax;
    masks += shared_masks;
    const std::size_t states = config.optimizer == edgeist::OptimizerKind::Adam ? 2U : (config.optimizer == edgeist::OptimizerKind::Momentum ? 1U : 0U);
    const auto inference_bytes = edgeist::numeric_data_type_bytes(config.inference_data_type);
    const auto training_bytes = edgeist::numeric_data_type_bytes(config.training_data_type);
    const auto activation_bytes = training ? std::max(inference_bytes, training_bytes) : inference_bytes;

    OldPlan plan;
    plan.activation = 2U * largest * activation_bytes;
    const auto take = [&plan](std::size_t bytes, std::size_t alignment) { plan.arena = edgeist::align_up(plan.arena, alignment) + bytes; };
    const auto bytes_alignment = alignof(std::max_align_t);
    take(largest * activation_bytes, bytes_alignment);
    take(largest * activation_bytes, bytes_alignment);
    if (training) {
        plan.persistent = saved * training_bytes + masks;
        plan.gradient = parameters * sizeof(float);
        plan.optimizer = states * parameters * sizeof(float);
        plan.temporary = argmax * sizeof(std::uint32_t) + 2U * largest_gradient * sizeof(float);
        take(largest_gradient * sizeof(float), alignof(float));
        take(largest_gradient * sizeof(float), alignof(float));
        take(saved * training_bytes, bytes_alignment);
        for (std::size_t n = 0; n < 1U + states; ++n) {
            take(parameters * sizeof(float), alignof(float));
        }
        take(argmax * sizeof(std::uint32_t), alignof(std::uint32_t));
        take(masks, 1U);
    } else if (largest_argmax > 0U) {
        take(largest_argmax * sizeof(std::uint32_t), alignof(std::uint32_t)); // not part of the report, then as now
    }
    plan.total = plan.activation + plan.persistent + plan.gradient + plan.optimizer + plan.temporary;
    return plan;
}

struct MemoryCase {
    edgeist::TrainingConfig config;
    std::string name;
};

// Inference, and with training compiled in every training mode and optimizer.
auto memory_cases(DataEncodingId encoding, edgeist::LossKind loss) -> std::vector<MemoryCase>
{
    std::vector<MemoryCase> cases { { inference_config(encoding), type_name(encoding) + " inference" } };
#if EDGEIST_ENABLE_TRAINING
    struct Mode {
        const char* name;
        edgeist::RuntimeMode mode;
    };
    for (const auto& mode : { Mode { "full", edgeist::RuntimeMode::FullTraining }, Mode { "last layer", edgeist::RuntimeMode::LastLayerTraining },
             Mode { "frozen prefix", edgeist::RuntimeMode::FrozenLayerTraining } }) {
        for (const auto optimizer : { edgeist::OptimizerKind::Sgd, edgeist::OptimizerKind::Momentum, edgeist::OptimizerKind::Adam }) {
            TrainSetup setup;
            setup.encoding = encoding;
            setup.mode = mode.mode;
            setup.frozen_prefix_layers = 2;
            setup.optimizer = optimizer;
            setup.loss = loss;
            cases.push_back({ make_training_config(setup), type_name(encoding) + " " + mode.name + ", optimizer " + std::to_string(static_cast<int>(optimizer)) });
        }
    }
#else
    (void)loss;
#endif
    return cases;
}

// The whole model, and both sides of every valid cut.
auto valid_partitions(const edgeist::ModelInfo& info) -> std::vector<edgeist::PartitionConfig>
{
    std::vector<edgeist::PartitionConfig> partitions { edgeist::PartitionConfig {} };
    for (const auto cut : valid_cuts(info)) {
        partitions.push_back({ 0U, cut });
        partitions.push_back({ cut, edgeist::kPartitionEnd });
    }
    return partitions;
}

void test_memory_plan_of_chains_is_unchanged()
{
    struct Chain {
        const char* name;
        std::vector<LayerSpec> spec;
        edgeist::LossKind loss;
    };
    const std::vector<Chain> chains {
        { "mlp", { linear(6, 8), relu(8), linear(8, 6), relu(6), linear(6, 4), softmax(4) }, edgeist::LossKind::CrossEntropy },
        { "conv", { conv2d(1, 2, 6, 6, 3, 0, 1), relu(32), maxpool2d(2, 4, 4, 2, 2), flatten(8), linear(8, 3), softmax(3) }, edgeist::LossKind::CrossEntropy },
        { "dropout", { linear(6, 8), relu(8), dropout(8, 0.25F), linear(8, 6), relu(6), dropout(6, 0.5F), linear(6, 4), softmax(4) },
            edgeist::LossKind::CrossEntropy },
        { "fused conv",
            { conv2d(1, 2, 6, 6, 3, 0, 1).fused(ActivationKind::ReLU6), conv2d(2, 2, 4, 4, 3, 1, 1).fused(ActivationKind::Tanh), maxpool2d(2, 4, 4, 2, 2),
                flatten(8), linear(8, 3), softmax(3) },
            edgeist::LossKind::CrossEntropy },
        { "batch norm", { linear(5, 7), batchnorm1d(7), relu(7), linear(7, 3).fused(ActivationKind::Sigmoid) }, edgeist::LossKind::MeanSquaredError },
    };
    std::size_t compared = 0;
    for (const auto& chain : chains) {
        for (const auto encoding : kEncodings) {
            const auto built = build_model(chain.spec, encoding);
            const auto info = info_of(built);
            // Every boundary of a chain is a valid cut.
            EXPECT_EQ(valid_cuts(info).size(), chain.spec.size() - 1U);
            for (const auto& c : memory_cases(encoding, chain.loss)) {
                for (const auto partition : valid_partitions(info)) {
                    const std::string name = std::string(chain.name) + ", " + c.name + ", layers " + std::to_string(partition.first_layer) + " to "
                        + (partition.last_layer == edgeist::kPartitionEnd ? std::string("end") : std::to_string(partition.last_layer));
                    const auto old = plan_the_old_way(info, c.config, partition);
                    LocalPartition node(built, c.config, partition);
                    const auto& report = node.runtime.memory_report();
                    const bool same = report.activation_scratch_bytes == old.activation && report.persistent_sram_bytes == old.persistent
                        && report.gradient_bytes == old.gradient && report.optimizer_state_bytes == old.optimizer && report.temporary_bytes == old.temporary
                        && report.total_peak_sram_bytes == old.total && report.activation_hold_bytes == 0U && report.gradient_hold_bytes == 0U
                        && node.arena.used() == old.arena && node.arena.peak() == old.arena;
                    if (!same) {
                        fail("the memory plan of a chain is what it was", __FILE__, __LINE__, name + ": " + report.to_json() + " arena " + std::to_string(node.arena.used()));
                    }
                    edgeist::MemoryReport estimate;
                    EXPECT_OK(edgeist::MemoryPlanner::estimate(info, c.config, partition, estimate));
                    EXPECT_TRUE(estimate.to_json() == report.to_json());
                    ++compared;
                }
            }
        }
    }
    EXPECT_TRUE(compared >= 5U * 3U * 9U);

    // The same once more as plain numbers, taken from a build of the runtime before it
    // executed graphs on x86-64 (fp32 unless said otherwise; "arena" is ScratchArena::used()).
    // The arena pads every byte buffer to alignof(std::max_align_t), 16 on x86-64; where that is
    // 8 (32-bit Arm: the Raspberry Pi Zero W, the Cortex-M boards) the chains with fp16 and int8
    // buffers pad less: "arena8" (0: the same as "arena").
    struct Pinned {
        std::size_t chain;
        DataEncodingId encoding;
        edgeist::RuntimeMode mode;
        edgeist::OptimizerKind optimizer;
        edgeist::PartitionConfig partition;
        std::size_t arena, activation, persistent, gradient, optimizer_state, temporary, total;
        std::size_t arena8 { 0 };
    };
    using edgeist::OptimizerKind;
    using edgeist::RuntimeMode;
    const std::vector<Pinned> pinned {
        { 0, DataEncodingId::Float32, RuntimeMode::InferenceOnly, OptimizerKind::Sgd, {}, 64, 64, 0, 0, 0, 0, 64 },
        { 1, DataEncodingId::Float32, RuntimeMode::InferenceOnly, OptimizerKind::Sgd, {}, 320, 288, 0, 0, 0, 0, 288 },
        { 1, DataEncodingId::Float32, RuntimeMode::InferenceOnly, OptimizerKind::Sgd, { 2, 6 }, 288, 256, 0, 0, 0, 0, 256 },
#if EDGEIST_ENABLE_TRAINING
        { 0, DataEncodingId::Float32, RuntimeMode::FullTraining, OptimizerKind::Sgd, {}, 832, 64, 152, 552, 0, 64, 832 },
        { 0, DataEncodingId::Float32, RuntimeMode::FullTraining, OptimizerKind::Adam, {}, 1936, 64, 152, 552, 1104, 64, 1936 },
        { 0, DataEncodingId::Float32, RuntimeMode::FullTraining, OptimizerKind::Sgd, { 2, 6 }, 552, 64, 96, 328, 0, 64, 552 },
        // The two partial modes follow the backward pass since the pass ends at the first trained
        // layer. Last layer: the inputs of layers 4 and 5 are saved (40 bytes, before 152 for all six)
        // and the gradient buffers hold 6 values each (48 bytes, before 64); 504 before. Frozen prefix
        // of 2: the inputs of layers 2 to 5 (96 bytes, before 152); 936 before.
        { 0, DataEncodingId::Float32, RuntimeMode::LastLayerTraining, OptimizerKind::Momentum, {}, 376, 64, 40, 112, 112, 48, 376 },
        { 0, DataEncodingId::Float32, RuntimeMode::FrozenLayerTraining, OptimizerKind::Momentum, {}, 880, 64, 96, 328, 328, 64, 880 },
        { 1, DataEncodingId::Float32, RuntimeMode::FullTraining, OptimizerKind::Adam, {}, 1648, 288, 476, 188, 376, 320, 1648 },
        { 1, DataEncodingId::Float32, RuntimeMode::FullTraining, OptimizerKind::Adam, { 2, 6 }, 1072, 256, 204, 108, 216, 288, 1072 },
        { 1, DataEncodingId::Float16, RuntimeMode::FullTraining, OptimizerKind::Adam, {}, 1284, 144, 238, 188, 376, 320, 1266, 1268 },
        { 1, DataEncodingId::Int8, RuntimeMode::FullTraining, OptimizerKind::Adam, {}, 1100, 72, 119, 188, 376, 320, 1075, 1084 },
        { 2, DataEncodingId::Float32, RuntimeMode::FullTraining, OptimizerKind::Sgd, {}, 902, 64, 222, 552, 0, 64, 902 },
        { 2, DataEncodingId::Float32, RuntimeMode::FullTraining, OptimizerKind::Adam, { 2, 8 }, 1278, 64, 166, 328, 656, 64, 1278 },
#endif
    };
    for (const auto& p : pinned) {
        TrainSetup setup;
        setup.spec = chains[p.chain].spec;
        setup.encoding = p.encoding;
        setup.mode = p.mode;
        setup.frozen_prefix_layers = 2;
        setup.optimizer = p.optimizer;
        setup.loss = chains[p.chain].loss;
        LocalPartition node(build_model(setup), make_training_config(setup), p.partition);
        const auto& report = node.runtime.memory_report();
        if (alignof(std::max_align_t) == 16U) {
            EXPECT_EQ(node.arena.used(), p.arena);
        } else if (alignof(std::max_align_t) == 8U) {
            EXPECT_EQ(node.arena.used(), p.arena8 != 0U ? p.arena8 : p.arena);
        }
        EXPECT_EQ(report.activation_scratch_bytes, p.activation);
        EXPECT_EQ(report.persistent_sram_bytes, p.persistent);
        EXPECT_EQ(report.gradient_bytes, p.gradient);
        EXPECT_EQ(report.optimizer_state_bytes, p.optimizer_state);
        EXPECT_EQ(report.temporary_bytes, p.temporary);
        EXPECT_EQ(report.total_peak_sram_bytes, p.total);
        EXPECT_EQ(report.activation_hold_bytes + report.gradient_hold_bytes, 0U);
    }
}

void test_memory_plan_of_graphs()
{
    auto nets = all_networks();
    nets.push_back({ "three_blocks",
        { linear(4, 8), linear(8, 8), linear(8, 8), add(8, 0, 2), linear(8, 8), linear(8, 8), add(8, 3, 5), linear(8, 8), linear(8, 8), add(8, 6, 8),
            linear(8, 4) },
        edgeist::LossKind::MeanSquaredError, TargetMode::Regression, {} });
    std::size_t exact = 0;
    std::size_t compared = 0;
    for (const auto& net : nets) {
        for (const auto encoding : kEncodings) {
            const auto built = build_model(net.spec, encoding);
            const auto info = info_of(built);
            for (const auto& c : memory_cases(encoding, net.loss)) {
                for (const auto partition : valid_partitions(info)) {
                    const std::string name = std::string(net.name) + ", " + c.name + ", layers from " + std::to_string(partition.first_layer);
                    edgeist::MemoryReport estimate;
                    EXPECT_OK(edgeist::MemoryPlanner::estimate(info, c.config, partition, estimate));
                    LocalPartition node(built, c.config, partition);
                    const auto& report = node.runtime.memory_report();
                    // init reports the estimate ...
                    if (estimate.to_json() != report.to_json()) {
                        fail("the runtime reports the estimate", __FILE__, __LINE__, name);
                    }
                    EXPECT_EQ(report.total_peak_sram_bytes,
                        report.activation_scratch_bytes + report.persistent_sram_bytes + report.gradient_bytes + report.optimizer_state_bytes
                            + report.temporary_bytes + report.activation_hold_bytes + report.gradient_hold_bytes);
                    // ... and takes exactly that from the arena, plus the padding in front of the
                    // allocations (at most seven of them need one). One thing is not in the report,
                    // for chains as for graphs: the index scratch of a MaxPool layer during inference.
                    edgeist::PartitionRange range;
                    EXPECT_OK(edgeist::resolve_partition(info, partition, range));
                    const bool training = c.config.mode != edgeist::RuntimeMode::InferenceOnly;
                    std::size_t unreported = 0;
                    for (std::size_t i = range.first; i < range.last && !training; ++i) {
                        if (info.layers[i].id == edgeist::LayerId::MaxPool2d) {
                            unreported = std::max(unreported, edgeist::tensor_elements_or_zero(info.layers[i].output) * sizeof(std::uint32_t));
                        }
                    }
                    const auto planned = report.total_peak_sram_bytes + unreported;
                    const auto used = node.arena.used();
                    if (used < planned || used - planned > 7U * (alignof(std::max_align_t) - 1U)) {
                        fail("the arena use is the planned total", __FILE__, __LINE__, name + ": used " + std::to_string(used) + ", planned " + std::to_string(planned));
                    }
                    // Hold slots exist exactly where the plan of the range holds tensors, and gradient
                    // slots where the backward pass that the mode needs reads the gradient of one
                    // (training_plan.hpp). A pass through all layers of the range, which FullTraining
                    // always plans, sums a gradient for every held tensor.
                    const auto backward = edgeist::plan_backward(info, range, c.config);
                    edgeist::BackwardBuffers buffers;
                    EXPECT_OK(edgeist::plan_backward_buffers(info, range, c.config, backward, buffers));
                    edgeist::GraphPlan plan;
                    EXPECT_OK(edgeist::plan_graph(info, range, backward, Span<edgeist::TensorPlan>(), plan));
                    edgeist::GraphPlan whole_pass;
                    EXPECT_OK(edgeist::plan_graph(info, range, training, Span<edgeist::TensorPlan>(), whole_pass));
                    const auto element_bytes = edgeist::numeric_data_type_bytes(edgeist::data_encoding_to_numeric_type(encoding));
                    EXPECT_EQ(report.activation_hold_bytes, plan.hold_elements * element_bytes);
                    EXPECT_EQ(report.gradient_hold_bytes, plan.gradient_hold_elements * sizeof(float));
                    EXPECT_EQ(plan.hold_elements, whole_pass.hold_elements);
                    EXPECT_TRUE(plan.gradient_hold_elements <= whole_pass.gradient_hold_elements);
                    EXPECT_EQ(whole_pass.gradient_hold_elements, training ? whole_pass.hold_elements : 0U);
                    if (backward.input_gradient || c.config.mode == edgeist::RuntimeMode::FullTraining) {
                        EXPECT_TRUE(backward.input_gradient);
                        EXPECT_EQ(report.gradient_hold_bytes, whole_pass.hold_elements * sizeof(float));
                        EXPECT_EQ(plan.saved_elements, whole_pass.saved_elements);
                    }
                    // Where the arena needs no padding, the two numbers are equal. The byte blocks are
                    // aligned to max_align_t: the activation buffers come first, the saved tensors
                    // behind the gradient buffers and gradient hold slots. In fp32 nothing is padded
                    // when an activation buffer is a multiple of that alignment and so is what lies
                    // between the activations and the saved tensors: the two gradient buffers and the
                    // gradient hold slots.
                    const bool no_padding = encoding == DataEncodingId::Float32 && (report.activation_scratch_bytes / 2U) % alignof(std::max_align_t) == 0U
                        && (report.activation_hold_bytes + 2U * buffers.gradient_elements * sizeof(float) + report.gradient_hold_bytes)
                                % alignof(std::max_align_t)
                            == 0U;
                    if (no_padding) {
                        EXPECT_EQ(used, planned);
                        ++exact;
                    }
                    ++compared;
                }
            }
        }
    }
    EXPECT_TRUE(compared >= nets.size() * 3U * 3U);
    EXPECT_TRUE(exact >= compared / 6U); // most of the fp32 cases
    std::cout << "    " << compared << " plans compared with the arena, " << exact << " of them without padding\n";

    // The numbers of the residual block of Linear layers, by hand. Tensors: 4 (input), 8, 8,
    // 8, 8 (the Add), 3. Tensor 1 is held for the Add.
    const auto& block = network("res_linear");
    {
        LocalPartition node(build_model(block.spec), inference_config(DataEncodingId::Float32), edgeist::PartitionConfig {});
        const auto& report = node.runtime.memory_report();
        EXPECT_EQ(report.activation_scratch_bytes, 2U * 8U * 4U);
        EXPECT_EQ(report.activation_hold_bytes, 8U * 4U);
        EXPECT_EQ(report.gradient_hold_bytes, 0U);
        EXPECT_EQ(report.total_peak_sram_bytes, 96U);
        EXPECT_EQ(node.arena.used(), 96U);
        const auto json = report.to_json();
        EXPECT_TRUE(json.find("\"activation_hold_bytes\": 32") != std::string::npos);
        EXPECT_TRUE(json.find("\"gradient_hold_bytes\": 0") != std::string::npos);
        EXPECT_TRUE(json.find("\"total_peak_sram_bytes\": 96") != std::string::npos);
    }
    for (const auto encoding : { DataEncodingId::Int8, DataEncodingId::Float16 }) {
        LocalPartition node(build_model(block.spec, encoding), inference_config(encoding), edgeist::PartitionConfig {});
        const auto bytes = edgeist::numeric_data_type_bytes(edgeist::data_encoding_to_numeric_type(encoding));
        EXPECT_EQ(node.runtime.memory_report().activation_hold_bytes, 8U * bytes);
        EXPECT_EQ(node.runtime.memory_report().total_peak_sram_bytes, 3U * 8U * bytes);
    }
#if EDGEIST_ENABLE_TRAINING
    {
        TrainSetup setup;
        setup.spec = block.spec;
        setup.loss = block.loss;
        LocalPartition node(build_model(setup), make_training_config(setup), edgeist::PartitionConfig {});
        const auto& report = node.runtime.memory_report();
        EXPECT_EQ(report.activation_scratch_bytes, 64U);
        EXPECT_EQ(report.activation_hold_bytes, 32U);
        EXPECT_EQ(report.gradient_hold_bytes, 32U);
        EXPECT_EQ(report.temporary_bytes, 2U * 8U * 4U); // the two gradient buffers
        // Saved: tensors 0, 1, 2 and 4. Tensor 3 is read by the Add only; a chain of these
        // layers would save the input of every layer, 36 elements.
        EXPECT_EQ(report.persistent_sram_bytes, (4U + 8U + 8U + 8U) * 4U);
        EXPECT_EQ(report.gradient_bytes, (40U + 72U + 72U + 27U) * 4U);
        EXPECT_EQ(report.total_peak_sram_bytes, 64U + 32U + 32U + 64U + 112U + 844U);
        EXPECT_EQ(node.arena.used(), report.total_peak_sram_bytes);
        EXPECT_TRUE(report.to_json().find("\"gradient_hold_bytes\": 32") != std::string::npos);

        // fp16: activations, hold slots and saved tensors shrink; gradients stay float32.
        setup.encoding = DataEncodingId::Float16;
        LocalPartition half(build_model(setup), make_training_config(setup), edgeist::PartitionConfig {});
        EXPECT_EQ(half.runtime.memory_report().activation_hold_bytes, 16U);
        EXPECT_EQ(half.runtime.memory_report().gradient_hold_bytes, 32U);
        EXPECT_EQ(half.runtime.memory_report().persistent_sram_bytes, 56U);
    }
#endif

    // Two blocks in a row: the example of doc/graph_execution.md. Two tensors are held at once.
    const auto& two_blocks = network("res_double");
    {
        LocalPartition node(build_model(two_blocks.spec), inference_config(DataEncodingId::Float32), edgeist::PartitionConfig {});
        const auto& report = node.runtime.memory_report();
        EXPECT_EQ(report.activation_scratch_bytes, 64U);
        EXPECT_EQ(report.activation_hold_bytes, 64U);
        EXPECT_EQ(report.total_peak_sram_bytes, 128U);
        EXPECT_EQ(node.arena.used(), 128U);
    }
#if EDGEIST_ENABLE_TRAINING
    {
        TrainSetup setup;
        setup.spec = two_blocks.spec;
        LocalPartition node(build_model(setup), make_training_config(setup), edgeist::PartitionConfig {});
        const auto& report = node.runtime.memory_report();
        EXPECT_EQ(report.activation_scratch_bytes, 64U);
        EXPECT_EQ(report.activation_hold_bytes, 64U);
        EXPECT_EQ(report.gradient_hold_bytes, 64U);
        EXPECT_EQ(report.persistent_sram_bytes, 47U * 4U); // tensors 0, 1, 2, 4, 5, 7 and 8
        EXPECT_EQ(report.gradient_bytes, 355U * 4U);
        EXPECT_EQ(report.temporary_bytes, 64U);
        EXPECT_EQ(report.total_peak_sram_bytes, 1864U);
        EXPECT_EQ(node.arena.used(), 1864U);
    }
#endif

    // Hold slots are reused: three blocks in a row need two slots, not three, and the
    // partitions around a cut between two blocks need one each.
    const auto& three = nets.back();
    const auto three_built = build_model(three.spec);
    LocalPartition all(three_built, inference_config(DataEncodingId::Float32), edgeist::PartitionConfig {});
    EXPECT_EQ(all.runtime.memory_report().activation_hold_bytes, 2U * 8U * 4U);
    LocalPartition first_block(three_built, inference_config(DataEncodingId::Float32), edgeist::PartitionConfig { 0, 4 });
    LocalPartition other_blocks(three_built, inference_config(DataEncodingId::Float32), edgeist::PartitionConfig { 4, edgeist::kPartitionEnd });
    LocalPartition last_layer(three_built, inference_config(DataEncodingId::Float32), edgeist::PartitionConfig { 10, edgeist::kPartitionEnd });
    EXPECT_EQ(first_block.runtime.memory_report().activation_hold_bytes, 8U * 4U);
    EXPECT_EQ(other_blocks.runtime.memory_report().activation_hold_bytes, 2U * 8U * 4U);
    EXPECT_EQ(last_layer.runtime.memory_report().activation_hold_bytes, 0U);
    EXPECT_TRUE(first_block.arena.used() < all.arena.used());
    // A slot has the size of the largest tensor it ever holds (12 elements here), and a
    // block in a partition of its own costs what the block needs.
    const std::vector<LayerSpec> apart { linear(4, 8), linear(8, 8), linear(8, 8), add(8, 0, 2), linear(8, 12), linear(12, 12), linear(12, 12), add(12, 4, 6),
        linear(12, 3) };
    const auto apart_built = build_model(apart);
    LocalPartition apart_all(apart_built, inference_config(DataEncodingId::Float32), edgeist::PartitionConfig {});
    LocalPartition apart_front(apart_built, inference_config(DataEncodingId::Float32), edgeist::PartitionConfig { 0, 4 });
    EXPECT_EQ(apart_all.runtime.memory_report().activation_hold_bytes, 12U * 4U);
    EXPECT_EQ(apart_front.runtime.memory_report().activation_hold_bytes, 8U * 4U);
}

#if EDGEIST_ENABLE_TRAINING
// --- Training ----------------------------------------------------------------------------------------

auto setup_for(const Network& net, edgeist::OptimizerKind optimizer) -> TrainSetup
{
    TrainSetup setup;
    setup.spec = net.spec;
    setup.loss = net.loss;
    setup.targets = net.targets;
    setup.optimizer = optimizer;
    setup.learning_rate = optimizer == edgeist::OptimizerKind::Adam ? 0.01F : 0.05F;
    setup.batch = 2;
    setup.samples = 8;
    return setup;
}

auto optimizer_name(edgeist::OptimizerKind optimizer) -> const char*
{
    switch (optimizer) {
    case edgeist::OptimizerKind::Sgd:
        return "sgd";
    case edgeist::OptimizerKind::Momentum:
        return "momentum";
    case edgeist::OptimizerKind::Adam:
        return "adam";
    }
    return "?";
}

// The loop of run_single_device_training() with the layers spread over the partitions that
// start at `starts`. { 0 } is one runtime that owns the whole model and is driven through
// train_sample() and inference(). The state of the dropout generator travels with the
// activations, as between the nodes of a cluster.
auto run_training(const TrainSetup& setup, const std::vector<std::uint32_t>& starts = { 0 }) -> TrainResult
{
    TrainResult result;
    const auto built = build_model(setup);
    const auto config = make_training_config(setup);
    auto nodes = make_local_partitions(built, config, starts);
    const bool whole_model = nodes.size() == 1U;
    std::uint32_t rng_state = config.deterministic_seed;

    for (std::size_t start = 0; start < setup.samples; start += setup.batch) {
        const auto count = std::min<std::size_t>(setup.batch, setup.samples - start);
        for (auto& node : nodes) {
            EXPECT_OK(node->runtime.begin_micro_batch());
        }
        for (std::size_t s = start; s < start + count; ++s) {
            std::vector<float> activation = exact_inputs(built.input_elements, s);
            const auto target = exact_targets(built.output_elements, s, setup.targets);
            float loss = 0.0F;
            if (whole_model) {
                EXPECT_OK(nodes[0]->runtime.train_sample(ConstSpan<float>(activation), ConstSpan<float>(target), &loss));
            } else {
                for (auto& node : nodes) {
                    node->runtime.set_dropout_rng_state(rng_state);
                    std::vector<float> next(node->runtime.partition_output_elements(), 0.0F);
                    EXPECT_OK(node->runtime.forward_partition(ConstSpan<float>(activation), Span<float>(next), edgeist::ForwardMode::Training));
                    rng_state = node->runtime.dropout_rng_state();
                    activation = std::move(next);
                }
                // Gradients travel as far as the training mode needs them (test_support.hpp).
                (void)testsupport::backward_through_partitions(nodes, target, &loss);
            }
            result.losses.push_back(loss);
        }
        for (auto& node : nodes) {
            EXPECT_OK(node->runtime.apply_updates(static_cast<std::uint32_t>(count)));
        }
    }

    const auto info = info_of(built);
    std::vector<std::byte> merged = built.trainable;
    for (auto& node : nodes) {
        copy_partition_parameters(info, node->runtime.partition(), node->trainable, merged);
    }
    result.final_trainable = decode_trainable(merged, setup.encoding);
    const auto probe = exact_inputs(built.input_elements, 0);
    if (whole_model) {
        result.final_output.assign(built.output_elements, 0.0F);
        EXPECT_OK(nodes[0]->runtime.inference(ConstSpan<float>(probe), Span<float>(result.final_output)));
    } else {
        result.final_output = chain_inference(nodes, probe);
    }
    return result;
}

void expect_same_result(const TrainResult& actual, const TrainResult& expected, const std::string& name)
{
    // Identical float operations in identical order: bit-identical results.
    expect_same_bits(actual.losses, expected.losses, name + " losses");
    expect_same_bits(actual.final_trainable, expected.final_trainable, name + " final trainable");
    expect_same_bits(actual.final_output, expected.final_output, name + " final output");
}

// Value comparison: +0 and -0 are the same number (x + 0 turns a -0 into +0).
void expect_same_values(const std::vector<float>& actual, const std::vector<float>& expected, const std::string& name)
{
    expect_vectors_close(actual, expected, 0.0, name);
}

void expect_matches_python(const TrainResult& result, const GoldenMap& golden, double tolerance, const std::string& name)
{
    expect_vector_near(result.losses, require_key(golden, "losses"), tolerance, name + " losses");
    expect_vector_near(result.final_trainable, require_key(golden, "final_trainable"), tolerance, name + " final trainable");
    expect_vector_near(result.final_output, require_key(golden, "final_output"), tolerance, name + " final output");
}

// Whether the parameters of every layer differ from the initial ones, per layer with parameters.
auto changed_layers(const TrainResult& result, const TrainSetup& setup) -> std::vector<bool>
{
    const auto built = build_model(setup);
    const auto info = info_of(built);
    const auto initial = decode_trainable(built.trainable, setup.encoding);
    const auto element_bytes = edgeist::data_encoding_bytes(setup.encoding);
    std::vector<bool> changed(info.layers.size(), false);
    edgeist::PartitionRange all;
    EXPECT_OK(edgeist::resolve_partition(info, edgeist::PartitionConfig {}, all));
    std::size_t cursor = 0;
    edgeist::ParameterBlock block;
    while (edgeist::next_parameter_block(info, all, cursor, block)) {
        for (std::size_t i = block.offset / element_bytes; i < (block.offset + block.bytes) / element_bytes; ++i) {
            if (bits_of(initial[i]) != bits_of(result.final_trainable[i])) {
                changed[block.layer] = true;
            }
        }
    }
    return changed;
}

void test_graph_training_python_golden()
{
    for (const auto& net : golden_networks()) {
        for (const auto optimizer : { edgeist::OptimizerKind::Sgd, edgeist::OptimizerKind::Adam }) {
            const std::string case_name = std::string("graph_") + net.name + "_" + optimizer_name(optimizer);
            const auto setup = setup_for(net, optimizer);
            const auto result = run_training(setup);
            expect_matches_python(result, run_python_case(case_name), 1.0e-5, case_name);
            // The shared harness of the other test files takes the same path.
            expect_same_result(run_single_device_training(setup), result, case_name + " shared harness");
            // Every layer with parameters was trained: the gradient reached all of them.
            const auto changed = changed_layers(result, setup);
            const auto info = info_of(net.spec);
            for (std::size_t i = 0; i < info.layers.size(); ++i) {
                EXPECT_TRUE(changed[i] == info.layers[i].has_trainable_params());
            }
        }
    }
}

struct Mode {
    const char* name;
    edgeist::RuntimeMode mode;
    std::uint32_t frozen_prefix_layers;
    edgeist::OptimizerKind optimizer;
    const char* golden; // suffix of the golden case that applies; empty: none
};

const std::array<Mode, 6> kModes { {
    { "full sgd", edgeist::RuntimeMode::FullTraining, 0, edgeist::OptimizerKind::Sgd, "_sgd" },
    { "full adam", edgeist::RuntimeMode::FullTraining, 0, edgeist::OptimizerKind::Adam, "_adam" },
    { "full momentum", edgeist::RuntimeMode::FullTraining, 0, edgeist::OptimizerKind::Momentum, "" },
    { "last layer", edgeist::RuntimeMode::LastLayerTraining, 0, edgeist::OptimizerKind::Sgd, "" },
    { "frozen prefix 2", edgeist::RuntimeMode::FrozenLayerTraining, 2, edgeist::OptimizerKind::Adam, "" },
    { "frozen prefix 4", edgeist::RuntimeMode::FrozenLayerTraining, 4, edgeist::OptimizerKind::Momentum, "" },
} };

void test_graph_training_in_partitions()
{
    auto nets = all_networks();
    std::size_t splits_run = 0;
    for (const auto& net : nets) {
        const bool has_golden = std::any_of(golden_networks().begin(), golden_networks().end(), [&net](const Network& g) { return g.name == net.name; });
        for (const auto& mode : kModes) {
            auto setup = setup_for(net, mode.optimizer);
            setup.mode = mode.mode;
            setup.frozen_prefix_layers = mode.frozen_prefix_layers;
            const auto single = run_training(setup);
            // Every valid cut, among them the one directly in front of a block: the input of
            // that partition is then the held tensor, and the gradient it hands to the partition
            // before it is the sum over the readers of that tensor.
            for (const auto& starts : valid_splits(net.spec)) {
                const std::string tag = std::string(net.name) + " " + mode.name + ", " + split_name(starts);
                const auto partitioned = run_training(setup, starts);
                expect_same_result(partitioned, single, tag);
                if (has_golden && mode.golden[0] != '\0') {
                    expect_matches_python(partitioned, run_python_case(std::string("graph_") + net.name + mode.golden), 1.0e-5, tag + " vs python");
                }
                ++splits_run;
            }
        }
    }
    EXPECT_TRUE(splits_run >= kModes.size() * 20U);

    // Other micro-batch sizes, among them one that does not divide the number of samples.
    for (const std::uint32_t batch : { 1U, 3U, 8U }) {
        auto setup = setup_for(network("res_double"), edgeist::OptimizerKind::Adam);
        setup.batch = batch;
        const auto single = run_training(setup);
        for (const auto& starts : valid_splits(setup.spec)) {
            expect_same_result(run_training(setup, starts), single, "res_double, batch " + std::to_string(batch) + ", " + split_name(starts));
        }
    }
}

void test_training_modes_train_the_layers_they_name()
{
    for (const auto* name : { "res_double", "res_conv", "three_readers" }) {
        const auto& net = network(name);
        const auto info = info_of(net.spec);
        std::size_t last_parameter_layer = 0;
        for (std::size_t i = 0; i < info.layers.size(); ++i) {
            last_parameter_layer = info.layers[i].has_trainable_params() ? i : last_parameter_layer;
        }
        for (const auto& mode : kModes) {
            auto setup = setup_for(net, mode.optimizer);
            setup.mode = mode.mode;
            setup.frozen_prefix_layers = mode.frozen_prefix_layers;
            const auto changed = changed_layers(run_training(setup), setup);
            for (std::size_t i = 0; i < info.layers.size(); ++i) {
                bool trained = info.layers[i].has_trainable_params();
                if (mode.mode == edgeist::RuntimeMode::LastLayerTraining) {
                    trained = i == last_parameter_layer;
                } else if (mode.mode == edgeist::RuntimeMode::FrozenLayerTraining) {
                    trained = trained && i >= mode.frozen_prefix_layers;
                }
                if (changed[i] != trained) {
                    fail("a training mode trains exactly its layers", __FILE__, __LINE__, std::string(name) + " " + mode.name + " layer " + std::to_string(i));
                }
            }
        }
    }
}

void test_graph_training_in_lower_precision()
{
    for (const auto& net : all_networks()) {
        auto setup = setup_for(net, edgeist::OptimizerKind::Sgd);
        const auto fp32 = run_training(setup);
        setup.encoding = DataEncodingId::Float16;
        const auto single = run_training(setup);
        for (const auto& starts : valid_splits(net.spec)) {
            expect_same_result(run_training(setup, starts), single, std::string(net.name) + " fp16, " + split_name(starts));
        }
        // fp16 is in effect (the result differs from fp32) and stays close to it.
        bool differs = false;
        for (std::size_t i = 0; i < single.final_trainable.size() && i < fp32.final_trainable.size(); ++i) {
            differs = differs || single.final_trainable[i] != fp32.final_trainable[i];
        }
        EXPECT_TRUE(differs);
        expect_vectors_close(single.losses, fp32.losses, 5.0e-3, std::string(net.name) + " fp16 losses close to fp32");
        expect_vectors_close(single.final_trainable, fp32.final_trainable, 5.0e-3, std::string(net.name) + " fp16 parameters close to fp32");

        // int8: activations, parameters and gradients on a grid of 1/64. Too coarse to compare
        // with fp32, but the graph is executed like a chain: every cut gives the same bits.
        setup.encoding = DataEncodingId::Int8;
        const auto int8 = run_training(setup);
        for (const auto& starts : valid_splits(net.spec)) {
            expect_same_result(run_training(setup, starts), int8, std::string(net.name) + " int8, " + split_name(starts));
        }
        for (const float loss : int8.losses) {
            EXPECT_TRUE(std::isfinite(loss));
        }
    }
}

// Loss and gradient at the model input for one sample, through the partition entry points
// of a runtime that owns the whole model.
struct InputGradient {
    float loss { 0.0F };
    std::vector<float> gradient;
    std::vector<float> output;
};

auto input_gradient(const std::vector<LayerSpec>& spec, std::size_t sample, DataEncodingId encoding = DataEncodingId::Float32) -> InputGradient
{
    TrainSetup setup;
    setup.spec = spec;
    setup.loss = edgeist::LossKind::MeanSquaredError;
    setup.targets = TargetMode::Regression;
    setup.encoding = encoding;
    const auto built = build_model(setup);
    LocalPartition node(built, make_training_config(setup), edgeist::PartitionConfig {});
    InputGradient result;
    result.gradient.assign(built.input_elements, 0.0F);
    result.output.assign(built.output_elements, 0.0F);
    const auto input = exact_inputs(built.input_elements, sample);
    const auto target = exact_targets(built.output_elements, sample, setup.targets);
    EXPECT_OK(node.runtime.begin_micro_batch());
    EXPECT_OK(node.runtime.forward_partition(ConstSpan<float>(input), Span<float>(result.output), edgeist::ForwardMode::Training));
    EXPECT_OK(node.runtime.loss_backward_partition(ConstSpan<float>(target), Span<float>(result.gradient), &result.loss));
    return result;
}

void test_graph_training_equals_the_equivalent_chain()
{
    using edgeist::OptimizerKind;
    using edgeist::RuntimeMode;
    const std::vector<LayerSpec> twice { linear(4, 8).fused(ActivationKind::ReLU), add(8, 0, 0), linear(8, 3) };
    const std::vector<LayerSpec> doubled { linear(4, 8).fused(ActivationKind::ReLU).with_weights(scaled(exact_params(32, 1), 2.0F)).with_bias(scaled(exact_params(8, 2), 2.0F)),
        linear(8, 3) };
    const std::vector<float> zeros_w(64, 0.0F);
    const std::vector<float> zeros_b(8, 0.0F);
    const std::vector<LayerSpec> zero_branch { linear(4, 8).fused(ActivationKind::ReLU), linear(8, 8).with_weights(zeros_w).with_bias(zeros_b), add(8, 0, 1),
        linear(8, 3) };
    const std::vector<LayerSpec> without { linear(4, 8).fused(ActivationKind::ReLU), linear(8, 3).with_weights(exact_params(24, 5)).with_bias(exact_params(3, 6)) };
    const std::vector<LayerSpec> identity_branch { linear(4, 8).fused(ActivationKind::ReLU), flatten(8), add(8, 0, 1), linear(8, 3) };

    // The gradient at the model input is the sum over the two readers of the tensor behind
    // layer 0. Add(x, x): g + g, which is what the doubled weights of the chain give. A
    // branch of zero weights adds a zero; an identity branch adds the gradient once more.
    bool nonzero = false;
    for (std::size_t sample = 0; sample < 6; ++sample) {
        const auto graph = input_gradient(twice, sample);
        const auto chain = input_gradient(doubled, sample);
        EXPECT_EQ(bits_of(graph.loss), bits_of(chain.loss));
        expect_same_bits(graph.output, chain.output, "Add(x, x) output");
        expect_same_values(graph.gradient, chain.gradient, "input gradient of Add(x, x) vs doubled layer");
        expect_same_bits(input_gradient(identity_branch, sample).gradient, graph.gradient, "input gradient of an identity branch vs Add(x, x)");
        expect_same_values(input_gradient(zero_branch, sample).gradient, input_gradient(without, sample).gradient, "input gradient with a zero branch");
        for (const float value : graph.gradient) {
            nonzero = nonzero || value != 0.0F;
        }
        // The same in fp16, where the gradients are rounded to fp16 after every layer and
        // after every sum.
        expect_same_values(input_gradient(twice, sample, DataEncodingId::Float16).gradient, input_gradient(doubled, sample, DataEncodingId::Float16).gradient,
            "fp16 input gradient of Add(x, x) vs doubled layer");
        expect_same_bits(input_gradient(identity_branch, sample, DataEncodingId::Float16).gradient,
            input_gradient(twice, sample, DataEncodingId::Float16).gradient, "fp16 input gradient of an identity branch vs Add(x, x)");
    }
    EXPECT_TRUE(nonzero);

    for (const auto optimizer : { OptimizerKind::Sgd, OptimizerKind::Momentum, OptimizerKind::Adam }) {
        TrainSetup setup;
        setup.loss = edgeist::LossKind::MeanSquaredError;
        setup.targets = TargetMode::Regression;
        setup.optimizer = optimizer;
        setup.learning_rate = optimizer == OptimizerKind::Adam ? 0.01F : 0.05F;
        setup.batch = 2;
        setup.samples = 8;
        const std::string tag = optimizer_name(optimizer);

        // Full training: an identity branch is the same model as Add(x, x), layer by layer.
        auto a = setup;
        a.spec = identity_branch;
        auto b = setup;
        b.spec = twice;
        expect_same_result(run_training(a), run_training(b), tag + ": identity branch vs Add(x, x)");

        // Training of the last layer only: the models that compute the same function train it
        // identically. (With full training the first layers differ: 2W is not W.)
        auto last = setup;
        last.mode = RuntimeMode::LastLayerTraining;
        a = last;
        a.spec = twice;
        b = last;
        b.spec = doubled;
        const auto twice_result = run_training(a);
        const auto doubled_result = run_training(b);
        expect_same_bits(twice_result.losses, doubled_result.losses, tag + ": Add(x, x) vs doubled layer, losses");
        expect_same_bits(twice_result.final_output, doubled_result.final_output, tag + ": Add(x, x) vs doubled layer, output");
        // The trainable images differ in the first layer only; the trained last layer is the same.
        const std::size_t first_layer_values = 32U + 8U;
        expect_same_bits(std::vector<float>(twice_result.final_trainable.begin() + first_layer_values, twice_result.final_trainable.end()),
            std::vector<float>(doubled_result.final_trainable.begin() + first_layer_values, doubled_result.final_trainable.end()),
            tag + ": Add(x, x) vs doubled layer, last layer");

        // The block with a zero branch against the chain without it: last layer, and a
        // frozen prefix that covers everything in front of the last layer.
        for (const bool frozen : { false, true }) {
            a = setup;
            a.spec = zero_branch;
            a.mode = frozen ? RuntimeMode::FrozenLayerTraining : RuntimeMode::LastLayerTraining;
            a.frozen_prefix_layers = 3;
            b = a;
            b.spec = without;
            b.frozen_prefix_layers = 1;
            const auto block = run_training(a);
            const auto chain = run_training(b);
            expect_same_bits(block.losses, chain.losses, tag + ": zero branch, losses");
            expect_same_bits(block.final_output, chain.final_output, tag + ": zero branch, output");
            // Layer 0 (40 values) and the last layer (27 values) of both; the block has the 72 zeros in between.
            expect_same_bits(std::vector<float>(block.final_trainable.end() - 27, block.final_trainable.end()),
                std::vector<float>(chain.final_trainable.end() - 27, chain.final_trainable.end()), tag + ": zero branch, last layer");
            const auto changed = changed_layers(block, a);
            EXPECT_TRUE(!changed[0] && !changed[1] && changed[3]);
        }
    }
}

void test_gradient_sum_at_the_input_of_a_partition()
{
    // A partition that starts at a block: its input is read by layer 1 and by the Add, so the
    // gradient it hands back is the sum of two shares. The share that comes through layers 2
    // and 1 can be computed alone, by the chain of these two layers; the other share is the
    // gradient at the output of the Add itself. No golden model and no second graph is
    // involved in this check.
    const auto& block = network("res_linear");
    const std::vector<LayerSpec> chain(block.spec.begin(), block.spec.begin() + 3); // layers 0 to 2, the same parameters
    for (const auto encoding : { DataEncodingId::Float32, DataEncodingId::Float16 }) {
        TrainSetup setup;
        setup.spec = block.spec;
        setup.loss = edgeist::LossKind::MeanSquaredError;
        setup.encoding = encoding;
        const auto config = make_training_config(setup);
        // Gradients are kept in the precision of the training data type: fp32 as they are,
        // fp16 rounded to fp16 whenever one is stored.
        const auto stored = [encoding](float value) {
            return encoding == DataEncodingId::Float16 ? edgeist::float16_bits_to_float32(edgeist::float32_to_float16_bits(value)) : value;
        };
        LocalPartition with_skip(build_model(block.spec, encoding), config, edgeist::PartitionConfig { 1, 4 });
        LocalPartition branch(build_model(chain, encoding), config, edgeist::PartitionConfig { 1, 3 });
        bool rounding_matters = false;
        for (std::size_t sample = 0; sample < 6; ++sample) {
            const auto input = exact_inputs(8, sample);
            std::vector<float> sum(8, 0.0F);
            std::vector<float> branch_output(8, 0.0F);
            EXPECT_OK(with_skip.runtime.begin_micro_batch());
            EXPECT_OK(branch.runtime.begin_micro_batch());
            EXPECT_OK(with_skip.runtime.forward_partition(ConstSpan<float>(input), Span<float>(sum), edgeist::ForwardMode::Training));
            EXPECT_OK(branch.runtime.forward_partition(ConstSpan<float>(input), Span<float>(branch_output), edgeist::ForwardMode::Training));

            // The gradient at the output of the Add: values that fp16 cannot hold exactly.
            std::vector<float> at_output(8, 0.0F);
            std::vector<float> at_output_stored(8, 0.0F);
            for (std::size_t i = 0; i < 8; ++i) {
                at_output[i] = 0.3F * static_cast<float>(static_cast<int>((i * 5U + sample * 3U) % 11U) - 5) + 0.01F;
                at_output_stored[i] = stored(at_output[i]);
            }
            std::vector<float> at_input(8, 0.0F);
            std::vector<float> through_branch(8, 0.0F);
            EXPECT_OK(with_skip.runtime.backward_partition(ConstSpan<float>(at_output), Span<float>(at_input)));
            EXPECT_OK(branch.runtime.backward_partition(ConstSpan<float>(at_output_stored), Span<float>(through_branch)));
            std::vector<float> expected(8, 0.0F);
            bool branch_matters = false;
            for (std::size_t i = 0; i < 8; ++i) {
                expected[i] = stored(at_output_stored[i] + through_branch[i]);
                branch_matters = branch_matters || through_branch[i] != 0.0F;
                rounding_matters = rounding_matters || expected[i] != at_output_stored[i] + through_branch[i];
            }
            EXPECT_TRUE(branch_matters);
            expect_same_bits(at_input, expected, "gradient at the input of a block, " + type_name(encoding) + ", sample " + std::to_string(sample));
        }
        EXPECT_TRUE(rounding_matters == (encoding == DataEncodingId::Float16));
    }
}

void test_fused_activation_of_an_add_in_training()
{
    struct Kind {
        ActivationKind kind;
        LayerSpec (*standalone)(std::uint32_t);
    };
    // In fp32 the fused activation of an Add trains like a standalone activation layer
    // behind it: the derivative from the stored output of the Add equals the one the layer
    // computes from its input. In the middle of the model, as skip source of a second block,
    // and in the last layer, where the stored output is the float copy for the loss.
    const std::array<Kind, 5> kinds { { { ActivationKind::ReLU, relu }, { ActivationKind::ReLU6, relu6 }, { ActivationKind::Sigmoid, sigmoid },
        { ActivationKind::Tanh, tanh_layer }, { ActivationKind::HardSigmoid, hard_sigmoid } } };
    for (const auto& k : kinds) {
        const std::vector<std::pair<std::vector<LayerSpec>, std::vector<LayerSpec>>> pairs {
            { { linear(4, 8), linear(8, 8).fused(ActivationKind::Tanh), linear(8, 8), add(8, 0, 2).fused(k.kind), linear(8, 3) },
                { linear(4, 8), linear(8, 8).fused(ActivationKind::Tanh), linear(8, 8), add(8, 0, 2), k.standalone(8), linear(8, 3) } },
            { { linear(4, 8), linear(8, 8), add(8, 0, 1).fused(k.kind), linear(8, 8), add(8, 2, 3).fused(k.kind), linear(8, 3) },
                { linear(4, 8), linear(8, 8), add(8, 0, 1), k.standalone(8), linear(8, 8), add(8, 3, 4), k.standalone(8), linear(8, 3) } },
            { { linear(4, 3), linear(3, 3).fused(ActivationKind::Tanh), add(3, 0, 1).fused(k.kind) },
                { linear(4, 3), linear(3, 3).fused(ActivationKind::Tanh), add(3, 0, 1), k.standalone(3) } },
        };
        for (const auto& [fused, standalone] : pairs) {
            for (const auto optimizer : { edgeist::OptimizerKind::Sgd, edgeist::OptimizerKind::Adam }) {
                TrainSetup setup;
                setup.spec = fused;
                setup.loss = edgeist::LossKind::MeanSquaredError;
                setup.targets = TargetMode::Regression;
                setup.optimizer = optimizer;
                setup.learning_rate = optimizer == edgeist::OptimizerKind::Adam ? 0.01F : 0.05F;
                setup.batch = 2;
                setup.samples = 8;
                auto other = setup;
                other.spec = standalone;
                const auto result = run_training(setup);
                expect_same_result(result, run_training(other), "fused activation of an Add vs standalone layer");
                for (const auto& starts : valid_splits(fused)) {
                    expect_same_result(run_training(setup, starts), result, "fused activation of an Add, " + split_name(starts));
                }
            }
        }
    }
    // SigmoidBinaryCrossEntropy on an Add with a fused Sigmoid: the sigmoid is applied once,
    // as for a Linear layer. The same model with a standalone Sigmoid layer trains identically.
    auto fused = setup_for(network("add_output"), edgeist::OptimizerKind::Sgd);
    auto standalone = fused;
    standalone.spec = { linear(4, 3), linear(3, 3).fused(ActivationKind::Tanh), add(3, 0, 1), sigmoid(3) };
    expect_same_result(run_training(fused), run_training(standalone), "sigmoid BCE on a fused sigmoid of an Add");

    // A fused HardSwish cannot be trained through, in an Add as little as in a Linear layer:
    // its derivative needs the value before the activation. Inference is fine, and so is
    // LastLayerTraining, whose backward pass does not reach the Add.
    const std::vector<LayerSpec> hard_swish_add { linear(4, 8), linear(8, 8), add(8, 0, 1).fused(ActivationKind::HardSwish), linear(8, 3) };
    const auto built = build_model(hard_swish_add);
    EXPECT_OK(init_status(built, inference_config(DataEncodingId::Float32)));
    for (const auto mode : { edgeist::RuntimeMode::FullTraining, edgeist::RuntimeMode::LastLayerTraining, edgeist::RuntimeMode::FrozenLayerTraining }) {
        TrainSetup setup;
        setup.spec = hard_swish_add;
        setup.mode = mode;
        setup.loss = edgeist::LossKind::MeanSquaredError;
        if (mode == edgeist::RuntimeMode::LastLayerTraining) {
            EXPECT_OK(init_status(built, make_training_config(setup)));
        } else {
            expect_status(init_status(built, make_training_config(setup)), ErrorCode::UnsupportedLayer, "fused HardSwish", "training through a fused HardSwish");
        }
        // A partition without the layer trains.
        EXPECT_OK(init_status(built, make_training_config(setup), edgeist::PartitionConfig { 3, 4 }));
        auto with_layer = setup;
        with_layer.spec = { linear(4, 8), linear(8, 8), add(8, 0, 1), hard_swish(8), linear(8, 3) };
        EXPECT_OK(init_status(build_model(with_layer), make_training_config(with_layer)));
    }
}
#endif // EDGEIST_ENABLE_TRAINING

// --- Random graphs against a reference that keeps every tensor ------------------------------------------

// The generator of the dropout layer, here for graph shapes.
struct Lcg {
    std::uint32_t state;
    auto next(std::size_t bound) -> std::uint32_t
    {
        state = state * 1664525U + 1013904223U;
        return (state >> 8U) % static_cast<std::uint32_t>(bound);
    }
};

// A random graph of Linear, activation and Add layers on 8-element tensors in which every
// layer but the last has a reader: skips of any length, tensors with several readers,
// branches, Adds of a tensor with itself, fused activations everywhere.
auto random_graph(std::uint32_t seed) -> std::vector<LayerSpec>
{
    Lcg rng { seed * 2654435761U + 12345U };
    const std::array<ActivationKind, 4> fused_kinds { ActivationKind::None, ActivationKind::ReLU, ActivationKind::Tanh, ActivationKind::Sigmoid };
    std::vector<LayerSpec> spec { linear(4, 8).fused(fused_kinds[rng.next(4)]) };
    std::vector<std::uint16_t> unread { 0 }; // layers whose output has no reader yet
    const auto take = [&unread](std::size_t index) {
        const auto layer = unread[index];
        unread.erase(unread.begin() + static_cast<std::ptrdiff_t>(index));
        return layer;
    };
    const auto forget = [&unread](std::uint16_t layer) { unread.erase(std::remove(unread.begin(), unread.end(), layer), unread.end()); };
    const std::uint32_t body = 3U + rng.next(10);
    for (std::uint32_t n = 0; n < body; ++n) {
        const auto self = static_cast<std::uint16_t>(spec.size());
        const auto choice = rng.next(10);
        if (choice < 4U) {
            // An Add of an output that nobody has read yet and any earlier layer, in either order.
            const auto first = take(rng.next(unread.size()));
            const auto second = static_cast<std::uint16_t>(rng.next(self));
            forget(second);
            const bool exchange = rng.next(2) == 1U;
            spec.push_back(add(8, exchange ? second : first, exchange ? first : second).fused(fused_kinds[rng.next(4)]));
        } else {
            // A layer with one input: mostly the newest unread output, sometimes any earlier
            // layer, which starts a branch.
            std::uint16_t source = 0;
            if (choice < 8U) {
                source = take(unread.size() - 1U);
            } else {
                source = static_cast<std::uint16_t>(rng.next(self));
                forget(source);
            }
            const auto layer = choice % 2U == 0U ? linear(8, 8).fused(fused_kinds[rng.next(4)]) : (rng.next(2) == 0U ? relu(8) : tanh_layer(8));
            spec.push_back(layer.after({ source }));
        }
        unread.push_back(self);
    }
    // Join what is still unread; the output layer reads the last layer.
    while (unread.size() > 1U) {
        const auto self = static_cast<std::uint16_t>(spec.size());
        const auto first = take(0);
        const auto second = take(0);
        spec.push_back(add(8, first, second));
        unread.push_back(self);
    }
    spec.push_back(linear(8, 3));
    return spec;
}

// Layer that input `k` of layer `i` of a spec reads; -1 is the model input.
auto source_of(const std::vector<LayerSpec>& spec, std::size_t i, std::size_t k) -> int
{
    if (i == 0U) {
        return -1;
    }
    return spec[i].explicit_table ? static_cast<int>(spec[i].predecessors[k]) : static_cast<int>(i) - 1;
}

auto float_view(const std::vector<float>& values) -> ConstTypedTensorView
{
    return { edgeist::ConstByteSpan(reinterpret_cast<const std::byte*>(values.data()), values.size() * sizeof(float)), NumericDataType::Float32, values.size(),
        1.0F };
}

auto float_view(std::vector<float>& values) -> MutableTypedTensorView
{
    return { edgeist::ByteSpan(reinterpret_cast<std::byte*>(values.data()), values.size() * sizeof(float)), NumericDataType::Float32, values.size(), 1.0F };
}

auto activation_of(LayerSpec::Kind kind) -> ActivationKind
{
    return kind == LayerSpec::Kind::ReLU ? ActivationKind::ReLU : ActivationKind::Tanh;
}

struct Reference {
    std::vector<std::vector<float>> outputs; // of every layer
    std::vector<float> input_gradient; // of the MSE loss, when a target is given
    float loss { 0.0F };
};

// Executes a random_graph() in fp32 with the layer kernels and one vector per tensor and
// per gradient: no buffer is shared, nothing is planned. The gradient of a tensor is the
// sum of the shares of its readers, last reader first.
auto reference_run(const std::vector<LayerSpec>& spec, const std::vector<float>& input, const std::vector<float>* target) -> Reference
{
    Reference ref;
    ref.outputs.resize(spec.size());
    std::vector<std::vector<float>> weights(spec.size());
    std::vector<std::vector<float>> biases(spec.size());
    const auto tensor = [&](int source) -> const std::vector<float>& { return source < 0 ? input : ref.outputs[static_cast<std::size_t>(source)]; };
    std::size_t seed = 1;
    for (std::size_t i = 0; i < spec.size(); ++i) {
        const auto& s = spec[i];
        const auto& in = tensor(source_of(spec, i, 0));
        auto& out = ref.outputs[i];
        switch (s.kind) {
        case LayerSpec::Kind::Linear:
            weights[i] = exact_params(static_cast<std::size_t>(s.a) * s.b, seed);
            biases[i] = exact_params(s.b, seed + 1U);
            seed += 2U;
            out.assign(s.b, 0.0F);
            EXPECT_OK(edgeist::layers::LinearLayer::forward(float_view(in), float_view(std::as_const(weights[i])), float_view(std::as_const(biases[i])),
                float_view(out), s.a, s.b, s.activation));
            break;
        case LayerSpec::Kind::Add:
            out.assign(s.a, 0.0F);
            EXPECT_OK(edgeist::layers::AddLayer::forward(float_view(in), float_view(tensor(source_of(spec, i, 1))), float_view(out), s.activation));
            break;
        default:
            out.assign(s.a, 0.0F);
            EXPECT_OK(edgeist::layers::ActivationLayer::forward(activation_of(s.kind), float_view(in), float_view(out)));
            break;
        }
    }
    if (target == nullptr) {
        return ref;
    }

    std::vector<std::vector<float>> gradients(spec.size());
    const auto give = [&](int source, const std::vector<float>& share) {
        auto& sum = source < 0 ? ref.input_gradient : gradients[static_cast<std::size_t>(source)];
        if (sum.empty()) {
            sum = share;
            return;
        }
        for (std::size_t j = 0; j < sum.size(); ++j) {
            sum[j] += share[j];
        }
    };
    const auto& prediction = ref.outputs.back();
    gradients.back().assign(prediction.size(), 0.0F);
    EXPECT_OK(edgeist::losses::value(edgeist::LossKind::MeanSquaredError, ConstSpan<float>(prediction), ConstSpan<float>(*target), ref.loss));
    EXPECT_OK(edgeist::losses::gradient(edgeist::LossKind::MeanSquaredError, ConstSpan<float>(prediction), ConstSpan<float>(*target),
        Span<float>(gradients.back())));
    for (std::size_t i = spec.size(); i-- > 0;) {
        const auto& s = spec[i];
        auto g = gradients[i];
        EXPECT_TRUE(!g.empty()); // every layer has a reader
        if (s.activation != ActivationKind::None) {
            EXPECT_OK(act::apply_derivative(s.activation, ConstSpan<float>(ref.outputs[i]), ConstSpan<float>(g), Span<float>(g)));
        }
        const auto first = source_of(spec, i, 0);
        std::vector<float> share(tensor(first).size(), 0.0F);
        switch (s.kind) {
        case LayerSpec::Kind::Linear: {
            std::vector<float> weight_gradient(weights[i].size(), 0.0F);
            std::vector<float> bias_gradient(biases[i].size(), 0.0F);
            EXPECT_OK(edgeist::layers::LinearLayer::backward(float_view(tensor(first)), ConstSpan<float>(g), float_view(std::as_const(weights[i])),
                Span<float>(share), Span<float>(weight_gradient), Span<float>(bias_gradient), s.a, s.b, false));
            give(first, share);
            break;
        }
        case LayerSpec::Kind::Add:
            give(first, g);
            give(source_of(spec, i, 1), g);
            break;
        default:
            EXPECT_OK(edgeist::layers::ActivationLayer::backward(activation_of(s.kind), float_view(tensor(first)), ConstSpan<float>(g), Span<float>(share)));
            give(first, share);
            break;
        }
    }
    return ref;
}

// The plan of a graph against the definitions, computed here from the spec alone: which
// tensors are held, until when, which are saved, and that two tensors in one slot are never
// needed at the same time.
void expect_plan_follows_the_definitions(const std::vector<LayerSpec>& spec, const std::string& name)
{
    const auto planned = plan_of(spec, true);
    EXPECT_OK(planned.status);
    const std::size_t layer_count = spec.size();
    std::vector<std::size_t> last_reader(layer_count + 1U, kNone);
    std::vector<bool> far_reader(layer_count + 1U, false);
    std::vector<bool> unary_reader(layer_count + 1U, false);
    for (std::size_t i = 0; i < layer_count; ++i) {
        const bool binary = spec[i].kind == LayerSpec::Kind::Add;
        for (std::size_t k = 0; k < (binary ? 2U : 1U); ++k) {
            const auto tensor = static_cast<std::size_t>(source_of(spec, i, k) + 1);
            last_reader[tensor] = i; // the layers come in ascending order
            far_reader[tensor] = far_reader[tensor] || i > tensor;
            unary_reader[tensor] = unary_reader[tensor] || !binary;
        }
    }
    std::size_t saved_elements = 0;
    for (std::size_t t = 0; t <= layer_count; ++t) {
        const auto& plan = planned.tensors[t];
        const bool fused_output = t > 0U && t < layer_count && spec[t - 1U].activation != ActivationKind::None;
        const bool saved = unary_reader[t] || fused_output;
        saved_elements += saved ? plan.elements : 0U;
        if (plan.last_reader != last_reader[t] || (plan.hold_slot != kNone) != far_reader[t] || plan.saved != saved) {
            fail("the plan of a tensor follows the definitions", __FILE__, __LINE__, name + ", tensor " + std::to_string(t));
        }
        if (plan.hold_slot == kNone) {
            continue;
        }
        EXPECT_TRUE(plan.hold_slot < planned.plan.hold_slot_count);
        EXPECT_TRUE(planned.plan.hold_slot_elements[plan.hold_slot] >= plan.elements);
        // Tensor t is needed from its producer (layer t - 1; the model input: from the start)
        // to its last reader, both included.
        for (std::size_t other = t + 1U; other <= layer_count; ++other) {
            if (planned.tensors[other].hold_slot == plan.hold_slot && other - 1U <= last_reader[t]) {
                fail("tensors in one hold slot do not overlap", __FILE__, __LINE__, name + ", tensors " + std::to_string(t) + " and " + std::to_string(other));
            }
        }
    }
    EXPECT_EQ(planned.plan.saved_elements, saved_elements);
}

void test_random_graphs_against_a_reference_without_buffer_reuse()
{
    std::size_t held_tensors = 0;
    std::size_t shared_slots = 0;
    std::size_t splits_run = 0;
    for (std::uint32_t seed = 0; seed < 80U; ++seed) {
        const auto spec = random_graph(seed);
        const std::string name = "random graph " + std::to_string(seed);
        const auto built = build_model(spec);
        EXPECT_OK(edgeist::require_supported_graph(info_of(built)));
        expect_plan_follows_the_definitions(spec, name);
        const auto planned = plan_of(spec, true);
        std::size_t held = 0;
        for (const auto& tensor : planned.tensors) {
            held += tensor.hold_slot != kNone ? 1U : 0U;
        }
        held_tensors += held;
        shared_slots += held > planned.plan.hold_slot_count ? 1U : 0U;

        // Inference: the output and the trace are those of the reference, bit for bit.
        LocalPartition node(built, inference_config(DataEncodingId::Float32), edgeist::PartitionConfig {});
        for (std::size_t sample = 0; sample < 3; ++sample) {
            const auto input = exact_inputs(built.input_elements, sample + seed);
            const auto reference = reference_run(spec, input, nullptr);
            std::vector<float> output(built.output_elements, 0.0F);
            std::vector<float> values(8U * spec.size(), 0.0F);
            std::vector<std::uint32_t> offsets(spec.size() + 1U, 0U);
            edgeist::ActivationTraceBuffer trace { Span<float>(values), Span<std::uint32_t>(offsets), 0U, 0U };
            EXPECT_OK(node.runtime.inference_with_trace(ConstSpan<float>(input), Span<float>(output), trace));
            expect_same_bits(output, reference.outputs.back(), name + " output");
            std::vector<float> expected_trace;
            for (const auto& layer_output : reference.outputs) {
                expected_trace.insert(expected_trace.end(), layer_output.begin(), layer_output.end());
            }
            values.resize(trace.used_values);
            expect_same_bits(values, expected_trace, name + " trace");
        }
        // Every valid cut, in every execution type.
        const auto splits = valid_splits(spec);
        for (const auto encoding : kEncodings) {
            const auto typed = build_model(spec, encoding);
            const auto config = inference_config(encoding);
            const auto single = run_inference(typed, config, { 0, 1 });
            for (const auto& starts : splits) {
                expect_same_bits(run_inference(typed, config, { 0, 1 }, starts), single, name + " " + type_name(encoding) + ", " + split_name(starts));
            }
        }
        splits_run += splits.size();

#if EDGEIST_ENABLE_TRAINING
        // Training: the loss and the gradient at the model input are those of the reference.
        TrainSetup setup;
        setup.spec = spec;
        setup.loss = edgeist::LossKind::MeanSquaredError;
        setup.targets = TargetMode::Regression;
        setup.batch = 2;
        setup.samples = 4;
        LocalPartition trainer(built, make_training_config(setup), edgeist::PartitionConfig {});
        for (std::size_t sample = 0; sample < 3; ++sample) {
            const auto input = exact_inputs(built.input_elements, sample + seed);
            const auto target = exact_targets(built.output_elements, sample, TargetMode::Regression);
            const auto reference = reference_run(spec, input, &target);
            std::vector<float> output(built.output_elements, 0.0F);
            std::vector<float> gradient(built.input_elements, 0.0F);
            float loss = 0.0F;
            EXPECT_OK(trainer.runtime.begin_micro_batch());
            EXPECT_OK(trainer.runtime.forward_partition(ConstSpan<float>(input), Span<float>(output), edgeist::ForwardMode::Training));
            EXPECT_OK(trainer.runtime.loss_backward_partition(ConstSpan<float>(target), Span<float>(gradient), &loss));
            EXPECT_EQ(bits_of(loss), bits_of(reference.loss));
            expect_same_bits(gradient, reference.input_gradient, name + " input gradient");
        }
        // And a few training steps over every valid cut, in fp32 and fp16.
        for (const auto encoding : { DataEncodingId::Float32, DataEncodingId::Float16 }) {
            setup.encoding = encoding;
            const auto single = run_training(setup);
            for (const auto& starts : splits) {
                expect_same_result(run_training(setup, starts), single, name + " training in " + type_name(encoding) + ", " + split_name(starts));
            }
        }
#endif
    }
    // The graphs are of the kinds this is about.
    EXPECT_TRUE(held_tensors >= 100U);
    EXPECT_TRUE(shared_slots >= 10U);
    EXPECT_TRUE(splits_run >= 80U);
    std::cout << "    80 random graphs, " << held_tensors << " held tensors, " << shared_slots << " graphs that share a hold slot, " << splits_run
              << " partitionings\n";
}

// --- The distributed stack ---------------------------------------------------------------------------
//
// A residual model on a cluster of in-process nodes that talk over the loopback transport,
// as in tests/test_distributed.cpp: every worker runs on its own thread.

using namespace edgeist::distributed;

struct Device {
    std::vector<std::byte> factory;
    std::vector<std::byte> sram;
    std::vector<std::byte> scratch;
    edgeist::ScratchArena arena;
    edgeist::SramStorage storage;
    edgeist::ModelRuntime runtime;
    std::size_t flash_sectors;
    edgeist::SimulatedFlashDriver flash;
    edgeist::CheckpointManager checkpoints;
    LoopbackTransport transport;

    Device(const BuiltModel& built, LoopbackHub& hub, NodeIndex index)
        : factory(built.trainable)
        , sram(built.trainable)
        , scratch(1U << 20U)
        , arena(edgeist::ByteSpan(scratch.data(), scratch.size()))
        , storage(edgeist::ByteSpan(sram.data(), sram.size()))
        , flash_sectors(std::max<std::size_t>(16U, 2U * ((built.trainable.size() + 2U * edgeist::kCheckpointHeaderBytes + 255U) / 256U)))
        , flash(flash_sectors * 256U, 256U, 16U)
        , checkpoints(flash, edgeist::ConstByteSpan(factory.data(), factory.size()), edgeist::model_fingerprint(model_span(built)))
        , transport(hub, index)
    {
    }
};

struct Cluster {
    BuiltModel built;
    std::vector<edgeist::PartitionConfig> partitions;
    NodeConfig node_config;
    LoopbackHub hub;
    std::vector<std::unique_ptr<Device>> devices;
    Coordinator coordinator;
    std::vector<std::unique_ptr<Worker>> workers;
    std::vector<std::thread> threads;
    std::vector<edgeist::Status> worker_results;

    Cluster(const BuiltModel& model, const edgeist::TrainingConfig& config, const std::vector<std::uint32_t>& starts)
        : built(model)
        , partitions(make_partitions(starts))
        , hub(static_cast<NodeIndex>(starts.size()))
    {
        node_config.partitions = ConstSpan<edgeist::PartitionConfig>(partitions.data(), partitions.size());
        node_config.io_timeout_ms = 1000;
        node_config.flash_timeout_ms = 1000;
        worker_results.assign(starts.size(), edgeist::Status::success());
        for (std::size_t i = 0; i < starts.size(); ++i) {
            devices.push_back(std::make_unique<Device>(built, hub, static_cast<NodeIndex>(i)));
            auto& device = *devices.back();
            const edgeist::ByteSpan image(device.sram.data(), device.sram.size());
            EXPECT_OK(device.checkpoints.init());
            EXPECT_OK(device.checkpoints.load_latest(image));
            EXPECT_OK(device.runtime.init(edgeist::ModelView { model_span(built), trainable_span(built) }, device.storage, device.arena, config, partitions[i]));
            if (i == 0) {
                EXPECT_OK(coordinator.init(device.transport, device.runtime, image, node_config, device.arena, &device.checkpoints));
            } else {
                workers.push_back(std::make_unique<Worker>());
                EXPECT_OK(workers.back()->init(device.transport, device.runtime, image, node_config, device.arena, &device.checkpoints));
            }
        }
    }

    ~Cluster() { stop(); }

    void start()
    {
        for (std::size_t i = 0; i < workers.size(); ++i) {
            threads.emplace_back([this, i] { worker_results[i + 1U] = workers[i]->serve(3000); });
        }
    }

    // Ends the session if it is still open and waits for the worker threads.
    void stop()
    {
        if (coordinator.session_active()) {
            (void)coordinator.end_session();
        }
        for (auto& thread : threads) {
            if (thread.joinable()) {
                thread.join();
            }
        }
        threads.clear();
    }
};

void test_distributed_residual_model()
{
    // The table of a cluster is checked like a single partition: a node cannot start or end
    // inside a block, and the error says so before any node is set up.
    {
        const auto& net = network("res_double");
        const auto built = build_model(net.spec);
        const auto info = info_of(built);
        const auto good = make_partitions({ 0, 4, 7 });
        EXPECT_OK(validate_partition_table(info, ConstSpan<edgeist::PartitionConfig>(good.data(), good.size())));
        const auto bad = make_partitions({ 0, 4, 6 });
        expect_status(validate_partition_table(info, ConstSpan<edgeist::PartitionConfig>(bad.data(), bad.size())), ErrorCode::InvalidArgument,
            "ends inside a skip connection", "partition table");
        // A node whose runtime owns a valid range is still turned down when the table that
        // it is given cuts a skip elsewhere.
        LoopbackHub hub(3);
        Device device(built, hub, 0);
        EXPECT_OK(device.runtime.init(edgeist::ModelView { model_span(built), trainable_span(built) }, device.storage, device.arena,
            inference_config(DataEncodingId::Float32), good[0]));
        NodeConfig config;
        config.partitions = ConstSpan<edgeist::PartitionConfig>(bad.data(), bad.size());
        Coordinator coordinator;
        expect_status(coordinator.init(device.transport, device.runtime, edgeist::ByteSpan(device.sram.data(), device.sram.size()), config, device.arena),
            ErrorCode::InvalidArgument, "skip connection", "node init");
        config.partitions = ConstSpan<edgeist::PartitionConfig>(good.data(), good.size());
        EXPECT_OK(coordinator.init(device.transport, device.runtime, edgeist::ByteSpan(device.sram.data(), device.sram.size()), config, device.arena));
    }

    // Inference: the chain of nodes computes the bits of one runtime, in every execution type.
    for (const auto* name : { "res_double", "res_conv" }) {
        const auto& net = network(name);
        for (const auto encoding : kEncodings) {
            const auto built = build_model(net.spec, encoding);
            const auto config = inference_config(encoding);
            LocalPartition single(built, config, edgeist::PartitionConfig {});
            for (const auto& starts : valid_splits(net.spec)) {
                Cluster cluster(built, config, starts);
                cluster.start();
                EXPECT_OK(cluster.coordinator.start_session());
                for (std::size_t sample = 0; sample < 3; ++sample) {
                    const auto input = exact_inputs(built.input_elements, sample);
                    std::vector<float> expected(built.output_elements, 0.0F);
                    std::vector<float> actual(built.output_elements, 0.0F);
                    EXPECT_OK(single.runtime.inference(ConstSpan<float>(input), Span<float>(expected)));
                    EXPECT_OK(cluster.coordinator.inference(ConstSpan<float>(input), Span<float>(actual)));
                    expect_same_bits(actual, expected, std::string(name) + " " + type_name(encoding) + " on a cluster, " + split_name(starts));
                }
                EXPECT_OK(cluster.coordinator.end_session());
                cluster.stop();
                for (std::size_t i = 1; i < starts.size(); ++i) {
                    EXPECT_OK(cluster.worker_results[i]);
                }
            }
        }
    }

#if EDGEIST_ENABLE_TRAINING
    // Training end to end: micro batches, weight synchronisation and a commit. The result is
    // that of one device, bit for bit, and that of the golden model.
    struct Run {
        const char* network;
        edgeist::OptimizerKind optimizer;
        std::vector<std::uint32_t> starts;
    };
    const std::vector<Run> runs {
        { "res_double", edgeist::OptimizerKind::Sgd, { 0, 4 } }, // one block per node
        { "res_double", edgeist::OptimizerKind::Adam, { 0, 1, 4, 7 } }, // the blocks on nodes of their own
        { "res_conv", edgeist::OptimizerKind::Adam, { 0, 1, 5 } },
        { "three_readers", edgeist::OptimizerKind::Sgd, { 0, 1, 5 } },
    };
    for (const auto& run : runs) {
        const auto& net = network(run.network);
        const auto setup = setup_for(net, run.optimizer);
        const std::string tag = std::string(run.network) + " " + optimizer_name(run.optimizer) + " on " + std::to_string(run.starts.size()) + " nodes";
        const auto single = run_single_device_training(setup);
        Cluster cluster(build_model(setup), make_training_config(setup), run.starts);
        cluster.start();
        EXPECT_OK(cluster.coordinator.start_session());
        TrainResult result;
        for (std::size_t start = 0; start < setup.samples; start += setup.batch) {
            const auto count = std::min<std::size_t>(setup.batch, setup.samples - start);
            EXPECT_OK(cluster.coordinator.begin_micro_batch());
            for (std::size_t s = start; s < start + count; ++s) {
                const auto input = exact_inputs(cluster.built.input_elements, s);
                const auto target = exact_targets(cluster.built.output_elements, s, setup.targets);
                float loss = 0.0F;
                EXPECT_OK(cluster.coordinator.train_sample(ConstSpan<float>(input), ConstSpan<float>(target), &loss));
                result.losses.push_back(loss);
            }
            EXPECT_OK(cluster.coordinator.apply_updates(static_cast<std::uint32_t>(count)));
        }
        const auto probe = exact_inputs(cluster.built.input_elements, 0);
        result.final_output.assign(cluster.built.output_elements, 0.0F);
        EXPECT_OK(cluster.coordinator.inference(ConstSpan<float>(probe), Span<float>(result.final_output)));
        EXPECT_OK(cluster.coordinator.commit());
        EXPECT_EQ(cluster.coordinator.generation(), 1U);
        result.final_trainable = decode_trainable(cluster.devices[0]->sram, setup.encoding);

        expect_same_result(result, single, tag);
        expect_matches_python(result, run_python_case(std::string("graph_") + run.network + "_" + optimizer_name(run.optimizer)), 1.0e-5, tag + " vs python");
        // After the commit every node holds the complete trained model.
        for (std::size_t node = 0; node < run.starts.size(); ++node) {
            expect_same_bits(decode_trainable(cluster.devices[node]->sram, setup.encoding), single.final_trainable, tag + ", image of node " + std::to_string(node));
        }
        EXPECT_OK(cluster.coordinator.end_session());
        cluster.stop();
        for (std::size_t i = 1; i < run.starts.size(); ++i) {
            EXPECT_OK(cluster.worker_results[i]);
            EXPECT_EQ(cluster.workers[i - 1U]->stats().errors_reported, 0U);
        }
    }
#endif
}

} // namespace

int main()
{
    RUN_TEST(test_add_kernel_forward);
    RUN_TEST(test_add_kernel_backward);
    RUN_TEST(test_mul_kernel);
    RUN_TEST(test_tensor_lifetimes_of_a_chain);
    RUN_TEST(test_tensor_lifetimes_of_residual_blocks);
    RUN_TEST(test_graph_plan_limits_and_arguments);
    RUN_TEST(test_valid_partition_cuts);
    RUN_TEST(test_cuts_through_a_skip_are_rejected);
    RUN_TEST(test_unsupported_and_invalid_graphs_are_rejected);
    RUN_TEST(test_graph_inference_python_golden);
    RUN_TEST(test_graph_inference_with_trace);
    RUN_TEST(test_graph_inference_in_partitions);
    RUN_TEST(test_lower_precision_stays_close_to_fp32);
    RUN_TEST(test_a_runtime_can_be_initialised_again);
    RUN_TEST(test_graph_inference_equals_the_equivalent_chain);
    RUN_TEST(test_memory_plan_of_chains_is_unchanged);
    RUN_TEST(test_memory_plan_of_graphs);
#if EDGEIST_ENABLE_TRAINING
    RUN_TEST(test_graph_training_python_golden);
    RUN_TEST(test_graph_training_in_partitions);
    RUN_TEST(test_training_modes_train_the_layers_they_name);
    RUN_TEST(test_graph_training_in_lower_precision);
    RUN_TEST(test_graph_training_equals_the_equivalent_chain);
    RUN_TEST(test_gradient_sum_at_the_input_of_a_partition);
    RUN_TEST(test_fused_activation_of_an_add_in_training);
#endif
    RUN_TEST(test_random_graphs_against_a_reference_without_buffer_reuse);
    RUN_TEST(test_distributed_residual_model);
    return testsupport::finish("Edgeist graph");
}
