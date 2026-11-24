// Quantisation from the model (doc/quantisation.md): per-tensor scales and zero points,
// per-layer and per-channel weight scales, a float32 bias, inference_u8, training the head
// of a quantised model.
//
//   - the golden cases of tools/golden_quant.py, int8 value by int8 value;
//   - models without scales compute what they computed before this work (digests recorded
//     with the earlier runtime, tests/quantisation_legacy_cases.hpp);
//   - explicit scales that equal the defaults change nothing;
//   - every layer kind against plain loops written here, on random int8 tensors with zero
//     points, bit for bit;
//   - saturation, inference_u8, partitions, what init rejects.
#include "quantisation_legacy_cases.hpp"
#include "random_tensors.hpp"
#include "test_support.hpp"

#include "edgeist/runtime/math.hpp"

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
namespace layers = edgeist::layers;

// --- A second implementation of the int8 conversions -------------------------------------------
//
// Written without std::round: the magnitude is rounded in double, where |x| + 0.5 is exact.

auto ref_quantize(float value, float scale, int zero_point) -> std::int8_t
{
    if (!std::isfinite(value)) {
        return static_cast<std::int8_t>(std::clamp(zero_point, -128, 127));
    }
    const float quotient = value / scale;
    double rounded = std::floor(std::fabs(static_cast<double>(quotient)) + 0.5);
    if (quotient < 0.0F) {
        rounded = -rounded;
    }
    return static_cast<std::int8_t>(std::clamp(rounded + zero_point, -128.0, 127.0));
}

auto ref_real(std::int8_t q, float scale, int zero_point) -> float
{
    return static_cast<float>(static_cast<int>(q) - zero_point) * scale;
}

// An int8 tensor with its quantisation.
struct QTensor {
    std::vector<std::int8_t> q;
    float scale { 1.0F };
    int zero_point { 0 };

    [[nodiscard]] auto view() const -> ConstTypedTensorView
    {
        return { edgeist::ConstByteSpan(reinterpret_cast<const std::byte*>(q.data()), q.size()), NumericDataType::Int8, q.size(), scale, zero_point };
    }
    [[nodiscard]] auto mutable_view() -> MutableTypedTensorView
    {
        return { edgeist::ByteSpan(reinterpret_cast<std::byte*>(q.data()), q.size()), NumericDataType::Int8, q.size(), scale, zero_point };
    }
    [[nodiscard]] auto real(std::size_t index) const -> float { return ref_real(q[index], scale, zero_point); }
};

inline constexpr std::array<float, 8> kTensorScales { 1.0F / 64.0F, 6.0F / 255.0F, 0.05F, 0.013F, 0.1F, 1.0F / 256.0F, 0.3F, 1.0F };

auto random_tensor(Rng& rng, std::size_t elements, bool zero_point = true) -> QTensor
{
    QTensor tensor;
    tensor.q.resize(elements);
    for (auto& value : tensor.q) {
        value = static_cast<std::int8_t>(static_cast<int>(rng.range(0, 255)) - 128);
    }
    tensor.scale = rng.pick(kTensorScales);
    tensor.zero_point = zero_point ? static_cast<int>(rng.range(0, 255)) - 128 : 0;
    return tensor;
}

auto empty_like(Rng& rng, std::size_t elements) -> QTensor
{
    auto tensor = random_tensor(rng, elements);
    std::fill(tensor.q.begin(), tensor.q.end(), std::int8_t { 99 });
    return tensor;
}

auto float_view(const std::vector<float>& values) -> ConstTypedTensorView
{
    return { edgeist::ConstByteSpan(reinterpret_cast<const std::byte*>(values.data()), values.size() * sizeof(float)), NumericDataType::Float32,
        values.size(), 1.0F };
}

auto scales_of(const std::vector<float>& scales) -> layers::WeightScales
{
    return { reinterpret_cast<const std::byte*>(scales.data()), scales.size() };
}

auto random_scales(Rng& rng, std::size_t count) -> std::vector<float>
{
    std::vector<float> scales(count);
    for (auto& scale : scales) {
        scale = 1.0F / static_cast<float>(rng.range(30, 400));
    }
    return scales;
}

void expect_same_q(const std::vector<std::int8_t>& actual, const std::vector<std::int8_t>& expected, const std::string& what)
{
    if (actual.size() != expected.size()) {
        fail("int8 tensors have the same size", __FILE__, __LINE__, what);
        return;
    }
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (actual[i] != expected[i]) {
            fail("int8 values are identical", __FILE__, __LINE__,
                what + "[" + std::to_string(i) + "] " + std::to_string(static_cast<int>(actual[i])) + " vs " + std::to_string(static_cast<int>(expected[i])));
            return;
        }
    }
}

inline constexpr std::array<ActivationKind, 7> kActivations { ActivationKind::None, ActivationKind::ReLU, ActivationKind::ReLU6, ActivationKind::Sigmoid,
    ActivationKind::Tanh, ActivationKind::HardSigmoid, ActivationKind::HardSwish };

auto int8_config() -> edgeist::TrainingConfig
{
    edgeist::TrainingConfig config;
    config.mode = edgeist::RuntimeMode::InferenceOnly;
    config.inference_data_type = NumericDataType::Int8;
    config.training_data_type = NumericDataType::Int8;
    return config;
}

// --- The conversions themselves ---------------------------------------------------------------------

// The functions with a zero point against the second implementation, on and next to every
// rounding and clamping boundary; and the ones without against the code they replaced.
void test_quantize_with_zero_point()
{
    const auto legacy_quantize = [](float value, float scale) -> std::int8_t { // the function before this work, verbatim
        if (!std::isfinite(value) || !std::isfinite(scale) || scale <= 0.0F) {
            return 0;
        }
        const float quantized = std::round(value / scale);
        const float clamped = std::clamp(quantized, -128.0F, 127.0F);
        return static_cast<std::int8_t>(clamped);
    };
    std::size_t checked = 0;
    for (const float scale : kTensorScales) {
        for (int step = -400; step <= 400; ++step) {
            const float half = (static_cast<float>(step) + 0.5F) * scale;
            for (const float value : { half, std::nextafter(half, 1.0e9F), std::nextafter(half, -1.0e9F), static_cast<float>(step) * scale }) {
                EXPECT_EQ(static_cast<int>(edgeist::quantize_int8(value, scale)), static_cast<int>(legacy_quantize(value, scale)));
                for (const int zero_point : { -128, -77, -1, 0, 3, 100, 127 }) {
                    const int actual = edgeist::quantize_int8(value, scale, zero_point);
                    if (actual != ref_quantize(value, scale, zero_point)) {
                        fail("quantize_int8 with a zero point", __FILE__, __LINE__,
                            std::to_string(value) + " / " + std::to_string(scale) + " + " + std::to_string(zero_point) + " gives " + std::to_string(actual));
                    }
                    ++checked;
                }
            }
        }
    }
    // The largest float below one half is not rounded up, and values that are not finite are the real number 0.
    EXPECT_EQ(static_cast<int>(edgeist::quantize_int8(std::nextafter(0.5F, 0.0F), 1.0F, 10)), 10);
    EXPECT_EQ(static_cast<int>(edgeist::quantize_int8(0.5F, 1.0F, 10)), 11);
    EXPECT_EQ(static_cast<int>(edgeist::quantize_int8(-0.5F, 1.0F, 10)), 9);
    EXPECT_EQ(static_cast<int>(edgeist::quantize_int8(-2.5F, 1.0F, -3)), -6);
    const float infinity = std::numeric_limits<float>::infinity();
    for (const float value : { infinity, -infinity, std::numeric_limits<float>::quiet_NaN() }) {
        EXPECT_EQ(static_cast<int>(edgeist::quantize_int8(value, 0.5F, -7)), -7);
        EXPECT_EQ(static_cast<int>(edgeist::quantize_int8(value, 0.5F)), 0);
    }
    EXPECT_EQ(static_cast<int>(edgeist::quantize_int8(1.0F, 0.0F, 5)), 5);
    // Saturation at both ends, with the zero point at both ends, and for a quotient that overflows.
    EXPECT_EQ(static_cast<int>(edgeist::quantize_int8(1.0e30F, 0.01F, -128)), 127);
    EXPECT_EQ(static_cast<int>(edgeist::quantize_int8(-1.0e30F, 0.01F, 127)), -128);
    EXPECT_EQ(static_cast<int>(edgeist::quantize_int8(3.0e38F, 1.0e-3F, 0)), 127);
    EXPECT_EQ(static_cast<int>(edgeist::quantize_int8(2.55F, 0.01F, -128)), 127);
    EXPECT_EQ(static_cast<int>(edgeist::quantize_int8(2.56F, 0.01F, -128)), 127);
    EXPECT_EQ(static_cast<int>(edgeist::quantize_int8(-0.01F, 0.01F, -128)), -128);
    // Every stored value comes back from its real number, for every zero point.
    for (const float scale : kTensorScales) {
        for (int zero_point = -128; zero_point <= 127; ++zero_point) {
            for (int q = -128; q <= 127; ++q) {
                const float real = edgeist::dequantize_int8(static_cast<std::int8_t>(q), scale, zero_point);
                EXPECT_EQ(real, ref_real(static_cast<std::int8_t>(q), scale, zero_point));
                if (edgeist::quantize_int8(real, scale, zero_point) != q) {
                    fail("a stored value survives decoding and encoding", __FILE__, __LINE__, std::to_string(q) + " at zero point " + std::to_string(zero_point));
                }
            }
        }
    }
    EXPECT_EQ(edgeist::dequantize_int8(std::int8_t { 5 }, 0.25F), 1.25F);
    // A view with a zero point outside int8 is not a tensor.
    QTensor tensor;
    tensor.q.assign(4, 0);
    tensor.zero_point = 128;
    EXPECT_CODE(edgeist::validate_typed_tensor(tensor.view(), "t"), ErrorCode::NumericError);
    tensor.zero_point = -129;
    EXPECT_CODE(edgeist::validate_typed_tensor(tensor.mutable_view(), "t"), ErrorCode::NumericError);
    tensor.zero_point = -128;
    EXPECT_OK(edgeist::validate_typed_tensor(tensor.view(), "t"));
    float value = 0.0F;
    tensor.scale = 0.5F;
    tensor.q[2] = 7;
    EXPECT_OK(edgeist::read_typed_value(tensor.view(), 2, value));
    EXPECT_EQ(value, 67.5F);
    EXPECT_OK(edgeist::write_typed_value(tensor.mutable_view(), 3, -1.0F));
    EXPECT_EQ(static_cast<int>(tensor.q[3]), -128);
    std::cout << "  " << checked << " quantisations with a zero point\n";
}

// --- Linear and Conv2d against plain loops -------------------------------------------------------------

struct WeightedLayer {
    QTensor input;
    QTensor weights; // zero point 0
    std::vector<float> scales; // empty, one, or one per output channel
    std::vector<float> bias; // float32
    QTensor output;
    ActivationKind activation { ActivationKind::None };

    [[nodiscard]] auto weight_scale(std::size_t channel) const -> float
    {
        return scales.empty() ? weights.scale : scales[scales.size() == 1U ? 0U : channel];
    }
    [[nodiscard]] auto finish(std::size_t channel, std::int64_t acc) const -> std::int8_t
    {
        const float value = static_cast<float>(acc) * input.scale * weight_scale(channel) + bias[channel];
        return ref_quantize(edgeist::activations::value(activation, value), output.scale, output.zero_point);
    }
};

auto random_weighted_layer(Rng& rng, std::size_t input_elements, std::size_t weight_elements, std::size_t channels, std::size_t output_elements)
    -> WeightedLayer
{
    WeightedLayer layer;
    layer.input = random_tensor(rng, input_elements);
    layer.weights = random_tensor(rng, weight_elements, false);
    const auto kind = rng.range(0, 2);
    if (kind != 0U) {
        layer.scales = random_scales(rng, kind == 1U ? 1U : channels);
    }
    layer.bias = random_floats(rng, channels);
    layer.output = empty_like(rng, output_elements);
    layer.activation = rng.pick(kActivations);
    return layer;
}

void test_linear_against_plain_loops()
{
    Rng rng(701);
    for (int trial = 0; trial < 400; ++trial) {
        const std::uint32_t in = rng.range(1, 12);
        const std::uint32_t out = rng.range(1, 9);
        auto layer = random_weighted_layer(rng, in, static_cast<std::size_t>(in) * out, out, out);
        std::vector<std::int8_t> expected(out);
        for (std::uint32_t o = 0; o < out; ++o) {
            std::int64_t acc = 0;
            for (std::uint32_t i = 0; i < in; ++i) {
                acc += static_cast<std::int64_t>(layer.input.q[i] - layer.input.zero_point) * layer.weights.q[static_cast<std::size_t>(o) * in + i];
            }
            expected[o] = layer.finish(o, acc);
        }
        EXPECT_OK(layers::LinearLayer::forward(layer.input.view(), layer.weights.view(), float_view(layer.bias), layer.output.mutable_view(), in, out,
            layer.activation, scales_of(layer.scales)));
        expect_same_q(layer.output.q, expected, "linear trial " + std::to_string(trial));
    }
}

struct ConvShape {
    layers::Conv2DParams params;
    std::size_t input_elements;
    std::size_t weight_elements;
    std::size_t output_elements;
};

auto random_conv_shape(Rng& rng, int kind) -> ConvShape
{
    layers::Conv2DParams p;
    const std::uint32_t groups = kind == 1 ? rng.range(1, 5) : rng.range(1, 3);
    const std::uint32_t in_per_group = kind == 1 ? 1U : rng.range(1, 3);
    p.groups = groups;
    p.channels_in = groups * in_per_group;
    p.channels_out = groups * rng.range(1, 2);
    p.input_h = rng.range(1, 6);
    p.input_w = rng.range(1, 6);
    if (kind == 2) { // pointwise
        p.kernel_h = p.kernel_w = 1;
        p.stride_h = rng.range(1, 2);
        p.stride_w = rng.range(1, 2);
    } else {
        p.kernel_h = rng.range(1, 3);
        p.kernel_w = rng.range(1, 3);
        p.pad_h = rng.range(0, 2);
        p.pad_w = rng.range(0, 2);
        p.stride_h = rng.range(1, 2);
        p.stride_w = rng.range(1, 2);
        p.dilation_h = rng.range(1, 2);
        p.dilation_w = rng.range(1, 2);
    }
    const auto size = [](std::uint32_t in, std::uint32_t k, std::uint32_t pad, std::uint32_t stride, std::uint32_t dilation) -> std::uint32_t {
        const int span = static_cast<int>(in + 2U * pad) - static_cast<int>(dilation * (k - 1U)) - 1;
        return span < 0 ? 1U : static_cast<std::uint32_t>(span) / stride + 1U; // an output that reaches beyond the input sees fewer taps
    };
    p.output_h = size(p.input_h, p.kernel_h, p.pad_h, p.stride_h, p.dilation_h);
    p.output_w = size(p.input_w, p.kernel_w, p.pad_w, p.stride_w, p.dilation_w);
    return { p, static_cast<std::size_t>(p.channels_in) * p.input_h * p.input_w,
        static_cast<std::size_t>(p.channels_out) * in_per_group * p.kernel_h * p.kernel_w, static_cast<std::size_t>(p.channels_out) * p.output_h * p.output_w };
}

// Calls `tap(output element, output channel, input index, weight index)` for every tap of every
// output element, in the order of the forward sum; `element(index, channel)` once per element first.
template <typename Element, typename Tap>
void for_each_conv_tap(const layers::Conv2DParams& p, Element&& element, Tap&& tap)
{
    const std::uint32_t in_per_group = p.channels_in / p.groups;
    const std::uint32_t out_per_group = p.channels_out / p.groups;
    std::size_t out_index = 0;
    for (std::uint32_t oc = 0; oc < p.channels_out; ++oc) {
        const std::uint32_t first_ic = (oc / out_per_group) * in_per_group;
        for (std::uint32_t oy = 0; oy < p.output_h; ++oy) {
            for (std::uint32_t ox = 0; ox < p.output_w; ++ox) {
                element(out_index, oc);
                for (std::uint32_t icg = 0; icg < in_per_group; ++icg) {
                    for (std::uint32_t ky = 0; ky < p.kernel_h; ++ky) {
                        for (std::uint32_t kx = 0; kx < p.kernel_w; ++kx) {
                            // In 64 bits: long has 32 on the Raspberry Pi, where uint32_t * long would be unsigned.
                            const std::int64_t iy = static_cast<std::int64_t>(oy) * static_cast<std::int64_t>(p.stride_h)
                                + static_cast<std::int64_t>(ky) * static_cast<std::int64_t>(p.dilation_h) - static_cast<std::int64_t>(p.pad_h);
                            const std::int64_t ix = static_cast<std::int64_t>(ox) * static_cast<std::int64_t>(p.stride_w)
                                + static_cast<std::int64_t>(kx) * static_cast<std::int64_t>(p.dilation_w) - static_cast<std::int64_t>(p.pad_w);
                            if (iy < 0 || ix < 0 || iy >= static_cast<std::int64_t>(p.input_h) || ix >= static_cast<std::int64_t>(p.input_w)) {
                                continue; // padding: the real number 0, no tap
                            }
                            const std::size_t xi = (static_cast<std::size_t>(first_ic + icg) * p.input_h + static_cast<std::size_t>(iy)) * p.input_w
                                + static_cast<std::size_t>(ix);
                            const std::size_t wi = ((static_cast<std::size_t>(oc) * in_per_group + icg) * p.kernel_h + ky) * p.kernel_w + kx;
                            tap(out_index, oc, xi, wi);
                        }
                    }
                }
                ++out_index;
            }
        }
    }
}

auto conv_reference(const WeightedLayer& layer, const layers::Conv2DParams& p) -> std::vector<std::int8_t>
{
    std::vector<std::int64_t> acc(layer.output.q.size(), 0);
    std::vector<std::uint32_t> channel(layer.output.q.size(), 0);
    for_each_conv_tap(
        p, [&](std::size_t out, std::uint32_t oc) { channel[out] = oc; },
        [&](std::size_t out, std::uint32_t, std::size_t xi, std::size_t wi) {
            acc[out] += static_cast<std::int64_t>(layer.input.q[xi] - layer.input.zero_point) * layer.weights.q[wi];
        });
    std::vector<std::int8_t> expected(acc.size());
    for (std::size_t i = 0; i < acc.size(); ++i) {
        expected[i] = layer.finish(channel[i], acc[i]);
    }
    return expected;
}

void test_conv_against_plain_loops()
{
    Rng rng(702);
    std::array<int, 3> paths { 0, 0, 0 };
    for (int trial = 0; trial < 900; ++trial) {
        const auto shape = random_conv_shape(rng, trial % 3);
        auto layer = random_weighted_layer(rng, shape.input_elements, shape.weight_elements, shape.params.channels_out, shape.output_elements);
        auto params = shape.params;
        params.activation = layer.activation;
        ++paths[static_cast<std::size_t>(layers::Conv2DLayer::path(params))];
        EXPECT_OK(layers::Conv2DLayer::forward(layer.input.view(), layer.weights.view(), float_view(layer.bias), layer.output.mutable_view(), params,
            scales_of(layer.scales)));
        expect_same_q(layer.output.q, conv_reference(layer, params), "conv trial " + std::to_string(trial));
    }
    EXPECT_TRUE(paths[0] > 100 && paths[1] > 100 && paths[2] > 100); // generic, depthwise, pointwise
}

// More taps per output element than an int32 sum can hold: the layers accumulate in 64 bits.
void test_sums_beyond_int32()
{
    // 300 channels of 15 x 15 with a 15 x 15 kernel: 67500 taps of -255 * -128.
    layers::Conv2DParams p;
    p.channels_in = 300;
    p.channels_out = 2;
    p.input_h = p.input_w = p.kernel_h = p.kernel_w = 15;
    WeightedLayer layer;
    layer.input.q.assign(300U * 225U, std::int8_t { -128 });
    layer.input.scale = 1.0e-4F;
    layer.input.zero_point = 127;
    layer.weights.q.assign(2U * 300U * 225U, std::int8_t { -128 });
    std::fill(layer.weights.q.begin() + 300 * 225, layer.weights.q.end(), std::int8_t { 127 });
    layer.weights.scale = 1.0e-4F;
    layer.bias = { 0.5F, -0.25F };
    layer.output.q.assign(2, 0);
    layer.output.scale = 0.5F;
    layer.output.zero_point = -20;
    EXPECT_OK(layers::Conv2DLayer::forward(layer.input.view(), layer.weights.view(), float_view(layer.bias), layer.output.mutable_view(), p));
    const auto expected = conv_reference(layer, p);
    expect_same_q(layer.output.q, expected, "conv with 67500 taps");
    // 67500 * 32640 = 2203200000 does not fit int32; scaled by 1e-8 and with the bias it is 22.532,
    // 45 steps of 0.5. The other channel sums 67500 * -32385 and ends at -22.11, -44 steps.
    EXPECT_EQ(static_cast<int>(expected[0]), 45 - 20);
    EXPECT_EQ(static_cast<int>(expected[1]), -44 - 20);

    const std::uint32_t inputs = 70000;
    WeightedLayer linear;
    linear.input.q.assign(inputs, std::int8_t { -128 });
    linear.input.scale = 1.0e-4F;
    linear.input.zero_point = 127;
    linear.weights.q.assign(2U * inputs, std::int8_t { -128 });
    std::fill(linear.weights.q.begin() + inputs, linear.weights.q.end(), std::int8_t { 127 });
    linear.weights.scale = 1.0e-4F;
    linear.bias = { 0.0F, 0.0F };
    linear.output.q.assign(2, 0);
    linear.output.scale = 0.25F;
    linear.output.zero_point = 3;
    EXPECT_OK(layers::LinearLayer::forward(linear.input.view(), linear.weights.view(), float_view(linear.bias), linear.output.mutable_view(), inputs, 2));
    EXPECT_EQ(static_cast<int>(linear.output.q[0]), static_cast<int>(linear.finish(0, static_cast<std::int64_t>(inputs) * 32640)));
    EXPECT_EQ(static_cast<int>(linear.output.q[1]), static_cast<int>(linear.finish(1, static_cast<std::int64_t>(inputs) * -255 * 127)));
    EXPECT_EQ(static_cast<int>(linear.output.q[0]), 91 + 3); // 22.848 / 0.25
}

// int8 input and weights with a float32 output take the float path: decoded values, the sum
// formed from the bias in the order of the taps. Weight scales per channel apply there too.
void test_weight_scales_on_the_float_path()
{
    Rng rng(703);
    for (int trial = 0; trial < 120; ++trial) {
        const auto shape = random_conv_shape(rng, trial % 3);
        auto layer = random_weighted_layer(rng, shape.input_elements, shape.weight_elements, shape.params.channels_out, shape.output_elements);
        auto params = shape.params;
        params.activation = layer.activation;
        std::vector<float> expected(shape.output_elements, 0.0F);
        for_each_conv_tap(
            params, [&](std::size_t out, std::uint32_t oc) { expected[out] = layer.bias[oc]; },
            [&](std::size_t out, std::uint32_t oc, std::size_t xi, std::size_t wi) {
                expected[out] += layer.input.real(xi) * (static_cast<float>(layer.weights.q[wi]) * layer.weight_scale(oc));
            });
        for (auto& value : expected) {
            value = edgeist::activations::value(layer.activation, value);
        }
        std::vector<float> actual(shape.output_elements, -1.0F);
        const MutableTypedTensorView out { edgeist::ByteSpan(reinterpret_cast<std::byte*>(actual.data()), actual.size() * sizeof(float)),
            NumericDataType::Float32, actual.size(), 1.0F };
        EXPECT_OK(layers::Conv2DLayer::forward(layer.input.view(), layer.weights.view(), float_view(layer.bias), out, params, scales_of(layer.scales)));
        expect_same_bits(actual, expected, "conv float path trial " + std::to_string(trial));
    }
    for (int trial = 0; trial < 120; ++trial) {
        const std::uint32_t in = rng.range(1, 10);
        const std::uint32_t out_size = rng.range(1, 40);
        auto layer = random_weighted_layer(rng, in, static_cast<std::size_t>(in) * out_size, out_size, out_size);
        std::vector<float> expected(out_size, 0.0F);
        for (std::uint32_t o = 0; o < out_size; ++o) {
            float acc = layer.bias[o];
            for (std::uint32_t i = 0; i < in; ++i) {
                acc += layer.input.real(i) * (static_cast<float>(layer.weights.q[static_cast<std::size_t>(o) * in + i]) * layer.weight_scale(o));
            }
            expected[o] = edgeist::activations::value(layer.activation, acc);
        }
        std::vector<float> actual(out_size, -1.0F);
        const MutableTypedTensorView out { edgeist::ByteSpan(reinterpret_cast<std::byte*>(actual.data()), actual.size() * sizeof(float)),
            NumericDataType::Float32, actual.size(), 1.0F };
        EXPECT_OK(layers::LinearLayer::forward(layer.input.view(), layer.weights.view(), float_view(layer.bias), out, in, out_size, layer.activation,
            scales_of(layer.scales)));
        expect_same_bits(actual, expected, "linear float path trial " + std::to_string(trial));
    }
    // Scales are for int8 weights, and there are one or one per output channel of them.
    QTensor x;
    x.q.assign(4, 1);
    QTensor y = x;
    const std::vector<float> float_weights(8, 0.5F);
    const std::vector<float> bias(2, 0.0F);
    const std::vector<float> one { 0.5F };
    const std::vector<float> three { 0.5F, 0.25F, 0.125F };
    const std::vector<float> negative { 0.5F, -0.25F };
    QTensor w;
    w.q.assign(8, 1);
    y.q.assign(2, 0);
    EXPECT_CODE(layers::LinearLayer::forward(x.view(), float_view(float_weights), float_view(bias), y.mutable_view(), 4, 2, ActivationKind::None, scales_of(one)),
        ErrorCode::InvalidArgument);
    EXPECT_CODE(layers::LinearLayer::forward(x.view(), w.view(), float_view(bias), y.mutable_view(), 4, 2, ActivationKind::None, scales_of(three)),
        ErrorCode::InvalidArgument);
    EXPECT_CODE(layers::LinearLayer::forward(x.view(), w.view(), float_view(bias), y.mutable_view(), 4, 2, ActivationKind::None, scales_of(negative)),
        ErrorCode::NumericError);
    EXPECT_CODE(layers::LinearLayer::forward(x.view(), w.view(), float_view(bias), y.mutable_view(), 4, 2, ActivationKind::None, layers::WeightScales { nullptr, 1 }),
        ErrorCode::NullPointer);
    EXPECT_OK(layers::LinearLayer::forward(x.view(), w.view(), float_view(bias), y.mutable_view(), 4, 2, ActivationKind::None, scales_of(one)));
    layers::Conv2DParams p;
    p.channels_in = 4;
    p.channels_out = 2;
    EXPECT_CODE(layers::Conv2DLayer::forward(x.view(), w.view(), float_view(bias), y.mutable_view(), p, scales_of(three)), ErrorCode::InvalidArgument);
    EXPECT_CODE(layers::Conv2DLayer::forward(x.view(), float_view(float_weights), float_view(bias), y.mutable_view(), p, scales_of(one)),
        ErrorCode::InvalidArgument);
    EXPECT_OK(layers::Conv2DLayer::forward(x.view(), w.view(), float_view(bias), y.mutable_view(), p, scales_of(one)));
}

// The backward passes read int8 tensors as real numbers: inputs with their zero point, weights
// with the scale of their channel. Gradients of weights and bias are computed independently.
void test_backward_against_plain_loops()
{
    Rng rng(704);
    const float untouched = 12345.0F;
    for (int trial = 0; trial < 300; ++trial) {
        const auto shape = random_conv_shape(rng, trial % 3);
        const auto layer = random_weighted_layer(rng, shape.input_elements, shape.weight_elements, shape.params.channels_out, shape.output_elements);
        const auto& p = shape.params;
        const auto grad_output = random_floats(rng, shape.output_elements);
        const layers::ParameterGradients which { rng.chance(60), rng.chance(60) };
        const bool accumulate = rng.chance(50);
        std::vector<float> grad_input(shape.input_elements, untouched);
        std::vector<float> grad_weights = random_floats(rng, shape.weight_elements);
        std::vector<float> grad_bias = random_floats(rng, p.channels_out);
        std::vector<float> expected_input(shape.input_elements, 0.0F);
        auto expected_weights = grad_weights;
        auto expected_bias = grad_bias;
        if (!accumulate && which.weights) {
            std::fill(expected_weights.begin(), expected_weights.end(), 0.0F);
        }
        if (!accumulate && which.bias) {
            std::fill(expected_bias.begin(), expected_bias.end(), 0.0F);
        }
        for_each_conv_tap(
            p,
            [&](std::size_t out, std::uint32_t oc) {
                if (which.bias) {
                    expected_bias[oc] += grad_output[out];
                }
            },
            [&](std::size_t out, std::uint32_t oc, std::size_t xi, std::size_t wi) {
                const float go = grad_output[out];
                if (which.weights) {
                    expected_weights[wi] += go * layer.input.real(xi);
                }
                expected_input[xi] += go * (static_cast<float>(layer.weights.q[wi]) * layer.weight_scale(oc));
            });
        EXPECT_OK(layers::Conv2DLayer::backward(layer.input.view(), ConstSpan<float>(grad_output), layer.weights.view(), Span<float>(grad_input),
            which.weights ? Span<float>(grad_weights) : Span<float>(), which.bias ? Span<float>(grad_bias) : Span<float>(), p, accumulate, which,
            scales_of(layer.scales)));
        const std::string what = "conv backward trial " + std::to_string(trial);
        expect_same_bits(grad_input, expected_input, what + " input");
        expect_same_bits(grad_weights, expected_weights, what + " weights");
        expect_same_bits(grad_bias, expected_bias, what + " bias");
    }
    for (int trial = 0; trial < 300; ++trial) {
        const std::uint32_t in = rng.range(1, 10);
        const std::uint32_t out = rng.range(1, 8);
        const auto layer = random_weighted_layer(rng, in, static_cast<std::size_t>(in) * out, out, out);
        const auto grad_output = random_floats(rng, out);
        const layers::ParameterGradients which { rng.chance(60), rng.chance(60) };
        const bool accumulate = rng.chance(50);
        std::vector<float> grad_input(in, untouched);
        std::vector<float> grad_weights = random_floats(rng, static_cast<std::size_t>(in) * out);
        std::vector<float> grad_bias = random_floats(rng, out);
        std::vector<float> expected_input(in, 0.0F);
        auto expected_weights = grad_weights;
        auto expected_bias = grad_bias;
        if (!accumulate && which.weights) {
            std::fill(expected_weights.begin(), expected_weights.end(), 0.0F);
        }
        if (!accumulate && which.bias) {
            std::fill(expected_bias.begin(), expected_bias.end(), 0.0F);
        }
        for (std::uint32_t o = 0; o < out; ++o) {
            if (which.bias) {
                expected_bias[o] += grad_output[o];
            }
            for (std::uint32_t i = 0; i < in; ++i) {
                const std::size_t wi = static_cast<std::size_t>(o) * in + i;
                if (which.weights) {
                    expected_weights[wi] += grad_output[o] * layer.input.real(i);
                }
                expected_input[i] += grad_output[o] * (static_cast<float>(layer.weights.q[wi]) * layer.weight_scale(o));
            }
        }
        EXPECT_OK(layers::LinearLayer::backward(layer.input.view(), ConstSpan<float>(grad_output), layer.weights.view(), Span<float>(grad_input),
            which.weights ? Span<float>(grad_weights) : Span<float>(), which.bias ? Span<float>(grad_bias) : Span<float>(), in, out, accumulate, which,
            scales_of(layer.scales)));
        const std::string what = "linear backward trial " + std::to_string(trial);
        expect_same_bits(grad_input, expected_input, what + " input");
        expect_same_bits(grad_weights, expected_weights, what + " weights");
        expect_same_bits(grad_bias, expected_bias, what + " bias");
    }
    // A gradient that is asked for needs its span.
    QTensor x;
    x.q.assign(3, 1);
    QTensor w;
    w.q.assign(6, 1);
    const std::vector<float> g(2, 1.0F);
    std::vector<float> gi(3, 0.0F);
    std::vector<float> gw(6, 0.0F);
    std::vector<float> gb(2, 0.0F);
    EXPECT_CODE(layers::LinearLayer::backward(x.view(), ConstSpan<float>(g), w.view(), Span<float>(gi), Span<float>(), Span<float>(gb), 3, 2, true,
                    layers::ParameterGradients { true, true }),
        ErrorCode::BufferTooSmall);
    EXPECT_CODE(layers::LinearLayer::backward(x.view(), ConstSpan<float>(g), w.view(), Span<float>(gi), Span<float>(gw), Span<float>(), 3, 2, true,
                    layers::ParameterGradients { false, true }),
        ErrorCode::BufferTooSmall);
    EXPECT_OK(layers::LinearLayer::backward(x.view(), ConstSpan<float>(g), w.view(), Span<float>(gi), Span<float>(), Span<float>(), 3, 2, true,
        layers::ParameterGradients::none()));
}

// --- The layers without weights against plain loops ---------------------------------------------------------

// All 256 stored values through every activation, with input and output sharing scale and zero
// point (ReLU and ReLU6 then stay on the integer grid) and with different ones.
void test_activations_against_plain_loops()
{
    QTensor input;
    for (int q = -128; q <= 127; ++q) {
        input.q.push_back(static_cast<std::int8_t>(q));
    }
    std::size_t checked = 0;
    for (const float scale : kTensorScales) {
        for (const int zero_point : { -128, -100, -20, 0, 5, 77, 127 }) {
            input.scale = scale;
            input.zero_point = zero_point;
            for (const float out_scale : { scale, 6.0F / 255.0F, 0.02F }) {
                for (const int out_zero : { zero_point, -128, 9 }) {
                    for (const auto kind : kActivations) {
                        QTensor output;
                        output.q.assign(256, std::int8_t { 99 });
                        output.scale = out_scale;
                        output.zero_point = out_zero;
                        std::vector<std::int8_t> expected(256);
                        for (std::size_t i = 0; i < 256U; ++i) {
                            expected[i] = ref_quantize(edgeist::activations::value(kind, input.real(i)), out_scale, out_zero);
                        }
                        EXPECT_OK(layers::ActivationLayer::forward(kind, input.view(), output.mutable_view()));
                        expect_same_q(output.q, expected,
                            "activation " + std::to_string(static_cast<int>(kind)) + " scale " + std::to_string(scale) + " zero point "
                                + std::to_string(zero_point) + " -> " + std::to_string(out_scale) + ", " + std::to_string(out_zero));
                        ++checked;
                    }
                }
            }
        }
    }
    // The derivative is taken at the real value of the stored tensor.
    input.scale = 0.05F;
    input.zero_point = -20;
    const std::vector<float> ones(256, 1.0F);
    std::vector<float> slopes(256, 0.0F);
    EXPECT_OK(layers::ActivationLayer::backward(ActivationKind::ReLU6, input.view(), ConstSpan<float>(ones), Span<float>(slopes)));
    for (int q = -128; q <= 127; ++q) {
        const float real = ref_real(static_cast<std::int8_t>(q), 0.05F, -20);
        EXPECT_EQ(slopes[static_cast<std::size_t>(q + 128)], (real > 0.0F && real < 6.0F) ? 1.0F : 0.0F);
    }
    std::cout << "  " << checked << " activation tensors\n";
}

void test_pooling_against_plain_loops()
{
    Rng rng(705);
    for (int trial = 0; trial < 300; ++trial) {
        layers::Pool2DParams p;
        p.channels = rng.range(1, 3);
        p.input_h = rng.range(1, 7);
        p.input_w = rng.range(1, 7);
        p.kernel_h = rng.range(1, 3);
        p.kernel_w = rng.range(1, 3);
        p.pad_h = rng.range(0, 2);
        p.pad_w = rng.range(0, 2);
        p.stride_h = rng.range(1, 2);
        p.stride_w = rng.range(1, 2);
        if (p.input_h + 2U * p.pad_h < p.kernel_h || p.input_w + 2U * p.pad_w < p.kernel_w) {
            continue;
        }
        p.output_h = (p.input_h + 2U * p.pad_h - p.kernel_h) / p.stride_h + 1U;
        p.output_w = (p.input_w + 2U * p.pad_w - p.kernel_w) / p.stride_w + 1U;
        const auto input = random_tensor(rng, static_cast<std::size_t>(p.channels) * p.input_h * p.input_w);
        auto output = empty_like(rng, static_cast<std::size_t>(p.channels) * p.output_h * p.output_w);
        if (rng.chance(50)) { // the usual case: pooling keeps scale and zero point and only selects values
            output.scale = input.scale;
            output.zero_point = input.zero_point;
        }
        std::vector<std::int8_t> expected;
        std::vector<std::uint32_t> expected_argmax;
        for (std::uint32_t c = 0; c < p.channels; ++c) {
            for (std::uint32_t oy = 0; oy < p.output_h; ++oy) {
                for (std::uint32_t ox = 0; ox < p.output_w; ++ox) {
                    bool any = false;
                    float best = 0.0F;
                    std::uint32_t best_index = 0;
                    for (std::uint32_t ky = 0; ky < p.kernel_h; ++ky) {
                        for (std::uint32_t kx = 0; kx < p.kernel_w; ++kx) {
                            const int iy = static_cast<int>(oy * p.stride_h + ky) - static_cast<int>(p.pad_h);
                            const int ix = static_cast<int>(ox * p.stride_w + kx) - static_cast<int>(p.pad_w);
                            if (iy < 0 || ix < 0 || iy >= static_cast<int>(p.input_h) || ix >= static_cast<int>(p.input_w)) {
                                continue; // a padded position never wins
                            }
                            const auto index = (c * p.input_h + static_cast<std::uint32_t>(iy)) * p.input_w + static_cast<std::uint32_t>(ix);
                            if (!any || input.real(index) > best) {
                                any = true;
                                best = input.real(index);
                                best_index = index;
                            }
                        }
                    }
                    // A window that lies in the padding altogether is the real number 0.
                    expected.push_back(any ? ref_quantize(best, output.scale, output.zero_point) : static_cast<std::int8_t>(output.zero_point));
                    expected_argmax.push_back(best_index);
                }
            }
        }
        std::vector<std::uint32_t> argmax(output.q.size(), 0U);
        EXPECT_OK(layers::MaxPool2DLayer::forward(input.view(), output.mutable_view(), Span<std::uint32_t>(argmax), p));
        expect_same_q(output.q, expected, "max pool trial " + std::to_string(trial));
        EXPECT_TRUE(argmax == expected_argmax);
        if (output.scale == input.scale && output.zero_point == input.zero_point) {
            for (std::size_t i = 0; i < expected.size(); ++i) { // selected values are copied, not changed
                EXPECT_TRUE(expected_argmax[i] >= input.q.size() || expected[i] == input.q[expected_argmax[i]] || expected[i] == output.zero_point);
            }
        }
    }
    const auto first = [](std::uint32_t o, std::uint32_t out, std::uint32_t in) { return (o * in) / out; };
    const auto last = [](std::uint32_t o, std::uint32_t out, std::uint32_t in) { return ((o + 1U) * in + out - 1U) / out; };
    for (int trial = 0; trial < 200; ++trial) {
        const std::uint32_t channels = rng.range(1, 3);
        const std::uint32_t h = rng.range(1, 6);
        const std::uint32_t w = rng.range(1, 6);
        const std::uint32_t oh = rng.range(1, h);
        const std::uint32_t ow = rng.range(1, w);
        const auto input = random_tensor(rng, static_cast<std::size_t>(channels) * h * w);
        auto output = empty_like(rng, static_cast<std::size_t>(channels) * oh * ow);
        std::vector<std::int8_t> expected;
        for (std::uint32_t c = 0; c < channels; ++c) {
            for (std::uint32_t oy = 0; oy < oh; ++oy) {
                for (std::uint32_t ox = 0; ox < ow; ++ox) {
                    float sum = 0.0F;
                    for (std::uint32_t iy = first(oy, oh, h); iy < last(oy, oh, h); ++iy) {
                        for (std::uint32_t ix = first(ox, ow, w); ix < last(ox, ow, w); ++ix) {
                            sum += input.real((c * h + iy) * w + ix);
                        }
                    }
                    const auto count = static_cast<float>((last(oy, oh, h) - first(oy, oh, h)) * (last(ox, ow, w) - first(ox, ow, w)));
                    expected.push_back(ref_quantize(sum / count, output.scale, output.zero_point));
                }
            }
        }
        EXPECT_OK(layers::AdaptiveAvgPool2DLayer::forward(input.view(), output.mutable_view(), channels, h, w, oh, ow));
        expect_same_q(output.q, expected, "average pool 2d trial " + std::to_string(trial));

        const auto line = random_tensor(rng, static_cast<std::size_t>(channels) * w);
        auto pooled = empty_like(rng, static_cast<std::size_t>(channels) * ow);
        expected.clear();
        for (std::uint32_t c = 0; c < channels; ++c) {
            for (std::uint32_t ox = 0; ox < ow; ++ox) {
                float sum = 0.0F;
                for (std::uint32_t ix = first(ox, ow, w); ix < last(ox, ow, w); ++ix) {
                    sum += line.real(c * w + ix);
                }
                expected.push_back(ref_quantize(sum / static_cast<float>(last(ox, ow, w) - first(ox, ow, w)), pooled.scale, pooled.zero_point));
            }
        }
        EXPECT_OK(layers::AdaptiveAvgPool1DLayer::forward(line.view(), pooled.mutable_view(), channels, w, ow));
        expect_same_q(pooled.q, expected, "average pool 1d trial " + std::to_string(trial));
    }
}

void test_other_layers_against_plain_loops()
{
    Rng rng(706);
    for (int trial = 0; trial < 300; ++trial) {
        const std::size_t n = rng.range(1, 20);
        const auto a = random_tensor(rng, n);
        const auto b = random_tensor(rng, n);
        const std::string what = " trial " + std::to_string(trial);

        // Add: two inputs with their own scales and zero points.
        auto sum = empty_like(rng, n);
        const auto activation = rng.pick(kActivations);
        std::vector<std::int8_t> expected(n);
        for (std::size_t i = 0; i < n; ++i) {
            expected[i] = ref_quantize(edgeist::activations::value(activation, a.real(i) + b.real(i)), sum.scale, sum.zero_point);
        }
        EXPECT_OK(layers::AddLayer::forward(a.view(), b.view(), sum.mutable_view(), activation));
        expect_same_q(sum.q, expected, "add" + what);

        // Flatten and Dropout (inference): a copy when the tensors agree, a conversion otherwise.
        for (const bool same : { true, false }) {
            auto out = empty_like(rng, n);
            if (same) {
                out.scale = a.scale;
                out.zero_point = a.zero_point;
            }
            for (std::size_t i = 0; i < n; ++i) {
                expected[i] = same ? a.q[i] : ref_quantize(a.real(i), out.scale, out.zero_point);
            }
            EXPECT_OK(layers::FlattenLayer::forward(a.view(), out.mutable_view()));
            expect_same_q(out.q, expected, "flatten" + what);
            std::fill(out.q.begin(), out.q.end(), std::int8_t { 99 });
            EXPECT_OK(layers::DropoutLayer::forward_inference(a.view(), out.mutable_view()));
            expect_same_q(out.q, expected, "dropout" + what);
        }
        // The same scale with another zero point is not a copy.
        auto shifted = empty_like(rng, n);
        shifted.scale = a.scale;
        shifted.zero_point = a.zero_point == 127 ? 126 : a.zero_point + 1;
        for (std::size_t i = 0; i < n; ++i) {
            expected[i] = ref_quantize(a.real(i), shifted.scale, shifted.zero_point);
        }
        EXPECT_OK(layers::FlattenLayer::forward(a.view(), shifted.mutable_view()));
        expect_same_q(shifted.q, expected, "flatten to another zero point" + what);

        // Dropout in training: a dropped element is the real number 0, i.e. the zero point.
        auto dropped = empty_like(rng, n);
        std::vector<std::uint8_t> mask(n, 2U);
        std::uint32_t state = 77U + static_cast<std::uint32_t>(trial);
        EXPECT_OK(layers::DropoutLayer::forward_training(a.view(), dropped.mutable_view(), Span<std::uint8_t>(mask), 0.5F, state));
        for (std::size_t i = 0; i < n; ++i) {
            expected[i] = mask[i] != 0U ? ref_quantize(a.real(i) * 2.0F, dropped.scale, dropped.zero_point) : static_cast<std::int8_t>(dropped.zero_point);
        }
        expect_same_q(dropped.q, expected, "dropout training" + what);

        // Softmax.
        auto probabilities = empty_like(rng, n);
        float top = -std::numeric_limits<float>::infinity();
        for (std::size_t i = 0; i < n; ++i) {
            top = std::max(top, a.real(i));
        }
        float total = 0.0F;
        for (std::size_t i = 0; i < n; ++i) {
            total += edgeist::math::exp(a.real(i) - top);
        }
        for (std::size_t i = 0; i < n; ++i) {
            expected[i] = ref_quantize(edgeist::math::exp(a.real(i) - top) / total, probabilities.scale, probabilities.zero_point);
        }
        EXPECT_OK(layers::SoftmaxLayer::forward(a.view(), probabilities.mutable_view()));
        expect_same_q(probabilities.q, expected, "softmax" + what);

        // BatchNorm: int8 parameters without a zero point, input and output with one.
        const std::size_t channels = rng.range(1, 4);
        const std::size_t per_channel = rng.range(1, 5);
        const auto x = random_tensor(rng, channels * per_channel);
        auto y = empty_like(rng, channels * per_channel);
        const auto gamma = random_tensor(rng, channels, false);
        const auto beta = random_tensor(rng, channels, false);
        const auto mean = random_tensor(rng, channels, false);
        auto variance = random_tensor(rng, channels, false);
        for (auto& v : variance.q) {
            v = static_cast<std::int8_t>(std::abs(static_cast<int>(v) % 100) + 1);
        }
        expected.assign(channels * per_channel, 0);
        for (std::size_t c = 0; c < channels; ++c) {
            const float inv = 1.0F / std::sqrt(variance.real(c) + 1.0e-5F);
            for (std::size_t s = 0; s < per_channel; ++s) {
                expected[c * per_channel + s] = ref_quantize((x.real(c * per_channel + s) - mean.real(c)) * inv * gamma.real(c) + beta.real(c), y.scale, y.zero_point);
            }
        }
        EXPECT_OK(layers::BatchNormLayer::forward(x.view(), gamma.view(), beta.view(), mean.view(), variance.view(), y.mutable_view(), 1.0e-5F));
        expect_same_q(y.q, expected, "batch norm" + what);
    }
}

// --- Golden models --------------------------------------------------------------------------------------

struct QuantModel {
    BuiltModel built;
    std::vector<TensorQuant> tensors; // tensor 0 is the model input
    std::vector<std::size_t> layer_elements;
};

// The model of a golden case: the layers as given here, the quantisation parameters as the case prints them.
auto build_golden_model(std::vector<LayerSpec> spec, const GoldenMap& golden, int padded_pool = -1) -> QuantModel
{
    QuantModel model;
    BuildOptions options;
    options.encoding = DataEncodingId::Int8;
    model.tensors = apply_golden_quant(spec, options, require_key(golden, "quant"), require_key(golden, "wscales"));
    model.built = build_model(spec, options);
    if (padded_pool >= 0) {
        set_maxpool_padding(model.built, static_cast<std::size_t>(padded_pool), 1);
    }
    for (const auto& layer : parse_built(model.built).layers) {
        std::size_t elements = 0;
        EXPECT_OK(layer.output_elements(elements));
        model.layer_elements.push_back(elements);
    }
    return model;
}

// The int8 values of a golden trace for one sample, as the real numbers the runtime's trace holds.
auto decoded_trace(const QuantModel& model, const std::vector<double>& trace_q, std::size_t sample, std::vector<float>* output = nullptr) -> std::vector<float>
{
    std::size_t per_sample = 0;
    for (const auto elements : model.layer_elements) {
        per_sample += elements;
    }
    std::vector<float> values;
    if ((sample + 1U) * per_sample > trace_q.size()) {
        fail("golden trace holds the sample", __FILE__, __LINE__, std::to_string(trace_q.size()) + " values, " + std::to_string(per_sample) + " per sample");
        return values;
    }
    std::size_t cursor = sample * per_sample;
    for (std::size_t layer = 0; layer < model.layer_elements.size(); ++layer) {
        const auto& quant = model.tensors[layer + 1U];
        for (std::size_t i = 0; i < model.layer_elements[layer]; ++i) {
            values.push_back(static_cast<float>(static_cast<int>(trace_q[cursor++]) - quant.zero_point) * quant.scale);
        }
    }
    if (output != nullptr) {
        output->assign(values.end() - static_cast<std::ptrdiff_t>(model.layer_elements.back()), values.end());
    }
    return values;
}

auto scaled_inputs(std::size_t count, std::size_t sample, float factor) -> std::vector<float>
{
    auto input = exact_inputs(count, sample);
    for (auto& value : input) {
        value *= factor;
    }
    return input;
}

// Starts of the partitions for every valid cut, and for all valid cuts at once.
auto all_valid_splits(const BuiltModel& built) -> std::vector<std::vector<std::uint32_t>>
{
    const auto info = parse_built(built);
    std::vector<std::uint32_t> cuts(info.layers.size(), 0U);
    std::size_t count = 0;
    EXPECT_OK(edgeist::valid_partition_cuts(info, Span<std::uint32_t>(cuts), count));
    cuts.resize(count);
    std::vector<std::vector<std::uint32_t>> splits;
    for (const auto cut : cuts) {
        splits.push_back({ 0U, cut });
    }
    std::vector<std::uint32_t> every { 0U };
    every.insert(every.end(), cuts.begin(), cuts.end());
    splits.push_back(every);
    return splits;
}

// Runs the samples of a golden inference case: every layer output and the model output are the
// golden int8 values, and every partition of the model computes the same output.
void expect_golden_inference(const std::string& name, const QuantModel& model, const GoldenMap& golden, const std::string& prefix, std::size_t samples)
{
    const auto& trace_q = require_key(golden, prefix + "trace");
    const auto& input_q = require_key(golden, prefix + "input_q");
    const auto& outputs = require_key(golden, prefix + "output");
    const auto factor = static_cast<float>(require_key(golden, prefix + "input_factor").at(0));
    const auto splits = all_valid_splits(model.built);
    for (std::size_t sample = 0; sample < samples; ++sample) {
        const std::string what = name + " " + prefix + "sample " + std::to_string(sample);
        const auto input = scaled_inputs(model.built.input_elements, sample, factor);
        for (std::size_t i = 0; i < input.size(); ++i) {
            EXPECT_EQ(static_cast<int>(edgeist::quantize_int8(input[i], model.tensors[0].scale, model.tensors[0].zero_point)),
                static_cast<int>(input_q.at(sample * input.size() + i)));
        }
        const auto run = run_model(model.built, int8_config(), input);
        EXPECT_OK(run.status);
        std::vector<float> expected_output;
        expect_same_bits(run.trace, decoded_trace(model, trace_q, sample, &expected_output), what + " trace");
        expect_same_bits(run.output, expected_output, what + " output");
        for (std::size_t i = 0; i < run.output.size(); ++i) {
            EXPECT_NEAR(run.output[i], outputs.at(sample * run.output.size() + i), 1.0e-7);
        }
        for (const auto& starts : splits) {
            expect_same_bits(run_partitioned_inference(model.built, int8_config(), starts, input), run.output,
                what + " in " + std::to_string(starts.size()) + " partitions, second at layer " + std::to_string(starts.size() > 1U ? starts[1] : 0U));
        }
    }
    EXPECT_TRUE(splits.size() >= 2U);
}

auto mobile_spec() -> std::vector<LayerSpec>
{
    return { conv2d(2, 4, 7, 6, 3, 1, 2).fused(ActivationKind::ReLU6), conv2d(4, 4, 4, 3, 3, 1, 1).grouped(4).fused(ActivationKind::ReLU6),
        conv2d(4, 6, 4, 3, 1, 0, 1).fused(ActivationKind::ReLU6), maxpool2d(6, 4, 3, 3, 2), adaptive_avgpool2d(6, 2, 2, 1, 1), flatten(6),
        dropout(6, 0.25F), linear(6, 3), softmax(3) };
}

auto activation_spec() -> std::vector<LayerSpec>
{
    return { linear(6, 8), relu(8), relu6(8), linear(8, 8), relu6(8), relu(8), batchnorm1d(8), hard_swish(8), flatten(8),
        linear(8, 6).fused(ActivationKind::HardSigmoid), dropout(6, 0.5F), hard_sigmoid(6), adaptive_avgpool1d(2, 3, 2), linear(4, 4), tanh_layer(4),
        linear(4, 4), sigmoid(4) };
}

auto residual_spec() -> std::vector<LayerSpec>
{
    return { conv2d(2, 4, 4, 4, 3, 1, 1), conv2d(4, 8, 4, 4, 1, 0, 1).fused(ActivationKind::ReLU6), conv2d(8, 4, 4, 4, 3, 1, 1).grouped(4),
        add(64, 0, 2, 4).fused(ActivationKind::ReLU), add(64, 3, 3, 4), flatten(64), linear(64, 3) };
}

auto partial_spec() -> std::vector<LayerSpec>
{
    return { linear(5, 6), relu(6), linear(6, 6).fused(ActivationKind::ReLU6).bias_as(DataEncodingId::Float32), linear(6, 4), relu(4), linear(4, 3) };
}

auto saturation_spec() -> std::vector<LayerSpec>
{
    return { conv2d(2, 4, 5, 5, 3, 1, 1), relu6(100), relu6(100).after({ 0 }), add(100, 1, 2, 4),
        conv2d(4, 4, 5, 5, 3, 1, 1).grouped(2).fused(ActivationKind::ReLU6), flatten(100), linear(100, 4) };
}

auto u8_spec() -> std::vector<LayerSpec>
{
    return { conv2d(1, 3, 6, 6, 3, 1, 2).fused(ActivationKind::ReLU), maxpool2d(3, 3, 3, 2, 1), flatten(12), linear(12, 4) };
}

void test_golden_mobilenet_block()
{
    const auto golden = run_python_case("quant_mobilenet");
    const auto model = build_golden_model(mobile_spec(), golden, 3);
    const auto info = parse_built(model.built);
    EXPECT_EQ(info.layers[0].weight_scale_count, 4U); // per channel
    EXPECT_EQ(info.layers[2].weight_scale_count, 1U); // per layer
    EXPECT_TRUE(info.layers[0].bias_encoding == DataEncodingId::Float32 && info.layers[0].data_encoding == DataEncodingId::Int8);
    EXPECT_EQ(info.layers[3].kernel[2], 1U); // the max pooling is padded
    EXPECT_TRUE(info.input_scale > 0.0F && info.input_zero_point == 7);
    expect_golden_inference("mobilenet", model, golden, "", 3);
    expect_golden_inference("mobilenet", model, golden, "wide_", 2);
}

void test_golden_activation_layers()
{
    const auto golden = run_python_case("quant_activations");
    expect_golden_inference("activations", build_golden_model(activation_spec(), golden), golden, "", 3);
}

void test_golden_residual_block()
{
    const auto golden = run_python_case("quant_residual");
    const auto model = build_golden_model(residual_spec(), golden);
    expect_golden_inference("residual", model, golden, "", 3);
    // The block cannot be cut: the Add reads the output of layer 0.
    const auto info = parse_built(model.built);
    EXPECT_TRUE(!edgeist::is_valid_partition_cut(info, 2) && edgeist::is_valid_partition_cut(info, 1) && edgeist::is_valid_partition_cut(info, 4));
}

void test_golden_partial_scales()
{
    const auto golden = run_python_case("quant_partial");
    const auto model = build_golden_model(partial_spec(), golden);
    const auto info = parse_built(model.built);
    EXPECT_EQ(info.input_scale, 0.0F);
    EXPECT_TRUE(info.layers[0].output_scale > 0.0F && info.layers[1].output_scale == 0.0F && info.layers[5].output_scale == 0.0F);
    EXPECT_TRUE(info.layers[0].weight_scale_count == 0U && info.layers[3].weight_scale_count == 1U);
    EXPECT_TRUE(info.layers[0].bias_encoding == DataEncodingId::Int8 && info.layers[2].bias_encoding == DataEncodingId::Float32);
    expect_golden_inference("partial", model, golden, "", 3);
}

void test_golden_saturation()
{
    const auto golden = run_python_case("quant_saturation");
    expect_golden_inference("saturation", build_golden_model(saturation_spec(), golden), golden, "", 3);
}

// --- inference_u8 -------------------------------------------------------------------------------------------

void test_inference_u8()
{
    const auto golden = run_python_case("quant_inference_u8");
    const auto model = build_golden_model(u8_spec(), golden);
    const auto& pixels = require_key(golden, "pixels");
    const auto& trace_q = require_key(golden, "trace");
    const std::size_t n = model.built.input_elements;
    EXPECT_EQ(pixels.size(), 3U * n);
    const float input_scale = model.tensors[0].scale;
    EXPECT_EQ(model.tensors[0].zero_point, -128);
    for (std::size_t sample = 0; sample < 3U; ++sample) {
        std::vector<std::uint8_t> bytes(n);
        std::vector<float> as_float(n);
        for (std::size_t i = 0; i < n; ++i) {
            bytes[i] = static_cast<std::uint8_t>(pixels[sample * n + i]);
            as_float[i] = static_cast<float>(bytes[i]) * input_scale;
        }
        const std::string what = "inference_u8 sample " + std::to_string(sample);
        const auto u8 = run_model(model.built, int8_config(), {}, &bytes);
        EXPECT_OK(u8.status);
        std::vector<float> expected_output;
        expect_same_bits(u8.trace, decoded_trace(model, trace_q, sample, &expected_output), what + " trace");
        expect_same_bits(u8.output, expected_output, what + " output");
        // The same as inference() on pixel * inputScale, exactly.
        const auto floats = run_model(model.built, int8_config(), as_float);
        EXPECT_OK(floats.status);
        expect_same_bits(u8.trace, floats.trace, what + " against inference()");
        expect_same_bits(u8.output, floats.output, what + " output against inference()");
    }

    // Every pixel value, for several input scales and zero points: the float input pixel * scale stores pixel + zero point.
    for (const float scale : { 1.0F / 255.0F, 1.0F / 256.0F, 0.0235294122F, 1.0F, 0.007F }) {
        for (const int zero_point : { -128, -100, 0, 20 }) {
            for (int pixel = 0; pixel <= 255; ++pixel) {
                EXPECT_EQ(static_cast<int>(edgeist::quantize_int8(static_cast<float>(pixel) * scale, scale, zero_point)), std::clamp(pixel + zero_point, -128, 127));
            }
        }
    }
    // A zero point that pushes pixels out of the int8 range: both calls clamp alike.
    {
        BuildOptions options;
        options.encoding = DataEncodingId::Int8;
        options.input_scale = 0.01F;
        options.input_zero_point = -20;
        const auto built = build_model({ linear(6, 4).scales({ 0.01F }).bias_as(DataEncodingId::Float32).quant(0.05F, 3) }, options);
        const std::vector<std::uint8_t> bytes { 0, 19, 20, 147, 148, 255 };
        std::vector<float> as_float;
        for (const auto byte : bytes) {
            as_float.push_back(static_cast<float>(byte) * 0.01F);
        }
        const auto u8 = run_model(built, int8_config(), {}, &bytes);
        const auto floats = run_model(built, int8_config(), as_float);
        EXPECT_OK(u8.status);
        expect_same_bits(u8.output, floats.output, "clamped pixels");
    }

    // What the call needs.
    auto trainable = model.built.trainable;
    std::vector<std::byte> scratch(1U << 16U);
    edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
    edgeist::SramStorage storage { edgeist::ByteSpan(trainable.data(), trainable.size()) };
    const edgeist::ModelView view { model_span(model.built), edgeist::ConstByteSpan(trainable.data(), trainable.size()) };
    std::vector<std::uint8_t> bytes(n, 7U);
    std::vector<float> output(model.built.output_elements, 0.0F);
    edgeist::ModelRuntime runtime;
    EXPECT_CODE(runtime.inference_u8(ConstSpan<std::uint8_t>(bytes), Span<float>(output)), ErrorCode::NotInitialized);
    EXPECT_OK(runtime.init(view, storage, arena, int8_config()));
    EXPECT_OK(runtime.inference_u8(ConstSpan<std::uint8_t>(bytes), Span<float>(output)));
    EXPECT_CODE(runtime.inference_u8(ConstSpan<std::uint8_t>(bytes.data(), n - 1U), Span<float>(output)), ErrorCode::BufferTooSmall);
    EXPECT_CODE(runtime.inference_u8(ConstSpan<std::uint8_t>(), Span<float>(output)), ErrorCode::BufferTooSmall);
    EXPECT_CODE(runtime.inference_u8(ConstSpan<std::uint8_t>(bytes), Span<float>(output.data(), 1)), ErrorCode::BufferTooSmall);
    edgeist::ModelRuntime part;
    EXPECT_OK(part.init(view, storage, arena, int8_config(), edgeist::PartitionConfig { 0, 2 }));
    const auto partition_status = part.inference_u8(ConstSpan<std::uint8_t>(bytes), Span<float>(output));
    EXPECT_CODE(partition_status, ErrorCode::InvalidArgument);
    // A model without an input scale, and a runtime that does not execute in int8.
    BuildOptions int8_options;
    int8_options.encoding = DataEncodingId::Int8;
    const auto no_scale = build_model({ linear(6, 4), relu(4) }, int8_options);
    auto no_scale_trainable = no_scale.trainable;
    edgeist::SramStorage no_scale_storage { edgeist::ByteSpan(no_scale_trainable.data(), no_scale_trainable.size()) };
    edgeist::ModelRuntime plain;
    EXPECT_OK(plain.init(edgeist::ModelView { model_span(no_scale), edgeist::ConstByteSpan(no_scale_trainable.data(), no_scale_trainable.size()) },
        no_scale_storage, arena, int8_config()));
    std::vector<float> small(4, 0.0F);
    const auto no_scale_status = plain.inference_u8(ConstSpan<std::uint8_t>(bytes.data(), 6), Span<float>(small));
    EXPECT_CODE(no_scale_status, ErrorCode::InvalidArgument);
    EXPECT_TRUE(std::string(no_scale_status.message).find("input scale") != std::string::npos);
    BuildOptions float_options;
    float_options.input_scale = 1.0F / 255.0F;
    float_options.input_zero_point = -128;
    const auto float_model = build_model({ linear(6, 4), relu(4) }, float_options);
    auto float_trainable = float_model.trainable;
    edgeist::SramStorage float_storage { edgeist::ByteSpan(float_trainable.data(), float_trainable.size()) };
    edgeist::ModelRuntime fp32;
    edgeist::TrainingConfig fp32_config;
    EXPECT_OK(fp32.init(edgeist::ModelView { model_span(float_model), edgeist::ConstByteSpan(float_trainable.data(), float_trainable.size()) },
        float_storage, arena, fp32_config));
    const auto fp32_status = fp32.inference_u8(ConstSpan<std::uint8_t>(bytes.data(), 6), Span<float>(small));
    EXPECT_CODE(fp32_status, ErrorCode::InvalidArgument);
    EXPECT_TRUE(std::string(fp32_status.message).find("int8") != std::string::npos);
    // In fp32 the scales of the model are not looked at: the model computes what it computes without them.
    const auto input = exact_inputs(6, 1);
    const auto with_scale = run_model(float_model, fp32_config, input);
    const auto without_scale = run_model(build_model({ linear(6, 4), relu(4) }), fp32_config, input);
    EXPECT_OK(with_scale.status);
    expect_same_bits(with_scale.output, without_scale.output, "fp32 model with an input scale");
}

// --- Models without scales ----------------------------------------------------------------------------------

struct InferenceDigest {
    const char* name;
    unsigned encoding;
    std::uint64_t digest;
};

// Recorded with the runtime of commit 90ee100, before quantisation from the model and frozen
// blocks were implemented (tests/quantisation_legacy_cases.hpp says how).
const std::vector<InferenceDigest> kInferenceDigests {
    { "mlp", 0, 0x850b829109af20ffULL },
    { "mlp", 1, 0xe22a50fe68ab229bULL },
    { "mlp", 5, 0x071a3e2618ec15b7ULL },
    { "mlp_layout2", 0, 0x850b829109af20ffULL },
    { "mlp_layout2", 1, 0xe22a50fe68ab229bULL },
    { "mlp_layout2", 5, 0x071a3e2618ec15b7ULL },
    { "conv", 0, 0x29eac9de6a7c7b6cULL },
    { "conv", 1, 0xe9e53a11d4c4d9cfULL },
    { "conv", 5, 0x387269947dccb3b0ULL },
    { "conv_layout2", 0, 0x29eac9de6a7c7b6cULL },
    { "conv_layout2", 1, 0xe9e53a11d4c4d9cfULL },
    { "conv_layout2", 5, 0x387269947dccb3b0ULL },
    { "fused", 0, 0x3c2e7ab653ef174fULL },
    { "fused", 1, 0x6429c4e87d8abeccULL },
    { "fused", 5, 0xba5878eded7f8e4cULL },
    { "swish", 0, 0xacb01cde92c9a286ULL },
    { "swish", 1, 0x607a2171e33a80a7ULL },
    { "swish", 5, 0x7418f1568d5fb6f7ULL },
    { "residual", 0, 0x6cd9cde6625ec80bULL },
    { "residual", 1, 0x6b4ed41f68042386ULL },
    { "residual", 5, 0x8aaad0a8577da47dULL },
};

void test_models_without_scales_compute_what_they_did()
{
    bool ok = true;
    std::size_t compared = 0;
    for (const auto& c : legacy::cases()) {
        for (const auto encoding : legacy::kEncodings) {
            const auto digest = legacy::inference_digest(c, encoding, ok);
            bool found = false;
            for (const auto& recorded : kInferenceDigests) {
                if (std::string(recorded.name) == c.name && recorded.encoding == static_cast<unsigned>(encoding)) {
                    found = true;
                    ++compared;
                    if (recorded.digest != digest) {
                        fail("a model without scales computes the bits it computed before", __FILE__, __LINE__,
                            std::string(c.name) + " encoding " + std::to_string(recorded.encoding));
                    }
                }
            }
            EXPECT_TRUE(found);
        }
    }
    EXPECT_TRUE(ok);
    EXPECT_EQ(compared, kInferenceDigests.size());
}

#if EDGEIST_ENABLE_TRAINING
struct TrainingDigest {
    const char* name;
    unsigned encoding;
    const char* variant;
    std::uint64_t digest;
};

const std::vector<TrainingDigest> kTrainingDigests {
    { "mlp", 0, "full sgd", 0xb33088d188d2760cULL },
    { "mlp", 0, "full momentum", 0x59aae377a8ea1a21ULL },
    { "mlp", 0, "last adam", 0xf211dcf5d3cde2bcULL },
    { "mlp", 0, "prefix sgd", 0xcf9f20807dba10b9ULL },
    { "mlp", 1, "full sgd", 0x85bb207a764b806eULL },
    { "mlp", 1, "full momentum", 0x279328f860ded0f8ULL },
    { "mlp", 1, "last adam", 0x1dd56a044fe30badULL },
    { "mlp", 1, "prefix sgd", 0xa4fa1838e4558993ULL },
    { "mlp", 5, "full sgd", 0xedc23a9ed97c89b8ULL },
    { "mlp", 5, "full momentum", 0x98832f3b1d82de1aULL },
    { "mlp", 5, "last adam", 0x1a09f2cd0a5149adULL },
    { "mlp", 5, "prefix sgd", 0x09c375731469ea5aULL },
    { "mlp_layout2", 0, "full sgd", 0xb33088d188d2760cULL },
    { "mlp_layout2", 0, "full momentum", 0x59aae377a8ea1a21ULL },
    { "mlp_layout2", 0, "last adam", 0xf211dcf5d3cde2bcULL },
    { "mlp_layout2", 0, "prefix sgd", 0xcf9f20807dba10b9ULL },
    { "mlp_layout2", 1, "full sgd", 0x85bb207a764b806eULL },
    { "mlp_layout2", 1, "full momentum", 0x279328f860ded0f8ULL },
    { "mlp_layout2", 1, "last adam", 0x1dd56a044fe30badULL },
    { "mlp_layout2", 1, "prefix sgd", 0xa4fa1838e4558993ULL },
    { "mlp_layout2", 5, "full sgd", 0xedc23a9ed97c89b8ULL },
    { "mlp_layout2", 5, "full momentum", 0x98832f3b1d82de1aULL },
    { "mlp_layout2", 5, "last adam", 0x1a09f2cd0a5149adULL },
    { "mlp_layout2", 5, "prefix sgd", 0x09c375731469ea5aULL },
    { "conv", 0, "full sgd", 0xb464953e045f71e7ULL },
    { "conv", 0, "full momentum", 0xf02edeeff9654ae6ULL },
    { "conv", 0, "last adam", 0x2c6d0108293c63f5ULL },
    { "conv", 0, "prefix sgd", 0x7de276117ee69901ULL },
    { "conv", 1, "full sgd", 0xac61df70d46f2cd2ULL },
    { "conv", 1, "full momentum", 0x9ef08750f6806e75ULL },
    { "conv", 1, "last adam", 0x7468c68d6f679de6ULL },
    { "conv", 1, "prefix sgd", 0x64379f8226c867a1ULL },
    { "conv", 5, "full sgd", 0x373414bfb5079aa0ULL },
    { "conv", 5, "full momentum", 0x563b4584317a763aULL },
    { "conv", 5, "last adam", 0xbf6e67a8e1ba6b20ULL },
    { "conv", 5, "prefix sgd", 0xd89190a400bd98ddULL },
    { "conv_layout2", 0, "full sgd", 0xb464953e045f71e7ULL },
    { "conv_layout2", 0, "full momentum", 0xf02edeeff9654ae6ULL },
    { "conv_layout2", 0, "last adam", 0x2c6d0108293c63f5ULL },
    { "conv_layout2", 0, "prefix sgd", 0x7de276117ee69901ULL },
    { "conv_layout2", 1, "full sgd", 0xac61df70d46f2cd2ULL },
    { "conv_layout2", 1, "full momentum", 0x9ef08750f6806e75ULL },
    { "conv_layout2", 1, "last adam", 0x7468c68d6f679de6ULL },
    { "conv_layout2", 1, "prefix sgd", 0x64379f8226c867a1ULL },
    { "conv_layout2", 5, "full sgd", 0x373414bfb5079aa0ULL },
    { "conv_layout2", 5, "full momentum", 0x563b4584317a763aULL },
    { "conv_layout2", 5, "last adam", 0xbf6e67a8e1ba6b20ULL },
    { "conv_layout2", 5, "prefix sgd", 0xd89190a400bd98ddULL },
    { "fused", 0, "full sgd", 0x71dbd02483df5aaeULL },
    { "fused", 0, "full momentum", 0x868852fef091d4deULL },
    { "fused", 0, "last adam", 0x275e151093c299d0ULL },
    { "fused", 0, "prefix sgd", 0xd55b96c09927f9c9ULL },
    { "fused", 1, "full sgd", 0xbedb1743429bcfc2ULL },
    { "fused", 1, "full momentum", 0x696634914dae4bc2ULL },
    { "fused", 1, "last adam", 0xf4f1f75fa165ec72ULL },
    { "fused", 1, "prefix sgd", 0xa8d6fc58853a9be1ULL },
    { "fused", 5, "full sgd", 0x8a1f486fc748b5abULL },
    { "fused", 5, "full momentum", 0xf03415f635a1fb6eULL },
    { "fused", 5, "last adam", 0x008f057e54b0db7aULL },
    { "fused", 5, "prefix sgd", 0xbc0050dd2d9c660dULL },
    { "residual", 0, "full sgd", 0xb57ee2c40965de40ULL },
    { "residual", 0, "full momentum", 0xbf1e09159c6cb535ULL },
    { "residual", 0, "last adam", 0xe8fd569292eb7abaULL },
    { "residual", 0, "prefix sgd", 0xc4b23730445b8fdaULL },
    { "residual", 1, "full sgd", 0xf0f6beb276875c15ULL },
    { "residual", 1, "full momentum", 0x800fd008f5db9bfeULL },
    { "residual", 1, "last adam", 0xa1ffc1e5b8a1ef3bULL },
    { "residual", 1, "prefix sgd", 0xf5b59239005b4461ULL },
    { "residual", 5, "full sgd", 0xf95d58c7f382c3dcULL },
    { "residual", 5, "full momentum", 0xa191e5b2f8f71012ULL },
    { "residual", 5, "last adam", 0x9da32667bbf12c13ULL },
    { "residual", 5, "prefix sgd", 0x68b576798e774bb8ULL },
};

void test_training_without_scales_computes_what_it_did()
{
    std::size_t compared = 0;
    for (const auto& c : legacy::cases()) {
        if (!c.trainable) {
            continue;
        }
        for (const auto encoding : legacy::kEncodings) {
            for (const auto& variant : legacy::training_variants()) {
                const auto digest = legacy::training_digest(c, encoding, variant);
                for (const auto& recorded : kTrainingDigests) {
                    if (std::string(recorded.name) == c.name && recorded.encoding == static_cast<unsigned>(encoding)
                        && std::string(recorded.variant) == variant.name) {
                        ++compared;
                        if (recorded.digest != digest) {
                            fail("training a model without scales gives the bits it gave before", __FILE__, __LINE__,
                                std::string(c.name) + " encoding " + std::to_string(recorded.encoding) + " " + variant.name);
                        }
                    }
                }
            }
        }
    }
    EXPECT_EQ(compared, kTrainingDigests.size());
}
#endif

// Scales that say what QuantizationConfig says anyway: every tensor 1/64 with zero point 0, one
// weight scale of 1/64 per layer or per channel with the bias as float32 (the generated bias
// values are multiples of 1/64, so they are the same numbers in both encodings).
void test_default_scales_change_nothing()
{
    const float unit = 1.0F / 64.0F;
    std::size_t models = 0;
    for (const auto& c : legacy::cases()) {
        if (c.layout != edgeist::kFormatLayout3) {
            continue;
        }
        const auto plain = legacy::build(c, DataEncodingId::Int8);
        const auto plain_info = parse_built(plain);
        for (const bool per_channel : { false, true }) {
            auto spec = c.spec;
            for (std::size_t i = 0; i < spec.size(); ++i) {
                spec[i] = spec[i].quant(unit, 0);
                if (spec_has_weight_scales(spec[i].kind)) {
                    const std::size_t channels = spec[i].b; // Linear: out, Conv2d: cout
                    spec[i] = spec[i].scales(std::vector<float>(per_channel ? channels : 1U, unit)).bias_as(DataEncodingId::Float32);
                }
            }
            BuildOptions options;
            options.encoding = DataEncodingId::Int8;
            options.input_scale = unit;
            const auto explicit_model = build_model(spec, options);
            EXPECT_TRUE(explicit_model.model.size() > plain.model.size());
            for (std::size_t sample = 0; sample < 6U; ++sample) {
                const auto input = scaled_inputs(plain.input_elements, sample, sample < 3U ? 1.0F : 3.0F);
                const auto expected = run_model(plain, legacy::inference_config(DataEncodingId::Int8), input);
                const auto actual = run_model(explicit_model, legacy::inference_config(DataEncodingId::Int8), input);
                EXPECT_OK(actual.status);
                const std::string what = std::string(c.name) + (per_channel ? " per channel" : " per layer") + " sample " + std::to_string(sample);
                expect_same_bits(actual.trace, expected.trace, what + " trace");
                expect_same_bits(actual.output, expected.output, what + " output");
            }
            ++models;
        }
        EXPECT_TRUE(!plain_info.layers.empty());
    }
    EXPECT_TRUE(models >= 8U);
}

// --- What init rejects -----------------------------------------------------------------------------------------

auto init_status(const BuiltModel& built, const edgeist::TrainingConfig& config, edgeist::PartitionConfig partition = {}) -> edgeist::Status
{
    auto trainable = built.trainable;
    std::vector<std::byte> scratch(1U << 18U);
    edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
    edgeist::SramStorage storage { edgeist::ByteSpan(trainable.data(), trainable.size()) };
    edgeist::ModelRuntime runtime;
    return runtime.init(edgeist::ModelView { model_span(built), edgeist::ConstByteSpan(trainable.data(), trainable.size()) }, storage, arena, config,
        partition);
}

void expect_rejected(const std::string& name, const BuiltModel& built, const edgeist::TrainingConfig& config, ErrorCode code, const char* message)
{
    edgeist::ModelInfo info;
    EXPECT_OK(edgeist::validate_model(model_span(built), trainable_span(built), &info)); // valid as a format
    const auto expect = [&](edgeist::Status status, const char* where) {
        if (status.code != code || std::string(status.message).find(message) == std::string::npos) {
            fail("the model is rejected with the reason", __FILE__, __LINE__, name + " (" + where + "): " + status_text(status));
        }
    };
    expect(init_status(built, config), "init");
    expect(init_status(built, config, edgeist::PartitionConfig { 0, 1 }), "init of a partition");
    edgeist::MemoryReport report;
    expect(edgeist::MemoryPlanner::estimate(info, config, report), "memory planner");
    edgeist::PartitionRange range;
    expect(edgeist::resolve_partition(info, edgeist::PartitionConfig {}, range), "resolve_partition");
    expect(edgeist::require_executable_parameters(info), "require_executable_parameters");
}

void test_what_init_rejects()
{
    const auto int8_model = [](const std::vector<LayerSpec>& spec) {
        BuildOptions options;
        options.encoding = DataEncodingId::Int8;
        return build_model(spec, options);
    };
    const auto f32 = DataEncodingId::Float32;
    // Weight scales need int8 weights and a float32 bias, and exist for Linear and Conv2d.
    expect_rejected("weight scales on float32 weights", build_model({ linear(4, 6).scales({ 0.5F }), linear(6, 3) }), edgeist::TrainingConfig {},
        ErrorCode::UnsupportedDataEncoding, "weights are not stored as int8");
    expect_rejected("weight scales on float16 weights", build_model({ conv2d(1, 2, 2, 2, 1, 0, 1).scales({ 0.5F, 0.25F }).bias_as(f32) }, DataEncodingId::Float16),
        edgeist::TrainingConfig {}, ErrorCode::UnsupportedDataEncoding, "weights are not stored as int8");
    expect_rejected("weight scales with an int8 bias", int8_model({ linear(4, 6).scales({ 0.5F }), linear(6, 3) }), int8_config(),
        ErrorCode::UnsupportedDataEncoding, "must store its bias as float32");
    expect_rejected("weight scales with a float16 bias", int8_model({ linear(4, 6).scales({ 0.5F }).bias_as(DataEncodingId::Float16), linear(6, 3) }),
        int8_config(), ErrorCode::UnsupportedDataEncoding, "must store its bias as float32");
    expect_rejected("weight scale on BatchNorm", int8_model({ linear(4, 6), batchnorm1d(6).scales({ 0.5F }) }), int8_config(), ErrorCode::UnsupportedLayer,
        "Linear and Conv2d layers only");
    // A bias in another encoding than the weights must be float32.
    expect_rejected("int8 bias of float32 weights", build_model({ linear(4, 6).bias_as(DataEncodingId::Int8), linear(6, 3) }), edgeist::TrainingConfig {},
        ErrorCode::UnsupportedDataEncoding, "only a float32 bias");
    expect_rejected("float16 bias of int8 weights", int8_model({ linear(4, 6).bias_as(DataEncodingId::Float16), linear(6, 3) }), int8_config(),
        ErrorCode::UnsupportedDataEncoding, "only a float32 bias");
    // Recurrent layers are executed, but not quantised: a model with an LSTM or a GRU must not carry
    // a scale of any kind, on whichever tensor or layer, and their bias has the encoding of their
    // weights. Without scales the same models run.
    {
        BuildOptions options;
        options.input_scale = 0.5F;
        edgeist::ModelInfo info;
        const auto built = build_model({ lstm(3, 4, 5), linear(4, 2) }, options);
        EXPECT_OK(edgeist::validate_model(model_span(built), trainable_span(built), &info));
        const auto status = edgeist::require_supported_quantisation(info);
        EXPECT_CODE(status, ErrorCode::UnsupportedLayer);
        EXPECT_TRUE(std::string(status.message).find("not quantised") != std::string::npos);
        EXPECT_TRUE(edgeist::model_specifies_scales(info));
        expect_rejected("input scale in a model with an LSTM", built, edgeist::TrainingConfig {}, ErrorCode::UnsupportedLayer, "not quantised");
        expect_rejected("output scale behind a GRU", build_model({ gru(3, 4, 5).quant(0.25F), linear(4, 2) }), edgeist::TrainingConfig {},
            ErrorCode::UnsupportedLayer, "not quantised");
        expect_rejected("output scale of another layer in a model with a GRU", int8_model({ linear(6, 6), gru(2, 4, 3), linear(4, 2).quant(0.5F, 3) }),
            int8_config(), ErrorCode::UnsupportedLayer, "not quantised");
        expect_rejected("weight scale of a Linear layer in a model with an LSTM",
            int8_model({ lstm(3, 4, 5), linear(4, 2).scales({ 0.01F }).bias_as(f32) }), int8_config(), ErrorCode::UnsupportedLayer, "not quantised");
        const auto float_bias = build_model({ gru(3, 4, 5).bias_as(f32), linear(4, 2) }, DataEncodingId::Float16);
        EXPECT_OK(edgeist::validate_model(model_span(float_bias), trainable_span(float_bias), &info));
        EXPECT_CODE(edgeist::require_supported_quantisation(info), ErrorCode::UnsupportedDataEncoding);
        EXPECT_TRUE(!edgeist::model_specifies_scales(info));
        EXPECT_OK(init_status(build_model({ lstm(3, 4, 5), linear(4, 2) }), edgeist::TrainingConfig {}));
        EXPECT_OK(init_status(int8_model({ linear(6, 6), gru(2, 4, 3), linear(4, 2) }), int8_config()));
    }

    // What is accepted: every scale on its own, a float32 bias without weight scales, scales in a float model.
    const std::vector<std::pair<const char*, BuiltModel>> accepted {
        { "output scale only", int8_model({ linear(4, 6), relu(6).quant(0.25F, -128), linear(6, 3) }) },
        { "weight scales only", int8_model({ linear(4, 6).scales({ 0.5F }).bias_as(f32), relu(6), linear(6, 3) }) },
        { "float32 bias only", int8_model({ linear(4, 6).bias_as(f32), relu(6), linear(6, 3).bias_as(f32) }) },
        { "per-channel scales", int8_model({ conv2d(1, 2, 2, 2, 1, 0, 1).scales({ 0.5F, 0.25F }).bias_as(f32), flatten(8), linear(8, 3) }) },
    };
    for (const auto& [name, built] : accepted) {
        const auto status = init_status(built, int8_config());
        if (!status.ok()) {
            fail("the model is executed", __FILE__, __LINE__, std::string(name) + ": " + status_text(status));
        }
    }
    // An int8 model is not executed in another type, with or without scales.
    EXPECT_CODE(init_status(accepted[1].second, edgeist::TrainingConfig {}), ErrorCode::UnsupportedDataEncoding);

#if EDGEIST_ENABLE_TRAINING
    // Training: the weights of a Conv2d with weight scales are not updated by the runtime.
    const std::vector<LayerSpec> conv_net { conv2d(1, 2, 3, 3, 2, 0, 1).scales({ 0.02F, 0.01F }).bias_as(f32).quant(0.05F, 2), flatten(8),
        linear(8, 3).scales({ 0.01F }).bias_as(f32) };
    auto config = int8_config();
    config.loss = edgeist::LossKind::MeanSquaredError;
    config.mode = edgeist::RuntimeMode::FullTraining;
    const auto status = init_status(int8_model(conv_net), config);
    EXPECT_CODE(status, ErrorCode::UnsupportedLayer);
    EXPECT_TRUE(std::string(status.message).find("Conv2d layer with weight scales") != std::string::npos);
    config.mode = edgeist::RuntimeMode::FrozenLayerTraining;
    config.frozen_prefix_layers = 0;
    EXPECT_CODE(init_status(int8_model(conv_net), config), ErrorCode::UnsupportedLayer);
    // ... unless the training mode leaves the layer out, or its weights are frozen.
    config.frozen_prefix_layers = 1;
    EXPECT_OK(init_status(int8_model(conv_net), config));
    config.mode = edgeist::RuntimeMode::LastLayerTraining;
    EXPECT_OK(init_status(int8_model(conv_net), config));
    config.mode = edgeist::RuntimeMode::FullTraining;
    auto frozen_conv = conv_net;
    frozen_conv[0] = frozen_conv[0].as_frozen();
    EXPECT_OK(init_status(int8_model(frozen_conv), config));
    auto frozen_weights = int8_model(frozen_conv);
    thaw_block(frozen_weights, 0, ParamBlock::Bias); // a float32 bias of a quantised convolution may be trained
    EXPECT_OK(init_status(frozen_weights, config));
    // The same convolution without weight scales is trained as before.
    auto plain_conv = conv_net;
    plain_conv[0] = conv2d(1, 2, 3, 3, 2, 0, 1).quant(0.05F, 2);
    EXPECT_OK(init_status(int8_model(plain_conv), config));
#endif
}

// --- Training the head of a quantised model ---------------------------------------------------------------------

#if EDGEIST_ENABLE_TRAINING
auto head_spec(bool softmax_head, bool frozen_features) -> std::vector<LayerSpec>
{
    std::vector<LayerSpec> spec { conv2d(2, 4, 5, 5, 3, 1, 2).fused(ActivationKind::ReLU6), conv2d(4, 4, 3, 3, 3, 1, 1).grouped(4).fused(ActivationKind::ReLU6),
        adaptive_avgpool2d(4, 3, 3, 1, 1), flatten(4), linear(4, 3) };
    if (softmax_head) {
        spec.push_back(softmax(3));
    }
    if (frozen_features) {
        spec[0] = spec[0].as_frozen();
        spec[1] = spec[1].as_frozen();
    }
    return spec;
}

auto head_plan(bool softmax_head, edgeist::OptimizerKind optimizer) -> TrainingPlan
{
    TrainingPlan plan;
    plan.config = int8_config();
    plan.config.mode = edgeist::RuntimeMode::LastLayerTraining;
    plan.config.optimizer = optimizer;
    plan.config.loss = softmax_head ? edgeist::LossKind::CrossEntropy : edgeist::LossKind::MeanSquaredError;
    plan.config.learning_rate = optimizer == edgeist::OptimizerKind::Adam ? 0.02F : 0.05F;
    plan.config.micro_batch_size = 2;
    plan.targets = softmax_head ? TargetMode::OneHot : TargetMode::Regression;
    plan.samples = 6;
    return plan;
}

// The int8 weights and the float32 bias of the head (layer 4) in a trainable image.
struct Head {
    std::vector<int> weights;
    std::vector<float> bias;
};

auto head_of(const BuiltModel& built, const std::vector<std::byte>& trainable) -> Head
{
    const auto info = parse_built(built);
    const auto& layer = info.layers[4];
    Head head;
    for (std::size_t i = 0; i < layer.weights_trainable; ++i) {
        head.weights.push_back(static_cast<std::int8_t>(trainable.at(layer.offsets.weightsTrainableOffset + i)));
    }
    head.bias.resize(layer.bias_trainable);
    std::memcpy(head.bias.data(), trainable.data() + layer.offsets.biasTrainableOffset, head.bias.size() * sizeof(float));
    return head;
}

void test_golden_head_training()
{
    const std::array<std::pair<const char*, edgeist::OptimizerKind>, 3> optimizers { { { "sgd", edgeist::OptimizerKind::Sgd },
        { "momentum", edgeist::OptimizerKind::Momentum }, { "adam", edgeist::OptimizerKind::Adam } } };
    for (const bool softmax_head : { true, false }) {
        for (const auto& [optimizer_name, optimizer] : optimizers) {
            const std::string name = std::string("quant_head_") + (softmax_head ? "ce_" : "mse_") + optimizer_name;
            const auto golden = run_python_case(name);
            const auto plan = head_plan(softmax_head, optimizer);
            // The features frozen in the model image, as on a board that trains the head only ...
            const auto frozen = build_golden_model(head_spec(softmax_head, true), golden);
            const auto run = train_model(frozen.built, plan);
            EXPECT_EQ(frozen.built.trainable.size(), 12U + 3U * sizeof(float)); // nothing but the head
            const auto head = head_of(frozen.built, run.trainable);
            const auto& weights_q = require_key(golden, "head_weights_q");
            EXPECT_EQ(head.weights.size(), weights_q.size());
            for (std::size_t i = 0; i < head.weights.size() && i < weights_q.size(); ++i) {
                if (head.weights[i] != static_cast<int>(weights_q[i])) {
                    fail("trained int8 weight equals the golden model", __FILE__, __LINE__,
                        name + " weight " + std::to_string(i) + ": " + std::to_string(head.weights[i]) + " vs " + std::to_string(weights_q[i]));
                }
            }
            // The float32 numbers are exact for SGD and Momentum; Adam's pow() is a C library call.
            const double tolerance = optimizer == edgeist::OptimizerKind::Adam ? 1.0e-6 : 1.0e-8;
            expect_vector_near(head.bias, require_key(golden, "head_bias"), tolerance, name + " bias");
            expect_vector_near(run.losses, require_key(golden, "losses"), 1.0e-5, name + " losses");
            expect_vector_near(run.final_output, require_key(golden, "final_output"), 1.0e-7, name + " final output");
            const auto& output_q = require_key(golden, "final_output_q");
            const auto& out_quant = frozen.tensors.back();
            for (std::size_t i = 0; i < run.final_output.size() && i < output_q.size(); ++i) {
                EXPECT_EQ(run.final_output[i], static_cast<float>(static_cast<int>(output_q[i]) - out_quant.zero_point) * out_quant.scale);
            }
            // The weights really moved, and stayed on the grid of their scale.
            const auto before = head_of(frozen.built, frozen.built.trainable);
            EXPECT_TRUE(before.weights != head.weights);

            // ... and the same head when the features are trainable blocks that the mode leaves out.
            const auto trainable_features = build_golden_model(head_spec(softmax_head, false), golden);
            const auto other = train_model(trainable_features.built, plan);
            const auto other_head = head_of(trainable_features.built, other.trainable);
            EXPECT_TRUE(other_head.weights == head.weights);
            expect_same_bits(other_head.bias, head.bias, name + " bias, features trainable");
            expect_same_bits(other.losses, run.losses, name + " losses, features trainable");
            expect_same_bits(other.final_output, run.final_output, name + " output, features trainable");
            const auto info = parse_built(trainable_features.built);
            EXPECT_TRUE(std::equal(other.trainable.begin(), other.trainable.begin() + static_cast<std::ptrdiff_t>(info.layers[4].offsets.weightsTrainableOffset),
                trainable_features.built.trainable.begin())); // the features were not touched

            // Split at every valid cut: the same bits, with the tensor scales at the boundaries.
            for (const auto& starts : all_valid_splits(frozen.built)) {
                const std::string what = name + " in " + std::to_string(starts.size()) + " partitions, second at layer " + std::to_string(starts[1]);
                const auto partitioned = train_partitioned(frozen.built, plan, starts);
                expect_same_bits(partitioned.losses, run.losses, what + " losses");
                EXPECT_TRUE(partitioned.trainable == run.trainable);
                expect_same_bits(partitioned.final_output, run.final_output, what + " output");
                // LastLayerTraining keeps nothing for a gradient in front of the head: none is returned.
                // (test_gradients_through_quantised_layers looks at the gradient at the model input.)
                EXPECT_TRUE(partitioned.input_gradients.empty());
            }
        }
    }
}

// train_sample_u8(): the head of a quantised model trained on 8-bit samples. The golden model
// writes pixel + zero point into the input tensor; the runtime must compute its numbers, and
// exactly what train_sample() computes on the float values pixel * inputScale.
void test_golden_training_on_8bit_input()
{
    struct Trained {
        std::vector<float> losses;
        std::vector<std::byte> trainable;
        std::vector<float> output;
    };
    for (const auto& [optimizer_name, optimizer] :
        { std::pair<const char*, edgeist::OptimizerKind> { "sgd", edgeist::OptimizerKind::Sgd }, { "adam", edgeist::OptimizerKind::Adam } }) {
        const std::string name = std::string("quant_train_u8_") + optimizer_name;
        const auto golden = run_python_case(name);
        const auto plan = head_plan(true, optimizer);
        const auto frozen = build_golden_model(head_spec(true, true), golden);
        const auto& pixels = require_key(golden, "pixels");
        const std::size_t n = frozen.built.input_elements;
        EXPECT_EQ(pixels.size(), plan.samples * n);
        const float input_scale = frozen.tensors[0].scale;
        EXPECT_EQ(frozen.tensors[0].zero_point, -128);
        const auto train = [&](bool from_pixels) {
            Trained result;
            auto built = frozen.built;
            std::vector<std::byte> scratch(1U << 18U);
            edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
            edgeist::SramStorage storage { edgeist::ByteSpan(built.trainable.data(), built.trainable.size()) };
            edgeist::ModelRuntime runtime;
            EXPECT_OK(runtime.init(edgeist::ModelView { model_span(built), trainable_span(built) }, storage, arena, plan.config));
            const auto sample_bytes = [&](std::size_t sample) {
                std::vector<std::uint8_t> bytes(n);
                for (std::size_t i = 0; i < n; ++i) {
                    bytes[i] = static_cast<std::uint8_t>(pixels[sample * n + i]);
                }
                return bytes;
            };
            const auto as_floats = [&](const std::vector<std::uint8_t>& bytes) {
                std::vector<float> values(bytes.size());
                for (std::size_t i = 0; i < bytes.size(); ++i) {
                    values[i] = static_cast<float>(bytes[i]) * input_scale;
                }
                return values;
            };
            for (std::size_t start = 0; start < plan.samples; start += plan.config.micro_batch_size) {
                EXPECT_OK(runtime.begin_micro_batch());
                for (std::size_t sample = start; sample < start + plan.config.micro_batch_size; ++sample) {
                    const auto bytes = sample_bytes(sample);
                    const auto target = exact_targets(built.output_elements, sample, plan.targets);
                    float loss = 0.0F;
                    if (from_pixels) {
                        EXPECT_OK(runtime.train_sample_u8(ConstSpan<std::uint8_t>(bytes), ConstSpan<float>(target), &loss));
                    } else {
                        EXPECT_OK(runtime.train_sample(ConstSpan<float>(as_floats(bytes)), ConstSpan<float>(target), &loss));
                    }
                    result.losses.push_back(loss);
                }
                EXPECT_OK(runtime.apply_updates(plan.config.micro_batch_size));
            }
            EXPECT_EQ(runtime.stats().trained_samples, plan.samples);
            result.trainable = built.trainable;
            result.output.assign(built.output_elements, 0.0F);
            const auto probe = sample_bytes(0);
            if (from_pixels) {
                EXPECT_OK(runtime.inference_u8(ConstSpan<std::uint8_t>(probe), Span<float>(result.output)));
            } else {
                EXPECT_OK(runtime.inference(ConstSpan<float>(as_floats(probe)), Span<float>(result.output)));
            }
            return result;
        };
        const auto from_pixels = train(true);
        const auto from_floats = train(false);
        // Bit for bit what train_sample() computes on the float copy of the samples ...
        expect_same_bits(from_pixels.losses, from_floats.losses, name + " losses against train_sample()");
        EXPECT_TRUE(from_pixels.trainable == from_floats.trainable);
        expect_same_bits(from_pixels.output, from_floats.output, name + " output against train_sample()");
        // ... and the numbers of the golden model.
        const auto head = head_of(frozen.built, from_pixels.trainable);
        const auto& weights_q = require_key(golden, "head_weights_q");
        EXPECT_EQ(head.weights.size(), weights_q.size());
        for (std::size_t i = 0; i < head.weights.size() && i < weights_q.size(); ++i) {
            if (head.weights[i] != static_cast<int>(weights_q[i])) {
                fail("int8 weight trained on 8-bit samples equals the golden model", __FILE__, __LINE__,
                    name + " weight " + std::to_string(i) + ": " + std::to_string(head.weights[i]) + " vs " + std::to_string(weights_q[i]));
            }
        }
        const double tolerance = optimizer == edgeist::OptimizerKind::Adam ? 1.0e-6 : 1.0e-8;
        expect_vector_near(head.bias, require_key(golden, "head_bias"), tolerance, name + " bias");
        expect_vector_near(from_pixels.losses, require_key(golden, "losses"), 1.0e-5, name + " losses");
        expect_vector_near(from_pixels.output, require_key(golden, "final_output"), 1.0e-7, name + " final output");
        EXPECT_TRUE(head_of(frozen.built, frozen.built.trainable).weights != head.weights);
    }

    // The contract of inference_u8(): the whole model, int8 as the data type of the pass, an input scale in the model.
    const std::vector<std::uint8_t> bytes(64, std::uint8_t { 100 });
    const std::vector<float> target { 1.0F, 0.0F, 0.0F };
    const auto expect_refused = [&](const char* what, const BuiltModel& built, const edgeist::TrainingConfig& config, edgeist::PartitionConfig partition,
                                    ErrorCode code, const char* message) {
        LocalPartition node(built, config, partition);
        const auto status = node.runtime.train_sample_u8(ConstSpan<std::uint8_t>(bytes.data(), built.input_elements), ConstSpan<float>(target));
        if (status.code != code || std::string(status.message).find(message) == std::string::npos) {
            fail("train_sample_u8 says what it needs", __FILE__, __LINE__, std::string(what) + ": " + status_text(status));
        }
        EXPECT_EQ(node.runtime.stats().trained_samples, 0U);
    };
    BuildOptions with_scale;
    with_scale.encoding = DataEncodingId::Int8;
    with_scale.input_scale = 1.0F / 255.0F;
    with_scale.input_zero_point = -128;
    const std::vector<LayerSpec> spec { linear(6, 4).scales({ 0.01F }).bias_as(DataEncodingId::Float32).quant(0.05F, 3), relu(4).quant(0.05F, 3),
        linear(4, 3).scales({ 0.01F }).bias_as(DataEncodingId::Float32).quant(0.05F, 3) };
    const auto quantised = build_model(spec, with_scale);
    auto training = int8_config();
    training.mode = edgeist::RuntimeMode::FullTraining;
    training.loss = edgeist::LossKind::MeanSquaredError;
    expect_refused("a layer range", quantised, training, edgeist::PartitionConfig { 0, 2 }, ErrorCode::InvalidArgument, "needs the whole model");
    expect_refused("a model without an input scale", build_model({ linear(6, 4), relu(4), linear(4, 3) }, DataEncodingId::Int8), training,
        edgeist::PartitionConfig {}, ErrorCode::InvalidArgument, "input scale");
    auto float_options = with_scale;
    float_options.encoding = DataEncodingId::Float32;
    auto float_training = training;
    float_training.inference_data_type = edgeist::NumericDataType::Float32;
    float_training.training_data_type = edgeist::NumericDataType::Float32;
    expect_refused("fp32 as training data type", build_model({ linear(6, 4), relu(4), linear(4, 3) }, float_options), float_training, edgeist::PartitionConfig {},
        ErrorCode::InvalidArgument, "int8 as training data type");
    expect_refused("a runtime that does not train", quantised, int8_config(), edgeist::PartitionConfig {}, ErrorCode::DisabledFeature, "training disabled");
    {
        LocalPartition node(quantised, training, edgeist::PartitionConfig {});
        EXPECT_CODE(node.runtime.train_sample_u8(ConstSpan<std::uint8_t>(bytes.data(), 5), ConstSpan<float>(target)), ErrorCode::BufferTooSmall);
        EXPECT_CODE(node.runtime.train_sample_u8(ConstSpan<std::uint8_t>(), ConstSpan<float>(target)), ErrorCode::BufferTooSmall);
        EXPECT_EQ(node.runtime.stats().trained_samples, 0U);
        EXPECT_OK(node.runtime.begin_micro_batch());
        EXPECT_OK(node.runtime.train_sample_u8(ConstSpan<std::uint8_t>(bytes.data(), 6), ConstSpan<float>(target)));
        EXPECT_EQ(node.runtime.stats().trained_samples, 1U);
    }
}

// The gradient that a quantised model passes back to its input: through a convolution with a zero
// point at its input, per-channel weight scales and a fused ReLU6, a max pooling and the head.
// One runtime and every partition of the model give the same bits. (The numbers of the single
// layers are checked against plain loops above.) The convolution is frozen, as the feature
// extractor of a quantised model is, and the mode is FullTraining: it trains the head, and it is
// the mode that plans the backward pass through all layers, so that the gradient at the model
// input can be asked for (LastLayerTraining keeps nothing for the layers in front of the head).
void test_gradients_through_quantised_layers()
{
    const auto f32 = DataEncodingId::Float32;
    BuildOptions options;
    options.encoding = DataEncodingId::Int8;
    options.input_scale = 0.02F;
    options.input_zero_point = -9;
    const auto built = build_model({ conv2d(2, 3, 4, 4, 3, 1, 1)
                                           .fused(ActivationKind::ReLU6)
                                           .scales({ 1.0F / 90.0F, 1.0F / 120.0F, 1.0F / 150.0F })
                                           .bias_as(f32)
                                           .quant(0.03F, -100)
                                           .as_frozen(),
                                       maxpool2d(3, 4, 4, 2, 2).quant(0.03F, -100), flatten(12).quant(0.05F, -60),
                                       linear(12, 3).scales({ 0.01F }).bias_as(f32).quant(0.02F, -6) },
        options);
    TrainingPlan plan;
    plan.config = int8_config();
    plan.config.mode = edgeist::RuntimeMode::FullTraining;
    plan.config.loss = edgeist::LossKind::MeanSquaredError;
    plan.config.micro_batch_size = 2;
    plan.targets = TargetMode::Regression;
    plan.samples = 4;
    const auto whole = train_partitioned(built, plan, { 0U });
    EXPECT_EQ(whole.input_gradients.size(), 4U * built.input_elements);
    std::size_t nonzero = 0;
    for (const float g : whole.input_gradients) {
        nonzero += g != 0.0F ? 1U : 0U;
    }
    EXPECT_TRUE(nonzero > whole.input_gradients.size() / 8U);
    const auto single = train_model(built, plan);
    expect_same_bits(whole.losses, single.losses, "partition calls on the whole model");
    EXPECT_TRUE(whole.trainable == single.trainable);
    EXPECT_TRUE(whole.trainable != built.trainable);
    for (const auto& starts : all_valid_splits(built)) {
        const std::string what = "in " + std::to_string(starts.size()) + " partitions, second at layer " + std::to_string(starts[1]);
        const auto partitioned = train_partitioned(built, plan, starts);
        expect_same_bits(partitioned.losses, whole.losses, what + " losses");
        expect_same_bits(partitioned.input_gradients, whole.input_gradients, what + " input gradients");
        EXPECT_TRUE(partitioned.trainable == whole.trainable);
    }
}

// A Linear layer with a float32 bias and one scale per row, trained with every optimizer against
// plain loops: gradient rounding, the update of each row with its scale, the bias as a float.
void test_head_training_against_plain_loops()
{
    const std::vector<float> row_scales { 1.0F / 90.0F, 1.0F / 120.0F, 1.0F / 150.0F };
    const float in_scale = 0.02F;
    const int in_zero = -9;
    const float out_scale = 0.03F;
    const int out_zero = 4;
    // Without and with gradient clipping (TrainingConfig::gradient_clip_norm): the norm is taken
    // over the averaged gradients of the trained blocks, the int8 weights and the float32 bias, and
    // the factor multiplies the gradient of every channel of the weight block and of the bias.
    struct Variant {
        edgeist::OptimizerKind optimizer;
        float clip_norm;
    };
    std::size_t clipped_steps = 0;
    std::vector<std::vector<std::byte>> trained_images;
    for (const auto& variant : { Variant { edgeist::OptimizerKind::Sgd, 0.0F }, Variant { edgeist::OptimizerKind::Momentum, 0.0F },
             Variant { edgeist::OptimizerKind::Sgd, 0.25F }, Variant { edgeist::OptimizerKind::Momentum, 0.25F } }) {
        const auto optimizer = variant.optimizer;
        BuildOptions options;
        options.encoding = DataEncodingId::Int8;
        options.input_scale = in_scale;
        options.input_zero_point = static_cast<std::int16_t>(in_zero);
        const auto built = build_model({ linear(5, 3).scales(row_scales).bias_as(DataEncodingId::Float32).quant(out_scale, out_zero) }, options);
        TrainingPlan plan;
        plan.config = int8_config();
        plan.config.mode = edgeist::RuntimeMode::FullTraining;
        plan.config.optimizer = optimizer;
        plan.config.loss = edgeist::LossKind::MeanSquaredError;
        plan.config.learning_rate = 0.05F;
        plan.config.micro_batch_size = 2;
        plan.config.gradient_clip_norm = variant.clip_norm;
        plan.targets = TargetMode::Regression;
        plan.samples = 6;
        const auto run = train_model(built, plan);
        trained_images.push_back(run.trainable);

        // The same in plain loops.
        std::vector<int> wq(15);
        for (std::size_t i = 0; i < 15U; ++i) {
            wq[i] = static_cast<std::int8_t>(built.trainable[i]);
        }
        std::vector<float> bias(3);
        std::memcpy(bias.data(), built.trainable.data() + 15, 3U * sizeof(float));
        std::vector<float> momentum(18, 0.0F);
        const auto precise = [](float g) { return static_cast<float>(ref_quantize(g, 1.0F / 64.0F, 0)) * (1.0F / 64.0F); };
        std::vector<float> losses;
        std::uint32_t trained = 0;
        for (std::size_t start = 0; start < 6U; start += 2U) {
            std::vector<float> gw(15, 0.0F);
            std::vector<float> gb(3, 0.0F);
            for (std::size_t s = start; s < start + 2U; ++s) {
                const auto input = exact_inputs(5, s);
                const auto target = exact_targets(3, s, TargetMode::Regression);
                std::array<float, 5> x {};
                std::array<int, 5> xq {};
                for (std::size_t i = 0; i < 5U; ++i) {
                    xq[i] = ref_quantize(input[i], in_scale, in_zero);
                    x[i] = static_cast<float>(xq[i] - in_zero) * in_scale;
                }
                float loss = 0.0F;
                std::array<float, 3> g {};
                for (std::size_t o = 0; o < 3U; ++o) {
                    std::int64_t acc = 0;
                    for (std::size_t i = 0; i < 5U; ++i) {
                        acc += static_cast<std::int64_t>(xq[i] - in_zero) * wq[o * 5U + i];
                    }
                    const int yq = ref_quantize(static_cast<float>(acc) * in_scale * row_scales[o] + bias[o], out_scale, out_zero);
                    const float y = static_cast<float>(yq - out_zero) * out_scale;
                    const float diff = y - target[o];
                    loss += diff * diff;
                    g[o] = precise((2.0F / 3.0F) * diff);
                }
                losses.push_back(loss / 3.0F);
                for (std::size_t o = 0; o < 3U; ++o) {
                    gb[o] += g[o];
                    for (std::size_t i = 0; i < 5U; ++i) {
                        gw[o * 5U + i] += g[o] * x[i];
                    }
                }
                for (auto& v : gw) {
                    v = precise(v);
                }
                for (auto& v : gb) {
                    v = precise(v);
                }
                ++trained;
            }
            (void)trained;
            // The clip factor: min(1, clip_norm / (norm + 1e-6)), the norm over the averaged
            // gradients in the order of the blocks, weights before bias, summed in float32.
            float factor = 1.0F;
            if (variant.clip_norm > 0.0F) {
                float square_sum = 0.0F;
                for (const float v : gw) {
                    const float averaged = v * 0.5F;
                    square_sum += averaged * averaged;
                }
                for (const float v : gb) {
                    const float averaged = v * 0.5F;
                    square_sum += averaged * averaged;
                }
                const float ratio = variant.clip_norm / (std::sqrt(square_sum) + 1.0e-6F);
                factor = ratio < 1.0F ? ratio : 1.0F;
                clipped_steps += factor < 1.0F ? 1U : 0U;
            }
            const auto step = [&](std::size_t index, float param, float grad) {
                if (optimizer == edgeist::OptimizerKind::Sgd) {
                    return param - 0.05F * grad;
                }
                momentum[index] = 0.9F * momentum[index] + grad;
                return param - 0.05F * momentum[index];
            };
            for (std::size_t i = 0; i < 15U; ++i) {
                const float scale = row_scales[i / 5U];
                wq[i] = ref_quantize(step(i, static_cast<float>(wq[i]) * scale, gw[i] * 0.5F * factor), scale, 0);
            }
            for (std::size_t o = 0; o < 3U; ++o) {
                bias[o] = step(15U + o, bias[o], gb[o] * 0.5F * factor);
            }
        }
        const std::string what = std::string(optimizer == edgeist::OptimizerKind::Sgd ? "sgd" : "momentum") + (variant.clip_norm > 0.0F ? ", clipped" : "");
        for (std::size_t i = 0; i < 15U; ++i) {
            EXPECT_EQ(static_cast<int>(static_cast<std::int8_t>(run.trainable[i])), wq[i]);
        }
        std::vector<float> trained_bias(3);
        std::memcpy(trained_bias.data(), run.trainable.data() + 15, 3U * sizeof(float));
        expect_same_bits(trained_bias, bias, what + " bias");
        expect_same_bits(run.losses, losses, what + " losses");
    }
    // Clipping took effect, on the int8 weights with their channel scales and on the float32 bias.
    EXPECT_TRUE(clipped_steps >= 4U);
    for (std::size_t optimizer = 0; optimizer < 2U; ++optimizer) {
        const auto& plain = trained_images.at(optimizer);
        const auto& clipped = trained_images.at(2U + optimizer);
        EXPECT_TRUE(!std::equal(plain.begin(), plain.begin() + 15, clipped.begin()));
        EXPECT_TRUE(!std::equal(plain.begin() + 15, plain.end(), clipped.begin() + 15));
    }
}
#endif

} // namespace

int main()
{
    RUN_TEST(test_quantize_with_zero_point);
    RUN_TEST(test_linear_against_plain_loops);
    RUN_TEST(test_conv_against_plain_loops);
    RUN_TEST(test_sums_beyond_int32);
    RUN_TEST(test_weight_scales_on_the_float_path);
    RUN_TEST(test_backward_against_plain_loops);
    RUN_TEST(test_activations_against_plain_loops);
    RUN_TEST(test_pooling_against_plain_loops);
    RUN_TEST(test_other_layers_against_plain_loops);
    RUN_TEST(test_golden_mobilenet_block);
    RUN_TEST(test_golden_activation_layers);
    RUN_TEST(test_golden_residual_block);
    RUN_TEST(test_golden_partial_scales);
    RUN_TEST(test_golden_saturation);
    RUN_TEST(test_inference_u8);
    RUN_TEST(test_models_without_scales_compute_what_they_did);
    RUN_TEST(test_default_scales_change_nothing);
    RUN_TEST(test_what_init_rejects);
#if EDGEIST_ENABLE_TRAINING
    RUN_TEST(test_training_without_scales_computes_what_it_did);
    RUN_TEST(test_golden_head_training);
    RUN_TEST(test_golden_training_on_8bit_input);
    RUN_TEST(test_gradients_through_quantised_layers);
    RUN_TEST(test_head_training_against_plain_loops);
#endif
    return testsupport::finish("quantisation");
}
