// The hardware-independent half of the NNLite backend of the PSOC Edge
// (platform/psoc_edge: nnlite_plan.hpp; doc/hardware_acceleration.md): what the NPU is given for a
// Linear or Conv2d layer of Edgeist.
//
// The NPU itself is not here. reference_compute() is the arithmetic of the NPU (integer
// accumulator with a 32-bit bias, one multiplier per channel with 16 bits of mantissa, rounding
// with an exact half upwards, offset, clamp); the tests plan and stage random int8 layers, run that
// model and compare with the software kernel: every output element within one quantisation step,
// and nearly all of them equal. They also pin what the plan refuses, the layouts, the buffer sizes
// and the order of the buffers in the workspace, which the NPU depends on. The comparison with
// the real NPU runs on the kit (boards/psoc-edge-e84-ai, README): there the NPU computed what
// reference_compute() computes.

#include "edgeist/platform/psoc_edge/nnlite_plan.hpp"

#include "random_tensors.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace testsupport;
using edgeist::ActivationKind;
using edgeist::Conv2dOperation;
using edgeist::ConstTypedTensorView;
using edgeist::LinearOperation;
using edgeist::MutableTypedTensorView;
using edgeist::NumericDataType;
namespace layers = edgeist::layers;
namespace nnlite = edgeist::platform::psoc_edge::nnlite;
using nnlite::Refusal;

// --- Random int8 layers ---------------------------------------------------------------------------

struct Layer {
    std::vector<std::int8_t> input;
    std::vector<std::int8_t> weights;
    std::vector<float> bias;
    std::vector<float> scales; // none, one, or one per output channel
    std::vector<std::int8_t> output;
    float input_scale { 1.0F / 64.0F };
    int input_zero_point { 0 };
    float weight_scale { 1.0F / 64.0F }; // of the weight view: used without `scales`
    float output_scale { 1.0F / 16.0F };
    int output_zero_point { 0 };
    ActivationKind activation { ActivationKind::None };

    [[nodiscard]] auto input_view() const -> ConstTypedTensorView
    {
        return { edgeist::ConstByteSpan(reinterpret_cast<const std::byte*>(input.data()), input.size()), NumericDataType::Int8, input.size(), input_scale,
            input_zero_point };
    }
    [[nodiscard]] auto weight_view() const -> ConstTypedTensorView
    {
        return { edgeist::ConstByteSpan(reinterpret_cast<const std::byte*>(weights.data()), weights.size()), NumericDataType::Int8, weights.size(),
            weight_scale, 0 };
    }
    [[nodiscard]] auto bias_view() const -> ConstTypedTensorView
    {
        return { edgeist::ConstByteSpan(reinterpret_cast<const std::byte*>(bias.data()), bias.size() * sizeof(float)), NumericDataType::Float32, bias.size(),
            1.0F, 0 };
    }
    [[nodiscard]] auto output_view() -> MutableTypedTensorView
    {
        return { edgeist::ByteSpan(reinterpret_cast<std::byte*>(output.data()), output.size()), NumericDataType::Int8, output.size(), output_scale,
            output_zero_point };
    }
    [[nodiscard]] auto weight_scales() const -> layers::WeightScales
    {
        return { reinterpret_cast<const std::byte*>(scales.data()), scales.size() };
    }
};

auto random_int8(Rng& rng, std::size_t count) -> std::vector<std::int8_t>
{
    std::vector<std::int8_t> values(count);
    for (auto& value : values) {
        value = static_cast<std::int8_t>(static_cast<int>(rng.range(0U, 255U)) - 128);
    }
    return values;
}

auto uniform(Rng& rng, float low, float high) -> float
{
    return low + (high - low) * static_cast<float>(rng.range(0U, 1000000U)) / 1000000.0F;
}

// A layer whose outputs spread over the int8 range: the output scale follows from the spread of
// the accumulator, as a calibration would choose it. `scale_kind`: 0 no weight scales, 1 one for
// the layer, 2 one per output channel.
auto random_layer(Rng& rng, std::size_t input_elements, std::size_t weight_elements, std::size_t channels, std::size_t output_elements, std::size_t taps,
    int scale_kind, ActivationKind activation) -> Layer
{
    Layer layer;
    layer.input = random_int8(rng, input_elements);
    layer.weights = random_int8(rng, weight_elements);
    layer.output.assign(output_elements, 0);
    layer.input_scale = uniform(rng, 0.004F, 0.05F);
    layer.input_zero_point = static_cast<int>(rng.range(0U, 255U)) - 128;
    layer.weight_scale = uniform(rng, 0.002F, 0.02F);
    if (scale_kind == 1) {
        layer.scales = { uniform(rng, 0.002F, 0.02F) };
    } else if (scale_kind == 2) {
        for (std::size_t channel = 0; channel < channels; ++channel) {
            layer.scales.push_back(uniform(rng, 0.002F, 0.02F));
        }
    }
    // Standard deviation of a sum of `taps` products of uniform int8 values: about 74 * 74 * sqrt(taps).
    const float spread = 74.0F * 74.0F * std::sqrt(static_cast<float>(taps)) * layer.input_scale * 0.011F;
    layer.output_scale = spread / uniform(rng, 30.0F, 90.0F);
    layer.output_zero_point = activation == ActivationKind::None ? static_cast<int>(rng.range(0U, 255U)) - 128 : -128;
    if (activation == ActivationKind::ReLU6) {
        layer.output_scale = 6.0F / uniform(rng, 200.0F, 320.0F); // 6 inside and outside the range
    }
    for (std::size_t channel = 0; channel < channels; ++channel) {
        layer.bias.push_back(uniform(rng, -1.0F, 1.0F) * spread);
    }
    layer.activation = activation;
    return layer;
}

struct Difference {
    std::size_t elements { 0 };
    std::size_t different { 0 };
    int largest { 0 };
};

auto compare(const std::vector<std::int8_t>& actual, const std::vector<std::int8_t>& expected, Difference& total) -> void
{
    EXPECT_EQ(actual.size(), expected.size());
    for (std::size_t i = 0; i < std::min(actual.size(), expected.size()); ++i) {
        const int difference = std::abs(static_cast<int>(actual[i]) - static_cast<int>(expected[i]));
        ++total.elements;
        total.different += difference != 0 ? 1U : 0U;
        total.largest = std::max(total.largest, difference);
    }
}

// Plans and stages an operation, runs the reference model and stores its output in the operation's
// output tensor; the buffers are laid out as the backend lays out its workspace.
template <typename Operation>
auto run_reference(const Operation& operation, const nnlite::LayerPlan& plan) -> bool
{
    const auto regions = nnlite::regions_of(plan);
    std::vector<std::byte> workspace(regions.total + 64U, std::byte { 0x77 });
    // The buffers start on cache lines and do not overlap.
    EXPECT_EQ(regions.input % nnlite::kCacheLine, 0U);
    EXPECT_EQ(regions.weights % nnlite::kCacheLine, 0U);
    EXPECT_EQ(regions.bias % nnlite::kCacheLine, 0U);
    EXPECT_EQ(regions.multipliers % nnlite::kCacheLine, 0U);
    EXPECT_EQ(regions.output % nnlite::kCacheLine, 0U);
    EXPECT_EQ(regions.output_bytes % nnlite::kCacheLine, 0U);
    // The order: input, a guard, bias, multipliers, weights, a guard, output.
    EXPECT_EQ(regions.input, 0U);
    EXPECT_TRUE(regions.bias >= plan.input_elements + nnlite::kGuard);
    EXPECT_TRUE(regions.multipliers - regions.bias >= (plan.channels_out + 3U) / 4U * 4U * sizeof(std::int32_t));
    EXPECT_TRUE(regions.weights - regions.multipliers >= plan.channels_out * sizeof(float));
    EXPECT_TRUE(regions.parameters_end - regions.weights >= plan.weight_elements);
    EXPECT_EQ(regions.parameters_end % nnlite::kCacheLine, 0U);
    EXPECT_EQ(regions.output, regions.parameters_end + nnlite::kGuard);
    EXPECT_TRUE(regions.output_bytes >= plan.output_elements);
    EXPECT_EQ(regions.total, regions.output + regions.output_bytes);

    auto* input = reinterpret_cast<std::int8_t*>(workspace.data() + regions.input);
    auto* weights = reinterpret_cast<std::int8_t*>(workspace.data() + regions.weights);
    auto* bias = reinterpret_cast<std::int32_t*>(workspace.data() + regions.bias);
    auto* multipliers = reinterpret_cast<float*>(workspace.data() + regions.multipliers);
    auto* output = reinterpret_cast<std::int8_t*>(workspace.data() + regions.output);
    nnlite::stage_input(operation, plan, input);
    nnlite::stage_weights(operation, plan, weights);
    if (!nnlite::stage_parameters(operation, plan, bias, multipliers)) {
        return false;
    }
    nnlite::reference_compute(plan, input, weights, bias, multipliers, output);
    nnlite::store_output(operation, plan, output);
    for (std::size_t i = regions.total; i < workspace.size(); ++i) {
        EXPECT_TRUE(workspace[i] == std::byte { 0x77 }); // nothing written behind the regions
    }
    return true;
}

constexpr std::array<ActivationKind, 3> kClamps { ActivationKind::None, ActivationKind::ReLU, ActivationKind::ReLU6 };

// --- The pieces of a plan -----------------------------------------------------------------------------

void test_multiplier_bias_and_clip()
{
    // The multiplier: scale_in * weight_scale / scale_out.
    EXPECT_TRUE(nnlite::output_multiplier(0.5F, 0.25F, 0.125F) == 1.0F);
    EXPECT_NEAR(nnlite::output_multiplier(6.0F / 255.0F, 0.01F, 6.0F / 255.0F), 0.01, 1.0e-9);
    // 16 bits of mantissa: a power of two and a 16-bit fraction are kept, more bits are rounded.
    EXPECT_TRUE(nnlite::multiplier_as_used(0.25F) == 0.25);
    EXPECT_TRUE(nnlite::multiplier_as_used(0.75F) == 0.75);
    EXPECT_TRUE(nnlite::multiplier_as_used(40001.0F / 65536.0F) == 40001.0 / 65536.0);
    const float fine = 0.5F + 1.0F / 16777216.0F * 3.0F; // 0.5 + 3 * 2^-24
    EXPECT_TRUE(nnlite::multiplier_as_used(fine) == 0.5);
    for (const float multiplier : { 0.001234567F, 0.0987654F, 0.6180339F, 0.999999F }) {
        EXPECT_NEAR(nnlite::multiplier_as_used(multiplier) / static_cast<double>(multiplier), 1.0, 1.0 / 65536.0);
    }
    EXPECT_TRUE(nnlite::multiplier_as_used(0.0F) == 0.0);

    // The bias in accumulator units: rounded, a half away from zero.
    std::int32_t units = 0;
    EXPECT_TRUE(nnlite::bias_in_accumulator_units(1.0F, 0.5F, 0.25F, units));
    EXPECT_EQ(units, 8);
    EXPECT_TRUE(nnlite::bias_in_accumulator_units(-0.3125F, 0.5F, 0.25F, units)); // -2.5 units
    EXPECT_EQ(units, -3);
    EXPECT_TRUE(nnlite::bias_in_accumulator_units(0.3125F, 0.5F, 0.25F, units));
    EXPECT_EQ(units, 3);
    EXPECT_TRUE(nnlite::bias_in_accumulator_units(0.0F, 0.01F, 0.01F, units));
    EXPECT_EQ(units, 0);
    EXPECT_TRUE(!nnlite::bias_in_accumulator_units(1.0e6F, 0.01F, 0.01F, units)); // 1e10 units
    EXPECT_TRUE(!nnlite::bias_in_accumulator_units(-1.0e6F, 0.01F, 0.01F, units));
    EXPECT_TRUE(!nnlite::bias_in_accumulator_units(std::numeric_limits<float>::quiet_NaN(), 0.01F, 0.01F, units));
    EXPECT_TRUE(!nnlite::bias_in_accumulator_units(std::numeric_limits<float>::infinity(), 0.01F, 0.01F, units));
    EXPECT_TRUE(!nnlite::bias_in_accumulator_units(1.0F, 0.0F, 0.01F, units));

    // The clamp of a fused activation: the stored values of 0 and of 6.
    std::int16_t low = 0;
    std::int16_t high = 0;
    EXPECT_TRUE(nnlite::clip_range(ActivationKind::None, 0.1F, 5, low, high));
    EXPECT_EQ(low, -128);
    EXPECT_EQ(high, 127);
    EXPECT_TRUE(nnlite::clip_range(ActivationKind::ReLU, 0.1F, 5, low, high));
    EXPECT_EQ(low, 5);
    EXPECT_EQ(high, 127);
    EXPECT_TRUE(nnlite::clip_range(ActivationKind::ReLU6, 6.0F / 255.0F, -128, low, high));
    EXPECT_EQ(low, -128);
    EXPECT_EQ(high, 127);
    EXPECT_TRUE(nnlite::clip_range(ActivationKind::ReLU6, 0.1F, -100, low, high)); // 6 is 60 steps
    EXPECT_EQ(low, -100);
    EXPECT_EQ(high, -40);
    EXPECT_TRUE(nnlite::clip_range(ActivationKind::ReLU6, 0.01F, 0, low, high)); // 6 is beyond the range
    EXPECT_EQ(low, 0);
    EXPECT_EQ(high, 127);
    for (const auto activation : { ActivationKind::Sigmoid, ActivationKind::Tanh, ActivationKind::HardSigmoid, ActivationKind::HardSwish }) {
        EXPECT_TRUE(!nnlite::clip_range(activation, 0.1F, 0, low, high));
    }
}

// --- Linear -------------------------------------------------------------------------------------------

void test_linear_against_the_software_kernel()
{
    Rng rng(101);
    Difference total;
    for (int round = 0; round < 60; ++round) {
        const std::uint32_t inputs = rng.range(1U, 70U);
        const std::uint32_t outputs = rng.range(1U, 12U);
        const auto activation = kClamps[rng.range(0U, 2U)];
        auto layer = random_layer(rng, inputs, static_cast<std::size_t>(inputs) * outputs, outputs, outputs, inputs, round % 3, activation);
        const LinearOperation operation { layer.input_view(), layer.weight_view(), layer.bias_view(), layer.output_view(), inputs, outputs, activation,
            layer.weight_scales() };
        EXPECT_OK(edgeist::compute_in_software(operation));
        const auto expected = layer.output;

        nnlite::LayerPlan plan;
        const auto refusal = nnlite::plan_linear(operation, plan);
        if (refusal != Refusal::None) {
            fail("a Linear layer of a usual model is planned", __FILE__, __LINE__, nnlite::refusal_text(refusal));
            continue;
        }
        EXPECT_TRUE(plan.fetch == nnlite::Fetch::ChannelMinor);
        EXPECT_EQ(plan.input_width, inputs);
        EXPECT_EQ(plan.input_height, 1U);
        EXPECT_EQ(plan.input_channels, 1U);
        EXPECT_EQ(plan.input_elements, inputs);
        EXPECT_EQ(plan.pad_width, 0U);
        EXPECT_EQ(plan.pad_height, 0U);
        EXPECT_EQ(plan.filter_width, inputs);
        EXPECT_EQ(plan.repeats, outputs);
        EXPECT_EQ(plan.weights_per_fetch, inputs);
        EXPECT_EQ(plan.stride_width, 0U);
        EXPECT_EQ(plan.output_channels_register, 1U);
        EXPECT_EQ(plan.input_offset, -layer.input_zero_point);
        EXPECT_EQ(plan.pad_value, layer.input_zero_point);
        EXPECT_EQ(plan.output_offset, layer.output_zero_point);
        std::fill(layer.output.begin(), layer.output.end(), static_cast<std::int8_t>(99));
        EXPECT_TRUE(run_reference(operation, plan));
        compare(layer.output, expected, total);
    }
    EXPECT_TRUE(total.elements > 300U);
    EXPECT_TRUE(total.largest <= 1); // one quantisation step
    EXPECT_TRUE(total.different * 20U < total.elements); // and rarely: fewer than 5 % of the elements
    std::cout << "    Linear: " << total.different << " of " << total.elements << " elements differ by one step\n";
}

// --- Conv2d -------------------------------------------------------------------------------------------

struct Shape {
    layers::Conv2DParams params;
};

auto random_conv(Rng& rng, bool depthwise) -> layers::Conv2DParams
{
    layers::Conv2DParams p;
    p.channels_in = depthwise ? rng.range(2U, 14U) : rng.range(1U, 6U);
    p.channels_out = depthwise ? p.channels_in : rng.range(1U, 13U);
    p.groups = depthwise ? p.channels_in : 1U;
    p.kernel_h = rng.range(1U, 3U);
    p.kernel_w = rng.range(1U, 3U);
    p.input_h = rng.range(p.kernel_h, 9U);
    p.input_w = rng.range(p.kernel_w, 9U);
    p.pad_h = rng.range(0U, p.kernel_h); // up to a whole kernel: footprints of padding alone
    p.pad_w = rng.range(0U, p.kernel_w);
    p.stride_h = rng.range(1U, 3U);
    p.stride_w = rng.range(1U, 3U);
    p.output_h = (p.input_h + 2U * p.pad_h - p.kernel_h) / p.stride_h + 1U;
    p.output_w = (p.input_w + 2U * p.pad_w - p.kernel_w) / p.stride_w + 1U;
    return p;
}

void run_conv_rounds(bool depthwise, std::uint64_t seed, const char* name)
{
    Rng rng(seed);
    Difference total;
    for (int round = 0; round < 80; ++round) {
        auto p = random_conv(rng, depthwise);
        p.activation = kClamps[rng.range(0U, 2U)];
        const std::size_t taps = static_cast<std::size_t>(p.channels_in / p.groups) * p.kernel_h * p.kernel_w;
        auto layer = random_layer(rng, static_cast<std::size_t>(p.channels_in) * p.input_h * p.input_w, taps * p.channels_out, p.channels_out,
            static_cast<std::size_t>(p.channels_out) * p.output_h * p.output_w, taps, round % 3, p.activation);
        const Conv2dOperation operation { layer.input_view(), layer.weight_view(), layer.bias_view(), layer.output_view(), p, layer.weight_scales() };
        EXPECT_OK(edgeist::compute_in_software(operation));
        const auto expected = layer.output;

        nnlite::LayerPlan plan;
        const auto refusal = nnlite::plan_conv2d(operation, plan);
        if (refusal != Refusal::None) {
            fail("a convolution of a usual model is planned", __FILE__, __LINE__, nnlite::refusal_text(refusal));
            continue;
        }
        EXPECT_TRUE(plan.fetch == (depthwise ? nnlite::Fetch::DepthwiseStriped : nnlite::Fetch::ChannelMinor));
        EXPECT_EQ(plan.repeats, depthwise ? 1U : p.channels_out);
        EXPECT_EQ(plan.weights_per_fetch, p.kernel_h * p.kernel_w * p.channels_in);
        EXPECT_EQ(plan.output_channels_register, depthwise ? p.channels_out : 1U);
        EXPECT_EQ(plan.pad_value, layer.input_zero_point); // a padded position adds nothing
        EXPECT_EQ(plan.input_height, p.input_h);
        EXPECT_EQ(plan.input_width, p.input_w);
        EXPECT_EQ(plan.input_elements, static_cast<std::size_t>(p.input_h) * p.input_w * p.channels_in);
        EXPECT_EQ(plan.pad_height, p.pad_h);
        EXPECT_EQ(plan.pad_width, p.pad_w);
        std::fill(layer.output.begin(), layer.output.end(), static_cast<std::int8_t>(99));
        EXPECT_TRUE(run_reference(operation, plan));
        compare(layer.output, expected, total);
    }
    EXPECT_TRUE(total.elements > 2000U);
    EXPECT_TRUE(total.largest <= 1);
    EXPECT_TRUE(total.different * 20U < total.elements);
    std::cout << "    " << name << ": " << total.different << " of " << total.elements << " elements differ by one step\n";
}

void test_conv2d_against_the_software_kernel()
{
    run_conv_rounds(false, 202, "Conv2d, one group");
}

void test_depthwise_against_the_software_kernel()
{
    run_conv_rounds(true, 303, "Conv2d, depthwise");
}

// --- Layouts --------------------------------------------------------------------------------------------

// What the NPU reads: activations row, column, channel; weights of one group as filter, row, column,
// channel; depthwise weights in stripes of four channels (the example of Infineon's
// documentation: two rows, two columns, here with six channels).
void test_layouts()
{
    // Input 2 channels x 2 rows x 3 columns, channel major: value = 10 * channel + position.
    layers::Conv2DParams p;
    p.channels_in = 2;
    p.channels_out = 3;
    p.input_h = 2;
    p.input_w = 3;
    p.kernel_h = 1;
    p.kernel_w = 2;
    p.output_h = 2;
    p.output_w = 2;
    Layer layer;
    for (int channel = 0; channel < 2; ++channel) {
        for (int position = 0; position < 6; ++position) {
            layer.input.push_back(static_cast<std::int8_t>(10 * channel + position));
        }
    }
    // Weights (filter, channel, row, column): value = 100 * filter / 4 ... kept small: 20 * filter + 4 * channel + column.
    for (int filter = 0; filter < 3; ++filter) {
        for (int channel = 0; channel < 2; ++channel) {
            for (int column = 0; column < 2; ++column) {
                layer.weights.push_back(static_cast<std::int8_t>(20 * filter + 4 * channel + column));
            }
        }
    }
    layer.bias = { 0.0F, 0.0F, 0.0F };
    layer.output.assign(12, 0);
    Conv2dOperation operation { layer.input_view(), layer.weight_view(), layer.bias_view(), layer.output_view(), p, {} };
    nnlite::LayerPlan plan;
    EXPECT_TRUE(nnlite::plan_conv2d(operation, plan) == Refusal::None);
    std::vector<std::int8_t> staged(12, 0);
    nnlite::stage_input(operation, plan, staged.data());
    EXPECT_TRUE((staged == std::vector<std::int8_t> { 0, 10, 1, 11, 2, 12, 3, 13, 4, 14, 5, 15 }));
    nnlite::stage_weights(operation, plan, staged.data());
    EXPECT_TRUE((staged == std::vector<std::int8_t> { 0, 4, 1, 5, 20, 24, 21, 25, 40, 44, 41, 45 }));
    // What the NPU writes (row, column, channel) goes back channel major.
    std::vector<std::int8_t> written;
    for (int position = 0; position < 4; ++position) {
        for (int channel = 0; channel < 3; ++channel) {
            written.push_back(static_cast<std::int8_t>(10 * channel + position));
        }
    }
    nnlite::store_output(operation, plan, written.data());
    EXPECT_TRUE((layer.output == std::vector<std::int8_t> { 0, 1, 2, 3, 10, 11, 12, 13, 20, 21, 22, 23 }));

    // Depthwise, six channels with a 2 x 2 kernel: weight (channel, position) = 10 * channel + position.
    layers::Conv2DParams d;
    d.channels_in = 6;
    d.channels_out = 6;
    d.groups = 6;
    d.input_h = 2;
    d.input_w = 2;
    d.kernel_h = 2;
    d.kernel_w = 2;
    d.output_h = 1;
    d.output_w = 1;
    Layer depthwise;
    depthwise.input.assign(24, 1);
    for (int channel = 0; channel < 6; ++channel) {
        for (int position = 0; position < 4; ++position) {
            depthwise.weights.push_back(static_cast<std::int8_t>(10 * channel + position));
        }
    }
    depthwise.bias.assign(6, 0.0F);
    depthwise.output.assign(6, 0);
    operation = Conv2dOperation { depthwise.input_view(), depthwise.weight_view(), depthwise.bias_view(), depthwise.output_view(), d, {} };
    EXPECT_TRUE(nnlite::plan_conv2d(operation, plan) == Refusal::None);
    EXPECT_TRUE(plan.fetch == nnlite::Fetch::DepthwiseStriped);
    std::vector<std::int8_t> stripes(24, 0);
    nnlite::stage_weights(operation, plan, stripes.data());
    // Stripe of channels 0 to 3: position, then channel; then the stripe of channels 4 and 5.
    EXPECT_TRUE((stripes == std::vector<std::int8_t> { 0, 10, 20, 30, 1, 11, 21, 31, 2, 12, 22, 32, 3, 13, 23, 33, 40, 50, 41, 51, 42, 52, 43, 53 }));

    // The bias is padded to four values, the multipliers are one per channel.
    std::vector<std::int32_t> bias(8, 7);
    std::vector<float> multipliers(6, 0.0F);
    depthwise.bias = { 1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F };
    depthwise.input_scale = 0.5F;
    depthwise.weight_scale = 0.5F;
    depthwise.output_scale = 1.0F;
    operation = Conv2dOperation { depthwise.input_view(), depthwise.weight_view(), depthwise.bias_view(), depthwise.output_view(), d, {} };
    EXPECT_TRUE(nnlite::stage_parameters(operation, plan, bias.data(), multipliers.data()));
    EXPECT_TRUE((bias == std::vector<std::int32_t> { 4, 8, 12, 16, 20, 24, 0, 0 }));
    EXPECT_TRUE((multipliers == std::vector<float>(6, 0.25F)));
    EXPECT_EQ(nnlite::regions_of(plan).multipliers - nnlite::regions_of(plan).bias, 32U); // 8 x 4 bytes, one cache line
}

// Where the buffers lie in the workspace. On the kit, with the bias behind the weights, a bias
// word one to three fetch words (of 16 bytes) behind the last word of the weights reached the NPU
// wrongly in some layers (doc/hardware_acceleration.md, section 3.5). Nothing that the NPU fetches
// may therefore follow the weights or the activations: bias and multipliers lie in front of the
// weights, and a guard follows both streamed buffers.
void test_order_of_the_buffers()
{
    Rng rng(606);
    // A convolution that failed on the kit with the bias behind the weights: 5 filters of 1 x 3 x 10
    // weights (150 bytes; the bias word of filter 4 then lay 2 words behind their last word).
    layers::Conv2DParams p;
    p.channels_in = 10;
    p.channels_out = 5;
    p.input_h = 6;
    p.input_w = 7;
    p.kernel_w = 3;
    p.pad_w = 2;
    p.output_h = 6;
    p.output_w = 9;
    auto layer = random_layer(rng, 10U * 6U * 7U, 150U, 5U, 5U * 54U, 30U, 2, ActivationKind::None);
    const Conv2dOperation operation { layer.input_view(), layer.weight_view(), layer.bias_view(), layer.output_view(), p, layer.weight_scales() };
    nnlite::LayerPlan plan;
    EXPECT_TRUE(nnlite::plan_conv2d(operation, plan) == Refusal::None);
    const auto regions = nnlite::regions_of(plan);
    EXPECT_EQ(plan.input_elements, 420U);
    EXPECT_EQ(regions.input, 0U);
    EXPECT_EQ(regions.bias, 448U + 64U); // 420 bytes of input on cache lines, the guard
    EXPECT_EQ(regions.multipliers, regions.bias + 32U); // 5 bias values as 8
    EXPECT_EQ(regions.weights, regions.multipliers + 32U); // 5 multipliers
    EXPECT_EQ(regions.parameters_end, regions.weights + 160U); // 150 weights
    EXPECT_EQ(regions.output, regions.parameters_end + 64U); // the guard
    EXPECT_EQ(regions.output_bytes, 288U); // 270 output elements
    EXPECT_EQ(regions.total, regions.output + 288U);
    EXPECT_TRUE(nnlite::kGuard >= 4U * 16U);
    // The bias words and the multipliers end before the weights begin; behind the last byte of the
    // weights and behind the last byte of the activation map at least a guard is free.
    EXPECT_TRUE(regions.bias + 8U * sizeof(std::int32_t) <= regions.multipliers);
    EXPECT_TRUE(regions.multipliers + 5U * sizeof(float) <= regions.weights);
    EXPECT_TRUE(regions.output - (regions.weights + plan.weight_elements) >= nnlite::kGuard);
    EXPECT_TRUE(regions.bias - (regions.input + plan.input_elements) >= nnlite::kGuard);
}

// The reference model rounds acc * multiplier as the NPU does: to the nearest integer, an exact
// half upwards. The software rounds a half away from zero: one step apart for -0.5 and -1.5.
void test_rounding_of_the_reference_model()
{
    Layer layer;
    layer.input = { 1 };
    layer.weights = { 1, -1, 3, -3, 2, -2 }; // accumulators 1, -1, 3, -3, 2, -2
    layer.bias.assign(6, 0.0F);
    layer.output.assign(6, 0);
    layer.input_scale = 0.5F; // multiplier 0.5 * 1 / 1: products 0.5, -0.5, 1.5, -1.5, 1, -1
    layer.weight_scale = 1.0F;
    layer.output_scale = 1.0F;
    const LinearOperation operation { layer.input_view(), layer.weight_view(), layer.bias_view(), layer.output_view(), 1U, 6U, ActivationKind::None, {} };
    EXPECT_OK(edgeist::compute_in_software(operation));
    EXPECT_TRUE((layer.output == std::vector<std::int8_t> { 1, -1, 2, -2, 1, -1 }));
    nnlite::LayerPlan plan;
    EXPECT_TRUE(nnlite::plan_linear(operation, plan) == Refusal::None);
    EXPECT_TRUE(run_reference(operation, plan));
    EXPECT_TRUE((layer.output == std::vector<std::int8_t> { 1, 0, 2, -1, 1, -1 }));
}

// --- What is refused ------------------------------------------------------------------------------------

void test_what_the_plan_refuses()
{
    Rng rng(404);
    nnlite::LayerPlan plan;
    const auto conv_params = [] {
        layers::Conv2DParams p;
        p.channels_in = 4;
        p.channels_out = 4;
        p.input_h = 5;
        p.input_w = 5;
        p.kernel_h = 3;
        p.kernel_w = 3;
        p.pad_h = 1;
        p.pad_w = 1;
        p.output_h = 5;
        p.output_w = 5;
        return p;
    };
    const auto conv_layer = [&](const layers::Conv2DParams& p) {
        const std::size_t taps = static_cast<std::size_t>(p.channels_in / p.groups) * p.kernel_h * p.kernel_w;
        return random_layer(rng, static_cast<std::size_t>(p.channels_in) * p.input_h * p.input_w, taps * p.channels_out, p.channels_out,
            static_cast<std::size_t>(p.channels_out) * p.output_h * p.output_w, taps, 2, ActivationKind::None);
    };
    const auto refusal_of = [&](Layer& layer, const layers::Conv2DParams& p) {
        return nnlite::plan_conv2d(Conv2dOperation { layer.input_view(), layer.weight_view(), layer.bias_view(), layer.output_view(), p, layer.weight_scales() },
            plan);
    };
    {
        auto p = conv_params();
        auto layer = conv_layer(p);
        EXPECT_TRUE(refusal_of(layer, p) == Refusal::None);
    }
    // Fused activations that are not a clamp.
    for (const auto activation : { ActivationKind::Sigmoid, ActivationKind::Tanh, ActivationKind::HardSigmoid, ActivationKind::HardSwish }) {
        auto p = conv_params();
        p.activation = activation;
        auto layer = conv_layer(p);
        EXPECT_TRUE(refusal_of(layer, p) == Refusal::Activation);
    }
    // Dilation.
    {
        auto p = conv_params();
        p.dilation_h = 2;
        auto layer = conv_layer(p);
        EXPECT_TRUE(refusal_of(layer, p) == Refusal::Dilation);
    }
    // Groups: two groups of two channels, and a depthwise convolution with two output channels per input channel.
    {
        auto p = conv_params();
        p.groups = 2;
        auto layer = conv_layer(p);
        EXPECT_TRUE(refusal_of(layer, p) == Refusal::Groups);
        p = conv_params();
        p.groups = 4;
        p.channels_out = 8;
        auto multiplied = conv_layer(p);
        EXPECT_TRUE(refusal_of(multiplied, p) == Refusal::Groups);
    }
    // Shapes: a zero, a stride and a padding beyond eight bits, a row beyond 17 bits of width times channels.
    {
        auto p = conv_params();
        auto layer = conv_layer(p);
        p.stride_w = 0;
        EXPECT_TRUE(refusal_of(layer, p) == Refusal::Shape);
        p = conv_params();
        p.stride_h = 256;
        EXPECT_TRUE(refusal_of(layer, p) == Refusal::Shape);
        p = conv_params();
        p.pad_w = 256;
        EXPECT_TRUE(refusal_of(layer, p) == Refusal::Shape);
        p = conv_params();
        p.input_w = 40000; // times 4 channels: 160000 > 131071
        EXPECT_TRUE(refusal_of(layer, p) == Refusal::Shape);
    }
    // Types: the float types, a mixture, tensors that are too short.
    {
        auto p = conv_params();
        auto layer = conv_layer(p);
        Conv2dOperation operation { layer.input_view(), layer.weight_view(), layer.bias_view(), layer.output_view(), p, layer.weight_scales() };
        operation.input.type = NumericDataType::Float32;
        EXPECT_TRUE(nnlite::plan_conv2d(operation, plan) == Refusal::DataType);
        operation = Conv2dOperation { layer.input_view(), layer.weight_view(), layer.bias_view(), layer.output_view(), p, {} };
        operation.weights.type = NumericDataType::Float16;
        EXPECT_TRUE(nnlite::plan_conv2d(operation, plan) == Refusal::DataType);
        operation = Conv2dOperation { layer.input_view(), layer.weight_view(), layer.bias_view(), layer.output_view(), p, layer.weight_scales() };
        operation.output.type = NumericDataType::Float32;
        EXPECT_TRUE(nnlite::plan_conv2d(operation, plan) == Refusal::DataType);
        operation = Conv2dOperation { layer.input_view(), layer.weight_view(), layer.bias_view(), layer.output_view(), p, layer.weight_scales() };
        operation.input.bytes = operation.input.bytes.subspan(0, operation.input.bytes.size() - 1U);
        EXPECT_TRUE(nnlite::plan_conv2d(operation, plan) == Refusal::DataType);
        operation = Conv2dOperation { layer.input_view(), layer.weight_view(), layer.bias_view(), layer.output_view(), p, layer.weight_scales() };
        operation.bias.bytes = operation.bias.bytes.subspan(0, 3U * sizeof(float)); // three of four values
        operation.bias.elements = 3;
        EXPECT_TRUE(nnlite::plan_conv2d(operation, plan) == Refusal::DataType);
    }
    // Zero points outside the int8 range.
    {
        auto p = conv_params();
        auto layer = conv_layer(p);
        layer.input_zero_point = 200;
        EXPECT_TRUE(refusal_of(layer, p) == Refusal::ZeroPoint);
        layer.input_zero_point = 0;
        layer.output_zero_point = -129;
        EXPECT_TRUE(refusal_of(layer, p) == Refusal::ZeroPoint);
    }
    // Scales: an output scale so fine that a multiplier exceeds 1, one so coarse that it falls
    // below 2^-24, a scale of zero, the wrong number of weight scales.
    {
        auto p = conv_params();
        auto layer = conv_layer(p);
        const float accumulator_unit = layer.input_scale * layer.scales[1];
        layer.output_scale = accumulator_unit * 0.99F; // multiplier of channel 1: 1.0101
        EXPECT_TRUE(refusal_of(layer, p) == Refusal::Scale);
        layer.output_scale = accumulator_unit * 1.0e8F; // 1e-8 < 2^-24
        EXPECT_TRUE(refusal_of(layer, p) == Refusal::Scale);
        layer.output_scale = 0.0F;
        EXPECT_TRUE(refusal_of(layer, p) == Refusal::Scale);
        layer = conv_layer(p);
        layer.scales.pop_back(); // three scales for four channels
        EXPECT_TRUE(refusal_of(layer, p) == Refusal::Scale);
        layer = conv_layer(p);
        layer.scales[2] = -0.01F;
        EXPECT_TRUE(refusal_of(layer, p) == Refusal::Scale);
        // A multiplier of exactly 1 is the limit and is planned.
        layer = conv_layer(p);
        layer.scales = { 0.25F };
        layer.input_scale = 0.5F;
        layer.output_scale = 0.125F;
        layer.bias.assign(4, 0.5F);
        EXPECT_TRUE(refusal_of(layer, p) == Refusal::None);
    }
    // A bias beyond 32 bits of accumulator units.
    {
        auto p = conv_params();
        auto layer = conv_layer(p);
        layer.bias[3] = 3.0e9F * layer.input_scale * layer.scales[3];
        EXPECT_TRUE(refusal_of(layer, p) == Refusal::Bias);
        layer.bias[3] = std::numeric_limits<float>::infinity();
        EXPECT_TRUE(refusal_of(layer, p) == Refusal::Bias);
    }
    // Linear: sizes of 0 and beyond the register fields, types.
    {
        auto layer = random_layer(rng, 8, 24, 3, 3, 8, 1, ActivationKind::ReLU);
        LinearOperation operation { layer.input_view(), layer.weight_view(), layer.bias_view(), layer.output_view(), 8U, 3U, ActivationKind::ReLU,
            layer.weight_scales() };
        EXPECT_TRUE(nnlite::plan_linear(operation, plan) == Refusal::None);
        operation.input_size = 0;
        EXPECT_TRUE(nnlite::plan_linear(operation, plan) == Refusal::Shape);
        operation.input_size = 200000;
        EXPECT_TRUE(nnlite::plan_linear(operation, plan) == Refusal::Shape);
        operation.input_size = 9; // one more than the tensors hold
        EXPECT_TRUE(nnlite::plan_linear(operation, plan) == Refusal::DataType);
        operation.input_size = 8;
        operation.activation = ActivationKind::HardSwish;
        EXPECT_TRUE(nnlite::plan_linear(operation, plan) == Refusal::Activation);
        operation.activation = ActivationKind::None;
        operation.weights.type = NumericDataType::Float32;
        EXPECT_TRUE(nnlite::plan_linear(operation, plan) == Refusal::DataType);
    }
    for (const auto refusal : { Refusal::None, Refusal::DataType, Refusal::Activation, Refusal::Dilation, Refusal::Groups, Refusal::Shape, Refusal::ZeroPoint,
             Refusal::Scale, Refusal::Bias }) {
        EXPECT_TRUE(std::string(nnlite::refusal_text(refusal)).size() > 5U);
    }
}

// An int8 bias (a model without weight scales) is read with the scale of its view.
void test_int8_bias_without_weight_scales()
{
    Rng rng(505);
    auto layer = random_layer(rng, 10, 30, 3, 3, 10, 0, ActivationKind::None);
    layer.weight_scale = 1.0F / 64.0F;
    layer.input_scale = 1.0F / 64.0F;
    layer.output_scale = 1.0F / 8.0F;
    const std::vector<std::int8_t> bias_q { 16, -32, 64 };
    LinearOperation operation { layer.input_view(), layer.weight_view(), {}, layer.output_view(), 10U, 3U, ActivationKind::None, {} };
    operation.bias = { edgeist::ConstByteSpan(reinterpret_cast<const std::byte*>(bias_q.data()), bias_q.size()), NumericDataType::Int8, bias_q.size(),
        1.0F / 64.0F, 0 };
    EXPECT_OK(edgeist::compute_in_software(operation));
    const auto expected = layer.output;
    nnlite::LayerPlan plan;
    EXPECT_TRUE(nnlite::plan_linear(operation, plan) == Refusal::None);
    std::vector<std::int32_t> bias(4, 0);
    std::vector<float> multipliers(3, 0.0F);
    EXPECT_TRUE(nnlite::stage_parameters(operation, plan, bias.data(), multipliers.data()));
    EXPECT_TRUE((bias == std::vector<std::int32_t> { 1024, -2048, 4096, 0 })); // q / 64 in units of 1 / 4096
    EXPECT_TRUE(run_reference(operation, plan));
    Difference total;
    compare(layer.output, expected, total);
    EXPECT_TRUE(total.largest <= 1);
}

// --- The workspace of a model ---------------------------------------------------------------------------

// An accelerator that plans what the runtime offers and computes it with the reference model.
class PlanningAccelerator final : public edgeist::InferenceAccelerator {
public:
    std::size_t workspace { 0 };
    std::size_t largest { 0 };
    std::size_t depthwise { 0 };
    std::size_t planned { 0 };
    [[nodiscard]] auto is_available() const noexcept -> bool override { return true; }
    [[nodiscard]] auto supports_linear(const LinearOperation& operation) const noexcept -> bool override
    {
        nnlite::LayerPlan plan;
        return nnlite::plan_linear(operation, plan) == Refusal::None;
    }
    [[nodiscard]] auto supports_conv2d(const Conv2dOperation& operation) const noexcept -> bool override
    {
        nnlite::LayerPlan plan;
        return nnlite::plan_conv2d(operation, plan) == Refusal::None;
    }
    [[nodiscard]] auto linear(const LinearOperation& operation) noexcept -> edgeist::Status override
    {
        nnlite::LayerPlan plan;
        (void)nnlite::plan_linear(operation, plan);
        return compute(operation, plan);
    }
    [[nodiscard]] auto conv2d(const Conv2dOperation& operation) noexcept -> edgeist::Status override
    {
        nnlite::LayerPlan plan;
        (void)nnlite::plan_conv2d(operation, plan);
        depthwise += plan.fetch == nnlite::Fetch::DepthwiseStriped ? 1U : 0U;
        return compute(operation, plan);
    }

private:
    template <typename Operation>
    auto compute(const Operation& operation, const nnlite::LayerPlan& plan) noexcept -> edgeist::Status
    {
        largest = std::max(largest, nnlite::regions_of(plan).total);
        ++planned;
        return run_reference(operation, plan) ? edgeist::Status::success() : edgeist::make_status(edgeist::ErrorCode::NumericError, "not staged");
    }
};

// workspace_bytes() is the largest layer of the model: here the MobileNetV1 of doc/quantisation.md.
void test_workspace_of_a_model()
{
    const auto built = mobilenet_v1_quarter(edgeist::DataEncodingId::Int8, ReferencePlacement::Frozen);
    const auto info = parse_built(built);
    const std::size_t bytes = nnlite::workspace_bytes(info);
    // The last pointwise convolution, whose weights outweigh the tensors: 256 x 3 x 3 in and out, 256
    // bias values and 256 multipliers, 256 x 256 weights, and the two guards.
    EXPECT_EQ(bytes, 2304U + 64U + 1024U + 1024U + 65536U + 64U + 2304U);
    EXPECT_EQ(bytes % nnlite::kCacheLine, 0U);

    // Every Linear and Conv2d layer of that model is planned when it runs.
    PlanningAccelerator accelerator;
    edgeist::TrainingConfig config;
    config.inference_data_type = NumericDataType::Int8;
    config.acceleration_policy = edgeist::AccelerationPolicy::RequireHardware;
    config.inference_accelerator = &accelerator;
    std::vector<std::uint8_t> pixels(built.input_elements);
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = static_cast<std::uint8_t>((i * 131U + 7U) % 256U);
    }
    const auto run = run_model(built, config, {}, &pixels);
    EXPECT_OK(run.status);
    EXPECT_EQ(accelerator.planned, 28U); // the stem, 13 depthwise and 13 pointwise convolutions, the classifier
    EXPECT_EQ(accelerator.depthwise, 13U);
    EXPECT_EQ(accelerator.largest, bytes);

    // A model without a layer for the NPU needs no workspace.
    const auto plain = build_model({ relu(8), flatten(8), softmax(8) });
    EXPECT_EQ(nnlite::workspace_bytes(parse_built(plain)), 0U);
}

} // namespace

int main()
{
    RUN_TEST(test_multiplier_bias_and_clip);
    RUN_TEST(test_linear_against_the_software_kernel);
    RUN_TEST(test_conv2d_against_the_software_kernel);
    RUN_TEST(test_depthwise_against_the_software_kernel);
    RUN_TEST(test_layouts);
    RUN_TEST(test_order_of_the_buffers);
    RUN_TEST(test_rounding_of_the_reference_model);
    RUN_TEST(test_what_the_plan_refuses);
    RUN_TEST(test_int8_bias_without_weight_scales);
    RUN_TEST(test_workspace_of_a_model);
    return finish("PSOC Edge NNLite plan");
}
