// Hardware acceleration of inference (edgeist/runtime/inference_accelerator.hpp,
// doc/hardware_acceleration.md): what ModelRuntime does with an InferenceAccelerator under each
// AccelerationPolicy.
//
// The accelerator of this test has no hardware: it calls the software kernel
// (compute_in_software()), so a layer that "ran in hardware" has the bits of the layer in
// software and every comparison here is exact. What the test looks at is the routing: which
// layers are offered, when the runtime falls back, what the counters of RuntimeStats say, what
// an operation carries, and that training never reaches the accelerator.

#include "random_tensors.hpp"
#include "test_support.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace {

using namespace testsupport;
using edgeist::AccelerationPolicy;
using edgeist::ActivationKind;
using edgeist::Conv2dOperation;
using edgeist::ConstSpan;
using edgeist::DataEncodingId;
using edgeist::ErrorCode;
using edgeist::LinearOperation;
using edgeist::NumericDataType;
using edgeist::Span;
using edgeist::Status;

// What the accelerator saw of one layer.
struct SeenLayer {
    bool conv { false };
    std::uint32_t inputs { 0 }; // Linear: input size; Conv2d: input channels
    std::uint32_t outputs { 0 }; // Linear: output size; Conv2d: output channels
    std::uint32_t groups { 1 };
    ActivationKind activation { ActivationKind::None };
    std::size_t scales { 0 }; // number of weight scales
    float first_weight_scale { 0.0F }; // scale of output channel 0, as a kernel would use it
    NumericDataType input_type { NumericDataType::Float32 };
    NumericDataType bias_type { NumericDataType::Float32 };
    float input_scale { 0.0F };
    std::int32_t input_zero_point { 0 };
    float output_scale { 0.0F };
    std::int32_t output_zero_point { 0 };
};

// An accelerator without hardware. Every switch is public: the tests set them between runs.
class SoftwareAccelerator final : public edgeist::InferenceAccelerator {
public:
    bool available { true };
    bool take_linear { true };
    bool take_conv { true };
    bool take_grouped_conv { true }; // false: only convolutions with one group, like a small NPU
    bool fail_linear { false };
    bool fail_conv { false };

    mutable std::size_t support_questions { 0 };
    std::size_t linear_calls { 0 };
    std::size_t conv_calls { 0 };
    std::vector<SeenLayer> seen;

    [[nodiscard]] auto is_available() const noexcept -> bool override { return available; }

    [[nodiscard]] auto supports_linear(const LinearOperation& /*operation*/) const noexcept -> bool override
    {
        ++support_questions;
        return take_linear;
    }

    [[nodiscard]] auto linear(const LinearOperation& operation) noexcept -> Status override
    {
        ++linear_calls;
        SeenLayer layer;
        layer.inputs = operation.input_size;
        layer.outputs = operation.output_size;
        layer.activation = operation.activation;
        layer.scales = operation.scales.count;
        layer.first_weight_scale = operation.scales.of_channel(0U, operation.weights.scale);
        remember(layer, operation.input, operation.bias, operation.output);
        if (fail_linear) {
            scribble(operation.output);
            return edgeist::make_status(ErrorCode::NumericError, "injected failure of the accelerator");
        }
        return edgeist::compute_in_software(operation);
    }

    [[nodiscard]] auto supports_conv2d(const Conv2dOperation& operation) const noexcept -> bool override
    {
        ++support_questions;
        return take_conv && (take_grouped_conv || operation.params.groups == 1U);
    }

    [[nodiscard]] auto conv2d(const Conv2dOperation& operation) noexcept -> Status override
    {
        ++conv_calls;
        SeenLayer layer;
        layer.conv = true;
        layer.inputs = operation.params.channels_in;
        layer.outputs = operation.params.channels_out;
        layer.groups = operation.params.groups;
        layer.activation = operation.params.activation;
        layer.scales = operation.scales.count;
        layer.first_weight_scale = operation.scales.of_channel(0U, operation.weights.scale);
        remember(layer, operation.input, operation.bias, operation.output);
        if (fail_conv) {
            scribble(operation.output);
            return edgeist::make_status(ErrorCode::StorageError, "injected failure of the accelerator");
        }
        return edgeist::compute_in_software(operation);
    }

    auto reset_counts() -> void
    {
        support_questions = 0;
        linear_calls = 0;
        conv_calls = 0;
        seen.clear();
    }

private:
    auto remember(SeenLayer layer, edgeist::ConstTypedTensorView input, edgeist::ConstTypedTensorView bias, edgeist::MutableTypedTensorView output) -> void
    {
        layer.input_type = input.type;
        layer.bias_type = bias.type;
        layer.input_scale = input.scale;
        layer.input_zero_point = input.zero_point;
        layer.output_scale = output.scale;
        layer.output_zero_point = output.zero_point;
        seen.push_back(layer);
    }

    // What a call that fails half-way may leave in the output tensor.
    static auto scribble(edgeist::MutableTypedTensorView output) noexcept -> void
    {
        for (auto& byte : output.bytes) {
            byte = std::byte { 0x5A };
        }
    }
};

// A small quantised network in the style of a MobileNet: stem, depthwise and pointwise
// convolution with fused activations, pooling, a hidden Linear layer with a fused ReLU and a
// classifier. Per-channel weight scales, float32 bias, scales and zero points per tensor.
// Layers 0, 1, 2 (Conv2d) and 6, 7 (Linear) are what an accelerator can be offered.
constexpr std::size_t kConvLayers = 3;
constexpr std::size_t kLinearLayers = 2;
constexpr std::size_t kOfferedLayers = kConvLayers + kLinearLayers;

auto network_spec(bool quantised) -> std::vector<LayerSpec>
{
    std::vector<LayerSpec> spec { conv2d(2, 4, 8, 8, 3, 1, 2).fused(ActivationKind::ReLU6), // 4 x 4 x 4
        conv2d(4, 4, 4, 4, 3, 1, 1).grouped(4).fused(ActivationKind::ReLU6), // depthwise
        conv2d(4, 6, 4, 4, 1, 0, 1).fused(ActivationKind::ReLU), // pointwise
        maxpool2d(6, 4, 4, 2, 2), // 6 x 2 x 2
        adaptive_avgpool2d(6, 2, 2, 1, 1), flatten(6), linear(6, 5).fused(ActivationKind::ReLU), linear(5, 3), softmax(3) };
    if (quantised) {
        const float scales[] { 1.0F / 32.0F, 1.0F / 24.0F, 1.0F / 20.0F, 1.0F / 20.0F, 1.0F / 20.0F, 1.0F / 20.0F, 1.0F / 16.0F, 1.0F / 12.0F, 1.0F / 256.0F };
        const int zero_points[] { -128, -128, -128, -128, -128, -128, -128, 3, -128 };
        for (std::size_t i = 0; i < spec.size(); ++i) {
            spec[i] = spec[i].quant(scales[i], zero_points[i]);
        }
        spec[0] = spec[0].scales({ 1.0F / 64.0F, 1.0F / 80.0F, 1.0F / 96.0F, 1.0F / 72.0F });
        spec[1] = spec[1].scales({ 1.0F / 64.0F, 1.0F / 48.0F, 1.0F / 56.0F, 1.0F / 60.0F });
        spec[2] = spec[2].scales({ 1.0F / 64.0F, 1.0F / 70.0F, 1.0F / 76.0F, 1.0F / 82.0F, 1.0F / 88.0F, 1.0F / 94.0F });
        spec[6] = spec[6].scales({ 1.0F / 64.0F, 1.0F / 66.0F, 1.0F / 68.0F, 1.0F / 70.0F, 1.0F / 72.0F });
        spec[7] = spec[7].scales({ 1.0F / 50.0F });
        for (const std::size_t layer : { 0U, 1U, 2U, 6U, 7U }) {
            spec[layer] = spec[layer].bias_as(DataEncodingId::Float32); // what a layer with weight scales needs
        }
    }
    return spec;
}

auto network(DataEncodingId encoding) -> BuiltModel
{
    BuildOptions options;
    options.encoding = encoding;
    if (encoding == DataEncodingId::Int8) {
        options.input_scale = 1.0F / 255.0F;
        options.input_zero_point = -128;
    }
    return build_model(network_spec(encoding == DataEncodingId::Int8), options);
}

auto inference_config(DataEncodingId encoding) -> edgeist::TrainingConfig
{
    edgeist::TrainingConfig config;
    config.mode = edgeist::RuntimeMode::InferenceOnly;
    config.inference_data_type = edgeist::data_encoding_to_numeric_type(encoding);
    config.training_data_type = config.inference_data_type;
    return config;
}

// Inputs between 0 and 1, different for every sample.
auto sample_input(std::size_t count, std::size_t sample) -> std::vector<float>
{
    std::vector<float> input(count);
    for (std::size_t i = 0; i < count; ++i) {
        input[i] = static_cast<float>((i * 29U + sample * 13U + 5U) % 33U) / 32.0F;
    }
    return input;
}

// A runtime on its own copy of the trainable image.
struct Device {
    BuiltModel built;
    std::vector<std::byte> scratch;
    edgeist::ScratchArena arena;
    edgeist::SramStorage storage;
    edgeist::ModelRuntime runtime;

    explicit Device(BuiltModel model)
        : built(std::move(model))
        , scratch(1U << 20U)
        , arena(edgeist::ByteSpan(scratch.data(), scratch.size()))
        , storage(edgeist::ByteSpan(built.trainable.data(), built.trainable.size()))
    {
    }

    [[nodiscard]] auto init(const edgeist::TrainingConfig& config, edgeist::PartitionConfig partition = {}) -> Status
    {
        return runtime.init(edgeist::ModelView { model_span(built), trainable_span(built) }, storage, arena, config, partition);
    }

    [[nodiscard]] auto infer(const std::vector<float>& input, std::vector<float>& output) -> Status
    {
        output.assign(built.output_elements, 0.0F);
        return runtime.inference(ConstSpan<float>(input.data(), input.size()), Span<float>(output.data(), output.size()));
    }
};

// The output of the model in software, with the default configuration.
auto software_output(const BuiltModel& built, DataEncodingId encoding, const std::vector<float>& input) -> std::vector<float>
{
    Device device(built);
    EXPECT_OK(device.init(inference_config(encoding)));
    std::vector<float> output;
    EXPECT_OK(device.infer(input, output));
    EXPECT_EQ(device.runtime.stats().accelerated_layers, 0U);
    EXPECT_EQ(device.runtime.stats().accelerator_fallbacks, 0U);
    EXPECT_EQ(device.runtime.stats().accelerator_errors, 0U);
    return output;
}

constexpr std::array<DataEncodingId, 3> kEncodings { DataEncodingId::Int8, DataEncodingId::Float16, DataEncodingId::Float32 };

auto name_of(DataEncodingId encoding) -> std::string
{
    return type_name(edgeist::data_encoding_to_numeric_type(encoding));
}

// --- SoftwareOnly ----------------------------------------------------------------------------------

// The default policy does not touch an accelerator that is given, and a default configuration
// is SoftwareOnly without an accelerator.
void test_software_only_is_the_default_and_asks_nobody()
{
    const edgeist::TrainingConfig defaults;
    EXPECT_TRUE(defaults.acceleration_policy == AccelerationPolicy::SoftwareOnly);
    EXPECT_TRUE(defaults.inference_accelerator == nullptr);

    for (const auto encoding : kEncodings) {
        const auto built = network(encoding);
        const auto input = sample_input(built.input_elements, 0);
        const auto expected = software_output(built, encoding, input);

        SoftwareAccelerator accelerator;
        accelerator.fail_linear = true; // would be noticed
        accelerator.fail_conv = true;
        auto config = inference_config(encoding);
        config.inference_accelerator = &accelerator; // policy stays SoftwareOnly
        Device device(built);
        EXPECT_OK(device.init(config));
        std::vector<float> output;
        EXPECT_OK(device.infer(input, output));
        expect_same_bits(output, expected, name_of(encoding) + " software only");
        EXPECT_EQ(accelerator.support_questions, 0U);
        EXPECT_EQ(accelerator.linear_calls + accelerator.conv_calls, 0U);
        EXPECT_EQ(device.runtime.stats().accelerated_layers, 0U);
        EXPECT_EQ(device.runtime.stats().accelerator_fallbacks, 0U);
        EXPECT_EQ(device.runtime.stats().accelerator_errors, 0U);

        // Not even an accelerator that is not available matters.
        accelerator.available = false;
        Device second(built);
        EXPECT_OK(second.init(config));
        EXPECT_OK(second.infer(input, output));
        expect_same_bits(output, expected, name_of(encoding) + " software only, accelerator not available");
    }
}

// --- PreferHardware -------------------------------------------------------------------------------

// Every Linear and Conv2d layer of an inference goes to the accelerator, in every data type; the
// counter says how many did, per inference.
void test_prefer_hardware_runs_every_supported_layer_in_the_accelerator()
{
    for (const auto encoding : kEncodings) {
        const auto built = network(encoding);
        SoftwareAccelerator accelerator;
        auto config = inference_config(encoding);
        config.acceleration_policy = AccelerationPolicy::PreferHardware;
        config.inference_accelerator = &accelerator;
        Device device(built);
        EXPECT_OK(device.init(config));
        const std::size_t samples = 3;
        for (std::size_t sample = 0; sample < samples; ++sample) {
            const auto input = sample_input(built.input_elements, sample);
            std::vector<float> output;
            EXPECT_OK(device.infer(input, output));
            expect_same_bits(output, software_output(built, encoding, input), name_of(encoding) + " prefer hardware, sample " + std::to_string(sample));
            EXPECT_EQ(device.runtime.stats().accelerated_layers, static_cast<std::uint32_t>((sample + 1U) * kOfferedLayers));
        }
        EXPECT_EQ(accelerator.conv_calls, samples * kConvLayers);
        EXPECT_EQ(accelerator.linear_calls, samples * kLinearLayers);
        EXPECT_EQ(accelerator.support_questions, samples * kOfferedLayers); // once per layer and inference
        EXPECT_EQ(device.runtime.stats().accelerator_fallbacks, 0U);
        EXPECT_EQ(device.runtime.stats().accelerator_errors, 0U);
    }
}

// What an operation carries is what the software kernel gets: the tensors with the scale and zero
// point of the model, the weight scales, the fused activation, the shape.
void test_operations_describe_the_layers_of_the_model()
{
    const auto built = network(DataEncodingId::Int8);
    SoftwareAccelerator accelerator;
    auto config = inference_config(DataEncodingId::Int8);
    config.acceleration_policy = AccelerationPolicy::RequireHardware;
    config.inference_accelerator = &accelerator;
    Device device(built);
    EXPECT_OK(device.init(config));
    std::vector<float> output;
    EXPECT_OK(device.infer(sample_input(built.input_elements, 1), output));
    EXPECT_EQ(accelerator.seen.size(), kOfferedLayers);
    if (accelerator.seen.size() != kOfferedLayers) {
        return;
    }
    const auto& stem = accelerator.seen[0];
    EXPECT_TRUE(stem.conv);
    EXPECT_EQ(stem.inputs, 2U);
    EXPECT_EQ(stem.outputs, 4U);
    EXPECT_EQ(stem.groups, 1U);
    EXPECT_TRUE(stem.activation == ActivationKind::ReLU6);
    EXPECT_EQ(stem.scales, 4U);
    EXPECT_TRUE(stem.first_weight_scale == 1.0F / 64.0F);
    EXPECT_TRUE(stem.input_type == NumericDataType::Int8);
    EXPECT_TRUE(stem.bias_type == NumericDataType::Float32);
    EXPECT_TRUE(stem.input_scale == 1.0F / 255.0F); // the model input
    EXPECT_EQ(stem.input_zero_point, -128);
    EXPECT_TRUE(stem.output_scale == 1.0F / 32.0F);
    EXPECT_EQ(stem.output_zero_point, -128);

    const auto& depthwise = accelerator.seen[1];
    EXPECT_TRUE(depthwise.conv);
    EXPECT_EQ(depthwise.groups, 4U);
    EXPECT_EQ(depthwise.inputs, 4U);
    EXPECT_TRUE(depthwise.input_scale == 1.0F / 32.0F); // the output of the stem
    EXPECT_TRUE(depthwise.output_scale == 1.0F / 24.0F);

    const auto& pointwise = accelerator.seen[2];
    EXPECT_TRUE(pointwise.activation == ActivationKind::ReLU);
    EXPECT_EQ(pointwise.scales, 6U);

    const auto& hidden = accelerator.seen[3];
    EXPECT_TRUE(!hidden.conv);
    EXPECT_EQ(hidden.inputs, 6U);
    EXPECT_EQ(hidden.outputs, 5U);
    EXPECT_TRUE(hidden.activation == ActivationKind::ReLU);
    EXPECT_EQ(hidden.scales, 5U);
    EXPECT_TRUE(hidden.input_scale == 1.0F / 20.0F); // the output of Flatten
    EXPECT_EQ(hidden.input_zero_point, -128);

    const auto& head = accelerator.seen[4];
    EXPECT_EQ(head.scales, 1U); // one scale for the layer
    EXPECT_TRUE(head.first_weight_scale == 1.0F / 50.0F);
    EXPECT_TRUE(head.activation == ActivationKind::None);
    EXPECT_TRUE(head.output_scale == 1.0F / 12.0F);
    EXPECT_EQ(head.output_zero_point, 3);
}

// A layer that the accelerator does not take runs in software, and the result is the same.
void test_prefer_hardware_falls_back_for_unsupported_layers()
{
    const auto built = network(DataEncodingId::Int8);
    const auto input = sample_input(built.input_elements, 2);
    const auto expected = software_output(built, DataEncodingId::Int8, input);
    struct Case {
        const char* name;
        bool linear;
        bool conv;
        bool grouped;
        std::uint32_t accelerated;
    };
    for (const auto& c : { Case { "no Linear", false, true, true, 3U }, Case { "no Conv2d", true, false, true, 2U },
             Case { "no grouped Conv2d", true, true, false, 4U }, Case { "nothing", false, false, true, 0U } }) {
        SoftwareAccelerator accelerator;
        accelerator.take_linear = c.linear;
        accelerator.take_conv = c.conv;
        accelerator.take_grouped_conv = c.grouped;
        auto config = inference_config(DataEncodingId::Int8);
        config.acceleration_policy = AccelerationPolicy::PreferHardware;
        config.inference_accelerator = &accelerator;
        Device device(built);
        EXPECT_OK(device.init(config));
        std::vector<float> output;
        EXPECT_OK(device.infer(input, output));
        expect_same_bits(output, expected, std::string("fallback: ") + c.name);
        EXPECT_EQ(device.runtime.stats().accelerated_layers, c.accelerated);
        EXPECT_EQ(device.runtime.stats().accelerator_fallbacks, static_cast<std::uint32_t>(kOfferedLayers) - c.accelerated);
        EXPECT_EQ(device.runtime.stats().accelerator_errors, 0U);
        EXPECT_EQ(accelerator.linear_calls + accelerator.conv_calls, static_cast<std::size_t>(c.accelerated)); // never called for what it refused
    }
}

// A call that fails is counted, and the software kernel computes the layer again, whatever the
// accelerator left in the output tensor.
void test_prefer_hardware_falls_back_when_the_accelerator_fails()
{
    for (const auto encoding : kEncodings) {
        const auto built = network(encoding);
        const auto input = sample_input(built.input_elements, 3);
        const auto expected = software_output(built, encoding, input);
        struct Case {
            bool linear;
            bool conv;
            std::uint32_t errors;
        };
        for (const auto& c : { Case { true, false, 2U }, Case { false, true, 3U }, Case { true, true, 5U } }) {
            SoftwareAccelerator accelerator;
            accelerator.fail_linear = c.linear;
            accelerator.fail_conv = c.conv;
            auto config = inference_config(encoding);
            config.acceleration_policy = AccelerationPolicy::PreferHardware;
            config.inference_accelerator = &accelerator;
            Device device(built);
            EXPECT_OK(device.init(config));
            std::vector<float> output;
            EXPECT_OK(device.infer(input, output));
            expect_same_bits(output, expected, name_of(encoding) + " after a failed call");
            EXPECT_EQ(device.runtime.stats().accelerator_errors, c.errors);
            EXPECT_EQ(device.runtime.stats().accelerator_fallbacks, c.errors);
            EXPECT_EQ(device.runtime.stats().accelerated_layers, static_cast<std::uint32_t>(kOfferedLayers) - c.errors);
        }
    }
}

// PreferHardware without an accelerator, or with one that is not available, is software with a
// fallback count; init does not refuse it.
void test_prefer_hardware_without_an_available_accelerator()
{
    const auto built = network(DataEncodingId::Int8);
    const auto input = sample_input(built.input_elements, 4);
    const auto expected = software_output(built, DataEncodingId::Int8, input);
    SoftwareAccelerator unavailable;
    unavailable.available = false;
    for (edgeist::InferenceAccelerator* accelerator : { static_cast<edgeist::InferenceAccelerator*>(nullptr), static_cast<edgeist::InferenceAccelerator*>(&unavailable) }) {
        auto config = inference_config(DataEncodingId::Int8);
        config.acceleration_policy = AccelerationPolicy::PreferHardware;
        config.inference_accelerator = accelerator;
        Device device(built);
        EXPECT_OK(device.init(config));
        std::vector<float> output;
        EXPECT_OK(device.infer(input, output));
        expect_same_bits(output, expected, "prefer hardware without an accelerator");
        EXPECT_EQ(device.runtime.stats().accelerated_layers, 0U);
        EXPECT_EQ(device.runtime.stats().accelerator_fallbacks, static_cast<std::uint32_t>(kOfferedLayers));
        EXPECT_EQ(device.runtime.stats().accelerator_errors, 0U);
    }
    EXPECT_EQ(unavailable.support_questions, 0U); // an accelerator that is not available is not asked about layers
    EXPECT_EQ(unavailable.linear_calls + unavailable.conv_calls, 0U);

    // An accelerator that becomes available later is used from then on: the runtime asks every time.
    auto config = inference_config(DataEncodingId::Int8);
    config.acceleration_policy = AccelerationPolicy::PreferHardware;
    config.inference_accelerator = &unavailable;
    Device device(built);
    EXPECT_OK(device.init(config));
    std::vector<float> output;
    EXPECT_OK(device.infer(input, output));
    unavailable.available = true;
    EXPECT_OK(device.infer(input, output));
    expect_same_bits(output, expected, "accelerator available for the second inference");
    EXPECT_EQ(device.runtime.stats().accelerator_fallbacks, static_cast<std::uint32_t>(kOfferedLayers));
    EXPECT_EQ(device.runtime.stats().accelerated_layers, static_cast<std::uint32_t>(kOfferedLayers));
}

// --- RequireHardware ------------------------------------------------------------------------------

void test_require_hardware_needs_an_available_accelerator_at_init()
{
    const auto built = network(DataEncodingId::Int8);
    auto config = inference_config(DataEncodingId::Int8);
    config.acceleration_policy = AccelerationPolicy::RequireHardware;
    {
        Device device(built);
        EXPECT_CODE(device.init(config), ErrorCode::NotInitialized);
        std::vector<float> output;
        EXPECT_CODE(device.infer(sample_input(built.input_elements, 0), output), ErrorCode::NotInitialized); // the runtime is not initialised
    }
    SoftwareAccelerator accelerator;
    accelerator.available = false;
    config.inference_accelerator = &accelerator;
    {
        Device device(built);
        EXPECT_CODE(device.init(config), ErrorCode::NotInitialized);
    }
    accelerator.available = true;
    {
        Device device(built);
        EXPECT_OK(device.init(config));
    }
    // A policy that is not one of the three.
    config.acceleration_policy = static_cast<AccelerationPolicy>(7);
    {
        Device device(built);
        EXPECT_CODE(device.init(config), ErrorCode::InvalidArgument);
    }
}

// With every Linear and Conv2d layer in the accelerator the model runs, and the layers that an
// accelerator is never offered (pooling, Flatten, Softmax) run in software as always.
void test_require_hardware_runs_when_every_layer_is_supported()
{
    for (const auto encoding : kEncodings) {
        const auto built = network(encoding);
        const auto input = sample_input(built.input_elements, 5);
        SoftwareAccelerator accelerator;
        auto config = inference_config(encoding);
        config.acceleration_policy = AccelerationPolicy::RequireHardware;
        config.inference_accelerator = &accelerator;
        Device device(built);
        EXPECT_OK(device.init(config));
        std::vector<float> output;
        EXPECT_OK(device.infer(input, output));
        expect_same_bits(output, software_output(built, encoding, input), name_of(encoding) + " require hardware");
        EXPECT_EQ(device.runtime.stats().accelerated_layers, static_cast<std::uint32_t>(kOfferedLayers));
        EXPECT_EQ(device.runtime.stats().accelerator_fallbacks, 0U);
        EXPECT_EQ(device.runtime.stats().accelerator_errors, 0U);
    }
}

// A layer that does not run in the accelerator is an error: UnsupportedLayer when it is not
// supported, the status of the accelerator when the call fails. Nothing falls back.
void test_require_hardware_fails_instead_of_falling_back()
{
    const auto built = network(DataEncodingId::Int8);
    const auto input = sample_input(built.input_elements, 6);
    auto config = inference_config(DataEncodingId::Int8);
    config.acceleration_policy = AccelerationPolicy::RequireHardware;
    {
        SoftwareAccelerator accelerator;
        accelerator.take_grouped_conv = false; // the depthwise convolution, layer 1
        config.inference_accelerator = &accelerator;
        Device device(built);
        EXPECT_OK(device.init(config));
        std::vector<float> output;
        EXPECT_CODE(device.infer(input, output), ErrorCode::UnsupportedLayer);
        EXPECT_EQ(device.runtime.stats().accelerated_layers, 1U); // the stem, before the error
        EXPECT_EQ(device.runtime.stats().accelerator_fallbacks, 0U);
        EXPECT_EQ(device.runtime.stats().accelerator_errors, 0U);
        EXPECT_EQ(accelerator.conv_calls, 1U);
    }
    {
        SoftwareAccelerator accelerator;
        accelerator.fail_linear = true; // layer 6
        config.inference_accelerator = &accelerator;
        Device device(built);
        EXPECT_OK(device.init(config));
        std::vector<float> output;
        const auto status = device.infer(input, output);
        EXPECT_CODE(status, ErrorCode::NumericError); // the status of the accelerator
        EXPECT_TRUE(status.message == "injected failure of the accelerator");
        EXPECT_EQ(device.runtime.stats().accelerated_layers, 3U);
        EXPECT_EQ(device.runtime.stats().accelerator_errors, 1U);
        EXPECT_EQ(device.runtime.stats().accelerator_fallbacks, 0U);
        EXPECT_EQ(accelerator.linear_calls, 1U);
    }
    {
        // The accelerator goes away after init.
        SoftwareAccelerator accelerator;
        config.inference_accelerator = &accelerator;
        Device device(built);
        EXPECT_OK(device.init(config));
        accelerator.available = false;
        std::vector<float> output;
        EXPECT_CODE(device.infer(input, output), ErrorCode::UnsupportedLayer);
        EXPECT_EQ(accelerator.conv_calls + accelerator.linear_calls, 0U);
        // And comes back: the same runtime works again.
        accelerator.available = true;
        EXPECT_OK(device.infer(input, output));
        expect_same_bits(output, software_output(built, DataEncodingId::Int8, input), "require hardware after the accelerator came back");
    }
}

// --- The other entry points of inference ------------------------------------------------------------

// inference_u8, the traced variants and forward_partition(Inference) offer their layers as well.
void test_every_inference_entry_point_uses_the_accelerator()
{
    const auto built = network(DataEncodingId::Int8);
    SoftwareAccelerator accelerator;
    auto config = inference_config(DataEncodingId::Int8);
    config.acceleration_policy = AccelerationPolicy::RequireHardware;
    config.inference_accelerator = &accelerator;

    // 8-bit input and the trace: run_model() of the test support, once in software and once with the accelerator.
    std::vector<std::uint8_t> pixels(built.input_elements);
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = static_cast<std::uint8_t>((i * 37U + 11U) % 256U);
    }
    const auto software = run_model(built, inference_config(DataEncodingId::Int8), {}, &pixels);
    const auto accelerated = run_model(built, config, {}, &pixels);
    EXPECT_OK(software.status);
    EXPECT_OK(accelerated.status);
    expect_same_bits(accelerated.output, software.output, "inference_u8_with_trace output");
    expect_same_bits(accelerated.trace, software.trace, "inference_u8_with_trace trace");
    EXPECT_EQ(accelerator.conv_calls, kConvLayers);
    EXPECT_EQ(accelerator.linear_calls, kLinearLayers);

    accelerator.reset_counts();
    const auto input = sample_input(built.input_elements, 7);
    const auto traced = run_model(built, config, input);
    EXPECT_OK(traced.status);
    expect_same_bits(traced.output, software_output(built, DataEncodingId::Int8, input), "inference_with_trace output");
    EXPECT_EQ(accelerator.conv_calls + accelerator.linear_calls, kOfferedLayers);

    // One runtime per layer range: each offers the layers it owns.
    accelerator.reset_counts();
    const auto partitioned = run_partitioned_inference(built, config, { 0U, 2U, 6U }, input);
    expect_same_bits(partitioned, software_output(built, DataEncodingId::Int8, input), "forward_partition in three partitions");
    EXPECT_EQ(accelerator.conv_calls, kConvLayers);
    EXPECT_EQ(accelerator.linear_calls, kLinearLayers);

    // Each partition counts its own layers.
    Device head(built);
    EXPECT_OK(head.init(config, edgeist::PartitionConfig { 6U, edgeist::kPartitionEnd }));
    std::vector<float> features(head.runtime.partition_input_elements(), 0.25F);
    std::vector<float> scores(head.runtime.partition_output_elements(), 0.0F);
    EXPECT_OK(head.runtime.forward_partition(ConstSpan<float>(features.data(), features.size()), Span<float>(scores.data(), scores.size())));
    EXPECT_EQ(head.runtime.stats().accelerated_layers, static_cast<std::uint32_t>(kLinearLayers));
}

// One accelerator serves several runtimes; the counters belong to the runtime, and init() sets them to zero.
void test_counters_belong_to_the_runtime()
{
    const auto built = network(DataEncodingId::Int8);
    const auto input = sample_input(built.input_elements, 8);
    SoftwareAccelerator accelerator;
    auto config = inference_config(DataEncodingId::Int8);
    config.acceleration_policy = AccelerationPolicy::PreferHardware;
    config.inference_accelerator = &accelerator;
    Device first(built);
    Device second(built);
    EXPECT_OK(first.init(config));
    EXPECT_OK(second.init(config));
    std::vector<float> output;
    EXPECT_OK(first.infer(input, output));
    EXPECT_OK(first.infer(input, output));
    EXPECT_OK(second.infer(input, output));
    EXPECT_EQ(first.runtime.stats().accelerated_layers, static_cast<std::uint32_t>(2U * kOfferedLayers));
    EXPECT_EQ(second.runtime.stats().accelerated_layers, static_cast<std::uint32_t>(kOfferedLayers));
    EXPECT_EQ(accelerator.conv_calls + accelerator.linear_calls, 3U * kOfferedLayers);
    EXPECT_OK(first.init(config));
    EXPECT_EQ(first.runtime.stats().accelerated_layers, 0U);
    EXPECT_EQ(first.runtime.stats().accelerator_fallbacks, 0U);
    EXPECT_TRUE(first.runtime.training_config().inference_accelerator == &accelerator);
    EXPECT_TRUE(first.runtime.training_config().acceleration_policy == AccelerationPolicy::PreferHardware);
}

// The memory plan does not depend on the policy: an accelerator brings its own memory.
void test_the_memory_plan_does_not_depend_on_the_policy()
{
    const auto built = network(DataEncodingId::Int8);
    SoftwareAccelerator accelerator;
    auto config = inference_config(DataEncodingId::Int8);
    Device software(built);
    EXPECT_OK(software.init(config));
    config.acceleration_policy = AccelerationPolicy::RequireHardware;
    config.inference_accelerator = &accelerator;
    Device hardware(built);
    EXPECT_OK(hardware.init(config));
    EXPECT_EQ(hardware.runtime.memory_report().total_peak_sram_bytes, software.runtime.memory_report().total_peak_sram_bytes);
    EXPECT_EQ(hardware.arena.used(), software.arena.used());
}

// --- Training stays in software ---------------------------------------------------------------------

#if EDGEIST_ENABLE_TRAINING
// A training forward pass never reaches the accelerator, under any policy; the inference of the
// same runtime does. Losses and trained weights are the bits of a runtime without an accelerator,
// even with an accelerator that fails every call.
void test_training_never_reaches_the_accelerator()
{
    for (const auto encoding : { DataEncodingId::Float32, DataEncodingId::Int8 }) {
        // fp32: every layer trained. int8: the classifier head (weights with scales are trained for Linear layers).
        TrainingPlan plan;
        plan.config.mode = encoding == DataEncodingId::Int8 ? edgeist::RuntimeMode::LastLayerTraining : edgeist::RuntimeMode::FullTraining;
        plan.config.inference_data_type = edgeist::data_encoding_to_numeric_type(encoding);
        plan.config.training_data_type = plan.config.inference_data_type;
        plan.config.loss = edgeist::LossKind::CrossEntropy;
        plan.config.optimizer = edgeist::OptimizerKind::Sgd;
        plan.config.learning_rate = 0.05F;
        plan.config.micro_batch_size = 2;
        plan.samples = 4;
        const auto built = network(encoding);
        const auto reference = train_model(built, plan);

        for (const auto policy : { AccelerationPolicy::PreferHardware, AccelerationPolicy::RequireHardware }) {
            SoftwareAccelerator accelerator;
            auto accelerated_plan = plan;
            accelerated_plan.config.acceleration_policy = policy;
            accelerated_plan.config.inference_accelerator = &accelerator;
            const auto run = train_model(built, accelerated_plan);
            const std::string what = name_of(encoding) + (policy == AccelerationPolicy::PreferHardware ? " prefer hardware" : " require hardware");
            expect_same_bits(run.losses, reference.losses, what + ": losses");
            EXPECT_TRUE(run.trainable == reference.trainable);
            expect_same_bits(run.final_output, reference.final_output, what + ": output after training");
            // train_model() ends with one inference: that one, and only that one, was accelerated.
            EXPECT_EQ(accelerator.conv_calls, kConvLayers);
            EXPECT_EQ(accelerator.linear_calls, kLinearLayers);
        }

        // An accelerator that fails every call: training does not notice, the inference falls back.
        SoftwareAccelerator broken;
        broken.fail_linear = true;
        broken.fail_conv = true;
        auto broken_plan = plan;
        broken_plan.config.acceleration_policy = AccelerationPolicy::PreferHardware;
        broken_plan.config.inference_accelerator = &broken;
        const auto run = train_model(built, broken_plan);
        expect_same_bits(run.losses, reference.losses, name_of(encoding) + " broken accelerator: losses");
        EXPECT_TRUE(run.trainable == reference.trainable);
        expect_same_bits(run.final_output, reference.final_output, name_of(encoding) + " broken accelerator: output after training");
    }
}

// The same for partitions: forward_partition in ForwardMode::Training stays in software, in
// ForwardMode::Inference it is offered.
void test_training_forward_of_a_partition_stays_in_software()
{
    const auto built = network(DataEncodingId::Float32);
    SoftwareAccelerator accelerator;
    edgeist::TrainingConfig config;
    config.mode = edgeist::RuntimeMode::FullTraining;
    config.loss = edgeist::LossKind::CrossEntropy;
    config.acceleration_policy = AccelerationPolicy::RequireHardware;
    config.inference_accelerator = &accelerator;
    Device device(built);
    EXPECT_OK(device.init(config));
    const auto input = sample_input(built.input_elements, 9);
    std::vector<float> output(built.output_elements, 0.0F);
    EXPECT_OK(device.runtime.begin_micro_batch());
    EXPECT_OK(device.runtime.forward_partition(ConstSpan<float>(input.data(), input.size()), Span<float>(output.data(), output.size()),
        edgeist::ForwardMode::Training));
    EXPECT_EQ(accelerator.conv_calls + accelerator.linear_calls, 0U);
    EXPECT_EQ(device.runtime.stats().accelerated_layers, 0U);
    EXPECT_EQ(device.runtime.stats().accelerator_fallbacks, 0U);
    const auto target = exact_targets(built.output_elements, 0, TargetMode::OneHot);
    EXPECT_OK(device.runtime.loss_backward_partition(ConstSpan<float>(target.data(), target.size()), Span<float>()));
    EXPECT_OK(device.runtime.forward_partition(ConstSpan<float>(input.data(), input.size()), Span<float>(output.data(), output.size()),
        edgeist::ForwardMode::Inference));
    EXPECT_EQ(accelerator.conv_calls + accelerator.linear_calls, kOfferedLayers);
    EXPECT_EQ(device.runtime.stats().accelerated_layers, static_cast<std::uint32_t>(kOfferedLayers));
}
#endif

} // namespace

int main()
{
    RUN_TEST(test_software_only_is_the_default_and_asks_nobody);
    RUN_TEST(test_prefer_hardware_runs_every_supported_layer_in_the_accelerator);
    RUN_TEST(test_operations_describe_the_layers_of_the_model);
    RUN_TEST(test_prefer_hardware_falls_back_for_unsupported_layers);
    RUN_TEST(test_prefer_hardware_falls_back_when_the_accelerator_fails);
    RUN_TEST(test_prefer_hardware_without_an_available_accelerator);
    RUN_TEST(test_require_hardware_needs_an_available_accelerator_at_init);
    RUN_TEST(test_require_hardware_runs_when_every_layer_is_supported);
    RUN_TEST(test_require_hardware_fails_instead_of_falling_back);
    RUN_TEST(test_every_inference_entry_point_uses_the_accelerator);
    RUN_TEST(test_counters_belong_to_the_runtime);
    RUN_TEST(test_the_memory_plan_does_not_depend_on_the_policy);
#if EDGEIST_ENABLE_TRAINING
    RUN_TEST(test_training_never_reaches_the_accelerator);
    RUN_TEST(test_training_forward_of_a_partition_stays_in_software);
#endif
    return finish("accelerator");
}
