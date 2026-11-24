// Fused activation of Linear and Conv2d layers (the `activation` field of a layout-3 layer
// header): the kernels, models with a fused activation against the same models with a
// standalone activation layer, and against tools/golden_fused_activation.py and
// tools/golden_sigmoid_bce.py.
#include "test_support.hpp"

#include <cstdint>
#include <memory>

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

struct KindUnderTest {
    ActivationKind kind;
    const char* name; // layer kind in the golden model
    LayerSpec (*layer)(std::uint32_t); // the standalone layer
};

const std::array<KindUnderTest, 6> kKinds { {
    { ActivationKind::ReLU, "relu", relu },
    { ActivationKind::ReLU6, "relu6", relu6 },
    { ActivationKind::Sigmoid, "sigmoid", sigmoid },
    { ActivationKind::Tanh, "tanh", tanh_layer },
    { ActivationKind::HardSigmoid, "hard_sigmoid", hard_sigmoid },
    { ActivationKind::HardSwish, "hard_swish", hard_swish },
} };

const std::array<DataEncodingId, 3> kEncodings { DataEncodingId::Float32, DataEncodingId::Float16, DataEncodingId::Int8 };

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

auto type_name(DataEncodingId encoding) -> std::string
{
    return std::string(edgeist::numeric_data_type_name(edgeist::data_encoding_to_numeric_type(encoding)));
}

auto inference_config(DataEncodingId encoding) -> edgeist::TrainingConfig
{
    TrainSetup setup;
    setup.encoding = encoding;
    auto config = make_training_config(setup);
    config.mode = edgeist::RuntimeMode::InferenceOnly;
    return config;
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

// The network with every fused activation as a standalone layer behind its layer.
auto unfused(const std::vector<LayerSpec>& spec) -> std::vector<LayerSpec>
{
    std::vector<LayerSpec> out;
    for (const auto& layer : spec) {
        if (layer.activation == ActivationKind::None) {
            out.push_back(layer);
            continue;
        }
        out.push_back(layer.fused(ActivationKind::None));
        std::uint32_t elements = layer.b; // Linear: out
        if (layer.kind == LayerSpec::Kind::Conv2d) {
            elements = layer.b * conv_output_size(layer, layer.c) * conv_output_size(layer, layer.d);
        }
        for (const auto& k : kKinds) {
            if (k.kind == layer.activation) {
                out.push_back(k.layer(elements));
            }
        }
    }
    return out;
}

// Index in unfused(spec) of the layer that layer `index` of spec became (its activation layer follows it).
auto unfused_index(const std::vector<LayerSpec>& spec, std::size_t index) -> std::uint32_t
{
    std::size_t out = index;
    for (std::size_t i = 0; i < index && i < spec.size(); ++i) {
        out += spec[i].activation != ActivationKind::None ? 1U : 0U;
    }
    return static_cast<std::uint32_t>(out);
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

auto run_inference(const std::vector<LayerSpec>& spec, DataEncodingId encoding, const std::vector<std::size_t>& samples) -> std::vector<float>
{
    const auto built = build_model(spec, encoding);
    LocalPartition node(built, inference_config(encoding), edgeist::PartitionConfig {});
    std::vector<float> all;
    for (const auto sample : samples) {
        const auto input = exact_inputs(built.input_elements, sample);
        std::vector<float> output(built.output_elements, 0.0F);
        EXPECT_OK(node.runtime.inference(ConstSpan<float>(input), Span<float>(output)));
        all.insert(all.end(), output.begin(), output.end());
    }
    return all;
}

// Every way to cut `layer_count` layers into two partitions, and every layer on its own.
auto all_splits(std::size_t layer_count) -> std::vector<std::vector<std::uint32_t>>
{
    std::vector<std::vector<std::uint32_t>> splits;
    std::vector<std::uint32_t> every_layer;
    for (std::uint32_t i = 0; i < layer_count; ++i) {
        every_layer.push_back(i);
        if (i > 0U) {
            splits.push_back({ 0U, i });
        }
    }
    if (layer_count > 2U) {
        splits.push_back(every_layer);
    }
    return splits;
}

// The networks of tools/golden_fused_activation.py.
auto linear_net(ActivationKind kind) -> std::vector<LayerSpec>
{
    return { linear(4, 6).fused(kind), linear(6, 5).fused(kind), linear(5, 3) };
}

auto conv_net(ActivationKind kind) -> std::vector<LayerSpec>
{
    return { conv2d(1, 2, 3, 3, 3, 1, 1).fused(kind), conv2d(2, 2, 3, 3, 3, 1, 1).fused(kind), flatten(18), linear(18, 3) };
}

auto wide_net(ActivationKind kind) -> std::vector<LayerSpec>
{
    return { linear(4, 6).fused(kind), linear(6, 3) };
}

const std::vector<LayerSpec> kFusedMlp { linear(4, 6).fused(ActivationKind::Sigmoid), linear(6, 5).fused(ActivationKind::Tanh),
    linear(5, 4).fused(ActivationKind::ReLU6), linear(4, 3) };
const std::vector<LayerSpec> kFusedHard { linear(4, 6).fused(ActivationKind::HardSigmoid), linear(6, 5).fused(ActivationKind::ReLU), linear(5, 3),
    softmax(3) };
const std::vector<LayerSpec> kFusedOutput { linear(4, 5).fused(ActivationKind::Tanh), linear(5, 3).fused(ActivationKind::Sigmoid) };
const std::vector<LayerSpec> kFusedConv { conv2d(1, 2, 6, 6, 3, 0, 1).fused(ActivationKind::ReLU6), conv2d(2, 2, 4, 4, 3, 1, 1).fused(ActivationKind::Tanh),
    maxpool2d(2, 4, 4, 2, 2), flatten(8), linear(8, 3), softmax(3) };

// --- Kernels --------------------------------------------------------------------------------

void test_linear_kernel_applies_the_fused_activation()
{
    const std::uint32_t inputs = 5;
    const std::uint32_t outputs = 40; // more than one chunk of the typed activation kernels
    auto input = exact_inputs(inputs, 3);
    for (auto& value : input) {
        value *= 4.0F; // sums between about -9 and 9: every region of every function
    }
    const auto weights = exact_params(inputs * outputs, 1);
    const auto bias = exact_params(outputs, 2);
    for (const auto type : { NumericDataType::Float32, NumericDataType::Float16, NumericDataType::Int8 }) {
        const float scale = 1.0F / 16.0F;
        const auto x = encode(input, type, scale);
        const auto w = encode(weights, type, kTestParamScale);
        const auto b = encode(bias, type, kTestParamScale);
        std::vector<std::byte> plain(edgeist::typed_tensor_bytes(outputs, type));
        EXPECT_OK(edgeist::layers::LinearLayer::forward(const_view(x, type, scale), const_view(w, type, kTestParamScale),
            const_view(b, type, kTestParamScale), mutable_view(plain, type, scale), inputs, outputs));
        std::vector<std::byte> explicit_none(plain.size());
        EXPECT_OK(edgeist::layers::LinearLayer::forward(const_view(x, type, scale), const_view(w, type, kTestParamScale),
            const_view(b, type, kTestParamScale), mutable_view(explicit_none, type, scale), inputs, outputs, ActivationKind::None));
        EXPECT_TRUE(explicit_none == plain);

        // The same sums in float32, without the rounding of the output tensor.
        std::vector<float> sums(outputs, 0.0F);
        std::vector<std::byte> sum_bytes(outputs * sizeof(float));
        EXPECT_OK(edgeist::layers::LinearLayer::forward(const_view(x, type, scale), const_view(w, type, kTestParamScale),
            const_view(b, type, kTestParamScale), mutable_view(sum_bytes, NumericDataType::Float32, 1.0F), inputs, outputs));
        std::memcpy(sums.data(), sum_bytes.data(), sum_bytes.size());

        for (const auto& k : kKinds) {
            std::vector<std::byte> fused(plain.size());
            EXPECT_OK(edgeist::layers::LinearLayer::forward(const_view(x, type, scale), const_view(w, type, kTestParamScale),
                const_view(b, type, kTestParamScale), mutable_view(fused, type, scale), inputs, outputs, k.kind));
            // The activation of the float sum, stored once in the tensor's type ...
            std::vector<float> expected(outputs, 0.0F);
            EXPECT_OK(act::apply(k.kind, ConstSpan<float>(sums), Span<float>(expected)));
            EXPECT_TRUE(fused == encode(expected, type, scale));
            if (type == NumericDataType::Float32) {
                // ... which in fp32 is what a standalone activation layer makes of the plain output.
                std::vector<std::byte> standalone(plain.size());
                EXPECT_OK(edgeist::layers::ActivationLayer::forward(k.kind, const_view(plain, type, scale), mutable_view(standalone, type, scale)));
                EXPECT_TRUE(fused == standalone);
            }
        }
    }
    // A value that is not an ActivationKind is an error, not "no activation".
    std::array<float, 2> out {};
    const auto x = encode(input, NumericDataType::Float32, 1.0F);
    const auto w = encode(weights, NumericDataType::Float32, 1.0F);
    const auto b = encode(bias, NumericDataType::Float32, 1.0F);
    EXPECT_CODE(edgeist::layers::LinearLayer::forward(const_view(x, NumericDataType::Float32, 1.0F), const_view(w, NumericDataType::Float32, 1.0F),
                    const_view(b, NumericDataType::Float32, 1.0F),
                    MutableTypedTensorView { edgeist::ByteSpan(reinterpret_cast<std::byte*>(out.data()), sizeof(out)), NumericDataType::Float32, 2, 1.0F },
                    inputs, 2, static_cast<ActivationKind>(7)),
        ErrorCode::InvalidArgument);
}

void test_conv2d_kernel_applies_the_fused_activation()
{
    // Grouped, padded, strided: the activation is applied to every output element of every path.
    edgeist::layers::Conv2DParams params { 4, 6, 5, 5, 3, 3, 3, 3, 1, 1, 2, 2, 1, 1, 2 };
    EXPECT_TRUE(params.activation == ActivationKind::None);
    const std::size_t input_elements = 4U * 5U * 5U;
    const std::size_t output_elements = 6U * 3U * 3U;
    const std::size_t weight_elements = 6U * 2U * 3U * 3U;
    auto input = exact_inputs(input_elements, 1);
    for (auto& value : input) {
        value *= 2.0F;
    }
    const auto weights = exact_params(weight_elements, 5);
    const auto bias = exact_params(6, 6);
    for (const auto type : { NumericDataType::Float32, NumericDataType::Float16, NumericDataType::Int8 }) {
        const float scale = 1.0F / 16.0F;
        const auto x = encode(input, type, scale);
        const auto w = encode(weights, type, kTestParamScale);
        const auto b = encode(bias, type, kTestParamScale);
        std::vector<std::byte> plain(edgeist::typed_tensor_bytes(output_elements, type));
        EXPECT_OK(edgeist::layers::Conv2DLayer::forward(const_view(x, type, scale), const_view(w, type, kTestParamScale),
            const_view(b, type, kTestParamScale), mutable_view(plain, type, scale), params));
        std::vector<std::byte> sum_bytes(output_elements * sizeof(float));
        EXPECT_OK(edgeist::layers::Conv2DLayer::forward(const_view(x, type, scale), const_view(w, type, kTestParamScale),
            const_view(b, type, kTestParamScale), mutable_view(sum_bytes, NumericDataType::Float32, 1.0F), params));
        const auto sums = decode(sum_bytes, NumericDataType::Float32, 1.0F);
        bool positive = false;
        bool negative = false;
        for (const float value : sums) {
            positive = positive || value > 0.0F;
            negative = negative || value < 0.0F;
        }
        EXPECT_TRUE(positive && negative);

        for (const auto& k : kKinds) {
            auto fused_params = params;
            fused_params.activation = k.kind;
            std::vector<std::byte> fused(plain.size());
            EXPECT_OK(edgeist::layers::Conv2DLayer::forward(const_view(x, type, scale), const_view(w, type, kTestParamScale),
                const_view(b, type, kTestParamScale), mutable_view(fused, type, scale), fused_params));
            std::vector<float> expected(output_elements, 0.0F);
            EXPECT_OK(act::apply(k.kind, ConstSpan<float>(sums), Span<float>(expected)));
            EXPECT_TRUE(fused == encode(expected, type, scale));
            if (type == NumericDataType::Float32) {
                std::vector<std::byte> standalone(plain.size());
                EXPECT_OK(edgeist::layers::ActivationLayer::forward(k.kind, const_view(plain, type, scale), mutable_view(standalone, type, scale)));
                EXPECT_TRUE(fused == standalone);
            }
        }
        auto invalid = params;
        invalid.activation = static_cast<ActivationKind>(200);
        std::vector<std::byte> output(plain.size());
        EXPECT_CODE(edgeist::layers::Conv2DLayer::forward(const_view(x, type, scale), const_view(w, type, kTestParamScale),
                        const_view(b, type, kTestParamScale), mutable_view(output, type, scale), invalid),
            ErrorCode::InvalidArgument);
    }
}

// --- Inference -------------------------------------------------------------------------------

void test_fused_inference_equals_standalone_layers_in_fp32()
{
    const std::vector<std::size_t> samples { 0, 1, 2, 3, 4, 5, 6, 7 };
    for (const auto& k : kKinds) {
        for (const auto& spec : { linear_net(k.kind), conv_net(k.kind), wide_net(k.kind) }) {
            expect_same_bits(run_inference(spec, DataEncodingId::Float32, samples), run_inference(unfused(spec), DataEncodingId::Float32, samples),
                std::string(k.name) + " fused vs standalone");
            edgeist::ModelInfo info;
            const auto built = build_model(spec);
            EXPECT_OK(edgeist::validate_model(model_span(built), trainable_span(built), &info));
            EXPECT_TRUE(info.layers[0].activation == k.kind);
            EXPECT_EQ(info.layers.size(), spec.size());
        }
    }
    for (const auto* spec : { &kFusedMlp, &kFusedHard, &kFusedOutput, &kFusedConv }) {
        expect_same_bits(run_inference(*spec, DataEncodingId::Float32, samples), run_inference(unfused(*spec), DataEncodingId::Float32, samples),
            "network fused vs standalone");
    }

    // The trace shows the output of a fused layer behind its activation: the output of the standalone activation layer.
    const auto fused = build_model(kFusedConv);
    const auto plain = build_model(unfused(kFusedConv));
    LocalPartition fused_node(fused, inference_config(DataEncodingId::Float32), edgeist::PartitionConfig {});
    LocalPartition plain_node(plain, inference_config(DataEncodingId::Float32), edgeist::PartitionConfig {});
    const auto input = exact_inputs(fused.input_elements, 2);
    std::vector<float> output(fused.output_elements, 0.0F);
    std::vector<float> fused_values(256, 0.0F);
    std::vector<float> plain_values(256, 0.0F);
    std::vector<std::uint32_t> fused_offsets(kFusedConv.size() + 1U, 0U);
    std::vector<std::uint32_t> plain_offsets(kFusedConv.size() + 3U, 0U);
    edgeist::ActivationTraceBuffer fused_trace { Span<float>(fused_values), Span<std::uint32_t>(fused_offsets), 0U, 0U };
    edgeist::ActivationTraceBuffer plain_trace { Span<float>(plain_values), Span<std::uint32_t>(plain_offsets), 0U, 0U };
    EXPECT_OK(fused_node.runtime.inference_with_trace(ConstSpan<float>(input), Span<float>(output), fused_trace));
    EXPECT_OK(plain_node.runtime.inference_with_trace(ConstSpan<float>(input), Span<float>(output), plain_trace));
    EXPECT_EQ(fused_trace.layer_count, kFusedConv.size());
    EXPECT_EQ(plain_trace.layer_count, kFusedConv.size() + 2U);
    for (std::size_t i = 0; i < kFusedConv.size(); ++i) {
        // Layer i of the fused network ends where its activation layer ends in the other one.
        const auto j = unfused_index(kFusedConv, i) + (kFusedConv[i].activation != ActivationKind::None ? 1U : 0U);
        const std::vector<float> a(fused_values.begin() + static_cast<std::ptrdiff_t>(fused_offsets[i]), fused_values.begin() + static_cast<std::ptrdiff_t>(fused_offsets[i + 1U]));
        const std::vector<float> b(plain_values.begin() + static_cast<std::ptrdiff_t>(plain_offsets[j]), plain_values.begin() + static_cast<std::ptrdiff_t>(plain_offsets[j + 1U]));
        expect_same_bits(a, b, "trace of layer " + std::to_string(i));
    }
}

void test_fused_inference_python_golden()
{
    const auto golden = run_python_case("fused_inference");
    std::size_t lower_precision_differences = 0;
    for (const auto& k : kKinds) {
        const std::array<std::pair<const char*, std::vector<LayerSpec>>, 2> networks { { { "linear", linear_net(k.kind) }, { "conv", conv_net(k.kind) } } };
        for (const auto& [name, spec] : networks) {
            for (const auto encoding : kEncodings) {
                const std::string key = std::string(name) + "_" + k.name + "_" + type_name(encoding);
                std::vector<std::size_t> samples;
                for (const double sample : require_key(golden, key + "_samples")) {
                    samples.push_back(static_cast<std::size_t>(sample));
                }
                EXPECT_EQ(samples.size(), 3U);
                const auto outputs = run_inference(spec, encoding, samples);
                // fp16 and int8 results are exact: the golden model only uses samples without rounding ties.
                expect_vector_near(outputs, require_key(golden, key), 1.0e-6, key);
                if (encoding != DataEncodingId::Float32) {
                    // A standalone layer rounds to the tensor type before the activation and gets other numbers
                    // on some of these samples (the golden model chose them for that).
                    const auto standalone = run_inference(unfused(spec), encoding, samples);
                    for (std::size_t i = 0; i < outputs.size() && i < standalone.size(); ++i) {
                        lower_precision_differences += outputs[i] != standalone[i] ? 1U : 0U;
                    }
                }
            }
        }
    }
    EXPECT_TRUE(lower_precision_differences > 0U);
}

void test_fused_inference_in_partitions()
{
    for (const auto encoding : kEncodings) {
        for (const auto* spec : { &kFusedMlp, &kFusedHard, &kFusedOutput, &kFusedConv }) {
            const auto built = build_model(*spec, encoding);
            const auto config = inference_config(encoding);
            auto whole = make_local_partitions(built, config, { 0 });
            for (const auto& starts : all_splits(spec->size())) {
                auto nodes = make_local_partitions(built, config, starts);
                for (std::size_t sample = 0; sample < 3; ++sample) {
                    const auto input = exact_inputs(built.input_elements, sample);
                    std::vector<float> expected(built.output_elements, 0.0F);
                    EXPECT_OK(whole[0]->runtime.inference(ConstSpan<float>(input), Span<float>(expected)));
                    expect_same_bits(chain_inference(nodes, input), expected,
                        "partitioned inference, " + type_name(encoding) + ", " + std::to_string(starts.size()) + " partitions, second starts at layer "
                            + std::to_string(starts[1]));
                }
            }
        }
    }
}

void test_fused_activation_needs_no_memory()
{
    // A fused activation keeps no state: the plan is that of the same layers without one,
    // and smaller than that of the network with standalone activation layers when training.
    std::vector<edgeist::TrainingConfig> configs { inference_config(DataEncodingId::Float32) };
#if EDGEIST_ENABLE_TRAINING
    TrainSetup training;
    training.optimizer = edgeist::OptimizerKind::Adam;
    training.loss = edgeist::LossKind::MeanSquaredError;
    configs.push_back(make_training_config(training));
#endif
    for (const auto* spec : { &kFusedMlp, &kFusedConv }) {
        auto without = *spec;
        for (auto& layer : without) {
            layer = layer.fused(ActivationKind::None);
        }
        for (const auto& config : configs) {
            LocalPartition fused(build_model(*spec), config, edgeist::PartitionConfig {});
            LocalPartition plain(build_model(without), config, edgeist::PartitionConfig {});
            LocalPartition standalone(build_model(unfused(*spec)), config, edgeist::PartitionConfig {});
            EXPECT_EQ(fused.runtime.memory_report().total_peak_sram_bytes, plain.runtime.memory_report().total_peak_sram_bytes);
            EXPECT_EQ(fused.arena.peak(), plain.arena.peak());
            if (config.mode != edgeist::RuntimeMode::InferenceOnly) {
                EXPECT_TRUE(fused.runtime.memory_report().persistent_sram_bytes < standalone.runtime.memory_report().persistent_sram_bytes);
            }
        }
    }
}

#if EDGEIST_ENABLE_TRAINING
// --- Training ----------------------------------------------------------------------------------------

auto scaled_inputs(std::size_t count, std::size_t sample, float scale) -> std::vector<float>
{
    auto input = exact_inputs(count, sample);
    for (auto& value : input) {
        value *= scale;
    }
    return input;
}

// The training loop of run_single_device_training() with an input scale and with the layers
// spread over the partitions that start at `starts`. { 0 } is one runtime that owns the
// whole model and is driven through train_sample() and inference().
auto run_training(const TrainSetup& setup, const std::vector<std::uint32_t>& starts = { 0 }, float input_scale = 1.0F) -> TrainResult
{
    TrainResult result;
    const auto built = build_model(setup);
    auto nodes = make_local_partitions(built, make_training_config(setup), starts);
    const bool whole_model = nodes.size() == 1U;

    for (std::size_t start = 0; start < setup.samples; start += setup.batch) {
        const auto count = std::min<std::size_t>(setup.batch, setup.samples - start);
        for (auto& node : nodes) {
            EXPECT_OK(node->runtime.begin_micro_batch());
        }
        for (std::size_t s = start; s < start + count; ++s) {
            std::vector<float> activation = scaled_inputs(built.input_elements, s, input_scale);
            const auto target = exact_targets(built.output_elements, s, setup.targets);
            float loss = 0.0F;
            if (whole_model) {
                EXPECT_OK(nodes[0]->runtime.train_sample(ConstSpan<float>(activation), ConstSpan<float>(target), &loss));
            } else {
                for (auto& node : nodes) {
                    std::vector<float> next(node->runtime.partition_output_elements(), 0.0F);
                    EXPECT_OK(node->runtime.forward_partition(ConstSpan<float>(activation), Span<float>(next), edgeist::ForwardMode::Training));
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

    edgeist::ModelInfo info;
    EXPECT_OK(edgeist::validate_model(model_span(built), trainable_span(built), &info));
    std::vector<std::byte> merged = built.trainable;
    for (auto& node : nodes) {
        copy_partition_parameters(info, node->runtime.partition(), node->trainable, merged);
    }
    result.final_trainable = decode_trainable(merged, setup.encoding);
    const auto probe = scaled_inputs(built.input_elements, 0, input_scale);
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

void expect_matches_python(const TrainResult& result, const GoldenMap& golden, double tolerance, const std::string& name)
{
    expect_vector_near(result.losses, require_key(golden, "losses"), tolerance, name + " losses");
    expect_vector_near(result.final_trainable, require_key(golden, "final_trainable"), tolerance, name + " final trainable");
    expect_vector_near(result.final_output, require_key(golden, "final_output"), tolerance, name + " final output");
}

auto changed(const TrainResult& result, const TrainSetup& setup) -> bool
{
    const auto initial = decode_trainable(build_model(setup).trainable, setup.encoding);
    for (std::size_t i = 0; i < initial.size() && i < result.final_trainable.size(); ++i) {
        if (bits_of(initial[i]) != bits_of(result.final_trainable[i])) {
            return true;
        }
    }
    return false;
}

struct Network {
    const char* name;
    const std::vector<LayerSpec>* spec;
    edgeist::LossKind loss;
    TargetMode targets;
};

const std::array<Network, 4> kNetworks { {
    { "mlp", &kFusedMlp, edgeist::LossKind::MeanSquaredError, TargetMode::Regression },
    { "hard", &kFusedHard, edgeist::LossKind::CrossEntropy, TargetMode::OneHot },
    { "output", &kFusedOutput, edgeist::LossKind::MeanSquaredError, TargetMode::Binary },
    { "conv", &kFusedConv, edgeist::LossKind::CrossEntropy, TargetMode::OneHot },
} };

auto setup_for(const Network& network, edgeist::OptimizerKind optimizer) -> TrainSetup
{
    TrainSetup setup;
    setup.spec = *network.spec;
    setup.loss = network.loss;
    setup.targets = network.targets;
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

// The same setup for the network with standalone activation layers.
auto unfused_setup(const TrainSetup& setup) -> TrainSetup
{
    auto out = setup;
    out.spec = unfused(setup.spec);
    out.frozen_prefix_layers = unfused_index(setup.spec, setup.frozen_prefix_layers);
    return out;
}

void test_fused_training_equals_standalone_layers_in_fp32()
{
    // Every function in a Linear and in a Conv2d layer, also in its saturated regions (inputs scaled by 16).
    for (const auto& k : kKinds) {
        if (k.kind == ActivationKind::HardSwish) {
            continue; // cannot be trained through, see test_fused_hard_swish_cannot_be_trained_through
        }
        for (const auto optimizer : { edgeist::OptimizerKind::Sgd, edgeist::OptimizerKind::Adam }) {
            for (const float input_scale : { 1.0F, 16.0F }) {
                const std::array<std::pair<const char*, std::vector<LayerSpec>>, 3> specs { { { "linear", linear_net(k.kind) },
                    { "conv", conv_net(k.kind) }, { "wide", wide_net(k.kind) } } };
                for (const auto& [name, spec] : specs) {
                    if (input_scale != 1.0F && k.kind == ActivationKind::ReLU) {
                        continue; // unbounded: large inputs make the training diverge, and there is no upper region to reach
                    }
                    TrainSetup setup;
                    setup.spec = spec;
                    setup.loss = edgeist::LossKind::MeanSquaredError;
                    setup.targets = TargetMode::Regression;
                    setup.optimizer = optimizer;
                    setup.learning_rate = optimizer == edgeist::OptimizerKind::Adam ? 0.01F : 0.005F;
                    setup.batch = 2;
                    setup.samples = 8;
                    const std::string tag = std::string(name) + " " + k.name + " " + optimizer_name(optimizer) + " scale " + std::to_string(input_scale);
                    const auto fused = run_training(setup, { 0 }, input_scale);
                    EXPECT_TRUE(changed(fused, setup));
                    expect_same_result(fused, run_training(unfused_setup(setup), { 0 }, input_scale), tag);
                }
            }
        }
    }

    // Whole networks, every optimizer and every training mode.
    struct Mode {
        const char* name;
        edgeist::RuntimeMode mode;
        std::uint32_t frozen_prefix_layers;
    };
    const std::array<Mode, 4> modes { {
        { "full", edgeist::RuntimeMode::FullTraining, 0 },
        { "last layer", edgeist::RuntimeMode::LastLayerTraining, 0 },
        { "frozen prefix 1", edgeist::RuntimeMode::FrozenLayerTraining, 1 },
        { "frozen prefix 2", edgeist::RuntimeMode::FrozenLayerTraining, 2 },
    } };
    for (const auto& network : kNetworks) {
        for (const auto optimizer : { edgeist::OptimizerKind::Sgd, edgeist::OptimizerKind::Momentum, edgeist::OptimizerKind::Adam }) {
            for (const auto& mode : modes) {
                auto setup = setup_for(network, optimizer);
                setup.mode = mode.mode;
                setup.frozen_prefix_layers = mode.frozen_prefix_layers;
                const std::string tag = std::string(network.name) + " " + optimizer_name(optimizer) + " " + mode.name;
                const auto fused = run_training(setup);
                // (A frozen prefix of two layers is the whole two-layer network: nothing is trained there.)
                EXPECT_TRUE(changed(fused, setup) == (mode.frozen_prefix_layers < network.spec->size()));
                expect_same_result(fused, run_training(unfused_setup(setup)), tag);
                // The shared harness of the other test files takes the same path.
                expect_same_result(run_single_device_training(setup), fused, tag + " shared harness");
            }
        }
    }
}

void test_fused_training_python_golden()
{
    struct Case {
        const char* golden;
        TrainSetup setup;
    };
    const std::vector<Case> cases {
        { "fused_mlp_sgd", setup_for(kNetworks[0], edgeist::OptimizerKind::Sgd) },
        { "fused_mlp_adam", setup_for(kNetworks[0], edgeist::OptimizerKind::Adam) },
        { "fused_hard_sgd", setup_for(kNetworks[1], edgeist::OptimizerKind::Sgd) },
        { "fused_hard_adam", setup_for(kNetworks[1], edgeist::OptimizerKind::Adam) },
        { "fused_output_sgd", setup_for(kNetworks[2], edgeist::OptimizerKind::Sgd) }, // the fused layer is the last layer
        { "fused_conv_sgd", setup_for(kNetworks[3], edgeist::OptimizerKind::Sgd) },
        { "fused_conv_adam", setup_for(kNetworks[3], edgeist::OptimizerKind::Adam) },
    };
    for (const auto& c : cases) {
        expect_matches_python(run_training(c.setup), run_python_case(c.golden), 1.0e-5, c.golden);
    }
    // The saturated regions (see wide_case() in the golden model, which checks that all regions occur).
    for (const auto& k : kKinds) {
        if (k.kind == ActivationKind::ReLU || k.kind == ActivationKind::HardSwish) {
            continue;
        }
        const std::string case_name = std::string("fused_wide_") + k.name + "_sgd";
        const auto golden = run_python_case(case_name);
        TrainSetup setup;
        setup.spec = wide_net(k.kind);
        setup.loss = edgeist::LossKind::MeanSquaredError;
        setup.targets = TargetMode::Regression;
        setup.learning_rate = static_cast<float>(require_key(golden, "learning_rate").front());
        setup.batch = 2;
        setup.samples = 8;
        const auto input_scale = static_cast<float>(require_key(golden, "input_scale").front());
        const auto result = run_training(setup, { 0 }, input_scale);
        expect_matches_python(result, golden, 1.0e-5, case_name);
        for (const auto& starts : all_splits(setup.spec.size())) {
            expect_same_result(run_training(setup, starts, input_scale), result, case_name + " split at layer " + std::to_string(starts[1]));
        }
    }
}

void test_fused_training_in_partitions()
{
    // Every cut: a fused layer is the last layer of a partition (its output is then the
    // partition output, not a saved input of the next layer), the first one, and alone.
    struct Mode {
        const char* name;
        edgeist::RuntimeMode mode;
        std::uint32_t frozen_prefix_layers;
        edgeist::OptimizerKind optimizer;
        const char* golden; // which golden case of the network applies, by suffix; empty: none
    };
    const std::array<Mode, 5> modes { {
        { "full sgd", edgeist::RuntimeMode::FullTraining, 0, edgeist::OptimizerKind::Sgd, "_sgd" },
        { "full adam", edgeist::RuntimeMode::FullTraining, 0, edgeist::OptimizerKind::Adam, "_adam" },
        { "full momentum", edgeist::RuntimeMode::FullTraining, 0, edgeist::OptimizerKind::Momentum, "" },
        { "last layer", edgeist::RuntimeMode::LastLayerTraining, 0, edgeist::OptimizerKind::Sgd, "" },
        { "frozen prefix", edgeist::RuntimeMode::FrozenLayerTraining, 1, edgeist::OptimizerKind::Adam, "" },
    } };
    for (const auto& network : kNetworks) {
        for (const auto& mode : modes) {
            auto setup = setup_for(network, mode.optimizer);
            setup.mode = mode.mode;
            setup.frozen_prefix_layers = mode.frozen_prefix_layers;
            const auto single = run_training(setup);
            const std::string golden_case = std::string("fused_") + network.name + mode.golden;
            const bool has_golden = mode.golden[0] != '\0' && !(std::string(network.name) == "output" && mode.optimizer == edgeist::OptimizerKind::Adam);
            for (const auto& starts : all_splits(setup.spec.size())) {
                const std::string tag = std::string(network.name) + " " + mode.name + " split into " + std::to_string(starts.size()) + " at layer "
                    + std::to_string(starts[1]);
                const auto partitioned = run_training(setup, starts);
                expect_same_result(partitioned, single, tag);
                if (has_golden) {
                    expect_matches_python(partitioned, run_python_case(golden_case), 1.0e-5, tag + " vs python");
                }
            }
        }
    }
}

void test_fused_training_in_fp16()
{
    for (const auto& network : kNetworks) {
        auto setup = setup_for(network, edgeist::OptimizerKind::Sgd);
        const auto fp32 = run_training(setup);
        setup.encoding = DataEncodingId::Float16;
        const auto single = run_training(setup);
        for (const auto& starts : all_splits(setup.spec.size())) {
            expect_same_result(run_training(setup, starts), single, std::string(network.name) + " fp16 split at layer " + std::to_string(starts[1]));
        }
        // fp16 is in effect (the result differs from fp32) and stays close to it.
        bool differs = false;
        for (std::size_t i = 0; i < single.final_trainable.size() && i < fp32.final_trainable.size(); ++i) {
            differs = differs || single.final_trainable[i] != fp32.final_trainable[i];
        }
        EXPECT_TRUE(differs);
        expect_vectors_close(single.losses, fp32.losses, 5.0e-3, std::string(network.name) + " fp16 losses close to fp32");
        expect_vectors_close(single.final_trainable, fp32.final_trainable, 5.0e-3, std::string(network.name) + " fp16 parameters close to fp32");
    }
}

auto init_status(const std::vector<LayerSpec>& spec, edgeist::RuntimeMode mode, edgeist::PartitionConfig partition = {},
    edgeist::LossKind loss = edgeist::LossKind::MeanSquaredError, std::uint32_t frozen_prefix_layers = 0) -> edgeist::Status
{
    auto built = build_model(spec);
    std::vector<std::byte> scratch(1U << 18U);
    edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
    edgeist::SramStorage storage { edgeist::ByteSpan(built.trainable.data(), built.trainable.size()) };
    edgeist::TrainingConfig config;
    config.mode = mode;
    config.loss = loss;
    config.frozen_prefix_layers = frozen_prefix_layers;
    edgeist::ModelRuntime runtime;
    return runtime.init(edgeist::ModelView { model_span(built), trainable_span(built) }, storage, arena, config, partition);
}

void test_fused_hard_swish_cannot_be_trained_through()
{
    const std::vector<LayerSpec> first { linear(4, 6).fused(ActivationKind::HardSwish), linear(6, 5), linear(5, 3) };
    const std::vector<LayerSpec> middle { linear(4, 6), linear(6, 5).fused(ActivationKind::HardSwish), linear(5, 3) };
    const std::vector<LayerSpec> last { linear(4, 6), linear(6, 5), linear(5, 3).fused(ActivationKind::HardSwish) };
    const std::vector<LayerSpec> conv { conv2d(1, 2, 3, 3, 3, 1, 1).fused(ActivationKind::HardSwish), flatten(18), linear(18, 3) };
    const auto all_modes = { edgeist::RuntimeMode::FullTraining, edgeist::RuntimeMode::LastLayerTraining, edgeist::RuntimeMode::FrozenLayerTraining };
    for (const auto* spec : { &first, &middle, &last, &conv }) {
        // Inference is what a fused HardSwish is for.
        EXPECT_OK(init_status(*spec, edgeist::RuntimeMode::InferenceOnly));
        expect_same_bits(run_inference(*spec, DataEncodingId::Float32, { 0, 1, 2 }), run_inference(unfused(*spec), DataEncodingId::Float32, { 0, 1, 2 }),
            "fused hard swish inference");
        // A training mode is turned down when its backward pass runs through the layer:
        // FullTraining and FrozenLayerTraining without a frozen prefix run through every
        // layer, LastLayerTraining only through the last one.
        for (const auto mode : all_modes) {
            const auto status = init_status(*spec, mode);
            if (mode != edgeist::RuntimeMode::LastLayerTraining || spec == &last) {
                EXPECT_CODE(status, ErrorCode::UnsupportedLayer);
                EXPECT_TRUE(status.message.find("fused HardSwish") != std::string_view::npos);
            } else {
                EXPECT_OK(status);
            }
            // The standalone layer keeps its input and trains.
            EXPECT_OK(init_status(unfused(*spec), mode));
        }
    }
    // A frozen prefix that holds the layer: the pass starts behind it.
    EXPECT_OK(init_status(middle, edgeist::RuntimeMode::FrozenLayerTraining, {}, edgeist::LossKind::MeanSquaredError, 2));
    EXPECT_CODE(init_status(middle, edgeist::RuntimeMode::FrozenLayerTraining, {}, edgeist::LossKind::MeanSquaredError, 1), ErrorCode::UnsupportedLayer);
    // A partition is turned down only when it owns the layer.
    EXPECT_CODE(init_status(middle, edgeist::RuntimeMode::FullTraining, edgeist::PartitionConfig { 0, 2 }), ErrorCode::UnsupportedLayer);
    EXPECT_CODE(init_status(middle, edgeist::RuntimeMode::FullTraining, edgeist::PartitionConfig { 1, 3 }), ErrorCode::UnsupportedLayer);
    EXPECT_CODE(init_status(middle, edgeist::RuntimeMode::FullTraining, edgeist::PartitionConfig { 1, 2 }), ErrorCode::UnsupportedLayer);
    EXPECT_OK(init_status(middle, edgeist::RuntimeMode::FullTraining, edgeist::PartitionConfig { 0, 1 }));
    EXPECT_OK(init_status(middle, edgeist::RuntimeMode::FullTraining, edgeist::PartitionConfig { 2, 3 }));
    EXPECT_OK(init_status(middle, edgeist::RuntimeMode::InferenceOnly, edgeist::PartitionConfig { 1, 2 }));
    // Every other function is trainable in every position.
    for (const auto& k : kKinds) {
        if (k.kind == ActivationKind::HardSwish) {
            continue;
        }
        for (const auto mode : all_modes) {
            EXPECT_OK(init_status({ linear(4, 6).fused(k.kind), linear(6, 5).fused(k.kind), linear(5, 3).fused(k.kind) }, mode));
        }
    }
}

// --- SigmoidBinaryCrossEntropy on a fused Sigmoid ----------------------------------------------------

void test_sigmoid_bce_on_a_fused_sigmoid_python_golden()
{
    struct Case {
        const char* golden;
        std::vector<LayerSpec> fused;
        std::vector<LayerSpec> logits;
    };
    const std::vector<Case> cases {
        { "bce_fused_sigmoid_training", { linear(3, 4), relu(4), linear(4, 1).fused(ActivationKind::Sigmoid) }, { linear(3, 4), relu(4), linear(4, 1) } },
        { "bce_fused_sigmoid_wide_training", { linear(3, 4), relu(4), linear(4, 3).fused(ActivationKind::Sigmoid) },
            { linear(3, 4), relu(4), linear(4, 3) } },
    };
    for (const auto& c : cases) {
        const auto golden = run_python_case(c.golden);
        TrainSetup setup;
        setup.spec = c.fused;
        setup.loss = edgeist::LossKind::SigmoidBinaryCrossEntropy;
        setup.targets = TargetMode::Binary;
        setup.batch = 2;
        setup.samples = 8;
        const auto result = run_training(setup);
        expect_matches_python(result, golden, 1.0e-5, c.golden);

        // The sigmoid is applied once: the parameters train bit for bit like those of the
        // network that outputs logits, and the output is the sigmoid of its logits.
        auto logits_setup = setup;
        logits_setup.spec = c.logits;
        const auto logits = run_training(logits_setup);
        expect_same_bits(result.final_trainable, logits.final_trainable, std::string(c.golden) + " parameters equal the logits network");
        expect_vector_near(logits.losses, require_key(golden, "logit_losses"), 1.0e-5, std::string(c.golden) + " logit losses");
        expect_vectors_close(result.losses, logits.losses, 1.0e-6, std::string(c.golden) + " loss on probabilities equals loss on logits");
        EXPECT_EQ(result.final_output.size(), logits.final_output.size());
        for (std::size_t i = 0; i < result.final_output.size() && i < logits.final_output.size(); ++i) {
            EXPECT_EQ(bits_of(result.final_output[i]), bits_of(act::sigmoid(logits.final_output[i])));
        }
        // The standalone Sigmoid layer behind the same layers is the same model.
        expect_same_result(run_training(unfused_setup(setup)), result, std::string(c.golden) + " standalone sigmoid layer");
        // In partitions, with Adam and when only the last layer is trained.
        for (const auto& starts : all_splits(setup.spec.size())) {
            expect_same_result(run_training(setup, starts), result, std::string(c.golden) + " split at layer " + std::to_string(starts[1]));
        }
        auto variant = setup;
        variant.optimizer = edgeist::OptimizerKind::Adam;
        variant.mode = edgeist::RuntimeMode::LastLayerTraining;
        auto variant_logits = variant;
        variant_logits.spec = c.logits;
        expect_same_bits(run_training(variant).final_trainable, run_training(variant_logits).final_trainable,
            std::string(c.golden) + " adam, last layer: parameters equal the logits network");

        // With any other loss the fused Sigmoid is an ordinary activation with its real derivative.
        auto mse = setup;
        mse.loss = edgeist::LossKind::MeanSquaredError;
        expect_same_result(run_training(mse), run_training(unfused_setup(mse)), std::string(c.golden) + " with mse");
        bool differs = false;
        const auto mse_result = run_training(mse);
        for (std::size_t i = 0; i < mse_result.final_trainable.size() && i < result.final_trainable.size(); ++i) {
            differs = differs || bits_of(mse_result.final_trainable[i]) != bits_of(result.final_trainable[i]);
        }
        EXPECT_TRUE(differs);
    }
    // A fused Sigmoid that is not in the last layer has nothing to do with the loss.
    TrainSetup inner;
    inner.spec = { linear(3, 4).fused(ActivationKind::Sigmoid), linear(4, 1) };
    inner.loss = edgeist::LossKind::SigmoidBinaryCrossEntropy;
    inner.targets = TargetMode::Binary;
    inner.batch = 2;
    inner.samples = 8;
    expect_same_result(run_training(inner), run_training(unfused_setup(inner)), "fused sigmoid in an inner layer");
    // A model that ends in a sigmoid is still not a Softmax model.
    EXPECT_CODE(init_status({ linear(3, 4), linear(4, 2).fused(ActivationKind::Sigmoid) }, edgeist::RuntimeMode::FullTraining, {},
                    edgeist::LossKind::CrossEntropy),
        ErrorCode::InvalidArgument);
    EXPECT_OK(init_status({ linear(3, 4), linear(4, 2).fused(ActivationKind::Sigmoid) }, edgeist::RuntimeMode::FullTraining, {},
        edgeist::LossKind::SigmoidBinaryCrossEntropy));
}
#endif // EDGEIST_ENABLE_TRAINING

} // namespace

int main()
{
    RUN_TEST(test_linear_kernel_applies_the_fused_activation);
    RUN_TEST(test_conv2d_kernel_applies_the_fused_activation);
    RUN_TEST(test_fused_inference_equals_standalone_layers_in_fp32);
    RUN_TEST(test_fused_inference_python_golden);
    RUN_TEST(test_fused_inference_in_partitions);
    RUN_TEST(test_fused_activation_needs_no_memory);
#if EDGEIST_ENABLE_TRAINING
    RUN_TEST(test_fused_training_equals_standalone_layers_in_fp32);
    RUN_TEST(test_fused_training_python_golden);
    RUN_TEST(test_fused_training_in_partitions);
    RUN_TEST(test_fused_training_in_fp16);
    RUN_TEST(test_fused_hard_swish_cannot_be_trained_through);
    RUN_TEST(test_sigmoid_bce_on_a_fused_sigmoid_python_golden);
#endif
    return testsupport::finish("Edgeist fused activation");
}
