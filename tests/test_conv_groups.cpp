// Grouped convolution (depthwise, pointwise, grouped, dilated) and the Linear layer.
//
// Two references:
//
// - tools/golden_conv_groups.py: every shape of its SHAPES table and its networks, through
//   the kernels and through ModelRuntime, for inference in fp32, fp16 and int8 and for a few
//   training steps with SGD and Adam.
// - tests/reference_layers.hpp: the Conv2d and Linear kernels as they were before they got
//   their fast paths. The kernels must produce the same bits as these on many random shapes,
//   in every execution type and in mixed types, forward and backward.
#include "random_tensors.hpp"
#include "reference_layers.hpp"
#include "test_support.hpp"

#include <cstdint>
#include <limits>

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
using edgeist::layers::Conv2DLayer;
using edgeist::layers::Conv2DParams;
using edgeist::layers::Conv2DPath;
using edgeist::layers::LinearLayer;

const std::array<NumericDataType, 3> kTypes { NumericDataType::Float32, NumericDataType::Float16, NumericDataType::Int8 };
const std::array<DataEncodingId, 3> kEncodings { DataEncodingId::Float32, DataEncodingId::Float16, DataEncodingId::Int8 };

// The scales of the golden model (tools/golden_conv_groups.py): activations and bias 1/64, int8
// weights 1/63, which makes an int8 output that lies exactly between two integers impossible.
constexpr float kActivationScale = 1.0F / 64.0F;
constexpr float kInt8WeightScale = 1.0F / 63.0F;

// --- Small helpers -------------------------------------------------------------------------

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

auto samples_of(const GoldenMap& golden, const std::string& key) -> std::vector<std::size_t>
{
    std::vector<std::size_t> samples;
    for (const double sample : require_key(golden, key)) {
        samples.push_back(static_cast<std::size_t>(sample));
    }
    return samples;
}

// --- The data of tools/golden_conv_groups.py -------------------------------------------------

// conv2d() of the model builder with the options of conv() in the golden model.
auto conv(std::uint32_t cin, std::uint32_t cout, std::uint32_t h, std::uint32_t w, std::uint32_t k, std::uint32_t pad, std::uint32_t stride,
    std::uint32_t groups = 1, std::uint32_t dilation = 1, ActivationKind activation = ActivationKind::None) -> LayerSpec
{
    return conv2d(cin, cout, h, w, k, pad, stride).grouped(groups).dilated(dilation).fused(activation);
}

struct Shape {
    const char* name;
    LayerSpec spec;
};

// SHAPES of the golden model.
auto shapes() -> const std::vector<Shape>&
{
    static const std::vector<Shape> all {
        { "dw_s1", conv(4, 4, 5, 5, 3, 1, 1, 4) },
        { "dw_s2", conv(4, 4, 5, 5, 3, 1, 2, 4) },
        { "dw_rect", conv(3, 3, 4, 7, 3, 1, 2, 3, 1, ActivationKind::ReLU6) },
        { "dw_valid", conv(3, 3, 5, 4, 3, 0, 1, 3) },
        { "dw_mult", conv(3, 6, 4, 5, 3, 1, 1, 3) },
        { "pw", conv(6, 4, 3, 4, 1, 0, 1) },
        { "pw_s2", conv(4, 6, 5, 4, 1, 0, 2, 1, 1, ActivationKind::ReLU) },
        { "pw_g2", conv(6, 4, 3, 3, 1, 0, 1, 2) },
        { "g2", conv(4, 6, 5, 5, 3, 1, 1, 2) },
        { "g4", conv(8, 8, 4, 6, 3, 1, 2, 4) },
        { "dil_g2", conv(4, 4, 7, 6, 3, 2, 1, 2, 2) },
        { "dil_dw", conv(3, 3, 6, 7, 3, 2, 2, 3, 2) },
        { "dw_g300", conv(300, 300, 2, 2, 3, 1, 2, 300) },
        { "g260", conv(520, 260, 2, 2, 3, 1, 2, 260) },
    };
    return all;
}

// MOBILE_BLOCKS of the golden model; MOBILE_NET, GROUPED_NET and DILATED_NET follow below.
auto mobile_blocks() -> std::vector<LayerSpec>
{
    return { conv(2, 4, 7, 6, 3, 1, 2, 1, 1, ActivationKind::ReLU6), conv(4, 4, 4, 3, 3, 1, 1, 4, 1, ActivationKind::ReLU6),
        conv(4, 6, 4, 3, 1, 0, 1, 1, 1, ActivationKind::ReLU6), conv(6, 6, 4, 3, 3, 1, 2, 6, 1, ActivationKind::ReLU6),
        conv(6, 8, 2, 2, 1, 0, 1, 1, 1, ActivationKind::ReLU6) };
}

#if EDGEIST_ENABLE_TRAINING
// The networks of the training cases.
auto mobile_net() -> std::vector<LayerSpec>
{
    auto net = mobile_blocks();
    net.push_back(flatten(32));
    net.push_back(linear(32, 3));
    net.push_back(softmax(3));
    return net;
}

auto grouped_net() -> std::vector<LayerSpec>
{
    return { conv(4, 4, 5, 4, 3, 1, 1, 2), relu(80), conv(4, 8, 5, 4, 3, 1, 2, 4), tanh_layer(48), conv(8, 4, 3, 2, 1, 0, 1, 2), flatten(24),
        linear(24, 3), softmax(3) };
}

auto dilated_net() -> std::vector<LayerSpec>
{
    return { conv(2, 4, 5, 5, 3, 2, 1, 2, 2, ActivationKind::Tanh), conv(4, 4, 5, 5, 3, 2, 2, 2, 2), flatten(36), linear(36, 2) };
}
#endif

auto weight_count(const LayerSpec& s) -> std::size_t
{
    if (s.kind == LayerSpec::Kind::Linear) {
        return static_cast<std::size_t>(s.a) * s.b;
    }
    return static_cast<std::size_t>(s.b) * (s.a / s.groups) * s.e * s.e;
}

// typed_layers() of the golden model: the weights of the inference cases are k / 63 instead of
// the k / 64 of exact_params(). The seeds are those of build_model().
auto typed_spec(std::vector<LayerSpec> spec) -> std::vector<LayerSpec>
{
    std::size_t seed = 1;
    for (auto& layer : spec) {
        if (layer.kind == LayerSpec::Kind::Flatten) {
            continue;
        }
        if (layer.kind != LayerSpec::Kind::Linear && layer.kind != LayerSpec::Kind::Conv2d) {
            fail("typed_spec knows the layer", __FILE__, __LINE__);
            continue;
        }
        auto weights = exact_params(weight_count(layer), seed);
        for (auto& value : weights) {
            value = value * 64.0F / 63.0F;
        }
        layer = layer.with_weights(std::move(weights));
        seed += 2U;
    }
    return spec;
}

// typed_inputs() of the golden model: j / 61 instead of the j / 64 of exact_inputs().
auto typed_inputs(std::size_t count, std::size_t sample, float input_scale = 1.0F) -> std::vector<float>
{
    auto input = exact_inputs(count, sample);
    for (auto& value : input) {
        value = value * 64.0F / 61.0F * input_scale;
    }
    return input;
}

auto conv_params(const LayerSpec& s) -> Conv2DParams
{
    Conv2DParams p;
    p.channels_in = s.a;
    p.channels_out = s.b;
    p.input_h = s.c;
    p.input_w = s.d;
    p.output_h = conv_output_size(s, s.c);
    p.output_w = conv_output_size(s, s.d);
    p.kernel_h = p.kernel_w = s.e;
    p.pad_h = p.pad_w = s.f;
    p.stride_h = p.stride_w = s.g;
    p.dilation_h = p.dilation_w = s.dilation;
    p.groups = s.groups;
    p.activation = s.activation;
    return p;
}

auto output_elements(const Conv2DParams& p) -> std::size_t
{
    return static_cast<std::size_t>(p.channels_out) * p.output_h * p.output_w;
}

auto input_elements(const Conv2DParams& p) -> std::size_t
{
    return static_cast<std::size_t>(p.channels_in) * p.input_h * p.input_w;
}

auto inference_config(DataEncodingId encoding) -> edgeist::TrainingConfig
{
    TrainSetup setup;
    setup.encoding = encoding;
    auto config = make_training_config(setup);
    config.mode = edgeist::RuntimeMode::InferenceOnly;
    config.quantization.activation_scale = kActivationScale;
    config.quantization.weight_scale = kInt8WeightScale;
    return config;
}

// Inference of a model of `spec` (already with its typed weights) for the given samples.
auto run_inference(const std::vector<LayerSpec>& spec, DataEncodingId encoding, const std::vector<std::size_t>& samples, float input_scale = 1.0F)
    -> std::vector<float>
{
    const auto built = build_model(spec, encoding);
    LocalPartition node(built, inference_config(encoding), edgeist::PartitionConfig {});
    std::vector<float> all;
    for (const auto sample : samples) {
        const auto input = typed_inputs(built.input_elements, sample, input_scale);
        std::vector<float> output(built.output_elements, 0.0F);
        EXPECT_OK(node.runtime.inference(ConstSpan<float>(input), Span<float>(output)));
        all.insert(all.end(), output.begin(), output.end());
    }
    return all;
}

// The samples of a golden inference case and the tolerance for its numbers: fp32 results differ
// by float32 rounding; fp16 and int8 results are exact, because the golden model forms the sums
// in float32 and only uses samples whose rounding does not depend on the tie rule.
struct TypedCase {
    std::vector<std::size_t> samples;
    double tolerance;
    std::string key;
};

auto typed_case(const GoldenMap& golden, const std::string& prefix, NumericDataType type) -> TypedCase
{
    const std::string key = prefix + "_" + type_name(type);
    if (type == NumericDataType::Float32) {
        return { { 0, 1 }, 1.0e-5, key };
    }
    auto samples = samples_of(golden, key + "_samples");
    EXPECT_EQ(samples.size(), 2U);
    return { samples, 1.0e-6, key };
}

// --- Kernels against the golden model ----------------------------------------------------------

void test_conv_kernel_python_golden()
{
    const auto golden = run_python_case("convg_layers");
    for (const auto& shape : shapes()) {
        const auto spec = typed_spec({ shape.spec }).front();
        const auto p = conv_params(spec);
        const auto bias = exact_params(p.channels_out, 2);
        for (const auto type : kTypes) {
            const float weight_scale = type == NumericDataType::Int8 ? kInt8WeightScale : 1.0F;
            const auto w = encode(spec.weights, type, weight_scale);
            const auto b = encode(bias, type, kTestParamScale);
            const auto c = typed_case(golden, shape.name, type);
            std::vector<float> outputs;
            for (const auto sample : c.samples) {
                const auto x = encode(typed_inputs(input_elements(p), sample), type, kActivationScale);
                std::vector<std::byte> out(edgeist::typed_tensor_bytes(output_elements(p), type));
                EXPECT_OK(Conv2DLayer::forward(const_view(x, type, kActivationScale), const_view(w, type, weight_scale),
                    const_view(b, type, kTestParamScale), mutable_view(out, type, kActivationScale), p));
                const auto values = decode(out, type, kActivationScale);
                outputs.insert(outputs.end(), values.begin(), values.end());
            }
            expect_vector_near(outputs, require_key(golden, c.key), c.tolerance, std::string("kernel ") + c.key);
        }

        // Gradients of the convolution for sample 0, in float32.
        const std::string name = shape.name;
        const auto x = encode(typed_inputs(input_elements(p), 0), NumericDataType::Float32, 1.0F);
        const auto w = encode(spec.weights, NumericDataType::Float32, 1.0F);
        std::vector<float> grad_output;
        for (const double value : require_key(golden, name + "_grad_output")) {
            grad_output.push_back(static_cast<float>(value));
        }
        EXPECT_EQ(grad_output.size(), output_elements(p));
        std::vector<float> grad_input(input_elements(p), 7.0F); // overwritten
        std::vector<float> grad_weights(spec.weights.size(), 0.0F);
        std::vector<float> grad_bias(p.channels_out, 0.0F);
        EXPECT_OK(Conv2DLayer::backward(const_view(x, NumericDataType::Float32, 1.0F), ConstSpan<float>(grad_output),
            const_view(w, NumericDataType::Float32, 1.0F), Span<float>(grad_input), Span<float>(grad_weights), Span<float>(grad_bias), p, false));
        expect_vector_near(grad_input, require_key(golden, name + "_grad_input"), 1.0e-5, name + " grad_input");
        expect_vector_near(grad_weights, require_key(golden, name + "_grad_weights"), 1.0e-5, name + " grad_weights");
        expect_vector_near(grad_bias, require_key(golden, name + "_grad_bias"), 1.0e-5, name + " grad_bias");

        // accumulate adds the same gradients to what is there (term by term, so the sum is not
        // bit for bit twice the gradient); without parameter gradients only the input gradient is written.
        auto twice_weights = grad_weights;
        auto twice_bias = grad_bias;
        std::vector<float> again(input_elements(p), -3.0F);
        EXPECT_OK(Conv2DLayer::backward(const_view(x, NumericDataType::Float32, 1.0F), ConstSpan<float>(grad_output),
            const_view(w, NumericDataType::Float32, 1.0F), Span<float>(again), Span<float>(twice_weights), Span<float>(twice_bias), p, true));
        expect_same_bits(again, grad_input, name + " grad_input with accumulate");
        for (auto& value : grad_weights) {
            value *= 2.0F;
        }
        for (auto& value : grad_bias) {
            value *= 2.0F;
        }
        expect_vectors_close(twice_weights, grad_weights, 2.0e-5, name + " grad_weights accumulated twice");
        expect_vectors_close(twice_bias, grad_bias, 2.0e-5, name + " grad_bias accumulated twice");
        std::vector<float> input_only(input_elements(p), 5.0F);
        EXPECT_OK(Conv2DLayer::backward(const_view(x, NumericDataType::Float32, 1.0F), ConstSpan<float>(grad_output),
            const_view(w, NumericDataType::Float32, 1.0F), Span<float>(input_only), {}, {}, p, false, false));
        expect_same_bits(input_only, grad_input, name + " grad_input without parameter gradients");
    }
}

// --- ModelRuntime against the golden model -------------------------------------------------------

void test_conv_layers_inference_python_golden()
{
    const auto golden = run_python_case("convg_layers");
    for (const auto& shape : shapes()) {
        const auto spec = typed_spec({ shape.spec });
        for (const auto encoding : kEncodings) {
            const auto c = typed_case(golden, shape.name, edgeist::data_encoding_to_numeric_type(encoding));
            expect_vector_near(run_inference(spec, encoding, c.samples), require_key(golden, c.key), c.tolerance, std::string("runtime ") + c.key);
        }
        // The reader keeps what the layer header says.
        edgeist::ModelInfo info;
        const auto built = build_model(spec);
        EXPECT_OK(edgeist::validate_model(model_span(built), trainable_span(built), &info));
        EXPECT_EQ(info.layers.size(), 1U);
        EXPECT_EQ(info.layers[0].groups, shape.spec.groups);
        EXPECT_EQ(info.layers[0].dilation[0], shape.spec.dilation);
        EXPECT_EQ(info.layers[0].dilation[1], shape.spec.dilation);
    }
}

void test_mobile_blocks_inference_python_golden()
{
    const auto golden = run_python_case("convg_mobile_inference");
    const auto spec = typed_spec(mobile_blocks());
    for (const auto encoding : kEncodings) {
        const auto c = typed_case(golden, "blocks", edgeist::data_encoding_to_numeric_type(encoding));
        expect_vector_near(run_inference(spec, encoding, c.samples), require_key(golden, c.key), c.tolerance, c.key);
    }
    // Inputs that drive the fused ReLU6 into saturation.
    const auto input_scale = static_cast<float>(require_key(golden, "wide_input_scale").front());
    for (const auto encoding : { DataEncodingId::Float32, DataEncodingId::Float16 }) {
        const auto c = typed_case(golden, "wide", edgeist::data_encoding_to_numeric_type(encoding));
        expect_vector_near(run_inference(spec, encoding, c.samples, input_scale), require_key(golden, c.key), c.tolerance, c.key);

        // The outputs of the layers contain both bounds of ReLU6.
        const auto built = build_model(spec, encoding);
        LocalPartition node(built, inference_config(encoding), edgeist::PartitionConfig {});
        const auto input = typed_inputs(built.input_elements, c.samples.front(), input_scale);
        std::vector<float> output(built.output_elements, 0.0F);
        std::vector<float> values(512, -1.0F);
        std::vector<std::uint32_t> offsets(spec.size() + 1U, 0U);
        edgeist::ActivationTraceBuffer trace { Span<float>(values), Span<std::uint32_t>(offsets), 0U, 0U };
        EXPECT_OK(node.runtime.inference_with_trace(ConstSpan<float>(input), Span<float>(output), trace));
        EXPECT_EQ(trace.layer_count, spec.size());
        const auto end = values.begin() + static_cast<std::ptrdiff_t>(trace.used_values);
        EXPECT_TRUE(std::find(values.begin(), end, 6.0F) != end);
        EXPECT_TRUE(std::find(values.begin(), end, 0.0F) != end);
    }
}

#if EDGEIST_ENABLE_TRAINING
void test_grouped_training_python_golden()
{
    struct Network {
        const char* name;
        std::vector<LayerSpec> spec;
        edgeist::LossKind loss;
        TargetMode targets;
    };
    const std::vector<Network> networks {
        { "mobile", mobile_net(), edgeist::LossKind::CrossEntropy, TargetMode::OneHot },
        { "grouped", grouped_net(), edgeist::LossKind::CrossEntropy, TargetMode::OneHot },
        { "dilated", dilated_net(), edgeist::LossKind::MeanSquaredError, TargetMode::Regression },
    };
    for (const auto& network : networks) {
        for (const auto optimizer : { edgeist::OptimizerKind::Sgd, edgeist::OptimizerKind::Adam }) {
            const bool adam = optimizer == edgeist::OptimizerKind::Adam;
            const std::string case_name = std::string("convg_") + network.name + (adam ? "_adam" : "_sgd");
            const auto golden = run_python_case(case_name);
            TrainSetup setup;
            setup.spec = network.spec;
            setup.loss = network.loss;
            setup.targets = network.targets;
            setup.optimizer = optimizer;
            setup.learning_rate = adam ? 0.01F : 0.05F;
            setup.batch = 2;
            setup.samples = 6;
            const auto result = run_single_device_training(setup);
            expect_vector_near(result.losses, require_key(golden, "losses"), 1.0e-5, case_name + " losses");
            expect_vector_near(result.final_trainable, require_key(golden, "final_trainable"), 1.0e-5, case_name + " final trainable");
            expect_vector_near(result.final_output, require_key(golden, "final_output"), 1.0e-5, case_name + " final output");

            // Every parameter block moved: the gradients reached the weights and the bias of every
            // layer. (The trainable image holds weights, then bias, per layer, see build_model().)
            const auto initial = decode_trainable(build_model(setup).trainable, setup.encoding);
            EXPECT_EQ(initial.size(), result.final_trainable.size());
            std::size_t offset = 0;
            std::size_t blocks = 0;
            for (const auto& layer : setup.spec) {
                if (layer.kind != LayerSpec::Kind::Linear && layer.kind != LayerSpec::Kind::Conv2d) {
                    continue;
                }
                for (const std::size_t count : { weight_count(layer), static_cast<std::size_t>(layer.b) }) {
                    bool moved = false;
                    for (std::size_t i = offset; i < offset + count && i < initial.size() && i < result.final_trainable.size(); ++i) {
                        moved = moved || bits_of(initial[i]) != bits_of(result.final_trainable[i]);
                    }
                    EXPECT_TRUE(moved);
                    offset += count;
                    ++blocks;
                }
            }
            EXPECT_EQ(offset, initial.size());
            EXPECT_TRUE(blocks >= 6U);
        }
    }
}
#endif

// --- Path selection ----------------------------------------------------------------------------

void test_conv_path_selection()
{
    // The shapes of the golden model take the path they are named after.
    for (const auto& shape : shapes()) {
        const std::string name = shape.name;
        const auto expected = name.rfind("pw", 0) == 0 ? Conv2DPath::Pointwise
                                                       : (name.rfind("dw", 0) == 0 || name == "dil_dw" ? Conv2DPath::Depthwise : Conv2DPath::Generic);
        EXPECT_TRUE(Conv2DLayer::path(conv_params(shape.spec)) == expected);
    }
    // cin, cout, input h x w, output h x w, kernel h x w, padding, stride, dilation, groups
    const Conv2DParams depthwise { 8, 8, 6, 6, 6, 6, 3, 3, 1, 1, 1, 1, 1, 1, 8 };
    EXPECT_TRUE(Conv2DLayer::path(depthwise) == Conv2DPath::Depthwise);
    auto p = depthwise;
    p.channels_out = 24; // channel multiplier 3
    EXPECT_TRUE(Conv2DLayer::path(p) == Conv2DPath::Depthwise);
    p = depthwise;
    p.kernel_h = 5; // any kernel, stride and dilation
    p.stride_w = 2;
    p.dilation_h = 3;
    EXPECT_TRUE(Conv2DLayer::path(p) == Conv2DPath::Depthwise);
    p = depthwise;
    p.groups = 4; // two input channels per group
    EXPECT_TRUE(Conv2DLayer::path(p) == Conv2DPath::Generic);
    p.groups = 1;
    EXPECT_TRUE(Conv2DLayer::path(p) == Conv2DPath::Generic);
    // A plain convolution of a single input channel has one input channel per group, too.
    EXPECT_TRUE(Conv2DLayer::path(Conv2DParams { 1, 8, 6, 6, 6, 6, 3, 3, 1, 1, 1, 1, 1, 1, 1 }) == Conv2DPath::Depthwise);

    const Conv2DParams pointwise { 8, 16, 6, 5, 6, 5, 1, 1, 0, 0, 1, 1, 1, 1, 1 };
    EXPECT_TRUE(Conv2DLayer::path(pointwise) == Conv2DPath::Pointwise);
    p = pointwise;
    p.groups = 4; // grouped pointwise
    EXPECT_TRUE(Conv2DLayer::path(p) == Conv2DPath::Pointwise);
    p.groups = 8; // a 1x1 depthwise convolution is pointwise
    EXPECT_TRUE(Conv2DLayer::path(p) == Conv2DPath::Pointwise);
    p = pointwise;
    p.dilation_h = p.dilation_w = 3; // without meaning for a 1x1 kernel
    EXPECT_TRUE(Conv2DLayer::path(p) == Conv2DPath::Pointwise);
    p = pointwise;
    p.stride_h = p.stride_w = 2; // 6x5 -> 3x3
    p.output_h = p.output_w = 3;
    EXPECT_TRUE(Conv2DLayer::path(p) == Conv2DPath::Pointwise);
    p.output_w = 4; // column 3 * 2 = 6 is outside the 5 input columns
    EXPECT_TRUE(Conv2DLayer::path(p) == Conv2DPath::Generic);
    p = pointwise;
    p.output_h = 7; // more rows than the input has
    EXPECT_TRUE(Conv2DLayer::path(p) == Conv2DPath::Generic);
    p = pointwise;
    p.pad_w = 1; // padding
    EXPECT_TRUE(Conv2DLayer::path(p) == Conv2DPath::Generic);
    p.groups = 8;
    p.channels_out = 8;
    EXPECT_TRUE(Conv2DLayer::path(p) == Conv2DPath::Depthwise);
    p = pointwise;
    p.kernel_w = 2;
    EXPECT_TRUE(Conv2DLayer::path(p) == Conv2DPath::Generic);
    // What the layer rejects has no path of its own.
    p = depthwise;
    p.groups = 0;
    EXPECT_TRUE(Conv2DLayer::path(p) == Conv2DPath::Generic);
    p = depthwise;
    p.groups = 3;
    EXPECT_TRUE(Conv2DLayer::path(p) == Conv2DPath::Generic);
    p = pointwise;
    p.stride_h = 0;
    EXPECT_TRUE(Conv2DLayer::path(p) == Conv2DPath::Generic);
    p = depthwise;
    p.kernel_w = 0;
    EXPECT_TRUE(Conv2DLayer::path(p) == Conv2DPath::Generic);
}

// --- Kernels against the implementation before the fast paths -----------------------------------

auto describe(const Conv2DParams& p) -> std::string
{
    std::ostringstream out;
    out << "cin " << p.channels_in << " cout " << p.channels_out << " groups " << p.groups << " in " << p.input_h << "x" << p.input_w << " out "
        << p.output_h << "x" << p.output_w << " kernel " << p.kernel_h << "x" << p.kernel_w << " pad " << p.pad_h << "," << p.pad_w << " stride "
        << p.stride_h << "," << p.stride_w << " dilation " << p.dilation_h << "," << p.dilation_w << " activation "
        << static_cast<int>(p.activation);
    return out.str();
}

auto weight_elements(const Conv2DParams& p) -> std::size_t
{
    return static_cast<std::size_t>(p.channels_out) * (p.channels_in / p.groups) * p.kernel_h * p.kernel_w;
}

// Output rows or columns as the usual formula gives them; 1 where the kernel does not fit.
auto formula_output(std::uint32_t in, std::uint32_t kernel, std::uint32_t pad, std::uint32_t stride, std::uint32_t dilation) -> std::uint32_t
{
    const auto span = static_cast<std::int64_t>(dilation) * (kernel - 1U) + 1;
    const auto room = static_cast<std::int64_t>(in) + 2 * static_cast<std::int64_t>(pad) - span;
    return room < 0 ? 1U : static_cast<std::uint32_t>(room / stride) + 1U;
}

constexpr std::array<ActivationKind, 7> kActivations { ActivationKind::None, ActivationKind::ReLU, ActivationKind::ReLU6, ActivationKind::Sigmoid,
    ActivationKind::Tanh, ActivationKind::HardSigmoid, ActivationKind::HardSwish };

// Random convolutions: depthwise with and without a channel multiplier, pointwise, grouped,
// plain; kernels, strides, paddings and dilations that differ between the two directions; 1x1
// inputs and kernels; kernels larger than the padded input; and output sizes that are not what
// the formula gives (taps outside the input are skipped, also at the bottom and at the right).
auto random_conv(Rng& rng) -> Conv2DParams
{
    Conv2DParams p;
    const auto flavour = rng.range(0, 9);
    p.groups = rng.pick(std::array<std::uint32_t, 8> { 1, 1, 1, 2, 2, 3, 4, 7 });
    std::uint32_t in_per_group = rng.range(1, 3);
    std::uint32_t out_per_group = rng.range(1, 3);
    if (flavour <= 2U) { // depthwise
        p.groups = rng.range(1, 9);
        in_per_group = 1;
        out_per_group = rng.pick(std::array<std::uint32_t, 4> { 1, 1, 2, 3 });
    }
    p.input_h = rng.pick(std::array<std::uint32_t, 8> { 1, 1, 2, 3, 4, 5, 6, 8 });
    p.input_w = rng.pick(std::array<std::uint32_t, 8> { 1, 2, 3, 4, 5, 6, 7, 9 });
    p.kernel_h = rng.pick(std::array<std::uint32_t, 6> { 1, 2, 3, 3, 3, 4 });
    p.kernel_w = rng.pick(std::array<std::uint32_t, 6> { 1, 2, 3, 3, 3, 5 });
    p.pad_h = rng.pick(std::array<std::uint32_t, 6> { 0, 0, 1, 1, 2, 3 });
    p.pad_w = rng.pick(std::array<std::uint32_t, 6> { 0, 0, 1, 1, 2, 4 });
    p.stride_h = rng.pick(std::array<std::uint32_t, 5> { 1, 1, 1, 2, 3 });
    p.stride_w = rng.pick(std::array<std::uint32_t, 5> { 1, 1, 2, 2, 3 });
    p.dilation_h = rng.pick(std::array<std::uint32_t, 5> { 1, 1, 1, 2, 3 });
    p.dilation_w = rng.pick(std::array<std::uint32_t, 5> { 1, 1, 1, 2, 2 });
    if (flavour == 3U || flavour == 4U) { // pointwise, also with more input channels per group than a loop pass takes
        in_per_group = rng.range(1, 11);
        p.kernel_h = p.kernel_w = 1;
        p.pad_h = p.pad_w = 0;
    }
    p.channels_in = p.groups * in_per_group;
    p.channels_out = p.groups * out_per_group;
    if (flavour == 5U) { // 3x3, padding 1: the MobileNet kernel
        p.kernel_h = p.kernel_w = 3;
        p.pad_h = p.pad_w = 1;
        p.dilation_h = p.dilation_w = 1;
    }
    p.output_h = formula_output(p.input_h, p.kernel_h, p.pad_h, p.stride_h, p.dilation_h);
    p.output_w = formula_output(p.input_w, p.kernel_w, p.pad_w, p.stride_w, p.dilation_w);
    if (rng.chance(12)) {
        p.output_h += rng.range(1, 2);
    } else if (rng.chance(6) && p.output_h > 0U) {
        p.output_h -= 1U;
    }
    if (rng.chance(12)) {
        p.output_w += rng.range(1, 2);
    } else if (rng.chance(6) && p.output_w > 0U) {
        p.output_w -= 1U;
    }
    p.activation = rng.chance(60) ? ActivationKind::None : rng.pick(kActivations);
    return p;
}

struct TypeSet {
    NumericDataType input;
    NumericDataType weights;
    NumericDataType bias;
    NumericDataType output;
};

// The three execution types, and combinations of types that the runtime does not use today but
// that the kernels accept: int8 tensors with a float32 bias (the quantisation work package),
// a float32 output of lower-precision tensors (tests/test_fused_activation.cpp), anything else.
auto random_types(Rng& rng) -> TypeSet
{
    const auto choice = rng.range(0, 11);
    if (choice <= 8U) {
        const auto type = kTypes[choice % 3U];
        return { type, type, type, type };
    }
    if (choice == 9U) {
        return { NumericDataType::Int8, NumericDataType::Int8, rng.pick(kTypes), NumericDataType::Int8 };
    }
    if (choice == 10U) {
        const auto type = rng.pick(kTypes);
        return { type, type, type, NumericDataType::Float32 };
    }
    return { rng.pick(kTypes), rng.pick(kTypes), rng.pick(kTypes), rng.pick(kTypes) };
}

// Forward of one convolution with the kernel and with the reference.
void compare_conv_forward(Rng& rng, const Conv2DParams& p, const TypeSet& types, const std::string& tag)
{
    const Tensor input(rng, types.input, input_elements(p));
    const Tensor weights(rng, types.weights, weight_elements(p));
    const Tensor bias(rng, types.bias, p.channels_out);
    Tensor expected(rng, types.output, output_elements(p));
    Tensor actual = expected; // the same content before the call, so an element that is not written shows
    const std::string what = tag + " " + type_name(types.input) + "/" + type_name(types.weights) + "/" + type_name(types.bias) + "/"
        + type_name(types.output) + " " + describe(p);
    const auto reference_status = reference::conv2d_forward(input.view(), weights.view(), bias.view(), expected.mutable_view(), p);
    const auto status = Conv2DLayer::forward(input.view(), weights.view(), bias.view(), actual.mutable_view(), p);
    expect_same_status(status, reference_status, what);
    expect_same_bytes(actual.storage, expected.storage, what);
}

void compare_conv_backward(Rng& rng, const Conv2DParams& p, NumericDataType input_type, NumericDataType weight_type, bool accumulate,
    bool parameter_gradients, const std::string& tag)
{
    const Tensor input(rng, input_type, input_elements(p));
    const Tensor weights(rng, weight_type, weight_elements(p));
    const auto grad_output = random_floats(rng, output_elements(p));
    // What is in the gradient buffers before the call: grad_input is overwritten; the parameter
    // gradients are added to with `accumulate`, overwritten without, and untouched when they are not computed.
    const auto grad_input_before = random_floats(rng, input_elements(p));
    const auto grad_weights_before = random_floats(rng, weight_elements(p));
    const auto grad_bias_before = random_floats(rng, p.channels_out);
    auto expected_input = grad_input_before;
    auto expected_weights = grad_weights_before;
    auto expected_bias = grad_bias_before;
    auto actual_input = grad_input_before;
    auto actual_weights = grad_weights_before;
    auto actual_bias = grad_bias_before;
    const std::string what = tag + " " + type_name(input_type) + "/" + type_name(weight_type) + (accumulate ? " accumulate" : " overwrite")
        + (parameter_gradients ? " " : " input gradient only ") + describe(p);
    const auto reference_status = reference::conv2d_backward(input.view(), ConstSpan<float>(grad_output), weights.view(),
        Span<float>(expected_input), Span<float>(expected_weights), Span<float>(expected_bias), p, accumulate, parameter_gradients);
    const auto status = Conv2DLayer::backward(input.view(), ConstSpan<float>(grad_output), weights.view(), Span<float>(actual_input),
        Span<float>(actual_weights), Span<float>(actual_bias), p, accumulate, parameter_gradients);
    expect_same_status(status, reference_status, what);
    expect_same_floats(actual_input, expected_input, what + " grad_input");
    expect_same_floats(actual_weights, expected_weights, what + " grad_weights");
    expect_same_floats(actual_bias, expected_bias, what + " grad_bias");
    if (!parameter_gradients) {
        expect_same_floats(actual_weights, grad_weights_before, what + " grad_weights untouched");
        expect_same_floats(actual_bias, grad_bias_before, what + " grad_bias untouched");
    }
}

void test_conv_forward_equals_reference_on_random_shapes()
{
    Rng rng(20261118);
    std::array<std::size_t, 3> taken {};
    std::size_t multiplier = 0;
    std::size_t grouped = 0;
    for (std::size_t i = 0; i < 1500; ++i) {
        const auto p = random_conv(rng);
        taken[static_cast<std::size_t>(Conv2DLayer::path(p))] += 1U;
        multiplier += p.groups == p.channels_in && p.channels_out > p.channels_in ? 1U : 0U;
        grouped += p.groups > 1U && p.groups < p.channels_in ? 1U : 0U;
        compare_conv_forward(rng, p, random_types(rng), "forward " + std::to_string(i));
        if (g_failures > 20) {
            return;
        }
    }
    // The generator reaches every path and every kind of convolution often.
    EXPECT_TRUE(taken[static_cast<std::size_t>(Conv2DPath::Generic)] > 300U);
    EXPECT_TRUE(taken[static_cast<std::size_t>(Conv2DPath::Depthwise)] > 300U);
    EXPECT_TRUE(taken[static_cast<std::size_t>(Conv2DPath::Pointwise)] > 150U);
    EXPECT_TRUE(multiplier > 150U && grouped > 300U);
}

void test_conv_backward_equals_reference_on_random_shapes()
{
    Rng rng(4711);
    for (std::size_t i = 0; i < 1200; ++i) {
        const auto p = random_conv(rng);
        const auto types = random_types(rng);
        compare_conv_backward(rng, p, types.input, types.weights, rng.chance(50), rng.chance(70), "backward " + std::to_string(i));
        if (g_failures > 20) {
            return;
        }
    }
}

// The shapes of the golden model and a few special ones, in every execution type and with every flag.
void test_conv_equals_reference_on_named_shapes()
{
    Rng rng(99);
    std::vector<std::pair<std::string, Conv2DParams>> cases;
    for (const auto& shape : shapes()) {
        cases.emplace_back(shape.name, conv_params(shape.spec));
    }
    const auto add = [&cases](const char* name, std::uint32_t cin, std::uint32_t cout, std::uint32_t groups, std::uint32_t ih, std::uint32_t iw,
                         std::uint32_t oh, std::uint32_t ow, std::uint32_t kh, std::uint32_t kw, std::uint32_t pad, std::uint32_t stride,
                         std::uint32_t dilation) {
        Conv2DParams p { cin, cout, ih, iw, oh, ow, kh, kw, pad, pad, stride, stride, dilation, dilation, groups };
        cases.emplace_back(name, p);
    };
    add("1x1 input, 1x1 kernel", 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1);
    add("1x1 input, 3x3 kernel, padding 1", 3, 3, 3, 1, 1, 1, 1, 3, 3, 1, 1, 1);
    add("1x1 input, depthwise multiplier 4", 2, 8, 2, 1, 1, 1, 1, 3, 3, 1, 1, 1);
    add("kernel larger than the padded input", 2, 2, 1, 2, 2, 1, 1, 5, 5, 1, 1, 1);
    add("padding larger than the kernel reach", 2, 4, 2, 3, 3, 7, 7, 3, 3, 4, 1, 1);
    add("every tap outside the input", 2, 2, 2, 2, 2, 2, 2, 3, 3, 70000, 1, 1);
    add("stride far beyond the input", 3, 3, 1, 4, 4, 2, 3, 3, 3, 1, 100000, 1);
    add("dilation far beyond the input", 2, 2, 2, 4, 4, 2, 2, 3, 3, 1, 1, 50000);
    // Values beyond 2^31, where the reference still has a defined result: no tap is inside the input.
    add("padding of three billion", 2, 2, 2, 2, 2, 2, 2, 3, 3, 3000000000U, 1, 1);
    add("stride of three billion", 2, 2, 1, 3, 3, 2, 2, 3, 3, 1, 3000000000U, 1);
    add("dilation of three billion", 2, 4, 2, 3, 3, 3, 3, 3, 3, 1, 1, 3000000000U);
    add("pointwise, more output positions than the input has", 4, 4, 1, 3, 3, 4, 5, 1, 1, 0, 1, 1);
    add("pointwise with stride 3, last position outside", 4, 2, 2, 4, 4, 3, 3, 1, 1, 0, 3, 1);
    add("pointwise with stride beyond the input", 2, 2, 1, 2, 2, 2, 2, 1, 1, 0, 100000, 1);
    add("1x1 kernel with padding", 3, 3, 3, 3, 3, 5, 5, 1, 1, 1, 1, 1);
    add("no output rows", 2, 2, 1, 3, 3, 0, 3, 3, 3, 1, 1, 1);
    add("no output columns", 2, 2, 2, 3, 3, 3, 0, 1, 1, 0, 1, 1);
    add("no input rows", 2, 2, 2, 0, 3, 2, 2, 3, 3, 1, 1, 1);
    add("no input channels", 0, 3, 1, 3, 3, 3, 3, 3, 3, 1, 1, 1);
    add("no output channels", 3, 0, 3, 3, 3, 3, 3, 3, 3, 1, 1, 1);
    add("pointwise, 4 channels", 4, 3, 1, 3, 2, 3, 2, 1, 1, 0, 1, 1);
    add("pointwise, 5 channels", 5, 3, 1, 3, 2, 3, 2, 1, 1, 0, 1, 1);
    add("pointwise, 7 channels per group", 14, 4, 2, 2, 3, 2, 3, 1, 1, 0, 1, 1);
    add("pointwise, 8 channels", 8, 16, 1, 4, 4, 4, 4, 1, 1, 0, 1, 1);
    add("pointwise, 13 channels, stride 2", 13, 2, 1, 5, 5, 3, 3, 1, 1, 0, 2, 1);
    add("wide kernel row", 1, 2, 1, 3, 12, 3, 4, 1, 9, 0, 1, 1);
    add("tall kernel column", 2, 2, 2, 12, 3, 4, 3, 9, 1, 0, 1, 1);
    for (const auto& [name, base] : cases) {
        for (const auto type : kTypes) {
            for (const auto activation : { ActivationKind::None, ActivationKind::ReLU6, ActivationKind::HardSwish }) {
                auto p = base;
                p.activation = activation;
                compare_conv_forward(rng, p, { type, type, type, type }, name);
            }
            for (const bool accumulate : { false, true }) {
                for (const bool parameter_gradients : { false, true }) {
                    compare_conv_backward(rng, base, type, type, accumulate, parameter_gradients, name);
                }
            }
        }
    }
}

// The kernels decode fp16 elements themselves instead of calling float16_bits_to_float32() for
// each one. Every one of the 65536 bit patterns (zeros, subnormal and normal numbers, infinities,
// NaNs), as an input element and as a weight, gives the bytes of the reference.
void test_fp16_decoding_equals_reference_for_every_bit_pattern()
{
    const std::size_t count = 65536;
    std::vector<std::byte> patterns(count * 2U);
    for (std::size_t i = 0; i < count; ++i) {
        const auto bits = static_cast<std::uint16_t>(i);
        std::memcpy(patterns.data() + 2U * i, &bits, sizeof(bits));
    }
    const std::vector<std::byte> ones = encode(std::vector<float>(count, 1.0F), NumericDataType::Float16, 1.0F);
    const std::vector<std::byte> zeros = encode(std::vector<float>(count, 0.0F), NumericDataType::Float16, 1.0F);
    const auto half = [](const std::vector<std::byte>& bytes, std::size_t elements) {
        return ConstTypedTensorView { edgeist::ConstByteSpan(bytes.data(), elements * 2U), NumericDataType::Float16, elements, 1.0F };
    };
    for (const auto output_type : { NumericDataType::Float16, NumericDataType::Float32 }) { // fp16: the fp16 loops; fp32: the mixed-type loop
        std::vector<std::byte> expected(edgeist::typed_tensor_bytes(count, output_type));
        std::vector<std::byte> actual(expected.size());
        const std::string type = type_name(output_type);

        // Pointwise: one channel of 256 x 256 input elements times the weight 1.
        const Conv2DParams pointwise { 1, 1, 256, 256, 256, 256, 1, 1, 0, 0, 1, 1, 1, 1, 1 };
        EXPECT_OK(reference::conv2d_forward(half(patterns, count), half(ones, 1), half(zeros, 1), mutable_view(expected, output_type, 1.0F), pointwise));
        EXPECT_OK(Conv2DLayer::forward(half(patterns, count), half(ones, 1), half(zeros, 1), mutable_view(actual, output_type, 1.0F), pointwise));
        expect_same_bytes(actual, expected, "every fp16 input element, pointwise, " + type + " output");

        // Depthwise: 65536 channels of one element 1 each, every pattern as a weight; then every pattern as an input.
        const Conv2DParams depthwise { 65536, 65536, 1, 1, 1, 1, 3, 3, 1, 1, 1, 1, 1, 1, 65536 };
        std::vector<std::byte> kernels(count * 9U * 2U, std::byte { 0 });
        for (std::size_t i = 0; i < count; ++i) {
            std::memcpy(kernels.data() + (i * 9U + 4U) * 2U, patterns.data() + 2U * i, 2U); // the centre of the 3x3 kernel
        }
        EXPECT_OK(reference::conv2d_forward(half(ones, count), half(kernels, count * 9U), half(zeros, count), mutable_view(expected, output_type, 1.0F),
            depthwise));
        EXPECT_OK(Conv2DLayer::forward(half(ones, count), half(kernels, count * 9U), half(zeros, count), mutable_view(actual, output_type, 1.0F), depthwise));
        expect_same_bytes(actual, expected, "every fp16 weight, depthwise, " + type + " output");
        const std::vector<std::byte> one_kernels = encode(std::vector<float>(count * 9U, 1.0F), NumericDataType::Float16, 1.0F);
        EXPECT_OK(reference::conv2d_forward(half(patterns, count), half(one_kernels, count * 9U), half(zeros, count),
            mutable_view(expected, output_type, 1.0F), depthwise));
        EXPECT_OK(Conv2DLayer::forward(half(patterns, count), half(one_kernels, count * 9U), half(zeros, count), mutable_view(actual, output_type, 1.0F),
            depthwise));
        expect_same_bytes(actual, expected, "every fp16 input element, depthwise, " + type + " output");

        // Linear: the input 1 times every pattern as a weight.
        EXPECT_OK(reference::linear_forward(half(ones, 1), half(patterns, count), half(zeros, count), mutable_view(expected, output_type, 1.0F), 1, 65536,
            ActivationKind::None));
        EXPECT_OK(LinearLayer::forward(half(ones, 1), half(patterns, count), half(zeros, count), mutable_view(actual, output_type, 1.0F), 1, 65536));
        expect_same_bytes(actual, expected, "every fp16 weight, linear, " + type + " output");
    }

    // The backward pass reads inputs and weights through the same codec.
    const Conv2DParams depthwise { 65536, 65536, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 65536 };
    const Conv2DParams channels { 65536, 65536, 1, 1, 1, 1, 3, 3, 1, 1, 1, 1, 1, 1, 65536 };
    const std::vector<float> grad_output(count, 1.0F);
    std::vector<std::byte> kernels(count * 9U * 2U, std::byte { 0 });
    for (std::size_t i = 0; i < count; ++i) {
        std::memcpy(kernels.data() + (i * 9U + 4U) * 2U, patterns.data() + 2U * i, 2U);
    }
    for (const auto* p : { &depthwise, &channels }) { // the pointwise and the depthwise loop
        const auto& weights = p == &depthwise ? patterns : kernels;
        const std::size_t weight_count = p == &depthwise ? count : count * 9U;
        std::vector<float> expected_input(count, 0.0F);
        std::vector<float> expected_weights(weight_count, 0.0F);
        std::vector<float> expected_bias(count, 0.0F);
        auto actual_input = expected_input;
        auto actual_weights = expected_weights;
        auto actual_bias = expected_bias;
        EXPECT_OK(reference::conv2d_backward(half(patterns, count), ConstSpan<float>(grad_output), half(weights, weight_count),
            Span<float>(expected_input), Span<float>(expected_weights), Span<float>(expected_bias), *p, false, true));
        EXPECT_OK(Conv2DLayer::backward(half(patterns, count), ConstSpan<float>(grad_output), half(weights, weight_count), Span<float>(actual_input),
            Span<float>(actual_weights), Span<float>(actual_bias), *p, false, true));
        expect_same_floats(actual_input, expected_input, "every fp16 weight, backward");
        expect_same_floats(actual_weights, expected_weights, "every fp16 input element, backward");
    }
}

// What an int8 layer stores is quantize_int8() of its float result: rounded to the nearest
// integer, a half away from zero, clamped to the int8 range, and 0 for a value that is not
// finite. With int8 input, weights and output, zero weights and a float32 bias, the output of a
// layer is the rounded bias: every value around the rounding and clamping boundaries, 20000
// arbitrary float bit patterns (also infinities, NaNs and subnormal numbers) and as many values
// within the int8 range, for each of several output scales.
void test_int8_output_rounding_equals_quantize_int8()
{
    Rng rng(77);
    const std::array<float, 8> scales { 1.0F / 64.0F, 1.0F / 63.0F, 0.013F, 0.25F, 1.0F, 3.0F, 1.0e-30F, 1.0e30F };
    for (const float scale : scales) {
        std::vector<float> probes { 0.0F, -0.0F, std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::max(), std::numeric_limits<float>::lowest(),
            std::numeric_limits<float>::min(), std::numeric_limits<float>::denorm_min(), -std::numeric_limits<float>::denorm_min() };
        for (int n = -131; n <= 131; ++n) {
            for (const float offset : { 0.0F, 0.25F, 0.5F, 0.75F }) {
                // The value whose quotient by the scale is n + offset or next to it, and its neighbours.
                const float value = (static_cast<float>(n) + offset) * scale;
                probes.push_back(value);
                probes.push_back(std::nextafter(value, std::numeric_limits<float>::infinity()));
                probes.push_back(std::nextafter(value, -std::numeric_limits<float>::infinity()));
            }
        }
        for (std::size_t i = 0; i < 20000; ++i) {
            const auto bits = static_cast<std::uint32_t>(rng.next() >> 32U);
            float value = 0.0F;
            std::memcpy(&value, &bits, sizeof(value));
            probes.push_back(value);
            probes.push_back(rng.value() * 40.0F * scale); // quotients between -160 and 160
        }
        const auto count = static_cast<std::uint32_t>(probes.size());
        const std::vector<std::byte> input(1, std::byte { 5 });
        const std::vector<std::byte> weights(count, std::byte { 0 });
        const std::vector<std::byte> bias = encode(probes, NumericDataType::Float32, 1.0F);
        std::vector<std::byte> expected(count);
        for (std::size_t i = 0; i < count; ++i) {
            expected[i] = static_cast<std::byte>(edgeist::quantize_int8(probes[i], scale));
        }
        const std::string what = "scale " + std::to_string(scale);

        std::vector<std::byte> linear_reference(count);
        std::vector<std::byte> linear(count);
        EXPECT_OK(reference::linear_forward(const_view(input, NumericDataType::Int8, 0.5F), const_view(weights, NumericDataType::Int8, 0.5F),
            const_view(bias, NumericDataType::Float32, 1.0F), mutable_view(linear_reference, NumericDataType::Int8, scale), 1, count,
            ActivationKind::None));
        EXPECT_OK(LinearLayer::forward(const_view(input, NumericDataType::Int8, 0.5F), const_view(weights, NumericDataType::Int8, 0.5F),
            const_view(bias, NumericDataType::Float32, 1.0F), mutable_view(linear, NumericDataType::Int8, scale), 1, count));
        expect_same_bytes(linear_reference, expected, "reference linear, " + what);
        expect_same_bytes(linear, expected, "linear, " + what);

        // One input element and `count` output channels: the pointwise path. With a 3x3 kernel and padding: the depthwise path.
        for (const std::uint32_t kernel : { 1U, 3U }) {
            const Conv2DParams p { 1, count, 1, 1, 1, 1, kernel, kernel, kernel / 2U, kernel / 2U, 1, 1, 1, 1, 1 };
            const std::vector<std::byte> kernels(static_cast<std::size_t>(count) * kernel * kernel, std::byte { 0 });
            std::vector<std::byte> conv_reference(count);
            std::vector<std::byte> conv(count);
            EXPECT_OK(reference::conv2d_forward(const_view(input, NumericDataType::Int8, 0.5F), const_view(kernels, NumericDataType::Int8, 0.5F),
                const_view(bias, NumericDataType::Float32, 1.0F), mutable_view(conv_reference, NumericDataType::Int8, scale), p));
            EXPECT_OK(Conv2DLayer::forward(const_view(input, NumericDataType::Int8, 0.5F), const_view(kernels, NumericDataType::Int8, 0.5F),
                const_view(bias, NumericDataType::Float32, 1.0F), mutable_view(conv, NumericDataType::Int8, scale), p));
            expect_same_bytes(conv_reference, expected, "reference conv, " + what);
            expect_same_bytes(conv, expected, "conv, kernel " + std::to_string(kernel) + ", " + what);
        }

        // The float path stores into an int8 tensor through the same rounding (fp32 input and weights, int8 output).
        const std::vector<std::byte> float_input = encode({ 0.0F }, NumericDataType::Float32, 1.0F);
        const std::vector<std::byte> float_weights = encode(std::vector<float>(count, 0.0F), NumericDataType::Float32, 1.0F);
        std::vector<std::byte> mixed(count);
        EXPECT_OK(LinearLayer::forward(const_view(float_input, NumericDataType::Float32, 1.0F), const_view(float_weights, NumericDataType::Float32, 1.0F),
            const_view(bias, NumericDataType::Float32, 1.0F), mutable_view(mixed, NumericDataType::Int8, scale), 1, count));
        expect_same_bytes(mixed, expected, "float sums stored as int8, " + what);
    }
}

// Invalid arguments are turned down as before, in the same order.
void test_conv_errors_equal_reference()
{
    Rng rng(5);
    const Conv2DParams good { 4, 4, 5, 5, 5, 5, 3, 3, 1, 1, 1, 1, 1, 1, 4 };
    const auto forward_status = [&](const Conv2DParams& p, std::size_t input_drop, std::size_t weight_drop, std::size_t bias_drop, std::size_t output_drop,
                                    float input_scale, NumericDataType type) {
        Tensor input(rng, type, input_elements(good));
        Tensor weights(rng, type, weight_elements(good));
        Tensor bias(rng, type, good.channels_out);
        Tensor output(rng, type, output_elements(good));
        auto x = input.view();
        auto w = weights.view();
        auto b = bias.view();
        auto out = output.mutable_view();
        x.bytes = x.bytes.subspan(0, x.bytes.size() - input_drop);
        w.bytes = w.bytes.subspan(0, w.bytes.size() - weight_drop);
        b.bytes = b.bytes.subspan(0, b.bytes.size() - bias_drop);
        out.bytes = out.bytes.subspan(0, out.bytes.size() - output_drop);
        x.scale = input_scale;
        auto expected = output;
        auto expected_out = expected.mutable_view();
        expected_out.bytes = expected_out.bytes.subspan(0, expected_out.bytes.size() - output_drop);
        const auto reference_status = reference::conv2d_forward(x, w, b, expected_out, p);
        const auto status = Conv2DLayer::forward(x, w, b, out, p);
        expect_same_status(status, reference_status, "forward error");
        expect_same_bytes(output.storage, expected.storage, "forward error output");
        return status;
    };
    auto p = good;
    EXPECT_OK(forward_status(p, 0, 0, 0, 0, 1.0F, NumericDataType::Float32));
    p.groups = 0;
    EXPECT_CODE(forward_status(p, 0, 0, 0, 0, 1.0F, NumericDataType::Float32), ErrorCode::ShapeMismatch);
    p = good;
    p.groups = 3;
    EXPECT_CODE(forward_status(p, 0, 0, 0, 0, 1.0F, NumericDataType::Float32), ErrorCode::ShapeMismatch);
    for (auto member : { &Conv2DParams::kernel_h, &Conv2DParams::kernel_w, &Conv2DParams::stride_h, &Conv2DParams::stride_w,
             &Conv2DParams::dilation_h, &Conv2DParams::dilation_w }) {
        p = good;
        p.*member = 0;
        EXPECT_CODE(forward_status(p, 0, 0, 0, 0, 1.0F, NumericDataType::Float32), ErrorCode::ShapeMismatch);
    }
    for (const auto type : kTypes) {
        EXPECT_CODE(forward_status(good, 1, 0, 0, 0, 1.0F, type), ErrorCode::BufferTooSmall);
        EXPECT_CODE(forward_status(good, 0, 1, 0, 0, 1.0F, type), ErrorCode::BufferTooSmall);
        EXPECT_CODE(forward_status(good, 0, 0, 1, 0, 1.0F, type), ErrorCode::BufferTooSmall);
        EXPECT_CODE(forward_status(good, 0, 0, 0, 1, 1.0F, type), ErrorCode::BufferTooSmall);
    }
    EXPECT_CODE(forward_status(good, 0, 0, 0, 0, 0.0F, NumericDataType::Int8), ErrorCode::NumericError);
    EXPECT_CODE(forward_status(good, 0, 0, 0, 0, std::numeric_limits<float>::infinity(), NumericDataType::Int8), ErrorCode::NumericError);
    p = good;
    p.activation = static_cast<ActivationKind>(9);
    EXPECT_CODE(forward_status(p, 0, 0, 0, 0, 1.0F, NumericDataType::Float32), ErrorCode::InvalidArgument);

    const auto backward_status = [&](const Conv2DParams& q, std::size_t output_drop, std::size_t input_drop, std::size_t weight_drop,
                                     std::size_t bias_drop, bool parameter_gradients) {
        const Tensor input(rng, NumericDataType::Float32, input_elements(good));
        const Tensor weights(rng, NumericDataType::Float32, weight_elements(good));
        const auto grad_output = random_floats(rng, output_elements(good) - output_drop);
        auto grad_input = random_floats(rng, input_elements(good) - input_drop);
        auto grad_weights = random_floats(rng, weight_elements(good) - weight_drop);
        auto grad_bias = random_floats(rng, good.channels_out - bias_drop);
        auto expected_input = grad_input;
        auto expected_weights = grad_weights;
        auto expected_bias = grad_bias;
        const auto reference_status = reference::conv2d_backward(input.view(), ConstSpan<float>(grad_output), weights.view(),
            Span<float>(expected_input), Span<float>(expected_weights), Span<float>(expected_bias), q, false, parameter_gradients);
        const auto status = Conv2DLayer::backward(input.view(), ConstSpan<float>(grad_output), weights.view(), Span<float>(grad_input),
            Span<float>(grad_weights), Span<float>(grad_bias), q, false, parameter_gradients);
        expect_same_status(status, reference_status, "backward error");
        expect_same_floats(grad_input, expected_input, "backward error grad_input");
        expect_same_floats(grad_weights, expected_weights, "backward error grad_weights");
        expect_same_floats(grad_bias, expected_bias, "backward error grad_bias");
        return status;
    };
    EXPECT_OK(backward_status(good, 0, 0, 0, 0, true));
    p = good;
    p.groups = 0;
    EXPECT_CODE(backward_status(p, 0, 0, 0, 0, true), ErrorCode::ShapeMismatch);
    EXPECT_CODE(backward_status(good, 1, 0, 0, 0, true), ErrorCode::BufferTooSmall);
    EXPECT_CODE(backward_status(good, 0, 1, 0, 0, true), ErrorCode::BufferTooSmall);
    EXPECT_CODE(backward_status(good, 0, 0, 1, 0, true), ErrorCode::BufferTooSmall);
    EXPECT_CODE(backward_status(good, 0, 0, 0, 1, true), ErrorCode::BufferTooSmall);
    // Spans that are not needed may be too small.
    EXPECT_OK(backward_status(good, 0, 0, 1, 1, false));
}

// --- Linear against the implementation before the shared kernels ---------------------------------

void compare_linear_forward(Rng& rng, std::uint32_t inputs, std::uint32_t outputs, const TypeSet& types, ActivationKind activation,
    const std::string& tag)
{
    const Tensor input(rng, types.input, inputs);
    const Tensor weights(rng, types.weights, static_cast<std::size_t>(inputs) * outputs);
    const Tensor bias(rng, types.bias, outputs);
    Tensor expected(rng, types.output, outputs);
    Tensor actual = expected;
    const std::string what = tag + " " + type_name(types.input) + "/" + type_name(types.weights) + "/" + type_name(types.bias) + "/"
        + type_name(types.output) + " " + std::to_string(inputs) + " -> " + std::to_string(outputs) + " activation "
        + std::to_string(static_cast<int>(activation));
    const auto reference_status = reference::linear_forward(input.view(), weights.view(), bias.view(), expected.mutable_view(), inputs, outputs, activation);
    const auto status = LinearLayer::forward(input.view(), weights.view(), bias.view(), actual.mutable_view(), inputs, outputs, activation);
    expect_same_status(status, reference_status, what);
    expect_same_bytes(actual.storage, expected.storage, what);
}

void compare_linear_backward(Rng& rng, std::uint32_t inputs, std::uint32_t outputs, NumericDataType input_type, NumericDataType weight_type,
    bool accumulate, const std::string& tag)
{
    const Tensor input(rng, input_type, inputs);
    const Tensor weights(rng, weight_type, static_cast<std::size_t>(inputs) * outputs);
    const auto grad_output = random_floats(rng, outputs);
    auto expected_input = random_floats(rng, inputs);
    auto expected_weights = random_floats(rng, static_cast<std::size_t>(inputs) * outputs);
    auto expected_bias = random_floats(rng, outputs);
    auto actual_input = expected_input;
    auto actual_weights = expected_weights;
    auto actual_bias = expected_bias;
    const std::string what = tag + " " + type_name(input_type) + "/" + type_name(weight_type) + (accumulate ? " accumulate " : " overwrite ")
        + std::to_string(inputs) + " -> " + std::to_string(outputs);
    const auto reference_status = reference::linear_backward(input.view(), ConstSpan<float>(grad_output), weights.view(),
        Span<float>(expected_input), Span<float>(expected_weights), Span<float>(expected_bias), inputs, outputs, accumulate);
    const auto status = LinearLayer::backward(input.view(), ConstSpan<float>(grad_output), weights.view(), Span<float>(actual_input),
        Span<float>(actual_weights), Span<float>(actual_bias), inputs, outputs, accumulate);
    expect_same_status(status, reference_status, what);
    expect_same_floats(actual_input, expected_input, what + " grad_input");
    expect_same_floats(actual_weights, expected_weights, what + " grad_weights");
    expect_same_floats(actual_bias, expected_bias, what + " grad_bias");
}

void test_linear_equals_reference_on_random_shapes()
{
    Rng rng(31337);
    for (std::size_t i = 0; i < 600; ++i) {
        // Also no inputs or outputs at all, one of each, and more than any internal block size.
        const auto inputs = rng.chance(4) ? 0U : (rng.chance(15) ? rng.range(60, 150) : rng.range(1, 40));
        const auto outputs = rng.chance(4) ? 0U : (rng.chance(15) ? rng.range(60, 150) : rng.range(1, 40));
        const auto types = random_types(rng);
        compare_linear_forward(rng, inputs, outputs, types, rng.chance(50) ? ActivationKind::None : rng.pick(kActivations), "linear forward " + std::to_string(i));
        compare_linear_backward(rng, inputs, outputs, types.input, types.weights, rng.chance(50), "linear backward " + std::to_string(i));
        if (g_failures > 20) {
            return;
        }
    }
    for (const auto type : kTypes) {
        for (const auto activation : kActivations) {
            compare_linear_forward(rng, 33, 65, { type, type, type, type }, activation, "linear forward, every activation");
        }
    }
}

void test_linear_errors_equal_reference()
{
    Rng rng(6);
    const std::uint32_t inputs = 5;
    const std::uint32_t outputs = 3;
    for (const auto type : kTypes) {
        for (std::size_t dropped = 0; dropped < 5; ++dropped) { // 0: nothing, 1..4: one view a byte short
            Tensor input(rng, type, inputs);
            Tensor weights(rng, type, inputs * outputs);
            Tensor bias(rng, type, outputs);
            Tensor output(rng, type, outputs);
            auto expected = output;
            auto x = input.view();
            auto w = weights.view();
            auto b = bias.view();
            auto out = output.mutable_view();
            auto expected_out = expected.mutable_view();
            x.bytes = x.bytes.subspan(0, x.bytes.size() - (dropped == 1U ? 1U : 0U));
            w.bytes = w.bytes.subspan(0, w.bytes.size() - (dropped == 2U ? 1U : 0U));
            b.bytes = b.bytes.subspan(0, b.bytes.size() - (dropped == 3U ? 1U : 0U));
            out.bytes = out.bytes.subspan(0, out.bytes.size() - (dropped == 4U ? 1U : 0U));
            expected_out.bytes = expected_out.bytes.subspan(0, out.bytes.size());
            const auto reference_status = reference::linear_forward(x, w, b, expected_out, inputs, outputs, ActivationKind::ReLU);
            const auto status = LinearLayer::forward(x, w, b, out, inputs, outputs, ActivationKind::ReLU);
            expect_same_status(status, reference_status, "linear forward error");
            expect_same_bytes(output.storage, expected.storage, "linear forward error output");
            EXPECT_TRUE(status.ok() == (dropped == 0U));
        }
        Tensor input(rng, type, inputs);
        Tensor weights(rng, type, inputs * outputs);
        Tensor bias(rng, type, outputs);
        Tensor output(rng, type, outputs);
        expect_same_status(LinearLayer::forward(input.view(), weights.view(), bias.view(), output.mutable_view(), inputs, outputs, static_cast<ActivationKind>(77)),
            reference::linear_forward(input.view(), weights.view(), bias.view(), output.mutable_view(), inputs, outputs, static_cast<ActivationKind>(77)),
            "linear unknown activation");
        auto zero_scale = weights.view();
        zero_scale.scale = 0.0F;
        expect_same_status(LinearLayer::forward(input.view(), zero_scale, bias.view(), output.mutable_view(), inputs, outputs),
            reference::linear_forward(input.view(), zero_scale, bias.view(), output.mutable_view(), inputs, outputs, ActivationKind::None),
            "linear weight scale");

        for (std::size_t dropped = 0; dropped < 5; ++dropped) {
            const auto grad_output = random_floats(rng, outputs - (dropped == 1U ? 1U : 0U));
            auto grad_input = random_floats(rng, inputs - (dropped == 2U ? 1U : 0U));
            auto grad_weights = random_floats(rng, inputs * outputs - (dropped == 3U ? 1U : 0U));
            auto grad_bias = random_floats(rng, outputs - (dropped == 4U ? 1U : 0U));
            auto expected_input = grad_input;
            auto expected_weights = grad_weights;
            auto expected_bias = grad_bias;
            const auto reference_status = reference::linear_backward(input.view(), ConstSpan<float>(grad_output), weights.view(),
                Span<float>(expected_input), Span<float>(expected_weights), Span<float>(expected_bias), inputs, outputs, false);
            const auto status = LinearLayer::backward(input.view(), ConstSpan<float>(grad_output), weights.view(), Span<float>(grad_input),
                Span<float>(grad_weights), Span<float>(grad_bias), inputs, outputs, false);
            expect_same_status(status, reference_status, "linear backward error");
            expect_same_floats(grad_input, expected_input, "linear backward error grad_input");
            expect_same_floats(grad_weights, expected_weights, "linear backward error grad_weights");
            expect_same_floats(grad_bias, expected_bias, "linear backward error grad_bias");
            EXPECT_TRUE(status.ok() == (dropped == 0U));
        }
    }
}

} // namespace

int main()
{
    RUN_TEST(test_conv_kernel_python_golden);
    RUN_TEST(test_conv_layers_inference_python_golden);
    RUN_TEST(test_mobile_blocks_inference_python_golden);
#if EDGEIST_ENABLE_TRAINING
    RUN_TEST(test_grouped_training_python_golden);
#endif
    RUN_TEST(test_conv_path_selection);
    RUN_TEST(test_conv_forward_equals_reference_on_random_shapes);
    RUN_TEST(test_conv_backward_equals_reference_on_random_shapes);
    RUN_TEST(test_conv_equals_reference_on_named_shapes);
    RUN_TEST(test_fp16_decoding_equals_reference_for_every_bit_pattern);
    RUN_TEST(test_int8_output_rounding_equals_quantize_int8);
    RUN_TEST(test_conv_errors_equal_reference);
    RUN_TEST(test_linear_equals_reference_on_random_shapes);
    RUN_TEST(test_linear_errors_equal_reference);
    return testsupport::finish("Edgeist grouped convolution");
}
