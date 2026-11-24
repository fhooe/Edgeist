// Activation module (activations.hpp), the standalone activation layers with the ids 12 to 16
// and the ReLU wrapper, checked against tools/golden_activations.py.
#include "test_support.hpp"

#include "edgeist/runtime/math.hpp"

#include <cstdint>
#include <limits>
#include <memory>

namespace {

using namespace testsupport;
using edgeist::ActivationKind;
using edgeist::ConstSpan;
using edgeist::ConstTypedTensorView;
using edgeist::DataEncodingId;
using edgeist::ErrorCode;
using edgeist::LayerId;
using edgeist::MutableTypedTensorView;
using edgeist::NumericDataType;
using edgeist::Span;
namespace act = edgeist::activations;

// The enum values go into the model format; a change here is a format change.
static_assert(static_cast<int>(ActivationKind::None) == 0 && static_cast<int>(ActivationKind::ReLU) == 1
    && static_cast<int>(ActivationKind::ReLU6) == 2 && static_cast<int>(ActivationKind::Sigmoid) == 3
    && static_cast<int>(ActivationKind::Tanh) == 4 && static_cast<int>(ActivationKind::HardSigmoid) == 5
    && static_cast<int>(ActivationKind::HardSwish) == 6);
static_assert(static_cast<int>(LayerId::ReLU) == 6 && static_cast<int>(LayerId::ReLU6) == 12 && static_cast<int>(LayerId::Sigmoid) == 13
    && static_cast<int>(LayerId::Tanh) == 14 && static_cast<int>(LayerId::HardSigmoid) == 15 && static_cast<int>(LayerId::HardSwish) == 16);

struct KindUnderTest {
    ActivationKind kind;
    const char* name; // layer kind in the golden model
    LayerId layer;
    LayerSpec (*spec)(std::uint32_t);
    float (*value)(float) noexcept;
    float (*derivative)(float) noexcept;
    edgeist::Status (*span_value)(ConstSpan<float>, Span<float>) noexcept;
    edgeist::Status (*span_derivative)(ConstSpan<float>, ConstSpan<float>, Span<float>) noexcept;
};

const std::array<KindUnderTest, 6> kKinds { {
    { ActivationKind::ReLU, "relu", LayerId::ReLU, relu, act::relu, act::relu_derivative, act::relu, act::relu_derivative },
    { ActivationKind::ReLU6, "relu6", LayerId::ReLU6, relu6, act::relu6, act::relu6_derivative, act::relu6, act::relu6_derivative },
    { ActivationKind::Sigmoid, "sigmoid", LayerId::Sigmoid, sigmoid, act::sigmoid, act::sigmoid_derivative, act::sigmoid, act::sigmoid_derivative },
    { ActivationKind::Tanh, "tanh", LayerId::Tanh, tanh_layer, act::tanh, act::tanh_derivative, act::tanh, act::tanh_derivative },
    { ActivationKind::HardSigmoid, "hard_sigmoid", LayerId::HardSigmoid, hard_sigmoid, act::hard_sigmoid, act::hard_sigmoid_derivative,
        act::hard_sigmoid, act::hard_sigmoid_derivative },
    { ActivationKind::HardSwish, "hard_swish", LayerId::HardSwish, hard_swish, act::hard_swish, act::hard_swish_derivative, act::hard_swish,
        act::hard_swish_derivative },
} };

const std::array<NumericDataType, 3> kTypes { NumericDataType::Float32, NumericDataType::Float16, NumericDataType::Int8 };
const std::array<DataEncodingId, 3> kEncodings { DataEncodingId::Float32, DataEncodingId::Float16, DataEncodingId::Int8 };

// Networks of the golden model (ACT_MLP, ACT_HARD, ACT_OUTPUT in tools/golden_activations.py).
const std::vector<LayerSpec> kMlp { linear(4, 6), sigmoid(6), linear(6, 5), tanh_layer(5), linear(5, 4), relu6(4), linear(4, 3) };
const std::vector<LayerSpec> kHard { linear(4, 6), hard_sigmoid(6), linear(6, 5), hard_swish(5), linear(5, 3), softmax(3) };
const std::vector<LayerSpec> kOutput { linear(4, 5), tanh_layer(5), linear(5, 3), sigmoid(3) };

// --- Small helpers -----------------------------------------------------------------------

auto to_floats(const std::vector<double>& values) -> std::vector<float>
{
    std::vector<float> out(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) {
        out[i] = static_cast<float>(values[i]);
    }
    return out;
}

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

// 100 values between -8.5 and 8.33: more than three chunks of the typed kernels, all regions of every function.
auto sweep_values() -> std::vector<float>
{
    std::vector<float> out(100);
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = (static_cast<float>(i) - 50.0F) * 0.17F;
    }
    return out;
}

// Non-zero gradients of both signs.
auto sweep_gradients(std::size_t count) -> std::vector<float>
{
    std::vector<float> out(count);
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = (i % 2U == 0U ? 1.0F : -1.0F) * (static_cast<float>(i % 7U) + 1.0F) * 0.3F;
    }
    return out;
}

auto inference_config(DataEncodingId encoding) -> edgeist::TrainingConfig
{
    TrainSetup setup;
    setup.encoding = encoding;
    auto config = make_training_config(setup);
    config.mode = edgeist::RuntimeMode::InferenceOnly;
    return config;
}

auto type_name(DataEncodingId encoding) -> std::string
{
    return std::string(edgeist::numeric_data_type_name(edgeist::data_encoding_to_numeric_type(encoding)));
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

// Splits that put an activation layer at the start of a partition, at the end of one, and alone
// in one (the networks here alternate Linear and activation layers). Splits that do not fit
// into `layer_count` layers are left out.
auto boundary_splits(std::size_t layer_count) -> std::vector<std::vector<std::uint32_t>>
{
    std::vector<std::uint32_t> every_layer(layer_count);
    for (std::size_t i = 0; i < layer_count; ++i) {
        every_layer[i] = static_cast<std::uint32_t>(i);
    }
    std::vector<std::vector<std::uint32_t>> splits;
    for (const auto& starts : std::vector<std::vector<std::uint32_t>> { { 0, 1 }, { 0, 2 }, { 0, 1, 2 }, { 0, 2, 4 }, { 0, 3 }, every_layer }) {
        if (starts.back() < layer_count) {
            splits.push_back(starts);
        }
    }
    return splits;
}

// --- Kinds and layer ids -------------------------------------------------------------------

void test_kinds_and_layer_ids()
{
    for (const auto& k : kKinds) {
        ActivationKind parsed = ActivationKind::None;
        EXPECT_TRUE(edgeist::known_activation_kind(static_cast<std::uint8_t>(k.kind), parsed));
        EXPECT_TRUE(parsed == k.kind);
        EXPECT_TRUE(edgeist::layer_activation_kind(k.layer) == k.kind);
        EXPECT_TRUE(edgeist::activation_derivative_needs_input(k.kind) == (k.kind == ActivationKind::HardSwish));
    }
    ActivationKind parsed = ActivationKind::Tanh;
    EXPECT_TRUE(edgeist::known_activation_kind(0, parsed));
    EXPECT_TRUE(parsed == ActivationKind::None);
    EXPECT_TRUE(!edgeist::known_activation_kind(7, parsed));
    EXPECT_TRUE(!edgeist::known_activation_kind(255, parsed));
    EXPECT_TRUE(parsed == ActivationKind::None); // untouched by a failed conversion
    EXPECT_TRUE(!edgeist::activation_derivative_needs_input(ActivationKind::None));

    EXPECT_TRUE(edgeist::activation_kind_name(ActivationKind::None) == "None");
    EXPECT_TRUE(edgeist::activation_kind_name(ActivationKind::ReLU) == "ReLU");
    EXPECT_TRUE(edgeist::activation_kind_name(ActivationKind::ReLU6) == "ReLU6");
    EXPECT_TRUE(edgeist::activation_kind_name(ActivationKind::Sigmoid) == "Sigmoid");
    EXPECT_TRUE(edgeist::activation_kind_name(ActivationKind::Tanh) == "Tanh");
    EXPECT_TRUE(edgeist::activation_kind_name(ActivationKind::HardSigmoid) == "HardSigmoid");
    EXPECT_TRUE(edgeist::activation_kind_name(ActivationKind::HardSwish) == "HardSwish");
    EXPECT_TRUE(edgeist::activation_kind_name(static_cast<ActivationKind>(7)) == "Unknown");

    EXPECT_TRUE(edgeist::layer_name(LayerId::ReLU) == "ReLU");
    EXPECT_TRUE(edgeist::layer_name(LayerId::ReLU6) == "ReLU6");
    EXPECT_TRUE(edgeist::layer_name(LayerId::Sigmoid) == "Sigmoid");
    EXPECT_TRUE(edgeist::layer_name(LayerId::Tanh) == "Tanh");
    EXPECT_TRUE(edgeist::layer_name(LayerId::HardSigmoid) == "HardSigmoid");
    EXPECT_TRUE(edgeist::layer_name(LayerId::HardSwish) == "HardSwish");
    for (const auto id : { LayerId::Linear, LayerId::Flatten, LayerId::Conv2d, LayerId::Dropout, LayerId::MaxPool2d, LayerId::Softmax,
             LayerId::AdaptiveAvgPool1d, LayerId::AdaptiveAvgPool2d, LayerId::BatchNorm1d, LayerId::BatchNorm2d }) {
        EXPECT_TRUE(edgeist::layer_activation_kind(id) == ActivationKind::None);
    }
}

// --- float32 kernels -------------------------------------------------------------------------

void test_kernel_values_and_derivatives_python_golden()
{
    const auto golden = run_python_case("act_kernels");
    const auto points = to_floats(require_key(golden, "points"));
    const auto grad_output = to_floats(require_key(golden, "grad_output"));
    const auto extreme = to_floats(require_key(golden, "extreme_points"));
    EXPECT_TRUE(points.size() >= 20U);
    EXPECT_EQ(grad_output.size(), points.size());

    for (const auto& k : kKinds) {
        const std::string name = k.name;

        // Values: by kind, by name, and one element at a time.
        std::vector<float> values(points.size(), -1.0F);
        EXPECT_OK(act::apply(k.kind, ConstSpan<float>(points), Span<float>(values)));
        expect_vector_near(values, require_key(golden, name + "_value"), 1.0e-6, name + " value");
        std::vector<float> named(points.size(), -1.0F);
        EXPECT_OK(k.span_value(ConstSpan<float>(points), Span<float>(named)));
        expect_same_bits(named, values, name + " named value kernel");
        for (std::size_t i = 0; i < points.size(); ++i) {
            EXPECT_EQ(bits_of(k.value(points[i])), bits_of(values[i]));
            EXPECT_EQ(bits_of(act::value(k.kind, points[i])), bits_of(values[i]));
        }

        // Derivatives: from the output, or from the input for HardSwish.
        const auto& reference = edgeist::activation_derivative_needs_input(k.kind) ? points : values;
        std::vector<float> slopes(points.size(), -1.0F);
        for (std::size_t i = 0; i < points.size(); ++i) {
            slopes[i] = act::derivative(k.kind, reference[i]);
            EXPECT_EQ(bits_of(k.derivative(reference[i])), bits_of(slopes[i]));
        }
        expect_vector_near(slopes, require_key(golden, name + "_derivative"), 1.0e-6, name + " derivative");

        std::vector<float> grad_input(points.size(), -1.0F);
        EXPECT_OK(act::apply_derivative(k.kind, ConstSpan<float>(reference), ConstSpan<float>(grad_output), Span<float>(grad_input)));
        expect_vector_near(grad_input, require_key(golden, name + "_grad_input"), 1.0e-6, name + " grad_input");
        std::vector<float> named_grad(points.size(), -1.0F);
        EXPECT_OK(k.span_derivative(ConstSpan<float>(reference), ConstSpan<float>(grad_output), Span<float>(named_grad)));
        expect_same_bits(named_grad, grad_input, name + " named gradient kernel");
        for (std::size_t i = 0; i < points.size(); ++i) {
            // grad_output * slope, and exactly +0 where the slope is zero.
            const float expected = slopes[i] == 0.0F ? 0.0F : grad_output[i] * slopes[i];
            EXPECT_EQ(bits_of(grad_input[i]), bits_of(expected));
        }

        // The layer keeps the *input* and gets the same gradients from it.
        const auto saved_input = encode(points, NumericDataType::Float32, 1.0F);
        std::vector<float> layer_grad(points.size(), -1.0F);
        EXPECT_OK(edgeist::layers::ActivationLayer::backward(k.kind, const_view(saved_input, NumericDataType::Float32, 1.0F),
            ConstSpan<float>(grad_output), Span<float>(layer_grad)));
        expect_same_bits(layer_grad, grad_input, name + " layer backward from the saved input");
        std::vector<float> from_input(points.size(), -1.0F);
        EXPECT_OK(act::apply_derivative_from_input(k.kind, const_view(saved_input, NumericDataType::Float32, 1.0F), ConstSpan<float>(grad_output),
            Span<float>(from_input)));
        expect_same_bits(from_input, grad_input, name + " derivative from the input");
        // A typed reference (the stored output, or the input for HardSwish) gives them as well.
        const auto typed_reference = encode(reference, NumericDataType::Float32, 1.0F);
        std::vector<float> from_reference(points.size(), -1.0F);
        EXPECT_OK(act::apply_derivative(k.kind, const_view(typed_reference, NumericDataType::Float32, 1.0F), ConstSpan<float>(grad_output),
            Span<float>(from_reference)));
        expect_same_bits(from_reference, grad_input, name + " derivative from a typed reference");

        // Large |x|: no overflow, no NaN.
        std::vector<float> extreme_values(extreme.size(), -1.0F);
        EXPECT_OK(act::apply(k.kind, ConstSpan<float>(extreme), Span<float>(extreme_values)));
        expect_vector_near(extreme_values, require_key(golden, name + "_extreme_value"), 1.0e-6, name + " extreme value");
        const auto& extreme_reference = edgeist::activation_derivative_needs_input(k.kind) ? extreme : extreme_values;
        std::vector<float> extreme_slopes(extreme.size(), -1.0F);
        for (std::size_t i = 0; i < extreme.size(); ++i) {
            extreme_slopes[i] = act::derivative(k.kind, extreme_reference[i]);
            EXPECT_TRUE(std::isfinite(extreme_values[i]) && std::isfinite(extreme_slopes[i]));
        }
        expect_vector_near(extreme_slopes, require_key(golden, name + "_extreme_derivative"), 1.0e-6, name + " extreme derivative");
    }
}

void test_derivatives_match_central_differences()
{
    // x = k/8 + 1/16 keeps a distance of 1/16 from the kinks 0, 6, -3 and 3; h = 1/64 stays on one side.
    const double h = 1.0 / 64.0;
    for (const auto& k : kKinds) {
        for (int step = -64; step < 64; ++step) {
            const float x = static_cast<float>(step) / 8.0F + 0.0625F;
            const double numeric = (static_cast<double>(k.value(x + static_cast<float>(h))) - static_cast<double>(k.value(x - static_cast<float>(h)))) / (2.0 * h);
            const float reference = edgeist::activation_derivative_needs_input(k.kind) ? x : k.value(x);
            const double analytic = static_cast<double>(act::derivative(k.kind, reference));
            if (!(std::fabs(numeric - analytic) <= 5.0e-4)) {
                fail("derivative matches the central difference", __FILE__, __LINE__,
                    std::string(k.name) + " at " + std::to_string(x) + ": " + std::to_string(analytic) + " vs " + std::to_string(numeric));
            }
        }
    }
}

void test_none_is_the_identity()
{
    const auto x = sweep_values();
    const auto g = sweep_gradients(x.size());
    std::vector<float> out(x.size(), -1.0F);
    EXPECT_OK(act::apply(ActivationKind::None, ConstSpan<float>(x), Span<float>(out)));
    expect_same_bits(out, x, "None value");
    EXPECT_OK(act::apply_derivative(ActivationKind::None, ConstSpan<float>(x), ConstSpan<float>(g), Span<float>(out)));
    expect_same_bits(out, g, "None gradient");
    EXPECT_OK(act::apply_derivative(ActivationKind::None, ConstSpan<float>(), ConstSpan<float>(), Span<float>()));
    EXPECT_NEAR(act::value(ActivationKind::None, -2.5F), -2.5, 0.0);
    EXPECT_NEAR(act::derivative(ActivationKind::None, -2.5F), 1.0, 0.0);

    for (const auto type : kTypes) {
        const float scale = 1.0F / 16.0F;
        const auto input = encode(x, type, scale);
        std::vector<std::byte> output(input.size());
        EXPECT_OK(act::apply(ActivationKind::None, const_view(input, type, scale), mutable_view(output, type, scale)));
        EXPECT_TRUE(output == input);
        std::fill(out.begin(), out.end(), -1.0F);
        EXPECT_OK(act::apply_derivative(ActivationKind::None, const_view(input, type, scale), ConstSpan<float>(g), Span<float>(out)));
        expect_same_bits(out, g, "None gradient with a typed reference");
        std::fill(out.begin(), out.end(), -1.0F);
        EXPECT_OK(act::apply_derivative_from_input(ActivationKind::None, const_view(input, type, scale), ConstSpan<float>(g), Span<float>(out)));
        expect_same_bits(out, g, "None gradient from a typed input");
    }
}

void test_kernels_work_in_place()
{
    const auto x = sweep_values();
    const auto g = sweep_gradients(x.size());
    for (const auto& k : kKinds) {
        const std::string name = k.name;
        std::vector<float> values(x.size(), -1.0F);
        EXPECT_OK(act::apply(k.kind, ConstSpan<float>(x), Span<float>(values)));
        auto in_place = x;
        EXPECT_OK(act::apply(k.kind, ConstSpan<float>(in_place.data(), in_place.size()), Span<float>(in_place)));
        expect_same_bits(in_place, values, name + " value in place");

        const auto& reference = edgeist::activation_derivative_needs_input(k.kind) ? x : values;
        std::vector<float> grads(x.size(), -1.0F);
        EXPECT_OK(act::apply_derivative(k.kind, ConstSpan<float>(reference), ConstSpan<float>(g), Span<float>(grads)));
        auto grad_in_place = g; // grad_input == grad_output
        EXPECT_OK(act::apply_derivative(k.kind, ConstSpan<float>(reference), ConstSpan<float>(grad_in_place.data(), grad_in_place.size()),
            Span<float>(grad_in_place)));
        expect_same_bits(grad_in_place, grads, name + " gradient written over grad_output");
        auto over_reference = reference; // grad_input == reference
        EXPECT_OK(act::apply_derivative(k.kind, ConstSpan<float>(over_reference.data(), over_reference.size()), ConstSpan<float>(g),
            Span<float>(over_reference)));
        expect_same_bits(over_reference, grads, name + " gradient written over the reference");

        for (const auto type : kTypes) {
            const float scale = 1.0F / 16.0F;
            const auto input = encode(x, type, scale);
            std::vector<std::byte> separate(input.size());
            EXPECT_OK(act::apply(k.kind, const_view(input, type, scale), mutable_view(separate, type, scale)));
            auto shared = input;
            EXPECT_OK(act::apply(k.kind, const_view(shared, type, scale), mutable_view(shared, type, scale)));
            EXPECT_TRUE(shared == separate);
            if (type == NumericDataType::Float32) {
                // The typed path is the float kernel applied chunk by chunk.
                expect_same_bits(decode(separate, type, scale), values, name + " typed fp32 equals the span kernel");
            }
        }
    }
}

void test_kernel_arguments_are_validated()
{
    const std::array<float, 4> x { -1.0F, 0.5F, 2.0F, 7.0F };
    const std::array<float, 4> g { 1.0F, 1.0F, 1.0F, 1.0F };
    std::array<float, 6> out {};
    const auto unknown = static_cast<ActivationKind>(7);

    for (const auto& k : kKinds) {
        EXPECT_CODE(k.span_value(ConstSpan<float>(x), Span<float>(out.data(), 3)), ErrorCode::BufferTooSmall);
        EXPECT_CODE(k.span_value(ConstSpan<float>(x), Span<float>()), ErrorCode::NullPointer);
        EXPECT_CODE(k.span_value(ConstSpan<float>(nullptr, 4), Span<float>(out)), ErrorCode::NullPointer);
        EXPECT_OK(k.span_value(ConstSpan<float>(), Span<float>())); // nothing to do
        EXPECT_CODE(k.span_derivative(ConstSpan<float>(x), ConstSpan<float>(g.data(), 3), Span<float>(out)), ErrorCode::BufferTooSmall);
        EXPECT_CODE(k.span_derivative(ConstSpan<float>(x), ConstSpan<float>(g), Span<float>(out.data(), 3)), ErrorCode::BufferTooSmall);
        EXPECT_CODE(k.span_derivative(ConstSpan<float>(x), ConstSpan<float>(), Span<float>(out)), ErrorCode::NullPointer);
        EXPECT_CODE(k.span_derivative(ConstSpan<float>(x), ConstSpan<float>(g), Span<float>()), ErrorCode::NullPointer);
        EXPECT_CODE(k.span_derivative(ConstSpan<float>(nullptr, 4), ConstSpan<float>(g), Span<float>(out)), ErrorCode::NullPointer);
        EXPECT_OK(k.span_derivative(ConstSpan<float>(), ConstSpan<float>(), Span<float>()));

        // Only as many elements as the input has are written.
        out.fill(-9.0F);
        EXPECT_OK(act::apply(k.kind, ConstSpan<float>(x), Span<float>(out)));
        EXPECT_NEAR(out[4], -9.0, 0.0);
        EXPECT_NEAR(out[5], -9.0, 0.0);
    }

    EXPECT_CODE(act::apply(unknown, ConstSpan<float>(x), Span<float>(out)), ErrorCode::InvalidArgument);
    EXPECT_CODE(act::apply_derivative(unknown, ConstSpan<float>(x), ConstSpan<float>(g), Span<float>(out)), ErrorCode::InvalidArgument);
    // The scalar dispatchers cannot report an error; an undefined kind behaves like None.
    EXPECT_NEAR(act::value(unknown, -2.5F), -2.5, 0.0);
    EXPECT_NEAR(act::derivative(unknown, -2.5F), 1.0, 0.0);

    const std::vector<float> values { -1.0F, 0.5F, 2.0F, 7.0F };
    for (const auto type : kTypes) {
        const float scale = 1.0F / 16.0F;
        const auto input = encode(values, type, scale);
        std::vector<std::byte> output(input.size());
        const auto in = const_view(input, type, scale);
        auto shorter = mutable_view(output, type, scale);
        shorter.elements = 3;
        EXPECT_CODE(act::apply(ActivationKind::Tanh, in, shorter), ErrorCode::ShapeMismatch);
        auto truncated = mutable_view(output, type, scale);
        truncated.bytes = truncated.bytes.subspan(0, truncated.bytes.size() - 1U);
        EXPECT_CODE(act::apply(ActivationKind::Tanh, in, truncated), ErrorCode::BufferTooSmall);
        EXPECT_CODE(act::apply(unknown, in, mutable_view(output, type, scale)), ErrorCode::InvalidArgument);
        EXPECT_CODE(act::apply_derivative(unknown, in, ConstSpan<float>(g), Span<float>(out)), ErrorCode::InvalidArgument);
        EXPECT_CODE(act::apply_derivative_from_input(unknown, in, ConstSpan<float>(g), Span<float>(out)), ErrorCode::InvalidArgument);
        EXPECT_CODE(act::apply_derivative(ActivationKind::Tanh, in, ConstSpan<float>(g.data(), 3), Span<float>(out)), ErrorCode::BufferTooSmall);
        EXPECT_CODE(act::apply_derivative_from_input(ActivationKind::Tanh, in, ConstSpan<float>(g), Span<float>(out.data(), 3)),
            ErrorCode::BufferTooSmall);
        EXPECT_CODE(act::apply_derivative_from_input(ActivationKind::Tanh, in, ConstSpan<float>(), Span<float>(out)), ErrorCode::NullPointer);
        EXPECT_CODE(edgeist::layers::ActivationLayer::forward(ActivationKind::Tanh, in, shorter), ErrorCode::ShapeMismatch);
        EXPECT_CODE(edgeist::layers::ActivationLayer::backward(ActivationKind::Tanh, in, ConstSpan<float>(g.data(), 3), Span<float>(out)),
            ErrorCode::BufferTooSmall);
    }
    // An int8 tensor needs a usable scale.
    const auto int8_input = encode(values, NumericDataType::Int8, 1.0F / 16.0F);
    std::vector<std::byte> int8_output(int8_input.size());
    EXPECT_CODE(act::apply(ActivationKind::ReLU6, const_view(int8_input, NumericDataType::Int8, 0.0F),
                    mutable_view(int8_output, NumericDataType::Int8, 0.0F)),
        ErrorCode::NumericError);
}

// --- Typed kernels -----------------------------------------------------------------------------

void test_typed_kernels_python_golden()
{
    const auto golden = run_python_case("act_typed_kernels");
    const auto points = to_floats(require_key(golden, "points"));
    const auto int8_scale = static_cast<float>(require_key(golden, "int8_scale").front());
    for (const auto& k : kKinds) {
        for (const auto type : { NumericDataType::Float16, NumericDataType::Int8 }) {
            const std::string key = std::string(k.name) + "_" + std::string(edgeist::numeric_data_type_name(type));
            const auto input = encode(points, type, int8_scale);
            expect_same_bits(decode(input, type, int8_scale), points, key + " points are representable");
            std::vector<std::byte> output(input.size());
            EXPECT_OK(act::apply(k.kind, const_view(input, type, int8_scale), mutable_view(output, type, int8_scale)));
            expect_vector_near(decode(output, type, int8_scale), require_key(golden, key), 1.0e-6, key);

            // The gradient kernels decode the typed reference and continue in float32.
            const auto g = sweep_gradients(points.size());
            const auto decoded_output = decode(output, type, int8_scale);
            std::vector<float> from_input(points.size(), -1.0F);
            EXPECT_OK(act::apply_derivative_from_input(k.kind, const_view(input, type, int8_scale), ConstSpan<float>(g), Span<float>(from_input)));
            std::vector<float> from_reference(points.size(), -1.0F);
            const auto& reference_bytes = edgeist::activation_derivative_needs_input(k.kind) ? input : output;
            EXPECT_OK(act::apply_derivative(k.kind, const_view(reference_bytes, type, int8_scale), ConstSpan<float>(g), Span<float>(from_reference)));
            for (std::size_t i = 0; i < points.size(); ++i) {
                // From the input: f'(x) with the output recomputed in float32, not re-encoded.
                const float recomputed = edgeist::activation_derivative_needs_input(k.kind) ? points[i] : k.value(points[i]);
                const float slope = k.derivative(recomputed);
                EXPECT_EQ(bits_of(from_input[i]), bits_of(slope == 0.0F ? 0.0F : g[i] * slope));
                // From the stored output: f' of the value that was actually stored.
                const float stored = edgeist::activation_derivative_needs_input(k.kind) ? points[i] : decoded_output[i];
                const float stored_slope = k.derivative(stored);
                EXPECT_EQ(bits_of(from_reference[i]), bits_of(stored_slope == 0.0F ? 0.0F : g[i] * stored_slope));
            }
        }
    }
}

void test_int8_integer_paths_equal_the_float_path()
{
    // ReLU and ReLU6 on int8 with one scale stay in the integer domain; the result has to be
    // quantize(f(dequantize(q))) for every q, whatever the scale is.
    std::vector<std::byte> input(256);
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<std::byte>(i);
    }
    const auto type = NumericDataType::Int8;
    for (const float scale : { 1.0F / 64.0F, 1.0F / 16.0F, 0.125F, 0.05F, 0.1F, 0.3F, 1.0F, 4.0F, 10.0F, 16.0F }) {
        for (const auto& k : kKinds) {
            if (k.kind != ActivationKind::ReLU && k.kind != ActivationKind::ReLU6) {
                continue;
            }
            std::vector<std::byte> same_scale(input.size());
            EXPECT_OK(act::apply(k.kind, const_view(input, type, scale), mutable_view(same_scale, type, scale)));
            // A different output scale takes the general path.
            const float other_scale = scale * 0.75F;
            std::vector<std::byte> other(input.size());
            EXPECT_OK(act::apply(k.kind, const_view(input, type, scale), mutable_view(other, type, other_scale)));
            for (std::size_t i = 0; i < input.size(); ++i) {
                const auto q = static_cast<std::int8_t>(input[i]);
                const float y = k.value(edgeist::dequantize_int8(q, scale));
                if (static_cast<std::int8_t>(same_scale[i]) != edgeist::quantize_int8(y, scale)
                    || static_cast<std::int8_t>(other[i]) != edgeist::quantize_int8(y, other_scale)) {
                    fail("int8 result equals the float path", __FILE__, __LINE__,
                        std::string(k.name) + " q=" + std::to_string(q) + " scale=" + std::to_string(scale));
                }
            }
        }
    }
}

// --- ReLU wrapper and BCE sigmoid: unchanged behaviour ---------------------------------------------

// ReLULayer as it was before it became a wrapper over the activation module.
auto previous_relu_forward(ConstTypedTensorView input, MutableTypedTensorView output) -> edgeist::Status
{
    if (output.elements != input.elements) {
        return edgeist::make_status(ErrorCode::ShapeMismatch, "relu input/output element counts must match");
    }
    EDGEIST_RETURN_IF_ERROR(edgeist::validate_typed_tensor(input, "relu input tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(edgeist::validate_typed_tensor(output, "relu output tensor invalid"));
    if (input.type == NumericDataType::Int8 && output.type == NumericDataType::Int8 && input.scale == output.scale) {
        const auto* in = reinterpret_cast<const std::int8_t*>(input.bytes.data());
        auto* out = reinterpret_cast<std::int8_t*>(output.bytes.data());
        for (std::size_t i = 0; i < input.elements; ++i) {
            out[i] = static_cast<std::int8_t>(std::max<int>(0, in[i]));
        }
        return edgeist::Status::success();
    }
    for (std::size_t i = 0; i < input.elements; ++i) {
        float value = 0.0F;
        EDGEIST_RETURN_IF_ERROR(edgeist::read_typed_value(input, i, value));
        EDGEIST_RETURN_IF_ERROR(edgeist::write_typed_value(output, i, value > 0.0F ? value : 0.0F));
    }
    return edgeist::Status::success();
}

auto previous_relu_backward(ConstTypedTensorView saved_input, ConstSpan<float> grad_output, Span<float> grad_input) -> edgeist::Status
{
    EDGEIST_RETURN_IF_ERROR(edgeist::validate_typed_tensor(saved_input, "relu backward saved input invalid"));
    EDGEIST_RETURN_IF_ERROR(edgeist::layers::require_span_size(grad_output.size(), saved_input.elements, "relu grad_output too small"));
    EDGEIST_RETURN_IF_ERROR(edgeist::layers::require_span_size(grad_input.size(), saved_input.elements, "relu grad_input too small"));
    for (std::size_t i = 0; i < saved_input.elements; ++i) {
        float value = 0.0F;
        EDGEIST_RETURN_IF_ERROR(edgeist::read_typed_value(saved_input, i, value));
        grad_input[i] = value > 0.0F ? grad_output[i] : 0.0F;
    }
    return edgeist::Status::success();
}

void test_relu_layer_keeps_its_behaviour()
{
    auto values = sweep_values();
    const float inf = std::numeric_limits<float>::infinity();
    for (const float special : { 0.0F, -0.0F, inf, -inf, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::denorm_min(),
             -std::numeric_limits<float>::denorm_min(), 1.0e30F, -1.0e30F, 70000.0F, 2.0F, 1.984375F }) {
        values.push_back(special);
    }
    auto grads = sweep_gradients(values.size());
    grads[3] = -0.0F;
    grads[70] = -0.0F;
    grads[71] = inf;
    grads[20] = -inf;

    struct Combination {
        NumericDataType in;
        float in_scale;
        NumericDataType out;
        float out_scale;
    };
    const std::array<Combination, 7> combinations { {
        { NumericDataType::Float32, 1.0F, NumericDataType::Float32, 1.0F },
        { NumericDataType::Float16, 1.0F, NumericDataType::Float16, 1.0F },
        { NumericDataType::Int8, 1.0F / 64.0F, NumericDataType::Int8, 1.0F / 64.0F },
        { NumericDataType::Int8, 1.0F / 16.0F, NumericDataType::Int8, 1.0F / 64.0F },
        { NumericDataType::Float32, 1.0F, NumericDataType::Int8, 0.1F },
        { NumericDataType::Int8, 0.1F, NumericDataType::Float16, 1.0F },
        { NumericDataType::Float16, 1.0F, NumericDataType::Float32, 1.0F },
    } };
    for (const auto& c : combinations) {
        const auto input = encode(values, c.in, c.in_scale);
        std::vector<std::byte> expected(edgeist::typed_tensor_bytes(values.size(), c.out));
        std::vector<std::byte> actual(expected.size());
        EXPECT_OK(previous_relu_forward(const_view(input, c.in, c.in_scale), mutable_view(expected, c.out, c.out_scale)));
        EXPECT_OK(edgeist::layers::ReLULayer::forward(const_view(input, c.in, c.in_scale), mutable_view(actual, c.out, c.out_scale)));
        EXPECT_TRUE(actual == expected);

        std::vector<float> expected_grad(values.size(), -1.0F);
        std::vector<float> actual_grad(values.size(), -1.0F);
        EXPECT_OK(previous_relu_backward(const_view(input, c.in, c.in_scale), ConstSpan<float>(grads), Span<float>(expected_grad)));
        EXPECT_OK(edgeist::layers::ReLULayer::backward(const_view(input, c.in, c.in_scale), ConstSpan<float>(grads), Span<float>(actual_grad)));
        expect_same_bits(actual_grad, expected_grad, "relu backward");
    }

    // Same status codes as before.
    const auto input = encode(values, NumericDataType::Float32, 1.0F);
    std::vector<std::byte> output(input.size());
    auto shorter = mutable_view(output, NumericDataType::Float32, 1.0F);
    shorter.elements -= 1U;
    std::vector<float> grad(values.size(), 0.0F);
    const auto in = const_view(input, NumericDataType::Float32, 1.0F);
    EXPECT_CODE(edgeist::layers::ReLULayer::forward(in, shorter), previous_relu_forward(in, shorter).code);
    EXPECT_CODE(edgeist::layers::ReLULayer::forward(in, shorter), ErrorCode::ShapeMismatch);
    EXPECT_CODE(edgeist::layers::ReLULayer::backward(in, ConstSpan<float>(grads.data(), 3), Span<float>(grad)), ErrorCode::BufferTooSmall);
    EXPECT_CODE(edgeist::layers::ReLULayer::backward(in, ConstSpan<float>(grads), Span<float>(grad.data(), 3)), ErrorCode::BufferTooSmall);
    auto truncated = in;
    truncated.bytes = truncated.bytes.subspan(0, truncated.bytes.size() - 1U);
    EXPECT_CODE(edgeist::layers::ReLULayer::forward(truncated, mutable_view(output, NumericDataType::Float32, 1.0F)), ErrorCode::BufferTooSmall);
    EXPECT_CODE(edgeist::layers::ReLULayer::backward(truncated, ConstSpan<float>(grads), Span<float>(grad)), ErrorCode::BufferTooSmall);
}

// The sigmoid the BCE loss had as a private helper before it moved to the activation module
// (with the runtime's exp, which both use now).
auto previous_bce_sigmoid(float z) -> float
{
    if (z >= 0.0F) {
        return 1.0F / (1.0F + edgeist::math::exp(-z));
    }
    const float e = edgeist::math::exp(z);
    return e / (1.0F + e);
}

void test_shared_sigmoid_is_the_previous_bce_sigmoid()
{
    // volatile: the values are computed at run time on both sides, not folded by the compiler.
    volatile float step = 1.0F / 64.0F;
    std::vector<float> logits;
    for (int i = -3200; i <= 3200; ++i) {
        logits.push_back(static_cast<float>(i) * step);
    }
    for (const float extreme : { -1000.0F, -745.0F, -104.0F, -88.8F, 88.8F, 104.0F, 745.0F, 1000.0F }) {
        logits.push_back(extreme * (step * 64.0F));
    }
    std::vector<float> expected(logits.size());
    std::vector<float> targets(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) {
        expected[i] = previous_bce_sigmoid(logits[i]);
        targets[i] = static_cast<float>(i % 2U);
        EXPECT_EQ(bits_of(act::sigmoid(logits[i])), bits_of(expected[i]));
        EXPECT_TRUE(expected[i] >= 0.0F && expected[i] <= 1.0F);
    }
    std::vector<float> span_result(logits.size(), -1.0F);
    EXPECT_OK(act::sigmoid(ConstSpan<float>(logits), Span<float>(span_result)));
    expect_same_bits(span_result, expected, "sigmoid span kernel");

    // And the loss gradient built on it: (sigmoid(z) - t) / n.
    std::vector<float> gradient(logits.size(), -1.0F);
    EXPECT_OK(edgeist::losses::gradient(edgeist::LossKind::SigmoidBinaryCrossEntropy, ConstSpan<float>(logits), ConstSpan<float>(targets),
        Span<float>(gradient)));
    const float scale = 1.0F / static_cast<float>(logits.size());
    for (std::size_t i = 0; i < logits.size(); ++i) {
        EXPECT_EQ(bits_of(gradient[i]), bits_of(scale * (expected[i] - targets[i])));
    }
}

// --- Standalone layers in a model ----------------------------------------------------------------

void test_activation_layers_are_validated_like_relu()
{
    for (const auto& k : kKinds) {
        auto built = build_model({ linear(4, 6), k.spec(6), linear(6, 3) });
        const auto model = [&built] { return edgeist::ConstByteSpan(built.model.data(), built.model.size()); };
        const auto trainable = edgeist::ConstByteSpan(built.trainable.data(), built.trainable.size());
        edgeist::ModelInfo info;
        EXPECT_OK(edgeist::validate_model(model(), trainable, &info));
        EXPECT_EQ(info.layers.size(), 3U);
        const auto layer = info.layers[1];
        EXPECT_TRUE(layer.id == k.layer);
        EXPECT_EQ(layer.header_bytes, sizeof(edgeist::UnaryHeaderV3)); // build_model() writes layout 3
        EXPECT_EQ(layer.input.width, 6U);
        EXPECT_EQ(layer.output.width, 6U);
        EXPECT_EQ(layer.input.channels * layer.input.height, 1U);
        EXPECT_TRUE(!layer.has_trainable_params());
        EXPECT_EQ(layer.training_parameter_elements(), 0U);

        // Input and output size must be equal, as for ReLU.
        edgeist::UnaryHeaderV3 header {};
        std::memcpy(&header, built.model.data() + layer.file_offset, sizeof(header));
        EXPECT_EQ(header.id, static_cast<std::uint8_t>(k.layer));
        header.dimensionOutputX = 5;
        std::memcpy(built.model.data() + layer.file_offset, &header, sizeof(header));
        const auto mismatch = edgeist::validate_model(model(), trainable);
        EXPECT_CODE(mismatch, ErrorCode::ShapeMismatch);
        EXPECT_TRUE(mismatch.message == "unary layer input/output dimensions must match");
        header.dimensionOutputX = 0;
        std::memcpy(built.model.data() + layer.file_offset, &header, sizeof(header));
        EXPECT_CODE(edgeist::validate_model(model(), trainable), ErrorCode::ShapeMismatch);

        // Ids outside the table stay unsupported.
        header.dimensionOutputX = 6;
        for (const std::uint8_t id : { std::uint8_t { 0 }, std::uint8_t { 200 } }) {
            header.id = id;
            std::memcpy(built.model.data() + layer.file_offset, &header, sizeof(header));
            EXPECT_CODE(edgeist::validate_model(model(), trainable), ErrorCode::UnsupportedLayer);
        }
        header.id = static_cast<std::uint8_t>(k.layer);
        std::memcpy(built.model.data() + layer.file_offset, &header, sizeof(header));
        EXPECT_OK(edgeist::validate_model(model(), trainable));
    }
}

void test_activation_layers_in_a_model_python_golden()
{
    // Linear -> activation -> Linear, for every function in every execution type.
    const auto golden = run_python_case("act_layer_inference");
    for (const auto& k : kKinds) {
        for (const auto encoding : kEncodings) {
            const std::string key = std::string(k.name) + "_" + type_name(encoding);
            const auto built = build_model({ linear(4, 6), k.spec(6), linear(6, 3) }, encoding);
            LocalPartition node(built, inference_config(encoding), edgeist::PartitionConfig {});
            std::vector<float> outputs;
            for (const double sample : require_key(golden, key + "_samples")) {
                const auto input = exact_inputs(built.input_elements, static_cast<std::size_t>(sample));
                std::array<float, 3> output {};
                EXPECT_OK(node.runtime.inference(ConstSpan<float>(input), Span<float>(output)));
                outputs.insert(outputs.end(), output.begin(), output.end());
            }
            EXPECT_EQ(outputs.size(), 9U);
            // fp16 and int8 results are exact: the golden model only uses samples without rounding ties.
            expect_vector_near(outputs, require_key(golden, key), 1.0e-6, key);
        }
    }
}

void test_single_activation_layer_models_python_golden()
{
    // A model that consists of nothing but the activation layer sees the kinks and both
    // saturated regions; the layer is the first and the last layer at the same time.
    const auto kernels = run_python_case("act_kernels");
    const auto typed = run_python_case("act_typed_kernels");
    const auto points = to_floats(require_key(kernels, "points"));
    const auto typed_points = to_floats(require_key(typed, "points"));
    const auto typed_scale = static_cast<float>(require_key(typed, "int8_scale").front());
    for (const auto& k : kKinds) {
        const std::string name = k.name;
        {
            const auto built = build_model({ k.spec(static_cast<std::uint32_t>(points.size())) });
            EXPECT_EQ(built.trainable.size(), 0U);
            LocalPartition node(built, inference_config(DataEncodingId::Float32), edgeist::PartitionConfig {});
            std::vector<float> output(points.size(), -1.0F);
            EXPECT_OK(node.runtime.inference(ConstSpan<float>(points), Span<float>(output)));
            expect_vector_near(output, require_key(kernels, name + "_value"), 1.0e-6, name + " single-layer model");
        }
        for (const auto encoding : { DataEncodingId::Float16, DataEncodingId::Int8 }) {
            const auto built = build_model({ k.spec(static_cast<std::uint32_t>(typed_points.size())) }, encoding);
            auto config = inference_config(encoding);
            config.quantization.activation_scale = typed_scale;
            LocalPartition node(built, config, edgeist::PartitionConfig {});
            std::vector<float> output(typed_points.size(), -1.0F);
            EXPECT_OK(node.runtime.inference(ConstSpan<float>(typed_points), Span<float>(output)));
            const std::string key = name + "_" + type_name(encoding);
            expect_vector_near(output, require_key(typed, key), 1.0e-6, key + " single-layer model");
        }
    }
}

void test_activation_trace_python_golden()
{
    const auto golden = run_python_case("act_trace");
    const std::array<std::pair<const char*, const std::vector<LayerSpec>*>, 2> networks { { { "mlp", &kMlp }, { "hard", &kHard } } };
    for (const auto& [name, spec] : networks) {
        const auto built = build_model(*spec);
        LocalPartition node(built, inference_config(DataEncodingId::Float32), edgeist::PartitionConfig {});
        const auto input = exact_inputs(built.input_elements, 0);
        std::vector<float> output(built.output_elements, 0.0F);
        std::vector<float> values(64, 0.0F);
        std::vector<std::uint32_t> offsets(spec->size() + 1U, 0U);
        edgeist::ActivationTraceBuffer trace { Span<float>(values), Span<std::uint32_t>(offsets), 0U, 0U };
        EXPECT_OK(node.runtime.inference_with_trace(ConstSpan<float>(input), Span<float>(output), trace));
        EXPECT_EQ(trace.layer_count, spec->size());
        for (std::size_t i = 0; i < spec->size(); ++i) {
            const std::vector<float> layer_output(values.begin() + static_cast<std::ptrdiff_t>(offsets[i]), values.begin() + static_cast<std::ptrdiff_t>(offsets[i + 1U]));
            expect_vector_near(layer_output, require_key(golden, std::string(name) + "_activation_" + std::to_string(i)), 1.0e-6,
                std::string(name) + " trace of layer " + std::to_string(i));
        }
        const std::vector<float> last(values.begin() + static_cast<std::ptrdiff_t>(offsets[spec->size() - 1U]), values.begin() + static_cast<std::ptrdiff_t>(offsets[spec->size()]));
        expect_same_bits(last, output, std::string(name) + " trace ends with the model output");
    }
}

void expect_same_memory_report(const edgeist::MemoryReport& a, const edgeist::MemoryReport& b)
{
    EXPECT_EQ(a.model_flash_bytes, b.model_flash_bytes);
    EXPECT_EQ(a.trainable_storage_bytes, b.trainable_storage_bytes);
    EXPECT_EQ(a.trainable_sram_bytes, b.trainable_sram_bytes);
    EXPECT_EQ(a.persistent_sram_bytes, b.persistent_sram_bytes);
    EXPECT_EQ(a.activation_scratch_bytes, b.activation_scratch_bytes);
    EXPECT_EQ(a.gradient_bytes, b.gradient_bytes);
    EXPECT_EQ(a.optimizer_state_bytes, b.optimizer_state_bytes);
    EXPECT_EQ(a.temporary_bytes, b.temporary_bytes);
    EXPECT_EQ(a.total_peak_sram_bytes, b.total_peak_sram_bytes);
}

void test_memory_plan_equals_the_relu_plan()
{
    // The activation layers keep no state of their own: a model needs exactly the memory of
    // the same model with ReLU layers, in the plan and in the arena.
    const std::vector<LayerSpec> mlp_relu { linear(4, 6), relu(6), linear(6, 5), relu(5), linear(5, 4), relu(4), linear(4, 3) };
    const std::vector<LayerSpec> hard_relu { linear(4, 6), relu(6), linear(6, 5), relu(5), linear(5, 3), softmax(3) };
    const std::array<std::pair<const std::vector<LayerSpec>*, const std::vector<LayerSpec>*>, 2> pairs { { { &kMlp, &mlp_relu }, { &kHard, &hard_relu } } };
    std::vector<edgeist::TrainingConfig> configs { inference_config(DataEncodingId::Float32) };
#if EDGEIST_ENABLE_TRAINING
    TrainSetup training;
    training.optimizer = edgeist::OptimizerKind::Adam;
    training.loss = edgeist::LossKind::MeanSquaredError; // valid for both model outputs
    training.batch = 2;
    configs.push_back(make_training_config(training));
#endif
    for (const auto& [spec, relu_spec] : pairs) {
        const auto built = build_model(*spec);
        const auto relu_built = build_model(*relu_spec);
        edgeist::ModelInfo info;
        edgeist::ModelInfo relu_info;
        EXPECT_OK(edgeist::validate_model(edgeist::ConstByteSpan(built.model.data(), built.model.size()),
            edgeist::ConstByteSpan(built.trainable.data(), built.trainable.size()), &info));
        EXPECT_OK(edgeist::validate_model(edgeist::ConstByteSpan(relu_built.model.data(), relu_built.model.size()),
            edgeist::ConstByteSpan(relu_built.trainable.data(), relu_built.trainable.size()), &relu_info));
        for (const auto& config : configs) {
            edgeist::MemoryReport report;
            edgeist::MemoryReport relu_report;
            EXPECT_OK(edgeist::MemoryPlanner::estimate(info, config, report));
            EXPECT_OK(edgeist::MemoryPlanner::estimate(relu_info, config, relu_report));
            expect_same_memory_report(report, relu_report);
            EXPECT_TRUE(report.total_peak_sram_bytes > 0U);

            LocalPartition node(built, config, edgeist::PartitionConfig {});
            LocalPartition relu_node(relu_built, config, edgeist::PartitionConfig {});
            EXPECT_EQ(node.arena.peak(), relu_node.arena.peak());
            expect_same_memory_report(node.runtime.memory_report(), report);
        }
    }
}

void test_partitioned_inference_with_activation_layers_at_the_boundaries()
{
    for (const auto encoding : kEncodings) {
        for (const auto* spec : { &kMlp, &kHard, &kOutput }) {
            const auto built = build_model(*spec, encoding);
            const auto config = inference_config(encoding);
            auto whole = make_local_partitions(built, config, { 0 });
            for (const auto& starts : boundary_splits(spec->size())) {
                auto nodes = make_local_partitions(built, config, starts);
                for (std::size_t sample = 0; sample < 4; ++sample) {
                    const auto input = exact_inputs(built.input_elements, sample);
                    std::vector<float> expected(built.output_elements, 0.0F);
                    EXPECT_OK(whole[0]->runtime.inference(ConstSpan<float>(input), Span<float>(expected)));
                    expect_vectors_close(chain_inference(nodes, input), expected, 0.0,
                        "partitioned inference, " + type_name(encoding) + ", " + std::to_string(starts.size()) + " partitions, second starts at layer "
                            + std::to_string(starts[1]));
                }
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
auto run_training(const TrainSetup& setup, const std::vector<std::uint32_t>& starts, float input_scale = 1.0F) -> TrainResult
{
    TrainResult result;
    const auto built = build_model(setup.spec, setup.encoding);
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
    EXPECT_OK(edgeist::validate_model(edgeist::ConstByteSpan(built.model.data(), built.model.size()),
        edgeist::ConstByteSpan(built.trainable.data(), built.trainable.size()), &info));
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

void expect_matches_python(const TrainResult& result, const GoldenMap& golden, double tolerance, const std::string& name)
{
    expect_vector_near(result.losses, require_key(golden, "losses"), tolerance, name + " losses");
    expect_vector_near(result.final_trainable, require_key(golden, "final_trainable"), tolerance, name + " final trainable");
    expect_vector_near(result.final_output, require_key(golden, "final_output"), tolerance, name + " final output");
}

void expect_same_result(const TrainResult& actual, const TrainResult& expected, const std::string& name)
{
    // Identical float operations in identical order: bit-identical results.
    expect_vectors_close(actual.losses, expected.losses, 0.0, name + " losses");
    expect_vectors_close(actual.final_trainable, expected.final_trainable, 0.0, name + " final trainable");
    expect_vectors_close(actual.final_output, expected.final_output, 0.0, name + " final output");
}

auto mlp_setup(edgeist::OptimizerKind optimizer, float learning_rate) -> TrainSetup
{
    TrainSetup setup;
    setup.spec = kMlp;
    setup.loss = edgeist::LossKind::MeanSquaredError;
    setup.targets = TargetMode::Regression;
    setup.optimizer = optimizer;
    setup.learning_rate = learning_rate;
    setup.batch = 2;
    setup.samples = 8;
    return setup;
}

auto hard_setup(edgeist::OptimizerKind optimizer, float learning_rate) -> TrainSetup
{
    TrainSetup setup;
    setup.spec = kHard;
    setup.loss = edgeist::LossKind::CrossEntropy;
    setup.targets = TargetMode::OneHot;
    setup.optimizer = optimizer;
    setup.learning_rate = learning_rate;
    setup.batch = 2;
    setup.samples = 8;
    return setup;
}

auto output_setup() -> TrainSetup
{
    TrainSetup setup;
    setup.spec = kOutput;
    setup.loss = edgeist::LossKind::MeanSquaredError;
    setup.targets = TargetMode::Binary;
    setup.batch = 2;
    setup.samples = 8;
    return setup;
}

auto wide_setup(const KindUnderTest& k, const GoldenMap& golden) -> TrainSetup
{
    TrainSetup setup;
    setup.spec = { linear(4, 6), k.spec(6), linear(6, 3) };
    setup.loss = edgeist::LossKind::MeanSquaredError;
    setup.targets = TargetMode::Regression;
    setup.learning_rate = static_cast<float>(require_key(golden, "learning_rate").front());
    setup.batch = 2;
    setup.samples = 8;
    return setup;
}

void test_training_through_activation_layers_python_golden()
{
    struct Case {
        const char* golden;
        TrainSetup setup;
    };
    const std::vector<Case> cases {
        { "act_mlp_sgd", mlp_setup(edgeist::OptimizerKind::Sgd, 0.05F) },
        { "act_mlp_adam", mlp_setup(edgeist::OptimizerKind::Adam, 0.01F) },
        { "act_hard_sgd", hard_setup(edgeist::OptimizerKind::Sgd, 0.05F) },
        { "act_hard_adam", hard_setup(edgeist::OptimizerKind::Adam, 0.01F) },
        { "act_output_sgd", output_setup() }, // the activation layer is the last layer
    };
    for (const auto& c : cases) {
        const auto golden = run_python_case(c.golden);
        const auto result = run_training(c.setup, { 0 });
        expect_matches_python(result, golden, 1.0e-5, c.golden);
        // The shared harness of the other test files takes the same path.
        expect_same_result(run_single_device_training(c.setup), result, std::string(c.golden) + " shared harness");
    }
}

void test_training_in_the_saturated_regions_python_golden()
{
    // Inputs scaled by 16 drive the activation layer into both flat regions (see wide_case()
    // in the golden model, which checks that all regions occur).
    for (const auto& k : kKinds) {
        if (k.kind == ActivationKind::ReLU) {
            continue;
        }
        const std::string case_name = std::string("act_wide_") + k.name + "_sgd";
        const auto golden = run_python_case(case_name);
        const auto setup = wide_setup(k, golden);
        const auto input_scale = static_cast<float>(require_key(golden, "input_scale").front());
        const auto result = run_training(setup, { 0 }, input_scale);
        expect_matches_python(result, golden, 1.0e-5, case_name);
        for (const auto& starts : boundary_splits(setup.spec.size())) {
            expect_same_result(run_training(setup, starts, input_scale), result,
                case_name + " split into " + std::to_string(starts.size()) + " at layer " + std::to_string(starts[1]));
        }
    }
}

void test_partitioned_training_with_activation_layers_at_the_boundaries()
{
    struct Case {
        const char* name;
        const char* golden; // empty: no Python reference for this configuration
        TrainSetup setup;
    };
    auto frozen = mlp_setup(edgeist::OptimizerKind::Adam, 0.01F);
    frozen.mode = edgeist::RuntimeMode::FrozenLayerTraining;
    frozen.frozen_prefix_layers = 2;
    auto last_layer = hard_setup(edgeist::OptimizerKind::Sgd, 0.05F);
    last_layer.mode = edgeist::RuntimeMode::LastLayerTraining;
    auto momentum = mlp_setup(edgeist::OptimizerKind::Momentum, 0.05F);
    const std::vector<Case> cases {
        { "mlp sgd", "act_mlp_sgd", mlp_setup(edgeist::OptimizerKind::Sgd, 0.05F) },
        { "mlp adam", "act_mlp_adam", mlp_setup(edgeist::OptimizerKind::Adam, 0.01F) },
        { "hard sgd", "act_hard_sgd", hard_setup(edgeist::OptimizerKind::Sgd, 0.05F) },
        { "hard adam", "act_hard_adam", hard_setup(edgeist::OptimizerKind::Adam, 0.01F) },
        { "output sgd", "act_output_sgd", output_setup() },
        { "mlp momentum", "", momentum },
        { "mlp frozen prefix", "", frozen },
        { "hard last layer", "", last_layer },
    };
    for (const auto& c : cases) {
        const auto single = run_training(c.setup, { 0 });
        for (const auto& starts : boundary_splits(c.setup.spec.size())) {
            const auto tag = std::string(c.name) + " split into " + std::to_string(starts.size()) + " at layer " + std::to_string(starts[1]);
            const auto partitioned = run_training(c.setup, starts);
            expect_same_result(partitioned, single, tag);
            if (c.golden[0] != '\0') {
                expect_matches_python(partitioned, run_python_case(c.golden), 1.0e-5, tag + " vs python");
            }
        }
    }

    // The frozen prefix really stays untouched while the gradient passes through the Sigmoid
    // layer behind it; the layers after the prefix do change.
    const auto initial = floats_from_bytes(build_model(kMlp).trainable);
    const auto trained = run_training(frozen, { 0 });
    const std::size_t first_linear = 4U * 6U + 6U;
    EXPECT_EQ(trained.final_trainable.size(), initial.size());
    bool prefix_changed = false;
    bool rest_changed = false;
    for (std::size_t i = 0; i < initial.size() && i < trained.final_trainable.size(); ++i) {
        const bool changed = bits_of(initial[i]) != bits_of(trained.final_trainable[i]);
        prefix_changed = prefix_changed || (i < first_linear && changed);
        rest_changed = rest_changed || (i >= first_linear && changed);
    }
    EXPECT_TRUE(!prefix_changed);
    EXPECT_TRUE(rest_changed);
}

void test_fp16_training_through_activation_layers()
{
    for (auto setup : { mlp_setup(edgeist::OptimizerKind::Sgd, 0.05F), hard_setup(edgeist::OptimizerKind::Sgd, 0.05F), output_setup() }) {
        const auto fp32 = run_training(setup, { 0 });
        setup.encoding = DataEncodingId::Float16;
        const auto single = run_training(setup, { 0 });
        for (const auto& starts : boundary_splits(setup.spec.size())) {
            expect_same_result(run_training(setup, starts), single,
                "fp16 split into " + std::to_string(starts.size()) + " at layer " + std::to_string(starts[1]));
        }
        // fp16 is in effect (the result differs from fp32) and stays close to it.
        EXPECT_EQ(single.losses.size(), fp32.losses.size());
        bool differs = false;
        for (std::size_t i = 0; i < single.final_trainable.size() && i < fp32.final_trainable.size(); ++i) {
            differs = differs || single.final_trainable[i] != fp32.final_trainable[i];
        }
        EXPECT_TRUE(differs);
        expect_vectors_close(single.losses, fp32.losses, 5.0e-3, "fp16 losses close to fp32");
        expect_vectors_close(single.final_trainable, fp32.final_trainable, 5.0e-3, "fp16 parameters close to fp32");
    }
}
#endif // EDGEIST_ENABLE_TRAINING

} // namespace

int main()
{
    RUN_TEST(test_kinds_and_layer_ids);
    RUN_TEST(test_kernel_values_and_derivatives_python_golden);
    RUN_TEST(test_derivatives_match_central_differences);
    RUN_TEST(test_none_is_the_identity);
    RUN_TEST(test_kernels_work_in_place);
    RUN_TEST(test_kernel_arguments_are_validated);
    RUN_TEST(test_typed_kernels_python_golden);
    RUN_TEST(test_int8_integer_paths_equal_the_float_path);
    RUN_TEST(test_relu_layer_keeps_its_behaviour);
    RUN_TEST(test_shared_sigmoid_is_the_previous_bce_sigmoid);
    RUN_TEST(test_activation_layers_are_validated_like_relu);
    RUN_TEST(test_activation_layers_in_a_model_python_golden);
    RUN_TEST(test_single_activation_layer_models_python_golden);
    RUN_TEST(test_activation_trace_python_golden);
    RUN_TEST(test_memory_plan_equals_the_relu_plan);
    RUN_TEST(test_partitioned_inference_with_activation_layers_at_the_boundaries);
#if EDGEIST_ENABLE_TRAINING
    RUN_TEST(test_training_through_activation_layers_python_golden);
    RUN_TEST(test_training_in_the_saturated_regions_python_golden);
    RUN_TEST(test_partitioned_training_with_activation_layers_at_the_boundaries);
    RUN_TEST(test_fp16_training_through_activation_layers);
#endif
    return testsupport::finish("Edgeist activation");
}
