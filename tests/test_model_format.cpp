// Model format: layout 2 and layout 3 are read into the same LayerInfo/ModelInfo, the
// version field selects the layout, every layout-3 header is parsed, damaged images are
// rejected, and what layout 3 allows but the runtime does not execute yet is turned down
// by init, the memory planner and the partition code.
#include "test_support.hpp"

#include <cstdint>
#include <limits>
#include <string_view>

#ifndef EDGEIST_TOOLS_DIR
#define EDGEIST_TOOLS_DIR "tools"
#endif

namespace {

using namespace testsupport;
using edgeist::ActivationKind;
using edgeist::ConstSpan;
using edgeist::DataEncodingId;
using edgeist::ErrorCode;
using edgeist::kFormatLayout2;
using edgeist::kFormatLayout3;
using edgeist::kPredecessorModelInput;
using edgeist::kPredecessorNone;
using edgeist::LayerId;
using edgeist::LayerInfo;
using edgeist::ModelInfo;
using edgeist::Span;
using edgeist::Status;

// The ids are part of the format.
static_assert(static_cast<int>(LayerId::Add) == 17 && static_cast<int>(LayerId::Mul) == 18 && static_cast<int>(LayerId::LSTM) == 19
    && static_cast<int>(LayerId::GRU) == 20);
static_assert(edgeist::kMaxLayerCount == 4096);

// The version rule of the plan, section 3.
constexpr auto layout_of(std::string_view version) -> std::uint8_t
{
    std::array<std::uint8_t, 8> bytes {};
    for (std::size_t i = 0; i < bytes.size() && i < version.size(); ++i) {
        bytes[i] = static_cast<std::uint8_t>(version[i]);
    }
    return edgeist::format_layout_of_version(bytes);
}
static_assert(layout_of("00.00.00") == 2 && layout_of("01.00.00") == 2 && layout_of("02.00.00") == 2 && layout_of("02.99.99") == 2);
static_assert(layout_of("03.00.00") == 3 && layout_of("03.01.07") == 3);
static_assert(layout_of("04.00.00") == 0 && layout_of("10.00.00") == 0 && layout_of("99.99.99") == 0);
static_assert(layout_of("ab.cd.ef") == 2 && layout_of("3.0.0") == 2 && layout_of("0x.00.00") == 2 && layout_of("x3.00.00") == 2
    && layout_of("") == 2 && layout_of(" 3.00.00") == 2);

// --- Helpers -------------------------------------------------------------------------------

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

void expect_status(Status status, ErrorCode code, std::string_view message_part, const std::string& name)
{
    if (status.code != code || status.message.find(message_part) == std::string_view::npos) {
        fail("status has the expected code and message", __FILE__, __LINE__,
            name + ": got " + status_text(status) + ", expected " + std::string(edgeist::to_string(code)) + " with '" + std::string(message_part) + "'");
    }
}

// validate_model() on copies that end exactly where the images end, so that a read past
// the end is a heap overflow the sanitizers see.
auto validate_bytes(const std::vector<std::byte>& model, const std::vector<std::byte>& trainable, ModelInfo* info = nullptr) -> Status
{
    const std::vector<std::byte> model_copy(model.begin(), model.end());
    const std::vector<std::byte> trainable_copy(trainable.begin(), trainable.end());
    return edgeist::validate_model(edgeist::ConstByteSpan(model_copy.data(), model_copy.size()),
        edgeist::ConstByteSpan(trainable_copy.data(), trainable_copy.size()), info);
}

auto validate(const BuiltModel& built, ModelInfo* info = nullptr) -> Status
{
    return validate_bytes(built.model, built.trainable, info);
}

auto options_for(std::uint8_t layout, DataEncodingId encoding = DataEncodingId::Float32, bool tables = true) -> BuildOptions
{
    BuildOptions options;
    options.layout = layout;
    options.encoding = encoding;
    options.predecessor_tables = tables;
    return options;
}

auto layout3(const std::vector<LayerSpec>& specs, DataEncodingId encoding = DataEncodingId::Float32) -> BuiltModel
{
    return build_model(specs, options_for(kFormatLayout3, encoding));
}

auto inference_config(DataEncodingId encoding) -> edgeist::TrainingConfig
{
    TrainSetup setup;
    setup.encoding = encoding;
    auto config = make_training_config(setup);
    config.mode = edgeist::RuntimeMode::InferenceOnly;
    return config;
}

// ModelRuntime::init on the model; LocalPartition would count a failure as a test failure.
auto init_status(const BuiltModel& built, const edgeist::TrainingConfig& config, edgeist::PartitionConfig partition = {}) -> Status
{
    std::vector<std::byte> trainable = built.trainable;
    std::vector<std::byte> scratch(1U << 20U);
    edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
    edgeist::SramStorage storage { edgeist::ByteSpan(trainable.data(), trainable.size()) };
    edgeist::ModelRuntime runtime;
    return runtime.init(edgeist::ModelView { model_span(built), trainable_span(built) }, storage, arena, config, partition);
}

auto run_inference(const BuiltModel& built, DataEncodingId encoding, std::size_t samples) -> std::vector<float>
{
    LocalPartition node(built, inference_config(encoding), edgeist::PartitionConfig {});
    std::vector<float> all;
    for (std::size_t sample = 0; sample < samples; ++sample) {
        const auto input = exact_inputs(built.input_elements, sample);
        std::vector<float> output(built.output_elements, 0.0F);
        EXPECT_OK(node.runtime.inference(ConstSpan<float>(input), Span<float>(output)));
        all.insert(all.end(), output.begin(), output.end());
    }
    return all;
}

auto type_name(DataEncodingId encoding) -> std::string
{
    return std::string(edgeist::numeric_data_type_name(edgeist::data_encoding_to_numeric_type(encoding)));
}

// Size of the packed header struct of a layer type in a layout.
auto header_bytes_of(LayerId id, std::uint8_t layout) -> std::size_t
{
    const bool v3 = layout >= kFormatLayout3;
    switch (id) {
    case LayerId::Linear:
        return v3 ? sizeof(edgeist::LinearHeaderV3) : sizeof(edgeist::LinearHeader);
    case LayerId::Conv2d:
        return v3 ? sizeof(edgeist::Conv2dHeaderV3) : sizeof(edgeist::Conv2dHeader);
    case LayerId::MaxPool2d:
        return v3 ? sizeof(edgeist::MaxPool2dHeaderV3) : sizeof(edgeist::MaxPool2dHeader);
    case LayerId::Dropout:
        return v3 ? sizeof(edgeist::DropoutHeaderV3) : sizeof(edgeist::DropoutHeader);
    case LayerId::BatchNorm1d:
        return v3 ? sizeof(edgeist::BatchNorm1dHeaderV3) : sizeof(edgeist::BatchNorm1dHeader);
    case LayerId::BatchNorm2d:
        return v3 ? sizeof(edgeist::BatchNorm2dHeaderV3) : sizeof(edgeist::BatchNorm2dHeader);
    case LayerId::AdaptiveAvgPool1d:
        return v3 ? sizeof(edgeist::AdaptiveAvgPool1dHeaderV3) : sizeof(edgeist::AdaptiveAvgPool1dHeader);
    case LayerId::AdaptiveAvgPool2d:
        return v3 ? sizeof(edgeist::AdaptiveAvgPool2dHeaderV3) : sizeof(edgeist::AdaptiveAvgPool2dHeader);
    case LayerId::Flatten:
    case LayerId::ReLU:
    case LayerId::Softmax:
    case LayerId::ReLU6:
    case LayerId::Sigmoid:
    case LayerId::Tanh:
    case LayerId::HardSigmoid:
    case LayerId::HardSwish:
        return v3 ? sizeof(edgeist::UnaryHeaderV3) : sizeof(edgeist::UnaryHeader);
    case LayerId::Add:
    case LayerId::Mul:
        return sizeof(edgeist::BinaryHeaderV3);
    case LayerId::LSTM:
    case LayerId::GRU:
        return sizeof(edgeist::RecurrentHeaderV3);
    }
    return 0;
}

auto same_shape(const edgeist::TensorShape& a, const edgeist::TensorShape& b) -> bool
{
    return a.channels == b.channels && a.height == b.height && a.width == b.width;
}

// Everything of a LayerInfo that does not depend on where the layer lies in the file.
void expect_same_layer(const LayerInfo& a, const LayerInfo& b, const std::string& name)
{
    const bool same = a.id == b.id && a.layer_nr == b.layer_nr && a.predecessor_count == b.predecessor_count && a.predecessors == b.predecessors
        && same_shape(a.input, b.input) && same_shape(a.output, b.output) && a.second_input_elements == b.second_input_elements
        && a.data_encoding == b.data_encoding && a.bias_encoding == b.bias_encoding && a.weights_frozen == b.weights_frozen
        && a.weights_trainable == b.weights_trainable && a.bias_frozen == b.bias_frozen && a.bias_trainable == b.bias_trainable
        && a.offsets.weightsTrainableOffset == b.offsets.weightsTrainableOffset && a.offsets.biasTrainableOffset == b.offsets.biasTrainableOffset
        && a.kernel == b.kernel && a.dilation == b.dilation && a.groups == b.groups && bits_of(a.dropout_rate) == bits_of(b.dropout_rate)
        && a.activation == b.activation && bits_of(a.output_scale) == bits_of(b.output_scale) && a.output_zero_point == b.output_zero_point
        && a.weight_scale_count == b.weight_scale_count && a.weight_scales_offset == b.weight_scales_offset && a.input_size == b.input_size
        && a.hidden_size == b.hidden_size && a.time_steps == b.time_steps && a.return_sequences == b.return_sequences;
    if (!same) {
        fail("layer info is the same in both layouts", __FILE__, __LINE__, name);
    }
}

// --- The test models of the existing suites ---------------------------------------------------

struct Net {
    const char* name;
    std::vector<LayerSpec> spec;
    edgeist::LossKind loss;
    TargetMode targets;
};

auto existing_nets() -> std::vector<Net>
{
    using edgeist::LossKind;
    return {
        { "mlp", { linear(6, 8), relu(8), linear(8, 6), relu(6), linear(6, 4), softmax(4) }, LossKind::CrossEntropy, TargetMode::OneHot },
        { "conv", { conv2d(1, 2, 6, 6, 3, 0, 1), relu(32), maxpool2d(2, 4, 4, 2, 2), flatten(8), linear(8, 3), softmax(3) }, LossKind::CrossEntropy,
            TargetMode::OneHot },
        { "dropout", { linear(6, 8), relu(8), dropout(8, 0.25F), linear(8, 6), relu(6), dropout(6, 0.5F), linear(6, 4), softmax(4) },
            LossKind::CrossEntropy, TargetMode::OneHot },
        { "activations", { linear(4, 6), sigmoid(6), linear(6, 5), tanh_layer(5), linear(5, 4), relu6(4), linear(4, 3) }, LossKind::MeanSquaredError,
            TargetMode::Regression },
        { "hard", { linear(4, 6), hard_sigmoid(6), linear(6, 5), hard_swish(5), linear(5, 3), softmax(3) }, LossKind::CrossEntropy,
            TargetMode::OneHot },
        { "logits", { linear(3, 4), relu(4), linear(4, 1) }, LossKind::SigmoidBinaryCrossEntropy, TargetMode::Binary },
        // The layer types no other suite builds a model from: batch norm and adaptive pooling.
        { "norm_pool",
            { conv2d(2, 4, 6, 6, 3, 1, 1), batchnorm2d(4, 36), relu(144), adaptive_avgpool2d(4, 6, 6, 2, 2), flatten(16), linear(16, 6),
                batchnorm1d(6), adaptive_avgpool1d(2, 3, 1), linear(2, 3) },
            LossKind::MeanSquaredError, TargetMode::Regression },
    };
}

const std::array<DataEncodingId, 3> kEncodings { DataEncodingId::Float32, DataEncodingId::Float16, DataEncodingId::Int8 };

// --- Version handling ------------------------------------------------------------------------

void set_version(BuiltModel& built, std::string_view version)
{
    edgeist::ModelHeaderPrefix header {};
    std::memcpy(&header, built.model.data(), sizeof(header));
    header.version.fill(0);
    for (std::size_t i = 0; i < header.version.size() && i < version.size(); ++i) {
        header.version[i] = static_cast<std::uint8_t>(version[i]);
    }
    std::memcpy(built.model.data(), &header, sizeof(header));
}

void test_version_selects_the_layout()
{
    const std::vector<LayerSpec> spec { linear(4, 6), relu(6), linear(6, 3), softmax(3) };
    const auto reference = run_inference(build_model(spec, options_for(kFormatLayout2)), DataEncodingId::Float32, 3);

    // Everything that is not a major number of 03 or more is layout 2, as before layout 3 existed.
    for (const std::string_view version : { "00.00.00", "01.00.00", "02.00.00", "02.05.11", "ab.cd.ef", "3.0.0", "", "v2", "0x.00.00" }) {
        auto built = build_model(spec, options_for(kFormatLayout2));
        set_version(built, version);
        ModelInfo info;
        EXPECT_OK(validate(built, &info));
        EXPECT_EQ(info.format_layout, kFormatLayout2);
        EXPECT_EQ(info.layers.size(), spec.size());
        expect_same_bits(run_inference(built, DataEncodingId::Float32, 3), reference, "layout 2 with version '" + std::string(version) + "'");
    }
    for (const std::string_view version : { "03.00.00", "03.01.00", "03.99.99" }) {
        auto built = build_model(spec, options_for(kFormatLayout3));
        set_version(built, version);
        ModelInfo info;
        EXPECT_OK(validate(built, &info));
        EXPECT_EQ(info.format_layout, kFormatLayout3);
        expect_same_bits(run_inference(built, DataEncodingId::Float32, 3), reference, "layout 3 with version '" + std::string(version) + "'");
    }
    // Newer than this reader: rejected whatever the bytes behind the version are.
    for (const std::string_view version : { "04.00.00", "05.01.00", "10.00.00", "99.99.99" }) {
        for (const auto layout : { kFormatLayout2, kFormatLayout3 }) {
            auto built = build_model(spec, options_for(layout));
            set_version(built, version);
            expect_status(validate(built), ErrorCode::InvalidModel, "newer than this runtime reads", "version " + std::string(version));
            expect_status(init_status(built, inference_config(DataEncodingId::Float32)), ErrorCode::InvalidModel, "newer than this runtime reads",
                "init with version " + std::string(version));
        }
    }
    // The version decides how the bytes are read: an image of the other layout does not validate.
    auto as_layout3 = build_model(spec, options_for(kFormatLayout2));
    set_version(as_layout3, "03.00.00");
    EXPECT_TRUE(!validate(as_layout3).ok());
    auto as_layout2 = build_model(spec, options_for(kFormatLayout3));
    set_version(as_layout2, "02.00.00");
    EXPECT_TRUE(!validate(as_layout2).ok());

    // The builder writes what it is asked for.
    BuildOptions options = options_for(kFormatLayout2);
    options.version = "00.00.00";
    ModelInfo info;
    EXPECT_OK(validate(build_model(spec, options), &info));
    EXPECT_EQ(info.format_layout, kFormatLayout2);
    EXPECT_EQ(info.header.version[1], static_cast<std::uint8_t>('0'));
    EXPECT_OK(validate(build_model(spec), &info)); // the default
    EXPECT_EQ(info.format_layout, kFormatLayout3);
    EXPECT_EQ(info.header.version[1], static_cast<std::uint8_t>('3'));
    EXPECT_EQ(build_model(spec).layout, kFormatLayout3);
}

// --- Both layouts describe the same model ---------------------------------------------------------

void test_both_layouts_give_the_same_layer_info()
{
    for (const auto& net : existing_nets()) {
        for (const auto encoding : kEncodings) {
            for (const bool tables : { true, false }) {
                const std::string name = std::string(net.name) + " " + type_name(encoding) + (tables ? " with tables" : " without tables");
                const auto v2 = build_model(net.spec, options_for(kFormatLayout2, encoding, tables));
                const auto v3 = build_model(net.spec, options_for(kFormatLayout3, encoding, tables));
                ModelInfo info2;
                ModelInfo info3;
                EXPECT_OK(validate(v2, &info2));
                EXPECT_OK(validate(v3, &info3));
                EXPECT_EQ(info2.format_layout, kFormatLayout2);
                EXPECT_EQ(info3.format_layout, kFormatLayout3);
                EXPECT_TRUE(v2.trainable == v3.trainable);
                EXPECT_TRUE(v2.model != v3.model);
                EXPECT_TRUE(same_shape(info2.input, info3.input) && same_shape(info2.output, info3.output));
                EXPECT_EQ(info2.trainable_bytes, info3.trainable_bytes);
                EXPECT_EQ(info2.layers.size(), net.spec.size());
                EXPECT_EQ(info3.layers.size(), net.spec.size());
                for (std::size_t i = 0; i < info2.layers.size() && i < info3.layers.size(); ++i) {
                    const auto& a = info2.layers[i];
                    const auto& b = info3.layers[i];
                    expect_same_layer(a, b, name + ", layer " + std::to_string(i));
                    EXPECT_TRUE(a.id == layer_id_of(net.spec[i].kind));
                    EXPECT_EQ(a.layer_nr, i);
                    EXPECT_EQ(a.predecessor_count, tables ? 1U : 0U);
                    // The chain, whether the tables are written or not.
                    EXPECT_EQ(a.predecessors[0], i == 0U ? kPredecessorModelInput : static_cast<std::uint16_t>(i - 1U));
                    EXPECT_EQ(a.predecessors[1], kPredecessorNone);
                    EXPECT_TRUE(a.activation == ActivationKind::None && a.bias_encoding == a.data_encoding && a.weight_scale_count == 0U
                        && a.output_scale == 0.0F);
                    EXPECT_EQ(a.header_bytes, header_bytes_of(a.id, kFormatLayout2));
                    EXPECT_EQ(b.header_bytes, header_bytes_of(b.id, kFormatLayout3));
                    EXPECT_EQ(a.file_offset, v2.layer_offsets[i]);
                    EXPECT_EQ(b.file_offset, v3.layer_offsets[i]);
                    // Layout 3 adds a byte to the prefix and the 12-byte trailer to every header.
                    EXPECT_EQ(b.header_bytes - a.header_bytes,
                        (a.id == LayerId::Linear ? 15U : 13U) + (a.id == LayerId::Conv2d ? 3U : 0U));
                }
                // The memory plan follows from the LayerInfo and is the same as well.
                edgeist::MemoryReport plan2;
                edgeist::MemoryReport plan3;
                const auto config = inference_config(encoding);
                EXPECT_OK(edgeist::MemoryPlanner::estimate(info2, config, plan2));
                EXPECT_OK(edgeist::MemoryPlanner::estimate(info3, config, plan3));
                EXPECT_EQ(plan2.total_peak_sram_bytes, plan3.total_peak_sram_bytes);
                EXPECT_EQ(plan2.activation_scratch_bytes, plan3.activation_scratch_bytes);
            }
        }
    }
}

void test_both_layouts_give_the_same_inference()
{
    for (const auto& net : existing_nets()) {
        for (const auto encoding : kEncodings) {
            const std::string name = std::string(net.name) + " " + type_name(encoding);
            const auto reference = run_inference(build_model(net.spec, options_for(kFormatLayout2, encoding, false)), encoding, 4);
            bool finite = true;
            for (const float value : reference) {
                finite = finite && std::isfinite(value);
            }
            EXPECT_TRUE(finite);
            expect_same_bits(run_inference(build_model(net.spec, options_for(kFormatLayout2, encoding, true)), encoding, 4), reference,
                name + ", layout 2 with tables");
            expect_same_bits(run_inference(build_model(net.spec, options_for(kFormatLayout3, encoding, true)), encoding, 4), reference,
                name + ", layout 3 with tables");
            expect_same_bits(run_inference(build_model(net.spec, options_for(kFormatLayout3, encoding, false)), encoding, 4), reference,
                name + ", layout 3 without tables");
        }
    }
}

#if EDGEIST_ENABLE_TRAINING
void expect_same_training(const TrainResult& actual, const TrainResult& expected, const std::string& name)
{
    expect_same_bits(actual.losses, expected.losses, name + " losses");
    expect_same_bits(actual.final_trainable, expected.final_trainable, name + " final trainable");
    expect_same_bits(actual.final_output, expected.final_output, name + " final output");
}

void test_both_layouts_give_the_same_training()
{
    struct Mode {
        const char* name;
        edgeist::RuntimeMode mode;
        std::uint32_t frozen_prefix_layers;
    };
    const std::array<Mode, 3> modes { {
        { "full", edgeist::RuntimeMode::FullTraining, 0 },
        { "last layer", edgeist::RuntimeMode::LastLayerTraining, 0 },
        { "frozen prefix", edgeist::RuntimeMode::FrozenLayerTraining, 2 },
    } };
    for (const auto& net : existing_nets()) {
        for (const auto encoding : { DataEncodingId::Float32, DataEncodingId::Float16 }) {
            for (const auto optimizer : { edgeist::OptimizerKind::Sgd, edgeist::OptimizerKind::Adam }) {
                for (const auto& mode : modes) {
                    TrainSetup setup;
                    setup.spec = net.spec;
                    setup.loss = net.loss;
                    setup.targets = net.targets;
                    setup.optimizer = optimizer;
                    setup.learning_rate = optimizer == edgeist::OptimizerKind::Adam ? 0.01F : 0.05F;
                    setup.batch = 2;
                    setup.samples = 6;
                    setup.mode = mode.mode;
                    setup.frozen_prefix_layers = mode.frozen_prefix_layers;
                    setup.encoding = encoding;
                    const std::string name = std::string(net.name) + " " + type_name(encoding) + " "
                        + (optimizer == edgeist::OptimizerKind::Adam ? "adam" : "sgd") + " " + mode.name;

                    const auto reference = run_single_device_training(setup, build_model(net.spec, options_for(kFormatLayout2, encoding, false)));
                    EXPECT_EQ(reference.losses.size(), setup.samples);
                    bool changed = false;
                    const auto initial = decode_trainable(build_model(net.spec, encoding).trainable, encoding);
                    for (std::size_t i = 0; i < initial.size() && i < reference.final_trainable.size(); ++i) {
                        changed = changed || bits_of(initial[i]) != bits_of(reference.final_trainable[i]);
                    }
                    EXPECT_TRUE(changed);
                    for (const auto layout : { kFormatLayout2, kFormatLayout3 }) {
                        for (const bool tables : { true, false }) {
                            if (layout == kFormatLayout2 && !tables) {
                                continue; // the reference itself
                            }
                            expect_same_training(run_single_device_training(setup, build_model(net.spec, options_for(layout, encoding, tables))),
                                reference, name + ", layout " + std::to_string(layout) + (tables ? " with tables" : " without tables"));
                        }
                    }
                    // TrainSetup::layout selects the layout in the shared harness; 3 is its default.
                    auto by_setup = setup;
                    by_setup.layout = kFormatLayout2;
                    expect_same_training(run_single_device_training(by_setup), reference, name + ", TrainSetup::layout 2");
                    expect_same_training(run_single_device_training(setup), reference, name + ", TrainSetup default");
                }
            }
        }
    }
}
#endif

void test_both_layouts_give_the_same_partitions()
{
    // Partition sizes and the parameter blocks of a range come from the LayerInfo, too.
    for (const auto& net : existing_nets()) {
        ModelInfo info2;
        ModelInfo info3;
        EXPECT_OK(validate(build_model(net.spec, options_for(kFormatLayout2)), &info2));
        EXPECT_OK(validate(build_model(net.spec, options_for(kFormatLayout3)), &info3));
        const auto split = static_cast<std::uint32_t>(net.spec.size() / 2U);
        for (const auto partition : { edgeist::PartitionConfig { 0, split }, edgeist::PartitionConfig { split, edgeist::kPartitionEnd } }) {
            edgeist::PartitionRange range2;
            edgeist::PartitionRange range3;
            EXPECT_OK(edgeist::resolve_partition(info2, partition, range2));
            EXPECT_OK(edgeist::resolve_partition(info3, partition, range3));
            EXPECT_EQ(range2.input_elements, range3.input_elements);
            EXPECT_EQ(range2.output_elements, range3.output_elements);
            std::size_t cursor2 = 0;
            std::size_t cursor3 = 0;
            edgeist::ParameterBlock block2;
            edgeist::ParameterBlock block3;
            bool more2 = edgeist::next_parameter_block(info2, range2, cursor2, block2);
            bool more3 = edgeist::next_parameter_block(info3, range3, cursor3, block3);
            while (more2 && more3) {
                EXPECT_TRUE(block2.offset == block3.offset && block2.bytes == block3.bytes && block2.layer == block3.layer);
                more2 = edgeist::next_parameter_block(info2, range2, cursor2, block2);
                more3 = edgeist::next_parameter_block(info3, range3, cursor3, block3);
            }
            EXPECT_TRUE(!more2 && !more3);
        }
    }
}

// --- The headers of layout 3 -------------------------------------------------------------------

void test_layout3_model_header()
{
    BuildOptions options;
    options.input_scale = 0.5F;
    options.input_zero_point = -128;
    const auto built = build_model({ linear(4, 3) }, options);
    ModelInfo info;
    EXPECT_OK(validate(built, &info));
    EXPECT_EQ(info.format_layout, kFormatLayout3);
    EXPECT_EQ(info.input_scale, 0.5F);
    EXPECT_EQ(info.input_zero_point, -128);
    EXPECT_EQ(info.header.headerSize, sizeof(edgeist::ModelHeaderV3) + sizeof(std::uint32_t));
    EXPECT_EQ(info.header.layerNrs, 1U);
    EXPECT_EQ(built.layer_offsets[0], sizeof(edgeist::ModelHeaderV3) + sizeof(std::uint32_t));
    EXPECT_EQ(info.layers[0].file_offset, built.layer_offsets[0]);

    // Layout 2 has no such fields; the reader reports "not specified".
    ModelInfo info2;
    EXPECT_OK(validate(build_model({ linear(4, 3) }, options_for(kFormatLayout2)), &info2));
    EXPECT_EQ(info2.input_scale, 0.0F);
    EXPECT_EQ(info2.input_zero_point, 0);
    EXPECT_EQ(info2.header.headerSize, sizeof(edgeist::ModelHeaderPrefix) + sizeof(std::uint32_t));

    const auto patched = [&built](auto change) {
        auto copy = built;
        edgeist::ModelHeaderV3 header {};
        std::memcpy(&header, copy.model.data(), sizeof(header));
        change(header);
        std::memcpy(copy.model.data(), &header, sizeof(header));
        return validate(copy);
    };
    EXPECT_OK(patched([](edgeist::ModelHeaderV3&) {}));
    EXPECT_OK(patched([](edgeist::ModelHeaderV3& h) { h.inputZeroPoint = 127; }));
    expect_status(patched([](edgeist::ModelHeaderV3& h) { h.inputScale = -0.5F; }), ErrorCode::InvalidModel, "input scale", "negative input scale");
    expect_status(patched([](edgeist::ModelHeaderV3& h) { h.inputScale = std::numeric_limits<float>::quiet_NaN(); }), ErrorCode::InvalidModel,
        "input scale", "NaN input scale");
    expect_status(patched([](edgeist::ModelHeaderV3& h) { h.inputScale = std::numeric_limits<float>::infinity(); }), ErrorCode::InvalidModel,
        "input scale", "infinite input scale");
    expect_status(patched([](edgeist::ModelHeaderV3& h) { h.inputZeroPoint = 128; }), ErrorCode::InvalidModel, "input zero point", "zero point 128");
    expect_status(patched([](edgeist::ModelHeaderV3& h) { h.inputZeroPoint = -129; }), ErrorCode::InvalidModel, "input zero point", "zero point -129");
    expect_status(patched([](edgeist::ModelHeaderV3& h) { h.inputScale = 0.0F; }), ErrorCode::InvalidModel, "input zero point",
        "zero point without a scale");
    // flags: bit 0 marks a partition image (tests/test_partition_images.cpp), every other bit is unknown.
    expect_status(patched([](edgeist::ModelHeaderV3& h) { h.flags = 2; }), ErrorCode::InvalidModel, "unknown flag bits", "unknown flag bit 1");
    expect_status(patched([](edgeist::ModelHeaderV3& h) { h.flags = 0x8001; }), ErrorCode::InvalidModel, "unknown flag bits", "unknown flag bit 15");
    // Bit 0 without room for the partition descriptor behind the offset table.
    expect_status(patched([](edgeist::ModelHeaderV3& h) { h.flags = edgeist::kModelFlagPartitionImage; }), ErrorCode::InvalidModel, "partition descriptor",
        "partition flag without a descriptor");
    expect_status(patched([](edgeist::ModelHeaderV3& h) { h.headerSize = static_cast<std::uint16_t>(h.headerSize - 1U); }), ErrorCode::InvalidModel,
        "headerSize", "header size that does not cover the offset table");
    expect_status(patched([](edgeist::ModelHeaderV3& h) { h.dimensionInputX = 5; }), ErrorCode::ShapeMismatch, "model input", "model input size");
    expect_status(patched([](edgeist::ModelHeaderV3& h) { h.dimensionOutputX = 4; }), ErrorCode::ShapeMismatch, "model output", "model output size");
    expect_status(patched([](edgeist::ModelHeaderV3& h) { h.magicNumber ^= 1U; }), ErrorCode::InvalidModel, "magic", "magic number");
}

void test_layout3_linear_and_conv2d_headers()
{
    // Every layout-3 field of a Linear header.
    {
        const auto built = layout3({ linear(4, 5).fused(ActivationKind::ReLU6).bias_as(DataEncodingId::Float32).quant(0.25F, -3).scales({ 0.5F }),
                                       linear(5, 2).fused(ActivationKind::Sigmoid).scales({ 0.125F, 0.0625F }) },
            DataEncodingId::Int8);
        ModelInfo info;
        EXPECT_OK(validate(built, &info));
        const auto& first = info.layers[0];
        EXPECT_TRUE(first.id == LayerId::Linear && first.activation == ActivationKind::ReLU6);
        EXPECT_TRUE(first.data_encoding == DataEncodingId::Int8 && first.bias_encoding == DataEncodingId::Float32);
        EXPECT_EQ(first.header_bytes, sizeof(edgeist::LinearHeaderV3));
        EXPECT_EQ(first.output_scale, 0.25F);
        EXPECT_EQ(first.output_zero_point, -3);
        EXPECT_EQ(first.weight_scale_count, 1U);
        EXPECT_EQ(first.weight_scales_offset, sizeof(edgeist::LinearHeaderV3) + sizeof(std::uint16_t)); // behind header and table
        EXPECT_EQ(first.weights_trainable, 20U);
        EXPECT_EQ(first.bias_trainable, 5U);
        EXPECT_EQ(first.offsets.weightsTrainableOffset, 0U);
        EXPECT_EQ(first.offsets.biasTrainableOffset, 20U); // 20 int8 weights
        const auto& second = info.layers[1];
        EXPECT_TRUE(second.activation == ActivationKind::Sigmoid && second.bias_encoding == DataEncodingId::Int8);
        EXPECT_EQ(second.weight_scale_count, 2U); // one per output
        EXPECT_EQ(second.output_scale, 0.0F);
        EXPECT_EQ(second.offsets.weightsTrainableOffset, 20U + 5U * sizeof(float)); // behind the float32 bias of the first layer
        EXPECT_EQ(info.trainable_bytes, 20U + 5U * sizeof(float) + 10U + 2U);

        const edgeist::ModelView view(model_span(built), trainable_span(built));
        float scale = 0.0F;
        EXPECT_OK(view.weight_scale(first, 0, scale));
        EXPECT_EQ(scale, 0.5F);
        EXPECT_CODE(view.weight_scale(first, 1, scale), ErrorCode::OutOfBounds);
        EXPECT_OK(view.weight_scale(second, 0, scale));
        EXPECT_EQ(scale, 0.125F);
        EXPECT_OK(view.weight_scale(second, 1, scale));
        EXPECT_EQ(scale, 0.0625F);

        // The parameter blocks of a partition use the encoding of each block.
        edgeist::PartitionRange range;
        range.first = 0;
        range.last = 2;
        std::size_t cursor = 0;
        edgeist::ParameterBlock block;
        const std::array<std::array<std::size_t, 2>, 4> expected { { { 0, 20 }, { 20, 20 }, { 40, 10 }, { 50, 2 } } };
        for (const auto& [offset, bytes] : expected) {
            EXPECT_TRUE(edgeist::next_parameter_block(info, range, cursor, block));
            EXPECT_EQ(block.offset, offset);
            EXPECT_EQ(block.bytes, bytes);
        }
        EXPECT_TRUE(!edgeist::next_parameter_block(info, range, cursor, block));

        // int8 weights were quantised with the scale of their layer or output channel.
        const auto raw = [&built](std::size_t index) { return static_cast<int>(static_cast<std::int8_t>(built.trainable[index])); };
        const auto first_weights = exact_params(20, 1);
        const auto second_weights = exact_params(10, 3);
        EXPECT_EQ(raw(0), static_cast<int>(edgeist::quantize_int8(first_weights[0], 0.5F)));
        EXPECT_EQ(raw(40), static_cast<int>(edgeist::quantize_int8(second_weights[0], 0.125F)));
        EXPECT_EQ(raw(45), static_cast<int>(edgeist::quantize_int8(second_weights[5], 0.0625F))); // second output row
        float bias0 = 0.0F;
        std::memcpy(&bias0, built.trainable.data() + 20, sizeof(bias0));
        EXPECT_EQ(bias0, exact_params(5, 2)[0]);
    }
    // Conv2d: 16-bit groups, fused activation, per-channel scales.
    {
        const auto built = layout3({ conv2d(300, 600, 3, 3, 3, 1, 1).grouped(300).fused(ActivationKind::ReLU),
            conv2d(600, 4, 3, 3, 1, 0, 1).scales({ 0.5F, 0.25F, 0.125F, 1.0F }).quant(0.03125F, 5).bias_as(DataEncodingId::Float32) });
        ModelInfo info;
        EXPECT_OK(validate(built, &info));
        const auto& depthwise = info.layers[0];
        EXPECT_TRUE(depthwise.id == LayerId::Conv2d && depthwise.activation == ActivationKind::ReLU);
        EXPECT_EQ(depthwise.groups, 300U); // does not fit the 8-bit field of layout 2
        EXPECT_EQ(depthwise.input.channels, 300U);
        EXPECT_EQ(depthwise.output.channels, 600U);
        EXPECT_EQ(depthwise.weights_trainable, 600U * 1U * 9U);
        EXPECT_EQ(depthwise.bias_trainable, 600U);
        EXPECT_EQ(depthwise.header_bytes, sizeof(edgeist::Conv2dHeaderV3));
        EXPECT_TRUE(depthwise.kernel == (std::array<std::uint32_t, 6> { 3, 3, 1, 1, 1, 1 }));
        const auto& pointwise = info.layers[1];
        EXPECT_EQ(pointwise.groups, 1U);
        EXPECT_EQ(pointwise.weight_scale_count, 4U);
        EXPECT_EQ(pointwise.output_zero_point, 5);
        EXPECT_TRUE(pointwise.activation == ActivationKind::None && pointwise.bias_encoding == DataEncodingId::Float32);
        const edgeist::ModelView view(model_span(built), trainable_span(built));
        float scale = 0.0F;
        EXPECT_OK(view.weight_scale(pointwise, 3, scale));
        EXPECT_EQ(scale, 1.0F);

        const auto largest = layout3({ conv2d(65535, 65535, 1, 1, 1, 0, 1).grouped(65535) });
        EXPECT_OK(validate(largest, &info));
        EXPECT_EQ(info.layers[0].groups, 65535U);

        // Dilation: the builder writes it into both layouts, and the layer runs the same in both.
        const std::vector<LayerSpec> dilated { conv2d(1, 2, 7, 7, 3, 2, 1).dilated(2), flatten(98), linear(98, 3) };
        EXPECT_OK(validate(build_model(dilated), &info));
        EXPECT_TRUE(info.layers[0].dilation == (std::array<std::uint32_t, 2> { 2, 2 }));
        EXPECT_TRUE(same_shape(info.layers[0].output, edgeist::TensorShape { 2, 7, 7 }));
        expect_same_bits(run_inference(build_model(dilated, options_for(kFormatLayout2)), DataEncodingId::Float32, 2),
            run_inference(build_model(dilated), DataEncodingId::Float32, 2), "dilated convolution in both layouts");
        EXPECT_TRUE(run_inference(build_model(dilated), DataEncodingId::Float32, 1)
            != run_inference(build_model({ conv2d(1, 2, 7, 7, 3, 1, 1), flatten(98), linear(98, 3) }), DataEncodingId::Float32, 1));

        // Groups that do not divide the channels are rejected as in layout 2.
        auto broken = built;
        auto header = read_layer_header<edgeist::Conv2dHeaderV3>(broken, 0);
        EXPECT_EQ(header.groups, 300U);
        header.groups = 299;
        write_layer_header(broken, 0, header);
        expect_status(validate(broken), ErrorCode::ShapeMismatch, "groups", "groups that do not divide the channels");
        // Layout 2 cannot hold more than 255 groups; the builder says so instead of truncating.
        EXPECT_OK(validate(build_model({ conv2d(255, 255, 3, 3, 3, 1, 1).grouped(255) }, options_for(kFormatLayout2)), &info));
        EXPECT_EQ(info.layers[0].groups, 255U);
        EXPECT_EQ(info.layers[0].header_bytes, sizeof(edgeist::Conv2dHeader));
    }
    // Frozen parameter blocks live in the layer, behind header, table and scales.
    {
        const auto built = layout3({ linear(4, 5).as_frozen().scales({ 0.5F }), conv2d(1, 2, 1, 5, 1, 0, 1).as_frozen(), linear(10, 2) },
            DataEncodingId::Float16);
        ModelInfo info;
        EXPECT_OK(validate(built, &info));
        const auto& frozen = info.layers[0];
        EXPECT_EQ(frozen.weights_frozen, 20U);
        EXPECT_EQ(frozen.bias_frozen, 5U);
        EXPECT_EQ(frozen.weights_trainable + frozen.bias_trainable, 0U);
        EXPECT_TRUE(!frozen.has_trainable_params());
        const std::size_t tail = sizeof(edgeist::LinearHeaderV3) + sizeof(std::uint16_t);
        EXPECT_EQ(frozen.weight_scales_offset, tail);
        EXPECT_EQ(frozen.offsets.weightsFrozenOffset, tail + sizeof(float));
        EXPECT_EQ(frozen.offsets.biasFrozenOffset, tail + sizeof(float) + 20U * 2U);
        EXPECT_EQ(frozen.next_file_offset - frozen.file_offset, tail + sizeof(float) + 25U * 2U);
        EXPECT_EQ(info.layers[1].weights_frozen, 2U);
        EXPECT_EQ(info.layers[2].weights_trainable, 20U);
        EXPECT_EQ(info.layers[2].offsets.weightsTrainableOffset, 0U); // the only layer in the trainable image
        EXPECT_EQ(info.trainable_bytes, 22U * 2U);
        std::uint16_t first_weight = 0;
        std::memcpy(&first_weight, built.model.data() + frozen.file_offset + frozen.offsets.weightsFrozenOffset, sizeof(first_weight));
        EXPECT_EQ(first_weight, edgeist::float32_to_float16_bits(exact_params(20, 1)[0]));

        // A frozen block may not overlap the header or leave the layer.
        auto broken = built;
        auto header = read_layer_header<edgeist::LinearHeaderV3>(broken, 0);
        header.offsets.weightsFrozenOffset = static_cast<std::uint32_t>(tail - 1U);
        write_layer_header(broken, 0, header);
        expect_status(validate(broken), ErrorCode::OutOfBounds, "overlaps the layer header", "frozen weights inside the table");
        header.offsets.weightsFrozenOffset = static_cast<std::uint32_t>(tail + sizeof(float));
        header.offsets.biasFrozenOffset += 1U;
        write_layer_header(broken, 0, header);
        expect_status(validate(broken), ErrorCode::OutOfBounds, "frozen bias block outside layer blob", "frozen bias past the layer");
    }
}

void test_layout3_headers_of_the_other_layers()
{
    const std::vector<LayerSpec> spec { conv2d(2, 4, 6, 6, 3, 1, 1), batchnorm2d(4, 36).quant(0.5F, 1), relu6(144).quant(0.25F),
        maxpool2d(4, 6, 6, 2, 2).quant(0.125F, -7), adaptive_avgpool2d(4, 3, 3, 1, 2), flatten(8), dropout(8, 0.25F).quant(2.0F, 127),
        linear(8, 6), batchnorm1d(6), adaptive_avgpool1d(2, 3, 2), softmax(4).quant(1.0F / 256.0F, -128) };
    const auto built = layout3(spec, DataEncodingId::Float16);
    ModelInfo info;
    EXPECT_OK(validate(built, &info));
    EXPECT_EQ(info.layers.size(), spec.size());
    for (std::size_t i = 0; i < info.layers.size(); ++i) {
        const auto& layer = info.layers[i];
        EXPECT_TRUE(layer.id == layer_id_of(spec[i].kind));
        EXPECT_EQ(layer.layer_nr, i);
        EXPECT_EQ(layer.header_bytes, header_bytes_of(layer.id, kFormatLayout3));
        EXPECT_EQ(layer.output_scale, spec[i].output_scale);
        EXPECT_EQ(layer.output_zero_point, spec[i].output_zero_point);
        EXPECT_EQ(layer.weight_scale_count, 0U);
        EXPECT_TRUE(layer.activation == ActivationKind::None);
        EXPECT_EQ(layer.next_file_offset - layer.file_offset, layer.header_bytes + sizeof(std::uint16_t));
    }
    const auto shape = [](std::uint32_t c, std::uint32_t h, std::uint32_t w) { return edgeist::TensorShape { c, h, w }; };
    EXPECT_TRUE(same_shape(info.layers[1].input, shape(4, 1, 36)) && same_shape(info.layers[1].output, shape(4, 1, 36)));
    EXPECT_EQ(info.layers[1].weights_trainable, 8U);
    EXPECT_EQ(info.layers[1].bias_trainable, 8U);
    EXPECT_EQ(info.layers[1].batch_norm_channels(), 4U);
    EXPECT_EQ(info.layers[1].training_parameter_elements(), 8U);
    EXPECT_TRUE(info.layers[1].data_encoding == DataEncodingId::Float16 && info.layers[1].bias_encoding == DataEncodingId::Float16);
    EXPECT_TRUE(same_shape(info.layers[2].input, shape(1, 1, 144)));
    EXPECT_TRUE(same_shape(info.layers[3].input, shape(4, 6, 6)) && same_shape(info.layers[3].output, shape(4, 3, 3)));
    EXPECT_TRUE(info.layers[3].kernel == (std::array<std::uint32_t, 6> { 2, 2, 0, 0, 2, 2 }));
    EXPECT_TRUE(same_shape(info.layers[4].input, shape(4, 3, 3)) && same_shape(info.layers[4].output, shape(4, 1, 2)));
    EXPECT_EQ(info.layers[6].dropout_rate, 0.25F);
    EXPECT_TRUE(same_shape(info.layers[8].output, shape(1, 1, 6)));
    EXPECT_EQ(info.layers[8].batch_norm_channels(), 6U);
    EXPECT_TRUE(same_shape(info.layers[9].input, shape(2, 1, 3)) && same_shape(info.layers[9].output, shape(2, 1, 2)));
    EXPECT_TRUE(same_shape(info.layers[10].input, shape(1, 1, 4)));

    // The trailer of a layer without weights cannot announce weight scales.
    for (const std::size_t index : { std::size_t { 2 }, std::size_t { 5 }, std::size_t { 10 } }) {
        auto broken = built;
        auto header = read_layer_header<edgeist::UnaryHeaderV3>(broken, index);
        header.quant.weightScaleCount = 1;
        header.quant.weightScalesOffset = sizeof(edgeist::UnaryHeaderV3);
        write_layer_header(broken, index, header);
        expect_status(validate(broken), ErrorCode::InvalidModel, "without weights", "weight scales on layer " + std::to_string(index));
    }
    // BatchNorm has weights, but no channels to scale separately: one scale at most.
    {
        const auto one = layout3({ linear(4, 6), batchnorm1d(6).scales({ 0.5F }) });
        EXPECT_OK(validate(one, &info));
        EXPECT_EQ(info.layers[1].weight_scale_count, 1U);
        expect_status(validate(layout3({ linear(4, 6), batchnorm1d(6).scales({ 0.5F, 0.5F, 0.5F, 0.5F, 0.5F, 0.5F }) })), ErrorCode::InvalidModel,
            "weight scale count", "per-channel scales on batch norm");
    }
}

void test_layout3_binary_headers()
{
    // A residual block: the Add reads layer 0 (the skip) and layer 2.
    const auto built = layout3({ linear(4, 8), relu(8), linear(8, 8), add(8, 0, 2, 2).fused(ActivationKind::ReLU6).quant(0.5F, -1), linear(8, 3) });
    ModelInfo info;
    EXPECT_OK(validate(built, &info));
    const auto& sum = info.layers[3];
    EXPECT_TRUE(sum.id == LayerId::Add && sum.activation == ActivationKind::ReLU6);
    EXPECT_EQ(sum.header_bytes, sizeof(edgeist::BinaryHeaderV3));
    EXPECT_EQ(sum.predecessor_count, 2U);
    EXPECT_EQ(sum.predecessors[0], 0U);
    EXPECT_EQ(sum.predecessors[1], 2U);
    EXPECT_EQ(sum.input_count(), 2U);
    EXPECT_EQ(sum.second_input_elements, 8U);
    EXPECT_TRUE(same_shape(sum.input, edgeist::TensorShape { 2, 1, 4 }) && same_shape(sum.output, edgeist::TensorShape { 2, 1, 4 }));
    EXPECT_EQ(sum.output_scale, 0.5F);
    EXPECT_EQ(sum.output_zero_point, -1);
    EXPECT_TRUE(!sum.has_trainable_params());
    EXPECT_EQ(sum.next_file_offset - sum.file_offset, sizeof(edgeist::BinaryHeaderV3) + 2U * sizeof(std::uint16_t));
    EXPECT_EQ(info.layers[4].predecessors[0], 3U);
    EXPECT_EQ(info.layers[1].input_count(), 1U);
    EXPECT_TRUE(edgeist::layer_name(LayerId::Add) == "Add" && edgeist::layer_name(LayerId::Mul) == "Mul");
    EXPECT_TRUE(edgeist::layer_is_binary(LayerId::Add) && edgeist::layer_is_binary(LayerId::Mul) && !edgeist::layer_is_binary(LayerId::Linear));

    // Mul: its header validates with a second input of the same size or one value per channel.
    EXPECT_OK(validate(layout3({ linear(4, 8), linear(8, 8), mul(8, 8, 0, 1, 4), linear(8, 3) }), &info));
    EXPECT_TRUE(info.layers[2].id == LayerId::Mul);
    EXPECT_OK(validate(layout3({ linear(4, 8), linear(8, 2), mul(8, 2, 0, 1, 2).fused(ActivationKind::HardSigmoid), linear(8, 3) }), &info));
    EXPECT_EQ(info.layers[2].second_input_elements, 2U);
    EXPECT_TRUE(info.layers[2].activation == ActivationKind::HardSigmoid);
    expect_status(validate(layout3({ linear(4, 8), linear(8, 3), mul(8, 3, 0, 1, 2), linear(8, 3) })), ErrorCode::ShapeMismatch, "mul second input",
        "mul with a second input of a third size");

    const auto patched = [&built](auto change) {
        auto copy = built;
        auto header = read_layer_header<edgeist::BinaryHeaderV3>(copy, 3);
        change(header);
        write_layer_header(copy, 3, header);
        return validate(copy);
    };
    EXPECT_OK(patched([](edgeist::BinaryHeaderV3&) {}));
    expect_status(patched([](edgeist::BinaryHeaderV3& h) { h.dimensionInput2X = 4; }), ErrorCode::ShapeMismatch, "add needs two inputs",
        "add with inputs of different size");
    expect_status(patched([](edgeist::BinaryHeaderV3& h) { h.channels = 3; }), ErrorCode::ShapeMismatch, "multiple of its channels",
        "channels that do not divide the elements");
    expect_status(patched([](edgeist::BinaryHeaderV3& h) { h.channels = 0; }), ErrorCode::ShapeMismatch, "multiple of its channels", "zero channels");
    expect_status(patched([](edgeist::BinaryHeaderV3& h) { h.dimensionInputX = 0; }), ErrorCode::ShapeMismatch, "multiple of its channels", "no elements");
    expect_status(patched([](edgeist::BinaryHeaderV3& h) { h.dimensionInput2X = 0; }), ErrorCode::ShapeMismatch, "second input", "empty second input");
    expect_status(patched([](edgeist::BinaryHeaderV3& h) { h.activation = 7; }), ErrorCode::InvalidModel, "unknown fused activation", "activation 7");
    expect_status(patched([](edgeist::BinaryHeaderV3& h) { h.reserved = 1; }), ErrorCode::InvalidModel, "reserved", "reserved byte");
    expect_status(patched([](edgeist::BinaryHeaderV3& h) { h.predecessorNr = 1; }), ErrorCode::InvalidModel, "exactly two predecessors",
        "add with one predecessor");
    expect_status(patched([](edgeist::BinaryHeaderV3& h) { h.predecessorNr = 0; }), ErrorCode::InvalidModel, "exactly two predecessors",
        "add without a table");
    expect_status(patched([](edgeist::BinaryHeaderV3& h) { h.quant.weightScaleCount = 1; }), ErrorCode::InvalidModel, "without weights",
        "weight scales on add");
    // Both inputs must have the size of the outputs they read.
    expect_status(validate(layout3({ linear(4, 8), relu(8), linear(8, 6), add(8, 0, 2), linear(8, 3) })), ErrorCode::ShapeMismatch,
        "output of its predecessor", "second input of another size");
    expect_status(validate(layout3({ linear(4, 6), relu(6), linear(6, 8), add(8, 0, 2), linear(8, 3) })), ErrorCode::ShapeMismatch,
        "output of its predecessor", "first input of another size");
    expect_status(validate(layout3({ linear(4, 8), relu(8), linear(8, 8), add(8, 0, 3), linear(8, 3) })), ErrorCode::InvalidModel,
        "current or future layer", "add that reads itself");
    expect_status(validate(layout3({ linear(4, 8), relu(8), linear(8, 8), add(8, 0, 2).after({ 0, 2, 1 }), linear(8, 3) })), ErrorCode::InvalidModel,
        "exactly two predecessors", "add with three predecessors");
    expect_status(validate(layout3({ add(4, 0, 0), linear(4, 3) })), ErrorCode::InvalidModel, "cannot be a binary layer", "add as the first layer");
    // The ids do not exist in layout 2.
    for (const auto id : { LayerId::Add, LayerId::Mul, LayerId::LSTM, LayerId::GRU }) {
        auto old = build_model({ linear(4, 8), relu(8), linear(8, 3) }, options_for(kFormatLayout2));
        auto header = read_layer_header<edgeist::UnaryHeader>(old, 1);
        header.id = static_cast<std::uint8_t>(id);
        write_layer_header(old, 1, header);
        expect_status(validate(old), ErrorCode::UnsupportedLayer, "unsupported layer id", "layout-3 id in a layout-2 model");
    }
}

void test_layout3_recurrent_headers()
{
    // Stacked recurrent layers: all but the last return the whole sequence.
    const auto built = layout3({ lstm(3, 5, 7).sequences(), gru(5, 4, 7).sequences().quant(0.5F), gru(4, 6, 7).as_frozen().bias_as(DataEncodingId::Float32),
                                   linear(6, 2) },
        DataEncodingId::Float16);
    ModelInfo info;
    EXPECT_OK(validate(built, &info));
    EXPECT_TRUE(same_shape(info.input, edgeist::TensorShape { 7, 1, 3 })); // channelsIn = T, dimensionInputX = I
    const auto& first = info.layers[0];
    EXPECT_TRUE(first.id == LayerId::LSTM && first.return_sequences);
    EXPECT_EQ(first.header_bytes, sizeof(edgeist::RecurrentHeaderV3));
    EXPECT_EQ(first.input_size, 3U);
    EXPECT_EQ(first.hidden_size, 5U);
    EXPECT_EQ(first.time_steps, 7U);
    EXPECT_TRUE(same_shape(first.input, edgeist::TensorShape { 7, 1, 3 }) && same_shape(first.output, edgeist::TensorShape { 7, 1, 5 }));
    EXPECT_EQ(first.weights_trainable, 4U * 5U * (3U + 5U)); // G*H*(I+H)
    EXPECT_EQ(first.bias_trainable, 2U * 4U * 5U); // 2*G*H
    EXPECT_EQ(first.weights_frozen + first.bias_frozen, 0U);
    EXPECT_EQ(first.offsets.weightsTrainableOffset, 0U);
    EXPECT_EQ(first.offsets.biasTrainableOffset, 160U * 2U);
    EXPECT_EQ(first.training_parameter_elements(), 200U);
    EXPECT_TRUE(first.has_trainable_params());
    const auto& second = info.layers[1];
    EXPECT_TRUE(second.id == LayerId::GRU && second.return_sequences);
    EXPECT_EQ(second.weights_trainable, 3U * 4U * (5U + 4U));
    EXPECT_EQ(second.bias_trainable, 2U * 3U * 4U);
    EXPECT_EQ(second.output_scale, 0.5F);
    EXPECT_TRUE(same_shape(second.output, edgeist::TensorShape { 7, 1, 4 }));
    const auto& third = info.layers[2];
    EXPECT_TRUE(third.id == LayerId::GRU && !third.return_sequences);
    EXPECT_TRUE(same_shape(third.input, edgeist::TensorShape { 7, 1, 4 }) && same_shape(third.output, edgeist::TensorShape { 1, 1, 6 })); // last step
    EXPECT_EQ(third.weights_frozen, 3U * 6U * (4U + 6U));
    EXPECT_EQ(third.bias_frozen, 2U * 3U * 6U);
    EXPECT_EQ(third.weights_trainable + third.bias_trainable, 0U);
    EXPECT_TRUE(third.data_encoding == DataEncodingId::Float16 && third.bias_encoding == DataEncodingId::Float32);
    const std::size_t tail = sizeof(edgeist::RecurrentHeaderV3) + sizeof(std::uint16_t);
    EXPECT_EQ(third.offsets.weightsFrozenOffset, tail);
    EXPECT_EQ(third.offsets.biasFrozenOffset, tail + 180U * 2U);
    EXPECT_EQ(third.next_file_offset - third.file_offset, tail + 180U * 2U + 36U * sizeof(float));
    EXPECT_EQ(info.layers[3].input.width, 6U);
    EXPECT_EQ(edgeist::recurrent_gate_count(LayerId::LSTM), 4U);
    EXPECT_EQ(edgeist::recurrent_gate_count(LayerId::GRU), 3U);
    EXPECT_EQ(edgeist::recurrent_gate_count(LayerId::Linear), 0U);
    EXPECT_TRUE(edgeist::layer_is_recurrent(LayerId::LSTM) && edgeist::layer_is_recurrent(LayerId::GRU) && !edgeist::layer_is_recurrent(LayerId::Add));
    EXPECT_TRUE(edgeist::layer_name(LayerId::LSTM) == "LSTM" && edgeist::layer_name(LayerId::GRU) == "GRU");

    // Weight block: W_ih (G*H rows of I values) and then W_hh (G*H rows of H values); bias block: b_ih, then b_hh.
    const auto lstm_weights = exact_params(160, 1);
    const auto lstm_bias = exact_params(40, 2);
    const auto fp16_at = [&built](std::size_t index) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, built.trainable.data() + index * sizeof(bits), sizeof(bits));
        return edgeist::float16_bits_to_float32(bits);
    };
    EXPECT_EQ(fp16_at(0), lstm_weights[0]); // W_ih[0][0]
    EXPECT_EQ(fp16_at(4U * 5U * 3U), lstm_weights[60]); // W_hh[0][0] follows the 20 rows of W_ih
    EXPECT_EQ(fp16_at(160), lstm_bias[0]); // b_ih[0]
    EXPECT_EQ(fp16_at(160U + 20U), lstm_bias[20]); // b_hh[0]

    const auto patched = [&built](std::size_t index, auto change) {
        auto copy = built;
        auto header = read_layer_header<edgeist::RecurrentHeaderV3>(copy, index);
        change(header);
        write_layer_header(copy, index, header);
        return validate(copy);
    };
    EXPECT_OK(patched(0, [](edgeist::RecurrentHeaderV3&) {}));
    expect_status(patched(0, [](edgeist::RecurrentHeaderV3& h) { h.weightsAmountTrainable -= 1U; }), ErrorCode::ShapeMismatch, "G*H*(I+H)",
        "one weight too few");
    expect_status(patched(0, [](edgeist::RecurrentHeaderV3& h) { h.id = static_cast<std::uint8_t>(LayerId::GRU); }), ErrorCode::ShapeMismatch,
        "G*H*(I+H)", "LSTM blocks under a GRU id");
    expect_status(patched(1, [](edgeist::RecurrentHeaderV3& h) { h.id = static_cast<std::uint8_t>(LayerId::LSTM); }), ErrorCode::ShapeMismatch,
        "G*H*(I+H)", "GRU blocks under an LSTM id");
    expect_status(patched(0, [](edgeist::RecurrentHeaderV3& h) { h.biasAmountTrainable += 1U; }), ErrorCode::ShapeMismatch, "2*G*H", "one bias too many");
    expect_status(patched(0, [](edgeist::RecurrentHeaderV3& h) { h.biasAmountTrainable = 20; }), ErrorCode::ShapeMismatch, "2*G*H",
        "a single bias vector");
    expect_status(patched(0, [](edgeist::RecurrentHeaderV3& h) { h.hiddenSize = 0; }), ErrorCode::ShapeMismatch, "non-zero", "no hidden units");
    expect_status(patched(0, [](edgeist::RecurrentHeaderV3& h) { h.inputSize = 0; }), ErrorCode::ShapeMismatch, "non-zero", "no input features");
    expect_status(patched(0, [](edgeist::RecurrentHeaderV3& h) { h.timeSteps = 0; }), ErrorCode::ShapeMismatch, "non-zero", "no time steps");
    expect_status(patched(0, [](edgeist::RecurrentHeaderV3& h) { h.flags = 0x02; }), ErrorCode::InvalidModel, "flag bits", "unknown flag");
    expect_status(patched(0, [](edgeist::RecurrentHeaderV3& h) { h.flags = 0x81; }), ErrorCode::InvalidModel, "flag bits", "unknown flag next to bit 0");
    expect_status(patched(0, [](edgeist::RecurrentHeaderV3& h) { h.reserved = 9; }), ErrorCode::InvalidModel, "reserved", "reserved byte");
    expect_status(patched(0, [](edgeist::RecurrentHeaderV3& h) { h.dataEncoding = static_cast<std::uint8_t>(DataEncodingId::Float64); }),
        ErrorCode::UnsupportedDataEncoding, "recurrent parameter encoding", "float64 weights");
    expect_status(patched(0, [](edgeist::RecurrentHeaderV3& h) { h.biasEncoding = 77; }), ErrorCode::UnsupportedDataEncoding, "bias encoding",
        "unknown bias encoding");
    // Returning the last step only changes the output size, which the next layer must match.
    expect_status(patched(0, [](edgeist::RecurrentHeaderV3& h) { h.flags = 0; }), ErrorCode::ShapeMismatch, "output of its predecessor",
        "second layer that expects the sequence");
    expect_status(patched(0, [](edgeist::RecurrentHeaderV3& h) { h.timeSteps = 8; }), ErrorCode::ShapeMismatch, "model input", "model input of 7 steps");
    expect_status(patched(0, [](edgeist::RecurrentHeaderV3& h) { h.offsets.biasTrainableOffset += 400U; }), ErrorCode::OutOfBounds,
        "trainable bias block", "bias block outside the trainable image");
    expect_status(patched(2, [](edgeist::RecurrentHeaderV3& h) { h.offsets.biasFrozenOffset += 1U; }), ErrorCode::OutOfBounds,
        "frozen bias block outside layer blob", "frozen bias past the layer");
    expect_status(patched(2, [](edgeist::RecurrentHeaderV3& h) { h.offsets.weightsFrozenOffset += 200U; }), ErrorCode::OutOfBounds,
        "frozen weight block outside layer blob", "frozen weights past the layer");
    expect_status(patched(2, [](edgeist::RecurrentHeaderV3& h) { h.offsets.biasFrozenOffset = 4; }), ErrorCode::OutOfBounds, "overlaps the layer header",
        "frozen bias inside the header");
    expect_status(patched(0, [](edgeist::RecurrentHeaderV3& h) { h.quant.weightScaleCount = 5; }), ErrorCode::InvalidModel, "weight scale count",
        "per-unit scales on a recurrent layer");
    // One scale for all weights is allowed.
    EXPECT_OK(validate(layout3({ gru(2, 3, 4).scales({ 0.25F }), linear(3, 2) }, DataEncodingId::Int8), &info));
    EXPECT_EQ(info.layers[0].weight_scale_count, 1U);
    // The largest sizes do not overflow the checks: 4 * 65535 * 131070 weights are far more than the 32-bit amounts can announce.
    expect_status(patched(0, [](edgeist::RecurrentHeaderV3& h) {
        h.inputSize = 65535;
        h.hiddenSize = 65535;
    }),
        ErrorCode::ShapeMismatch, "G*H*(I+H)", "largest sizes");
}

void test_fused_activation_and_encoding_fields()
{
    for (std::uint8_t raw = 0; raw <= 6; ++raw) {
        const auto kind = static_cast<ActivationKind>(raw);
        ModelInfo info;
        EXPECT_OK(validate(layout3({ linear(4, 6).fused(kind), conv2d(1, 2, 2, 3, 1, 0, 1).fused(kind), linear(12, 2) }), &info));
        EXPECT_TRUE(info.layers[0].activation == kind && info.layers[1].activation == kind && info.layers[2].activation == ActivationKind::None);
    }
    auto built = layout3({ linear(4, 6), conv2d(1, 2, 2, 3, 1, 0, 1), linear(12, 2) });
    for (const std::uint8_t raw : { std::uint8_t { 7 }, std::uint8_t { 8 }, std::uint8_t { 255 } }) {
        auto broken = built;
        auto linear_header = read_layer_header<edgeist::LinearHeaderV3>(broken, 0);
        linear_header.activation = raw;
        write_layer_header(broken, 0, linear_header);
        expect_status(validate(broken), ErrorCode::InvalidModel, "unknown fused activation", "linear activation " + std::to_string(raw));
        broken = built;
        auto conv_header = read_layer_header<edgeist::Conv2dHeaderV3>(broken, 1);
        conv_header.activation = raw;
        write_layer_header(broken, 1, conv_header);
        expect_status(validate(broken), ErrorCode::InvalidModel, "unknown fused activation", "conv activation " + std::to_string(raw));
    }
    // biasEncoding: int8, fp16 or fp32, whatever the weights use.
    for (const auto weights : kEncodings) {
        for (const auto bias : kEncodings) {
            ModelInfo info;
            const auto model = layout3({ linear(4, 6).bias_as(bias), conv2d(1, 2, 2, 3, 1, 0, 1).bias_as(bias), linear(12, 2) }, weights);
            EXPECT_OK(validate(model, &info));
            EXPECT_TRUE(info.layers[0].data_encoding == weights && info.layers[0].bias_encoding == bias);
            EXPECT_TRUE(info.layers[1].data_encoding == weights && info.layers[1].bias_encoding == bias);
            EXPECT_TRUE(info.layers[2].bias_encoding == weights);
            const auto weight_bytes = edgeist::data_encoding_bytes(weights);
            const auto bias_bytes = edgeist::data_encoding_bytes(bias);
            EXPECT_EQ(info.layers[1].offsets.weightsTrainableOffset, 24U * weight_bytes + 6U * bias_bytes);
            EXPECT_EQ(info.trainable_bytes, (24U + 2U + 24U + 2U) * weight_bytes + (6U + 2U) * bias_bytes);
        }
    }
    for (const auto unsupported : { DataEncodingId::Float64, DataEncodingId::Int32, DataEncodingId::Int64, static_cast<DataEncodingId>(6) }) {
        auto broken = built;
        auto header = read_layer_header<edgeist::LinearHeaderV3>(broken, 0);
        header.biasEncoding = static_cast<std::uint8_t>(unsupported);
        write_layer_header(broken, 0, header);
        expect_status(validate(broken), ErrorCode::UnsupportedDataEncoding, "bias encoding", "unsupported bias encoding");
        broken = built;
        header = read_layer_header<edgeist::LinearHeaderV3>(broken, 0);
        header.dataEncoding = static_cast<std::uint8_t>(unsupported);
        write_layer_header(broken, 0, header);
        EXPECT_CODE(validate(broken), ErrorCode::UnsupportedDataEncoding);
    }
    // A float32 bias needs four bytes per value in the trainable image.
    auto short_image = layout3({ linear(4, 6).bias_as(DataEncodingId::Float32) }, DataEncodingId::Int8);
    EXPECT_OK(validate(short_image));
    short_image.trainable.resize(short_image.trainable.size() - 1U);
    expect_status(validate(short_image), ErrorCode::OutOfBounds, "trainable bias block", "truncated float bias");
}

void test_quantisation_trailer()
{
    const auto built = layout3({ linear(4, 5).quant(0.25F, 3).scales({ 0.5F, 0.25F, 0.125F, 1.0F, 2.0F }), linear(5, 2) });
    ModelInfo info;
    EXPECT_OK(validate(built, &info));
    constexpr std::uint32_t scales_offset = sizeof(edgeist::LinearHeaderV3) + sizeof(std::uint16_t);
    EXPECT_EQ(info.layers[0].weight_scales_offset, scales_offset);
    EXPECT_EQ(info.layers[0].next_file_offset - info.layers[0].file_offset, scales_offset + 5U * sizeof(float));

    const auto patched = [&built](auto change) {
        auto copy = built;
        auto header = read_layer_header<edgeist::LinearHeaderV3>(copy, 0);
        change(header.quant);
        write_layer_header(copy, 0, header);
        return validate(copy);
    };
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    EXPECT_OK(patched([](edgeist::TensorQuant&) {}));
    EXPECT_OK(patched([](edgeist::TensorQuant& q) { q.outputZeroPoint = -128; }));
    EXPECT_OK(patched([](edgeist::TensorQuant& q) { q.outputZeroPoint = 127; }));
    EXPECT_OK(patched([](edgeist::TensorQuant& q) { q.weightScaleCount = 1; })); // per layer: the first scale
    EXPECT_OK(patched([](edgeist::TensorQuant& q) {
        q.weightScaleCount = 0;
        q.weightScalesOffset = 0xFFFFFFFFU; // not looked at without scales
    }));
    expect_status(patched([](edgeist::TensorQuant& q) { q.outputScale = -1.0F; }), ErrorCode::InvalidModel, "output scale", "negative scale");
    expect_status(patched([nan](edgeist::TensorQuant& q) { q.outputScale = nan; }), ErrorCode::InvalidModel, "output scale", "NaN scale");
    expect_status(patched([inf](edgeist::TensorQuant& q) { q.outputScale = inf; }), ErrorCode::InvalidModel, "output scale", "infinite scale");
    expect_status(patched([](edgeist::TensorQuant& q) { q.outputZeroPoint = 128; }), ErrorCode::InvalidModel, "output zero point", "zero point 128");
    expect_status(patched([](edgeist::TensorQuant& q) { q.outputZeroPoint = -129; }), ErrorCode::InvalidModel, "output zero point", "zero point -129");
    expect_status(patched([](edgeist::TensorQuant& q) { q.outputScale = 0.0F; }), ErrorCode::InvalidModel, "output zero point",
        "zero point without a scale");
    for (const std::uint16_t count : { std::uint16_t { 2 }, std::uint16_t { 4 }, std::uint16_t { 6 }, std::uint16_t { 20 }, std::uint16_t { 65535 } }) {
        expect_status(patched([count](edgeist::TensorQuant& q) { q.weightScaleCount = count; }), ErrorCode::InvalidModel, "weight scale count",
            std::to_string(count) + " scales for five outputs");
    }
    expect_status(patched([](edgeist::TensorQuant& q) { q.weightScalesOffset += 1U; }), ErrorCode::OutOfBounds, "weight scales outside layer blob",
        "scales that leave the layer");
    expect_status(patched([](edgeist::TensorQuant& q) { q.weightScalesOffset = 0xFFFFFFF0U; }), ErrorCode::OutOfBounds,
        "weight scales outside layer blob", "scales far outside");
    expect_status(patched([](edgeist::TensorQuant& q) {
        q.weightScaleCount = 1;
        q.weightScalesOffset = scales_offset - 1U;
    }),
        ErrorCode::OutOfBounds, "overlap the layer header", "scales inside the predecessor table");
    expect_status(patched([](edgeist::TensorQuant& q) {
        q.weightScaleCount = 1;
        q.weightScalesOffset = 0;
    }),
        ErrorCode::OutOfBounds, "overlap the layer header", "scales inside the header");
    // The values themselves: positive and finite.
    for (const float bad : { 0.0F, -0.5F, nan, inf }) {
        auto copy = built;
        std::memcpy(copy.model.data() + copy.layer_offsets[0] + scales_offset + 2U * sizeof(float), &bad, sizeof(bad));
        expect_status(validate(copy), ErrorCode::InvalidModel, "weight scales must be positive", "weight scale " + std::to_string(bad));
    }
    // Layout 2 has no trailer: nothing is specified.
    EXPECT_OK(validate(build_model({ linear(4, 5), linear(5, 2) }, options_for(kFormatLayout2)), &info));
    EXPECT_TRUE(info.layers[0].output_scale == 0.0F && info.layers[0].output_zero_point == 0 && info.layers[0].weight_scale_count == 0U);
}

// --- Predecessor table ---------------------------------------------------------------------------

void test_predecessor_tables()
{
    const std::vector<LayerSpec> chain { linear(4, 6), relu(6), linear(6, 6), relu(6), linear(6, 3) };
    ModelInfo info;
    // Written, omitted, and both mixed: always the same chain.
    for (const auto layout : { kFormatLayout2, kFormatLayout3 }) {
        auto mixed = chain;
        mixed[1] = mixed[1].without_table();
        mixed[3] = mixed[3].after({ 2 });
        for (const auto& built : { build_model(chain, options_for(layout, DataEncodingId::Float32, true)),
                 build_model(chain, options_for(layout, DataEncodingId::Float32, false)), build_model(mixed, options_for(layout)) }) {
            EXPECT_OK(validate(built, &info));
            for (std::size_t i = 0; i < info.layers.size(); ++i) {
                EXPECT_EQ(info.layers[i].predecessors[0], i == 0U ? kPredecessorModelInput : static_cast<std::uint16_t>(i - 1U));
                EXPECT_EQ(info.layers[i].predecessors[1], kPredecessorNone);
            }
        }
        EXPECT_OK(validate(build_model(mixed, options_for(layout)), &info));
        EXPECT_EQ(info.layers[0].predecessor_count, 1U);
        EXPECT_EQ(info.layers[1].predecessor_count, 0U);
    }

    // A layer may read any earlier layer; the sizes are checked along the table, not along the file order.
    const std::vector<LayerSpec> skip { linear(4, 6), relu(6), linear(6, 5), relu(6).after({ 1 }), linear(6, 3) };
    for (const auto layout : { kFormatLayout2, kFormatLayout3 }) {
        EXPECT_OK(validate(build_model(skip, options_for(layout)), &info));
        EXPECT_EQ(info.layers[3].predecessors[0], 1U);
        EXPECT_EQ(info.layers[4].predecessors[0], 3U);
        // The same layers as a chain: layer 3 would read the five values of layer 2.
        auto as_chain = skip;
        as_chain[3] = relu(6);
        expect_status(validate(build_model(as_chain, options_for(layout))), ErrorCode::ShapeMismatch, "output of its predecessor",
            "chain with a size step");
        auto wrong_source = skip;
        wrong_source[3] = relu(6).after({ 2 });
        expect_status(validate(build_model(wrong_source, options_for(layout))), ErrorCode::ShapeMismatch, "output of its predecessor",
            "predecessor of another size");
        // An entry names an earlier layer.
        for (const std::uint16_t bad : { std::uint16_t { 3 }, std::uint16_t { 4 }, std::uint16_t { 5 }, std::uint16_t { 0xFFFF } }) {
            auto forward = skip;
            forward[3] = relu(6).after({ bad });
            expect_status(validate(build_model(forward, options_for(layout))), ErrorCode::InvalidModel, "current or future layer",
                "predecessor " + std::to_string(bad) + " of layer 3");
        }
    }

    // Layer 0 reads the model input; its entry is 0. Layout 2 never looked at the entry and still does not.
    auto first_entry = chain;
    first_entry[0] = linear(4, 6).after({ 7 });
    EXPECT_OK(validate(build_model(first_entry, options_for(kFormatLayout2)), &info));
    EXPECT_EQ(info.layers[0].predecessors[0], kPredecessorModelInput);
    expect_status(validate(build_model(first_entry, options_for(kFormatLayout3))), ErrorCode::InvalidModel, "first layer must be 0",
        "entry 7 for the first layer");
    // One entry per input. Layout 2 accepted longer tables and still does; its first entry counts.
    auto two_entries = chain;
    two_entries[2] = linear(6, 6).after({ 1, 0 });
    EXPECT_OK(validate(build_model(two_entries, options_for(kFormatLayout2)), &info));
    EXPECT_EQ(info.layers[2].predecessor_count, 2U);
    EXPECT_EQ(info.layers[2].predecessors[0], 1U);
    EXPECT_EQ(info.layers[2].predecessors[1], kPredecessorNone);
    expect_status(validate(build_model(two_entries, options_for(kFormatLayout3))), ErrorCode::InvalidModel, "at most one predecessor",
        "two entries for a layer with one input");

    // The table has to fit into the bytes of its layer.
    for (const auto layout : { kFormatLayout2, kFormatLayout3 }) {
        auto built = build_model(chain, options_for(layout, DataEncodingId::Float32, false));
        const auto offset = built.layer_offsets[1] + (layout == kFormatLayout3 ? offsetof(edgeist::UnaryHeaderV3, predecessorNr) : offsetof(edgeist::UnaryHeader, predecessorNr));
        built.model[offset] = std::byte { 1 }; // announces an entry that the layer has no room for
        expect_status(validate(built), ErrorCode::InvalidModel, "predecessor table is truncated", "table without bytes");
        auto last = build_model(chain, options_for(layout));
        last.model.resize(last.model.size() - 1U); // the table of the last layer ends with the image
        EXPECT_TRUE(!validate(last).ok());
    }
}

// --- Limits ----------------------------------------------------------------------------------------

void test_more_than_256_layers()
{
    // 300 layers need the 16-bit layer number of layout 3.
    std::vector<LayerSpec> spec { linear(4, 6) };
    while (spec.size() < 299U) {
        spec.push_back(spec.size() % 2U == 1U ? tanh_layer(6) : relu(6));
    }
    spec.push_back(linear(6, 3));
    const auto built = build_model(spec);
    ModelInfo info;
    EXPECT_OK(validate(built, &info));
    EXPECT_EQ(info.layers.size(), 300U);
    EXPECT_EQ(info.header.layerNrs, 300U);
    EXPECT_EQ(info.layers[299].layer_nr, 299U);
    EXPECT_EQ(info.layers[299].predecessors[0], 298U);
    EXPECT_EQ(info.layers[257].predecessors[0], 256U);
    EXPECT_EQ(read_layer_header<edgeist::UnaryHeaderV3>(built, 298).layerNr, 298U);

    // And the runtime executes them: tanh and relu in turn, then the last Linear.
    const auto output = run_inference(built, DataEncodingId::Float32, 1);
    std::vector<float> expected(6, 0.0F);
    const auto input = exact_inputs(4, 0);
    const auto first_weights = exact_params(24, 1);
    const auto first_bias = exact_params(6, 2);
    EXPECT_OK(edgeist::layers::LinearLayer::forward(
        edgeist::ConstTypedTensorView { edgeist::ConstByteSpan(reinterpret_cast<const std::byte*>(input.data()), 16), edgeist::NumericDataType::Float32, 4, 1.0F },
        edgeist::ConstTypedTensorView { edgeist::ConstByteSpan(reinterpret_cast<const std::byte*>(first_weights.data()), 96), edgeist::NumericDataType::Float32, 24, 1.0F },
        edgeist::ConstTypedTensorView { edgeist::ConstByteSpan(reinterpret_cast<const std::byte*>(first_bias.data()), 24), edgeist::NumericDataType::Float32, 6, 1.0F },
        edgeist::MutableTypedTensorView { edgeist::ByteSpan(reinterpret_cast<std::byte*>(expected.data()), 24), edgeist::NumericDataType::Float32, 6, 1.0F },
        4, 6));
    for (std::size_t i = 1; i < 299U; ++i) {
        for (auto& value : expected) {
            value = i % 2U == 1U ? edgeist::activations::tanh(value) : edgeist::activations::relu(value);
        }
    }
    const auto last_weights = exact_params(18, 3);
    const auto last_bias = exact_params(3, 4);
    for (std::size_t out = 0; out < 3U; ++out) {
        float acc = last_bias[out];
        for (std::size_t in = 0; in < 6U; ++in) {
            acc += expected[in] * last_weights[out * 6U + in];
        }
        EXPECT_EQ(bits_of(output[out]), bits_of(acc));
    }
#if EDGEIST_ENABLE_TRAINING
    TrainSetup setup;
    setup.spec = spec;
    setup.loss = edgeist::LossKind::MeanSquaredError;
    setup.targets = TargetMode::Regression;
    setup.samples = 2;
    const auto trained = run_single_device_training(setup);
    EXPECT_EQ(trained.losses.size(), 2U);
    EXPECT_TRUE(std::isfinite(trained.losses[1]));
#endif

    // Layout 2 ends at 256 layers: its layer number is one byte.
    std::vector<LayerSpec> relus(256, relu(4));
    EXPECT_OK(validate(build_model(relus, options_for(kFormatLayout2)), &info));
    EXPECT_EQ(info.layers.size(), 256U);
    relus.push_back(relu(4));
    expect_status(validate(build_model(relus, options_for(kFormatLayout2))), ErrorCode::InvalidModel, "invalid layer count", "257 layers in layout 2");
    EXPECT_OK(validate(build_model(relus, options_for(kFormatLayout3)), &info));
    EXPECT_EQ(info.layers.size(), 257U);

    // Layout 3 ends at kMaxLayerCount.
    relus.assign(edgeist::kMaxLayerCount, relu(2));
    const auto largest = build_model(relus, options_for(kFormatLayout3, DataEncodingId::Float32, false));
    EXPECT_OK(validate(largest, &info));
    EXPECT_EQ(info.layers.size(), 4096U);
    EXPECT_EQ(info.layers.back().layer_nr, 4095U);
    relus.push_back(relu(2));
    expect_status(validate(build_model(relus, options_for(kFormatLayout3, DataEncodingId::Float32, false))), ErrorCode::InvalidModel,
        "invalid layer count", "4097 layers");
    auto none = largest;
    edgeist::ModelHeaderV3 header {};
    std::memcpy(&header, none.model.data(), sizeof(header));
    header.layerNrs = 0;
    std::memcpy(none.model.data(), &header, sizeof(header));
    expect_status(validate(none), ErrorCode::InvalidModel, "invalid layer count", "no layers");
}

// --- Damaged images ----------------------------------------------------------------------------------

// Models that together contain every header type of a layout, tables, scales and frozen blocks.
auto models_with_every_header(std::uint8_t layout) -> std::vector<BuiltModel>
{
    std::vector<BuiltModel> models;
    for (const auto& net : existing_nets()) {
        models.push_back(build_model(net.spec, options_for(layout, DataEncodingId::Float32)));
    }
    models.push_back(build_model(existing_nets().front().spec, options_for(layout, DataEncodingId::Int8, false)));
    if (layout >= kFormatLayout3) {
        BuildOptions quantised = options_for(layout, DataEncodingId::Int8);
        quantised.input_scale = 0.125F;
        quantised.input_zero_point = -5;
        models.push_back(build_model({ conv2d(4, 4, 3, 3, 3, 1, 1).grouped(4).fused(ActivationKind::ReLU6).scales({ 0.5F, 0.25F, 0.125F, 1.0F }).quant(0.25F, 2),
                                         flatten(36), linear(36, 8).fused(ActivationKind::HardSwish).bias_as(DataEncodingId::Float32).scales({ 0.5F }),
                                         linear(8, 8).as_frozen().quant(0.5F, -1), add(8, 2, 3, 2).fused(ActivationKind::ReLU).quant(0.5F), softmax(8) },
            quantised));
        models.push_back(layout3({ lstm(3, 4, 5).sequences(), gru(4, 3, 5).as_frozen().scales({ 0.5F }), linear(3, 4), linear(4, 4),
                                     mul(4, 4, 2, 3, 2), linear(4, 2) },
            DataEncodingId::Float16));
    }
    return models;
}

void test_truncated_images_are_rejected()
{
    for (const auto layout : { kFormatLayout2, kFormatLayout3 }) {
        for (const auto& built : models_with_every_header(layout)) {
            EXPECT_OK(validate(built));
            // Every proper prefix of the model image is invalid, and reading it stays inside the prefix.
            std::size_t accepted = 0;
            for (std::size_t length = 0; length < built.model.size(); ++length) {
                const std::vector<std::byte> prefix(built.model.begin(), built.model.begin() + static_cast<std::ptrdiff_t>(length));
                accepted += validate_bytes(prefix, built.trainable).ok() ? 1U : 0U;
            }
            EXPECT_EQ(accepted, 0U);
            // The same for the trainable image, when the model has one.
            accepted = 0;
            for (std::size_t length = 0; length < built.trainable.size(); ++length) {
                const std::vector<std::byte> prefix(built.trainable.begin(), built.trainable.begin() + static_cast<std::ptrdiff_t>(length));
                accepted += validate_bytes(built.model, prefix).ok() ? 1U : 0U;
            }
            EXPECT_EQ(accepted, 0U);
            // Extra bytes at the end belong to the last layer and do no harm.
            auto longer = built.model;
            longer.resize(longer.size() + 5U);
            EXPECT_OK(validate_bytes(longer, built.trainable));
        }
    }
    EXPECT_CODE(edgeist::validate_model(edgeist::ConstByteSpan(), edgeist::ConstByteSpan()), ErrorCode::NullPointer);
}

void test_damaged_bytes_never_read_outside_the_image()
{
    // Every byte of every header, table and trailer set to a few other values: the reader
    // may accept or reject the result, but it must not read outside the image or run into
    // undefined behaviour (this test is for the asan and ubsan presets).
    std::size_t accepted = 0;
    std::size_t rejected = 0;
    for (const auto layout : { kFormatLayout2, kFormatLayout3 }) {
        for (const auto& built : models_with_every_header(layout)) {
            for (std::size_t i = 0; i < built.model.size(); ++i) {
                const auto original = std::to_integer<std::uint8_t>(built.model[i]);
                for (const std::uint8_t value : { std::uint8_t { 0x00 }, std::uint8_t { 0xFF }, static_cast<std::uint8_t>(original ^ 0x01U),
                         static_cast<std::uint8_t>(original ^ 0x80U), static_cast<std::uint8_t>(original + 1U) }) {
                    if (value == original) {
                        continue;
                    }
                    auto damaged = built.model;
                    damaged[i] = std::byte { value };
                    ModelInfo info;
                    if (validate_bytes(damaged, built.trainable, &info).ok()) {
                        ++accepted;
                        // What the reader accepted is consistent enough for the functions that work on a ModelInfo.
                        edgeist::MemoryReport report;
                        (void)edgeist::MemoryPlanner::estimate(info, inference_config(DataEncodingId::Float32), report);
                        edgeist::PartitionRange range;
                        range.last = info.layers.size();
                        std::size_t cursor = 0;
                        edgeist::ParameterBlock block;
                        while (edgeist::next_parameter_block(info, range, cursor, block)) {
                            EXPECT_TRUE(block.offset + block.bytes <= built.trainable.size());
                        }
                    } else {
                        ++rejected;
                    }
                }
            }
        }
    }
    // Most changes hit a checked field; some hit parameters, masks offsets or values without a constraint.
    EXPECT_TRUE(rejected > accepted);
    EXPECT_TRUE(accepted > 0U);
}

void test_inconsistent_headers_are_rejected()
{
    const auto built = layout3({ linear(4, 6), relu(6), conv2d(1, 2, 2, 3, 1, 0, 1), maxpool2d(2, 2, 3, 1, 1), dropout(12, 0.5F), linear(12, 3) });
    EXPECT_OK(validate(built));
    const auto with_linear = [&built](std::size_t index, auto change) {
        auto copy = built;
        auto header = read_layer_header<edgeist::LinearHeaderV3>(copy, index);
        change(header);
        write_layer_header(copy, index, header);
        return validate(copy);
    };
    expect_status(with_linear(0, [](edgeist::LinearHeaderV3& h) { h.layerNr = 1; }), ErrorCode::InvalidModel, "layerNr", "layer number 1 at position 0");
    expect_status(with_linear(5, [](edgeist::LinearHeaderV3& h) { h.layerNr = 0x0105; }), ErrorCode::InvalidModel, "layerNr",
        "layer number with a wrong high byte");
    expect_status(with_linear(0, [](edgeist::LinearHeaderV3& h) { h.id = 0; }), ErrorCode::UnsupportedLayer, "unsupported layer id", "id 0");
    expect_status(with_linear(0, [](edgeist::LinearHeaderV3& h) { h.id = 21; }), ErrorCode::UnsupportedLayer, "unsupported layer id", "id 21");
    expect_status(with_linear(0, [](edgeist::LinearHeaderV3& h) { h.dimensionOutputX = 5; }), ErrorCode::ShapeMismatch, "linear weight count",
        "output size without the weights for it");
    expect_status(with_linear(0, [](edgeist::LinearHeaderV3& h) { h.biasAmountTrainable = 5; }), ErrorCode::ShapeMismatch, "linear bias count",
        "one bias too few");
    expect_status(with_linear(0, [](edgeist::LinearHeaderV3& h) { h.dimensionInputX = 0; }), ErrorCode::ShapeMismatch, "linear input dimension",
        "no inputs");
    // The last layer: three float32 bias values follow its weights in the trainable image.
    expect_status(with_linear(5, [](edgeist::LinearHeaderV3& h) { h.offsets.weightsTrainableOffset += 16U; }), ErrorCode::OutOfBounds,
        "trainable weight block", "weights that leave the trainable image");
    expect_status(with_linear(5, [](edgeist::LinearHeaderV3& h) { h.offsets.biasTrainableOffset += 1U; }), ErrorCode::OutOfBounds,
        "trainable bias block", "bias that leaves the trainable image");
    expect_status(with_linear(0, [](edgeist::LinearHeaderV3& h) { h.offsets.pruningMaskOffset = 5000; }), ErrorCode::OutOfBounds, "pruning mask",
        "mask offset outside the layer");
    // A header that claims to be a larger type than its bytes hold.
    expect_status(with_linear(1, [](edgeist::LinearHeaderV3& h) { h.id = static_cast<std::uint8_t>(LayerId::Conv2d); }), ErrorCode::ShapeMismatch, "",
        "unary bytes read as a convolution");
    {
        auto copy = built;
        auto header = read_layer_header<edgeist::UnaryHeaderV3>(copy, 1);
        header.id = static_cast<std::uint8_t>(LayerId::Dropout); // 28 bytes where the layer has 24 + 2
        write_layer_header(copy, 1, header);
        expect_status(validate(copy), ErrorCode::InvalidModel, "layer header exceeds its byte range", "header longer than its layer");
        header = read_layer_header<edgeist::UnaryHeaderV3>(copy, 1);
        header.id = static_cast<std::uint8_t>(LayerId::ReLU);
        header.dimensionOutputX = 7;
        write_layer_header(copy, 1, header);
        expect_status(validate(copy), ErrorCode::ShapeMismatch, "unary layer input/output dimensions must match", "relu that changes the size");
    }
    {
        auto copy = built;
        auto header = read_layer_header<edgeist::DropoutHeaderV3>(copy, 4);
        header.dropoutRate = 1.0F;
        write_layer_header(copy, 4, header);
        expect_status(validate(copy), ErrorCode::ShapeMismatch, "dropout", "dropout rate 1");
        header.dropoutRate = std::numeric_limits<float>::quiet_NaN();
        write_layer_header(copy, 4, header);
        expect_status(validate(copy), ErrorCode::ShapeMismatch, "dropout", "dropout rate NaN");
    }
    {
        auto copy = built;
        auto header = read_layer_header<edgeist::MaxPool2dHeaderV3>(copy, 3);
        header.channelsOut = 3;
        write_layer_header(copy, 3, header);
        expect_status(validate(copy), ErrorCode::ShapeMismatch, "max pool", "pooling that changes the channels");
    }
    // Offset table.
    const auto with_offset = [&built](std::size_t index, std::uint32_t value) {
        auto copy = built;
        std::memcpy(copy.model.data() + sizeof(edgeist::ModelHeaderV3) + index * sizeof(std::uint32_t), &value, sizeof(value));
        return validate(copy);
    };
    expect_status(with_offset(2, built.layer_offsets[1]), ErrorCode::InvalidModel, "strictly increasing", "two layers at one offset");
    expect_status(with_offset(5, static_cast<std::uint32_t>(built.model.size())), ErrorCode::InvalidModel, "outside model image", "offset at the end");
    expect_status(with_offset(0, 10), ErrorCode::InvalidModel, "outside model image", "offset inside the header");
    EXPECT_TRUE(!with_offset(1, built.layer_offsets[1] + 1U).ok());
}

// --- What layout 3 allows and the runtime does not execute yet ------------------------------------------

void test_pending_features_are_rejected()
{
    // Nothing is pending at present: Mul layers, the last reserved feature, are executed
    // (tests/test_graph.cpp). require_executable_model() accepts such a model, and so do
    // init, the memory planner and the partition code.
    for (const auto& built : { layout3({ linear(4, 6), relu(6), linear(6, 6), mul(6, 6, 0, 2), linear(6, 3) }),
             layout3({ linear(4, 6), relu(6), linear(6, 2), mul(6, 2, 1, 2, 2).fused(ActivationKind::ReLU), linear(6, 3) }) }) {
        ModelInfo info;
        EXPECT_OK(validate(built, &info));
        EXPECT_OK(edgeist::pending::require_executable_model(info));
        const auto encoding = info.layers[0].data_encoding;
        EXPECT_OK(init_status(built, inference_config(encoding)));
        edgeist::MemoryReport report;
        EXPECT_OK(edgeist::MemoryPlanner::estimate(info, inference_config(encoding), report));
        edgeist::PartitionRange range;
        EXPECT_OK(edgeist::resolve_partition(info, edgeist::PartitionConfig {}, range));
#if EDGEIST_ENABLE_TRAINING
        for (const auto mode : { edgeist::RuntimeMode::FullTraining, edgeist::RuntimeMode::LastLayerTraining, edgeist::RuntimeMode::FrozenLayerTraining }) {
            auto config = inference_config(encoding);
            config.mode = mode;
            config.loss = edgeist::LossKind::MeanSquaredError;
            EXPECT_OK(init_status(built, config));
        }
#endif
    }

    // A model without any of the features passes every check, in both layouts and with or without tables.
    for (const auto& net : existing_nets()) {
        for (const auto layout : { kFormatLayout2, kFormatLayout3 }) {
            for (const bool tables : { true, false }) {
                ModelInfo info;
                EXPECT_OK(validate(build_model(net.spec, options_for(layout, DataEncodingId::Float32, tables)), &info));
                EXPECT_OK(edgeist::pending::require_executable_model(info));
            }
        }
    }
    ModelInfo info;
    // Quantisation stored in the model is not pending any more: scales, zero points and a float32
    // bias are executed (tests/test_quantisation.cpp; the rules are in model_requirements.hpp).
    BuildOptions with_input_scale;
    with_input_scale.input_scale = 1.0F / 255.0F;
    with_input_scale.input_zero_point = -128;
    with_input_scale.encoding = DataEncodingId::Int8;
    const auto int8_model = [](const std::vector<LayerSpec>& spec) { return layout3(spec, DataEncodingId::Int8); };
    const std::vector<std::pair<const char*, BuiltModel>> quantised {
        { "input scale", build_model({ linear(4, 6), relu(6), linear(6, 3) }, with_input_scale) },
        { "output scale", int8_model({ linear(4, 6), relu(6).quant(0.25F), linear(6, 3) }) },
        { "output scale and zero point", int8_model({ linear(4, 6), relu(6), linear(6, 3).quant(0.5F, -128) }) },
        { "weight scale per layer", int8_model({ linear(4, 6).scales({ 0.5F }).bias_as(DataEncodingId::Float32), relu(6), linear(6, 3) }) },
        { "weight scales per channel",
            int8_model({ conv2d(1, 2, 2, 2, 1, 0, 1).scales({ 0.5F, 0.25F }).bias_as(DataEncodingId::Float32), flatten(8), linear(8, 3) }) },
    };
    for (const auto& [name, built] : quantised) {
        EXPECT_OK(validate(built, &info));
        EXPECT_OK(edgeist::pending::require_executable_model(info));
        const auto status = init_status(built, inference_config(DataEncodingId::Int8));
        if (!status.ok()) {
            fail("a model with quantisation parameters is executed", __FILE__, __LINE__, std::string(name) + ": " + status_text(status));
        }
    }
    const auto float_bias = layout3({ linear(4, 6), relu(6), linear(6, 3).bias_as(DataEncodingId::Float32) }, DataEncodingId::Float16);
    EXPECT_OK(validate(float_bias, &info));
    EXPECT_OK(edgeist::pending::require_executable_model(info));
    EXPECT_OK(init_status(float_bias, inference_config(DataEncodingId::Float16)));

    // A fused activation is not pending: such a model is executed.
    const auto fused = layout3({ linear(4, 6).fused(ActivationKind::ReLU), linear(6, 3) });
    EXPECT_OK(validate(fused, &info));
    EXPECT_OK(edgeist::pending::require_executable_model(info));
    EXPECT_OK(init_status(fused, inference_config(DataEncodingId::Float32)));
    // Neither are Add layers and skip connections any more (tests/test_graph.cpp).
    const auto residual = layout3({ linear(4, 6), relu(6), linear(6, 6), add(6, 0, 2), linear(6, 3) });
    EXPECT_OK(validate(residual, &info));
    EXPECT_OK(edgeist::pending::require_executable_model(info));
    EXPECT_OK(init_status(residual, inference_config(DataEncodingId::Float32)));
    // Nor are LSTM and GRU layers (tests/test_recurrent.cpp).
    for (const auto& recurrent : { layout3({ lstm(3, 4, 5), linear(4, 2) }), layout3({ linear(6, 6), gru(2, 4, 3).sequences(), linear(12, 2) }) }) {
        EXPECT_OK(validate(recurrent, &info));
        EXPECT_OK(edgeist::pending::require_executable_model(info));
        EXPECT_OK(init_status(recurrent, inference_config(DataEncodingId::Float32)));
    }
}

// --- tools/validate_model.py ---------------------------------------------------------------------------

struct ToolRun {
    int exit_code { -1 };
    std::string output; // stdout and stderr
};

// Writes the images to temporary files and runs tools/validate_model.py --dump on them.
auto run_python_validator(const std::vector<std::byte>& model, const std::vector<std::byte>& trainable) -> ToolRun
{
    const std::string base = unique_temp_path("validate", "");
    const std::string model_path = base + "_model.bin";
    const std::string trainable_path = base + "_trainable.bin";
    const std::string output_path = base + "_out.txt";
    std::ofstream(model_path, std::ios::binary).write(reinterpret_cast<const char*>(model.data()), static_cast<std::streamsize>(model.size()));
    std::ofstream(trainable_path, std::ios::binary).write(reinterpret_cast<const char*>(trainable.data()), static_cast<std::streamsize>(trainable.size()));
    const std::string command = std::string("timeout " EDGEIST_PYTHON_TIMEOUT " \"") + EDGEIST_PYTHON_EXECUTABLE + "\" \"" + EDGEIST_TOOLS_DIR + "/validate_model.py\" --model \""
        + model_path + "\" --trainable \"" + trainable_path + "\" --dump > \"" + output_path + "\" 2>&1";
    ToolRun run;
    run.exit_code = std::system(command.c_str());
    std::ifstream in(output_path);
    std::stringstream buffer;
    buffer << in.rdbuf();
    run.output = buffer.str();
    std::remove(model_path.c_str());
    std::remove(trainable_path.c_str());
    std::remove(output_path.c_str());
    return run;
}

auto short_float(float value) -> std::string
{
    char text[32] {};
    std::snprintf(text, sizeof(text), "%.9g", static_cast<double>(value));
    return text;
}

// The --dump line of validate_model.py for a layer, written from the runtime's LayerInfo.
auto dump_line(const LayerInfo& layer) -> std::string
{
    const auto elements = [](const edgeist::TensorShape& shape) { return std::to_string(edgeist::tensor_elements_or_zero(shape)); };
    std::string line = "layer " + std::to_string(layer.layer_nr) + ": id=" + std::to_string(static_cast<int>(layer.id))
        + " header=" + std::to_string(layer.header_bytes) + " preds=";
    for (std::size_t k = 0; k < layer.input_count(); ++k) {
        line += (k == 0U ? "" : ",") + (layer.predecessors[k] == kPredecessorModelInput ? std::string("input") : std::to_string(layer.predecessors[k]));
    }
    line += " in=" + elements(layer.input) + " out=" + elements(layer.output) + " in2=" + std::to_string(layer.second_input_elements)
        + " act=" + std::to_string(static_cast<int>(layer.activation)) + " groups=" + std::to_string(layer.groups) + " params=";
    const bool has_parameter_fields = layer.id == LayerId::Linear || layer.id == LayerId::Conv2d || layer.id == LayerId::BatchNorm1d
        || layer.id == LayerId::BatchNorm2d || edgeist::layer_is_recurrent(layer.id);
    if (has_parameter_fields) {
        line += std::to_string(static_cast<int>(layer.data_encoding)) + "," + std::to_string(static_cast<int>(layer.bias_encoding)) + ","
            + std::to_string(layer.weights_frozen) + "," + std::to_string(layer.weights_trainable) + "," + std::to_string(layer.bias_frozen) + ","
            + std::to_string(layer.bias_trainable);
    } else {
        line += "-";
    }
    line += " quant=" + short_float(layer.output_scale) + "," + std::to_string(layer.output_zero_point) + "," + std::to_string(layer.weight_scale_count);
    if (edgeist::layer_is_recurrent(layer.id)) {
        line += " rnn=" + std::to_string(layer.input_size) + "," + std::to_string(layer.hidden_size) + "," + std::to_string(layer.time_steps) + ","
            + (layer.return_sequences ? "1" : "0");
    }
    return line;
}

void test_python_validator_reads_the_same_format()
{
    // tools/validate_model.py is a second, independent reader of both layouts. On every
    // header type it must see what the runtime sees.
    for (const auto layout : { kFormatLayout2, kFormatLayout3 }) {
        auto models = models_with_every_header(layout);
        if (layout == kFormatLayout3) {
            models.push_back(build_model(std::vector<LayerSpec>(300, relu(3)))); // 16-bit layer numbers
            models.push_back(layout3({ conv2d(300, 300, 2, 2, 1, 0, 1).grouped(300), flatten(1200), linear(1200, 2) })); // 16-bit groups
        }
        for (const auto& built : models) {
            ModelInfo info;
            EXPECT_OK(validate(built, &info));
            const auto run = run_python_validator(built.model, built.trainable);
            if (run.exit_code != 0) {
                fail("validate_model.py accepts a valid model", __FILE__, __LINE__, run.output);
                continue;
            }
            EXPECT_TRUE(run.output.find("layout=" + std::to_string(layout) + " layers=" + std::to_string(info.layers.size())) != std::string::npos);
            EXPECT_TRUE(run.output.find("model: in=" + std::to_string(edgeist::tensor_elements_or_zero(info.input)) + " out="
                            + std::to_string(edgeist::tensor_elements_or_zero(info.output)) + " input_quant=" + short_float(info.input_scale) + ","
                            + std::to_string(info.input_zero_point) + "\n")
                != std::string::npos);
            for (const auto& layer : info.layers) {
                const auto expected = dump_line(layer) + "\n";
                if (run.output.find(expected) == std::string::npos) {
                    fail("validate_model.py reads the layer like the runtime", __FILE__, __LINE__, expected + " not in:\n" + run.output);
                }
            }
        }
    }

    // And it rejects what the runtime rejects; a few cases of each kind.
    const auto base = layout3({ linear(4, 6).fused(ActivationKind::ReLU6).scales({ 0.5F }), relu(6), linear(6, 6), add(6, 0, 2), gru(2, 3, 3), linear(3, 2) });
    EXPECT_OK(validate(base));
    EXPECT_EQ(run_python_validator(base.model, base.trainable).exit_code, 0);
    std::vector<BuiltModel> broken;
    const auto with = [&base, &broken](auto change) {
        auto copy = base;
        change(copy);
        broken.push_back(copy);
    };
    with([](BuiltModel& m) { set_version(m, "04.00.00"); });
    with([](BuiltModel& m) { set_version(m, "02.00.00"); }); // layout-3 bytes read as layout 2
    with([](BuiltModel& m) { m.model.resize(m.model.size() - 3U); });
    with([](BuiltModel& m) { m.trainable.resize(m.trainable.size() - 1U); });
    with([](BuiltModel& m) {
        auto h = read_layer_header<edgeist::LinearHeaderV3>(m, 0);
        h.activation = 9;
        write_layer_header(m, 0, h);
    });
    with([](BuiltModel& m) {
        auto h = read_layer_header<edgeist::LinearHeaderV3>(m, 0);
        h.quant.weightScaleCount = 3;
        write_layer_header(m, 0, h);
    });
    with([](BuiltModel& m) {
        auto h = read_layer_header<edgeist::LinearHeaderV3>(m, 0);
        h.quant.outputZeroPoint = 5; // without an output scale
        write_layer_header(m, 0, h);
    });
    with([](BuiltModel& m) {
        auto h = read_layer_header<edgeist::BinaryHeaderV3>(m, 3);
        h.dimensionInput2X = 5;
        write_layer_header(m, 3, h);
    });
    with([](BuiltModel& m) {
        auto h = read_layer_header<edgeist::BinaryHeaderV3>(m, 3);
        h.predecessorNr = 1;
        write_layer_header(m, 3, h);
    });
    with([](BuiltModel& m) {
        auto h = read_layer_header<edgeist::RecurrentHeaderV3>(m, 4);
        h.biasAmountTrainable -= 1U;
        write_layer_header(m, 4, h);
    });
    with([](BuiltModel& m) {
        auto h = read_layer_header<edgeist::UnaryHeaderV3>(m, 1);
        h.layerNr = 2;
        write_layer_header(m, 1, h);
    });
    with([](BuiltModel& m) {
        edgeist::ModelHeaderV3 h {};
        std::memcpy(&h, m.model.data(), sizeof(h));
        h.dimensionInputX = 7; // the first layer reads four values
        std::memcpy(m.model.data(), &h, sizeof(h));
    });
    for (std::size_t i = 0; i < broken.size(); ++i) {
        EXPECT_TRUE(!validate(broken[i]).ok());
        const auto run = run_python_validator(broken[i].model, broken[i].trainable);
        if (run.exit_code == 0 || run.output.find("ERROR:") == std::string::npos) {
            fail("validate_model.py rejects an invalid model", __FILE__, __LINE__, "case " + std::to_string(i) + ":\n" + run.output);
        }
    }
}

} // namespace

int main()
{
    RUN_TEST(test_version_selects_the_layout);
    RUN_TEST(test_both_layouts_give_the_same_layer_info);
    RUN_TEST(test_both_layouts_give_the_same_inference);
#if EDGEIST_ENABLE_TRAINING
    RUN_TEST(test_both_layouts_give_the_same_training);
#endif
    RUN_TEST(test_both_layouts_give_the_same_partitions);
    RUN_TEST(test_layout3_model_header);
    RUN_TEST(test_layout3_linear_and_conv2d_headers);
    RUN_TEST(test_layout3_headers_of_the_other_layers);
    RUN_TEST(test_layout3_binary_headers);
    RUN_TEST(test_layout3_recurrent_headers);
    RUN_TEST(test_fused_activation_and_encoding_fields);
    RUN_TEST(test_quantisation_trailer);
    RUN_TEST(test_predecessor_tables);
    RUN_TEST(test_more_than_256_layers);
    RUN_TEST(test_truncated_images_are_rejected);
    RUN_TEST(test_damaged_bytes_never_read_outside_the_image);
    RUN_TEST(test_inconsistent_headers_are_rejected);
    RUN_TEST(test_pending_features_are_rejected);
    RUN_TEST(test_python_validator_reads_the_same_format);
    return testsupport::finish("Edgeist model format");
}
