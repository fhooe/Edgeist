// Cross-check of the Python exporter (nmcm) against the C++ reader and runtime.
//
// nmcm/tests/make_crosscheck_cases.py exports small models with the exporter's
// binary writer and stores, next to the images, what was written (one record
// per layer, derived from the exporter's graph) and, for a few input samples,
// what the exporter's numpy reference executor computes for every layer.
//
// For every model this test
//   1. loads the images with ModelView/validate_model,
//   2. compares the parsed ModelInfo and every field of every LayerInfo with
//      the record, reads the weight scales through ModelView::weight_scale and
//      the parameter blocks through the offsets the reader parsed, and compares
//      them with what the exporter stored,
//   3. if the model's mode is "run": executes it in the runtime and compares
//      every layer output (activation trace) and the model output with the
//      numpy values. Models of mode "validate" use something the runtime does
//      not execute yet; steps 1 and 2 are all that is checked for them.
//
// The generator also writes small images that are valid or break one rule of
// doc/file_format.md each; the C++ reader has to accept and reject them like
// the exporter's reader and tools/validate_model.py do.
//
// The runtime rounds exact halves away from zero (std::round in quantize_int8,
// float32_to_float16_bits); numpy rounds them to even. The generator also
// writes probe values with the exporter's own conversions, and this test
// compares them value by value with the runtime functions.
//
// The generator runs as the CTest fixture edgeist_exporter_crosscheck_generate
// and writes into EDGEIST_EXPORTER_CASE_DIR. Which layout it writes and which
// features are executed or only validated is decided in tests/CMakeLists.txt
// (EDGEIST_EXPORTER_CROSSCHECK_*); this file follows the manifest.
#include "test_support.hpp"

#ifndef EDGEIST_EXPORTER_CASE_DIR
#error "EDGEIST_EXPORTER_CASE_DIR must point to the directory written by make_crosscheck_cases.py"
#endif

// 1 when tests/CMakeLists.txt sets the feature inference_u8 to "run": the test then calls
// ModelRuntime::inference_u8, which exists once quantisation from the model is implemented.
#ifndef EDGEIST_EXPORTER_CROSSCHECK_INFERENCE_U8
#define EDGEIST_EXPORTER_CROSSCHECK_INFERENCE_U8 0
#endif

namespace {

using namespace testsupport;

using Shape = std::array<std::size_t, 3>; // channels, height, width

// One "layer" line of the manifest: what the exporter wrote, in the terms of LayerInfo
// (nmcm/tests/written.py, LayerRecord.manifest_fields). Floats are stored as bit patterns.
struct LayerExpectation {
    unsigned id { 0 };
    std::size_t header_bytes { 0 };
    unsigned predecessor_count { 0 };
    std::array<unsigned, 2> predecessors { 0, 0 };
    Shape input { 0, 0, 0 };
    Shape output { 0, 0, 0 };
    std::size_t second_input_elements { 0 };
    unsigned data_encoding { 0 };
    unsigned bias_encoding { 0 };
    std::size_t weights_frozen { 0 };
    std::size_t weights_trainable { 0 };
    std::size_t bias_frozen { 0 };
    std::size_t bias_trainable { 0 };
    std::array<std::uint32_t, 6> kernel { 0, 0, 0, 0, 0, 0 };
    std::array<std::uint32_t, 2> dilation { 0, 0 };
    std::uint32_t groups { 0 };
    std::uint32_t dropout_rate_bits { 0 };
    unsigned activation { 0 };
    std::uint32_t output_scale_bits { 0 };
    int output_zero_point { 0 };
    std::size_t weight_scale_count { 0 };
    std::uint32_t input_size { 0 };
    std::uint32_t hidden_size { 0 };
    std::uint32_t time_steps { 0 };
    unsigned return_sequences { 0 };
    double tolerance { 0.0 };

    [[nodiscard]] auto output_elements() const -> std::size_t { return output[0] * output[1] * output[2]; }
};

struct CaseExpectation {
    std::string name;
    std::string mode; // "run" or "validate"
    std::string dtype; // "fp32", "fp16", "int8" or "u8" (inference_u8)
    Shape input { 0, 0, 0 };
    Shape output { 0, 0, 0 };
    std::uint32_t input_scale_bits { 0 };
    int input_zero_point { 0 };
    std::size_t samples { 0 };
    double reference_tolerance { 0.0 };
    std::vector<LayerExpectation> layers;

    [[nodiscard]] auto input_elements() const -> std::size_t { return input[0] * input[1] * input[2]; }
    [[nodiscard]] auto output_elements() const -> std::size_t { return output[0] * output[1] * output[2]; }
};

struct FormatCase {
    std::string name;
    bool valid { false };
};

struct Manifest {
    int version { 0 };
    int layout { 0 };
    std::map<std::string, std::size_t> sizes;
    std::map<std::string, std::size_t> rounding_probes;
    std::vector<std::pair<std::string, std::string>> features; // name, mode
    std::vector<CaseExpectation> cases;
    std::vector<FormatCase> format_cases;
    bool complete { false };
};

// The directory of the cases: EDGEIST_EXPORTER_CASE_DIR of the environment, which CTest sets (the
// emulator of a cross build copies it to the board and gives the path of the copy), else the one
// compiled in.
auto case_path(const std::string& file) -> std::string
{
    const char* directory = std::getenv("EDGEIST_EXPORTER_CASE_DIR");
    return std::string(directory != nullptr && directory[0] != '\0' ? directory : EDGEIST_EXPORTER_CASE_DIR) + "/" + file;
}

auto read_bytes(const std::string& file) -> std::vector<std::byte>
{
    std::ifstream in(case_path(file), std::ios::binary);
    if (!in) {
        fail("cross-check file can be opened", __FILE__, __LINE__, case_path(file));
        return {};
    }
    const std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<std::byte> bytes(content.size());
    if (!content.empty()) {
        std::memcpy(bytes.data(), content.data(), content.size());
    }
    return bytes;
}

auto read_floats(const std::string& file) -> std::vector<float>
{
    return floats_from_bytes(read_bytes(file));
}

template <std::size_t N, typename T>
void read_array(std::stringstream& fields, std::array<T, N>& values)
{
    for (auto& value : values) {
        fields >> value;
    }
}

auto load_manifest() -> Manifest
{
    Manifest manifest;
    std::ifstream in(case_path("manifest.txt"));
    if (!in) {
        fail("manifest.txt exists (run nmcm/tests/make_crosscheck_cases.py)", __FILE__, __LINE__, case_path("manifest.txt"));
        return manifest;
    }
    std::string line;
    while (std::getline(in, line)) {
        std::stringstream fields(line);
        std::string key;
        fields >> key;
        if (key == "edgeist-exporter-crosscheck") {
            fields >> manifest.version;
        } else if (key == "layout") {
            fields >> manifest.layout;
        } else if (key == "size") {
            std::string name;
            std::size_t bytes = 0;
            fields >> name >> bytes;
            manifest.sizes[name] = bytes;
        } else if (key == "rounding") {
            std::string name;
            std::size_t count = 0;
            fields >> name >> count;
            manifest.rounding_probes[name] = count;
        } else if (key == "feature") {
            std::string name;
            std::string mode;
            fields >> name >> mode;
            manifest.features.emplace_back(name, mode);
        } else if (key == "case") {
            CaseExpectation expectation;
            std::size_t layer_count = 0;
            fields >> expectation.name >> expectation.mode >> expectation.dtype >> layer_count;
            read_array(fields, expectation.input);
            read_array(fields, expectation.output);
            fields >> expectation.input_scale_bits >> expectation.input_zero_point >> expectation.samples >> expectation.reference_tolerance;
            expectation.layers.reserve(layer_count);
            manifest.cases.push_back(expectation);
        } else if (key == "layer" && !manifest.cases.empty()) {
            LayerExpectation layer;
            fields >> layer.id >> layer.header_bytes >> layer.predecessor_count;
            read_array(fields, layer.predecessors);
            read_array(fields, layer.input);
            read_array(fields, layer.output);
            fields >> layer.second_input_elements >> layer.data_encoding >> layer.bias_encoding >> layer.weights_frozen >> layer.weights_trainable
                >> layer.bias_frozen >> layer.bias_trainable;
            read_array(fields, layer.kernel);
            read_array(fields, layer.dilation);
            fields >> layer.groups >> layer.dropout_rate_bits >> layer.activation >> layer.output_scale_bits >> layer.output_zero_point
                >> layer.weight_scale_count >> layer.input_size >> layer.hidden_size >> layer.time_steps >> layer.return_sequences >> layer.tolerance;
            manifest.cases.back().layers.push_back(layer);
        } else if (key == "format") {
            FormatCase format;
            std::string verdict;
            fields >> format.name >> verdict;
            format.valid = verdict == "valid";
            if (verdict != "valid" && verdict != "invalid") {
                fail("format case is valid or invalid", __FILE__, __LINE__, line);
            }
            manifest.format_cases.push_back(format);
        } else if (key == "end") {
            manifest.complete = true;
        }
        if (fields.fail()) {
            fail("manifest line can be parsed", __FILE__, __LINE__, line);
        }
    }
    return manifest;
}

auto manifest() -> const Manifest&
{
    static const Manifest loaded = load_manifest();
    return loaded;
}

void expect_size(const char* name, std::size_t actual)
{
    const auto it = manifest().sizes.find(name);
    if (it == manifest().sizes.end()) {
        fail("manifest lists the structure size", __FILE__, __LINE__, name);
        return;
    }
    if (it->second != actual) {
        fail("exporter header size equals sizeof() of the C++ structure", __FILE__, __LINE__,
            std::string(name) + ": exporter " + std::to_string(it->second) + " vs C++ " + std::to_string(actual));
    }
}

// The exporter's tables of both layouts against the structures the C++ reader copies the headers into.
void test_struct_sizes()
{
    expect_size("ModelHeaderPrefix", sizeof(edgeist::ModelHeaderPrefix));
    expect_size("ParamOffsets", sizeof(edgeist::ParamOffsets));
    expect_size("LinearHeader", sizeof(edgeist::LinearHeader));
    expect_size("Conv2dHeader", sizeof(edgeist::Conv2dHeader));
    expect_size("MaxPool2dHeader", sizeof(edgeist::MaxPool2dHeader));
    expect_size("UnaryHeader", sizeof(edgeist::UnaryHeader));
    expect_size("BatchNorm1dHeader", sizeof(edgeist::BatchNorm1dHeader));
    expect_size("BatchNorm2dHeader", sizeof(edgeist::BatchNorm2dHeader));
    expect_size("AdaptiveAvgPool1dHeader", sizeof(edgeist::AdaptiveAvgPool1dHeader));
    expect_size("AdaptiveAvgPool2dHeader", sizeof(edgeist::AdaptiveAvgPool2dHeader));
    expect_size("DropoutHeader", sizeof(edgeist::DropoutHeader));

    expect_size("ModelHeaderV3", sizeof(edgeist::ModelHeaderV3));
    expect_size("LayerPrefixV3", sizeof(edgeist::LayerPrefixV3));
    expect_size("TensorQuant", sizeof(edgeist::TensorQuant));
    expect_size("LinearHeaderV3", sizeof(edgeist::LinearHeaderV3));
    expect_size("Conv2dHeaderV3", sizeof(edgeist::Conv2dHeaderV3));
    expect_size("MaxPool2dHeaderV3", sizeof(edgeist::MaxPool2dHeaderV3));
    expect_size("UnaryHeaderV3", sizeof(edgeist::UnaryHeaderV3));
    expect_size("BatchNorm1dHeaderV3", sizeof(edgeist::BatchNorm1dHeaderV3));
    expect_size("BatchNorm2dHeaderV3", sizeof(edgeist::BatchNorm2dHeaderV3));
    expect_size("AdaptiveAvgPool1dHeaderV3", sizeof(edgeist::AdaptiveAvgPool1dHeaderV3));
    expect_size("AdaptiveAvgPool2dHeaderV3", sizeof(edgeist::AdaptiveAvgPool2dHeaderV3));
    expect_size("DropoutHeaderV3", sizeof(edgeist::DropoutHeaderV3));
    expect_size("BinaryHeaderV3", sizeof(edgeist::BinaryHeaderV3));
    expect_size("RecurrentHeaderV3", sizeof(edgeist::RecurrentHeaderV3));
    EXPECT_EQ(manifest().sizes.size(), std::size_t { 25 });
}

// The exporter's float16 conversion and int8 quantisation against the runtime's, including exact halves.
void test_rounding_matches_the_runtime()
{
    const auto fp16_values = read_floats("rounding_fp16.values");
    const auto fp16_bits = read_bytes("rounding_fp16.bits");
    const auto fp16_count = manifest().rounding_probes.count("fp16") != 0U ? manifest().rounding_probes.at("fp16") : 0U;
    EXPECT_TRUE(fp16_count > 0U);
    EXPECT_EQ(fp16_values.size(), fp16_count);
    EXPECT_EQ(fp16_bits.size(), fp16_count * sizeof(std::uint16_t));
    std::size_t mismatches = 0;
    for (std::size_t i = 0; i < fp16_values.size() && (i + 1U) * sizeof(std::uint16_t) <= fp16_bits.size(); ++i) {
        std::uint16_t exported = 0;
        std::memcpy(&exported, fp16_bits.data() + i * sizeof(std::uint16_t), sizeof(exported));
        const std::uint16_t runtime = edgeist::float32_to_float16_bits(fp16_values[i]);
        if (exported != runtime && ++mismatches <= 5U) {
            fail("exporter float16 bits equal float32_to_float16_bits", __FILE__, __LINE__,
                "value " + std::to_string(fp16_values[i]) + " (probe " + std::to_string(i) + "): exporter "
                    + std::to_string(exported) + " vs runtime " + std::to_string(runtime));
        }
    }
    EXPECT_EQ(mismatches, std::size_t { 0 });

    const auto int8_values = read_floats("rounding_int8.values");
    const auto int8_scales = read_floats("rounding_int8.scales");
    const auto int8_quantized = read_bytes("rounding_int8.q");
    const auto int8_count = manifest().rounding_probes.count("int8") != 0U ? manifest().rounding_probes.at("int8") : 0U;
    EXPECT_TRUE(int8_count > 0U);
    EXPECT_EQ(int8_values.size(), int8_count);
    EXPECT_EQ(int8_scales.size(), int8_count);
    EXPECT_EQ(int8_quantized.size(), int8_count);
    mismatches = 0;
    for (std::size_t i = 0; i < int8_values.size() && i < int8_scales.size() && i < int8_quantized.size(); ++i) {
        const auto exported = static_cast<int>(static_cast<std::int8_t>(int8_quantized[i]));
        const auto runtime = static_cast<int>(edgeist::quantize_int8(int8_values[i], int8_scales[i]));
        if (exported != runtime && ++mismatches <= 5U) {
            fail("exporter int8 value equals quantize_int8", __FILE__, __LINE__,
                "value " + std::to_string(int8_values[i]) + " scale " + std::to_string(int8_scales[i]) + ": exporter "
                    + std::to_string(exported) + " vs runtime " + std::to_string(runtime));
        }
    }
    EXPECT_EQ(mismatches, std::size_t { 0 });
    std::cout << "  " << fp16_values.size() << " float16 probes, " << int8_values.size() << " int8 probes\n";
}

void expect_slice_near(const std::vector<float>& actual, std::size_t actual_offset, const std::vector<float>& expected,
    std::size_t expected_offset, std::size_t count, double tolerance, const std::string& what)
{
    if (actual_offset + count > actual.size() || expected_offset + count > expected.size()) {
        fail("compared ranges are inside their buffers", __FILE__, __LINE__, what);
        return;
    }
    for (std::size_t i = 0; i < count; ++i) {
        const double a = static_cast<double>(actual[actual_offset + i]);
        const double e = static_cast<double>(expected[expected_offset + i]);
        if (!(std::fabs(a - e) <= tolerance)) {
            fail("runtime value equals the exporter's reference executor", __FILE__, __LINE__,
                what + "[" + std::to_string(i) + "] runtime " + std::to_string(a) + " vs numpy " + std::to_string(e)
                    + " (tolerance " + std::to_string(tolerance) + ")");
            return; // one message per tensor is enough
        }
    }
}

auto float_bits(float value) -> std::uint32_t
{
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

auto shape_of(const edgeist::TensorShape& shape) -> Shape
{
    return { shape.channels, shape.height, shape.width };
}

// One field of the parsed header against what the exporter wrote.
template <typename Parsed, typename Written>
void expect_field(const std::string& where, const char* field, const Parsed& parsed, const Written& written)
{
    const auto p = static_cast<long long>(parsed);
    const auto w = static_cast<long long>(written);
    if (p != w) {
        fail("parsed header field equals what the exporter wrote", __FILE__, __LINE__,
            where + ": " + field + " parsed " + std::to_string(p) + " vs written " + std::to_string(w));
    }
}

template <std::size_t N, typename Parsed, typename Written>
void expect_fields(const std::string& where, const char* field, const std::array<Parsed, N>& parsed, const std::array<Written, N>& written)
{
    for (std::size_t i = 0; i < N; ++i) {
        expect_field(where, (std::string(field) + "[" + std::to_string(i) + "]").c_str(), parsed[i], written[i]);
    }
}

// Step 2 for one layer: every field of LayerInfo that a header determines.
void compare_layer(const std::string& where, const edgeist::LayerInfo& parsed, const LayerExpectation& written, std::size_t index)
{
    expect_field(where, "id", static_cast<unsigned>(parsed.id), written.id);
    expect_field(where, "layer_nr", parsed.layer_nr, index);
    expect_field(where, "header_bytes", parsed.header_bytes, written.header_bytes);
    expect_field(where, "predecessor_count", parsed.predecessor_count, written.predecessor_count);
    expect_fields(where, "predecessors", parsed.predecessors, written.predecessors);
    expect_fields(where, "input", shape_of(parsed.input), written.input);
    expect_fields(where, "output", shape_of(parsed.output), written.output);
    expect_field(where, "second_input_elements", parsed.second_input_elements, written.second_input_elements);
    expect_field(where, "data_encoding", static_cast<unsigned>(parsed.data_encoding), written.data_encoding);
    expect_field(where, "bias_encoding", static_cast<unsigned>(parsed.bias_encoding), written.bias_encoding);
    expect_field(where, "weights_frozen", parsed.weights_frozen, written.weights_frozen);
    expect_field(where, "weights_trainable", parsed.weights_trainable, written.weights_trainable);
    expect_field(where, "bias_frozen", parsed.bias_frozen, written.bias_frozen);
    expect_field(where, "bias_trainable", parsed.bias_trainable, written.bias_trainable);
    expect_fields(where, "kernel", parsed.kernel, written.kernel);
    expect_fields(where, "dilation", parsed.dilation, written.dilation);
    expect_field(where, "groups", parsed.groups, written.groups);
    expect_field(where, "dropout_rate (bits)", float_bits(parsed.dropout_rate), written.dropout_rate_bits);
    expect_field(where, "activation", static_cast<unsigned>(parsed.activation), written.activation);
    expect_field(where, "output_scale (bits)", float_bits(parsed.output_scale), written.output_scale_bits);
    expect_field(where, "output_zero_point", parsed.output_zero_point, written.output_zero_point);
    expect_field(where, "weight_scale_count", parsed.weight_scale_count, written.weight_scale_count);
    expect_field(where, "input_size", parsed.input_size, written.input_size);
    expect_field(where, "hidden_size", parsed.hidden_size, written.hidden_size);
    expect_field(where, "time_steps", parsed.time_steps, written.time_steps);
    expect_field(where, "return_sequences", parsed.return_sequences ? 1 : 0, written.return_sequences);
    // The layer blobs of the exporter are padded to four bytes and follow each other without gaps.
    expect_field(where, "file_offset % 4", parsed.file_offset % 4U, 0);
    EXPECT_TRUE(parsed.next_file_offset > parsed.file_offset);
}

// One parameter block, found through the offsets and amounts the reader parsed, against the bytes
// the exporter stored for it. `cursor` walks through <case>.blocks.
void compare_block(const std::string& where, const char* block, edgeist::ConstByteSpan model, edgeist::ConstByteSpan trainable,
    const edgeist::LayerInfo& layer, std::size_t frozen, std::size_t frozen_offset, std::size_t in_trainable, std::size_t trainable_offset,
    edgeist::DataEncodingId encoding, const std::vector<std::byte>& stored, std::size_t& cursor)
{
    const std::size_t element = edgeist::data_encoding_bytes(encoding);
    // The exporter never splits a block: it is either in the layer or in the trainable image.
    EXPECT_TRUE(frozen == 0U || in_trainable == 0U);
    const std::size_t bytes = (frozen + in_trainable) * element;
    const bool is_frozen = frozen != 0U;
    const std::size_t start = is_frozen ? layer.file_offset + frozen_offset : trainable_offset;
    const edgeist::ConstByteSpan source = is_frozen ? model : trainable;
    if (start + bytes > source.size() || cursor + bytes > stored.size()) {
        fail("parameter block lies inside its image", __FILE__, __LINE__, where + " " + block);
        return;
    }
    if (is_frozen && (start + bytes > layer.next_file_offset || frozen_offset < layer.header_bytes + 2U * layer.predecessor_count)) {
        fail("frozen block lies in its layer, behind header and predecessor table", __FILE__, __LINE__, where + " " + block);
    }
    if (bytes != 0U && std::memcmp(source.data() + start, stored.data() + cursor, bytes) != 0) {
        fail("parameter block found through the parsed offsets holds what the exporter stored", __FILE__, __LINE__, where + " " + block);
    }
    cursor += bytes;
}

// Steps 1 and 2. Returns false when the model cannot be used for step 3.
auto check_headers(const CaseExpectation& expectation, edgeist::ConstByteSpan model, edgeist::ConstByteSpan trainable) -> bool
{
    const std::string& name = expectation.name;
    edgeist::ModelView view { model, trainable };
    const auto status = view.validate();
    if (!status.ok()) {
        fail("C++ reader accepts the exported model", __FILE__, __LINE__, name + ": " + status_text(status));
        return false;
    }
    const edgeist::ModelInfo& info = view.info();
    expect_field(name, "format_layout", info.format_layout, manifest().layout);
    expect_fields(name, "model input", shape_of(info.input), expectation.input);
    expect_fields(name, "model output", shape_of(info.output), expectation.output);
    expect_field(name, "input_scale (bits)", float_bits(info.input_scale), expectation.input_scale_bits);
    expect_field(name, "input_zero_point", info.input_zero_point, expectation.input_zero_point);
    expect_field(name, "model_bytes", info.model_bytes, model.size());
    expect_field(name, "trainable_bytes", info.trainable_bytes, trainable.size());
    expect_field(name, "layer count", info.layers.size(), expectation.layers.size());
    expect_field(name, "header layerNrs", info.header.layerNrs, expectation.layers.size());
    if (info.layers.size() != expectation.layers.size()) {
        return false;
    }

    const auto scales = read_floats(name + ".scales");
    const auto blocks = read_bytes(name + ".blocks");
    std::size_t scale_cursor = 0;
    std::size_t block_cursor = 0;
    for (std::size_t i = 0; i < expectation.layers.size(); ++i) {
        const auto& parsed = info.layers[i];
        const auto& written = expectation.layers[i];
        const std::string where = name + " layer " + std::to_string(i);
        compare_layer(where, parsed, written, i);
        if (i > 0U) {
            expect_field(where, "file_offset", parsed.file_offset, info.layers[i - 1U].next_file_offset);
        }
        for (std::size_t k = 0; k < parsed.weight_scale_count; ++k) {
            float scale = 0.0F;
            const auto read = view.weight_scale(parsed, k, scale);
            if (!read.ok() || scale_cursor >= scales.size()) {
                fail("weight scale can be read", __FILE__, __LINE__, where + ": " + status_text(read));
                break;
            }
            expect_field(where, "weight scale (bits)", float_bits(scale), float_bits(scales[scale_cursor]));
            ++scale_cursor;
        }
        compare_block(where, "weights", model, trainable, parsed, parsed.weights_frozen, parsed.offsets.weightsFrozenOffset, parsed.weights_trainable,
            parsed.offsets.weightsTrainableOffset, parsed.data_encoding, blocks, block_cursor);
        compare_block(where, "bias", model, trainable, parsed, parsed.bias_frozen, parsed.offsets.biasFrozenOffset, parsed.bias_trainable,
            parsed.offsets.biasTrainableOffset, parsed.bias_encoding, blocks, block_cursor);
        // The exporter writes no masks.
        expect_field(where, "pruningMaskOffset", parsed.offsets.pruningMaskOffset, 0);
        expect_field(where, "weightsMaskOffset", parsed.offsets.weightsMaskOffset, 0);
        expect_field(where, "biasMaskOffset", parsed.offsets.biasMaskOffset, 0);
    }
    expect_field(name, "weight scales read", scale_cursor, scales.size());
    expect_field(name, "parameter block bytes read", block_cursor, blocks.size());
    return true;
}

auto inference_config(const CaseExpectation& expectation) -> edgeist::TrainingConfig
{
    edgeist::TrainingConfig config;
    config.mode = edgeist::RuntimeMode::InferenceOnly;
    // inference_u8 is int8 inference on 8-bit pixels.
    EXPECT_OK(edgeist::parse_numeric_data_type(expectation.dtype == "u8" ? "int8" : expectation.dtype, config.inference_data_type));
    config.training_data_type = config.inference_data_type;
    return config;
}

// What the runtime says to a model the cross-check only validates: the status of init and, if
// init accepts the model, of one inference. Not a failure either way: the line shows which
// feature is pending, or that the feature can be switched to "run".
auto runtime_verdict(const CaseExpectation& expectation, edgeist::ConstByteSpan model, std::vector<std::byte> trainable) -> std::string
{
    const edgeist::ConstByteSpan trainable_span(trainable.data(), trainable.size());
    std::vector<std::byte> scratch(4U << 20U);
    edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
    edgeist::SramStorage storage { edgeist::ByteSpan(trainable.data(), trainable.size()) };
    edgeist::ModelRuntime runtime;
    auto status = runtime.init(edgeist::ModelView { model, trainable_span }, storage, arena, inference_config(expectation));
    if (status.ok()) {
        const std::vector<float> input(expectation.input_elements(), 0.0F);
        std::vector<float> output(expectation.output_elements(), 0.0F);
        status = runtime.inference(edgeist::ConstSpan<float>(input.data(), input.size()), edgeist::Span<float>(output.data(), output.size()));
    }
    return status.ok() ? "the runtime executes this model now: it can be set to run" : "runtime: " + status_text(status);
}

void check_case(const CaseExpectation& expectation, std::string& note)
{
    const std::string& name = expectation.name;
    const auto model = read_bytes(name + ".model");
    auto trainable = read_bytes(name + ".trainable");
    const edgeist::ConstByteSpan model_span(model.data(), model.size());
    const edgeist::ConstByteSpan trainable_span(trainable.data(), trainable.size());

    // 1. and 2. The C++ reader accepts the image and parses what the exporter wrote.
    if (!check_headers(expectation, model_span, trainable_span)) {
        return;
    }
    if (expectation.mode != "run") {
        note = runtime_verdict(expectation, model_span, trainable);
        return;
    }

    // 3. The runtime computes what the numpy reference executor computes, layer by layer.
    std::size_t trace_elements = 0;
    for (const auto& layer : expectation.layers) {
        trace_elements += layer.output_elements();
    }
    const std::size_t input_elements = expectation.input_elements();
    const std::size_t output_elements = expectation.output_elements();
    const auto inputs = read_floats(name + ".inputs");
    const auto expected = read_floats(name + ".expected");
    const auto reference = read_floats(name + ".reference");
    EXPECT_EQ(inputs.size(), expectation.samples * input_elements);
    EXPECT_EQ(expected.size(), expectation.samples * trace_elements);
    EXPECT_EQ(reference.size(), expectation.samples * output_elements);

    std::vector<std::byte> scratch(4U << 20U);
    edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
    edgeist::SramStorage storage { edgeist::ByteSpan(trainable.data(), trainable.size()) };
    edgeist::ModelRuntime runtime;
    const auto init = runtime.init(edgeist::ModelView { model_span, trainable_span }, storage, arena, inference_config(expectation));
    if (!init.ok()) {
        fail("runtime accepts the exported model", __FILE__, __LINE__, name + ": " + status_text(init));
        return;
    }

    std::vector<float> output(output_elements, 0.0F);
    const auto& last = expectation.layers.back();
    const std::size_t last_offset = trace_elements - last.output_elements();
    if (expectation.dtype == "u8") {
        // 8-bit pixels through ModelRuntime::inference_u8; only the model output can be compared.
#if EDGEIST_EXPORTER_CROSSCHECK_INFERENCE_U8
        const auto pixel_bytes = read_bytes(name + ".inputs_u8");
        EXPECT_EQ(pixel_bytes.size(), expectation.samples * input_elements);
        std::vector<std::uint8_t> pixels(pixel_bytes.size());
        if (!pixels.empty()) {
            std::memcpy(pixels.data(), pixel_bytes.data(), pixels.size());
        }
        for (std::size_t sample = 0; sample < expectation.samples && (sample + 1U) * input_elements <= pixels.size(); ++sample) {
            const edgeist::ConstSpan<std::uint8_t> input(pixels.data() + sample * input_elements, input_elements);
            const auto run = runtime.inference_u8(input, edgeist::Span<float>(output.data(), output.size()));
            if (!run.ok()) {
                fail("runtime executes the exported model with inference_u8", __FILE__, __LINE__, name + ": " + status_text(run));
                return;
            }
            const std::string where = name + " sample " + std::to_string(sample);
            expect_slice_near(output, 0, expected, sample * trace_elements + last_offset, last.output_elements(), last.tolerance, where + " output");
            expect_slice_near(output, 0, reference, sample * output_elements, output_elements, expectation.reference_tolerance,
                where + " output against the original model");
        }
#else
        fail("inference_u8 cases need EDGEIST_EXPORTER_CROSSCHECK_INFERENCE_U8 set to run when the test is built", __FILE__, __LINE__, name);
#endif
        return;
    }

    std::vector<float> trace_values(trace_elements, 0.0F);
    std::vector<std::uint32_t> trace_offsets(expectation.layers.size() + 1U, 0U);
    for (std::size_t sample = 0; sample < expectation.samples; ++sample) {
        edgeist::ActivationTraceBuffer trace { edgeist::Span<float>(trace_values.data(), trace_values.size()),
            edgeist::Span<std::uint32_t>(trace_offsets.data(), trace_offsets.size()) };
        const edgeist::ConstSpan<float> input(inputs.data() + sample * input_elements, input_elements);
        const auto run = runtime.inference_with_trace(input, edgeist::Span<float>(output.data(), output.size()), trace);
        if (!run.ok()) {
            fail("runtime executes the exported model", __FILE__, __LINE__, name + ": " + status_text(run));
            return;
        }
        EXPECT_EQ(static_cast<std::size_t>(trace.layer_count), expectation.layers.size());
        const std::string where = name + " sample " + std::to_string(sample);
        std::size_t offset = 0;
        for (std::size_t i = 0; i < expectation.layers.size(); ++i) {
            const auto& layer = expectation.layers[i];
            EXPECT_EQ(static_cast<std::size_t>(trace_offsets[i]), offset);
            expect_slice_near(trace_values, offset, expected, sample * trace_elements + offset, layer.output_elements(), layer.tolerance,
                where + " layer " + std::to_string(i));
            offset += layer.output_elements();
        }
        // The model output against the last layer of the exported model and against the model before the passes.
        expect_slice_near(output, 0, expected, sample * trace_elements + last_offset, last.output_elements(), last.tolerance, where + " output");
        expect_slice_near(output, 0, reference, sample * output_elements, output_elements, expectation.reference_tolerance,
            where + " output against the original model");
    }
}

void test_exported_models()
{
    EXPECT_TRUE(manifest().complete);
    EXPECT_EQ(manifest().version, 2);
    EXPECT_TRUE(manifest().layout == 2 || manifest().layout == 3);
    EXPECT_TRUE(!manifest().cases.empty());
    std::size_t executed = 0;
    for (const auto& expectation : manifest().cases) {
        const int failures_before = g_failures;
        std::string note;
        check_case(expectation, note);
        executed += expectation.mode == "run" ? 1U : 0U;
        std::cout << "  " << (g_failures == failures_before ? "ok    " : "FAILED") << " " << expectation.name << " (" << expectation.layers.size()
                  << " layers, " << expectation.dtype << ", " << (expectation.mode == "run" ? "headers and execution" : "headers only") << ")\n";
        if (!note.empty()) {
            std::cout << "           " << note << "\n";
        }
    }
    EXPECT_TRUE(executed > 0U);
    std::cout << "  layout " << manifest().layout << ", " << manifest().cases.size() << " models, " << executed << " executed, "
              << manifest().cases.size() - executed << " validated only\n";
    for (const auto& [feature, mode] : manifest().features) {
        std::cout << "  feature " << feature << ": " << mode << "\n";
    }
}

// Images that are valid or break exactly one rule of doc/file_format.md (nmcm/tests/format_cases.py).
// The verdict in the manifest is the one of the exporter's reader.
void test_format_rules()
{
    EXPECT_TRUE(manifest().format_cases.size() >= 80U);
    std::size_t valid = 0;
    for (const auto& format : manifest().format_cases) {
        const auto model = read_bytes("format_" + format.name + ".model");
        const auto trainable = read_bytes("format_" + format.name + ".trainable");
        const auto status = edgeist::validate_model(edgeist::ConstByteSpan(model.data(), model.size()),
            edgeist::ConstByteSpan(trainable.data(), trainable.size()));
        valid += format.valid ? 1U : 0U;
        if (status.ok() != format.valid) {
            fail("C++ reader and exporter reader agree on the image", __FILE__, __LINE__,
                format.name + ": exporter says " + (format.valid ? "valid" : "invalid") + ", C++ reader says " + status_text(status));
        }
    }
    std::cout << "  " << manifest().format_cases.size() << " format cases, " << valid << " valid\n";
}

} // namespace

int main()
{
    RUN_TEST(test_struct_sizes);
    RUN_TEST(test_rounding_matches_the_runtime);
    RUN_TEST(test_format_rules);
    RUN_TEST(test_exported_models);
    return testsupport::finish("exporter cross-check");
}
