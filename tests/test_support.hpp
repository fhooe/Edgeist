// Shared helpers for the Edgeist test executables added after the v2 refactor.
//
// The assertion macros and the Python golden loader follow tests/test_runtime.cpp.
// The model builder mirrors make_net() in tools/python_golden_model.py: both sides
// derive parameters and samples from the same integer formulas, so the float32
// inputs are bit-identical without sharing a data file.
#pragma once

#include "edgeist/edgeist.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#ifndef EDGEIST_PYTHON_EXECUTABLE
#define EDGEIST_PYTHON_EXECUTABLE "python3"
#endif

#ifndef EDGEIST_PYTHON_GOLDEN_MODEL
#define EDGEIST_PYTHON_GOLDEN_MODEL "tools/python_golden_model.py"
#endif

namespace testsupport {

inline int g_failures = 0;

inline void fail(const char* expr, const char* file, int line, const std::string& detail = {})
{
    ++g_failures;
    std::cerr << file << ':' << line << " assertion failed: " << expr;
    if (!detail.empty()) {
        std::cerr << " (" << detail << ')';
    }
    std::cerr << '\n';
}

inline auto status_text(edgeist::Status status) -> std::string
{
    return std::string(edgeist::to_string(status.code)) + ": " + std::string(status.message);
}

#define EXPECT_TRUE(expr)                                   \
    do {                                                    \
        if (!(expr))                                        \
            ::testsupport::fail(#expr, __FILE__, __LINE__); \
    } while (false)
#define EXPECT_EQ(a, b)                                                                                              \
    do {                                                                                                             \
        auto _a = (a);                                                                                               \
        auto _b = (b);                                                                                               \
        if (!(_a == _b))                                                                                             \
            ::testsupport::fail(#a " == " #b, __FILE__, __LINE__, std::to_string(_a) + " vs " + std::to_string(_b)); \
    } while (false)
#define EXPECT_NEAR(a, b, tol)                                                                                       \
    do {                                                                                                             \
        auto _a = static_cast<double>(a);                                                                            \
        auto _b = static_cast<double>(b);                                                                            \
        if (!(std::fabs(_a - _b) <= static_cast<double>(tol)))                                                       \
            ::testsupport::fail(#a " ~= " #b, __FILE__, __LINE__, std::to_string(_a) + " vs " + std::to_string(_b)); \
    } while (false)
#define EXPECT_OK(expr)                                                                              \
    do {                                                                                             \
        const ::edgeist::Status _s = (expr);                                                         \
        if (!_s.ok())                                                                                \
            ::testsupport::fail(#expr " is ok", __FILE__, __LINE__, ::testsupport::status_text(_s)); \
    } while (false)
#define EXPECT_CODE(expr, expected)                                                                               \
    do {                                                                                                          \
        const ::edgeist::Status _s = (expr);                                                                      \
        if (_s.code != (expected))                                                                                \
            ::testsupport::fail(#expr " returns " #expected, __FILE__, __LINE__, ::testsupport::status_text(_s)); \
    } while (false)
#define RUN_TEST(fn)                           \
    do {                                       \
        std::cout << "[ RUN      ] " #fn "\n"; \
        fn();                                  \
        std::cout << "[     DONE ] " #fn "\n"; \
    } while (false)

inline auto finish(const char* suite) -> int
{
    if (g_failures != 0) {
        std::cerr << g_failures << " test assertion(s) failed\n";
        return 1;
    }
    std::cout << "All " << suite << " tests passed\n";
    return 0;
}

// --- Python golden model -----------------------------------------------------

using GoldenMap = std::map<std::string, std::vector<double>>;

inline auto load_all_python_golden() -> GoldenMap
{
    const std::string output_path = std::string("/tmp/edgeist_golden_") + std::to_string(std::rand()) + "_"
        + std::to_string(static_cast<long long>(reinterpret_cast<std::uintptr_t>(&g_failures) & 0xFFFFU)) + ".txt";
    const std::string command = std::string("timeout 120s \"") + EDGEIST_PYTHON_EXECUTABLE + "\" \"" + EDGEIST_PYTHON_GOLDEN_MODEL
        + "\" --case all > \"" + output_path + "\" 2>&1";
    const int rc = std::system(command.c_str());
    std::ifstream in(output_path);
    std::stringstream buffer;
    buffer << in.rdbuf();
    const std::string output = buffer.str();
    std::remove(output_path.c_str());
    if (rc != 0) {
        fail("python golden model returned success", __FILE__, __LINE__, command + " output=" + output);
    }
    GoldenMap map;
    std::stringstream ss(output);
    std::string line;
    while (std::getline(ss, line)) {
        const auto eq = line.find('=');
        if (line.empty() || eq == std::string::npos) {
            continue;
        }
        std::vector<double> values;
        std::stringstream vs(line.substr(eq + 1U));
        std::string item;
        while (std::getline(vs, item, ',')) {
            if (!item.empty()) {
                values.push_back(std::stod(item));
            }
        }
        map.emplace(line.substr(0, eq), std::move(values));
    }
    return map;
}

inline auto run_python_case(const std::string& case_name) -> GoldenMap
{
    static const GoldenMap all_cases = load_all_python_golden();
    GoldenMap selected;
    const std::string prefix = case_name + ".";
    for (const auto& item : all_cases) {
        if (item.first.rfind(prefix, 0) == 0) {
            selected.emplace(item.first.substr(prefix.size()), item.second);
        }
    }
    if (selected.empty()) {
        fail("python golden case exists", __FILE__, __LINE__, case_name);
    }
    return selected;
}

inline auto require_key(const GoldenMap& map, const std::string& key) -> const std::vector<double>&
{
    const auto it = map.find(key);
    if (it == map.end()) {
        fail("golden key exists", __FILE__, __LINE__, key);
        static const std::vector<double> empty;
        return empty;
    }
    return it->second;
}

template <typename T>
void expect_vector_near(edgeist::ConstSpan<T> actual, const std::vector<double>& expected, double tolerance, const std::string& name)
{
    if (actual.size() != expected.size()) {
        fail("vector sizes match", __FILE__, __LINE__, name + " " + std::to_string(actual.size()) + " vs " + std::to_string(expected.size()));
    }
    const auto n = std::min(actual.size(), expected.size());
    for (std::size_t i = 0; i < n; ++i) {
        const double a = static_cast<double>(actual[i]);
        if (!(std::fabs(a - expected[i]) <= tolerance)) {
            fail("vector element near", __FILE__, __LINE__, name + "[" + std::to_string(i) + "] " + std::to_string(a) + " vs " + std::to_string(expected[i]));
        }
    }
}

inline void expect_vector_near(const std::vector<float>& actual, const std::vector<double>& expected, double tolerance, const std::string& name)
{
    expect_vector_near(edgeist::ConstSpan<float>(actual.data(), actual.size()), expected, tolerance, name);
}

inline void expect_vectors_close(const std::vector<float>& a, const std::vector<float>& b, double tolerance, const std::string& name)
{
    if (a.size() != b.size()) {
        fail("vector sizes match", __FILE__, __LINE__, name);
        return;
    }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!(std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i])) <= tolerance)) {
            fail("vector element close", __FILE__, __LINE__, name + "[" + std::to_string(i) + "] " + std::to_string(a[i]) + " vs " + std::to_string(b[i]));
        }
    }
}

// --- Deterministic data (same formulas as the Python golden model) -----------

inline auto exact_params(std::size_t count, std::size_t seed) -> std::vector<float>
{
    std::vector<float> out(count);
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = static_cast<float>(static_cast<int>((i * 37U + seed * 11U + 7U) % 41U) - 20) / 64.0F;
    }
    return out;
}

inline auto exact_inputs(std::size_t count, std::size_t sample) -> std::vector<float>
{
    std::vector<float> out(count);
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = static_cast<float>(static_cast<int>((i * 29U + sample * 13U + 5U) % 33U) - 16) / 16.0F;
    }
    return out;
}

enum class TargetMode { OneHot,
    Binary,
    Regression };

inline auto exact_targets(std::size_t count, std::size_t sample, TargetMode mode) -> std::vector<float>
{
    std::vector<float> out(count);
    for (std::size_t i = 0; i < count; ++i) {
        switch (mode) {
        case TargetMode::OneHot:
            out[i] = (i == sample % count) ? 1.0F : 0.0F;
            break;
        case TargetMode::Binary:
            out[i] = static_cast<float>((sample + i) % 2U);
            break;
        case TargetMode::Regression:
            out[i] = static_cast<float>(static_cast<int>((i * 7U + sample * 3U) % 9U) - 4) / 8.0F;
            break;
        }
    }
    return out;
}

// --- NMCF test model builder ---------------------------------------------------

struct LayerSpec {
    enum class Kind { Linear,
        ReLU,
        Softmax,
        Flatten,
        Conv2d,
        MaxPool2d,
        Dropout };
    Kind kind { Kind::Linear };
    std::uint32_t a { 0 }; // linear: in      | unary: n | conv: cin | pool: channels | dropout: n
    std::uint32_t b { 0 }; // linear: out     |          | conv: cout| pool: h
    std::uint32_t c { 0 }; //                              conv: h   | pool: w
    std::uint32_t d { 0 }; //                              conv: w   | pool: kernel
    std::uint32_t e { 0 }; //                              conv: k   | pool: stride
    std::uint32_t f { 0 }; //                              conv: pad
    std::uint32_t g { 1 }; //                              conv: stride
    float rate { 0.0F }; // dropout rate
};

inline auto linear(std::uint32_t in, std::uint32_t out) -> LayerSpec { return { LayerSpec::Kind::Linear, in, out }; }
inline auto relu(std::uint32_t n) -> LayerSpec { return { LayerSpec::Kind::ReLU, n }; }
inline auto softmax(std::uint32_t n) -> LayerSpec { return { LayerSpec::Kind::Softmax, n }; }
inline auto flatten(std::uint32_t n) -> LayerSpec { return { LayerSpec::Kind::Flatten, n }; }
inline auto conv2d(std::uint32_t cin, std::uint32_t cout, std::uint32_t h, std::uint32_t w, std::uint32_t k, std::uint32_t pad, std::uint32_t stride) -> LayerSpec
{
    return { LayerSpec::Kind::Conv2d, cin, cout, h, w, k, pad, stride };
}
inline auto maxpool2d(std::uint32_t channels, std::uint32_t h, std::uint32_t w, std::uint32_t k, std::uint32_t stride) -> LayerSpec
{
    return { LayerSpec::Kind::MaxPool2d, channels, h, w, k, stride };
}
inline auto dropout(std::uint32_t n, float rate) -> LayerSpec
{
    LayerSpec spec { LayerSpec::Kind::Dropout, n };
    spec.rate = rate;
    return spec;
}

struct BuiltModel {
    std::vector<std::byte> model;
    std::vector<std::byte> trainable;
    std::size_t input_elements { 0 };
    std::size_t output_elements { 0 };
};

template <typename T>
void append_struct(std::vector<std::byte>& bytes, const T& value)
{
    const auto* raw = reinterpret_cast<const std::byte*>(&value);
    bytes.insert(bytes.end(), raw, raw + sizeof(T));
}

inline void append_floats(std::vector<std::byte>& bytes, const std::vector<float>& values)
{
    const auto* raw = reinterpret_cast<const std::byte*>(values.data());
    bytes.insert(bytes.end(), raw, raw + values.size() * sizeof(float));
}

// Scale that represents exact_params() values (multiples of 1/64) exactly in int8.
inline constexpr float kTestParamScale = 1.0F / 64.0F;

// Appends parameters in the requested NMCF encoding. exact_params() values are exactly
// representable as fp16 and, with kTestParamScale, as int8.
inline void append_params(std::vector<std::byte>& bytes, const std::vector<float>& values, edgeist::DataEncodingId encoding)
{
    switch (encoding) {
    case edgeist::DataEncodingId::Float16:
        for (const float value : values) {
            append_struct(bytes, edgeist::float32_to_float16_bits(value));
        }
        break;
    case edgeist::DataEncodingId::Int8:
        for (const float value : values) {
            append_struct(bytes, edgeist::quantize_int8(value, kTestParamScale));
        }
        break;
    default:
        append_floats(bytes, values);
        break;
    }
}

inline auto floats_from_bytes(const std::vector<std::byte>& bytes) -> std::vector<float>
{
    std::vector<float> out(bytes.size() / sizeof(float));
    std::memcpy(out.data(), bytes.data(), out.size() * sizeof(float));
    return out;
}

inline auto build_model(const std::vector<LayerSpec>& specs, edgeist::DataEncodingId encoding = edgeist::DataEncodingId::Float32) -> BuiltModel
{
    using namespace edgeist;
    BuiltModel built;
    const auto layer_count = static_cast<std::uint16_t>(specs.size());
    ModelHeaderPrefix header {};
    header.headerSize = static_cast<std::uint16_t>(sizeof(ModelHeaderPrefix) + layer_count * sizeof(std::uint32_t));
    header.magicNumber = kNmcfMagic;
    header.version = { '0', '2', '.', '0', '0', '.', '0', '0' };
    header.layerNrs = layer_count;

    std::vector<std::byte> body;
    std::vector<std::uint32_t> offsets;
    std::size_t seed = 1;
    std::size_t last_out = 0;
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const auto& s = specs[i];
        offsets.push_back(static_cast<std::uint32_t>(header.headerSize + body.size()));
        const auto layer_nr = static_cast<std::uint8_t>(i);
        std::size_t in_elems = 0;
        std::size_t out_elems = 0;
        TensorShape in_shape {};
        switch (s.kind) {
        case LayerSpec::Kind::Linear: {
            LinearHeader h {};
            h.id = static_cast<std::uint8_t>(LayerId::Linear);
            h.layerNr = layer_nr;
            h.dimensionInputX = s.a;
            h.dimensionOutputX = s.b;
            h.dataEncoding = static_cast<std::uint8_t>(encoding);
            h.weightsAmountTrainable = s.a * s.b;
            h.biasAmountTrainable = s.b;
            h.offsets.weightsTrainableOffset = static_cast<std::uint32_t>(built.trainable.size());
            append_params(built.trainable, exact_params(static_cast<std::size_t>(s.a) * s.b, seed), encoding);
            h.offsets.biasTrainableOffset = static_cast<std::uint32_t>(built.trainable.size());
            append_params(built.trainable, exact_params(s.b, seed + 1U), encoding);
            seed += 2U;
            append_struct(body, h);
            in_elems = s.a;
            out_elems = s.b;
            in_shape = TensorShape { 1, 1, s.a };
            break;
        }
        case LayerSpec::Kind::Conv2d: {
            Conv2dHeader h {};
            const auto oh = (s.c + 2U * s.f - s.e) / s.g + 1U;
            const auto ow = (s.d + 2U * s.f - s.e) / s.g + 1U;
            h.id = static_cast<std::uint8_t>(LayerId::Conv2d);
            h.layerNr = layer_nr;
            h.dimensionInputX = s.d;
            h.dimensionInputY = s.c;
            h.dimensionOutputX = ow;
            h.dimensionOutputY = oh;
            h.channelsIn = static_cast<std::uint16_t>(s.a);
            h.channelsOut = static_cast<std::uint16_t>(s.b);
            h.kernelSize = { static_cast<std::uint8_t>(s.e), static_cast<std::uint8_t>(s.e) };
            h.padding = { static_cast<std::uint8_t>(s.f), static_cast<std::uint8_t>(s.f) };
            h.stride = { static_cast<std::uint8_t>(s.g), static_cast<std::uint8_t>(s.g) };
            h.dilation = { 1, 1 };
            h.groups = 1;
            h.dataEncoding = static_cast<std::uint8_t>(encoding);
            const auto weights = static_cast<std::size_t>(s.b) * s.a * s.e * s.e;
            h.weightsAmountTrainable = static_cast<std::uint32_t>(weights);
            h.biasAmountTrainable = s.b;
            h.offsets.weightsTrainableOffset = static_cast<std::uint32_t>(built.trainable.size());
            append_params(built.trainable, exact_params(weights, seed), encoding);
            h.offsets.biasTrainableOffset = static_cast<std::uint32_t>(built.trainable.size());
            append_params(built.trainable, exact_params(s.b, seed + 1U), encoding);
            seed += 2U;
            append_struct(body, h);
            in_elems = static_cast<std::size_t>(s.a) * s.c * s.d;
            out_elems = static_cast<std::size_t>(s.b) * oh * ow;
            in_shape = TensorShape { s.a, s.c, s.d };
            break;
        }
        case LayerSpec::Kind::MaxPool2d: {
            MaxPool2dHeader h {};
            const auto oh = (s.b - s.d) / s.e + 1U;
            const auto ow = (s.c - s.d) / s.e + 1U;
            h.id = static_cast<std::uint8_t>(LayerId::MaxPool2d);
            h.layerNr = layer_nr;
            h.dimensionInputX = s.c;
            h.dimensionInputY = s.b;
            h.dimensionOutputX = ow;
            h.dimensionOutputY = oh;
            h.channelsIn = static_cast<std::uint16_t>(s.a);
            h.channelsOut = static_cast<std::uint16_t>(s.a);
            h.kernelSize = static_cast<std::uint8_t>(s.d);
            h.stride = static_cast<std::uint8_t>(s.e);
            h.dilation = 1;
            append_struct(body, h);
            in_elems = static_cast<std::size_t>(s.a) * s.b * s.c;
            out_elems = static_cast<std::size_t>(s.a) * oh * ow;
            in_shape = TensorShape { s.a, s.b, s.c };
            break;
        }
        case LayerSpec::Kind::Dropout: {
            DropoutHeader h {};
            h.id = static_cast<std::uint8_t>(LayerId::Dropout);
            h.layerNr = layer_nr;
            h.dimensionInputX = s.a;
            h.dimensionOutputX = s.a;
            h.dropoutRate = s.rate;
            append_struct(body, h);
            in_elems = out_elems = s.a;
            in_shape = TensorShape { 1, 1, s.a };
            break;
        }
        case LayerSpec::Kind::ReLU:
        case LayerSpec::Kind::Softmax:
        case LayerSpec::Kind::Flatten: {
            UnaryHeader h {};
            h.id = static_cast<std::uint8_t>(s.kind == LayerSpec::Kind::ReLU ? LayerId::ReLU
                                                                             : (s.kind == LayerSpec::Kind::Softmax ? LayerId::Softmax : LayerId::Flatten));
            h.layerNr = layer_nr;
            h.dimensionInputX = s.a;
            h.dimensionOutputX = s.a;
            append_struct(body, h);
            in_elems = out_elems = s.a;
            in_shape = TensorShape { 1, 1, s.a };
            break;
        }
        }
        if (i == 0) {
            header.channelsIn = static_cast<std::uint16_t>(in_shape.channels);
            header.dimensionInputY = in_shape.height;
            header.dimensionInputX = in_shape.width;
            built.input_elements = in_elems;
        }
        last_out = out_elems;
    }
    header.channelsOut = 1;
    header.dimensionOutputY = 1;
    header.dimensionOutputX = static_cast<std::uint32_t>(last_out);
    built.output_elements = last_out;

    append_struct(built.model, header);
    for (const auto offset : offsets) {
        append_struct(built.model, offset);
    }
    built.model.insert(built.model.end(), body.begin(), body.end());
    return built;
}

// --- Single-device training harness (mirrors training_case() in Python) ---------

struct TrainResult {
    std::vector<float> losses;
    std::vector<float> final_trainable;
    std::vector<float> final_output;
};

struct TrainSetup {
    std::vector<LayerSpec> spec;
    edgeist::LossKind loss { edgeist::LossKind::CrossEntropy };
    TargetMode targets { TargetMode::OneHot };
    edgeist::OptimizerKind optimizer { edgeist::OptimizerKind::Sgd };
    float learning_rate { 0.05F };
    std::uint32_t batch { 1 };
    std::size_t samples { 4 };
    edgeist::RuntimeMode mode { edgeist::RuntimeMode::FullTraining };
    std::uint32_t frozen_prefix_layers { 0 };
    edgeist::DataEncodingId encoding { edgeist::DataEncodingId::Float32 };
};

inline auto make_training_config(const TrainSetup& setup) -> edgeist::TrainingConfig
{
    edgeist::TrainingConfig config;
    config.mode = setup.mode;
    config.frozen_prefix_layers = setup.frozen_prefix_layers;
    config.optimizer = setup.optimizer;
    config.loss = setup.loss;
    config.learning_rate = setup.learning_rate;
    config.micro_batch_size = setup.batch;
    config.inference_data_type = edgeist::data_encoding_to_numeric_type(setup.encoding);
    config.training_data_type = config.inference_data_type;
    config.quantization.weight_scale = kTestParamScale;
    config.quantization.bias_scale = kTestParamScale;
    return config;
}

// Raw trainable image as float32 values, whatever the parameter encoding is.
inline auto decode_trainable(const std::vector<std::byte>& bytes, edgeist::DataEncodingId encoding) -> std::vector<float>
{
    std::vector<float> out;
    switch (encoding) {
    case edgeist::DataEncodingId::Float16:
        for (std::size_t i = 0; i + 1U < bytes.size(); i += 2U) {
            std::uint16_t bits = 0;
            std::memcpy(&bits, bytes.data() + i, sizeof(bits));
            out.push_back(edgeist::float16_bits_to_float32(bits));
        }
        break;
    case edgeist::DataEncodingId::Int8:
        for (const auto b : bytes) {
            out.push_back(edgeist::dequantize_int8(static_cast<std::int8_t>(b), kTestParamScale));
        }
        break;
    default:
        out = floats_from_bytes(bytes);
        break;
    }
    return out;
}

// --- In-process partitions (no transport): one ModelRuntime per layer range ------

struct LocalPartition {
    std::vector<std::byte> trainable;
    std::vector<std::byte> scratch;
    edgeist::ScratchArena arena;
    edgeist::SramStorage storage;
    edgeist::ModelRuntime runtime;

    LocalPartition(const BuiltModel& built, const edgeist::TrainingConfig& config, edgeist::PartitionConfig partition)
        : trainable(built.trainable)
        , scratch(1U << 20U)
        , arena(edgeist::ByteSpan(scratch.data(), scratch.size()))
        , storage(edgeist::ByteSpan(trainable.data(), trainable.size()))
    {
        EXPECT_OK(runtime.init(edgeist::ModelView { edgeist::ConstByteSpan(built.model.data(), built.model.size()),
                                   edgeist::ConstByteSpan(built.trainable.data(), built.trainable.size()) },
            storage, arena, config, partition));
    }
};

// Partition table from the first layer of every partition, e.g. {0, 2, 4} for three partitions.
inline auto make_partitions(const std::vector<std::uint32_t>& starts) -> std::vector<edgeist::PartitionConfig>
{
    std::vector<edgeist::PartitionConfig> partitions;
    for (std::size_t i = 0; i < starts.size(); ++i) {
        partitions.push_back(edgeist::PartitionConfig { starts[i], i + 1U < starts.size() ? starts[i + 1U] : edgeist::kPartitionEnd });
    }
    return partitions;
}

// Copies the parameter blocks of `range` from one trainable image into another.
inline void copy_partition_parameters(const edgeist::ModelInfo& info, const edgeist::PartitionRange& range,
    const std::vector<std::byte>& from, std::vector<std::byte>& to)
{
    std::size_t cursor = 0;
    edgeist::ParameterBlock block;
    while (edgeist::next_parameter_block(info, range, cursor, block)) {
        std::memcpy(to.data() + block.offset, from.data() + block.offset, block.bytes);
    }
}

#if EDGEIST_ENABLE_TRAINING
inline auto run_single_device_training(const TrainSetup& setup) -> TrainResult
{
    TrainResult result;
    auto built = build_model(setup.spec, setup.encoding);
    std::vector<std::byte> scratch(1U << 20U);
    edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
    edgeist::SramStorage storage { edgeist::ByteSpan(built.trainable.data(), built.trainable.size()) };
    edgeist::ModelView view { edgeist::ConstByteSpan(built.model.data(), built.model.size()),
        edgeist::ConstByteSpan(built.trainable.data(), built.trainable.size()) };
    edgeist::ModelRuntime runtime;
    EXPECT_OK(runtime.init(view, storage, arena, make_training_config(setup)));

    for (std::size_t start = 0; start < setup.samples; start += setup.batch) {
        EXPECT_OK(runtime.begin_micro_batch());
        const auto count = std::min<std::size_t>(setup.batch, setup.samples - start);
        for (std::size_t s = start; s < start + count; ++s) {
            const auto input = exact_inputs(built.input_elements, s);
            const auto target = exact_targets(built.output_elements, s, setup.targets);
            float loss = 0.0F;
            EXPECT_OK(runtime.train_sample(edgeist::ConstSpan<float>(input.data(), input.size()),
                edgeist::ConstSpan<float>(target.data(), target.size()), &loss));
            result.losses.push_back(loss);
        }
        EXPECT_OK(runtime.apply_updates(static_cast<std::uint32_t>(count)));
    }
    result.final_trainable = decode_trainable(built.trainable, setup.encoding);
    result.final_output.assign(built.output_elements, 0.0F);
    const auto probe = exact_inputs(built.input_elements, 0);
    EXPECT_OK(runtime.inference(edgeist::ConstSpan<float>(probe.data(), probe.size()),
        edgeist::Span<float>(result.final_output.data(), result.final_output.size())));
    return result;
}
#endif

} // namespace testsupport
