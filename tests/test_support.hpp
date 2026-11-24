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

#include <unistd.h> // getpid(); the helpers below need a POSIX shell and /tmp anyway

#ifndef EDGEIST_PYTHON_EXECUTABLE
#define EDGEIST_PYTHON_EXECUTABLE "python3"
#endif

#ifndef EDGEIST_PYTHON_GOLDEN_MODEL
#define EDGEIST_PYTHON_GOLDEN_MODEL "tools/python_golden_model.py"
#endif
// How long a Python reference may take, for timeout(1): the golden model needs a second on a PC and a
// minute on a Raspberry Pi Zero W (tests/CMakeLists.txt sets a longer limit for a cross build).
#ifndef EDGEIST_PYTHON_TIMEOUT
#define EDGEIST_PYTHON_TIMEOUT "120s"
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

// A path in /tmp that no other process uses. Several checkouts and presets may run the
// same test binary at the same moment, and std::rand() starts with the same value in
// each of them, so the name contains the process id.
inline auto unique_temp_path(const std::string& stem, const std::string& suffix) -> std::string
{
    static int counter = 0;
    return "/tmp/edgeist_" + stem + "_" + std::to_string(static_cast<long long>(::getpid())) + "_" + std::to_string(std::rand()) + "_"
        + std::to_string(counter++) + suffix;
}

// --- Python golden model -----------------------------------------------------

using GoldenMap = std::map<std::string, std::vector<double>>;

inline auto load_all_python_golden() -> GoldenMap
{
    const std::string output_path = unique_temp_path("golden", ".txt");
    const std::string command = std::string("timeout " EDGEIST_PYTHON_TIMEOUT " \"") + EDGEIST_PYTHON_EXECUTABLE + "\" \"" + EDGEIST_PYTHON_GOLDEN_MODEL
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
//
// build_model() turns a list of LayerSpec into a model image and a trainable image. It
// writes model-format layout 3 by default and layout 2 on request, and it can write every
// construct of layout 3. Tests describe what they need with the functions and modifiers
// below; they do not have to touch build_model() itself.
//
// Layers (each function returns a LayerSpec):
//
//   linear(in, out)                                Linear
//   conv2d(cin, cout, h, w, k, pad, stride)        Conv2d, square kernel; .grouped(), .dilated()
//   maxpool2d(channels, h, w, k, stride)           MaxPool2d
//   flatten(n) softmax(n) dropout(n, rate)         unary layers on n elements
//   relu(n) relu6(n) sigmoid(n) tanh_layer(n)      standalone activation layers
//   hard_sigmoid(n) hard_swish(n)
//   batchnorm1d(n)                                 BatchNorm1d on n features
//   batchnorm2d(channels, per_channel)             BatchNorm2d on channels * per_channel elements
//   adaptive_avgpool1d(channels, in, out)          AdaptiveAvgPool1d
//   adaptive_avgpool2d(channels, h, w, oh, ow)     AdaptiveAvgPool2d
//   add(elements, first, second, channels = 1)     Add of the outputs of layers `first` and `second`
//   mul(elements, second_elements, first, second,  Mul (reserved id; validates, is not executed)
//       channels = 1)
//   lstm(input_size, hidden_size, time_steps)      LSTM; output is the last step unless .sequences()
//   gru(input_size, hidden_size, time_steps)       GRU
//
// Modifiers (each returns a changed copy, so they chain: conv2d(...).grouped(8).fused(kind)):
//
//   .fused(kind)             fused activation of Linear, Conv2d, Add, Mul              (layout 3)
//   .grouped(groups)         Conv2d groups; up to 255 in layout 2, 65535 in layout 3
//   .dilated(dilation)       Conv2d dilation, the same in both directions
//   .after({ a, b, ... })    predecessor table, written exactly as given
//   .without_table()         omit the predecessor table of this layer (predecessorNr = 0)
//   .as_frozen()             parameters go into the model image (frozen blocks) instead
//                            of the trainable image
//   .sequences()             recurrent layer returns the whole sequence
//   .quant(scale, zero)      output scale and zero point of the layer                  (layout 3)
//   .scales({ s, ... })      weight scales: one value or one per output channel        (layout 3)
//   .bias_as(encoding)       bias encoding of Linear, Conv2d, LSTM, GRU                (layout 3)
//   .with_weights(values)    weight block instead of the generated one
//   .with_bias(values)       bias block instead of the generated one
//
// Model-level settings are in BuildOptions: parameter encoding, layout, whether predecessor
// tables are written at all, input scale and zero point, the version string.
//
// Predecessors. Unless a layer says otherwise, it gets the table the exporter writes:
// { i - 1 } for layer i and { 0 } for layer 0, whose entry denotes the model input.
// BuildOptions::predecessor_tables = false omits every table that is not given with
// .after(), which is how the builder wrote models before layout 3.
//
// Parameters. A layer with parameters takes two seeds: its weight block is
// exact_params(weight_count, seed) and its bias block exact_params(bias_count, seed + 1).
// The seed starts at 1 and grows by 2 per such layer, frozen or not, in layer order;
// make_net() of the golden model does the same. Block layouts:
//
//   Linear       weights out x in (row major), bias out
//   Conv2d       weights cout x (cin / groups) x k x k, bias cout
//   BatchNorm    weights gamma then running mean, bias beta then running variance; the
//                generated variance is |exact_params| + 0.5, so it is positive
//   LSTM, GRU    weights W_ih (G*H rows of I) then W_hh (G*H rows of H); bias b_ih (G*H)
//                then b_hh (G*H); G = 4 with gate order i, f, g, o for LSTM and 3 with
//                r, z, n for GRU (plan section 3.2)
//
// Trainable blocks are appended to the trainable image, weights before bias, in layer
// order. Frozen blocks and weight scales are stored in the layer's own bytes, behind the
// header and the predecessor table: scales, frozen weights, frozen bias.
//
// Encodings. Weights use BuildOptions::encoding, the bias uses it too unless .bias_as() is
// given. int8 values are quantised with kTestParamScale; int8 weights of a layer with
// .scales() are quantised with that layer's scale (per layer) or the scale of their
// output channel (per channel), so `values` are always the real numbers.
//
// A spec that the chosen layout cannot express (a fused activation in layout 2, say)
// fails the test with a message instead of writing something else.
//
// For tests that look at bytes, BuiltModel::layer_offsets holds the file offset of every
// layer header, and read_layer_header()/write_layer_header() copy a packed header struct
// of the model's layout out of and into the image.

inline constexpr float kTestParamScale = 1.0F / 64.0F; // represents exact_params() values exactly in int8

struct LayerSpec {
    enum class Kind { Linear,
        ReLU,
        Softmax,
        Flatten,
        Conv2d,
        MaxPool2d,
        Dropout,
        // Activation layers other than ReLU; unary like ReLU (a: n).
        ReLU6,
        Sigmoid,
        Tanh,
        HardSigmoid,
        HardSwish,
        BatchNorm1d,
        BatchNorm2d,
        AdaptiveAvgPool1d,
        AdaptiveAvgPool2d,
        // Layout 3 only.
        Add,
        Mul,
        Lstm,
        Gru };
    Kind kind { Kind::Linear };
    // linear: in  | unary: n | conv: cin  | pool: channels | bn1d: n        | bn2d: channels    | aap: channels | binary: elements        | rnn: I
    std::uint32_t a { 0 };
    // linear: out |          | conv: cout | pool: h        |                | bn2d: per channel | aap1d: in, aap2d: h | binary: second elements | rnn: H
    std::uint32_t b { 0 };
    std::uint32_t c { 0 }; // conv: h   | pool: w      | aap1d: out, aap2d: w | binary: channels | rnn: T
    std::uint32_t d { 0 }; // conv: w   | pool: kernel | aap2d: out h
    std::uint32_t e { 0 }; // conv: k   | pool: stride | aap2d: out w
    std::uint32_t f { 0 }; // conv: pad
    std::uint32_t g { 1 }; // conv: stride
    float rate { 0.0F }; // dropout rate

    // Set through the modifiers below.
    edgeist::ActivationKind activation { edgeist::ActivationKind::None };
    std::uint32_t groups { 1 };
    std::uint32_t dilation { 1 };
    bool explicit_table { false };
    std::vector<std::uint16_t> predecessors {};
    bool omit_table { false };
    bool frozen { false };
    bool return_sequences { false };
    float output_scale { 0.0F };
    std::int16_t output_zero_point { 0 };
    std::vector<float> weight_scales {};
    bool explicit_bias_encoding { false };
    edgeist::DataEncodingId bias_encoding { edgeist::DataEncodingId::Float32 };
    std::vector<float> weights {};
    std::vector<float> bias {};

    [[nodiscard]] auto fused(edgeist::ActivationKind kind_) const -> LayerSpec
    {
        auto copy = *this;
        copy.activation = kind_;
        return copy;
    }
    [[nodiscard]] auto grouped(std::uint32_t groups_) const -> LayerSpec
    {
        auto copy = *this;
        copy.groups = groups_;
        return copy;
    }
    [[nodiscard]] auto dilated(std::uint32_t dilation_) const -> LayerSpec
    {
        auto copy = *this;
        copy.dilation = dilation_;
        return copy;
    }
    [[nodiscard]] auto after(std::vector<std::uint16_t> predecessors_) const -> LayerSpec
    {
        auto copy = *this;
        copy.explicit_table = true;
        copy.omit_table = false;
        copy.predecessors = std::move(predecessors_);
        return copy;
    }
    [[nodiscard]] auto without_table() const -> LayerSpec
    {
        auto copy = *this;
        copy.explicit_table = false;
        copy.omit_table = true;
        copy.predecessors.clear();
        return copy;
    }
    [[nodiscard]] auto as_frozen() const -> LayerSpec
    {
        auto copy = *this;
        copy.frozen = true;
        return copy;
    }
    [[nodiscard]] auto sequences() const -> LayerSpec
    {
        auto copy = *this;
        copy.return_sequences = true;
        return copy;
    }
    [[nodiscard]] auto quant(float output_scale_, int zero_point = 0) const -> LayerSpec
    {
        auto copy = *this;
        copy.output_scale = output_scale_;
        copy.output_zero_point = static_cast<std::int16_t>(zero_point);
        return copy;
    }
    [[nodiscard]] auto scales(std::vector<float> weight_scales_) const -> LayerSpec
    {
        auto copy = *this;
        copy.weight_scales = std::move(weight_scales_);
        return copy;
    }
    [[nodiscard]] auto bias_as(edgeist::DataEncodingId encoding) const -> LayerSpec
    {
        auto copy = *this;
        copy.explicit_bias_encoding = true;
        copy.bias_encoding = encoding;
        return copy;
    }
    [[nodiscard]] auto with_weights(std::vector<float> values) const -> LayerSpec
    {
        auto copy = *this;
        copy.weights = std::move(values);
        return copy;
    }
    [[nodiscard]] auto with_bias(std::vector<float> values) const -> LayerSpec
    {
        auto copy = *this;
        copy.bias = std::move(values);
        return copy;
    }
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

// --- Activation layers (same names as in make_net() of the golden model) ----------
// tanh_layer, because tanh() is the function from <cmath>.
inline auto relu6(std::uint32_t n) -> LayerSpec { return { LayerSpec::Kind::ReLU6, n }; }
inline auto sigmoid(std::uint32_t n) -> LayerSpec { return { LayerSpec::Kind::Sigmoid, n }; }
inline auto tanh_layer(std::uint32_t n) -> LayerSpec { return { LayerSpec::Kind::Tanh, n }; }
inline auto hard_sigmoid(std::uint32_t n) -> LayerSpec { return { LayerSpec::Kind::HardSigmoid, n }; }
inline auto hard_swish(std::uint32_t n) -> LayerSpec { return { LayerSpec::Kind::HardSwish, n }; }

// --- Normalisation and adaptive pooling ---------------------------------------------
inline auto batchnorm1d(std::uint32_t n) -> LayerSpec { return { LayerSpec::Kind::BatchNorm1d, n }; }
inline auto batchnorm2d(std::uint32_t channels, std::uint32_t per_channel) -> LayerSpec
{
    return { LayerSpec::Kind::BatchNorm2d, channels, per_channel };
}
inline auto adaptive_avgpool1d(std::uint32_t channels, std::uint32_t in, std::uint32_t out) -> LayerSpec
{
    return { LayerSpec::Kind::AdaptiveAvgPool1d, channels, in, out };
}
inline auto adaptive_avgpool2d(std::uint32_t channels, std::uint32_t h, std::uint32_t w, std::uint32_t out_h, std::uint32_t out_w) -> LayerSpec
{
    return { LayerSpec::Kind::AdaptiveAvgPool2d, channels, h, w, out_h, out_w };
}

// --- Layout 3: binary and recurrent layers --------------------------------------------
// `first` and `second` are the numbers of the layers whose outputs are combined.
inline auto add(std::uint32_t elements, std::uint16_t first, std::uint16_t second, std::uint32_t channels = 1) -> LayerSpec
{
    return LayerSpec { LayerSpec::Kind::Add, elements, elements, channels }.after({ first, second });
}
inline auto mul(std::uint32_t elements, std::uint32_t second_elements, std::uint16_t first, std::uint16_t second, std::uint32_t channels = 1) -> LayerSpec
{
    return LayerSpec { LayerSpec::Kind::Mul, elements, second_elements, channels }.after({ first, second });
}
inline auto lstm(std::uint32_t input_size, std::uint32_t hidden_size, std::uint32_t time_steps) -> LayerSpec
{
    return { LayerSpec::Kind::Lstm, input_size, hidden_size, time_steps };
}
inline auto gru(std::uint32_t input_size, std::uint32_t hidden_size, std::uint32_t time_steps) -> LayerSpec
{
    return { LayerSpec::Kind::Gru, input_size, hidden_size, time_steps };
}

// Layer id that build_model() writes for a spec.
inline auto layer_id_of(LayerSpec::Kind kind) -> edgeist::LayerId
{
    switch (kind) {
    case LayerSpec::Kind::Linear:
        return edgeist::LayerId::Linear;
    case LayerSpec::Kind::ReLU:
        return edgeist::LayerId::ReLU;
    case LayerSpec::Kind::Softmax:
        return edgeist::LayerId::Softmax;
    case LayerSpec::Kind::Flatten:
        return edgeist::LayerId::Flatten;
    case LayerSpec::Kind::Conv2d:
        return edgeist::LayerId::Conv2d;
    case LayerSpec::Kind::MaxPool2d:
        return edgeist::LayerId::MaxPool2d;
    case LayerSpec::Kind::Dropout:
        return edgeist::LayerId::Dropout;
    case LayerSpec::Kind::ReLU6:
        return edgeist::LayerId::ReLU6;
    case LayerSpec::Kind::Sigmoid:
        return edgeist::LayerId::Sigmoid;
    case LayerSpec::Kind::Tanh:
        return edgeist::LayerId::Tanh;
    case LayerSpec::Kind::HardSigmoid:
        return edgeist::LayerId::HardSigmoid;
    case LayerSpec::Kind::HardSwish:
        return edgeist::LayerId::HardSwish;
    case LayerSpec::Kind::BatchNorm1d:
        return edgeist::LayerId::BatchNorm1d;
    case LayerSpec::Kind::BatchNorm2d:
        return edgeist::LayerId::BatchNorm2d;
    case LayerSpec::Kind::AdaptiveAvgPool1d:
        return edgeist::LayerId::AdaptiveAvgPool1d;
    case LayerSpec::Kind::AdaptiveAvgPool2d:
        return edgeist::LayerId::AdaptiveAvgPool2d;
    case LayerSpec::Kind::Add:
        return edgeist::LayerId::Add;
    case LayerSpec::Kind::Mul:
        return edgeist::LayerId::Mul;
    case LayerSpec::Kind::Lstm:
        return edgeist::LayerId::LSTM;
    case LayerSpec::Kind::Gru:
        return edgeist::LayerId::GRU;
    }
    return edgeist::LayerId::Flatten;
}

// Layer id of the specs that are written with a UnaryHeader.
inline auto unary_layer_id(LayerSpec::Kind kind) -> edgeist::LayerId
{
    return layer_id_of(kind);
}

struct BuildOptions {
    edgeist::DataEncodingId encoding { edgeist::DataEncodingId::Float32 }; // of every parameter block
    std::uint8_t layout { edgeist::kFormatLayout3 }; // kFormatLayout3 or kFormatLayout2
    bool predecessor_tables { true }; // false: omit every table that is not given with .after()
    float input_scale { 0.0F }; // model header, layout 3
    std::int16_t input_zero_point { 0 };
    std::string version; // 8 characters; empty: "03.00.00" or "02.00.00" for the layout
};

struct BuiltModel {
    std::vector<std::byte> model;
    std::vector<std::byte> trainable;
    std::size_t input_elements { 0 };
    std::size_t output_elements { 0 };
    std::uint8_t layout { edgeist::kFormatLayout3 };
    std::vector<std::uint32_t> layer_offsets; // file offset of every layer header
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

// Copies the packed header struct of layer `index` out of the image / back into it.
// `Header` must be the struct of the model's layout (LinearHeaderV3 for a layout-3 Linear).
template <typename Header>
auto read_layer_header(const BuiltModel& built, std::size_t index) -> Header
{
    Header header {};
    std::memcpy(&header, built.model.data() + built.layer_offsets.at(index), sizeof(Header));
    return header;
}

template <typename Header>
void write_layer_header(BuiltModel& built, std::size_t index, const Header& header)
{
    std::memcpy(built.model.data() + built.layer_offsets.at(index), &header, sizeof(Header));
}

inline auto model_span(const BuiltModel& built) -> edgeist::ConstByteSpan
{
    return edgeist::ConstByteSpan(built.model.data(), built.model.size());
}

inline auto trainable_span(const BuiltModel& built) -> edgeist::ConstByteSpan
{
    return edgeist::ConstByteSpan(built.trainable.data(), built.trainable.size());
}

// Output height or width of a convolution of a LayerSpec for an input of `in` rows or columns.
inline auto conv_output_size(const LayerSpec& s, std::uint32_t in) -> std::uint32_t
{
    return (in + 2U * s.f - s.dilation * (s.e - 1U) - 1U) / s.g + 1U;
}

namespace builder_detail {

    // Everything a layer contributes besides its header.
    struct LayerBlocks {
        std::vector<float> weights;
        std::vector<float> bias;
        std::size_t weight_rows { 1 }; // output channels: weights.size() / weight_rows values belong to one channel
        edgeist::TensorShape input {};
        std::size_t input_elements { 0 };
        std::size_t output_elements { 0 };
    };

    inline auto generated(const std::vector<float>& given, std::size_t count, std::size_t seed, const char* what) -> std::vector<float>
    {
        if (given.empty()) {
            return exact_params(count, seed);
        }
        if (given.size() != count) {
            fail("explicit parameter block has the size of the layer", __FILE__, __LINE__,
                std::string(what) + ": " + std::to_string(given.size()) + " vs " + std::to_string(count));
        }
        return given;
    }

    // exact_params() for both blocks; the second half of a BatchNorm bias block is the
    // running variance and must be positive.
    inline void make_params(const LayerSpec& s, LayerBlocks& blocks, std::size_t weight_count, std::size_t bias_count, std::size_t& seed)
    {
        blocks.weights = generated(s.weights, weight_count, seed, "weights");
        blocks.bias = generated(s.bias, bias_count, seed + 1U, "bias");
        if (s.bias.empty() && (s.kind == LayerSpec::Kind::BatchNorm1d || s.kind == LayerSpec::Kind::BatchNorm2d)) {
            for (std::size_t i = bias_count / 2U; i < bias_count; ++i) {
                blocks.bias[i] = std::fabs(blocks.bias[i]) + 0.5F;
            }
        }
        seed += 2U;
    }

    // Weights in the model's encoding. int8 weights of a layer with weight scales use the
    // scale of the layer or of their output channel.
    inline void append_weights(std::vector<std::byte>& bytes, const LayerSpec& s, const LayerBlocks& blocks, edgeist::DataEncodingId encoding)
    {
        if (encoding != edgeist::DataEncodingId::Int8 || s.weight_scales.empty()) {
            append_params(bytes, blocks.weights, encoding);
            return;
        }
        const auto per_row = blocks.weights.size() / std::max<std::size_t>(blocks.weight_rows, 1U);
        for (std::size_t i = 0; i < blocks.weights.size(); ++i) {
            const auto row = per_row == 0U ? 0U : i / per_row;
            const float scale = s.weight_scales.size() == 1U ? s.weight_scales[0] : s.weight_scales.at(row);
            append_struct(bytes, edgeist::quantize_int8(blocks.weights[i], scale));
        }
    }

    template <typename Header>
    void set_prefix(Header& h, const LayerSpec& s, std::size_t layer_nr, std::size_t predecessor_count)
    {
        h.id = static_cast<std::uint8_t>(layer_id_of(s.kind));
        h.layerNr = static_cast<decltype(h.layerNr)>(layer_nr);
        h.predecessorNr = static_cast<std::uint8_t>(predecessor_count);
    }

    // True when the spec asks for something only a layout-3 header can hold.
    inline auto needs_layout3(const LayerSpec& s) -> bool
    {
        return s.activation != edgeist::ActivationKind::None || s.groups > 255U || s.output_scale != 0.0F || s.output_zero_point != 0
            || !s.weight_scales.empty() || s.explicit_bias_encoding || s.kind == LayerSpec::Kind::Add || s.kind == LayerSpec::Kind::Mul
            || s.kind == LayerSpec::Kind::Lstm || s.kind == LayerSpec::Kind::Gru;
    }

    // Writes one layer: header, predecessor table, weight scales, frozen blocks. `Header`
    // is the packed struct of the layer in the chosen layout; `fill` sets its own fields.
    template <typename Header, typename Fill>
    void write_layer(std::vector<std::byte>& body, std::vector<std::byte>& trainable, const LayerSpec& s, const LayerBlocks& blocks,
        const BuildOptions& options, std::size_t layer_nr, const std::vector<std::uint16_t>& table, Fill&& fill)
    {
        Header h {};
        set_prefix(h, s, layer_nr, table.size());
        fill(h);
        const auto bias_encoding = s.explicit_bias_encoding ? s.bias_encoding : options.encoding;
        std::vector<std::byte> tail; // behind header and table: scales, frozen weights, frozen bias
        const std::size_t tail_start = sizeof(Header) + table.size() * sizeof(std::uint16_t);
        if constexpr (requires { h.quant; }) {
            h.quant.outputScale = s.output_scale;
            h.quant.outputZeroPoint = s.output_zero_point;
            h.quant.weightScaleCount = static_cast<std::uint16_t>(s.weight_scales.size());
            if (!s.weight_scales.empty()) {
                h.quant.weightScalesOffset = static_cast<std::uint32_t>(tail_start + tail.size());
                append_floats(tail, s.weight_scales);
            }
        }
        if constexpr (requires { h.offsets; }) {
            h.dataEncoding = static_cast<std::uint8_t>(options.encoding);
            if constexpr (requires { h.biasEncoding; }) {
                h.biasEncoding = static_cast<std::uint8_t>(bias_encoding);
            }
            const auto weight_count = static_cast<std::uint32_t>(blocks.weights.size());
            const auto bias_count = static_cast<decltype(h.biasAmountFrozen)>(blocks.bias.size());
            if (s.frozen) {
                h.weightsAmountFrozen = weight_count;
                h.biasAmountFrozen = bias_count;
                h.offsets.weightsFrozenOffset = static_cast<std::uint32_t>(tail_start + tail.size());
                append_weights(tail, s, blocks, options.encoding);
                h.offsets.biasFrozenOffset = static_cast<std::uint32_t>(tail_start + tail.size());
                append_params(tail, blocks.bias, bias_encoding);
            } else {
                h.weightsAmountTrainable = weight_count;
                h.biasAmountTrainable = static_cast<std::uint32_t>(blocks.bias.size());
                h.offsets.weightsTrainableOffset = static_cast<std::uint32_t>(trainable.size());
                append_weights(trainable, s, blocks, options.encoding);
                h.offsets.biasTrainableOffset = static_cast<std::uint32_t>(trainable.size());
                append_params(trainable, blocks.bias, bias_encoding);
            }
        }
        append_struct(body, h);
        for (const auto pred : table) {
            append_struct(body, pred);
        }
        body.insert(body.end(), tail.begin(), tail.end());
    }

    // Shape, sizes and parameters of a layer; what does not depend on the layout.
    inline auto describe_layer(const LayerSpec& s, std::size_t& seed) -> LayerBlocks
    {
        using edgeist::TensorShape;
        LayerBlocks blocks;
        switch (s.kind) {
        case LayerSpec::Kind::Linear:
            make_params(s, blocks, static_cast<std::size_t>(s.a) * s.b, s.b, seed);
            blocks.weight_rows = s.b;
            blocks.input = TensorShape { 1, 1, s.a };
            blocks.input_elements = s.a;
            blocks.output_elements = s.b;
            break;
        case LayerSpec::Kind::Conv2d: {
            const auto oh = conv_output_size(s, s.c);
            const auto ow = conv_output_size(s, s.d);
            const auto groups = std::max<std::uint32_t>(s.groups, 1U);
            make_params(s, blocks, static_cast<std::size_t>(s.b) * (s.a / groups) * s.e * s.e, s.b, seed);
            blocks.weight_rows = s.b;
            blocks.input = TensorShape { s.a, s.c, s.d };
            blocks.input_elements = static_cast<std::size_t>(s.a) * s.c * s.d;
            blocks.output_elements = static_cast<std::size_t>(s.b) * oh * ow;
            break;
        }
        case LayerSpec::Kind::MaxPool2d: {
            const auto oh = (s.b - s.d) / s.e + 1U;
            const auto ow = (s.c - s.d) / s.e + 1U;
            blocks.input = TensorShape { s.a, s.b, s.c };
            blocks.input_elements = static_cast<std::size_t>(s.a) * s.b * s.c;
            blocks.output_elements = static_cast<std::size_t>(s.a) * oh * ow;
            break;
        }
        case LayerSpec::Kind::BatchNorm1d:
            make_params(s, blocks, 2U * static_cast<std::size_t>(s.a), 2U * static_cast<std::size_t>(s.a), seed);
            blocks.input = TensorShape { 1, 1, s.a };
            blocks.input_elements = blocks.output_elements = s.a;
            break;
        case LayerSpec::Kind::BatchNorm2d:
            make_params(s, blocks, 2U * static_cast<std::size_t>(s.a), 2U * static_cast<std::size_t>(s.a), seed);
            blocks.input = TensorShape { s.a, 1, s.b };
            blocks.input_elements = blocks.output_elements = static_cast<std::size_t>(s.a) * s.b;
            break;
        case LayerSpec::Kind::AdaptiveAvgPool1d:
            blocks.input = TensorShape { s.a, 1, s.b };
            blocks.input_elements = static_cast<std::size_t>(s.a) * s.b;
            blocks.output_elements = static_cast<std::size_t>(s.a) * s.c;
            break;
        case LayerSpec::Kind::AdaptiveAvgPool2d:
            blocks.input = TensorShape { s.a, s.b, s.c };
            blocks.input_elements = static_cast<std::size_t>(s.a) * s.b * s.c;
            blocks.output_elements = static_cast<std::size_t>(s.a) * s.d * s.e;
            break;
        case LayerSpec::Kind::Add:
        case LayerSpec::Kind::Mul:
            blocks.input = TensorShape { std::max<std::uint32_t>(s.c, 1U), 1, s.a / std::max<std::uint32_t>(s.c, 1U) };
            blocks.input_elements = blocks.output_elements = s.a;
            break;
        case LayerSpec::Kind::Lstm:
        case LayerSpec::Kind::Gru: {
            const std::size_t gate_rows = static_cast<std::size_t>(s.kind == LayerSpec::Kind::Lstm ? 4U : 3U) * s.b;
            make_params(s, blocks, gate_rows * (static_cast<std::size_t>(s.a) + s.b), 2U * gate_rows, seed);
            blocks.input = TensorShape { s.c, 1, s.a };
            blocks.input_elements = static_cast<std::size_t>(s.c) * s.a;
            blocks.output_elements = static_cast<std::size_t>(s.return_sequences ? s.c : 1U) * s.b;
            break;
        }
        case LayerSpec::Kind::Dropout:
        case LayerSpec::Kind::ReLU:
        case LayerSpec::Kind::Softmax:
        case LayerSpec::Kind::Flatten:
        case LayerSpec::Kind::ReLU6:
        case LayerSpec::Kind::Sigmoid:
        case LayerSpec::Kind::Tanh:
        case LayerSpec::Kind::HardSigmoid:
        case LayerSpec::Kind::HardSwish:
            blocks.input = TensorShape { 1, 1, s.a };
            blocks.input_elements = blocks.output_elements = s.a;
            break;
        }
        return blocks;
    }

    // The per-type header fields, written for the header structs of one layout. `L` names
    // the structs: Layout2Headers or Layout3Headers.
    struct Layout2Headers {
        using Linear = edgeist::LinearHeader;
        using Conv2d = edgeist::Conv2dHeader;
        using MaxPool2d = edgeist::MaxPool2dHeader;
        using Unary = edgeist::UnaryHeader;
        using BatchNorm1d = edgeist::BatchNorm1dHeader;
        using BatchNorm2d = edgeist::BatchNorm2dHeader;
        using AdaptiveAvgPool1d = edgeist::AdaptiveAvgPool1dHeader;
        using AdaptiveAvgPool2d = edgeist::AdaptiveAvgPool2dHeader;
        using Dropout = edgeist::DropoutHeader;
    };
    struct Layout3Headers {
        using Linear = edgeist::LinearHeaderV3;
        using Conv2d = edgeist::Conv2dHeaderV3;
        using MaxPool2d = edgeist::MaxPool2dHeaderV3;
        using Unary = edgeist::UnaryHeaderV3;
        using BatchNorm1d = edgeist::BatchNorm1dHeaderV3;
        using BatchNorm2d = edgeist::BatchNorm2dHeaderV3;
        using AdaptiveAvgPool1d = edgeist::AdaptiveAvgPool1dHeaderV3;
        using AdaptiveAvgPool2d = edgeist::AdaptiveAvgPool2dHeaderV3;
        using Dropout = edgeist::DropoutHeaderV3;
    };

    template <typename Header>
    void set_activation(Header& h, const LayerSpec& s)
    {
        if constexpr (requires { h.activation; }) {
            h.activation = static_cast<std::uint8_t>(s.activation);
        }
        (void)h;
        (void)s;
    }

    // The layers that exist in both layouts.
    template <typename L>
    void write_common_layer(std::vector<std::byte>& body, std::vector<std::byte>& trainable, const LayerSpec& s, const LayerBlocks& blocks,
        const BuildOptions& options, std::size_t layer_nr, const std::vector<std::uint16_t>& table)
    {
        switch (s.kind) {
        case LayerSpec::Kind::Linear:
            write_layer<typename L::Linear>(body, trainable, s, blocks, options, layer_nr, table, [&s](auto& h) {
                h.dimensionInputX = s.a;
                h.dimensionOutputX = s.b;
                set_activation(h, s);
            });
            break;
        case LayerSpec::Kind::Conv2d:
            write_layer<typename L::Conv2d>(body, trainable, s, blocks, options, layer_nr, table, [&s](auto& h) {
                h.dimensionInputX = s.d;
                h.dimensionInputY = s.c;
                h.dimensionOutputX = conv_output_size(s, s.d);
                h.dimensionOutputY = conv_output_size(s, s.c);
                h.channelsIn = static_cast<std::uint16_t>(s.a);
                h.channelsOut = static_cast<std::uint16_t>(s.b);
                h.kernelSize = { static_cast<std::uint8_t>(s.e), static_cast<std::uint8_t>(s.e) };
                h.padding = { static_cast<std::uint8_t>(s.f), static_cast<std::uint8_t>(s.f) };
                h.stride = { static_cast<std::uint8_t>(s.g), static_cast<std::uint8_t>(s.g) };
                h.dilation = { static_cast<std::uint8_t>(s.dilation), static_cast<std::uint8_t>(s.dilation) };
                h.groups = static_cast<decltype(h.groups)>(s.groups);
                set_activation(h, s);
            });
            break;
        case LayerSpec::Kind::MaxPool2d:
            write_layer<typename L::MaxPool2d>(body, trainable, s, blocks, options, layer_nr, table, [&s](auto& h) {
                h.dimensionInputX = s.c;
                h.dimensionInputY = s.b;
                h.dimensionOutputX = (s.c - s.d) / s.e + 1U;
                h.dimensionOutputY = (s.b - s.d) / s.e + 1U;
                h.channelsIn = static_cast<std::uint16_t>(s.a);
                h.channelsOut = static_cast<std::uint16_t>(s.a);
                h.kernelSize = static_cast<std::uint8_t>(s.d);
                h.stride = static_cast<std::uint8_t>(s.e);
                h.dilation = 1;
            });
            break;
        case LayerSpec::Kind::BatchNorm1d:
            write_layer<typename L::BatchNorm1d>(body, trainable, s, blocks, options, layer_nr, table, [&s](auto& h) {
                h.dimensionInputX = s.a;
                h.dimensionOutputX = s.a;
            });
            break;
        case LayerSpec::Kind::BatchNorm2d:
            write_layer<typename L::BatchNorm2d>(body, trainable, s, blocks, options, layer_nr, table, [&s](auto& h) {
                h.dimensionInputX = s.a * s.b;
                h.dimensionOutputX = s.a * s.b;
                h.channelsIn = static_cast<std::uint16_t>(s.a);
                h.channelsOut = static_cast<std::uint16_t>(s.a);
            });
            break;
        case LayerSpec::Kind::AdaptiveAvgPool1d:
            write_layer<typename L::AdaptiveAvgPool1d>(body, trainable, s, blocks, options, layer_nr, table, [&s](auto& h) {
                h.dimensionInputX = s.b;
                h.dimensionOutputX = s.c;
                h.channelsIn = static_cast<std::uint16_t>(s.a);
                h.channelsOut = static_cast<std::uint16_t>(s.a);
            });
            break;
        case LayerSpec::Kind::AdaptiveAvgPool2d:
            write_layer<typename L::AdaptiveAvgPool2d>(body, trainable, s, blocks, options, layer_nr, table, [&s](auto& h) {
                h.dimensionInputX = s.c;
                h.dimensionInputY = s.b;
                h.dimensionOutputX = s.e;
                h.dimensionOutputY = s.d;
                h.channelsIn = static_cast<std::uint16_t>(s.a);
                h.channelsOut = static_cast<std::uint16_t>(s.a);
            });
            break;
        case LayerSpec::Kind::Dropout:
            write_layer<typename L::Dropout>(body, trainable, s, blocks, options, layer_nr, table, [&s](auto& h) {
                h.dimensionInputX = s.a;
                h.dimensionOutputX = s.a;
                h.dropoutRate = s.rate;
            });
            break;
        case LayerSpec::Kind::ReLU:
        case LayerSpec::Kind::Softmax:
        case LayerSpec::Kind::Flatten:
        case LayerSpec::Kind::ReLU6:
        case LayerSpec::Kind::Sigmoid:
        case LayerSpec::Kind::Tanh:
        case LayerSpec::Kind::HardSigmoid:
        case LayerSpec::Kind::HardSwish:
            write_layer<typename L::Unary>(body, trainable, s, blocks, options, layer_nr, table, [&s](auto& h) {
                h.dimensionInputX = s.a;
                h.dimensionOutputX = s.a;
            });
            break;
        case LayerSpec::Kind::Add:
        case LayerSpec::Kind::Mul:
        case LayerSpec::Kind::Lstm:
        case LayerSpec::Kind::Gru:
            break; // layout 3 only, see write_layout3_layer()
        }
    }

    // Binary and recurrent layers.
    inline void write_layout3_layer(std::vector<std::byte>& body, std::vector<std::byte>& trainable, const LayerSpec& s, const LayerBlocks& blocks,
        const BuildOptions& options, std::size_t layer_nr, const std::vector<std::uint16_t>& table)
    {
        if (s.kind == LayerSpec::Kind::Add || s.kind == LayerSpec::Kind::Mul) {
            write_layer<edgeist::BinaryHeaderV3>(body, trainable, s, blocks, options, layer_nr, table, [&s](auto& h) {
                h.dimensionInputX = s.a;
                h.dimensionInput2X = s.b;
                h.channels = static_cast<std::uint16_t>(s.c);
                h.activation = static_cast<std::uint8_t>(s.activation);
            });
            return;
        }
        write_layer<edgeist::RecurrentHeaderV3>(body, trainable, s, blocks, options, layer_nr, table, [&s](auto& h) {
            h.inputSize = static_cast<std::uint16_t>(s.a);
            h.hiddenSize = static_cast<std::uint16_t>(s.b);
            h.timeSteps = s.c;
            h.flags = s.return_sequences ? edgeist::kRecurrentFlagReturnSequences : std::uint8_t { 0 };
        });
    }

} // namespace builder_detail

inline auto build_model(const std::vector<LayerSpec>& specs, const BuildOptions& options) -> BuiltModel
{
    using namespace edgeist;
    const bool v3 = options.layout >= kFormatLayout3;
    BuiltModel built;
    built.layout = options.layout;
    const auto layer_count = static_cast<std::uint16_t>(specs.size());
    const std::size_t fixed_header_bytes = v3 ? sizeof(ModelHeaderV3) : sizeof(ModelHeaderPrefix);

    ModelHeaderV3 header {}; // its first sizeof(ModelHeaderPrefix) bytes are the layout-2 header
    header.headerSize = static_cast<std::uint16_t>(fixed_header_bytes + layer_count * sizeof(std::uint32_t));
    header.magicNumber = kNmcfMagic;
    const std::string version = options.version.empty() ? std::string(v3 ? "03.00.00" : "02.00.00") : options.version;
    if (version.size() != header.version.size()) {
        fail("version has 8 characters", __FILE__, __LINE__, version);
    }
    for (std::size_t i = 0; i < header.version.size() && i < version.size(); ++i) {
        header.version[i] = static_cast<std::uint8_t>(version[i]);
    }
    header.layerNrs = layer_count;
    header.inputScale = options.input_scale;
    header.inputZeroPoint = options.input_zero_point;
    if (!v3 && (options.input_scale != 0.0F || options.input_zero_point != 0)) {
        fail("layout 2 has no input scale", __FILE__, __LINE__);
    }

    std::vector<std::byte> body;
    std::size_t seed = 1;
    std::size_t last_out = 0;
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const auto& s = specs[i];
        built.layer_offsets.push_back(static_cast<std::uint32_t>(header.headerSize + body.size()));
        if (!v3 && builder_detail::needs_layout3(s)) {
            fail("layout 2 can express the layer", __FILE__, __LINE__, "layer " + std::to_string(i));
        }
        std::vector<std::uint16_t> table;
        if (s.explicit_table) {
            table = s.predecessors;
        } else if (options.predecessor_tables && !s.omit_table) {
            table.push_back(static_cast<std::uint16_t>(i == 0U ? 0U : i - 1U));
        }
        const auto blocks = builder_detail::describe_layer(s, seed);
        const bool layout3_only = s.kind == LayerSpec::Kind::Add || s.kind == LayerSpec::Kind::Mul || s.kind == LayerSpec::Kind::Lstm
            || s.kind == LayerSpec::Kind::Gru;
        if (layout3_only) {
            builder_detail::write_layout3_layer(body, built.trainable, s, blocks, options, i, table);
        } else if (v3) {
            builder_detail::write_common_layer<builder_detail::Layout3Headers>(body, built.trainable, s, blocks, options, i, table);
        } else {
            builder_detail::write_common_layer<builder_detail::Layout2Headers>(body, built.trainable, s, blocks, options, i, table);
        }
        if (i == 0) {
            header.channelsIn = static_cast<std::uint16_t>(blocks.input.channels);
            header.dimensionInputY = blocks.input.height;
            header.dimensionInputX = blocks.input.width;
            built.input_elements = blocks.input_elements;
        }
        last_out = blocks.output_elements;
    }
    header.channelsOut = 1;
    header.dimensionOutputY = 1;
    header.dimensionOutputX = static_cast<std::uint32_t>(last_out);
    built.output_elements = last_out;

    const auto* raw = reinterpret_cast<const std::byte*>(&header);
    built.model.insert(built.model.end(), raw, raw + fixed_header_bytes);
    for (const auto offset : built.layer_offsets) {
        append_struct(built.model, offset);
    }
    built.model.insert(built.model.end(), body.begin(), body.end());
    return built;
}

inline auto build_model(const std::vector<LayerSpec>& specs, edgeist::DataEncodingId encoding = edgeist::DataEncodingId::Float32) -> BuiltModel
{
    BuildOptions options;
    options.encoding = encoding;
    return build_model(specs, options);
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
    std::uint8_t layout { edgeist::kFormatLayout3 }; // model-format layout the model is written in
};

// The model of a training setup.
inline auto build_model(const TrainSetup& setup) -> BuiltModel
{
    BuildOptions options;
    options.encoding = setup.encoding;
    options.layout = setup.layout;
    return build_model(setup.spec, options);
}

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
// Trains `built`, a model of setup.spec in setup.encoding, as the setup says. The overload
// below builds the model itself; pass one to train a model written with other BuildOptions.
inline auto run_single_device_training(const TrainSetup& setup, BuiltModel built) -> TrainResult
{
    TrainResult result;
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

inline auto run_single_device_training(const TrainSetup& setup) -> TrainResult
{
    return run_single_device_training(setup, build_model(setup));
}
#endif

// >>> Quantisation from the model and frozen parameter blocks (work package 7) >>> ---------------
//
// Helpers of tests/test_quantisation.cpp and tests/test_frozen_blocks.cpp. They work on a
// model that build_model() has written and need layout 3.
//
//   apply_golden_quant()      puts the quantisation parameters that tools/golden_quant.py prints
//                             for a model into the specs of the same model
//   set_maxpool_padding()     gives a MaxPool2d layer a padding (the builder writes none)
//   thaw_block()              makes one block of a layer built with .as_frozen() trainable again,
//                             so that weights and bias of a layer differ in where they live
//   split_block()             leaves a block partly frozen and partly trainable (valid as a
//                             format, not executed)
//   run_model()               inference with the activation trace
//   train_model()             training with train_sample() on a given model and configuration
//   train_partitioned()       the same over LocalPartition runtimes, with the gradient at the
//                             model input

struct TensorQuant {
    float scale { 1.0F / 64.0F }; // QuantizationConfig::activation_scale
    int zero_point { 0 };
};

inline auto spec_has_weight_scales(LayerSpec::Kind kind) -> bool
{
    return kind == LayerSpec::Kind::Linear || kind == LayerSpec::Kind::Conv2d;
}

// `quant` is { input scale, input zero point, then output scale and zero point per layer } and
// `wscales` holds, for every Linear and Conv2d layer in order, the number of its weight scales
// followed by the scales; a scale of 0 means "not specified". A layer with weight scales gets a
// float32 bias. Returns the scale and zero point of every tensor (tensor 0 is the model input)
// as the runtime uses them.
inline auto apply_golden_quant(std::vector<LayerSpec>& specs, BuildOptions& options, const std::vector<double>& quant,
    const std::vector<double>& wscales) -> std::vector<TensorQuant>
{
    std::vector<TensorQuant> tensors(specs.size() + 1U);
    if (quant.size() != 2U * (specs.size() + 1U)) {
        fail("golden quant has two values per tensor", __FILE__, __LINE__, std::to_string(quant.size()));
        return tensors;
    }
    options.input_scale = static_cast<float>(quant[0]);
    options.input_zero_point = static_cast<std::int16_t>(quant[1]);
    std::size_t cursor = 0;
    for (std::size_t i = 0; i < specs.size(); ++i) {
        const auto scale = static_cast<float>(quant[2U * (i + 1U)]);
        const auto zero_point = static_cast<int>(quant[2U * (i + 1U) + 1U]);
        if (scale != 0.0F) {
            specs[i] = specs[i].quant(scale, zero_point);
        }
        if (!spec_has_weight_scales(specs[i].kind)) {
            continue;
        }
        if (cursor >= wscales.size()) {
            fail("golden wscales has an entry per Linear and Conv2d layer", __FILE__, __LINE__, "layer " + std::to_string(i));
            return tensors;
        }
        const auto count = static_cast<std::size_t>(wscales[cursor++]);
        if (count != 0U) {
            std::vector<float> scales;
            for (std::size_t k = 0; k < count && cursor < wscales.size(); ++k) {
                scales.push_back(static_cast<float>(wscales[cursor++]));
            }
            specs[i] = specs[i].scales(scales).bias_as(edgeist::DataEncodingId::Float32);
        }
    }
    if (cursor != wscales.size()) {
        fail("golden wscales is used up", __FILE__, __LINE__);
    }
    for (std::size_t t = 0; t < tensors.size(); ++t) {
        const auto scale = static_cast<float>(quant[2U * t]);
        if (scale != 0.0F) {
            tensors[t] = TensorQuant { scale, static_cast<int>(quant[2U * t + 1U]) };
        }
    }
    return tensors;
}

inline auto parse_built(const BuiltModel& built) -> edgeist::ModelInfo
{
    edgeist::ModelInfo info;
    EXPECT_OK(edgeist::validate_model(model_span(built), trainable_span(built), &info));
    return info;
}

// Sets the padding of MaxPool2d layer `index` and the output size that follows from it. The
// specs of the layers behind it must have been written for that size.
inline void set_maxpool_padding(BuiltModel& built, std::size_t index, std::uint8_t padding)
{
    auto header = read_layer_header<edgeist::MaxPool2dHeaderV3>(built, index);
    if (built.layout != edgeist::kFormatLayout3 || header.id != static_cast<std::uint8_t>(edgeist::LayerId::MaxPool2d)) {
        fail("set_maxpool_padding needs a MaxPool2d layer of a layout-3 model", __FILE__, __LINE__);
        return;
    }
    header.padding = padding;
    header.dimensionOutputX = (header.dimensionInputX + 2U * padding - header.kernelSize) / header.stride + 1U;
    header.dimensionOutputY = (header.dimensionInputY + 2U * padding - header.kernelSize) / header.stride + 1U;
    write_layer_header(built, index, header);
}

enum class ParamBlock { Weights,
    Bias };

namespace builder_detail {
    // Applies `change` to the header of layer `index`, which has parameter blocks (layout 3).
    template <typename Change>
    void change_param_header(BuiltModel& built, std::size_t index, edgeist::LayerId id, Change&& change)
    {
        const auto apply = [&](auto header) {
            change(header);
            write_layer_header(built, index, header);
        };
        switch (id) {
        case edgeist::LayerId::Linear:
            apply(read_layer_header<edgeist::LinearHeaderV3>(built, index));
            break;
        case edgeist::LayerId::Conv2d:
            apply(read_layer_header<edgeist::Conv2dHeaderV3>(built, index));
            break;
        case edgeist::LayerId::BatchNorm1d:
            apply(read_layer_header<edgeist::BatchNorm1dHeaderV3>(built, index));
            break;
        case edgeist::LayerId::BatchNorm2d:
            apply(read_layer_header<edgeist::BatchNorm2dHeaderV3>(built, index));
            break;
        case edgeist::LayerId::LSTM:
        case edgeist::LayerId::GRU:
            apply(read_layer_header<edgeist::RecurrentHeaderV3>(built, index));
            break;
        default:
            fail("layer has parameter blocks that the helper can move", __FILE__, __LINE__, "layer " + std::to_string(index));
            break;
        }
    }

    // Moves the last `count` values of a frozen block of layer `index` to the end of the
    // trainable image and adjusts the header. The bytes in the model image are overwritten
    // where they are no longer part of the block, so reading them would be noticed.
    inline void move_to_trainable(BuiltModel& built, std::size_t index, ParamBlock block, std::size_t count)
    {
        if (built.layout != edgeist::kFormatLayout3) {
            fail("frozen block helpers need a layout-3 model", __FILE__, __LINE__);
            return;
        }
        const auto info = parse_built(built);
        if (index >= info.layers.size()) {
            fail("layer index inside the model", __FILE__, __LINE__);
            return;
        }
        const auto& layer = info.layers[index];
        const bool bias = block == ParamBlock::Bias;
        const std::size_t frozen = bias ? layer.bias_frozen : layer.weights_frozen;
        const std::size_t element = edgeist::data_encoding_bytes(bias ? layer.bias_encoding : layer.data_encoding);
        if (count == 0U || count > frozen || (bias ? layer.bias_trainable : layer.weights_trainable) != 0U) {
            fail("the block is frozen and holds the values to move", __FILE__, __LINE__, "layer " + std::to_string(index));
            return;
        }
        const std::size_t start = layer.file_offset + (bias ? layer.offsets.biasFrozenOffset : layer.offsets.weightsFrozenOffset) + (frozen - count) * element;
        const auto trainable_offset = static_cast<std::uint32_t>(built.trainable.size());
        built.trainable.insert(built.trainable.end(), built.model.begin() + static_cast<std::ptrdiff_t>(start),
            built.model.begin() + static_cast<std::ptrdiff_t>(start + count * element));
        std::fill(built.model.begin() + static_cast<std::ptrdiff_t>(start), built.model.begin() + static_cast<std::ptrdiff_t>(start + count * element),
            std::byte { 0x55 });
        change_param_header(built, index, layer.id, [&](auto& h) {
            if (bias) {
                h.biasAmountFrozen = static_cast<decltype(h.biasAmountFrozen)>(frozen - count);
                h.biasAmountTrainable = static_cast<std::uint32_t>(count);
                h.offsets.biasTrainableOffset = trainable_offset;
            } else {
                h.weightsAmountFrozen = static_cast<std::uint32_t>(frozen - count);
                h.weightsAmountTrainable = static_cast<std::uint32_t>(count);
                h.offsets.weightsTrainableOffset = trainable_offset;
            }
        });
    }
} // namespace builder_detail

// One block of a layer built with .as_frozen() becomes trainable: its values move to the end of
// the trainable image. The other block of the layer stays frozen.
inline void thaw_block(BuiltModel& built, std::size_t index, ParamBlock block)
{
    const auto info = parse_built(built);
    if (index < info.layers.size()) {
        builder_detail::move_to_trainable(built, index, block, block == ParamBlock::Bias ? info.layers[index].bias_frozen : info.layers[index].weights_frozen);
    }
}

// The last `trainable_values` values of a frozen block become trainable, the rest stays frozen.
inline void split_block(BuiltModel& built, std::size_t index, ParamBlock block, std::size_t trainable_values)
{
    builder_detail::move_to_trainable(built, index, block, trainable_values);
}

struct ModelRun {
    edgeist::Status status {};
    std::vector<float> trace; // the outputs of all layers, one after the other
    std::vector<float> output;
};

// Inference of `built` on float inputs, or on 8-bit values when `pixels` is given (inference_u8).
inline auto run_model(const BuiltModel& built, const edgeist::TrainingConfig& config, const std::vector<float>& input,
    const std::vector<std::uint8_t>* pixels = nullptr) -> ModelRun
{
    ModelRun run;
    auto trainable = built.trainable;
    std::vector<std::byte> scratch(1U << 20U);
    edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
    edgeist::SramStorage storage { edgeist::ByteSpan(trainable.data(), trainable.size()) };
    edgeist::ModelRuntime runtime;
    run.status = runtime.init(edgeist::ModelView { model_span(built), edgeist::ConstByteSpan(trainable.data(), trainable.size()) }, storage, arena, config);
    if (!run.status.ok()) {
        return run;
    }
    const auto& layers = runtime.model_view().info().layers;
    std::size_t trace_elements = 0;
    for (const auto& layer : layers) {
        std::size_t elements = 0;
        EXPECT_OK(layer.output_elements(elements));
        trace_elements += elements;
    }
    run.trace.assign(trace_elements, 0.0F);
    run.output.assign(built.output_elements, 0.0F);
    std::vector<std::uint32_t> offsets(layers.size() + 1U, 0U);
    edgeist::ActivationTraceBuffer trace { edgeist::Span<float>(run.trace.data(), run.trace.size()), edgeist::Span<std::uint32_t>(offsets.data(), offsets.size()) };
    const edgeist::Span<float> output(run.output.data(), run.output.size());
    run.status = pixels != nullptr ? runtime.inference_u8_with_trace(edgeist::ConstSpan<std::uint8_t>(pixels->data(), pixels->size()), output, trace)
                                   : runtime.inference_with_trace(edgeist::ConstSpan<float>(input.data(), input.size()), output, trace);
    return run;
}

// The same model output from one runtime per layer range; `starts` as in make_partitions().
inline auto run_partitioned_inference(const BuiltModel& built, const edgeist::TrainingConfig& config, const std::vector<std::uint32_t>& starts,
    const std::vector<float>& input) -> std::vector<float>
{
    std::vector<float> activation = input;
    for (const auto& partition : make_partitions(starts)) {
        LocalPartition node(built, config, partition);
        std::vector<float> next(node.runtime.partition_output_elements(), 0.0F);
        EXPECT_OK(node.runtime.forward_partition(edgeist::ConstSpan<float>(activation.data(), activation.size()), edgeist::Span<float>(next.data(), next.size())));
        activation = std::move(next);
    }
    return activation;
}

struct TrainingRun {
    std::vector<float> losses;
    std::vector<std::byte> trainable; // the trainable image afterwards
    std::vector<float> final_output; // inference on sample 0 afterwards
    // train_partitioned: gradient at the model input, sample after sample; empty when the first
    // partition is not planned for it (ModelRuntime::provides_input_gradient).
    std::vector<float> input_gradients;
};

struct TrainingPlan {
    edgeist::TrainingConfig config {};
    TargetMode targets { TargetMode::OneHot };
    std::size_t samples { 6 };
};

#if EDGEIST_ENABLE_TRAINING
// The backward pass of one sample over a chain of partitions (`nodes[k]->runtime`), after their
// training forwards: the last partition evaluates the loss, and every partition gets the gradient
// that the one behind it returned. A partition is asked for the gradient at its input where its
// runtime is planned for that (ModelRuntime::provides_input_gradient): always when a layer in front
// of it is trained, and everywhere in FullTraining. A partition in front of the first trained
// layer of LastLayerTraining or FrozenLayerTraining is called without gradients.
// Returns the gradient at the model input; empty when the first partition does not provide it.
template <typename Nodes>
auto backward_through_partitions(Nodes& nodes, const std::vector<float>& target, float* loss) -> std::vector<float>
{
    std::vector<float> grad;
    for (std::size_t k = nodes.size(); k-- > 0;) {
        auto& runtime = nodes[k]->runtime;
        std::vector<float> next(runtime.provides_input_gradient() ? runtime.partition_input_elements() : 0U, 0.0F);
        const auto grad_out = next.empty() ? edgeist::Span<float>() : edgeist::Span<float>(next.data(), next.size());
        if (k + 1U == nodes.size()) {
            EXPECT_OK(runtime.loss_backward_partition(edgeist::ConstSpan<float>(target.data(), target.size()), grad_out, loss));
        } else {
            const auto grad_in = grad.empty() ? edgeist::ConstSpan<float>() : edgeist::ConstSpan<float>(grad.data(), grad.size());
            EXPECT_OK(runtime.backward_partition(grad_in, grad_out));
        }
        grad = std::move(next);
    }
    return grad;
}

// Micro-batch training of `built` with train_sample(); samples and targets as in run_single_device_training().
inline auto train_model(BuiltModel built, const TrainingPlan& plan) -> TrainingRun
{
    TrainingRun result;
    std::vector<std::byte> scratch(1U << 20U);
    edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
    edgeist::SramStorage storage { edgeist::ByteSpan(built.trainable.data(), built.trainable.size()) };
    edgeist::ModelRuntime runtime;
    EXPECT_OK(runtime.init(edgeist::ModelView { model_span(built), trainable_span(built) }, storage, arena, plan.config));
    const std::size_t batch = plan.config.micro_batch_size;
    for (std::size_t start = 0; start < plan.samples; start += batch) {
        EXPECT_OK(runtime.begin_micro_batch());
        const auto count = std::min<std::size_t>(batch, plan.samples - start);
        for (std::size_t s = start; s < start + count; ++s) {
            const auto input = exact_inputs(built.input_elements, s);
            const auto target = exact_targets(built.output_elements, s, plan.targets);
            float loss = 0.0F;
            EXPECT_OK(runtime.train_sample(edgeist::ConstSpan<float>(input.data(), input.size()), edgeist::ConstSpan<float>(target.data(), target.size()), &loss));
            result.losses.push_back(loss);
        }
        EXPECT_OK(runtime.apply_updates(static_cast<std::uint32_t>(count)));
    }
    result.trainable = built.trainable;
    result.final_output.assign(built.output_elements, 0.0F);
    const auto probe = exact_inputs(built.input_elements, 0);
    EXPECT_OK(runtime.inference(edgeist::ConstSpan<float>(probe.data(), probe.size()), edgeist::Span<float>(result.final_output.data(), result.final_output.size())));
    return result;
}

// The same training over one runtime per layer range. Every partition trains its own layers;
// the trainable image returned is the union of what they own.
inline auto train_partitioned(const BuiltModel& built, const TrainingPlan& plan, const std::vector<std::uint32_t>& starts) -> TrainingRun
{
    TrainingRun result;
    // LocalPartition cannot be moved; a map constructs its elements in place and keeps them in order.
    std::map<std::size_t, LocalPartition> partitions;
    for (const auto& partition : make_partitions(starts)) {
        partitions.try_emplace(partitions.size(), built, plan.config, partition);
    }
    std::vector<LocalPartition*> nodes;
    for (auto& entry : partitions) {
        nodes.push_back(&entry.second);
    }
    const std::size_t batch = plan.config.micro_batch_size;
    // The state of the dropout generator travels with the activations, as between the nodes of a
    // cluster, so that the partitions draw the masks that one runtime draws.
    std::uint32_t rng_state = nodes.front()->runtime.dropout_rng_state();
    for (std::size_t start = 0; start < plan.samples; start += batch) {
        for (auto& node : nodes) {
            EXPECT_OK(node->runtime.begin_micro_batch());
        }
        const auto count = std::min<std::size_t>(batch, plan.samples - start);
        for (std::size_t s = start; s < start + count; ++s) {
            std::vector<float> activation = exact_inputs(built.input_elements, s);
            const auto target = exact_targets(built.output_elements, s, plan.targets);
            for (auto& node : nodes) {
                node->runtime.set_dropout_rng_state(rng_state);
                std::vector<float> next(node->runtime.partition_output_elements(), 0.0F);
                EXPECT_OK(node->runtime.forward_partition(edgeist::ConstSpan<float>(activation.data(), activation.size()),
                    edgeist::Span<float>(next.data(), next.size()), edgeist::ForwardMode::Training));
                rng_state = node->runtime.dropout_rng_state();
                activation = std::move(next);
            }
            float loss = 0.0F;
            const auto grad = backward_through_partitions(nodes, target, &loss);
            result.losses.push_back(loss);
            result.input_gradients.insert(result.input_gradients.end(), grad.begin(), grad.end());
        }
        for (auto& node : nodes) {
            EXPECT_OK(node->runtime.apply_updates(static_cast<std::uint32_t>(count)));
        }
    }
    const auto info = parse_built(built);
    result.trainable = built.trainable;
    for (auto& node : nodes) {
        copy_partition_parameters(info, node->runtime.partition(), node->trainable, result.trainable);
    }
    std::vector<float> activation = exact_inputs(built.input_elements, 0);
    for (auto& node : nodes) {
        std::vector<float> next(node->runtime.partition_output_elements(), 0.0F);
        EXPECT_OK(node->runtime.forward_partition(edgeist::ConstSpan<float>(activation.data(), activation.size()), edgeist::Span<float>(next.data(), next.size())));
        activation = std::move(next);
    }
    result.final_output = activation;
    return result;
}
#endif

// <<< Quantisation from the model and frozen parameter blocks (work package 7) <<< ---------------

// >>> Reference models of the board budget (doc/memory_budget.md) >>> -----------------------------
//
// The models whose flash and RAM numbers the documentation quotes for the NUCLEO-H563ZI.
// tests/test_board_budget.cpp checks every quoted number against the memory planner;
// tests/test_frozen_blocks.cpp and tests/test_recurrent.cpp pin the numbers of their topics
// on the same models.

// Where the parameter blocks of a reference model lie.
enum class ReferencePlacement {
    Frozen, // every block in the model image, read in place from flash
    TrainableHead, // the classifier in the trainable image, everything else frozen
    Trainable, // every block in the trainable image
};

// MobileNetV1 with width multiplier 0.25 for a 96 x 96 RGB input and two classes, as an
// exporter writes it: BatchNorm folded, ReLU6 fused, 30 layers. In int8: weights with one
// scale per output channel, float32 bias, a scale and zero point per tensor, 8-bit input
// (inference_u8, train_sample_u8). In fp32 and fp16: no quantisation parameters.
inline auto mobilenet_v1_quarter(edgeist::DataEncodingId encoding, ReferencePlacement placement) -> BuiltModel
{
    const bool int8 = encoding == edgeist::DataEncodingId::Int8;
    const auto placed = [&](LayerSpec layer, bool head) {
        if (int8) {
            layer = layer.bias_as(edgeist::DataEncodingId::Float32);
        }
        const bool frozen = placement == ReferencePlacement::Frozen || (placement == ReferencePlacement::TrainableHead && !head);
        return frozen ? layer.as_frozen() : layer;
    };
    const auto quantised = [&](LayerSpec layer, float scale, int zero_point) { return int8 ? layer.quant(scale, zero_point) : layer; };
    std::vector<LayerSpec> spec;
    const auto conv = [&](std::uint32_t cin, std::uint32_t cout, std::uint32_t size, std::uint32_t kernel, std::uint32_t stride, std::uint32_t groups) {
        auto layer = conv2d(cin, cout, size, size, kernel, kernel / 2U, stride).grouped(groups).fused(edgeist::ActivationKind::ReLU6);
        if (int8) {
            layer = layer.scales(std::vector<float>(cout, 0.01F));
        }
        spec.push_back(placed(quantised(layer, 6.0F / 255.0F, -128), false));
    };
    conv(3, 8, 96, 3, 2, 1); // stem -> 8 x 48 x 48
    struct Block {
        std::uint32_t channels_out;
        std::uint32_t stride;
    };
    std::uint32_t channels = 8;
    std::uint32_t size = 48;
    for (const auto& block : { Block { 16, 1 }, Block { 32, 2 }, Block { 32, 1 }, Block { 64, 2 }, Block { 64, 1 }, Block { 128, 2 }, Block { 128, 1 },
             Block { 128, 1 }, Block { 128, 1 }, Block { 128, 1 }, Block { 128, 1 }, Block { 256, 2 }, Block { 256, 1 } }) {
        conv(channels, channels, size, 3, block.stride, channels); // depthwise
        size /= block.stride;
        conv(channels, block.channels_out, size, 1, 1, 1); // pointwise
        channels = block.channels_out;
    }
    spec.push_back(quantised(adaptive_avgpool2d(channels, size, size, 1, 1), 6.0F / 255.0F, -128));
    spec.push_back(quantised(flatten(channels), 6.0F / 255.0F, -128));
    auto head = linear(channels, 2);
    if (int8) {
        head = head.scales({ 0.01F });
    }
    spec.push_back(placed(quantised(head, 0.1F, 0), true));
    BuildOptions options;
    options.encoding = encoding;
    if (int8) {
        options.input_scale = 1.0F / 255.0F;
        options.input_zero_point = -128;
    }
    return build_model(spec, options);
}

// A sensor classifier: 128 time steps of 9 channels into an LSTM or a GRU with 64 hidden
// units, the last state into a Linear layer with 6 outputs; fp32. `recurrent` is lstm(...)
// or gru(...) of that size.
inline auto recurrent_classifier(LayerSpec recurrent, ReferencePlacement placement) -> BuiltModel
{
    auto head = linear(recurrent.b, 6);
    if (placement != ReferencePlacement::Trainable) {
        recurrent = recurrent.as_frozen();
    }
    if (placement == ReferencePlacement::Frozen) {
        head = head.as_frozen();
    }
    return build_model({ recurrent, head });
}

// <<< Reference models of the board budget (doc/memory_budget.md) <<< -----------------------------

} // namespace testsupport
