// Host benchmark: the Conv2d and Linear kernels against the loops they replaced.
//
//   cmake --preset host-release && cmake --build --preset host-release --target edgeist_conv_bench
//   build/host-release/tests/edgeist_conv_bench            # forward, fp32 and int8
//   build/host-release/tests/edgeist_conv_bench --all      # also fp16, the backward pass and Linear
//
// The shapes are layers of MobileNetV1 with width multiplier 0.25 for a 96x96 RGB input:
// the first 3x3 convolution with stride 2, and a depthwise 3x3 and a pointwise 1x1
// convolution at three resolutions. "old" is the implementation before the fast paths
// (tests/reference_layers.hpp), "new" the kernel of the runtime; both are compiled with the
// options of the build and produce the same bytes, which is checked.
//
// These are numbers of the build machine. They say how much work the new loops save per
// multiplication; they are not the times of a microcontroller, where there is no
// vectorisation, no out-of-order execution and a different cost of every operation.
//
// Not a CTest test: it measures, it does not assert anything but identical results.
#include "reference_layers.hpp"

#include "edgeist/edgeist.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using edgeist::ConstSpan;
using edgeist::ConstTypedTensorView;
using edgeist::MutableTypedTensorView;
using edgeist::NumericDataType;
using edgeist::Span;
using edgeist::layers::Conv2DLayer;
using edgeist::layers::Conv2DParams;
using edgeist::layers::Conv2DPath;
using edgeist::layers::LinearLayer;

constexpr float kScale = 1.0F / 64.0F;

// Deterministic content: values between -1 and 1 in the tensor's type.
auto make_tensor(NumericDataType type, std::size_t elements, std::uint32_t seed) -> std::vector<std::byte>
{
    std::vector<std::byte> bytes(edgeist::typed_tensor_bytes(elements, type));
    MutableTypedTensorView view { edgeist::ByteSpan(bytes.data(), bytes.size()), type, elements, kScale };
    std::uint32_t state = seed * 2654435761U + 12345U;
    for (std::size_t i = 0; i < elements; ++i) {
        state = state * 1664525U + 1013904223U;
        const float value = static_cast<float>(static_cast<int>(state >> 16U) % 2001 - 1000) / 1000.0F;
        (void)edgeist::write_typed_value(view, i, value);
    }
    return bytes;
}

auto const_view(const std::vector<std::byte>& bytes, NumericDataType type) -> ConstTypedTensorView
{
    return { edgeist::ConstByteSpan(bytes.data(), bytes.size()), type, bytes.size() / edgeist::numeric_data_type_bytes(type), kScale };
}

auto mutable_view(std::vector<std::byte>& bytes, NumericDataType type) -> MutableTypedTensorView
{
    return { edgeist::ByteSpan(bytes.data(), bytes.size()), type, bytes.size() / edgeist::numeric_data_type_bytes(type), kScale };
}

// Milliseconds of one call: the best of several batches, each long enough to be measured.
template <typename Call>
auto time_ms(Call&& call, double batch_seconds) -> double
{
    using clock = std::chrono::steady_clock;
    std::size_t calls = 1;
    for (;;) { // calibrate the batch size
        const auto start = clock::now();
        for (std::size_t i = 0; i < calls; ++i) {
            call();
        }
        const double seconds = std::chrono::duration<double>(clock::now() - start).count();
        if (seconds >= batch_seconds || calls >= (1U << 24U)) {
            break;
        }
        calls *= 2U;
    }
    double best = 1.0e300;
    for (int batch = 0; batch < 5; ++batch) {
        const auto start = clock::now();
        for (std::size_t i = 0; i < calls; ++i) {
            call();
        }
        const double seconds = std::chrono::duration<double>(clock::now() - start).count();
        best = std::min(best, seconds / static_cast<double>(calls));
    }
    return best * 1000.0;
}

struct Layer {
    const char* name;
    Conv2DParams params;
};

// cin, cout, input h x w, output h x w, kernel h x w, padding, stride, dilation, groups
auto conv_layer(const char* name, std::uint32_t cin, std::uint32_t cout, std::uint32_t in, std::uint32_t out, std::uint32_t kernel, std::uint32_t pad,
    std::uint32_t stride, std::uint32_t groups) -> Layer
{
    return { name, Conv2DParams { cin, cout, in, in, out, out, kernel, kernel, pad, pad, stride, stride, 1, 1, groups, edgeist::ActivationKind::ReLU6 } };
}

auto layers() -> std::vector<Layer>
{
    return {
        conv_layer("conv 3x3/2   3->8    96->48", 3, 8, 96, 48, 3, 1, 2, 1),
        conv_layer("dw   3x3     8       48x48", 8, 8, 48, 48, 3, 1, 1, 8),
        conv_layer("pw   1x1     8->16   48x48", 8, 16, 48, 48, 1, 0, 1, 1),
        conv_layer("dw   3x3/2   16      48->24", 16, 16, 48, 24, 3, 1, 2, 16),
        conv_layer("dw   3x3     64      12x12", 64, 64, 12, 12, 3, 1, 1, 64),
        conv_layer("pw   1x1     64->64  12x12", 64, 64, 12, 12, 1, 0, 1, 1),
        conv_layer("dw   3x3     128     6x6", 128, 128, 6, 6, 3, 1, 1, 128),
        conv_layer("pw   1x1     128->128 6x6", 128, 128, 6, 6, 1, 0, 1, 1),
    };
}

auto path_name(Conv2DPath path) -> const char*
{
    switch (path) {
    case Conv2DPath::Depthwise:
        return "depthwise";
    case Conv2DPath::Pointwise:
        return "pointwise";
    case Conv2DPath::Generic:
        break;
    }
    return "generic";
}

int g_mismatches = 0;

void report(const std::string& name, const char* what, double old_ms, double new_ms, bool identical)
{
    std::printf("| %-28s | %-22s | %9.4f | %9.4f | %6.1fx | %s |\n", name.c_str(), what, old_ms, new_ms, old_ms / new_ms, identical ? "yes" : "NO");
    g_mismatches += identical ? 0 : 1;
}

void bench_forward(const Layer& layer, NumericDataType type, double batch_seconds)
{
    const auto& p = layer.params;
    const std::size_t inputs = static_cast<std::size_t>(p.channels_in) * p.input_h * p.input_w;
    const std::size_t outputs = static_cast<std::size_t>(p.channels_out) * p.output_h * p.output_w;
    const std::size_t weights = static_cast<std::size_t>(p.channels_out) * (p.channels_in / p.groups) * p.kernel_h * p.kernel_w;
    const auto x = make_tensor(type, inputs, 1);
    const auto w = make_tensor(type, weights, 2);
    const auto b = make_tensor(type, p.channels_out, 3);
    std::vector<std::byte> old_out(edgeist::typed_tensor_bytes(outputs, type));
    std::vector<std::byte> new_out(old_out.size());
    const double old_ms = time_ms(
        [&] { (void)reference::conv2d_forward(const_view(x, type), const_view(w, type), const_view(b, type), mutable_view(old_out, type), p); },
        batch_seconds);
    const double new_ms = time_ms(
        [&] { (void)Conv2DLayer::forward(const_view(x, type), const_view(w, type), const_view(b, type), mutable_view(new_out, type), p); },
        batch_seconds);
    const std::string what = std::string(edgeist::numeric_data_type_name(type)) + " forward, " + path_name(Conv2DLayer::path(p));
    report(layer.name, what.c_str(), old_ms, new_ms, old_out == new_out);
}

void bench_backward(const Layer& layer, NumericDataType type, double batch_seconds)
{
    const auto& p = layer.params;
    const std::size_t inputs = static_cast<std::size_t>(p.channels_in) * p.input_h * p.input_w;
    const std::size_t outputs = static_cast<std::size_t>(p.channels_out) * p.output_h * p.output_w;
    const std::size_t weights = static_cast<std::size_t>(p.channels_out) * (p.channels_in / p.groups) * p.kernel_h * p.kernel_w;
    const auto x = make_tensor(type, inputs, 1);
    const auto w = make_tensor(type, weights, 2);
    const auto g_bytes = make_tensor(NumericDataType::Float32, outputs, 4);
    std::vector<float> grad_output(outputs);
    std::memcpy(grad_output.data(), g_bytes.data(), g_bytes.size());
    std::vector<float> old_gi(inputs), old_gw(weights), old_gb(p.channels_out), new_gi(inputs), new_gw(weights), new_gb(p.channels_out);
    const double old_ms = time_ms(
        [&] {
            (void)reference::conv2d_backward(const_view(x, type), ConstSpan<float>(grad_output), const_view(w, type), Span<float>(old_gi),
                Span<float>(old_gw), Span<float>(old_gb), p, false, true);
        },
        batch_seconds);
    const double new_ms = time_ms(
        [&] {
            (void)Conv2DLayer::backward(const_view(x, type), ConstSpan<float>(grad_output), const_view(w, type), Span<float>(new_gi), Span<float>(new_gw),
                Span<float>(new_gb), p, false, true);
        },
        batch_seconds);
    const bool identical = std::memcmp(old_gi.data(), new_gi.data(), inputs * sizeof(float)) == 0
        && std::memcmp(old_gw.data(), new_gw.data(), weights * sizeof(float)) == 0
        && std::memcmp(old_gb.data(), new_gb.data(), old_gb.size() * sizeof(float)) == 0;
    const std::string what = std::string(edgeist::numeric_data_type_name(type)) + " backward, " + path_name(Conv2DLayer::path(p));
    report(layer.name, what.c_str(), old_ms, new_ms, identical);
}

void bench_linear(std::uint32_t inputs, std::uint32_t outputs, NumericDataType type, double batch_seconds)
{
    const auto x = make_tensor(type, inputs, 1);
    const auto w = make_tensor(type, static_cast<std::size_t>(inputs) * outputs, 2);
    const auto b = make_tensor(type, outputs, 3);
    std::vector<std::byte> old_out(edgeist::typed_tensor_bytes(outputs, type));
    std::vector<std::byte> new_out(old_out.size());
    const double old_ms = time_ms(
        [&] {
            (void)reference::linear_forward(const_view(x, type), const_view(w, type), const_view(b, type), mutable_view(old_out, type), inputs, outputs,
                edgeist::ActivationKind::None);
        },
        batch_seconds);
    const double new_ms = time_ms(
        [&] { (void)LinearLayer::forward(const_view(x, type), const_view(w, type), const_view(b, type), mutable_view(new_out, type), inputs, outputs); },
        batch_seconds);
    const std::string name = "linear " + std::to_string(inputs) + "->" + std::to_string(outputs);
    const std::string what = std::string(edgeist::numeric_data_type_name(type)) + " forward";
    report(name, what.c_str(), old_ms, new_ms, old_out == new_out);

    const auto g_bytes = make_tensor(NumericDataType::Float32, outputs, 4);
    std::vector<float> grad_output(outputs);
    std::memcpy(grad_output.data(), g_bytes.data(), g_bytes.size());
    const std::size_t weights = static_cast<std::size_t>(inputs) * outputs;
    std::vector<float> old_gi(inputs), old_gw(weights), old_gb(outputs), new_gi(inputs), new_gw(weights), new_gb(outputs);
    const double old_back = time_ms(
        [&] {
            (void)reference::linear_backward(const_view(x, type), ConstSpan<float>(grad_output), const_view(w, type), Span<float>(old_gi),
                Span<float>(old_gw), Span<float>(old_gb), inputs, outputs, false);
        },
        batch_seconds);
    const double new_back = time_ms(
        [&] {
            (void)LinearLayer::backward(const_view(x, type), ConstSpan<float>(grad_output), const_view(w, type), Span<float>(new_gi), Span<float>(new_gw),
                Span<float>(new_gb), inputs, outputs, false);
        },
        batch_seconds);
    const bool identical = std::memcmp(old_gi.data(), new_gi.data(), inputs * sizeof(float)) == 0
        && std::memcmp(old_gw.data(), new_gw.data(), weights * sizeof(float)) == 0 && std::memcmp(old_gb.data(), new_gb.data(), outputs * sizeof(float)) == 0;
    const std::string back = std::string(edgeist::numeric_data_type_name(type)) + " backward";
    report(name, back.c_str(), old_back, new_back, identical);
}

} // namespace

int main(int argc, char** argv)
{
    bool all = false;
    double batch_seconds = 0.05;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--all") {
            all = true;
        } else if (arg == "--quick") {
            batch_seconds = 0.002;
        } else {
            std::printf("usage: %s [--all] [--quick]\n", argv[0]);
            return 2;
        }
    }
#ifndef __OPTIMIZE__
    std::printf("NOTE: this binary was built without optimisation; use the host-release preset for numbers.\n");
#endif
    std::printf("Host numbers (this machine), milliseconds per call, best of 5 batches. Not microcontroller times.\n\n");
    std::printf("| %-28s | %-22s | %9s | %9s | %7s | %s |\n", "layer", "type, pass, path", "old ms", "new ms", "old/new", "identical");
    std::printf("| --- | --- | ---: | ---: | ---: | --- |\n");
    std::vector<NumericDataType> types { NumericDataType::Float32, NumericDataType::Int8 };
    if (all) {
        types.insert(types.begin() + 1, NumericDataType::Float16);
    }
    for (const auto& layer : layers()) {
        for (const auto type : types) {
            bench_forward(layer, type, batch_seconds);
        }
    }
    if (all) {
        for (const auto& layer : layers()) {
            for (const auto type : { NumericDataType::Float32, NumericDataType::Int8 }) {
                bench_backward(layer, type, batch_seconds);
            }
        }
        for (const auto type : types) {
            bench_linear(256, 10, type, batch_seconds);
        }
    }
    if (g_mismatches != 0) {
        std::printf("\n%d result(s) differ between old and new\n", g_mismatches);
        return 1;
    }
    return 0;
}
