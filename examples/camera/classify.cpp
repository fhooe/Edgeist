// edgeist-classify: a camera model (examples/camera/make_models.py) on image files, on the PC and on
// a Linux board (the Raspberry Pi Zero W), for measuring and for comparing the two.
//
//   edgeist-classify --model build/camera/mobilenet_v2 [--repeat 3] [--top 5] image.ppm ...
//   edgeist-classify --model build/camera/mobilenet_v2 build/camera/mobilenet_v2/test
//
// --model names a directory with model.hex, model_trainable.hex and labels.txt. An image is a
// binary PPM (P6, 8-bit RGB) of any size; a directory stands for its *.ppm files. Each image goes
// through what the camera application does with a frame: the centred crop of the model's aspect
// ratio, scaled to the model input (edgeist::image::center_crop_resize), then inference (a float
// model gets the pixel values as floats, an int8 model the bytes, ModelRuntime::inference_u8).
// For every image it prints the best classes, the time of one inference (the fastest of --repeat
// runs) and the FNV-1a hash of the output bytes: the same hash on the PC and on the board means
// the same bits. It also prints the memory plan of the model. With --layers it adds where the time
// goes: the time of every kind of layer (a 1x1, depthwise or other convolution, Add, Linear, ...),
// summed over all runs of all images (ModelRuntime::set_layer_observer).

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "edgeist/edgeist.hpp"

namespace {

auto read_file(const std::filesystem::path& path, std::vector<std::byte>& bytes) -> bool
{
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return false;
    }
    const std::vector<char> data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    bytes.resize(data.size());
    if (!data.empty()) {
        std::memcpy(bytes.data(), data.data(), data.size());
    }
    return true;
}

struct Image {
    std::size_t width { 0 };
    std::size_t height { 0 };
    std::vector<std::uint8_t> rgb;
};

// Next token of a PPM header: skips white space and # comments.
auto ppm_token(std::istream& in) -> std::string
{
    std::string token;
    char c = 0;
    while (in.get(c)) {
        if (c == '#') {
            std::string comment;
            std::getline(in, comment);
        } else if (std::isspace(static_cast<unsigned char>(c)) == 0) {
            token.push_back(c);
            break;
        }
    }
    while (in.get(c) && std::isspace(static_cast<unsigned char>(c)) == 0) {
        token.push_back(c);
    }
    return token; // the single white space after the last header token has been consumed
}

auto read_ppm(const std::filesystem::path& path, Image& image, std::string& error) -> bool
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "cannot open";
        return false;
    }
    if (ppm_token(in) != "P6") {
        error = "not a binary PPM (P6)";
        return false;
    }
    const auto width = std::stoul(ppm_token(in));
    const auto height = std::stoul(ppm_token(in));
    const auto maximum = std::stoul(ppm_token(in));
    if (width == 0U || height == 0U || width > 16384U || height > 16384U || maximum != 255U) {
        error = "unsupported size or depth (8-bit RGB expected)";
        return false;
    }
    image.width = width;
    image.height = height;
    image.rgb.resize(width * height * 3U);
    in.read(reinterpret_cast<char*>(image.rgb.data()), static_cast<std::streamsize>(image.rgb.size()));
    if (static_cast<std::size_t>(in.gcount()) != image.rgb.size()) {
        error = "shorter than its header says";
        return false;
    }
    return true;
}

auto fnv1a(const void* data, std::size_t bytes) -> std::uint64_t
{
    std::uint64_t hash = 14695981039346656037ULL;
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) {
        hash = (hash ^ p[i]) * 1099511628211ULL;
    }
    return hash;
}

// The time of every layer, summed: the runtime calls observe() after each one.
struct LayerClock {
    std::vector<double> ms;
    std::chrono::steady_clock::time_point last;
};

void observe(void* context, std::size_t layer) noexcept
{
    auto* clock = static_cast<LayerClock*>(context);
    const auto now = std::chrono::steady_clock::now();
    if (layer < clock->ms.size()) {
        clock->ms[layer] += std::chrono::duration<double, std::milli>(now - clock->last).count();
    }
    clock->last = now;
}

auto layer_kind(const edgeist::LayerInfo& layer) -> std::string
{
    std::string kind(edgeist::layer_name(layer.id));
    if (layer.id == edgeist::LayerId::Conv2d) {
        const std::string size = std::to_string(layer.kernel[0]) + "x" + std::to_string(layer.kernel[1]);
        if (layer.groups > 1U && layer.groups == layer.input.channels && layer.groups == layer.output.channels) {
            kind += " depthwise " + size;
        } else {
            kind += " " + size;
        }
    }
    return kind;
}

// The execution type of the model: the encoding of its parameters (float32, float16 or int8).
auto model_data_type(const edgeist::ModelInfo& info) -> edgeist::NumericDataType
{
    for (const auto& layer : info.layers) {
        if (layer.has_params()) {
            return edgeist::data_encoding_to_numeric_type(layer.data_encoding);
        }
    }
    return edgeist::NumericDataType::Float32;
}

auto usage() -> int
{
    std::fprintf(stderr, "usage: edgeist-classify --model <dir with model.hex, model_trainable.hex, labels.txt> [--repeat N] [--top K] [--layers] <image.ppm|dir> ...\n");
    return 2;
}

} // namespace

auto main(int argc, char** argv) -> int
{
    std::filesystem::path model_dir;
    std::vector<std::filesystem::path> inputs;
    unsigned repeat = 1;
    std::size_t top = 5;
    bool layers = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--model" && i + 1 < argc) {
            model_dir = argv[++i];
        } else if (arg == "--repeat" && i + 1 < argc) {
            repeat = static_cast<unsigned>(std::max(1L, std::strtol(argv[++i], nullptr, 10)));
        } else if (arg == "--layers") {
            layers = true;
        } else if (arg == "--top" && i + 1 < argc) {
            top = static_cast<std::size_t>(std::max(1L, std::strtol(argv[++i], nullptr, 10)));
        } else if (!arg.empty() && arg[0] != '-') {
            inputs.emplace_back(arg);
        } else {
            return usage();
        }
    }
    if (model_dir.empty() || inputs.empty()) {
        return usage();
    }

    std::vector<std::byte> model;
    std::vector<std::byte> factory;
    if (!read_file(model_dir / "model.hex", model) || !read_file(model_dir / "model_trainable.hex", factory)) {
        std::fprintf(stderr, "cannot read %s/model.hex and model_trainable.hex\n", model_dir.c_str());
        return 1;
    }
    std::vector<std::string> labels;
    {
        std::ifstream file(model_dir / "labels.txt");
        for (std::string line; std::getline(file, line);) {
            labels.push_back(line);
        }
    }
    edgeist::ModelInfo info;
    if (const auto status = edgeist::validate_model(edgeist::ConstByteSpan(model.data(), model.size()), edgeist::ConstByteSpan(factory.data(), factory.size()), &info);
        !status.ok()) {
        std::fprintf(stderr, "model: %s\n", std::string(status.message).c_str());
        return 1;
    }
    std::size_t inputs_count = 0;
    std::size_t classes = 0;
    (void)info.input.elements(inputs_count);
    (void)info.output.elements(classes);
    if (info.input.channels != 3U || info.input.height < 2U || info.input.width < 2U || classes == 0U) {
        std::fprintf(stderr, "not a camera model: the input must be 3 x H x W\n");
        return 1;
    }
    const std::size_t height = info.input.height;
    const std::size_t width = info.input.width;
    const bool u8 = info.input_scale != 0.0F;

    edgeist::TrainingConfig config;
    config.mode = edgeist::RuntimeMode::InferenceOnly;
    config.inference_data_type = model_data_type(info);
    config.training_data_type = config.inference_data_type;
    edgeist::MemoryReport report;
    if (const auto status = edgeist::MemoryPlanner::estimate(info, config, report); !status.ok()) {
        std::fprintf(stderr, "memory plan: %s\n", std::string(status.message).c_str());
        return 1;
    }
    const char* type = config.inference_data_type == edgeist::NumericDataType::Int8 ? "int8"
        : config.inference_data_type == edgeist::NumericDataType::Float16                ? "float16"
                                                                                          : "float32";
    std::printf("Model %s: %zu layers, %s, input 3 x %zu x %zu (%s), %zu classes; model image %zu bytes, trainable image %zu bytes, arena %zu bytes\n",
        model_dir.c_str(), info.layers.size(), type, height, width, u8 ? "the bytes, inference_u8" : "pixel values as floats", classes, model.size(),
        factory.size(), report.total_peak_sram_bytes);
    std::vector<std::byte> arena_bytes(report.total_peak_sram_bytes + 4096U);
    std::vector<std::byte> weights(factory);
    edgeist::ScratchArena arena { edgeist::ByteSpan(arena_bytes.data(), arena_bytes.size()) };
    edgeist::SramStorage storage { edgeist::ByteSpan(weights.data(), weights.size()) };
    edgeist::ModelRuntime runtime;
    const edgeist::PartitionConfig whole { 0U, static_cast<std::uint32_t>(info.layers.size()) };
    if (const auto status = runtime.init(edgeist::ModelView { edgeist::ConstByteSpan(model.data(), model.size()), edgeist::ConstByteSpan(weights.data(), weights.size()) },
            storage, arena, config, whole);
        !status.ok()) {
        std::fprintf(stderr, "runtime init: %s\n", std::string(status.message).c_str());
        return 1;
    }

    LayerClock clock;
    if (layers) {
        clock.ms.assign(info.layers.size(), 0.0);
        runtime.set_layer_observer(observe, &clock);
    }

    std::vector<std::filesystem::path> files;
    for (const auto& input : inputs) {
        if (std::filesystem::is_directory(input)) {
            for (const auto& entry : std::filesystem::directory_iterator(input)) {
                if (entry.path().extension() == ".ppm") {
                    files.push_back(entry.path());
                }
            }
        } else {
            files.push_back(input);
        }
    }
    std::sort(files.begin(), files.end());
    std::vector<std::uint8_t> planes(inputs_count);
    std::vector<float> pixels(inputs_count);
    std::vector<float> output(classes);
    std::vector<std::size_t> order(classes);
    int failures = 0;
    for (const auto& file : files) {
        Image image;
        std::string error;
        if (!read_ppm(file, image, error)) {
            std::printf("%s: %s\n", file.c_str(), error.c_str());
            ++failures;
            continue;
        }
        const edgeist::image::Rgb8View view { image.rgb.data(), image.width, image.height, 0U };
        if (const auto status = edgeist::image::center_crop_resize(view, width, height, edgeist::Span<std::uint8_t>(planes.data(), planes.size()));
            !status.ok()) {
            std::printf("%s: %s\n", file.c_str(), std::string(status.message).c_str());
            ++failures;
            continue;
        }
        (void)edgeist::image::pixels_to_float(edgeist::ConstSpan<std::uint8_t>(planes.data(), planes.size()), edgeist::Span<float>(pixels.data(), pixels.size()));
        double best_ms = 1.0e30;
        edgeist::Status status = edgeist::Status::success();
        for (unsigned r = 0; r < repeat && status.ok(); ++r) {
            const auto started = std::chrono::steady_clock::now();
            clock.last = started;
            status = u8 ? runtime.inference_u8(edgeist::ConstSpan<std::uint8_t>(planes.data(), planes.size()), edgeist::Span<float>(output.data(), output.size()))
                        : runtime.inference(edgeist::ConstSpan<float>(pixels.data(), pixels.size()), edgeist::Span<float>(output.data(), output.size()));
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
            best_ms = std::min(best_ms, ms);
        }
        if (!status.ok()) {
            std::printf("%s: inference: %s\n", file.c_str(), std::string(status.message).c_str());
            ++failures;
            continue;
        }
        for (std::size_t k = 0; k < classes; ++k) {
            order[k] = k;
        }
        const std::size_t shown = std::min(top, classes);
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(shown), order.end(),
            [&](std::size_t a, std::size_t b) { return output[a] > output[b] || (output[a] == output[b] && a < b); });
        std::ostringstream best;
        for (std::size_t k = 0; k < shown; ++k) {
            const std::size_t c = order[k];
            char probability[32];
            std::snprintf(probability, sizeof(probability), " %.3f", static_cast<double>(output[c]));
            best << (k == 0 ? "" : ", ") << (c < labels.size() ? labels[c] : std::to_string(c)) << probability;
        }
        std::printf("%s: %s | %.1f ms | hash %016llx\n", file.filename().c_str(), best.str().c_str(), best_ms,
            static_cast<unsigned long long>(fnv1a(output.data(), output.size() * sizeof(float))));
    }
    if (layers) {
        // By kind of layer, the largest share first.
        std::vector<std::pair<std::string, std::pair<double, unsigned>>> kinds;
        double total = 0.0;
        for (std::size_t i = 0; i < info.layers.size(); ++i) {
            const std::string kind = layer_kind(info.layers[i]);
            auto it = std::find_if(kinds.begin(), kinds.end(), [&](const auto& entry) { return entry.first == kind; });
            if (it == kinds.end()) {
                kinds.emplace_back(kind, std::make_pair(0.0, 0U));
                it = kinds.end() - 1;
            }
            it->second.first += clock.ms[i];
            ++it->second.second;
            total += clock.ms[i];
        }
        std::sort(kinds.begin(), kinds.end(), [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
        const double runs = static_cast<double>(files.size() * repeat);
        std::printf("Time per inference by kind of layer (mean of %.0f runs, %.1f ms in all):\n", runs, total / runs);
        for (const auto& [kind, value] : kinds) {
            std::printf("  %-24s %3u layers %9.2f ms %5.1f %%\n", kind.c_str(), value.second, value.first / runs, 100.0 * value.first / total);
        }
    }
    return failures == 0 ? 0 : 1;
}
