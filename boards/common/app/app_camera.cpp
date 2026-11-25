// The camera application (EDGEIST_BOARD_APP=camera): the camera of the board as a data source of
// Edgeist, for classifying what it sees and for training on the board with labels that come over the
// network.
//
// The camera (edgeist_camera.h) delivers frames of EDGEIST_BOARD_CAMERA_WIDTH x _HEIGHT at about
// EDGEIST_BOARD_CAMERA_FPS. Whenever the model is ready, the newest frame is cut to the aspect ratio
// of the model input and scaled to it (edgeist::image::center_crop_resize) and classified. The model
// is a camera model (examples/camera/make_models.py): 3 x H x W pixel values in, the probabilities of
// its classes out (it ends in a Softmax); a float model gets the pixel values as floats, an int8 model
// the bytes (inference_u8). The names of the classes are embedded with it (labels.txt). Commands over
// the network (edgeist_net_command(): UDP port EDGEIST_BOARD_COMMAND_PORT,
// boards/common/tools/sensor_teach.py), each answered to its sender:
//   info            model, input, classes, camera, checkpoint generation, time of a classification
//   watch on|off    every classification as an answer (best classes, probabilities, time)
//   label <k>|off   the following frames train the model with class k: micro batches of
//                   EDGEIST_BOARD_BATCH_SIZE frames, SGD with EDGEIST_BOARD_LEARNING_RATE. Only the
//                   last layer is trained (LastLayerTraining): the backward pass ends there, the
//                   features of the frozen layers in front are the network's
//   save            the trained weights as a new checkpoint generation (they survive a restart)
//   forget          the factory weights again (the checkpoints stay until the next save)
//   snapshot        the model input of the newest frame as a PPM file on the board (its path is
//                   the answer): what the model sees
// The best class goes into the network as a result (edgeist_net_result()): when it changes, and again
// every two seconds; the boards with a display show it. A change also goes to the console.
//
// Every classified frame also goes to the clients of the stream (edgeist_net_stream_*(): TCP port
// EDGEIST_BOARD_STREAM_PORT, boards/common/tools/camera_stream.py), what the model saw, as one line
// of JSON and then the pixels:
//   {"stream":"camera","board":"RPI-ZERO-W","camera":"ov5647","frame":812,"classified":160,
//    "time_ms":231500,"inference_ms":1312,"width":224,"height":224,"format":"rgb8","bytes":150528,
//    "top":[{"class":818,"name":"spotlight","p":0.2254},...],"label":-1,"generation":0}
//   150528 bytes: R, G, B of each pixel, row after row from the top
// ("label": the class the frames train, -1: none).
//
// The model and its factory weights are read in place, the checkpoints handled as in the other
// applications. The arena is sized by the memory planner for the model at start (this application
// runs on a board with an operating system; EDGEIST_BOARD_ARENA_BYTES does not apply).

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "app_common.hpp"
#include "edgeist_app.h"
#include "edgeist_board.h"
#include "edgeist_board_config.h"
#include "edgeist_camera.h"
#include "edgeist_net.h"
#include "edgeist_results.h"
#include "retraining.hpp" // source_name()

extern "C" {
// assets.S
extern const std::uint8_t edgeist_model_start[];
extern const std::uint8_t edgeist_model_end[];
extern const std::uint8_t edgeist_trainable_start[];
extern const std::uint8_t edgeist_trainable_end[];
extern const std::uint8_t edgeist_labels_start[];
extern const std::uint8_t edgeist_labels_end[];
}

namespace {

using namespace edgeist::app;
using edgeist::ByteSpan;
using edgeist::ConstByteSpan;
using edgeist::ConstSpan;
using edgeist::Span;

constexpr std::size_t kShown = 3; // classes in a watch answer and on the console
constexpr std::uint32_t kFrameWaitMs = 200U;
constexpr std::uint32_t kTimingEvery = 10U; // classifications per timing line on the console

// `value` with `places` decimals (at most 4) into `out`, formatted with integers: newlib-nano, the C
// library of the bare-metal boards, prints no floating point ("%.3f" stays empty there). Rounded
// half up; "nan" for no number, "inf" for a magnitude of 10^9 or more.
auto decimals(char* out, std::size_t size, float value, unsigned places) noexcept -> void
{
    static constexpr std::array<std::uint32_t, 5> kScale { 1U, 10U, 100U, 1000U, 10000U };
    places = std::min<unsigned>(places, static_cast<unsigned>(kScale.size() - 1U));
    if (value != value) {
        std::snprintf(out, size, "nan");
        return;
    }
    const char* const sign = value < 0.0F ? "-" : "";
    const double magnitude = value < 0.0F ? -static_cast<double>(value) : static_cast<double>(value);
    if (magnitude >= 1.0e9) {
        std::snprintf(out, size, "%sinf", sign);
        return;
    }
    const std::uint32_t scale = kScale[places];
    const auto scaled = static_cast<std::uint64_t>(magnitude * scale + 0.5);
    const auto whole = static_cast<unsigned long>(scaled / scale);
    const auto fraction = static_cast<unsigned long>(scaled % scale);
    switch (places) {
    case 0U:
        std::snprintf(out, size, "%s%lu", sign, whole);
        break;
    case 1U:
        std::snprintf(out, size, "%s%lu.%01lu", sign, whole, fraction);
        break;
    case 2U:
        std::snprintf(out, size, "%s%lu.%02lu", sign, whole, fraction);
        break;
    case 3U:
        std::snprintf(out, size, "%s%lu.%03lu", sign, whole, fraction);
        break;
    default:
        std::snprintf(out, size, "%s%lu.%04lu", sign, whole, fraction);
        break;
    }
}

// One line of text for an answer or a status line, cut at its size.
class Line {
public:
    auto clear() noexcept -> Line&
    {
        used_ = 0U;
        text_[0] = '\0';
        return *this;
    }
    auto text(const char* value) noexcept -> Line& { return format("%s", value); }
    auto number(unsigned long value) noexcept -> Line& { return format("%lu", value); }
    auto milli(float value) noexcept -> Line&
    {
        std::array<char, 24> digits {};
        decimals(digits.data(), digits.size(), value, 3U);
        return text(digits.data());
    }
    template <typename... Args>
    auto format(const char* pattern, Args... args) noexcept -> Line&
    {
        if (used_ + 1U < text_.size()) {
            const int n = std::snprintf(text_.data() + used_, text_.size() - used_, pattern, args...);
            if (n > 0) {
                used_ = std::min(text_.size() - 1U, used_ + static_cast<std::size_t>(n));
            }
        }
        return *this;
    }
    [[nodiscard]] auto c_str() const noexcept -> const char* { return text_.data(); }
    // Sends the line (with a line end) to the sender of the last command.
    auto reply() noexcept -> void
    {
        text("\n");
        edgeist_net_reply(text_.data(), used_);
    }

private:
    std::array<char, 1000> text_ {};
    std::size_t used_ { 0 };
};

struct App {
    std::size_t classes { 0 };
    std::size_t width { 0 }; // model input
    std::size_t height { 0 };
    bool u8 { false }; // int8 model: inference_u8, train_sample_u8
    std::vector<std::string> labels;
    std::vector<std::uint8_t> frame; // the camera's frame, RGB
    std::vector<std::uint8_t> planes; // the model input as bytes
    std::vector<std::uint8_t> rgb; // ... and as pixels (snapshot, stream)
    std::vector<float> input; // ... and as floats (float models)
    std::string head; // the JSON line in front of a frame of the stream
    bool stream { false }; // the stream is open
    std::vector<float> scores;
    std::vector<float> onehot;
    std::vector<std::byte> weights; // working copy of the trainable image
    ConstByteSpan factory {};
    edgeist::ModelRuntime* runtime { nullptr };
    edgeist::CheckpointManager* checkpoints { nullptr };
    std::uint32_t frames { 0 }; // classified
    std::uint32_t sequence { 0 }; // number of the camera's frame
    std::uint64_t time_us { 0 }; // of the classifications since the last timing line
    std::uint32_t last_us { 0 };
    std::size_t last_class { static_cast<std::size_t>(-1) };
    std::uint32_t reported_ms { 0 }; // when the class last went to the displays
    int label { -1 }; // class the frames are trained with; -1: none
    bool watch { false };
    std::uint32_t batch { 0 }; // frames in the open micro batch
    float batch_loss { 0.0F };
    std::uint32_t updates { 0 };
    std::uint32_t generation { 0 };
};

Line g_line;

auto label_of(const App& app, std::size_t k) noexcept -> const char*
{
    return k < app.labels.size() && !app.labels[k].empty() ? app.labels[k].c_str() : "?";
}

// The execution type of the model: the encoding of its parameters (float32, float16 or int8).
auto model_data_type(const edgeist::ModelInfo& info) noexcept -> edgeist::NumericDataType
{
    for (const auto& layer : info.layers) {
        if (layer.has_params()) {
            return edgeist::data_encoding_to_numeric_type(layer.data_encoding);
        }
    }
    return edgeist::NumericDataType::Float32;
}

// The class names: one per line of the embedded labels.txt (empty: numbers).
auto read_labels(App& app) -> void
{
    const auto labels = blob(edgeist_labels_start, edgeist_labels_end);
    std::string current;
    for (const std::byte b : labels) {
        const char c = static_cast<char>(b);
        if (c == '\n') {
            app.labels.push_back(current);
            current.clear();
        } else if (c != '\r') {
            current.push_back(c);
        }
    }
    if (!current.empty()) {
        app.labels.push_back(current);
    }
    if (app.labels.size() < app.classes) {
        for (std::size_t k = app.labels.size(); k < app.classes; ++k) {
            app.labels.push_back("class" + std::to_string(k));
        }
    }
}

// The best `count` classes, best first (ties: the lower class).
auto best_classes(const App& app, std::array<std::size_t, kShown>& best) noexcept -> std::size_t
{
    const std::size_t count = std::min(kShown, app.classes);
    for (std::size_t i = 0; i < count; ++i) {
        std::size_t pick = 0;
        float value = -1.0F;
        for (std::size_t k = 0; k < app.classes; ++k) {
            if (std::find(best.begin(), best.begin() + static_cast<std::ptrdiff_t>(i), k) != best.begin() + static_cast<std::ptrdiff_t>(i)) {
                continue;
            }
            if (app.scores[k] > value) {
                value = app.scores[k];
                pick = k;
            }
        }
        best[i] = pick;
    }
    return count;
}

// The model input (three planes) as pixels: R, G, B of each pixel, row after row.
auto interleave(App& app) noexcept -> void
{
    const std::size_t plane = app.width * app.height;
    for (std::size_t i = 0; i < plane; ++i) {
        app.rgb[3U * i] = app.planes[i];
        app.rgb[3U * i + 1U] = app.planes[plane + i];
        app.rgb[3U * i + 2U] = app.planes[2U * plane + i];
    }
}

auto append_json_string(std::string& out, const char* text) -> void
{
    out.push_back('"');
    for (const char* c = text; *c != '\0'; ++c) {
        const auto ch = static_cast<unsigned char>(*c);
        if (ch == '"' || ch == '\\') {
            out.push_back('\\');
            out.push_back(static_cast<char>(ch));
        } else if (ch < 0x20U) {
            std::array<char, 8> escaped {};
            std::snprintf(escaped.data(), escaped.size(), "\\u%04x", static_cast<unsigned>(ch));
            out += escaped.data();
        } else {
            out.push_back(static_cast<char>(ch));
        }
    }
    out.push_back('"');
}

// The frame just classified to the clients of the stream: one line of JSON, then the pixels.
auto send_frame(App& app, const std::array<std::size_t, kShown>& best, std::size_t shown) noexcept -> void
{
    interleave(app);
    std::array<char, 160> number {};
    std::string& head = app.head;
    head.assign("{\"stream\":\"camera\",\"board\":");
    append_json_string(head, board_name());
    head += ",\"camera\":";
    append_json_string(head, board_camera_name());
    std::snprintf(number.data(), number.size(),
        ",\"frame\":%lu,\"classified\":%lu,\"time_ms\":%lu,\"inference_ms\":%lu,\"width\":%lu,\"height\":%lu,\"format\":\"rgb8\",\"bytes\":%lu",
        static_cast<unsigned long>(app.sequence), static_cast<unsigned long>(app.frames), static_cast<unsigned long>(board_millis()),
        static_cast<unsigned long>(app.last_us / 1000U), static_cast<unsigned long>(app.width), static_cast<unsigned long>(app.height),
        static_cast<unsigned long>(app.rgb.size()));
    head += number.data();
    head += ",\"top\":[";
    for (std::size_t i = 0; i < shown; ++i) {
        std::snprintf(number.data(), number.size(), "%s{\"class\":%lu,\"name\":", i == 0U ? "" : ",", static_cast<unsigned long>(best[i]));
        head += number.data();
        append_json_string(head, label_of(app, best[i]));
        std::array<char, 24> p {};
        decimals(p.data(), p.size(), app.scores[best[i]], 4U);
        std::snprintf(number.data(), number.size(), ",\"p\":%s}", p.data());
        head += number.data();
    }
    std::snprintf(number.data(), number.size(), "],\"label\":%d,\"generation\":%lu}\n", app.label, static_cast<unsigned long>(app.generation));
    head += number.data();
    (void)edgeist_net_stream_send(head.data(), head.size(), app.rgb.data(), app.rgb.size());
}

#if EDGEIST_ENABLE_TRAINING
// Closes the open micro batch with its optimizer step.
auto apply_batch(App& app) noexcept -> void
{
    if (app.batch == 0U) {
        return;
    }
    check(app.runtime->apply_updates(app.batch), "optimizer step failed");
    ++app.updates;
    g_line.clear().format("train class=%lu (", static_cast<unsigned long>(app.label < 0 ? 0 : app.label));
    g_line.text(label_of(app, static_cast<std::size_t>(app.label < 0 ? 0 : app.label))).text(") loss=").milli(app.batch_loss / static_cast<float>(app.batch));
    g_line.format(" frames=%lu updates=%lu", static_cast<unsigned long>(app.batch), static_cast<unsigned long>(app.updates));
    std::printf("Camera: %s\r\n", g_line.c_str());
    if (app.watch) {
        g_line.reply();
    }
    app.batch = 0;
    app.batch_loss = 0.0F;
}

auto train_frame(App& app) noexcept -> void
{
    std::fill(app.onehot.begin(), app.onehot.end(), 0.0F);
    app.onehot[static_cast<std::size_t>(app.label)] = 1.0F;
    if (app.batch == 0U) {
        check(app.runtime->begin_micro_batch(), "micro batch failed");
    }
    float loss = 0.0F;
    const ConstSpan<float> target(app.onehot.data(), app.onehot.size());
    check(app.u8 ? app.runtime->train_sample_u8(ConstSpan<std::uint8_t>(app.planes.data(), app.planes.size()), target, &loss)
                 : app.runtime->train_sample(ConstSpan<float>(app.input.data(), app.input.size()), target, &loss),
        "training failed");
    app.batch_loss += loss;
    ++app.batch;
    if (app.batch >= EDGEIST_BOARD_BATCH_SIZE) {
        apply_batch(app);
    }
}
#endif

auto classify(App& app) noexcept -> void
{
    const edgeist::image::Rgb8View view { app.frame.data(), EDGEIST_BOARD_CAMERA_WIDTH, EDGEIST_BOARD_CAMERA_HEIGHT, 0U };
    CycleTimer timer;
    timer.start();
    check(edgeist::image::center_crop_resize(view, app.width, app.height, Span<std::uint8_t>(app.planes.data(), app.planes.size())), "frame to model input");
    const Span<float> scores(app.scores.data(), app.scores.size());
    if (app.u8) {
        check(app.runtime->inference_u8(ConstSpan<std::uint8_t>(app.planes.data(), app.planes.size()), scores), "inference failed");
    } else {
        check(edgeist::image::pixels_to_float(ConstSpan<std::uint8_t>(app.planes.data(), app.planes.size()), Span<float>(app.input.data(), app.input.size())),
            "pixels to float");
        check(app.runtime->inference(ConstSpan<float>(app.input.data(), app.input.size()), scores), "inference failed");
    }
    app.last_us = static_cast<std::uint32_t>(timer.elapsed_us());
    app.time_us += app.last_us;
    ++app.frames;
    std::array<std::size_t, kShown> best {};
    const std::size_t shown = best_classes(app, best);
    if (app.watch) {
        g_line.clear().text("pred");
        for (std::size_t i = 0; i < shown; ++i) {
            g_line.format(" %lu:", static_cast<unsigned long>(best[i])).text(label_of(app, best[i])).text("=").milli(app.scores[best[i]]);
        }
        g_line.format(" frame=%lu ms=%lu", static_cast<unsigned long>(app.sequence), static_cast<unsigned long>(app.last_us / 1000U));
        if (app.label >= 0) {
            g_line.format(" label=%lu", static_cast<unsigned long>(app.label));
        }
        g_line.reply();
    }
    const std::uint32_t now = board_millis();
    const bool changed = best[0] != app.last_class;
    if (changed || now - app.reported_ms >= EDGEIST_RESULT_REPEAT_MS) {
        app.reported_ms = now;
        edgeist_net_result("", label_of(app, best[0]), static_cast<unsigned>(app.scores[best[0]] * 100.0F + 0.5F));
    }
    if (changed) {
        app.last_class = best[0];
        g_line.clear();
        for (std::size_t i = 0; i < shown; ++i) {
            g_line.text(i == 0U ? "" : ", ").text(label_of(app, best[i])).text(" ").milli(app.scores[best[i]]);
        }
        std::printf("Camera: %s (frame %lu, %lu ms)\r\n", g_line.c_str(), static_cast<unsigned long>(app.sequence), static_cast<unsigned long>(app.last_us / 1000U));
    }
    if (app.stream) {
        send_frame(app, best, shown);
    }
    if (app.frames % kTimingEvery == 0U) {
        std::printf("Camera: %lu frames classified, %lu ms each on average\r\n", static_cast<unsigned long>(app.frames),
            static_cast<unsigned long>(app.time_us / kTimingEvery / 1000U));
        app.time_us = 0U;
    }
#if EDGEIST_ENABLE_TRAINING
    if (app.label >= 0) {
        train_frame(app);
    }
#endif
}

// The model input of the newest frame as a binary PPM, for looking at it on the PC.
auto snapshot(App& app) noexcept -> void
{
    const char* state = std::getenv("XDG_STATE_HOME");
    const char* home = std::getenv("HOME");
    std::string path = state != nullptr && state[0] == '/' ? std::string(state) + "/edgeist" : std::string(home != nullptr ? home : "/tmp") + "/.local/state/edgeist";
    path += "/camera-snapshot.ppm";
    std::FILE* file = std::fopen(path.c_str(), "wb");
    if (file == nullptr) {
        g_line.clear().text("error cannot write ").text(path.c_str()).reply();
        return;
    }
    std::fprintf(file, "P6\n%lu %lu\n255\n", static_cast<unsigned long>(app.width), static_cast<unsigned long>(app.height));
    interleave(app);
    (void)std::fwrite(app.rgb.data(), 1U, app.rgb.size(), file);
    std::fclose(file);
    std::printf("Camera: snapshot of frame %lu in %s\r\n", static_cast<unsigned long>(app.sequence), path.c_str());
    g_line.clear().text("ok snapshot ").text(path.c_str()).reply();
}

auto handle_command(App& app, const char* line) noexcept -> void
{
    std::printf("Camera: command \"%s\"\r\n", line);
    if (std::strcmp(line, "info") == 0) {
        g_line.clear().text("info board=").text(board_name()).text(" camera=").text(board_camera_name()[0] != '\0' ? board_camera_name() : "?");
        g_line.format(" frame=%lux%lu fps=%lu", static_cast<unsigned long>(EDGEIST_BOARD_CAMERA_WIDTH), static_cast<unsigned long>(EDGEIST_BOARD_CAMERA_HEIGHT),
            static_cast<unsigned long>(EDGEIST_BOARD_CAMERA_FPS));
        g_line.format(" input=3x%lux%lu", static_cast<unsigned long>(app.height), static_cast<unsigned long>(app.width)).text(app.u8 ? " int8" : " float");
        g_line.format(" classes=%lu ms=%lu", static_cast<unsigned long>(app.classes), static_cast<unsigned long>(app.last_us / 1000U));
        g_line.format(" frames=%lu generation=%lu updates=%lu", static_cast<unsigned long>(app.frames), static_cast<unsigned long>(app.generation),
            static_cast<unsigned long>(app.updates));
        g_line.format(" training=%lu stream=%lu clients=%lu", static_cast<unsigned long>(EDGEIST_ENABLE_TRAINING != 0 ? 1 : 0),
            static_cast<unsigned long>(app.stream ? EDGEIST_BOARD_STREAM_PORT : 0U), static_cast<unsigned long>(edgeist_net_stream_clients()));
        g_line.reply();
    } else if (std::strcmp(line, "watch on") == 0 || std::strcmp(line, "watch off") == 0) {
        app.watch = line[7] == 'n';
        g_line.clear().text(app.watch ? "ok watch on" : "ok watch off").reply();
    } else if (std::strcmp(line, "snapshot") == 0) {
        snapshot(app);
#if EDGEIST_ENABLE_TRAINING
    } else if (std::strcmp(line, "label off") == 0) {
        apply_batch(app);
        app.label = -1;
        g_line.clear().text("ok label off").reply();
    } else if (std::strncmp(line, "label ", 6) == 0) {
        char* end = nullptr;
        const long value = std::strtol(line + 6, &end, 10);
        if (end == line + 6 || *end != '\0' || value < 0 || static_cast<std::size_t>(value) >= app.classes) {
            g_line.clear().text("error label needs a class 0 .. classes-1 (or off)").reply();
            return;
        }
        apply_batch(app); // a change of class closes the batch of the old one
        app.label = static_cast<int>(value);
        g_line.clear().format("ok label %lu (", static_cast<unsigned long>(value)).text(label_of(app, static_cast<std::size_t>(value))).text(")").reply();
    } else if (std::strcmp(line, "save") == 0) {
        apply_batch(app);
        CycleTimer timer;
        timer.start();
        edgeist::CheckpointInfo committed;
        const auto status = app.checkpoints->commit(ConstByteSpan(app.weights.data(), app.weights.size()), &committed);
        if (!status.ok()) {
            print_status("Camera: checkpoint", status);
            g_line.clear().text("error checkpoint commit failed").reply();
            return;
        }
        app.generation = committed.sequence;
        std::printf("Checkpoint: generation %lu committed to %s in %lu ms\r\n", static_cast<unsigned long>(committed.sequence), source_name(committed.source),
            static_cast<unsigned long>(timer.elapsed_us() / 1000U));
        g_line.clear().format("ok saved generation %lu", static_cast<unsigned long>(committed.sequence)).reply();
    } else if (std::strcmp(line, "forget") == 0) {
        app.batch = 0;
        app.batch_loss = 0.0F;
        app.label = -1;
        std::memcpy(app.weights.data(), app.factory.data(), app.weights.size());
        g_line.clear().text("ok factory weights").reply();
#endif
    } else {
        g_line.clear().text("error unknown command (info, watch on|off, label <k>|off, save, forget, snapshot)").reply();
    }
}

} // namespace

extern "C" void edgeist_app_run(void)
{
    std::printf("\r\nEdgeist %s on %s, camera application, training %s, core clock %lu Hz\r\n", EDGEIST_BOARD_VERSION, board_name(),
        EDGEIST_ENABLE_TRAINING != 0 ? "enabled" : "compiled out", static_cast<unsigned long>(board_core_clock_hz()));
    if (!CycleTimer::enable()) {
        std::printf("Warning: no cycle counter, timings will read 0\r\n");
    }
    static App app;

    // --- Model and factory weights, read in place -------------------------------------------------------
    const auto model = blob(edgeist_model_start, edgeist_model_end);
    const auto factory = blob(edgeist_trainable_start, edgeist_trainable_end);
    static edgeist::ModelInfo info;
    check(edgeist::validate_model(model, factory, &info), "model validation failed");
    check(info.output.elements(app.classes), "model output shape invalid");
    if (info.input.channels != 3U || info.input.height < 2U || info.input.width < 2U || app.classes < 2U
        || info.layers.back().id != edgeist::LayerId::Softmax) {
        halt("camera model",
            edgeist::make_status(edgeist::ErrorCode::ShapeMismatch, "the model must take 3 x H x W pixels and end in a Softmax (examples/camera)"));
    }
    app.height = info.input.height;
    app.width = info.input.width;
    app.u8 = info.input_scale != 0.0F;
    read_labels(app);
    std::printf("Model: %lu layers, %lu bytes, trainable image %lu bytes, input 3 x %lu x %lu (%s), %lu classes (%s, ...)\r\n",
        static_cast<unsigned long>(info.layers.size()), static_cast<unsigned long>(model.size()), static_cast<unsigned long>(factory.size()),
        static_cast<unsigned long>(app.height), static_cast<unsigned long>(app.width), app.u8 ? "int8 pixels" : "pixel values as floats",
        static_cast<unsigned long>(app.classes), label_of(app, 0));

    // --- Checkpoints: newest valid slot, or the factory image -----------------------------------------------
    app.weights.assign(factory.begin(), factory.end());
    app.factory = factory;
    static edgeist::board::FlashDriver flash;
    const std::uint8_t* region = nullptr;
    std::size_t region_bytes = 0;
    board_storage_region(&region, &region_bytes);
    check(flash.init(reinterpret_cast<std::uintptr_t>(region), region_bytes), "checkpoint storage");
    static edgeist::CheckpointManager checkpoints(flash, factory, edgeist::model_fingerprint(model));
    const ByteSpan weights(app.weights.data(), app.weights.size());
    check(checkpoints.init(), "checkpoint scan failed");
    edgeist::CheckpointInfo loaded;
    check(checkpoints.load_latest(weights, &loaded), "loading weights failed");
    std::printf("Weights: loaded from %s, checkpoint generation %lu\r\n", source_name(loaded.source), static_cast<unsigned long>(loaded.sequence));
    app.generation = loaded.sequence;
    app.checkpoints = &checkpoints;

    // --- Runtime: the whole model on this board, the last layer trained ---------------------------------------
    edgeist::TrainingConfig config;
    config.mode = EDGEIST_ENABLE_TRAINING != 0 ? edgeist::RuntimeMode::LastLayerTraining : edgeist::RuntimeMode::InferenceOnly;
    config.optimizer = edgeist::OptimizerKind::Sgd;
    config.loss = edgeist::LossKind::CrossEntropy;
    config.learning_rate = EDGEIST_BOARD_LEARNING_RATE;
    config.inference_data_type = model_data_type(info); // float32, float16 or int8 (the latter with inference_u8)
    config.training_data_type = config.inference_data_type;
    edgeist::MemoryReport report;
    check(edgeist::MemoryPlanner::estimate(info, config, report), "memory plan");
    static std::vector<std::byte> arena_bytes(report.total_peak_sram_bytes + 4096U);
    std::printf("Memory plan: arena %lu bytes (activations %lu, held %lu, saved for the backward pass %lu, gradients %lu), trainable copy %lu bytes\r\n",
        static_cast<unsigned long>(report.total_peak_sram_bytes), static_cast<unsigned long>(report.activation_scratch_bytes),
        static_cast<unsigned long>(report.activation_hold_bytes), static_cast<unsigned long>(report.persistent_sram_bytes),
        static_cast<unsigned long>(report.gradient_bytes), static_cast<unsigned long>(app.weights.size()));
    static edgeist::ScratchArena arena { ByteSpan(arena_bytes.data(), arena_bytes.size()) };
    static edgeist::SramStorage storage { weights };
    static edgeist::ModelRuntime runtime;
    const edgeist::PartitionConfig whole { 0U, static_cast<std::uint32_t>(info.layers.size()) };
    check(runtime.init(edgeist::ModelView { model, ConstByteSpan(app.weights.data(), app.weights.size()) }, storage, arena, config, whole), "runtime init failed");
    app.runtime = &runtime;
    app.planes.resize(3U * app.width * app.height);
    app.rgb.resize(app.planes.size());
    app.head.reserve(512U);
    app.input.resize(app.planes.size());
    app.scores.resize(app.classes);
    app.onehot.resize(app.classes);

    // --- Camera --------------------------------------------------------------------------------------------------
    app.frame.resize(static_cast<std::size_t>(EDGEIST_BOARD_CAMERA_WIDTH) * EDGEIST_BOARD_CAMERA_HEIGHT * 3U);
    if (board_camera_start(EDGEIST_BOARD_CAMERA_WIDTH, EDGEIST_BOARD_CAMERA_HEIGHT, EDGEIST_BOARD_CAMERA_FPS) != 0) {
        halt("camera", edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "the camera did not start (edgeist_camera.h)"));
    }
    const auto crop = edgeist::image::center_crop(edgeist::image::Rgb8View { app.frame.data(), EDGEIST_BOARD_CAMERA_WIDTH, EDGEIST_BOARD_CAMERA_HEIGHT, 0U },
        app.width, app.height);
    std::printf("Camera: the model sees the middle %lu x %lu pixels of each frame, scaled to %lu x %lu; commands on UDP port %lu "
                "(boards/common/tools/sensor_teach.py)\r\n",
        static_cast<unsigned long>(crop.width), static_cast<unsigned long>(crop.height), static_cast<unsigned long>(app.width),
        static_cast<unsigned long>(app.height), static_cast<unsigned long>(EDGEIST_BOARD_COMMAND_PORT));
    if (EDGEIST_BOARD_STREAM_PORT != 0U) {
        app.stream = edgeist_net_stream_open("camera", static_cast<std::uint16_t>(EDGEIST_BOARD_STREAM_PORT)) == 0;
        if (app.stream) {
            std::printf("Camera: every classified frame on TCP port %lu (boards/common/tools/camera_stream.py)\r\n",
                static_cast<unsigned long>(EDGEIST_BOARD_STREAM_PORT));
        }
    }
    board_led(BOARD_LED_OK, 1);

    std::array<char, 128> command {};
    for (;;) {
        // A board with lwIP (the PSOC Edge E84 AI Kit) runs its network only here, between two
        // classifications: DHCP, commands, the stream. (With the sockets of an operating system or
        // ESP-IDF this only yields.)
        edgeist_net_poll();
        while (edgeist_net_command(command.data(), command.size()) > 0U) {
            handle_command(app, command.data());
        }
        const int got = board_camera_frame(app.frame.data(), kFrameWaitMs, &app.sequence);
        if (got < 0) {
            board_led(BOARD_LED_OK, 0);
            halt("camera", edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "the camera stopped"));
        }
        if (got > 0) {
            classify(app);
        }
    }
}
