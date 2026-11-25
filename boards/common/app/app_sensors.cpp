// The sensor application (EDGEIST_BOARD_APP=sensors): the sensors of the board as a data source
// of Edgeist, for inference and for training on the board with labels that come over the network.
//
// Every 1/EDGEIST_BOARD_SENSOR_RATE_HZ s it reads all channels of the board (edgeist_sensors.h)
// and keeps the last `steps` samples, the window. What the model gets of it (sensor_window.hpp,
// EDGEIST_BOARD_SENSOR_INPUT):
//   samples     every value: steps x channels inputs in time order (the channels of the oldest
//               sample first); steps is the number of model inputs divided by the number of channels
//   statistics  the mean and the standard deviation of every channel over the window: 2 x channels
//               inputs; steps is EDGEIST_BOARD_SENSOR_WINDOW
// each divided by the typical magnitude of its channel. Every hop = steps / 2 samples the window
// goes through the model. Commands over the network
// (edgeist_net_command(): UDP port EDGEIST_BOARD_COMMAND_PORT, boards/common/tools/sensor_teach.py),
// each answered to its sender:
//   info            channels, rate, window, classes, checkpoint generation
//   watch on|off    every prediction as an answer (class, probabilities, time)
//   label <k>|off   the following windows train the model with class k: micro batches of
//                   EDGEIST_BOARD_BATCH_SIZE windows, SGD with EDGEIST_BOARD_LEARNING_RATE. With
//                   every new window, one kept window of each class taught before is trained too
//                   (rehearsal, sensor_window.hpp), so that the classes can be taught one after
//                   the other
//   save            the trained weights as a new checkpoint generation (they survive a reset)
//   forget          the factory weights again (the checkpoints stay until the next save); the
//                   kept windows go as well
//   record on|off   every sample as one line of text, for data sets on the PC
// A change of the predicted class goes to the console and as a status line into the network
// ("Sensoren: Kippen 93 %"): the boards with a display show it. The names of the classes are the
// lines of the embedded labels file (EDGEIST_BOARD_LABELS); a class without a name is "Klasse <k>".
//
// The model, its factory weights and the checkpoints are handled as in the default application;
// the window, the SRAM copy of the weights and the arena are static. Nothing here throws.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>

#include "app_common.hpp"
#include "edgeist_app.h"
#include "edgeist_board.h"
#include "edgeist_board_config.h"
#include "edgeist_net.h"
#include "edgeist_sensors.h"
#include "retraining.hpp" // source_name()
#include "sensor_window.hpp"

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

constexpr std::size_t kMaxSteps = 256;
constexpr std::size_t kMaxInputs = 2048;
constexpr std::size_t kLineBytes = 512;
constexpr std::size_t kMaxKeep = 32; // kept windows per class at most (rehearsal)
constexpr std::size_t kMaxLabelBytes = 40; // of a class name in a line
constexpr SensorInput kInput = EDGEIST_BOARD_SENSOR_STATISTICS != 0 ? SensorInput::Statistics : SensorInput::Samples;
static_assert(kRehearsalMaxClasses >= kMaxClasses);

alignas(16) std::array<std::byte, EDGEIST_BOARD_ARENA_BYTES> g_arena; // activations, gradients, optimizer state
alignas(16) std::array<std::byte, EDGEIST_BOARD_TRAINABLE_BYTES> g_weights; // SRAM working copy of the trainable image
std::array<float, kMaxSteps * EDGEIST_SENSOR_MAX_CHANNELS> g_samples; // the last `steps` samples, a ring
std::array<float, kMaxInputs> g_window; // the model input
// The kept windows of the taught classes (at least one element: a build without rehearsal has 0 bytes).
std::array<float, std::max<std::size_t>(1U, EDGEIST_BOARD_SENSOR_REHEARSAL_BYTES / sizeof(float))> g_rehearsal_pool;
std::array<float, kMaxClasses> g_scores;
#if EDGEIST_ENABLE_TRAINING
std::array<float, kMaxClasses> g_onehot;
#endif
std::array<char, kLineBytes> g_line;

struct App {
    std::size_t channels { 0 };
    std::size_t steps { 0 };
    std::size_t hop { 1 };
    std::size_t inputs { 0 }; // of the model: sensor_input_size()
    std::size_t classes { 0 };
    std::array<std::string_view, kMaxClasses> labels {}; // into the embedded labels file; empty: no name
    Rehearsal rehearsal;
    std::array<float, EDGEIST_SENSOR_MAX_CHANNELS> scale {};
    std::size_t head { 0 }; // ring position of the next sample
    std::size_t filled { 0 };
    std::uint32_t samples { 0 };
    std::uint32_t windows { 0 };
    std::uint32_t read_errors { 0 };
    std::size_t last_class { kMaxClasses };
    int label { -1 }; // class the windows are trained with; -1: none
    bool watch { false };
    bool record { false };
    std::uint32_t batch { 0 }; // windows in the open micro batch
    float batch_loss { 0.0F };
    std::uint32_t updates { 0 };
    std::uint32_t generation { 0 };
    const Engine* engine { nullptr };
    ConstByteSpan factory {};
    edgeist::CheckpointManager* checkpoints { nullptr };
};

// Appends text to g_line; `used` is the length so far.
auto append(std::size_t& used, const char* format, unsigned long value) noexcept -> void
{
    if (used + 1U >= g_line.size()) {
        return;
    }
    const int n = std::snprintf(g_line.data() + used, g_line.size() - used, format, value);
    if (n > 0) {
        used = std::min(g_line.size() - 1U, used + static_cast<std::size_t>(n));
    }
}

auto append_text(std::size_t& used, const char* text) noexcept -> void
{
    if (used + 1U >= g_line.size()) {
        return;
    }
    const int n = std::snprintf(g_line.data() + used, g_line.size() - used, "%s", text);
    if (n > 0) {
        used = std::min(g_line.size() - 1U, used + static_cast<std::size_t>(n));
    }
}

// The name of class k, or "Klasse <k>".
auto append_label(std::size_t& used, const App& app, std::size_t k) noexcept -> void
{
    if (k >= app.classes || app.labels[k].empty()) {
        append(used, "Klasse %lu", static_cast<unsigned long>(k));
        return;
    }
    if (used + 1U >= g_line.size()) {
        return;
    }
    const auto length = static_cast<int>(std::min(app.labels[k].size(), kMaxLabelBytes));
    const int n = std::snprintf(g_line.data() + used, g_line.size() - used, "%.*s", length, app.labels[k].data());
    if (n > 0) {
        used = std::min(g_line.size() - 1U, used + static_cast<std::size_t>(n));
    }
}

// Three decimals without float printf (the bare-metal images leave it out).
auto append_milli(std::size_t& used, float value) noexcept -> void
{
    const bool negative = value < 0.0F;
    float magnitude = negative ? -value : value;
    if (!(magnitude <= 4.0e6F)) { // also not a number: a training that ran away
        magnitude = 4.0e6F;
    }
    const auto milli = static_cast<unsigned long>(magnitude * 1000.0F + 0.5F);
    if (negative) {
        append_text(used, "-");
    }
    append(used, "%lu", milli / 1000UL);
    append(used, ".%03lu", milli % 1000UL);
}

// Sends g_line (with a line end) to the sender of the last command.
auto reply(std::size_t used) noexcept -> void
{
    append_text(used, "\n");
    edgeist_net_reply(g_line.data(), used);
}

auto reply_text(const char* text) noexcept -> void
{
    std::size_t used = 0;
    append_text(used, text);
    reply(used);
}

#if EDGEIST_ENABLE_TRAINING
// Closes the open micro batch with its optimizer step.
auto apply_batch(App& app) noexcept -> void
{
    if (app.batch == 0U) {
        return;
    }
    check(app.engine->apply_updates(app.batch), "optimizer step failed");
    ++app.updates;
    std::size_t used = 0;
    append(used, "train class=%lu loss=", static_cast<unsigned long>(app.label < 0 ? 0 : app.label));
    append_milli(used, app.batch_loss / static_cast<float>(app.batch));
    append(used, " windows=%lu", static_cast<unsigned long>(app.batch));
    append(used, " updates=%lu", static_cast<unsigned long>(app.updates));
    std::printf("Sensors: %s\r\n", g_line.data());
    if (app.watch) {
        reply(used);
    }
    app.batch = 0;
    app.batch_loss = 0.0F;
}

// One sample into the open micro batch.
auto train_one(App& app, ConstSpan<float> input, std::size_t label) noexcept -> bool
{
    std::fill(g_onehot.begin(), g_onehot.end(), 0.0F);
    g_onehot[label] = 1.0F;
    if (app.batch == 0U) {
        check(app.engine->begin_micro_batch(), "micro batch failed");
    }
    float loss = 0.0F;
    check(app.engine->train_sample(input, ConstSpan<float>(g_onehot.data(), app.classes), loss), "training failed");
    app.batch_loss += loss;
    ++app.batch;
    if (app.batch >= EDGEIST_BOARD_BATCH_SIZE) {
        apply_batch(app);
    }
    return true;
}

// The window in g_window with the class that is taught, and a kept window of every other class.
auto train_window(App& app) noexcept -> void
{
    (void)teach_window(app.rehearsal, app.classes, static_cast<std::size_t>(app.label), ConstSpan<float>(g_window.data(), app.inputs),
        [&app](ConstSpan<float> input, std::size_t label) noexcept { return train_one(app, input, label); });
}
#endif

// A probability as a whole number of per cent.
auto per_cent(float probability) noexcept -> unsigned long
{
    if (!(probability >= 0.0F)) { // also not a number
        return 0UL;
    }
    return static_cast<unsigned long>(std::min(probability, 1.0F) * 100.0F + 0.5F);
}

auto run_window(App& app) noexcept -> void
{
    fill_sensor_input(kInput, ConstSpan<float>(g_samples.data(), app.steps * app.channels), app.head, app.steps, app.channels,
        ConstSpan<float>(app.scale.data(), app.channels), Span<float>(g_window.data(), app.inputs));
    CycleTimer timer;
    timer.start();
    const Span<float> scores(g_scores.data(), app.classes);
    check(app.engine->inference(ConstSpan<float>(g_window.data(), app.inputs), scores), "inference failed");
    const auto elapsed = timer.elapsed_us();
    ++app.windows;
    const auto best = static_cast<std::size_t>(std::max_element(scores.begin(), scores.end()) - scores.begin());
    if (app.watch) {
        std::size_t used = 0;
        append(used, "pred class=%lu p=", static_cast<unsigned long>(best));
        append_milli(used, scores[best]);
        append_text(used, " scores=");
        for (std::size_t k = 0; k < app.classes; ++k) {
            if (k > 0U) {
                append_text(used, ",");
            }
            append_milli(used, scores[k]);
        }
        append(used, " window=%lu", static_cast<unsigned long>(app.windows));
        append(used, " us=%lu", static_cast<unsigned long>(elapsed));
        if (app.label >= 0) {
            append(used, " label=%lu", static_cast<unsigned long>(app.label));
        }
        reply(used);
    }
    if (best != app.last_class) {
        app.last_class = best;
        // Short enough for a row of the smallest display (25 characters, names of up to 9).
        std::size_t used = 0;
        append_text(used, "Sensoren: ");
        append_label(used, app, best);
        append(used, " %lu %%", per_cent(scores[best]));
        std::printf("Sensors: class %lu (window %lu)\r\n", static_cast<unsigned long>(best), static_cast<unsigned long>(app.windows));
        edgeist_net_status(g_line.data());
    }
#if EDGEIST_ENABLE_TRAINING
    if (app.label >= 0) {
        train_window(app);
    }
#endif
}

auto record_sample(const App& app, const float* sample) noexcept -> void
{
    std::size_t used = 0;
    append(used, "s %lu", static_cast<unsigned long>(board_millis()));
    for (std::size_t c = 0; c < app.channels; ++c) {
        append_text(used, " ");
        append_milli(used, sample[c]);
    }
    reply(used);
}

auto handle_command(App& app, const char* line) noexcept -> void
{
    std::printf("Sensors: command \"%s\"\r\n", line);
    if (std::strcmp(line, "info") == 0) {
        std::size_t used = 0;
        append_text(used, "info board=");
        append_text(used, board_name());
        append_text(used, " channels=");
        for (std::size_t c = 0; c < app.channels; ++c) {
            const auto* channel = board_sensor_channel(static_cast<unsigned>(c));
            if (c > 0U) {
                append_text(used, ",");
            }
            append_text(used, channel != nullptr ? channel->name : "?");
            append_text(used, ":");
            append_text(used, channel != nullptr ? channel->unit : "?");
        }
        append(used, " rate=%lu", static_cast<unsigned long>(EDGEIST_BOARD_SENSOR_RATE_HZ));
        append(used, " steps=%lu", static_cast<unsigned long>(app.steps));
        append(used, " hop=%lu", static_cast<unsigned long>(app.hop));
        append(used, " classes=%lu", static_cast<unsigned long>(app.classes));
        append(used, " generation=%lu", static_cast<unsigned long>(app.generation));
        append(used, " updates=%lu", static_cast<unsigned long>(app.updates));
        append(used, " training=%lu", static_cast<unsigned long>(EDGEIST_ENABLE_TRAINING != 0 ? 1 : 0));
        append_text(used, kInput == SensorInput::Statistics ? " input=statistics" : " input=samples");
        append(used, " rehearsal=%lu", static_cast<unsigned long>(app.rehearsal.keep()));
        if (std::any_of(app.labels.begin(), app.labels.begin() + static_cast<std::ptrdiff_t>(app.classes), [](std::string_view label) { return !label.empty(); })) {
            // One field: blanks and commas of a name become '_', a class without a name is its number.
            append_text(used, " labels=");
            for (std::size_t k = 0; k < app.classes; ++k) {
                if (k > 0U) {
                    append_text(used, ",");
                }
                if (app.labels[k].empty()) {
                    append(used, "%lu", static_cast<unsigned long>(k));
                    continue;
                }
                const std::size_t first = used;
                append_label(used, app, k);
                std::replace_if(g_line.begin() + static_cast<std::ptrdiff_t>(first), g_line.begin() + static_cast<std::ptrdiff_t>(used),
                    [](char c) { return c == ' ' || c == ','; }, '_');
            }
        }
        reply(used);
    } else if (std::strcmp(line, "watch on") == 0 || std::strcmp(line, "watch off") == 0) {
        app.watch = line[7] == 'n';
        reply_text(app.watch ? "ok watch on" : "ok watch off");
    } else if (std::strcmp(line, "record on") == 0 || std::strcmp(line, "record off") == 0) {
        app.record = line[8] == 'n';
        reply_text(app.record ? "ok record on" : "ok record off");
#if EDGEIST_ENABLE_TRAINING
    } else if (std::strcmp(line, "label off") == 0) {
        apply_batch(app);
        app.label = -1;
        reply_text("ok label off");
    } else if (std::strncmp(line, "label ", 6) == 0) {
        char* end = nullptr;
        const long value = std::strtol(line + 6, &end, 10);
        if (end == line + 6 || *end != '\0' || value < 0 || static_cast<std::size_t>(value) >= app.classes) {
            reply_text("error label needs a class 0 .. classes-1 (or off)");
            return;
        }
        apply_batch(app); // a change of class closes the batch of the old one
        app.label = static_cast<int>(value);
        std::size_t used = 0;
        append(used, "ok label %lu", static_cast<unsigned long>(value));
        if (!app.labels[static_cast<std::size_t>(value)].empty()) {
            append_text(used, " (");
            append_label(used, app, static_cast<std::size_t>(value));
            append_text(used, ")");
        }
        reply(used);
    } else if (std::strcmp(line, "save") == 0) {
        apply_batch(app);
        CycleTimer timer;
        timer.start();
        edgeist::CheckpointInfo committed;
        const auto status = app.checkpoints->commit(ConstByteSpan(g_weights.data(), g_weights.size()), &committed);
        if (!status.ok()) {
            print_status("Sensors: checkpoint", status);
            reply_text("error checkpoint commit failed");
            return;
        }
        app.generation = committed.sequence;
        std::printf("Checkpoint: generation %lu committed to %s in %lu ms\r\n", static_cast<unsigned long>(committed.sequence), source_name(committed.source),
            static_cast<unsigned long>(timer.elapsed_us() / 1000U));
        std::size_t used = 0;
        append(used, "ok saved generation %lu", static_cast<unsigned long>(committed.sequence));
        reply(used);
    } else if (std::strcmp(line, "forget") == 0) {
        app.batch = 0;
        app.batch_loss = 0.0F;
        app.label = -1;
        app.rehearsal.clear();
        std::memcpy(g_weights.data(), app.factory.data(), g_weights.size());
        reply_text("ok factory weights");
#endif
    } else {
        reply_text("error unknown command (info, watch on|off, label <k>|off, save, forget, record on|off)");
    }
}

// The class names: line k of the embedded labels file names class k; an empty or a missing line
// leaves the class without a name.
auto read_labels(App& app) noexcept -> void
{
    const char* text = reinterpret_cast<const char*>(edgeist_labels_start);
    const auto size = static_cast<std::size_t>(edgeist_labels_end - edgeist_labels_start);
    std::size_t first = 0;
    std::size_t k = 0;
    for (std::size_t i = 0; i <= size && k < app.classes; ++i) {
        if (i < size && text[i] != '\n') {
            continue;
        }
        std::size_t last = i;
        while (last > first && (text[last - 1U] == '\r' || text[last - 1U] == ' ' || text[last - 1U] == '\t')) {
            --last;
        }
        app.labels[k] = std::string_view(text + first, last - first);
        ++k;
        first = i + 1U;
    }
}

} // namespace

extern "C" void edgeist_app_run(void)
{
    std::printf("\r\nEdgeist %s on %s, sensors application, training %s, core clock %lu Hz\r\n", EDGEIST_BOARD_VERSION, board_name(),
        EDGEIST_ENABLE_TRAINING != 0 ? "enabled" : "compiled out", static_cast<unsigned long>(board_core_clock_hz()));
    if (!CycleTimer::enable()) {
        std::printf("Warning: no cycle counter, timings will read 0\r\n");
    }

    // --- Model and factory weights, read in place from flash -----------------------------------
    const auto model = blob(edgeist_model_start, edgeist_model_end);
    const auto factory = blob(edgeist_trainable_start, edgeist_trainable_end);
    static edgeist::ModelInfo info;
    check(edgeist::validate_model(model, factory, &info), "model validation failed");
    std::size_t classes = 0;
    std::size_t inputs = 0;
    check(info.output.elements(classes), "model output shape invalid");
    check(info.input.elements(inputs), "model input shape invalid");
    if (factory.size() != g_weights.size() || classes < 2U || classes > kMaxClasses) {
        halt("embedded files", edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "model and weights do not fit this firmware build"));
    }

    // --- Sensors ------------------------------------------------------------------------------------
    const int started = board_sensors_start(EDGEIST_BOARD_SENSOR_RATE_HZ);
    if (started <= 0) {
        halt("sensors", edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "this board has no sensor that answers (edgeist_sensors.h)"));
    }
    static App app;
    app.channels = std::min<std::size_t>(static_cast<std::size_t>(started), EDGEIST_SENSOR_MAX_CHANNELS);
    app.classes = classes;
    if (kInput == SensorInput::Statistics) {
        app.steps = EDGEIST_BOARD_SENSOR_WINDOW;
        if (inputs != sensor_input_size(kInput, app.steps, app.channels) || app.steps < 2U || app.steps > kMaxSteps) {
            std::printf("Sensors: the model takes %lu inputs, the board has %lu channels: with EDGEIST_BOARD_SENSOR_INPUT=statistics a model needs "
                        "2 x channels inputs (and a window of 2 to %lu samples)\r\n",
                static_cast<unsigned long>(inputs), static_cast<unsigned long>(app.channels), static_cast<unsigned long>(kMaxSteps));
            halt("sensors", edgeist::make_status(edgeist::ErrorCode::ShapeMismatch, "model input is not the statistics of the board's channels"));
        }
    } else {
        if (inputs % app.channels != 0U || inputs / app.channels < 2U || inputs / app.channels > kMaxSteps || inputs > kMaxInputs) {
            std::printf("Sensors: the model takes %lu inputs, the board has %lu channels: a window needs inputs = steps x channels\r\n",
                static_cast<unsigned long>(inputs), static_cast<unsigned long>(app.channels));
            halt("sensors", edgeist::make_status(edgeist::ErrorCode::ShapeMismatch, "model input is not a window of the board's samples"));
        }
        app.steps = inputs / app.channels;
    }
    app.inputs = inputs;
    app.hop = std::max<std::size_t>(1U, app.steps / 2U);
    for (std::size_t c = 0; c < app.channels; ++c) {
        const auto* channel = board_sensor_channel(static_cast<unsigned>(c));
        app.scale[c] = channel != nullptr && channel->scale > 0.0F ? channel->scale : 1.0F;
        std::printf("Sensors: channel %lu %s (%s), divided by ", static_cast<unsigned long>(c), channel != nullptr ? channel->name : "?",
            channel != nullptr ? channel->unit : "?");
        print_milli("", app.scale[c], "\r\n");
    }
    std::printf("Sensors: window of %lu samples x %lu channels at %lu Hz, a prediction every %lu samples, %lu classes\r\n",
        static_cast<unsigned long>(app.steps), static_cast<unsigned long>(app.channels), static_cast<unsigned long>(EDGEIST_BOARD_SENSOR_RATE_HZ),
        static_cast<unsigned long>(app.hop), static_cast<unsigned long>(classes));
    if (kInput == SensorInput::Statistics) {
        std::printf("Sensors: the model gets the mean and the standard deviation of every channel over the window (%lu inputs)\r\n",
            static_cast<unsigned long>(app.inputs));
    }
    read_labels(app);
    for (std::size_t k = 0; k < app.classes; ++k) {
        if (!app.labels[k].empty()) {
            std::printf("Sensors: class %lu is \"%.*s\"\r\n", static_cast<unsigned long>(k), static_cast<int>(std::min(app.labels[k].size(), kMaxLabelBytes)),
                app.labels[k].data());
        }
    }
    app.rehearsal.configure(Span<float>(g_rehearsal_pool.data(), EDGEIST_BOARD_SENSOR_REHEARSAL_BYTES / sizeof(float)), app.classes, app.inputs,
        EDGEIST_ENABLE_TRAINING != 0 ? kMaxKeep : 0U);
    if (EDGEIST_ENABLE_TRAINING != 0) {
        if (app.rehearsal.keep() > 0U) {
            std::printf("Sensors: rehearsal keeps %lu windows of every taught class\r\n", static_cast<unsigned long>(app.rehearsal.keep()));
        } else {
            std::printf("Sensors: rehearsal is off (EDGEIST_BOARD_SENSOR_REHEARSAL_BYTES): the class taught last will win\r\n");
        }
    }

    // --- Checkpoints: newest valid slot, or the factory image -------------------------------------
    static edgeist::board::FlashDriver flash;
    const std::uint8_t* region = nullptr;
    std::size_t region_bytes = 0;
    board_storage_region(&region, &region_bytes);
    check(flash.init(reinterpret_cast<std::uintptr_t>(region), region_bytes), "checkpoint flash region");
    static edgeist::CheckpointManager checkpoints(flash, factory, edgeist::model_fingerprint(model));
    const ByteSpan weights(g_weights.data(), g_weights.size());
    check(checkpoints.init(), "checkpoint scan failed");
    edgeist::CheckpointInfo loaded;
    check(checkpoints.load_latest(weights, &loaded), "loading weights failed");
    std::printf("Weights: loaded from %s, checkpoint generation %lu\r\n", source_name(loaded.source), static_cast<unsigned long>(loaded.sequence));
    app.generation = loaded.sequence;
    app.factory = factory;
    app.checkpoints = &checkpoints;

    // --- Runtime: the whole model on this board ------------------------------------------------------
    edgeist::TrainingConfig config;
    config.mode = EDGEIST_ENABLE_TRAINING != 0 ? edgeist::RuntimeMode::FullTraining : edgeist::RuntimeMode::InferenceOnly;
    config.optimizer = edgeist::OptimizerKind::Sgd;
    config.loss = edgeist::LossKind::CrossEntropy;
    config.learning_rate = EDGEIST_BOARD_LEARNING_RATE;
    static edgeist::ScratchArena arena { ByteSpan(g_arena.data(), g_arena.size()) };
    static edgeist::SramStorage storage { weights };
    static edgeist::ModelRuntime runtime;
    const edgeist::PartitionConfig whole { 0U, static_cast<std::uint32_t>(info.layers.size()) };
    check(runtime.init(edgeist::ModelView { model, ConstByteSpan(g_weights.data(), g_weights.size()) }, storage, arena, config, whole),
        "runtime init failed (arena too small? see EDGEIST_BOARD_ARENA_BYTES)");
    static Engine engine { &runtime, nullptr };
    app.engine = &engine;
    board_led(BOARD_LED_OK, 1);
    std::printf("Sensors: running; commands on UDP port %lu (boards/common/tools/sensor_teach.py)\r\n", static_cast<unsigned long>(EDGEIST_BOARD_COMMAND_PORT));

    // --- Sampling, windows, commands -----------------------------------------------------------------
    const std::uint32_t period_ms = std::max<std::uint32_t>(1U, 1000U / EDGEIST_BOARD_SENSOR_RATE_HZ);
    std::array<float, EDGEIST_SENSOR_MAX_CHANNELS> sample {};
    std::array<char, 128> command {};
    {
        // How long reading all channels takes: it must stay well below the sample period.
        CycleTimer timer;
        timer.start();
        for (int i = 0; i < 10; ++i) {
            (void)board_sensors_read(sample.data(), static_cast<unsigned>(app.channels));
        }
        std::printf("Sensors: reading all channels takes %lu us (sample period %lu ms)\r\n", static_cast<unsigned long>(timer.elapsed_us() / 10U),
            static_cast<unsigned long>(period_ms));
    }
    std::uint32_t next = board_millis();
    for (;;) {
        // Commands are served in every pass, also when sampling has fallen behind.
        while (edgeist_net_command(command.data(), command.size()) > 0U) {
            handle_command(app, command.data());
        }
        if (static_cast<std::int32_t>(board_millis() - next) < 0) {
            edgeist_net_poll(); // yields the CPU for a tick
            continue;
        }
        next += period_ms;
        if (static_cast<std::int32_t>(board_millis() - next) > static_cast<std::int32_t>(10U * period_ms)) {
            next = board_millis(); // fell behind by more than 10 samples (a checkpoint commit): start the clock again
        }
        if (board_sensors_read(sample.data(), static_cast<unsigned>(app.channels)) != 0) {
            if (app.read_errors++ % 100U == 0U) {
                std::printf("Sensors: a sensor could not be read (%lu times)\r\n", static_cast<unsigned long>(app.read_errors));
            }
        }
        std::copy(sample.begin(), sample.begin() + static_cast<std::ptrdiff_t>(app.channels), g_samples.begin() + static_cast<std::ptrdiff_t>(app.head * app.channels));
        app.head = (app.head + 1U) % app.steps;
        app.filled = std::min(app.filled + 1U, app.steps);
        ++app.samples;
        if (app.record) {
            record_sample(app, sample.data());
        }
        if (app.filled == app.steps && app.samples % app.hop == 0U) {
            run_window(app);
        }
    }
}
