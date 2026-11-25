// The sensor application (EDGEIST_BOARD_APP=sensors): sensors as a data source of Edgeist, for
// inference and for training on the boards with labels that come over the network.
//
// A board has one of two jobs (EDGEIST_BOARD_SENSOR_ROLE, sensor_streams.hpp):
//
//   source  reads its sensors every 1/EDGEIST_BOARD_SENSOR_RATE_HZ s and sends every sample to the
//           board at EDGEIST_BOARD_SENSOR_TARGET (UDP port EDGEIST_BOARD_SAMPLE_PORT). No model.
//   node    runs the model. Without EDGEIST_BOARD_PEERS it runs every layer, alone. With them it
//           is a node of a cluster (edgeist/distributed/node.hpp) and runs its layers: node 0,
//           the head, takes the samples, builds the windows and leads the other nodes, the
//           workers, through every inference and every training step; a worker computes its
//           layers and keeps their weights.
//
// The head (or the board alone) takes its samples from EDGEIST_BOARD_SENSOR_SOURCES: its own
// sensors ("local"), sources that send theirs ("<name>:<channels>"), or both. On its own clock,
// every 1/EDGEIST_BOARD_SENSOR_RATE_HZ s, it takes one sample of each. With
// EDGEIST_BOARD_SENSOR_FUSION=fused the channels of all sources side by side are one stream; with
// separate every source is a stream of its own, and all streams go through the same model. A
// stream keeps its last `steps` samples, the window. What the model gets of it (sensor_window.hpp,
// EDGEIST_BOARD_SENSOR_INPUT):
//   samples     every value: steps x channels inputs in time order (the channels of the oldest
//               sample first); steps is the number of model inputs divided by the number of channels
//   statistics  the mean and the standard deviation of every channel over the window: 2 x channels
//               inputs; steps is EDGEIST_BOARD_SENSOR_WINDOW
// each divided by the typical magnitude of its channel. Every hop = steps / 2 samples the window
// goes through the model. Commands over the network
// (edgeist_net_command(): UDP port EDGEIST_BOARD_COMMAND_PORT, boards/common/tools/sensor_teach.py),
// each answered to its sender:
//   info            every board: its job, its layers, its weights and whether it can keep them;
//                   the head also channels, rate, window, classes and sources
//   weights <o> <n> every node: n bytes (at most 448) of its trainable image from offset o, as hex
//   watch on|off    every prediction as an answer (class, probabilities, time)
//   label <k>|off   the following windows train the model with class k: micro batches of
//                   EDGEIST_BOARD_BATCH_SIZE windows. With every new window, one kept window of
//                   each class taught before is trained too (rehearsal, sensor_window.hpp), so that
//                   the classes can be taught one after the other. `label <k> <stream>` takes the
//                   windows of one stream only
//   save            the trained weights as a new checkpoint generation, on every node of a cluster
//                   (they survive a reset)
//   forget          the factory weights again, on every node (the checkpoints stay until the next
//                   save); the kept windows go as well
//   sources         what arrived of every source, and what was lost or left out
//   measured        the measurement that is open or was closed last (from `label <k>` to `label
//                   off`): its class, its length, the samples of every taught stream, the windows
//                   the model was trained with. `measured mean|dev|min|max [<stream>]`: of every
//                   channel the mean, the standard deviation, the smallest and the largest sample
//                   of that measurement, in the unit of the channel
//   record on|off   every sample of the first stream as one line of text, for data sets on the PC
// The predicted class of every stream goes into the network as a result (edgeist_net_result()): when
// it changes, and again every two seconds. The boards with a display show it, "Kippen" and "93 %",
// with several streams "<stream>: Kippen 93 %", and nothing else. A change also goes to the console.
// What happens to the sources and to the cluster are status lines (edgeist_net_status()): the
// dashboards list them, the displays do not show them. The names of the classes are the lines of
// the embedded labels file (EDGEIST_BOARD_LABELS); a class without a name is "Klasse <k>".
//
// The model, its factory weights and the checkpoints are handled as in the default application;
// the windows, the SRAM copy of the weights and the arena are static. Nothing here throws.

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
#include "edgeist_results.h"
#include "edgeist_sensors.h"
#include "sensor_streams.hpp"

#if !EDGEIST_BOARD_SENSOR_SOURCE_ONLY
#include "default_partitions.hpp" // examples/common: the default split, on valid partition cuts
#include "edgeist/distributed/peer_table.hpp"
#include "retraining.hpp" // source_name()
#include "sensor_window.hpp"
#if EDGEIST_BOARD_NODE_COUNT > 1U
#include "edgeist_net_cluster.hpp" // the cluster transport of the network stack (lwip_tcp, posix_tcp)
#endif
#endif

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

constexpr std::size_t kLineBytes = 1024; // of a reply: what edgeist_net_reply() sends at most
static_assert(kSourceMaxChannels == EDGEIST_SENSOR_MAX_CHANNELS);
static_assert(kSampleMaxBytes <= EDGEIST_NET_DATAGRAM_BYTES);

std::array<char, kLineBytes> g_line;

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

// The channels of this board that the build names (EDGEIST_BOARD_SENSOR_CHANNELS), after
// board_sensors_start() found `available` of them. Stops the board when the list names one it
// does not have: a model built for other channels would see the wrong ones.
auto pick_board_channels(std::size_t available, std::array<std::uint8_t, kSourceMaxChannels>& picked) noexcept -> std::size_t
{
    std::string_view unknown;
    const auto count = pick_channels(
        EDGEIST_BOARD_SENSOR_CHANNELS, available,
        [](std::size_t i) {
            const auto* channel = board_sensor_channel(static_cast<unsigned>(i));
            return std::string_view(channel != nullptr ? channel->name : "");
        },
        Span<std::uint8_t>(picked.data(), picked.size()), unknown);
    if (count == 0U) {
        std::printf("Sensors: EDGEIST_BOARD_SENSOR_CHANNELS names \"%.*s\", which is not a channel of this board (or names it twice); it has:",
            static_cast<int>(unknown.size()), unknown.data());
        for (std::size_t c = 0; c < available; ++c) {
            const auto* channel = board_sensor_channel(static_cast<unsigned>(c));
            std::printf(" %s", channel != nullptr ? channel->name : "?");
        }
        std::printf("\r\n");
        halt("sensors", edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "the build names a channel this board does not have"));
    }
    return count;
}

// "name:unit" of the board's channels in `picked`, separated by ','.
auto append_board_channels(std::size_t& used, const std::array<std::uint8_t, kSourceMaxChannels>& picked, std::size_t count) noexcept -> void
{
    for (std::size_t c = 0; c < count; ++c) {
        const auto* channel = board_sensor_channel(picked[c]);
        if (c > 0U) {
            append_text(used, ",");
        }
        append_text(used, channel != nullptr ? channel->name : "?");
        append_text(used, ":");
        append_text(used, channel != nullptr ? channel->unit : "?");
    }
}

auto print_board_channels(const std::array<std::uint8_t, kSourceMaxChannels>& picked, std::size_t count, std::array<float, kSourceMaxChannels>& scale) noexcept -> void
{
    for (std::size_t c = 0; c < count; ++c) {
        const auto* channel = board_sensor_channel(picked[c]);
        scale[c] = channel != nullptr && channel->scale > 0.0F ? channel->scale : 1.0F;
        std::printf("Sensors: channel %lu %s (%s), divided by ", static_cast<unsigned long>(c), channel != nullptr ? channel->name : "?",
            channel != nullptr ? channel->unit : "?");
        print_milli("", scale[c], "\r\n");
    }
}

// How long reading all channels takes: it must stay well below the sample period.
auto time_the_sensors(std::size_t board_channels, std::uint32_t period_ms) noexcept -> void
{
    std::array<float, EDGEIST_SENSOR_MAX_CHANNELS> sample {};
    CycleTimer timer;
    timer.start();
    for (int i = 0; i < 10; ++i) {
        (void)board_sensors_read(sample.data(), static_cast<unsigned>(board_channels));
    }
    std::printf("Sensors: reading all channels takes %lu us (sample period %lu ms)\r\n", static_cast<unsigned long>(timer.elapsed_us() / 10U),
        static_cast<unsigned long>(period_ms));
}

#if EDGEIST_BOARD_SENSOR_SOURCE_ONLY

// --- A source: its sensors, sample by sample, to the board that processes them ---------------------

[[noreturn]] auto run_source() noexcept -> void
{
    const int started = board_sensors_start(EDGEIST_BOARD_SENSOR_RATE_HZ);
    if (started <= 0) {
        halt("sensors", edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "this board has no sensor that answers (edgeist_sensors.h)"));
    }
    const auto board_channels = std::min<std::size_t>(static_cast<std::size_t>(started), EDGEIST_SENSOR_MAX_CHANNELS);
    std::array<std::uint8_t, kSourceMaxChannels> picked {};
    const std::size_t channels = pick_board_channels(board_channels, picked);
    std::array<float, kSourceMaxChannels> scale {};
    print_board_channels(picked, channels, scale);
    const std::uint8_t target[4] = EDGEIST_BOARD_SENSOR_TARGET;
    std::printf("Sensors: source \"%s\": every sample of %lu channels, %lu per second, goes to %u.%u.%u.%u port %lu; no model runs here\r\n",
        EDGEIST_BOARD_SENSOR_NAME, static_cast<unsigned long>(channels), static_cast<unsigned long>(EDGEIST_BOARD_SENSOR_RATE_HZ),
        static_cast<unsigned>(target[0]), static_cast<unsigned>(target[1]), static_cast<unsigned>(target[2]), static_cast<unsigned>(target[3]),
        static_cast<unsigned long>(EDGEIST_BOARD_SAMPLE_PORT));
    const std::uint32_t period_ms = std::max<std::uint32_t>(1U, 1000U / EDGEIST_BOARD_SENSOR_RATE_HZ);
    time_the_sensors(board_channels, period_ms);
    board_led(BOARD_LED_OK, 1);

    std::array<float, EDGEIST_SENSOR_MAX_CHANNELS> all {};
    std::array<float, kSourceMaxChannels> sample {};
    std::array<std::byte, kSampleMaxBytes> datagram {};
    std::array<char, 128> command {};
    std::uint32_t sequence = 0;
    std::uint32_t sent = 0;
    std::uint32_t failed = 0;
    std::uint32_t read_errors = 0;
    std::uint32_t next = board_millis();
    for (;;) {
        while (edgeist_net_command(command.data(), command.size()) > 0U) {
            std::printf("Sensors: command \"%s\"\r\n", command.data());
            if (std::strcmp(command.data(), "info") != 0) {
                reply_text("error unknown command (info): this board is a source, it only sends its samples");
                continue;
            }
            std::size_t used = 0;
            append_text(used, "info board=");
            append_text(used, board_name());
            append_text(used, " role=source name=" EDGEIST_BOARD_SENSOR_NAME " channels=");
            append_board_channels(used, picked, channels);
            append(used, " rate=%lu", static_cast<unsigned long>(EDGEIST_BOARD_SENSOR_RATE_HZ));
            append(used, " target=%lu", static_cast<unsigned long>(target[0]));
            append(used, ".%lu", static_cast<unsigned long>(target[1]));
            append(used, ".%lu", static_cast<unsigned long>(target[2]));
            append(used, ".%lu", static_cast<unsigned long>(target[3]));
            append(used, ":%lu", static_cast<unsigned long>(EDGEIST_BOARD_SAMPLE_PORT));
            append(used, " sent=%lu", static_cast<unsigned long>(sent));
            append(used, " failed=%lu", static_cast<unsigned long>(failed));
            append(used, " read_errors=%lu", static_cast<unsigned long>(read_errors));
            reply(used);
        }
        if (static_cast<std::int32_t>(board_millis() - next) < 0) {
            edgeist_net_poll(); // yields the CPU for a tick
            continue;
        }
        next += period_ms;
        if (static_cast<std::int32_t>(board_millis() - next) > static_cast<std::int32_t>(10U * period_ms)) {
            next = board_millis(); // fell behind by more than 10 samples: start the clock again
        }
        std::uint16_t flags = 0;
        if (board_sensors_read(all.data(), static_cast<unsigned>(board_channels)) != 0) {
            flags = kSampleFlagReadError;
            if (read_errors++ % 100U == 0U) {
                std::printf("Sensors: a sensor could not be read (%lu times)\r\n", static_cast<unsigned long>(read_errors));
            }
        }
        for (std::size_t c = 0; c < channels; ++c) {
            sample[c] = all[picked[c]];
        }
        const auto bytes = encode_sample(ByteSpan(datagram.data(), datagram.size()), EDGEIST_BOARD_SENSOR_NAME, sequence, board_millis(), flags,
            ConstSpan<float>(sample.data(), channels), ConstSpan<float>(scale.data(), channels));
        ++sequence; // also when it cannot be sent: the receiver then sees what is missing
        if (bytes != 0U && edgeist_net_datagram_send(target, static_cast<std::uint16_t>(EDGEIST_BOARD_SAMPLE_PORT), datagram.data(), bytes) == 0) {
            ++sent;
        } else if (failed++ % 250U == 0U) {
            std::printf("Sensors: a sample could not be sent (%lu times; no network yet?)\r\n", static_cast<unsigned long>(failed));
        }
    }
}

#else // a node

// --- A node: the model, or its layers of it ---------------------------------------------------------

using namespace edgeist::distributed;

constexpr std::size_t kMaxSteps = 256;
constexpr std::size_t kMaxModelInputs = 2048;
// The sources of this build and those among them that send their samples over the network: the
// memory for them is as large as the build needs it.
constexpr std::size_t kSources = EDGEIST_BOARD_SENSOR_SOURCE_COUNT;
constexpr std::size_t kRemoteSources = EDGEIST_BOARD_SENSOR_REMOTE_COUNT;
static_assert(kSources >= 1U && kSources <= kMaxSources && kRemoteSources <= kSources);
constexpr std::size_t kMaxStreamChannels = kSources * kSourceMaxChannels;
constexpr std::size_t kRingFloats = kMaxSteps * EDGEIST_SENSOR_MAX_CHANNELS; // the windows of all streams together
constexpr std::size_t kMaxKeep = 32; // kept windows per class at most (rehearsal)
constexpr std::size_t kMaxLabelBytes = 40; // of a class name in a line
constexpr std::size_t kWeightsChunk = 448; // bytes of the trainable image in one answer (896 hex digits)
constexpr std::uint32_t kSourceTimeoutMs = 1000; // a source without a sample for this long is silent
// A cluster notices a node that was reset although nothing says so on its TCP streams: the head
// sends every worker a frame at least this often, and a worker that hears nothing from the head
// for kHeadSilentMs brings its streams up again. The longest silence of a head that works is a
// flash sector it erases for a checkpoint (up to a few seconds on some chips).
constexpr std::uint32_t kKeepAliveMs = 1000;
constexpr std::uint32_t kHeadSilentMs = 8000;
constexpr std::size_t kWaitingDatagrams = 6; // of every source, between two passes of the loop (lwIP)
constexpr SensorInput kInput = EDGEIST_BOARD_SENSOR_STATISTICS != 0 ? SensorInput::Statistics : SensorInput::Samples;
static_assert(kRehearsalMaxClasses >= kMaxClasses);

alignas(16) std::array<std::byte, EDGEIST_BOARD_ARENA_BYTES> g_arena; // activations, gradients, optimizer state, frame buffer
alignas(16) std::array<std::byte, EDGEIST_BOARD_TRAINABLE_BYTES> g_weights; // SRAM working copy of the trainable image
std::array<float, kRingFloats> g_samples; // the last `steps` samples of every stream, a ring each
std::array<float, kMaxModelInputs> g_window; // the model input
// The kept windows of the taught classes (at least one element: a build without rehearsal has 0 bytes).
std::array<float, std::max<std::size_t>(1U, EDGEIST_BOARD_SENSOR_REHEARSAL_BYTES / sizeof(float))> g_rehearsal_pool;
std::array<float, kMaxClasses> g_scores;
#if EDGEIST_ENABLE_TRAINING
std::array<float, kMaxClasses> g_onehot;
#endif
// The datagrams of the sources that wait between two passes of the loop (the lwIP variant of
// edgeist_net_datagram_open() keeps them here; the others keep them in their IP stack), and the
// samples of every such source that wait for the clock of this board.
alignas(8) std::array<std::byte, std::max<std::size_t>(1U, kRemoteSources * kWaitingDatagrams * EDGEIST_NET_DATAGRAM_SLOT_BYTES)> g_datagrams;
std::array<SampleFifo, std::max<std::size_t>(1U, kRemoteSources)> g_fifos;
std::array<float, kMaxStreamChannels> g_scale; // of the channels of the stream whose window is built

// One source of the samples: the sensors of this board, or a board that sends its samples.
struct Source {
    SourceSpec spec;
    std::array<std::uint8_t, kSourceMaxChannels> picked {}; // local: the channels of the board that are used
    std::array<float, kSourceMaxChannels> scale {}; // the typical magnitude of every channel
    std::array<float, kSourceMaxChannels> sample {}; // of the current tick
    SampleFifo* fifo { nullptr }; // remote: what arrived and waits for the clock of this board
    bool alive { false }; // remote: its samples arrive
};

// What the model sees: the samples of one source, or of all sources side by side.
struct Stream {
    std::array<char, kSourceNameBytes + 1U> name {};
    std::size_t first_source { 0 };
    std::size_t source_count { 0 };
    std::size_t channels { 0 };
    std::size_t first_channel { 0 }; // of its channels among those of all streams (Measurement::channels)
    float* ring { nullptr }; // steps x channels values
    std::size_t head { 0 }; // ring position of the next sample
    std::size_t filled { 0 };
    std::size_t last_class { kMaxClasses };
    std::uint32_t reported_ms { 0 }; // when its class last went to the displays
};

// One measurement: what the board took while one class was taught, from `label <k>` to `label off`
// (or to the next `label`). How long it was, how many samples of every taught stream it has, how
// many windows the model was trained with, and of every channel the statistics of its samples.
// `measured` reports the one that is open, or the one that was closed last: whoever teaches the
// board (the demo dashboard) asks for it after every class and keeps the book.
struct Measurement {
    std::uint32_t id { 0 }; // 1, 2, ... since the board started; 0: none yet
    bool open { false };
    std::size_t klass { 0 };
    int only { -1 }; // the stream that was taught; -1: every stream
    std::uint32_t started_ms { 0 };
    std::uint32_t ms { 0 }; // its length, once it is closed
    std::uint32_t windows { 0 }; // windows of the taught class that went through the training
    std::uint32_t rehearsed { 0 }; // kept windows of the other classes that were trained along
    std::array<std::uint32_t, kSources> samples {}; // of every stream
    std::array<ChannelStatistic, kMaxStreamChannels> channels {}; // of every stream, one after the other
};

struct App {
    // The model and where it runs.
    const char* role { "alone" }; // "alone", "head" (node 0 of a cluster) or "worker"
    std::size_t node { 0 };
    std::size_t node_count { 1 };
    edgeist::PartitionConfig layers {}; // the layers this board runs
    const edgeist::ModelInfo* info { nullptr };
    edgeist::PartitionRange range {}; // of these layers: their blocks of the trainable image are what this board trains
    std::uint32_t fingerprint { 0 };
    std::size_t inputs { 0 }; // of the model: sensor_input_size()
    std::size_t classes { 0 };
    std::array<std::string_view, kMaxClasses> labels {}; // into the embedded labels file; empty: no name
    Engine engine {};
    bool cluster_up { true }; // head: the session with the workers stands
    bool connected_once { false }; // the transport has had its streams up before
    std::uint32_t spoke_ms { 0 }; // head: when its last call went through the workers
    // Its weights.
    ConstByteSpan factory {};
    edgeist::CheckpointManager* checkpoints { nullptr }; // nullptr: this board cannot keep the weights
    std::size_t capacity { 0 }; // largest trainable image a checkpoint slot of this board holds
    std::uint32_t generation { 0 };
    // The samples.
    std::array<Source, kSources> sources {};
    std::size_t source_count { 0 };
    std::array<Stream, kSources> streams {};
    std::size_t stream_count { 0 };
    std::size_t board_channels { 0 }; // of the board's own sensors, before the build's choice
    std::size_t steps { 0 };
    std::size_t hop { 1 };
    std::uint32_t ticks { 0 };
    std::uint32_t windows { 0 };
    std::uint32_t read_errors { 0 };
    std::uint32_t strangers { 0 }; // datagrams that are no sample of a source of this build
    // Teaching.
    Rehearsal rehearsal;
    int label { -1 }; // class the windows are trained with; -1: none
    int label_stream { -1 }; // the stream whose windows are trained; -1: every stream
    bool watch { false };
    bool record { false };
    std::uint32_t batch { 0 }; // windows in the open micro batch
    float batch_loss { 0.0F };
    std::uint32_t updates { 0 };
    Measurement measurement; // the one that is open, or the one that was closed last
#if EDGEIST_BOARD_NODE_COUNT > 1U
    Transport* transport { nullptr };
    Coordinator* coordinator { nullptr };
    Worker* worker { nullptr };
#endif
};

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

#if EDGEIST_ENABLE_TRAINING
// Five decimals, for the statistics of a channel: the units of the channels differ by orders of
// magnitude (0.002 rad/s, 1013.25 hPa). Without float printf, as append_milli().
auto append_fine(std::size_t& used, float value) noexcept -> void
{
    const bool negative = value < 0.0F;
    float magnitude = negative ? -value : value;
    if (!(magnitude <= 4.0e6F)) { // also not a number
        magnitude = 4.0e6F;
    }
    auto whole = static_cast<unsigned long>(magnitude);
    auto fraction = static_cast<unsigned long>((magnitude - static_cast<float>(whole)) * 100000.0F + 0.5F);
    if (fraction >= 100000UL) { // rounded up to the next whole number
        fraction -= 100000UL;
        ++whole;
    }
    if (negative && (whole != 0UL || fraction != 0UL)) {
        append_text(used, "-");
    }
    append(used, "%lu", whole);
    append(used, ".%05lu", fraction);
}
#endif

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

// A status line into the network: the dashboards list it.
auto status_line(const char* subject, const char* text) noexcept -> void
{
    std::array<char, 64> line {};
    (void)std::snprintf(line.data(), line.size(), "%s: %s", subject, text);
    edgeist_net_status(line.data());
}

#if EDGEIST_BOARD_NODE_COUNT > 1U
// Every window starts again: after a pause the samples in the rings no longer follow each other.
auto restart_windows(App& app) noexcept -> void
{
    for (std::size_t s = 0; s < app.stream_count; ++s) {
        app.streams[s].filled = 0;
        app.streams[s].head = 0;
    }
}

// A call through the cluster failed: a worker does not answer or was reset. The head stops
// classifying until bring_cluster_up() has the session again.
auto cluster_lost(App& app, const char* what, edgeist::Status status) noexcept -> void
{
    print_status(what, status);
    if (!app.cluster_up) {
        return;
    }
    app.cluster_up = false;
    app.batch = 0;
    app.batch_loss = 0.0F;
    std::printf("Cluster: the session is lost; connecting again\r\n");
    status_line("Verbund", "getrennt");
}

// One try to get the session with the workers (the first one after the start, or again after a
// node was lost): every stream of the transport, the handshake, and weights that fit each other
// on every node. A worker that was reset has the
// weights of its last checkpoint, so every node takes those of its own. Where a node keeps no
// checkpoints there is nothing to go back to but the weights of the firmware: every node then
// takes them, and what was learned and not collected is lost. False: not yet.
auto bring_cluster_up(App& app) noexcept -> bool
{
    if (app.connected_once) {
        app.transport->close();
    }
    app.connected_once = true;
    if (const auto connected = app.transport->connect(4000U); !connected.ok()) {
        return false;
    }
    if (const auto started = app.coordinator->start_session(); !started.ok()) {
        print_status("Cluster: session handshake", started);
        return false;
    }
    const char* weights = "its last checkpoint";
#if EDGEIST_ENABLE_TRAINING
    auto consistent = app.coordinator->abort(true);
    if (consistent.code == edgeist::ErrorCode::DisabledFeature) {
        std::memcpy(g_weights.data(), app.factory.data(), g_weights.size());
        consistent = app.coordinator->push_trainable(0U, g_weights.size());
        weights = "the weights of its firmware (a node keeps no checkpoints)";
    }
    if (!consistent.ok()) {
        print_status("Cluster: weights that fit each other", consistent);
        return false;
    }
#endif
    app.generation = app.coordinator->generation();
    app.cluster_up = true;
    app.spoke_ms = board_millis();
    restart_windows(app);
    std::printf("Cluster: session started, every node on %s, generation %lu\r\n", weights, static_cast<unsigned long>(app.generation));
    status_line("Verbund", "bereit");
    return true;
}
#endif

// What a call of the engine returned. Alone, a failure stops the board; in a cluster it is a
// node that went away, and the head connects again.
auto engine_ok(App& app, edgeist::Status status, const char* what) noexcept -> bool
{
    if (status.ok()) {
        app.spoke_ms = board_millis();
        return true;
    }
#if EDGEIST_BOARD_NODE_COUNT > 1U
    cluster_lost(app, what, status);
    return false;
#else
    (void)app;
    halt(what, status);
#endif
}

#if EDGEIST_ENABLE_TRAINING
// Closes the open micro batch with its optimizer step.
auto apply_batch(App& app) noexcept -> void
{
    if (app.batch == 0U) {
        return;
    }
    if (!engine_ok(app, app.engine.apply_updates(app.batch), "optimizer step failed")) {
        return;
    }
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
    if (app.batch == 0U && !engine_ok(app, app.engine.begin_micro_batch(), "micro batch failed")) {
        return false;
    }
    float loss = 0.0F;
    if (!engine_ok(app, app.engine.train_sample(input, ConstSpan<float>(g_onehot.data(), app.classes), loss), "training failed")) {
        return false;
    }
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
    std::uint32_t trained = 0;
    (void)teach_window(app.rehearsal, app.classes, static_cast<std::size_t>(app.label), ConstSpan<float>(g_window.data(), app.inputs),
        [&app, &trained](ConstSpan<float> input, std::size_t label) noexcept {
            const bool done = train_one(app, input, label);
            trained += done ? 1U : 0U;
            return done;
        });
    if (trained > 0U && app.measurement.open) { // the window itself comes first, the kept ones after it
        ++app.measurement.windows;
        app.measurement.rehearsed += trained - 1U;
    }
}

// The measurement that is open ends: it keeps what it counted until the next one starts.
auto end_measurement(App& app) noexcept -> void
{
    if (app.measurement.open) {
        app.measurement.open = false;
        app.measurement.ms = board_millis() - app.measurement.started_ms;
    }
}

// A class is taught from now on (app.label, app.label_stream): a new measurement. The same class
// for the same streams again (a command that was sent twice) leaves the open one as it is.
auto begin_measurement(App& app) noexcept -> void
{
    Measurement& measurement = app.measurement;
    if (measurement.open && measurement.klass == static_cast<std::size_t>(app.label) && measurement.only == app.label_stream) {
        return;
    }
    measurement.id += 1U;
    measurement.open = true;
    measurement.klass = static_cast<std::size_t>(app.label);
    measurement.only = app.label_stream;
    measurement.started_ms = board_millis();
    measurement.ms = 0;
    measurement.windows = 0;
    measurement.rehearsed = 0;
    measurement.samples.fill(0U);
    measurement.channels.fill(ChannelStatistic {});
}

// The newest sample of a stream, into the measurement that is open (if the stream is taught).
auto measure_sample(App& app, std::size_t index, const float* sample) noexcept -> void
{
    Measurement& measurement = app.measurement;
    if (!measurement.open || (measurement.only >= 0 && static_cast<std::size_t>(measurement.only) != index)) {
        return;
    }
    const Stream& stream = app.streams[index];
    ++measurement.samples[index];
    for (std::size_t c = 0; c < stream.channels; ++c) {
        measurement.channels[stream.first_channel + c].add(sample[c]);
    }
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

// The newest window of a stream through the model.
auto run_window(App& app, std::size_t index) noexcept -> void
{
    Stream& stream = app.streams[index];
    // The scales of a source may come with its samples: taken as they are now.
    std::size_t channel = 0;
    for (std::size_t s = stream.first_source; s < stream.first_source + stream.source_count; ++s) {
        for (std::size_t c = 0; c < app.sources[s].spec.channels; ++c) {
            g_scale[channel++] = app.sources[s].scale[c];
        }
    }
    fill_sensor_input(kInput, ConstSpan<float>(stream.ring, app.steps * stream.channels), stream.head, app.steps, stream.channels,
        ConstSpan<float>(g_scale.data(), stream.channels), Span<float>(g_window.data(), app.inputs));
    CycleTimer timer;
    timer.start();
    const Span<float> scores(g_scores.data(), app.classes);
    if (!engine_ok(app, app.engine.inference(ConstSpan<float>(g_window.data(), app.inputs), scores), "inference failed")) {
        return;
    }
    const auto elapsed = timer.elapsed_us();
    ++app.windows;
    const auto best = static_cast<std::size_t>(std::max_element(scores.begin(), scores.end()) - scores.begin());
    const bool taught = app.label >= 0 && (app.label_stream < 0 || static_cast<std::size_t>(app.label_stream) == index);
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
        if (app.stream_count > 1U) {
            append_text(used, " stream=");
            append_text(used, stream.name.data());
        }
        if (taught) {
            append(used, " label=%lu", static_cast<unsigned long>(app.label));
        }
        reply(used);
    }
    // The class for the displays of the network: when it changes, and again every two seconds (a
    // display forgets a result it does not hear of, and a broadcast may get lost).
    const std::uint32_t now = board_millis();
    const bool changed = best != stream.last_class;
    if (changed || now - stream.reported_ms >= EDGEIST_RESULT_REPEAT_MS) {
        stream.last_class = best;
        stream.reported_ms = now;
        if (changed) {
            std::printf("Sensors: %s%sclass %lu (window %lu)\r\n", app.stream_count > 1U ? stream.name.data() : "", app.stream_count > 1U ? ": " : "",
                static_cast<unsigned long>(best), static_cast<unsigned long>(app.windows));
        }
        std::size_t used = 0;
        append_label(used, app, best); // the name of the class, in g_line
        edgeist_net_result(app.stream_count > 1U ? stream.name.data() : "", g_line.data(), static_cast<unsigned>(per_cent(scores[best])));
    }
#if EDGEIST_ENABLE_TRAINING
    if (taught) {
        train_window(app);
    }
#endif
}

// The newest sample of a stream as a line of text.
auto record_sample(const Stream& stream, std::size_t steps) noexcept -> void
{
    const std::size_t newest = (stream.head + steps - 1U) % steps; // head is where the next one goes
    std::size_t used = 0;
    append(used, "s %lu", static_cast<unsigned long>(board_millis()));
    for (std::size_t c = 0; c < stream.channels; ++c) {
        append_text(used, " ");
        append_milli(used, stream.ring[newest * stream.channels + c]);
    }
    reply(used);
}

// The parameters this board trains: the blocks of its layers in the trainable image (weights, then
// bias, layer by layer). Their number of bytes, and the CRC-32 over them in that order, by which a
// tool that read them with `weights` knows that it has what the board has.
auto own_parameters(const App& app, std::size_t& bytes) noexcept -> std::uint32_t
{
    std::uint32_t crc = 0;
    std::size_t cursor = 0;
    edgeist::ParameterBlock block;
    bytes = 0;
    while (edgeist::next_parameter_block(*app.info, app.range, cursor, block)) {
        if (block.offset > g_weights.size() || block.bytes > g_weights.size() - block.offset) {
            break; // not in the image of this board
        }
        crc = edgeist::crc32(ConstByteSpan(g_weights.data() + block.offset, block.bytes), crc);
        bytes += block.bytes;
    }
    return crc;
}

// What every node says of itself: its job, its layers, its weights and whether it can keep them.
auto append_node(std::size_t& used, const App& app) noexcept -> void
{
    append_text(used, "info board=");
    append_text(used, board_name());
    append_text(used, " role=");
    append_text(used, app.role);
    append(used, " node=%lu", static_cast<unsigned long>(app.node));
    append(used, "/%lu", static_cast<unsigned long>(app.node_count));
    append(used, " layers=%lu", static_cast<unsigned long>(app.layers.first_layer));
    append(used, "-%lu", static_cast<unsigned long>(app.layers.last_layer));
    append(used, " model=%08lx", static_cast<unsigned long>(app.fingerprint));
    append(used, " trainable=%lu", static_cast<unsigned long>(g_weights.size()));
    std::size_t own = 0;
    const std::uint32_t crc = own_parameters(app, own);
    append(used, " own=%lu", static_cast<unsigned long>(own));
    append(used, " crc=%08lx", static_cast<unsigned long>(crc));
    append(used, " generation=%lu", static_cast<unsigned long>(app.generation));
    append(used, " persistent=%lu", static_cast<unsigned long>(app.checkpoints != nullptr ? 1 : 0));
    append(used, " capacity=%lu", static_cast<unsigned long>(app.capacity));
    append(used, " training=%lu", static_cast<unsigned long>(EDGEIST_ENABLE_TRAINING != 0 ? 1 : 0));
}

// `weights <offset> <bytes>`: bytes of this board's trainable image, as hex.
auto reply_weights(const char* arguments) noexcept -> void
{
    char* end = nullptr;
    const unsigned long offset = std::strtoul(arguments, &end, 10);
    if (end == arguments || *end != ' ') {
        reply_text("error weights needs <offset> <bytes>");
        return;
    }
    const char* second = end + 1;
    const unsigned long bytes = std::strtoul(second, &end, 10);
    if (end == second || *end != '\0' || bytes == 0UL || bytes > kWeightsChunk || offset > g_weights.size() || bytes > g_weights.size() - offset) {
        reply_text("error weights needs <offset> <bytes> inside the trainable image, at most 448 bytes at a time");
        return;
    }
    std::size_t used = 0;
    append(used, "weights %lu", offset);
    append(used, " %lu ", bytes);
    static constexpr char kDigits[] = "0123456789abcdef";
    for (unsigned long i = 0; i < bytes && used + 2U < g_line.size(); ++i) {
        const auto value = static_cast<unsigned>(g_weights[offset + i]);
        g_line[used++] = kDigits[value >> 4U];
        g_line[used++] = kDigits[value & 0x0FU];
    }
    g_line[used] = '\0';
    reply(used);
}

auto reply_info(const App& app) noexcept -> void
{
    std::size_t used = 0;
    append_node(used, app);
    if (app.stream_count == 0U) { // a worker: no samples, no classes
        reply(used);
        return;
    }
    // The channels in the order of the model input. Of a source only their number is known here:
    // its own `info` names them.
    append_text(used, " channels=");
    for (std::size_t s = 0; s < app.source_count; ++s) {
        const Source& source = app.sources[s];
        append_text(used, s > 0U ? "," : "");
        if (source.spec.local) {
            append_board_channels(used, source.picked, source.spec.channels);
            continue;
        }
        for (std::size_t c = 0; c < source.spec.channels; ++c) {
            append_text(used, c > 0U ? "," : "");
            append_text(used, source.spec.name.data());
            append(used, ".%lu:?", static_cast<unsigned long>(c));
        }
    }
    append(used, " rate=%lu", static_cast<unsigned long>(EDGEIST_BOARD_SENSOR_RATE_HZ));
    append(used, " steps=%lu", static_cast<unsigned long>(app.steps));
    append(used, " hop=%lu", static_cast<unsigned long>(app.hop));
    append(used, " classes=%lu", static_cast<unsigned long>(app.classes));
    append(used, " updates=%lu", static_cast<unsigned long>(app.updates));
    append_text(used, kInput == SensorInput::Statistics ? " input=statistics" : " input=samples");
    append(used, " rehearsal=%lu", static_cast<unsigned long>(app.rehearsal.keep()));
    append_text(used, " kept=");
    for (std::size_t k = 0; k < app.classes; ++k) {
        append(used, k > 0U ? ",%lu" : "%lu", static_cast<unsigned long>(app.rehearsal.stored(k)));
    }
    append_text(used, EDGEIST_BOARD_SENSOR_SEPARATE != 0 ? " fusion=separate" : " fusion=fused");
    append_text(used, " streams=");
    for (std::size_t s = 0; s < app.stream_count; ++s) {
        append_text(used, s > 0U ? "," : "");
        append_text(used, app.streams[s].name.data());
        append(used, ":%lu", static_cast<unsigned long>(app.streams[s].channels));
    }
    append_text(used, " sources=");
    for (std::size_t s = 0; s < app.source_count; ++s) {
        const Source& source = app.sources[s];
        append_text(used, s > 0U ? "," : "");
        append_text(used, source.spec.local ? "local" : source.spec.name.data());
        append(used, ":%lu", static_cast<unsigned long>(source.spec.channels));
        append_text(used, source.spec.local ? ":sensors" : source.alive ? ":alive" : ":silent");
    }
    append_text(used, app.cluster_up ? " cluster=up" : " cluster=down");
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
            const std::size_t start = used;
            append_label(used, app, k);
            std::replace_if(g_line.begin() + static_cast<std::ptrdiff_t>(start), g_line.begin() + static_cast<std::ptrdiff_t>(used),
                [](char c) { return c == ' ' || c == ','; }, '_');
        }
    }
    reply(used);
}

#if EDGEIST_ENABLE_TRAINING
// `measured`: the measurement that is open or was closed last; `measured mean|dev|min|max [<stream>]`:
// one statistic of every channel of one of its streams (without a name: of its first one).
auto reply_measured(const App& app, const char* arguments) noexcept -> void
{
    const Measurement& measurement = app.measurement;
    const auto taught = [&measurement](std::size_t s) noexcept { return measurement.only < 0 || static_cast<std::size_t>(measurement.only) == s; };
    std::size_t used = 0;
    append(used, "measured id=%lu", static_cast<unsigned long>(measurement.id));
    if (measurement.id == 0U) { // nothing was taught since this board started
        reply(used);
        return;
    }
    if (arguments[0] == '\0') {
        append(used, " class=%lu", static_cast<unsigned long>(measurement.klass));
        append(used, " open=%lu", static_cast<unsigned long>(measurement.open ? 1 : 0));
        append(used, " ms=%lu", static_cast<unsigned long>(measurement.open ? board_millis() - measurement.started_ms : measurement.ms));
        append(used, " windows=%lu", static_cast<unsigned long>(measurement.windows));
        append(used, " rehearsed=%lu", static_cast<unsigned long>(measurement.rehearsed));
        append(used, " rate=%lu", static_cast<unsigned long>(EDGEIST_BOARD_SENSOR_RATE_HZ));
        append_text(used, " streams="); // name:channels:samples of every stream that was taught
        bool first = true;
        for (std::size_t s = 0; s < app.stream_count; ++s) {
            if (!taught(s)) {
                continue;
            }
            append_text(used, first ? "" : ",");
            first = false;
            append_text(used, app.streams[s].name.data());
            append(used, ":%lu", static_cast<unsigned long>(app.streams[s].channels));
            append(used, ":%lu", static_cast<unsigned long>(measurement.samples[s]));
        }
        reply(used);
        return;
    }
    const char* blank = std::strchr(arguments, ' ');
    const std::string_view statistic(arguments, blank != nullptr ? static_cast<std::size_t>(blank - arguments) : std::strlen(arguments));
    const bool mean = statistic == "mean";
    const bool deviation = statistic == "dev";
    const bool smallest = statistic == "min";
    if (!mean && !deviation && !smallest && statistic != "max") {
        reply_text("error measured takes mean, dev, min or max, and may name one stream of the measurement");
        return;
    }
    std::size_t index = app.stream_count;
    for (std::size_t s = 0; s < app.stream_count && index == app.stream_count; ++s) {
        if (taught(s) && (blank == nullptr || std::strcmp(blank + 1, app.streams[s].name.data()) == 0)) {
            index = s;
        }
    }
    if (index == app.stream_count) {
        reply_text("error measured names a stream that was not taught in this measurement (`measured` lists them as streams=)");
        return;
    }
    const Stream& stream = app.streams[index];
    append_text(used, " stat=");
    append_text(used, mean ? "mean" : deviation ? "dev" : smallest ? "min" : "max");
    append_text(used, " stream=");
    append_text(used, stream.name.data());
    append(used, " samples=%lu", static_cast<unsigned long>(measurement.samples[index]));
    append_text(used, " values=");
    for (std::size_t c = 0; c < stream.channels; ++c) {
        const ChannelStatistic& channel = measurement.channels[stream.first_channel + c];
        append_text(used, c > 0U ? "," : "");
        append_fine(used, mean ? channel.mean : deviation ? channel.deviation() : smallest ? channel.smallest : channel.largest);
    }
    reply(used);
}
#endif

// What arrived of every source, and what the queue between it and this board's clock did.
auto reply_sources(const App& app) noexcept -> void
{
    std::size_t used = 0;
    append(used, "sources strangers=%lu", static_cast<unsigned long>(app.strangers));
    for (std::size_t s = 0; s < app.source_count; ++s) {
        const Source& source = app.sources[s];
        if (source.spec.local) {
            append(used, " local:%lu:sensors", static_cast<unsigned long>(source.spec.channels));
            append(used, ":read_errors=%lu", static_cast<unsigned long>(app.read_errors));
            continue;
        }
        append_text(used, " ");
        append_text(used, source.spec.name.data());
        append(used, ":%lu", static_cast<unsigned long>(source.spec.channels));
        append_text(used, source.alive ? ":alive" : ":silent");
        append(used, ":received=%lu", static_cast<unsigned long>(source.fifo->received()));
        append(used, ":lost=%lu", static_cast<unsigned long>(source.fifo->lost()));
        append(used, ":late=%lu", static_cast<unsigned long>(source.fifo->late()));
        append(used, ":repeated=%lu", static_cast<unsigned long>(source.fifo->repeated()));
        append(used, ":skipped=%lu", static_cast<unsigned long>(source.fifo->skipped()));
        append(used, ":mismatched=%lu", static_cast<unsigned long>(source.fifo->mismatched()));
    }
    reply(used);
}

#if EDGEIST_ENABLE_TRAINING
// The trained weights as a new checkpoint generation: on this board, or on every node of the cluster.
auto save(App& app) noexcept -> void
{
    apply_batch(app);
    if (app.checkpoints == nullptr) {
        reply_text("error this board cannot keep the weights: its checkpoint region is too small for the model (read them with `weights`)");
        return;
    }
    CycleTimer timer;
    timer.start();
#if EDGEIST_BOARD_NODE_COUNT > 1U
    if (!app.cluster_up) {
        reply_text("error the cluster is not connected");
        return;
    }
    if (const auto status = app.coordinator->commit(); !status.ok()) {
        // A node that cannot keep the weights refuses (DisabledFeature); a node that is gone times out.
        print_status("Sensors: checkpoint", status);
        reply_text(status.code == edgeist::ErrorCode::DisabledFeature
                ? "error a node of the cluster cannot keep the weights: its checkpoint region is too small (read them with `weights`)"
                : "error checkpoint commit failed");
        if (status.code != edgeist::ErrorCode::DisabledFeature) {
            cluster_lost(app, "Sensors: checkpoint", status);
        }
        return;
    }
    app.generation = app.coordinator->generation();
    std::printf("Checkpoint: generation %lu committed on all boards in %lu ms\r\n", static_cast<unsigned long>(app.generation),
        static_cast<unsigned long>(timer.elapsed_us() / 1000U));
#else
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
#endif
    std::size_t used = 0;
    append(used, "ok saved generation %lu", static_cast<unsigned long>(app.generation));
    reply(used);
}

// The factory weights again, on this board or on every node of the cluster.
auto forget(App& app) noexcept -> void
{
#if EDGEIST_BOARD_NODE_COUNT > 1U
    if (!app.cluster_up) {
        reply_text("error the cluster is not connected");
        return;
    }
#endif
    app.batch = 0;
    app.batch_loss = 0.0F;
    end_measurement(app);
    app.label = -1;
    app.label_stream = -1;
    app.rehearsal.clear();
    std::memcpy(g_weights.data(), app.factory.data(), g_weights.size());
#if EDGEIST_BOARD_NODE_COUNT > 1U
    // An open micro batch of the nodes goes with the next begin_micro_batch(); the weights go now.
    if (const auto status = app.coordinator->push_trainable(0U, g_weights.size()); !status.ok()) {
        reply_text("error the factory weights did not reach every node");
        cluster_lost(app, "Sensors: factory weights", status);
        return;
    }
#endif
    reply_text("ok factory weights");
}
#endif

auto handle_command(App& app, const char* line) noexcept -> void
{
    std::printf("Sensors: command \"%s\"\r\n", line);
    const bool samples = app.stream_count != 0U; // not a worker
    if (std::strcmp(line, "info") == 0) {
        reply_info(app);
    } else if (std::strncmp(line, "weights ", 8) == 0) {
        reply_weights(line + 8);
    } else if (!samples) {
        reply_text("error unknown command (info, weights <offset> <bytes>): this board is a worker, the head of its cluster takes the other commands");
    } else if (std::strcmp(line, "sources") == 0) {
        reply_sources(app);
    } else if (std::strcmp(line, "watch on") == 0 || std::strcmp(line, "watch off") == 0) {
        app.watch = line[7] == 'n';
        reply_text(app.watch ? "ok watch on" : "ok watch off");
    } else if (std::strcmp(line, "record on") == 0 || std::strcmp(line, "record off") == 0) {
        app.record = line[8] == 'n';
        reply_text(app.record ? "ok record on" : "ok record off");
#if EDGEIST_ENABLE_TRAINING
    } else if (std::strcmp(line, "label off") == 0) {
        apply_batch(app);
        end_measurement(app);
        app.label = -1;
        app.label_stream = -1;
        reply_text("ok label off");
    } else if (std::strncmp(line, "label ", 6) == 0) {
        char* end = nullptr;
        const long value = std::strtol(line + 6, &end, 10);
        if (end == line + 6 || (*end != '\0' && *end != ' ') || value < 0 || static_cast<std::size_t>(value) >= app.classes) {
            reply_text("error label needs a class 0 .. classes-1 (or off), and may name one stream");
            return;
        }
        int only = -1;
        if (*end == ' ') {
            for (std::size_t s = 0; s < app.stream_count; ++s) {
                if (std::strcmp(end + 1, app.streams[s].name.data()) == 0) {
                    only = static_cast<int>(s);
                }
            }
            if (only < 0) {
                reply_text("error label names a stream this board does not have (info lists them as streams=)");
                return;
            }
        }
        apply_batch(app); // a change of class closes the batch of the old one
        if (app.label != static_cast<int>(value) || app.label_stream != only) {
            end_measurement(app);
        }
        app.label = static_cast<int>(value);
        app.label_stream = only;
        begin_measurement(app);
        std::size_t used = 0;
        append(used, "ok label %lu", static_cast<unsigned long>(value));
        if (!app.labels[static_cast<std::size_t>(value)].empty()) {
            append_text(used, " (");
            append_label(used, app, static_cast<std::size_t>(value));
            append_text(used, ")");
        }
        if (only >= 0) {
            append_text(used, " stream=");
            append_text(used, app.streams[static_cast<std::size_t>(only)].name.data());
        }
        reply(used);
    } else if (std::strcmp(line, "save") == 0) {
        save(app);
    } else if (std::strcmp(line, "forget") == 0) {
        forget(app);
    } else if (std::strcmp(line, "measured") == 0 || std::strncmp(line, "measured ", 9) == 0) {
        reply_measured(app, line[8] == ' ' ? line + 9 : "");
#endif
    } else {
        reply_text("error unknown command (info, weights <offset> <bytes>, sources, watch on|off, label <k> [<stream>]|off, save, forget, "
                   "measured [mean|dev|min|max [<stream>]], record on|off)");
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

// The sources of the build and the streams they form; starts the board's own sensors when they
// are one of the sources. Stops the board when the model does not take what they deliver.
auto set_up_samples(App& app) noexcept -> void
{
    std::array<SourceSpec, kMaxSources> specs {};
    if (!parse_sources(EDGEIST_BOARD_SENSOR_SOURCES, Span<SourceSpec>(specs.data(), specs.size()), app.source_count) || app.source_count != kSources) {
        halt("sensors", edgeist::make_status(edgeist::ErrorCode::InvalidArgument,
                            "EDGEIST_BOARD_SENSOR_SOURCES: expected 'local' and '<name>:<channels>' entries, at most 4, each once"));
    }
    std::size_t remote = 0;
    for (std::size_t s = 0; s < app.source_count; ++s) {
        Source& source = app.sources[s];
        source.spec = specs[s];
        if (!source.spec.local) {
            if (remote == kRemoteSources) {
                halt("sensors", edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "EDGEIST_BOARD_SENSOR_SOURCES: the build counted other sources than it names"));
            }
            source.fifo = &g_fifos[remote++];
            source.fifo->reset(source.spec.channels);
            source.scale.fill(1.0F);
            std::printf("Sensors: source \"%s\" sends %lu channels\r\n", source.spec.name.data(), static_cast<unsigned long>(source.spec.channels));
            continue;
        }
        const int started = board_sensors_start(EDGEIST_BOARD_SENSOR_RATE_HZ);
        if (started <= 0) {
            halt("sensors", edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "this board has no sensor that answers (edgeist_sensors.h)"));
        }
        app.board_channels = std::min<std::size_t>(static_cast<std::size_t>(started), EDGEIST_SENSOR_MAX_CHANNELS);
        source.spec.channels = pick_board_channels(app.board_channels, source.picked);
        print_board_channels(source.picked, source.spec.channels, source.scale);
        const char* name = EDGEIST_BOARD_SENSOR_NAME[0] != '\0' ? EDGEIST_BOARD_SENSOR_NAME : "local";
        (void)std::snprintf(source.spec.name.data(), source.spec.name.size(), "%s", name);
    }
    if (remote != 0U && edgeist_net_datagram_open(static_cast<std::uint16_t>(EDGEIST_BOARD_SAMPLE_PORT), g_datagrams.data(), g_datagrams.size()) != 0) {
        halt("sensors", edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "the port of the sources' samples cannot be opened (EDGEIST_BOARD_SAMPLE_PORT)"));
    }

    // The streams: every source on its own, or all of them side by side.
    if (EDGEIST_BOARD_SENSOR_SEPARATE != 0) {
        app.stream_count = app.source_count;
        for (std::size_t s = 0; s < app.source_count; ++s) {
            app.streams[s].first_source = s;
            app.streams[s].source_count = 1;
            app.streams[s].channels = app.sources[s].spec.channels;
            app.streams[s].first_channel = s == 0U ? 0U : app.streams[s - 1U].first_channel + app.streams[s - 1U].channels;
            app.streams[s].name = app.sources[s].spec.name;
        }
    } else {
        app.stream_count = 1;
        app.streams[0].first_source = 0;
        app.streams[0].source_count = app.source_count;
        for (std::size_t s = 0; s < app.source_count; ++s) {
            app.streams[0].channels += app.sources[s].spec.channels;
        }
        (void)std::snprintf(app.streams[0].name.data(), app.streams[0].name.size(), "%s", app.source_count == 1U ? app.sources[0].spec.name.data() : "all");
    }
    const std::size_t channels = app.streams[0].channels;
    for (std::size_t s = 1; s < app.stream_count; ++s) {
        if (app.streams[s].channels != channels) {
            std::printf("Sensors: with EDGEIST_BOARD_SENSOR_FUSION=separate every source goes through the same model: \"%s\" has %lu channels, \"%s\" %lu\r\n",
                app.streams[0].name.data(), static_cast<unsigned long>(channels), app.streams[s].name.data(), static_cast<unsigned long>(app.streams[s].channels));
            halt("sensors", edgeist::make_status(edgeist::ErrorCode::ShapeMismatch, "separate sources need the same number of channels"));
        }
    }

    // The window the model takes.
    if (kInput == SensorInput::Statistics) {
        app.steps = EDGEIST_BOARD_SENSOR_WINDOW;
        if (app.inputs != sensor_input_size(kInput, app.steps, channels) || app.steps < 2U || app.steps > kMaxSteps) {
            std::printf("Sensors: the model takes %lu inputs, a stream has %lu channels: with EDGEIST_BOARD_SENSOR_INPUT=statistics a model needs "
                        "2 x channels inputs (and a window of 2 to %lu samples)\r\n",
                static_cast<unsigned long>(app.inputs), static_cast<unsigned long>(channels), static_cast<unsigned long>(kMaxSteps));
            halt("sensors", edgeist::make_status(edgeist::ErrorCode::ShapeMismatch, "model input is not the statistics of the channels"));
        }
    } else {
        if (app.inputs % channels != 0U || app.inputs / channels < 2U || app.inputs / channels > kMaxSteps || app.inputs > kMaxModelInputs) {
            std::printf("Sensors: the model takes %lu inputs, a stream has %lu channels: a window needs inputs = steps x channels\r\n",
                static_cast<unsigned long>(app.inputs), static_cast<unsigned long>(channels));
            halt("sensors", edgeist::make_status(edgeist::ErrorCode::ShapeMismatch, "model input is not a window of the samples"));
        }
        app.steps = app.inputs / channels;
    }
    if (app.stream_count * app.steps * channels > g_samples.size() || channels > kMaxStreamChannels) {
        halt("sensors", edgeist::make_status(edgeist::ErrorCode::OutOfMemory, "the windows of all streams do not fit the sample memory of this build"));
    }
    for (std::size_t s = 0; s < app.stream_count; ++s) {
        app.streams[s].ring = g_samples.data() + s * app.steps * channels;
    }
    app.hop = std::max<std::size_t>(1U, app.steps / 2U);
    std::printf("Sensors: %lu stream(s), window of %lu samples x %lu channels at %lu Hz, a prediction every %lu samples, %lu classes\r\n",
        static_cast<unsigned long>(app.stream_count), static_cast<unsigned long>(app.steps), static_cast<unsigned long>(channels),
        static_cast<unsigned long>(EDGEIST_BOARD_SENSOR_RATE_HZ), static_cast<unsigned long>(app.hop), static_cast<unsigned long>(app.classes));
    if (kInput == SensorInput::Statistics) {
        std::printf("Sensors: the model gets the mean and the standard deviation of every channel over the window (%lu inputs)\r\n",
            static_cast<unsigned long>(app.inputs));
    }
}

// The datagrams of the sources that arrived since the last pass, each into the queue of its source.
auto take_datagrams(App& app) noexcept -> void
{
    std::array<std::byte, kSampleMaxBytes> datagram {};
    std::array<float, kSourceMaxChannels> values {};
    std::array<float, kSourceMaxChannels> scales {};
    std::size_t bytes = 0;
    while ((bytes = edgeist_net_datagram_receive(datagram.data(), datagram.size(), nullptr)) > 0U) {
        SampleHeader header;
        Source* from = nullptr;
        if (decode_sample(ConstByteSpan(datagram.data(), bytes), header, Span<float>(values.data(), values.size()), Span<float>(scales.data(), scales.size()))) {
            for (std::size_t s = 0; s < app.source_count; ++s) {
                if (!app.sources[s].spec.local && std::strcmp(app.sources[s].spec.name.data(), header.name.data()) == 0) {
                    from = &app.sources[s];
                }
            }
        }
        if (from == nullptr) {
            if (app.strangers++ == 0U) {
                std::printf("Sensors: a datagram on port %lu is no sample of a source of this build\r\n", static_cast<unsigned long>(EDGEIST_BOARD_SAMPLE_PORT));
            }
            continue;
        }
        if (header.channels != from->spec.channels) {
            if (from->fifo->mismatched() == 0U) {
                std::printf("Sensors: source \"%s\" sends %lu channels, this build expects %lu of it: its samples are left out\r\n", from->spec.name.data(),
                    static_cast<unsigned long>(header.channels), static_cast<unsigned long>(from->spec.channels));
            }
        } else {
            for (std::size_t c = 0; c < from->spec.channels; ++c) {
                from->scale[c] = scales[c] > 0.0F ? scales[c] : 1.0F;
            }
        }
        from->fifo->push(header.sequence, ConstSpan<float>(values.data(), header.channels), board_millis());
    }
}

// One tick of this board's clock: one sample of every source, into the windows of the streams.
auto tick(App& app) noexcept -> void
{
    const std::uint32_t now = board_millis();
    std::array<float, EDGEIST_SENSOR_MAX_CHANNELS> all {};
    for (std::size_t s = 0; s < app.source_count; ++s) {
        Source& source = app.sources[s];
        if (source.spec.local) {
            if (board_sensors_read(all.data(), static_cast<unsigned>(app.board_channels)) != 0 && app.read_errors++ % 100U == 0U) {
                std::printf("Sensors: a sensor could not be read (%lu times)\r\n", static_cast<unsigned long>(app.read_errors));
            }
            for (std::size_t c = 0; c < source.spec.channels; ++c) {
                source.sample[c] = all[source.picked[c]];
            }
            continue;
        }
        (void)source.fifo->pop(Span<float>(source.sample.data(), source.spec.channels));
        const bool alive = source.fifo->alive(now, kSourceTimeoutMs);
        if (alive != source.alive) {
            source.alive = alive;
            std::printf("Sensors: source \"%s\" %s\r\n", source.spec.name.data(), alive ? "sends its samples" : "is silent");
            std::array<char, 24> subject {};
            (void)std::snprintf(subject.data(), subject.size(), "Quelle %s", source.spec.name.data());
            status_line(subject.data(), alive ? "sendet" : "keine Daten");
        }
    }
    ++app.ticks;
    for (std::size_t index = 0; index < app.stream_count; ++index) {
        Stream& stream = app.streams[index];
        bool complete = true;
        for (std::size_t s = stream.first_source; s < stream.first_source + stream.source_count; ++s) {
            complete = complete && (app.sources[s].spec.local || app.sources[s].alive);
        }
        if (!complete) { // a window with a silent source says nothing: it starts again when the source is back
            stream.filled = 0;
            stream.head = 0;
            stream.last_class = kMaxClasses;
            continue;
        }
        float* sample = stream.ring + stream.head * stream.channels;
        for (std::size_t s = stream.first_source; s < stream.first_source + stream.source_count; ++s) {
            sample = std::copy_n(app.sources[s].sample.begin(), app.sources[s].spec.channels, sample);
        }
#if EDGEIST_ENABLE_TRAINING
        if (app.cluster_up) { // a head without its workers trains nothing: these samples are not taught
            measure_sample(app, index, stream.ring + stream.head * stream.channels);
        }
#endif
        stream.head = (stream.head + 1U) % app.steps;
        stream.filled = std::min(stream.filled + 1U, app.steps);
        if (app.record && index == 0U) {
            record_sample(stream, app.steps);
        }
        if (stream.filled == app.steps && app.ticks % app.hop == 0U && app.cluster_up) {
            run_window(app, index);
        }
    }
}

#if EDGEIST_BOARD_NODE_COUNT > 1U
auto wait_for_network(std::uint32_t timeout_ms) noexcept -> bool
{
    const std::uint32_t start = board_millis();
    while (edgeist_net_ready() == 0) {
        edgeist_net_poll();
        if (board_millis() - start >= timeout_ms) {
            return false;
        }
    }
    return true;
}

// A worker: its layers for the head, and `info` and `weights` for whoever asks. It brings its
// streams up, serves the head, and brings them up again when the head went away: when its stream
// broke, or when nothing came from it for kHeadSilentMs (a head that was reset says nothing on a
// stream, and a worker has nothing to send that would find out).
[[noreturn]] auto run_worker(App& app) noexcept -> void
{
    std::array<char, 128> command {};
    bool connected = false;
    std::uint32_t heard_ms = 0;
    std::uint32_t frames = 0;
    for (;;) {
        while (edgeist_net_command(command.data(), command.size()) > 0U) {
            // The head commits checkpoints while the session runs: what `info` says is read now.
            app.generation = app.checkpoints != nullptr ? app.checkpoints->latest().sequence : 0U;
            handle_command(app, command.data());
        }
        if (!connected) {
            board_led(BOARD_LED_OK, 0);
            if (app.connected_once) {
                app.transport->close();
            }
            app.connected_once = true;
            if (!app.transport->connect(5000U).ok()) {
                continue; // the commands above are served between two tries
            }
            connected = true;
            heard_ms = board_millis();
            frames = app.worker->stats().frames_received;
            std::printf("Cluster: connected\r\n");
            board_led(BOARD_LED_OK, 1);
        }
        // Back here after 50 ms without a request, for the commands.
        const auto status = app.worker->serve(50U);
        const auto& stats = app.worker->stats();
        if (stats.frames_received != frames) {
            frames = stats.frames_received;
            heard_ms = board_millis();
        }
        if (status.code == edgeist::ErrorCode::Timeout) {
            if (board_millis() - heard_ms > kHeadSilentMs) {
                std::printf("Worker: nothing from the head for %lu s: connecting again\r\n", static_cast<unsigned long>(kHeadSilentMs / 1000U));
                connected = false;
            }
            continue;
        }
        std::printf("Worker: session %s, %lu frames received, %lu sent, %lu requests refused\r\n", status.ok() ? "ended" : "lost",
            static_cast<unsigned long>(stats.frames_received), static_cast<unsigned long>(stats.frames_sent), static_cast<unsigned long>(stats.errors_reported));
        if (!status.ok()) {
            print_status("Worker", status);
            connected = false; // the head went away: every stream again, then the next session
        }
    }
}
#endif

#endif // a node

} // namespace

extern "C" void edgeist_app_run(void)
{
#if EDGEIST_BOARD_SENSOR_SOURCE_ONLY
    std::printf("\r\nEdgeist %s on %s, sensors application, a source of samples, core clock %lu Hz\r\n", EDGEIST_BOARD_VERSION, board_name(),
        static_cast<unsigned long>(board_core_clock_hz()));
    if (!CycleTimer::enable()) {
        std::printf("Warning: no cycle counter, timings will read 0\r\n");
    }
    run_source();
#else
    std::printf("\r\nEdgeist %s on %s, sensors application, node %lu of %lu, training %s, core clock %lu Hz\r\n", EDGEIST_BOARD_VERSION, board_name(),
        static_cast<unsigned long>(EDGEIST_BOARD_NODE_INDEX), static_cast<unsigned long>(EDGEIST_BOARD_NODE_COUNT),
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
    std::printf("Model: %lu layers, %lu bytes, trainable image %lu bytes, %lu inputs, %lu outputs\r\n", static_cast<unsigned long>(info.layers.size()),
        static_cast<unsigned long>(model.size()), static_cast<unsigned long>(factory.size()), static_cast<unsigned long>(inputs),
        static_cast<unsigned long>(classes));
    static App app;
    app.classes = classes;
    app.inputs = inputs;
    app.factory = factory;
    app.fingerprint = edgeist::model_fingerprint(model);

    // --- Partition table: one entry per node; a board alone owns all layers ------------------------
    static std::array<Peer, kMaxNodes> peers {};
    static std::array<edgeist::PartitionConfig, kMaxNodes> partitions {};
    std::size_t node_count = 0;
    const char peer_table[] = EDGEIST_BOARD_PEER_TABLE;
    check(parse_peer_table(ConstSpan<char>(peer_table, sizeof(peer_table) - 1U), Span<Peer>(peers.data(), peers.size()), node_count), "peer table");
    const NodeIndex self = static_cast<NodeIndex>(EDGEIST_BOARD_NODE_INDEX);
    const std::uint32_t split[] = { 0U, EDGEIST_BOARD_SPLIT_LIST }; // split[k]: first layer of node k
    const auto layer_count = info.layers.size();
    if (EDGEIST_BOARD_SPLIT_COUNT + 1U == node_count) {
        for (std::size_t node = 0; node < node_count; ++node) {
            const auto last = node + 1U == node_count ? layer_count : split[node + 1U];
            partitions[node] = edgeist::PartitionConfig { split[node], static_cast<std::uint32_t>(last) };
        }
    } else {
        check(edgeist::examples::default_partitions(info, Span<edgeist::PartitionConfig>(partitions.data(), node_count)), "default split");
    }
    const ConstSpan<edgeist::PartitionConfig> table(partitions.data(), node_count);
    check(validate_partition_table(info, table), "partition table");
    if (node_count != EDGEIST_BOARD_NODE_COUNT || self >= node_count) {
        halt("cluster configuration", edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "node index and peer table do not match"));
    }
    app.node = self;
    app.node_count = node_count;
    app.layers = partitions[self];
    app.role = node_count == 1U ? "alone" : self == 0U ? "head" : "worker";
    app.info = &info;
    check(edgeist::describe_partition(info, app.layers, app.range), "layers of this board");
    std::printf("Layers [%lu, %lu) run on this board\r\n", static_cast<unsigned long>(app.layers.first_layer), static_cast<unsigned long>(app.layers.last_layer));

    // --- Checkpoints: newest valid slot, or the factory image -------------------------------------
    // A board whose checkpoint region is too small for the model runs it all the same: it starts
    // from the factory weights and says that it cannot keep what it learns (`info`: persistent=0).
    static edgeist::board::FlashDriver flash;
    const std::uint8_t* region = nullptr;
    std::size_t region_bytes = 0;
    board_storage_region(&region, &region_bytes);
    static edgeist::CheckpointManager checkpoints(flash, factory, app.fingerprint);
    const ByteSpan weights(g_weights.data(), g_weights.size());
    auto stored = flash.init(reinterpret_cast<std::uintptr_t>(region), region_bytes);
    if (stored.ok()) {
        stored = checkpoints.init();
        app.capacity = checkpoints.payload_capacity(); // known also when the image does not fit it
    }
    edgeist::CheckpointInfo loaded;
    if (stored.ok()) {
        stored = checkpoints.load_latest(weights, &loaded);
    }
    if (stored.ok()) {
        app.checkpoints = &checkpoints;
        app.generation = loaded.sequence;
        std::printf("Weights: loaded from %s, checkpoint generation %lu; a checkpoint slot holds %lu bytes\r\n", source_name(loaded.source),
            static_cast<unsigned long>(loaded.sequence), static_cast<unsigned long>(app.capacity));
    } else {
        print_status("Checkpoints", stored);
        std::memcpy(g_weights.data(), factory.data(), g_weights.size());
        std::printf("Weights: factory weights; this board cannot keep trained weights (a checkpoint slot holds %lu bytes, the trainable image has %lu)\r\n",
            static_cast<unsigned long>(app.capacity), static_cast<unsigned long>(g_weights.size()));
    }

    // --- Runtime with a static arena ---------------------------------------------------------------
    edgeist::TrainingConfig config;
    config.mode = EDGEIST_ENABLE_TRAINING == 0 ? edgeist::RuntimeMode::InferenceOnly
        : EDGEIST_BOARD_FROZEN_PREFIX > 0U     ? edgeist::RuntimeMode::FrozenLayerTraining
                                               : edgeist::RuntimeMode::FullTraining;
    config.frozen_prefix_layers = EDGEIST_BOARD_FROZEN_PREFIX;
    config.optimizer = static_cast<edgeist::OptimizerKind>(EDGEIST_BOARD_OPTIMIZER_KIND);
    config.loss = edgeist::LossKind::CrossEntropy;
    config.learning_rate = EDGEIST_BOARD_LEARNING_RATE;
    config.bptt_window = EDGEIST_BOARD_BPTT_WINDOW;
    config.gradient_clip_norm = EDGEIST_BOARD_CLIP_NORM;
    static edgeist::ScratchArena arena { ByteSpan(g_arena.data(), g_arena.size()) };
    static edgeist::SramStorage storage { weights };
    static edgeist::ModelRuntime runtime;
    check(runtime.init(edgeist::ModelView { model, ConstByteSpan(g_weights.data(), g_weights.size()) }, storage, arena, config, app.layers),
        "runtime init failed (arena too small? see EDGEIST_BOARD_ARENA_BYTES)");
    app.engine = Engine { &runtime, nullptr };

#if EDGEIST_BOARD_NODE_COUNT > 1U
    // --- Cluster: connect to the other boards --------------------------------------------------------
    while (!wait_for_network(30000U)) {
        std::printf("Network: no link yet, still waiting\r\n");
    }
    check(edgeist::net::cluster_transport(ClusterConfig { self, ConstSpan<Peer>(peers.data(), node_count) }, app.transport), "transport init failed");
    static NodeConfig node_config;
    node_config.partitions = table;
    static Coordinator coordinator;
    static Worker worker;
    if (self == 0U) {
        check(coordinator.init(*app.transport, runtime, weights, node_config, arena, app.checkpoints), "coordinator init failed");
        app.coordinator = &coordinator;
    } else {
        check(worker.init(*app.transport, runtime, weights, node_config, arena, app.checkpoints), "worker init failed");
        app.worker = &worker;
    }
    std::printf("Cluster: waiting for %lu other board(s)\r\n", static_cast<unsigned long>(node_count - 1U));
    if (self != 0U) {
        std::printf("Sensors: this board is a worker; `info` and `weights` on UDP port %lu\r\n", static_cast<unsigned long>(EDGEIST_BOARD_COMMAND_PORT));
        run_worker(app);
    }
    // The head connects and starts its session from its loop (bring_cluster_up()), where it
    // also answers commands while it waits for the workers.
    app.engine.coordinator = &coordinator;
    app.cluster_up = false;
#endif

    // --- Samples: the sources, the streams, the names of the classes ------------------------------------
    set_up_samples(app);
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
    board_led(BOARD_LED_OK, 1);
    std::printf("Sensors: running; commands on UDP port %lu (boards/common/tools/sensor_teach.py)\r\n", static_cast<unsigned long>(EDGEIST_BOARD_COMMAND_PORT));

    // --- Sampling, windows, commands -----------------------------------------------------------------
    const std::uint32_t period_ms = std::max<std::uint32_t>(1U, 1000U / EDGEIST_BOARD_SENSOR_RATE_HZ);
    if (app.board_channels != 0U) {
        time_the_sensors(app.board_channels, period_ms);
    }
    std::array<char, 128> command {};
    std::uint32_t next = board_millis();
    for (;;) {
        // Commands are served in every pass, also when sampling has fallen behind.
        while (edgeist_net_command(command.data(), command.size()) > 0U) {
            handle_command(app, command.data());
        }
        take_datagrams(app);
#if EDGEIST_BOARD_NODE_COUNT > 1U
        if (!app.cluster_up) {
            (void)bring_cluster_up(app); // up to 4 s; the commands above are served between two tries
            next = board_millis();
            continue;
        }
        if (board_millis() - app.spoke_ms >= kKeepAliveMs) {
            // Nothing went through the workers for a second (no window, a silent source): a frame
            // that changes nothing tells them that the head is there, and the head that they are.
            (void)engine_ok(app, app.coordinator->reset_state(), "keep-alive");
        }
#endif
        if (static_cast<std::int32_t>(board_millis() - next) < 0) {
            edgeist_net_poll(); // yields the CPU for a tick
            continue;
        }
        next += period_ms;
        if (static_cast<std::int32_t>(board_millis() - next) > static_cast<std::int32_t>(10U * period_ms)) {
            next = board_millis(); // fell behind by more than 10 samples (a checkpoint commit): start the clock again
        }
        tick(app);
    }
#endif
}
