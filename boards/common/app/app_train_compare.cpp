// Edgeist on a board: the device side of "train on the PC and on the device,
// then compare" (examples/train_compare). Selected with -DEDGEIST_BOARD_APP=train_compare.
//
// The case exported on the PC (model, initial weights, data set and recipe) is stored in
// flash. After reset the board evaluates the model on the evaluation split, trains it as
// the recipe says, evaluates again and writes the log of examples/train_compare on the
// console of the board: every line of it starts with "@tc ". Capture the port and
// pass the file to compare.py.
//
// The parameters that the recipe does not train are part of the model image and are read
// where they are, in flash; only the trainable image is copied to SRAM. An int8 case is
// evaluated with inference_u8 and trained with train_sample_u8 on the 8-bit samples in
// flash, without a float copy of a sample.
//
// Distributed (EDGEIST_BOARD_PEERS names several boards): node 0 runs the case through the
// coordinator of edgeist::distributed and writes the log; every other node holds the model,
// the trainable image and the recipe (no data set) and computes its layers for each session
// until it is reset. When the case has partition images (split_case.py), every node holds the
// partition image of its own layers only (doc/file_format.md, section 3.3): the headers of all
// layers and the parameters of its own, so that the model can be larger than any one board.
// Node 0 also sends its progress as status lines into the network (edgeist_net_status()),
// which the MCBSTM32F200 shows on its display.
//
// The run always starts from the weights in flash and commits no checkpoint, so a reset
// repeats exactly the same run. The arena, the working copy of the trainable image and the
// line buffer are static. As in the default application, the heap is used once, at
// start-up, for the small tables of the runtime (the layer list of the model and the offset
// tables of ModelRuntime), and not during inference or training. Nothing here throws.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "edgeist/edgeist.hpp"
#include "board_platform.hpp" // edgeist::board::CycleTimer
#include "train_compare/runner.hpp"

#include "edgeist_app.h"
#include "edgeist_board.h"
#include "edgeist_board_config.h"
#include "edgeist_net.h"

#if EDGEIST_BOARD_NODE_COUNT > 1U
#include "default_partitions.hpp" // examples/common: the default split, on valid partition cuts
#include "edgeist/distributed/peer_table.hpp"
#include "edgeist_net_cluster.hpp" // the cluster transport of the network stack (lwip_tcp, posix_tcp)
#endif

extern "C" {
// assets.S
extern const std::uint8_t edgeist_model_start[];
extern const std::uint8_t edgeist_model_end[];
extern const std::uint8_t edgeist_trainable_start[];
extern const std::uint8_t edgeist_trainable_end[];
extern const std::uint8_t edgeist_samples_start[]; // the data set of the case (empty on a worker)
extern const std::uint8_t edgeist_samples_end[];
extern const std::uint8_t edgeist_recipe_start[];
extern const std::uint8_t edgeist_recipe_end[];
}

namespace {

using edgeist::ByteSpan;
using edgeist::ConstByteSpan;
using edgeist::ConstSpan;
using edgeist::Span;
using edgeist::board::CycleTimer;
namespace tc = edgeist::train_compare;

// All working memory of the application.
alignas(16) std::array<std::byte, EDGEIST_BOARD_ARENA_BYTES> g_arena; // runtime buffers and the sample buffers
alignas(16) std::array<std::byte, EDGEIST_BOARD_TRAINABLE_BYTES> g_weights; // SRAM working copy of the trainable image
std::array<char, 2U * tc::kMinLineChars> g_line;

[[nodiscard]] auto blob(const std::uint8_t* first, const std::uint8_t* last) noexcept -> ConstByteSpan
{
    return ConstByteSpan(reinterpret_cast<const std::byte*>(first), static_cast<std::size_t>(last - first));
}

// Log lines go to the console as they are, terminated with CR LF. The network is polled
// between lines so that the board keeps answering while it trains.
class ConsoleSink final : public tc::LineSink {
public:
    auto write_line(const char* text, std::size_t length) noexcept -> void override
    {
        std::fwrite(text, 1U, length, stdout);
        std::fputs("\r\n", stdout);
        edgeist_net_poll();
    }
};

auto elapsed_micros(void* context) noexcept -> std::uint64_t
{
    return static_cast<const CycleTimer*>(context)->elapsed_us();
}

// Progress of the run as status lines into the network (and to this board's own display).
auto status_line(void* /*context*/, const char* text) noexcept -> void
{
    edgeist_net_status(text);
}

auto print_failure(const char* what, edgeist::Status status) noexcept -> void
{
    const auto code = edgeist::to_string(status.code);
    std::printf("%s: %.*s: %.*s\r\nEdgeist: stopped\r\n", what, static_cast<int>(code.size()), code.data(), static_cast<int>(status.message.size()),
        status.message.data());
    char line[96];
    std::snprintf(line, sizeof(line), "Fehler: %.*s", static_cast<int>(status.message.size()), status.message.data());
    edgeist_net_status(line);
    board_led(BOARD_LED_ERROR, 1);
}

#if EDGEIST_BOARD_NODE_COUNT > 1U
using namespace edgeist::distributed;

// Peer table and partition table of the cluster, from edgeist_board_config.h.
[[nodiscard]] auto cluster_tables(const tc::CaseFiles& files, Span<Peer> peers, Span<edgeist::PartitionConfig> partitions, std::size_t& node_count) noexcept
    -> edgeist::Status
{
    const char peer_table[] = EDGEIST_BOARD_PEER_TABLE;
    EDGEIST_RETURN_IF_ERROR(parse_peer_table(ConstSpan<char>(peer_table, sizeof(peer_table) - 1U), peers, node_count));
    if (node_count != EDGEIST_BOARD_NODE_COUNT || EDGEIST_BOARD_NODE_INDEX >= node_count) {
        return edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "node index and peer table do not match");
    }
    edgeist::ModelInfo info;
    EDGEIST_RETURN_IF_ERROR(edgeist::validate_model(files.model, files.trainable, &info));
    const auto layer_count = static_cast<std::uint32_t>(info.layers.size());
    const std::uint32_t split[] = { 0U, EDGEIST_BOARD_SPLIT_LIST }; // split[k]: first layer of node k
    if (EDGEIST_BOARD_SPLIT_COUNT + 1U == node_count) {
        for (std::size_t node = 0; node < node_count; ++node) {
            const auto last = node + 1U == node_count ? layer_count : split[node + 1U];
            partitions[node] = edgeist::PartitionConfig { split[node], last };
        }
    } else {
        EDGEIST_RETURN_IF_ERROR(edgeist::examples::default_partitions(info, partitions.subspan(0U, node_count)));
    }
    return validate_partition_table(info, ConstSpan<edgeist::PartitionConfig>(partitions.data(), node_count));
}

// A worker: serves one session after the other until the board is reset.
auto run_worker(const tc::CaseFiles& files, const tc::Workspace& workspace, Transport& transport, ConstSpan<edgeist::PartitionConfig> partitions) noexcept
    -> void
{
    static tc::CaseWorker worker;
    if (const auto ready = worker.init(files, workspace, transport, partitions); !ready.ok()) {
        print_failure("train_compare worker", ready);
        return;
    }
    const auto part = worker.partition();
    char line[96];
    std::snprintf(line, sizeof(line), "Knoten %u: Schichten [%lu, %lu) bereit", static_cast<unsigned>(EDGEIST_BOARD_NODE_INDEX),
        static_cast<unsigned long>(part.first_layer), static_cast<unsigned long>(part.last_layer));
    std::printf("%s\r\n", line);
    board_status_line(line); // this board's own display; not sent into the network
    for (;;) {
        board_led(BOARD_LED_OK, 1);
        const auto served = worker.serve(kWaitForever);
        board_led(BOARD_LED_OK, 0);
        const auto& stats = worker.stats();
        std::printf("Worker: session %s, %lu frames received, %lu sent, arena peak %lu of %lu bytes\r\n", served.ok() ? "ended" : "lost",
            static_cast<unsigned long>(stats.frames_received), static_cast<unsigned long>(stats.frames_sent), static_cast<unsigned long>(worker.arena_peak()),
            static_cast<unsigned long>(g_arena.size()));
        std::snprintf(line, sizeof(line), "Knoten %u: Sitzung %s, %lu Rahmen", static_cast<unsigned>(EDGEIST_BOARD_NODE_INDEX), served.ok() ? "beendet" : "verloren",
            static_cast<unsigned long>(stats.frames_received));
        board_status_line(line);
        if (!served.ok()) {
            // The coordinator went away: bring all streams up again and wait for the next session.
            if (const auto again = transport.connect(kWaitForever); !again.ok()) {
                print_failure("reconnecting", again);
                return;
            }
        }
    }
}
#endif

} // namespace

extern "C" void edgeist_app_run(void)
{
    std::printf("\r\nEdgeist %s on %s, train_compare, node %u of %u, training %s, core clock %lu Hz\r\n", EDGEIST_BOARD_VERSION, board_name(),
        static_cast<unsigned>(EDGEIST_BOARD_NODE_INDEX), static_cast<unsigned>(EDGEIST_BOARD_NODE_COUNT), EDGEIST_ENABLE_TRAINING != 0 ? "enabled" : "compiled out",
        static_cast<unsigned long>(board_core_clock_hz()));
    static CycleTimer timer;
    const bool have_clock = CycleTimer::enable();
    if (!have_clock) {
        std::printf("Warning: no cycle counter, the log will hold no time lines\r\n");
    }
    timer.start();
    const tc::CaseFiles files { blob(edgeist_model_start, edgeist_model_end), blob(edgeist_trainable_start, edgeist_trainable_end),
        blob(edgeist_samples_start, edgeist_samples_end), blob(edgeist_recipe_start, edgeist_recipe_end) };
    const tc::Workspace workspace { ByteSpan(g_arena.data(), g_arena.size()), ByteSpan(g_weights.data(), g_weights.size()),
        Span<char>(g_line.data(), g_line.size()) };
    tc::RunOptions options;
    options.clock = have_clock ? &elapsed_micros : nullptr;
    options.clock_context = &timer;
    options.status = &status_line;

#if EDGEIST_BOARD_NODE_COUNT > 1U
    // --- Cluster: peer and partition table, network, streams to the other boards ----------------
    static std::array<Peer, kMaxNodes> peers {};
    static std::array<edgeist::PartitionConfig, kMaxNodes> partitions {};
    std::size_t node_count = 0;
    if (const auto tables = cluster_tables(files, Span<Peer>(peers.data(), peers.size()),
            Span<edgeist::PartitionConfig>(partitions.data(), partitions.size()), node_count);
        !tables.ok()) {
        print_failure("cluster configuration", tables);
        return;
    }
    const auto self = static_cast<NodeIndex>(EDGEIST_BOARD_NODE_INDEX);
    std::printf("Layers [%lu, %lu) run on this board\r\n", static_cast<unsigned long>(partitions[self].first_layer),
        static_cast<unsigned long>(partitions[self].last_layer));
    // A node of a cluster cannot do anything without the network, so it waits for the link
    // as long as it takes: a PHY that comes up without its configuration after a reset (seen
    // on the NUCLEO-F767ZI, restored by the PHY guard), a switch port that negotiates slowly or
    // an access point that is not in range yet must not leave a node out of the cluster for good.
    std::uint32_t waited_from = board_millis();
    while (edgeist_net_ready() == 0) {
        edgeist_net_poll();
        if (board_millis() - waited_from >= 30000U) {
            std::printf("Network: no link yet, still waiting\r\n");
            waited_from = board_millis();
        }
    }
    // The transport of this board's network stack (Ethernet or WLAN makes no difference to the peers).
    Transport* stream = nullptr;
    if (const auto ready = edgeist::net::cluster_transport(ClusterConfig { self, ConstSpan<Peer>(peers.data(), node_count) }, stream); !ready.ok()) {
        print_failure("transport", ready);
        return;
    }
    Transport& transport = *stream;
    std::printf("Cluster: waiting for %lu other board(s)\r\n", static_cast<unsigned long>(node_count - 1U));
    if (const auto connected = transport.connect(kWaitForever); !connected.ok()) {
        print_failure("connecting to the other boards", connected);
        return;
    }
    std::printf("Cluster: connected\r\n");
    const ConstSpan<edgeist::PartitionConfig> table(partitions.data(), node_count);
    if (self != 0U) {
        run_worker(files, workspace, transport, table);
        return;
    }
    static tc::ClusterRun cluster;
    cluster.transport = &transport;
    cluster.partitions = table;
    options.cluster = &cluster;
    char line[96];
    std::snprintf(line, sizeof(line), "Cluster aus %lu Knoten verbunden", static_cast<unsigned long>(node_count));
    edgeist_net_status(line);
#endif

    static ConsoleSink console;
    tc::RunSummary summary;
    const auto status = tc::run_case(files, workspace, console, options, &summary);
    if (!status.ok()) {
        // The reason is in the log ("@tc error ..."); a common one is an arena that is too
        // small for the case: see EDGEIST_BOARD_ARENA_BYTES and the "needs" line of the log.
        print_failure("train_compare", status);
        return;
    }
    std::printf("train_compare: %lu of %lu correct before training", static_cast<unsigned long>(summary.correct_before),
        static_cast<unsigned long>(summary.eval_count));
    if (summary.trained) {
        std::printf(", %lu after %lu steps", static_cast<unsigned long>(summary.correct_after), static_cast<unsigned long>(summary.steps));
    }
    std::printf("; arena peak %lu of %lu bytes\r\nEdgeist: done\r\n", static_cast<unsigned long>(summary.arena_peak_bytes),
        static_cast<unsigned long>(g_arena.size()));
    board_led(BOARD_LED_OK, 1);
}
