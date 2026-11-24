// The default Edgeist application, the same on every board.
//
// Stand-alone build (one node): validate the model stored in flash, load the newest
// checkpoint (factory weights on first boot), run inference on the embedded samples,
// retrain on them, commit the result as a new checkpoint and print timing and memory
// figures on the console.
//
// Cluster build (EDGEIST_BOARD_PEERS lists several boards): the same model is split by
// layers across the boards. Node 0 is the coordinator and does the work above through
// the cluster; the other boards are workers.
//
// No heap is used after start-up and nothing here throws: the firmware is built with
// -fno-exceptions -fno-rtti.

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include "app_common.hpp"
#include "default_partitions.hpp" // examples/common: the default split, on valid partition cuts
#include "edgeist/distributed/peer_table.hpp"
#include "edgeist_app.h"
#include "edgeist_board.h"
#include "edgeist_net.h"
#include "inference.hpp"
#include "retraining.hpp"

#if EDGEIST_BOARD_NODE_COUNT > 1U
#include "edgeist_net_cluster.hpp" // the cluster transport of the network stack (lwip_tcp, posix_tcp)
#endif

extern "C" {
// assets.S
extern const std::uint8_t edgeist_model_start[];
extern const std::uint8_t edgeist_model_end[];
extern const std::uint8_t edgeist_trainable_start[];
extern const std::uint8_t edgeist_trainable_end[];
extern const std::uint8_t edgeist_samples_start[];
extern const std::uint8_t edgeist_samples_end[];
}

namespace {

using namespace edgeist::app;
using edgeist::ByteSpan;
using edgeist::ConstByteSpan;
using edgeist::ConstSpan;
using edgeist::Span;
using namespace edgeist::distributed;

// All working memory of the application. Nothing else is allocated after start-up.
alignas(16) std::array<std::byte, EDGEIST_BOARD_ARENA_BYTES> g_arena; // activations, gradients, optimizer state, frame buffer
alignas(16) std::array<std::byte, EDGEIST_BOARD_TRAINABLE_BYTES> g_weights; // SRAM working copy of the trainable image

auto print_memory_report(const edgeist::MemoryReport& report) noexcept -> void
{
    // "held" are the hold slots of a model with skip connections (doc/graph_execution.md); 0 for a chain.
    std::printf("Memory plan: model in flash %lu, trainable image %lu (SRAM copy %lu), persistent SRAM %lu, activations %lu, "
                "held activations %lu, gradients %lu, held gradients %lu, optimizer state %lu, temporaries %lu, peak arena %lu bytes\r\n",
        static_cast<unsigned long>(report.model_flash_bytes), static_cast<unsigned long>(report.trainable_storage_bytes),
        static_cast<unsigned long>(report.trainable_sram_bytes), static_cast<unsigned long>(report.persistent_sram_bytes),
        static_cast<unsigned long>(report.activation_scratch_bytes), static_cast<unsigned long>(report.activation_hold_bytes),
        static_cast<unsigned long>(report.gradient_bytes), static_cast<unsigned long>(report.gradient_hold_bytes),
        static_cast<unsigned long>(report.optimizer_state_bytes), static_cast<unsigned long>(report.temporary_bytes),
        static_cast<unsigned long>(report.total_peak_sram_bytes));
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
#endif

} // namespace

extern "C" void edgeist_app_run(void)
{
    std::printf("\r\nEdgeist %s on %s, node %lu of %lu, training %s, core clock %lu Hz\r\n", EDGEIST_BOARD_VERSION, board_name(),
        static_cast<unsigned long>(EDGEIST_BOARD_NODE_INDEX), static_cast<unsigned long>(EDGEIST_BOARD_NODE_COUNT),
        EDGEIST_ENABLE_TRAINING != 0 ? "enabled" : "compiled out", static_cast<unsigned long>(board_core_clock_hz()));
    if (!CycleTimer::enable()) {
        std::printf("Warning: no cycle counter, timings will read 0\r\n");
    }

    // --- Model and factory weights, read in place from flash --------------------------
    const auto model = blob(edgeist_model_start, edgeist_model_end);
    const auto factory = blob(edgeist_trainable_start, edgeist_trainable_end);
    static edgeist::ModelInfo info; // static: keeps its per-layer table off the stack
    check(edgeist::validate_model(model, factory, &info), "model validation failed");
    std::size_t classes = 0;
    std::size_t input_elements = 0;
    check(info.output.elements(classes), "model output shape invalid");
    check(info.input.elements(input_elements), "model input shape invalid");
    std::printf("Model: %lu layers, %lu bytes, trainable image %lu bytes, %lu inputs, %lu outputs\r\n", static_cast<unsigned long>(info.layers.size()),
        static_cast<unsigned long>(model.size()), static_cast<unsigned long>(factory.size()), static_cast<unsigned long>(input_elements),
        static_cast<unsigned long>(classes));
    if (factory.size() != g_weights.size() || input_elements != kPixels || classes == 0U || classes > kMaxClasses) {
        halt("embedded files", edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "model, weights and samples do not fit this firmware build"));
    }
    Samples samples;
    samples.records = blob(edgeist_samples_start, edgeist_samples_end);
    samples.count = samples.records.size() / kRecordBytes;
    samples.classes = classes;
    if (samples.count == 0U || samples.records.size() % kRecordBytes != 0U) {
        halt("embedded samples", edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "sample file is not a whole number of records"));
    }
    for (std::size_t i = 0; i < samples.count; ++i) {
        if (samples.load(i) >= classes) {
            halt("embedded samples", edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "a sample has a label the model has no output for"));
        }
    }

    // --- Checkpoints: newest valid slot, or the factory image -----------------------------
    static edgeist::board::FlashDriver flash;
    const std::uint8_t* region = nullptr;
    std::size_t region_bytes = 0;
    board_storage_region(&region, &region_bytes); // linker script or partition table of the board
    check(flash.init(reinterpret_cast<std::uintptr_t>(region), region_bytes), "checkpoint flash region");
    static edgeist::CheckpointManager checkpoints(flash, factory, edgeist::model_fingerprint(model));
    const ByteSpan weights(g_weights.data(), g_weights.size());
    check(checkpoints.init(), "checkpoint scan failed");
    edgeist::CheckpointInfo loaded;
    check(checkpoints.load_latest(weights, &loaded), "loading weights failed");
    std::printf("Weights: loaded from %s, checkpoint generation %lu (flash ECC errors seen: %lu)\r\n", source_name(loaded.source),
        static_cast<unsigned long>(loaded.sequence), static_cast<unsigned long>(flash.ecc_errors()));

    // --- Partition table: one entry per node; a stand-alone board owns all layers ----------
    static std::array<Peer, kMaxNodes> peers {};
    static std::array<edgeist::PartitionConfig, kMaxNodes> partitions {};
    std::size_t node_count = 0;
    const char peer_table[] = EDGEIST_BOARD_PEER_TABLE;
    check(parse_peer_table(ConstSpan<char>(peer_table, sizeof(peer_table) - 1U), Span<Peer>(peers.data(), peers.size()), node_count), "peer table");
    const NodeIndex self = static_cast<NodeIndex>(EDGEIST_BOARD_NODE_INDEX);
    const std::uint32_t split[] = { 0U, EDGEIST_BOARD_SPLIT_LIST }; // split[k]: first layer of node k
    const auto layer_count = info.layers.size();
    if (EDGEIST_BOARD_SPLIT_COUNT + 1U == node_count) {
        // EDGEIST_BOARD_SPLIT is taken as given; validate_partition_table says why if it cannot be used.
        for (std::size_t node = 0; node < node_count; ++node) {
            const auto last = node + 1U == node_count ? layer_count : split[node + 1U];
            partitions[node] = edgeist::PartitionConfig { split[node], static_cast<std::uint32_t>(last) };
        }
    } else {
        // Layers divided evenly; in a model with skip connections the boundaries move to valid cuts.
        check(edgeist::examples::default_partitions(info, Span<edgeist::PartitionConfig>(partitions.data(), node_count)), "default split");
    }
    const ConstSpan<edgeist::PartitionConfig> table(partitions.data(), node_count);
    check(validate_partition_table(info, table), "partition table");
    if (node_count != EDGEIST_BOARD_NODE_COUNT || self >= node_count) {
        halt("cluster configuration", edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "node index and peer table do not match"));
    }

    // --- Runtime with a static arena ---------------------------------------------------------
    edgeist::TrainingConfig config;
    const bool training = EDGEIST_ENABLE_TRAINING != 0 && EDGEIST_BOARD_TRAIN_EPOCHS > 0U;
    // With a frozen prefix only the layers from EDGEIST_BOARD_FROZEN_PREFIX on are trained: a node
    // of a cluster whose layers all lie in front of it computes forward passes only.
    config.mode = !training                         ? edgeist::RuntimeMode::InferenceOnly
        : EDGEIST_BOARD_FROZEN_PREFIX > 0U ? edgeist::RuntimeMode::FrozenLayerTraining
                                           : edgeist::RuntimeMode::FullTraining;
    config.frozen_prefix_layers = EDGEIST_BOARD_FROZEN_PREFIX;
    config.optimizer = edgeist::OptimizerKind::Sgd;
    config.loss = edgeist::LossKind::CrossEntropy;
    config.learning_rate = EDGEIST_BOARD_LEARNING_RATE;
    edgeist::MemoryReport report;
    check(edgeist::MemoryPlanner::estimate(info, config, partitions[self], report), "memory planning failed");
    print_memory_report(report);
    std::printf("Layers [%lu, %lu) run on this board\r\n", static_cast<unsigned long>(partitions[self].first_layer),
        static_cast<unsigned long>(partitions[self].last_layer));

    static edgeist::ScratchArena arena { ByteSpan(g_arena.data(), g_arena.size()) };
    static edgeist::SramStorage storage { weights };
    static edgeist::ModelRuntime runtime;
    check(runtime.init(edgeist::ModelView { model, ConstByteSpan(g_weights.data(), g_weights.size()) }, storage, arena, config, partitions[self]),
        "runtime init failed (arena too small? see EDGEIST_BOARD_ARENA_BYTES)");

    Engine engine { &runtime, nullptr };

#if EDGEIST_BOARD_NODE_COUNT > 1U
    // --- Cluster: connect to the other boards --------------------------------------------------
    // A node of a cluster waits for the link as long as it takes: a PHY that comes up without
    // its configuration after a reset (NUCLEO-F767ZI, restored by the PHY guard), a slow
    // switch port or an access point that is not in range yet must not leave it out of the
    // cluster for good.
    while (!wait_for_network(30000U)) {
        std::printf("Network: no link yet, still waiting\r\n");
    }
    // The transport of this board's network stack; it does not matter to the other boards
    // whether this one is on Ethernet or on WLAN.
    Transport* stream = nullptr;
    check(edgeist::net::cluster_transport(ClusterConfig { self, ConstSpan<Peer>(peers.data(), node_count) }, stream), "transport init failed");
    Transport& transport = *stream;
    NodeConfig node_config;
    node_config.partitions = table;
    static Coordinator coordinator;
    static Worker worker;
    if (self == 0U) {
        check(coordinator.init(transport, runtime, weights, node_config, arena, &checkpoints), "coordinator init failed");
    } else {
        check(worker.init(transport, runtime, weights, node_config, arena, &checkpoints), "worker init failed");
    }
    std::printf("Cluster: waiting for %lu other board(s)\r\n", static_cast<unsigned long>(node_count - 1U));
    check(transport.connect(kWaitForever), "connecting to the other boards failed");
    std::printf("Cluster: connected\r\n");

    if (self != 0U) {
        // Worker: serve sessions until the board is reset.
        for (;;) {
            board_led(BOARD_LED_OK, 1);
            const auto status = worker.serve(kWaitForever);
            board_led(BOARD_LED_OK, 0);
            const auto& stats = worker.stats();
            std::printf("Worker: session %s, %lu frames received, %lu sent, %lu requests refused, arena peak %lu bytes\r\n",
                status.ok() ? "ended" : "lost", static_cast<unsigned long>(stats.frames_received), static_cast<unsigned long>(stats.frames_sent),
                static_cast<unsigned long>(stats.errors_reported), static_cast<unsigned long>(arena.peak()));
            if (!status.ok()) {
                print_status("Worker", status);
                // The coordinator went away: bring all streams up again and wait for the next session.
                check(transport.connect(kWaitForever), "reconnecting failed");
            }
        }
    }

    check(coordinator.start_session(), "session handshake failed");
    std::printf("Cluster: session started, checkpoint generation %lu\r\n", static_cast<unsigned long>(coordinator.generation()));
    engine.coordinator = &coordinator;
#endif

    // --- Inference, retraining, checkpoint ---------------------------------------------------
    evaluate(engine, samples, config.loss, training ? "before training" : "(no training in this build)");
#if EDGEIST_ENABLE_TRAINING
    if (training) {
        retrain(engine, samples);
        evaluate(engine, samples, config.loss, "after training");
#if EDGEIST_BOARD_NODE_COUNT > 1U
        CycleTimer timer;
        timer.start();
        check(coordinator.commit(), "checkpoint commit failed");
        std::printf("Checkpoint: generation %lu committed on all boards in %lu ms\r\n", static_cast<unsigned long>(coordinator.generation()),
            static_cast<unsigned long>(timer.elapsed_us() / 1000U));
#else
        commit_checkpoint(checkpoints, ConstByteSpan(g_weights.data(), g_weights.size()));
#endif
    }
#endif
#if EDGEIST_BOARD_NODE_COUNT > 1U
    check(coordinator.end_session(), "ending the session failed");
    std::printf("Cluster: session ended, %lu frames sent\r\n", static_cast<unsigned long>(coordinator.stats().frames_sent));
#endif

    std::printf("Arena: peak %lu of %lu bytes\r\n", static_cast<unsigned long>(arena.peak()), static_cast<unsigned long>(g_arena.size()));
    std::printf("Edgeist: done\r\n");
    board_led(BOARD_LED_OK, 1);
}
