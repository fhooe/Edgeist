// Edgeist on the NUCLEO-H563ZI.
//
// Stand-alone build (one node): validate the model stored in flash, load the newest
// checkpoint (factory weights on first boot), run inference on the embedded samples,
// run a short training round, commit the result as a new checkpoint and print timing
// and memory figures on the ST-LINK virtual COM port.
//
// Cluster build (EDGEIST_BOARD_PEERS lists several boards): the same model is split by
// layers across the boards. Node 0 is the coordinator and does the work above through
// the cluster; the other boards are workers.
//
// No heap is used after start-up and nothing here throws: the firmware is built with
// -fno-exceptions -fno-rtti.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "edgeist/distributed/lwip_tcp.hpp"
#include "edgeist/distributed/node.hpp"
#include "edgeist/distributed/peer_table.hpp"
#include "edgeist/edgeist.hpp"
#include "edgeist/platform/stm32h5/cycle_timer.hpp"
#include "edgeist/platform/stm32h5/flash_driver.hpp"

#include "edgeist_app.h"
#include "edgeist_board_config.h"
#include "lwip/opt.h" // TCP_WND, for the transport's receive buffers
#include "main.h"

extern "C" {
// App/assets.S
extern const std::uint8_t edgeist_model_start[];
extern const std::uint8_t edgeist_model_end[];
extern const std::uint8_t edgeist_trainable_start[];
extern const std::uint8_t edgeist_trainable_end[];
extern const std::uint8_t edgeist_samples_start[];
extern const std::uint8_t edgeist_samples_end[];
// STM32H563xx_FLASH.ld
extern const std::uint8_t __edgeist_checkpoint_start[];
extern const std::uint8_t __edgeist_checkpoint_end[];
}

namespace {

using edgeist::ByteSpan;
using edgeist::ConstByteSpan;
using edgeist::ConstSpan;
using edgeist::Span;
using edgeist::Status;
using edgeist::platform::stm32h5::CycleTimer;
using namespace edgeist::distributed;

// A sample record: 784 little-endian float32 pixel values followed by one label byte.
constexpr std::size_t kPixels = 784;
constexpr std::size_t kRecordBytes = kPixels * sizeof(float) + 1U;
constexpr std::size_t kMaxClasses = 64;

// All working memory of the application. Nothing else is allocated after start-up.
alignas(16) std::array<std::byte, EDGEIST_BOARD_ARENA_BYTES> g_arena;        // activations, gradients, optimizer state, frame buffer
alignas(16) std::array<std::byte, EDGEIST_BOARD_TRAINABLE_BYTES> g_weights;  // SRAM working copy of the trainable image
alignas(4) std::array<float, kPixels> g_input;
std::array<float, kMaxClasses> g_output;
std::array<float, kMaxClasses> g_target;
#if EDGEIST_BOARD_NODE_COUNT > 1U
std::array<std::byte, (EDGEIST_BOARD_NODE_COUNT - 1U) * TCP_WND> g_rx_storage; // receive buffers of the lwip_tcp transport
#endif

[[nodiscard]] auto blob(const std::uint8_t* first, const std::uint8_t* last) noexcept -> ConstByteSpan
{
    return ConstByteSpan(reinterpret_cast<const std::byte*>(first), static_cast<std::size_t>(last - first));
}

auto print_status(const char* what, Status status) noexcept -> void
{
    const auto code = edgeist::to_string(status.code);
    std::printf("%s: %.*s: %.*s\r\n", what, static_cast<int>(code.size()), code.data(), static_cast<int>(status.message.size()),
        status.message.data());
}

// Prints `value` with three decimals without pulling floating-point printf into the image.
auto print_milli(const char* label, float value, const char* unit) noexcept -> void
{
    const bool negative = value < 0.0F;
    const auto milli = static_cast<std::uint32_t>((negative ? -value : value) * 1000.0F + 0.5F);
    std::printf("%s%s%lu.%03lu%s", label, negative ? "-" : "", static_cast<unsigned long>(milli / 1000U),
        static_cast<unsigned long>(milli % 1000U), unit);
}

// Stops with the red LED on. The network keeps running so the board still answers a ping.
[[noreturn]] auto halt(const char* what, Status status) noexcept -> void
{
    print_status(what, status);
    std::printf("Edgeist: stopped\r\n");
    BSP_LED_Off(LED_GREEN);
    BSP_LED_On(LED_RED);
    for (;;) {
        edgeist_network_poll();
    }
}

auto check(Status status, const char* what) noexcept -> void
{
    if (!status.ok()) {
        halt(what, status);
    }
}

// Inference and training either on this board's runtime or, on node 0 of a cluster, through the coordinator.
struct Engine {
    edgeist::ModelRuntime* runtime { nullptr };
    Coordinator* coordinator { nullptr };

    [[nodiscard]] auto inference(ConstSpan<float> input, Span<float> output) const noexcept -> Status
    {
        return coordinator != nullptr ? coordinator->inference(input, output) : runtime->inference(input, output);
    }
#if EDGEIST_ENABLE_TRAINING
    [[nodiscard]] auto begin_micro_batch() const noexcept -> Status
    {
        return coordinator != nullptr ? coordinator->begin_micro_batch() : runtime->begin_micro_batch();
    }
    [[nodiscard]] auto train_sample(ConstSpan<float> input, ConstSpan<float> target, float& loss) const noexcept -> Status
    {
        return coordinator != nullptr ? coordinator->train_sample(input, target, &loss) : runtime->train_sample(input, target, &loss);
    }
    [[nodiscard]] auto apply_updates(std::uint32_t samples) const noexcept -> Status
    {
        return coordinator != nullptr ? coordinator->apply_updates(samples) : runtime->apply_updates(samples);
    }
#endif
};

struct Samples {
    ConstByteSpan records;
    std::size_t count { 0 };
    std::size_t classes { 0 };

    // Copies record `index` into the aligned input buffer and returns its label.
    [[nodiscard]] auto load(std::size_t index) const noexcept -> std::size_t
    {
        const auto* record = records.data() + index * kRecordBytes;
        std::memcpy(g_input.data(), record, kPixels * sizeof(float));
        return static_cast<std::size_t>(record[kPixels * sizeof(float)]);
    }
};

// Inference over all embedded samples: accuracy, mean loss and time per sample.
auto evaluate(const Engine& engine, const Samples& samples, edgeist::LossKind loss_kind, const char* label) noexcept -> void
{
    std::size_t correct = 0;
    float loss_sum = 0.0F;
    std::uint64_t total_us = 0;
    std::uint64_t worst_us = 0;
    CycleTimer timer;
    const Span<float> output(g_output.data(), samples.classes);
    for (std::size_t i = 0; i < samples.count; ++i) {
        const auto expected = samples.load(i);
        timer.start();
        check(engine.inference(ConstSpan<float>(g_input.data(), g_input.size()), output), "inference failed");
        const auto elapsed = timer.elapsed_us();
        total_us += elapsed;
        worst_us = std::max(worst_us, elapsed);
        const auto predicted = static_cast<std::size_t>(std::max_element(output.begin(), output.end()) - output.begin());
        correct += predicted == expected ? 1U : 0U;
        std::fill(g_target.begin(), g_target.end(), 0.0F);
        g_target[expected] = 1.0F;
        float loss = 0.0F;
        check(edgeist::losses::value(loss_kind, ConstSpan<float>(output.data(), output.size()), ConstSpan<float>(g_target.data(), samples.classes), loss),
            "loss evaluation failed");
        loss_sum += loss;
        std::printf("  sample %lu: label %lu, predicted %lu, %lu us\r\n", static_cast<unsigned long>(i), static_cast<unsigned long>(expected),
            static_cast<unsigned long>(predicted), static_cast<unsigned long>(elapsed));
    }
    std::printf("Inference %s: %lu of %lu correct, ", label, static_cast<unsigned long>(correct), static_cast<unsigned long>(samples.count));
    print_milli("mean loss ", loss_sum / static_cast<float>(samples.count), ", ");
    std::printf("%lu us per sample (worst %lu us)\r\n", static_cast<unsigned long>(total_us / samples.count), static_cast<unsigned long>(worst_us));
}

#if EDGEIST_ENABLE_TRAINING
auto train(const Engine& engine, const Samples& samples) noexcept -> void
{
    CycleTimer timer;
    for (std::uint32_t epoch = 0; epoch < EDGEIST_BOARD_TRAIN_EPOCHS; ++epoch) {
        float loss_sum = 0.0F;
        timer.start();
        for (std::size_t start = 0; start < samples.count; start += EDGEIST_BOARD_BATCH_SIZE) {
            const auto count = std::min<std::size_t>(EDGEIST_BOARD_BATCH_SIZE, samples.count - start);
            check(engine.begin_micro_batch(), "begin_micro_batch failed");
            for (std::size_t i = start; i < start + count; ++i) {
                const auto expected = samples.load(i);
                std::fill(g_target.begin(), g_target.end(), 0.0F);
                g_target[expected] = 1.0F;
                float loss = 0.0F;
                check(engine.train_sample(ConstSpan<float>(g_input.data(), g_input.size()), ConstSpan<float>(g_target.data(), samples.classes), loss),
                    "train_sample failed");
                loss_sum += loss;
            }
            check(engine.apply_updates(static_cast<std::uint32_t>(count)), "apply_updates failed");
        }
        const auto elapsed = timer.elapsed_us();
        std::printf("Training epoch %lu of %lu: ", static_cast<unsigned long>(epoch + 1U), static_cast<unsigned long>(EDGEIST_BOARD_TRAIN_EPOCHS));
        print_milli("mean loss ", loss_sum / static_cast<float>(samples.count), ", ");
        std::printf("%lu us per sample\r\n", static_cast<unsigned long>(elapsed / samples.count));
    }
}
#endif

auto print_memory_report(const edgeist::MemoryReport& report) noexcept -> void
{
    std::printf("Memory plan: model in flash %lu, trainable image %lu (SRAM copy %lu), persistent SRAM %lu, activations %lu, gradients %lu, "
                "optimizer state %lu, temporaries %lu, peak arena %lu bytes\r\n",
        static_cast<unsigned long>(report.model_flash_bytes), static_cast<unsigned long>(report.trainable_storage_bytes),
        static_cast<unsigned long>(report.trainable_sram_bytes), static_cast<unsigned long>(report.persistent_sram_bytes),
        static_cast<unsigned long>(report.activation_scratch_bytes), static_cast<unsigned long>(report.gradient_bytes),
        static_cast<unsigned long>(report.optimizer_state_bytes), static_cast<unsigned long>(report.temporary_bytes),
        static_cast<unsigned long>(report.total_peak_sram_bytes));
}

[[nodiscard]] auto source_name(edgeist::CheckpointSource source) noexcept -> const char*
{
    switch (source) {
    case edgeist::CheckpointSource::SlotA:
        return "slot A";
    case edgeist::CheckpointSource::SlotB:
        return "slot B";
    case edgeist::CheckpointSource::Factory:
        break;
    }
    return "factory image";
}

#if EDGEIST_BOARD_NODE_COUNT > 1U
void network_poll_hook(void*)
{
    edgeist_network_poll();
}

std::uint32_t network_clock_hook(void*)
{
    return HAL_GetTick();
}

auto wait_for_network(std::uint32_t timeout_ms) noexcept -> bool
{
    const std::uint32_t start = HAL_GetTick();
    while (edgeist_network_ready() == 0) {
        edgeist_network_poll();
        if (HAL_GetTick() - start >= timeout_ms) {
            return false;
        }
    }
    return true;
}
#endif

} // namespace

extern "C" void edgeist_app_run(void)
{
    std::printf("\r\nEdgeist %s on NUCLEO-H563ZI, node %lu of %lu, training %s, core clock %lu Hz\r\n", EDGEIST_BOARD_VERSION,
        static_cast<unsigned long>(EDGEIST_BOARD_NODE_INDEX), static_cast<unsigned long>(EDGEIST_BOARD_NODE_COUNT),
        EDGEIST_ENABLE_TRAINING != 0 ? "enabled" : "compiled out", static_cast<unsigned long>(SystemCoreClock));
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
    static edgeist::platform::stm32h5::Stm32H5FlashDriver flash;
    check(flash.init(reinterpret_cast<std::uintptr_t>(__edgeist_checkpoint_start),
              static_cast<std::size_t>(__edgeist_checkpoint_end - __edgeist_checkpoint_start)),
        "checkpoint flash region");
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
    for (std::size_t node = 0; node < node_count; ++node) {
        const bool explicit_split = EDGEIST_BOARD_SPLIT_COUNT + 1U == node_count;
        const auto first = explicit_split ? split[node] : node * layer_count / node_count;
        const auto last = node + 1U == node_count ? layer_count : (explicit_split ? split[node + 1U] : (node + 1U) * layer_count / node_count);
        partitions[node] = edgeist::PartitionConfig { static_cast<std::uint32_t>(first), static_cast<std::uint32_t>(last) };
    }
    const ConstSpan<edgeist::PartitionConfig> table(partitions.data(), node_count);
    check(validate_partition_table(info, table), "partition table");
    if (node_count != EDGEIST_BOARD_NODE_COUNT || self >= node_count) {
        halt("cluster configuration", edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "node index and peer table do not match"));
    }

    // --- Runtime with a static arena ---------------------------------------------------------
    edgeist::TrainingConfig config;
    const bool training = EDGEIST_ENABLE_TRAINING != 0 && EDGEIST_BOARD_TRAIN_EPOCHS > 0U;
    config.mode = training ? edgeist::RuntimeMode::FullTraining : edgeist::RuntimeMode::InferenceOnly;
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
    CycleTimer timer;

#if EDGEIST_BOARD_NODE_COUNT > 1U
    // --- Cluster: connect to the other boards --------------------------------------------------
    if (!wait_for_network(30000U)) {
        halt("network", edgeist::make_status(edgeist::ErrorCode::Timeout, "no Ethernet link"));
    }
    static LwipTcpTransport transport;
    check(transport.init(ClusterConfig { self, ConstSpan<Peer>(peers.data(), node_count) }, LwipTcpHooks { network_poll_hook, network_clock_hook, nullptr },
              ByteSpan(g_rx_storage.data(), g_rx_storage.size())),
        "transport init failed");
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
            BSP_LED_On(LED_GREEN);
            const auto status = worker.serve(kWaitForever);
            BSP_LED_Off(LED_GREEN);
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

    // --- Inference, training, checkpoint -------------------------------------------------------
    evaluate(engine, samples, config.loss, training ? "before training" : "(no training in this build)");
#if EDGEIST_ENABLE_TRAINING
    if (training) {
        train(engine, samples);
        evaluate(engine, samples, config.loss, "after training");
        timer.start();
#if EDGEIST_BOARD_NODE_COUNT > 1U
        check(coordinator.commit(), "checkpoint commit failed");
        std::printf("Checkpoint: generation %lu committed on all boards in %lu ms\r\n", static_cast<unsigned long>(coordinator.generation()),
            static_cast<unsigned long>(timer.elapsed_us() / 1000U));
#else
        edgeist::CheckpointInfo committed;
        check(checkpoints.commit(ConstByteSpan(g_weights.data(), g_weights.size()), &committed), "checkpoint commit failed");
        std::printf("Checkpoint: generation %lu committed to %s in %lu ms\r\n", static_cast<unsigned long>(committed.sequence),
            source_name(committed.source), static_cast<unsigned long>(timer.elapsed_us() / 1000U));
#endif
    }
#endif
#if EDGEIST_BOARD_NODE_COUNT > 1U
    check(coordinator.end_session(), "ending the session failed");
    std::printf("Cluster: session ended, %lu frames sent\r\n", static_cast<unsigned long>(coordinator.stats().frames_sent));
#endif
    (void)timer;

    std::printf("Arena: peak %lu of %lu bytes\r\n", static_cast<unsigned long>(arena.peak()), static_cast<unsigned long>(g_arena.size()));
    std::printf("Edgeist: done\r\n");
    BSP_LED_On(LED_GREEN);
}
