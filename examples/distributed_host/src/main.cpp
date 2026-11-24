// edgeist-distributed-host: one node of a layer-partitioned model, as its own
// process. Start one process per node with the same peer file, model and
// options; node 0 is the coordinator and owns the data set.
//
//   edgeist-distributed-host --node 1 --peers peers.txt --model m.hex --trainable t.hex &
//   edgeist-distributed-host --node 0 --peers peers.txt --model m.hex --trainable t.hex
//       --train-images train.bin --test-images test.bin --epochs 3 --verify
//
// See examples/distributed_host/README.md.

#include "default_partitions.hpp"
#include "edgeist/distributed/node.hpp"
#include "edgeist/distributed/peer_table.hpp"
#include "edgeist/distributed/posix_tcp.hpp"
#include "edgeist/edgeist.hpp"
#include "mnist_dataset.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using edgeist::ByteSpan;
using edgeist::ConstByteSpan;
using edgeist::ConstSpan;
using edgeist::Span;
using edgeist::desktop::MnistDataset;
using namespace edgeist::distributed;

struct Options {
    std::string model_path;
    std::string trainable_path;
    std::string peers_path;
    std::string train_images;
    std::string test_images;
    std::string checkpoint_dir;
    std::vector<std::uint32_t> split; // first layer of nodes 1..N-1
    int node { -1 };
    bool inference_only { false };
    bool verify { false };
    std::uint32_t epochs { 1 };
    std::uint32_t batch_size { 64 };
    float learning_rate { 0.001F };
    std::uint32_t frozen_prefix { 0 }; // 0: FullTraining; N: FrozenLayerTraining from layer N on
    edgeist::OptimizerKind optimizer { edgeist::OptimizerKind::Sgd };
    edgeist::LossKind loss { edgeist::LossKind::CrossEntropy };
    std::uint32_t connect_timeout_ms { 15000 };
    std::uint32_t idle_timeout_ms { 60000 };
};

void print_usage(const char* executable)
{
    std::cout << "Usage: " << executable << " --node <index> --peers <file> --model <file> --trainable <file> [options]\n"
              << "\n"
              << "Every node:\n"
              << "  --node <index>                   This process's node index; node 0 is the coordinator\n"
              << "  --peers <file>                   Peer table: one '<index> <a.b.c.d>:<port>' line per node\n"
              << "  --model, -m <file>               NMCF fixed image (the same on every node)\n"
              << "  --trainable, -t <file>           Trainable image with the factory weights\n"
              << "  --split <a,b,...>                First layer of node 1, 2, ... (default: layers divided evenly,\n"
              << "                                   boundaries moved to where a model with skip connections can be cut)\n"
              << "  --optimizer sgd|momentum|adam    Optimizer (default sgd)\n"
              << "  --learning-rate <f>              Learning rate (default 0.001)\n"
              << "  --loss cross-entropy|softmax-cross-entropy|mse|sigmoid-bce  Loss (default cross-entropy)\n"
              << "  --inference-only                 Session without training\n"
              << "  --frozen-prefix <n>              Train only the layers from <n> on (FrozenLayerTraining): nodes whose\n"
              << "                                   layers all lie in front of layer <n> run no backward pass (default 0:\n"
              << "                                   every layer with a trainable block)\n"
              << "  --checkpoint-dir <dir>           Keep this node's A/B checkpoints in <dir>/node<index>_flash.bin\n"
              << "  --connect-timeout-ms <n>         Time to wait for the other nodes (default 15000)\n"
              << "The options above must be the same on all nodes; the session handshake checks it.\n"
              << "\n"
              << "Coordinator (node 0):\n"
              << "  --train-images <file>            Packed training set (784 float32 + 1 label byte per record)\n"
              << "  --test-images <file>             Packed test set, evaluated before and after training\n"
              << "  --epochs <n>                     Passes over the training set (default 1)\n"
              << "  --batch-size <n>                 Micro-batch size (default 64)\n"
              << "  --verify                         Repeat the run in this process on one runtime and require identical results\n"
              << "\n"
              << "Worker (node 1..N-1):\n"
              << "  --idle-timeout-ms <n>            Give up when the coordinator is silent for this long (default 60000)\n";
}

[[noreturn]] void fail(const std::string& what, edgeist::Status status)
{
    throw std::runtime_error(what + ": " + std::string(edgeist::to_string(status.code)) + ": " + std::string(status.message));
}

void check(edgeist::Status status, const std::string& what)
{
    if (!status.ok()) {
        fail(what, status);
    }
}

auto load_file(const std::string& path) -> std::vector<std::byte>
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open file: " + path);
    }
    in.seekg(0, std::ios::end);
    const auto size = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<std::byte> data(static_cast<std::size_t>(size));
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size));
    if (!in) {
        throw std::runtime_error("failed to read file: " + path);
    }
    return data;
}

void save_file(const std::string& path, ConstByteSpan data)
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    if (!out) {
        throw std::runtime_error("failed to write file: " + path);
    }
}

auto parse_u32(const std::string& text, std::uint32_t& value) -> bool
{
    try {
        std::size_t used = 0;
        const auto parsed = std::stoul(text, &used);
        if (used != text.size() || parsed > 0xFFFFFFFFUL) {
            return false;
        }
        value = static_cast<std::uint32_t>(parsed);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

auto parse_arguments(int argc, char** argv, Options& options) -> bool
{
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        std::uint32_t number = 0;
        if (arg == "--help" || arg == "-h") {
            return false;
        } else if (arg == "--node" && has_value && parse_u32(argv[i + 1], number) && number < kMaxNodes) {
            options.node = static_cast<int>(number);
            ++i;
        } else if (arg == "--peers" && has_value) {
            options.peers_path = argv[++i];
        } else if ((arg == "--model" || arg == "-m") && has_value) {
            options.model_path = argv[++i];
        } else if ((arg == "--trainable" || arg == "-t") && has_value) {
            options.trainable_path = argv[++i];
        } else if (arg == "--train-images" && has_value) {
            options.train_images = argv[++i];
        } else if (arg == "--test-images" && has_value) {
            options.test_images = argv[++i];
        } else if (arg == "--checkpoint-dir" && has_value) {
            options.checkpoint_dir = argv[++i];
        } else if (arg == "--split" && has_value) {
            std::string list = argv[++i];
            std::size_t at = 0;
            while (at <= list.size()) {
                const auto comma = std::min(list.find(',', at), list.size());
                if (!parse_u32(list.substr(at, comma - at), number)) {
                    std::cerr << "--split needs a comma-separated list of layer indices\n";
                    return false;
                }
                options.split.push_back(number);
                at = comma + 1U;
            }
        } else if (arg == "--epochs" && has_value && parse_u32(argv[i + 1], options.epochs)) {
            ++i;
        } else if (arg == "--batch-size" && has_value && parse_u32(argv[i + 1], options.batch_size) && options.batch_size > 0U) {
            ++i;
        } else if (arg == "--connect-timeout-ms" && has_value && parse_u32(argv[i + 1], options.connect_timeout_ms)) {
            ++i;
        } else if (arg == "--idle-timeout-ms" && has_value && parse_u32(argv[i + 1], options.idle_timeout_ms)) {
            ++i;
        } else if (arg == "--learning-rate" && has_value) {
            options.learning_rate = std::strtof(argv[++i], nullptr);
        } else if (arg == "--optimizer" && has_value) {
            const std::string value = argv[++i];
            if (value == "sgd") {
                options.optimizer = edgeist::OptimizerKind::Sgd;
            } else if (value == "momentum") {
                options.optimizer = edgeist::OptimizerKind::Momentum;
            } else if (value == "adam") {
                options.optimizer = edgeist::OptimizerKind::Adam;
            } else {
                std::cerr << "unknown optimizer: " << value << "\n";
                return false;
            }
        } else if (arg == "--loss" && has_value) {
            if (!edgeist::parse_loss_kind(argv[++i], options.loss).ok()) {
                std::cerr << "unknown loss: " << argv[i] << "\n";
                return false;
            }
        } else if (arg == "--inference-only") {
            options.inference_only = true;
        } else if (arg == "--frozen-prefix" && has_value && parse_u32(argv[i + 1], options.frozen_prefix)) {
            ++i;
        } else if (arg == "--verify") {
            options.verify = true;
        } else {
            std::cerr << "unknown or incomplete argument: " << arg << "\n";
            return false;
        }
    }
    return options.node >= 0 && !options.peers_path.empty() && !options.model_path.empty() && !options.trainable_path.empty();
}

auto load_dataset(const std::string& path, std::size_t classes) -> MnistDataset
{
    MnistDataset dataset;
    std::string error;
    if (!dataset.load(path, error).ok()) {
        throw std::runtime_error(error);
    }
    for (std::size_t i = 0; i < dataset.size(); ++i) {
        if (dataset.label(i) >= classes) {
            throw std::runtime_error("record " + std::to_string(i) + " of " + path + " has a label the model has no output for");
        }
    }
    return dataset;
}

// What a run produces; the same structure is filled by the cluster and by the single-process reference.
struct RunResult {
    std::vector<float> outputs_before; // model outputs for the test set, before training
    std::vector<float> losses; // loss of every training sample, in order
    std::vector<float> outputs_after;
};

// Inference and training steps, either across the cluster or on one runtime.
struct Engine {
    Coordinator* coordinator { nullptr };
    edgeist::ModelRuntime* runtime { nullptr };

    void inference(ConstSpan<float> input, Span<float> output) const
    {
        check(coordinator != nullptr ? coordinator->inference(input, output) : runtime->inference(input, output), "inference failed");
    }
#if EDGEIST_ENABLE_TRAINING
    void begin_micro_batch() const
    {
        check(coordinator != nullptr ? coordinator->begin_micro_batch() : runtime->begin_micro_batch(), "begin_micro_batch failed");
    }
    void train_sample(ConstSpan<float> input, ConstSpan<float> target, float& loss) const
    {
        check(coordinator != nullptr ? coordinator->train_sample(input, target, &loss) : runtime->train_sample(input, target, &loss),
            "train_sample failed");
    }
    void apply_updates(std::uint32_t samples) const
    {
        check(coordinator != nullptr ? coordinator->apply_updates(samples) : runtime->apply_updates(samples), "apply_updates failed");
    }
#endif
};

void evaluate(const Engine& engine, const MnistDataset& dataset, edgeist::LossKind loss_kind, std::size_t classes, const char* label,
    std::vector<float>& outputs, bool print)
{
    std::vector<float> output(classes, 0.0F);
    std::vector<float> target(classes, 0.0F);
    std::size_t correct = 0;
    std::vector<std::size_t> class_total(classes, 0U);
    std::vector<std::size_t> class_correct(classes, 0U);
    double total_loss = 0.0;
    for (std::size_t i = 0; i < dataset.size(); ++i) {
        engine.inference(dataset.image(i), Span<float>(output.data(), output.size()));
        outputs.insert(outputs.end(), output.begin(), output.end());
        const bool right = static_cast<std::size_t>(std::max_element(output.begin(), output.end()) - output.begin()) == dataset.label(i);
        correct += right ? 1U : 0U;
        class_total[dataset.label(i)] += 1U;
        class_correct[dataset.label(i)] += right ? 1U : 0U;
        target[dataset.label(i)] = 1.0F;
        float loss = 0.0F;
        check(edgeist::losses::value(loss_kind, ConstSpan<float>(output.data(), output.size()), ConstSpan<float>(target.data(), target.size()), loss),
            "loss evaluation failed");
        target[dataset.label(i)] = 0.0F;
        total_loss += static_cast<double>(loss);
    }
    if (print && dataset.size() > 0U) {
        std::cout << "Accuracy " << label << ": " << 100.0 * static_cast<double>(correct) / static_cast<double>(dataset.size()) << "%, loss "
                  << total_loss / static_cast<double>(dataset.size()) << "\n";
        // Per class: right / samples of that class (classes without samples are left out).
        std::cout << "Per class " << label << ":";
        for (std::size_t c = 0; c < classes; ++c) {
            if (class_total[c] > 0U) {
                std::cout << " " << c << "=" << class_correct[c] << "/" << class_total[c];
            }
        }
        std::cout << "\n";
    }
}

auto run_workload(const Engine& engine, const Options& options, const edgeist::TrainingConfig& config, const MnistDataset& train_set,
    const MnistDataset& test_set, std::size_t classes, bool print) -> RunResult
{
    RunResult result;
    const bool will_train = config.mode != edgeist::RuntimeMode::InferenceOnly && train_set.size() > 0U;
    evaluate(engine, test_set, config.loss, classes, will_train ? "before training" : "(no training)", result.outputs_before, print);
#if EDGEIST_ENABLE_TRAINING
    if (will_train) {
        std::vector<float> target(classes, 0.0F);
        for (std::uint32_t epoch = 0; epoch < options.epochs; ++epoch) {
            double epoch_loss = 0.0;
            for (std::size_t start = 0; start < train_set.size(); start += options.batch_size) {
                const auto count = std::min<std::size_t>(options.batch_size, train_set.size() - start);
                engine.begin_micro_batch();
                for (std::size_t i = start; i < start + count; ++i) {
                    target[train_set.label(i)] = 1.0F;
                    float loss = 0.0F;
                    engine.train_sample(train_set.image(i), ConstSpan<float>(target.data(), target.size()), loss);
                    target[train_set.label(i)] = 0.0F;
                    result.losses.push_back(loss);
                    epoch_loss += static_cast<double>(loss);
                }
                engine.apply_updates(static_cast<std::uint32_t>(count));
            }
            if (print) {
                std::cout << "Epoch " << epoch + 1U << "/" << options.epochs << ": mean training loss "
                          << epoch_loss / static_cast<double>(train_set.size()) << "\n";
            }
        }
        evaluate(engine, test_set, config.loss, classes, "after training", result.outputs_after, print);
    }
#else
    (void)options;
#endif
    return result;
}

auto bit_identical(const std::vector<float>& a, const std::vector<float>& b) -> bool
{
    return a.size() == b.size() && (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

int run(const Options& options)
{
    const auto model = load_file(options.model_path);
    const auto factory = load_file(options.trainable_path);
    const ConstByteSpan model_span(model.data(), model.size());
    const ConstByteSpan factory_span(factory.data(), factory.size());
    edgeist::ModelInfo info;
    check(edgeist::validate_model(model_span, factory_span, &info), "model validation failed");

    // Peer table and partition table: the same on every node.
    const auto peers_text = load_file(options.peers_path);
    std::array<Peer, kMaxNodes> peers {};
    std::size_t node_count = 0;
    check(parse_peer_table(ConstSpan<char>(reinterpret_cast<const char*>(peers_text.data()), peers_text.size()), Span<Peer>(peers), node_count),
        "peer table " + options.peers_path);
    const auto self = static_cast<NodeIndex>(options.node);
    const ClusterConfig cluster { self, ConstSpan<Peer>(peers.data(), node_count) };
    check(validate_cluster(cluster), "peer table " + options.peers_path);

    std::vector<edgeist::PartitionConfig> partitions(node_count);
    if (!options.split.empty() && options.split.size() + 1U != node_count) {
        throw std::runtime_error("--split needs one layer index for every node except node 0");
    }
    const auto layer_count = info.layers.size();
    if (options.split.empty()) {
        // Layers divided evenly; in a model with skip connections the boundaries move to valid cuts.
        check(edgeist::examples::default_partitions(info, Span<edgeist::PartitionConfig>(partitions.data(), partitions.size())), "default split");
    } else {
        // An explicit split is taken as given; the runtime says why if it cannot be used.
        for (std::size_t node = 0; node < node_count; ++node) {
            const auto first = node == 0U ? 0U : options.split[node - 1U];
            const auto last = node + 1U == node_count ? layer_count : options.split[node];
            partitions[node] = edgeist::PartitionConfig { static_cast<std::uint32_t>(first), static_cast<std::uint32_t>(last) };
        }
    }
    const ConstSpan<edgeist::PartitionConfig> table(partitions.data(), partitions.size());
    check(validate_partition_table(info, table), "partition table (every node needs at least one layer)");

    edgeist::TrainingConfig config;
    config.mode = (EDGEIST_ENABLE_TRAINING == 0 || options.inference_only) ? edgeist::RuntimeMode::InferenceOnly
        : options.frozen_prefix > 0U                                   ? edgeist::RuntimeMode::FrozenLayerTraining
                                                                       : edgeist::RuntimeMode::FullTraining;
    config.frozen_prefix_layers = options.frozen_prefix;
    config.optimizer = options.optimizer;
    config.loss = options.loss;
    config.learning_rate = options.learning_rate;
    const bool training = config.mode != edgeist::RuntimeMode::InferenceOnly;

    // Working copy of the weights, and optionally A/B checkpoints on a simulated flash kept in a file.
    std::vector<std::byte> working = factory;
    const ByteSpan working_span(working.data(), working.size());
    constexpr std::size_t sector_bytes = 8192;
    const auto slot_sectors = (working.size() + 2U * edgeist::kCheckpointHeaderBytes + sector_bytes - 1U) / sector_bytes;
    edgeist::SimulatedFlashDriver flash(2U * slot_sectors * sector_bytes, sector_bytes, 16U);
    edgeist::CheckpointManager checkpoints(flash, factory_span, edgeist::model_fingerprint(model_span));
    const bool use_checkpoints = !options.checkpoint_dir.empty();
    std::string flash_file;
    if (use_checkpoints) {
        std::filesystem::create_directories(options.checkpoint_dir);
        flash_file = (std::filesystem::path(options.checkpoint_dir) / ("node" + std::to_string(options.node) + "_flash.bin")).string();
        if (std::filesystem::exists(flash_file)) {
            const auto stored = load_file(flash_file);
            if (!flash.load_image(ConstByteSpan(stored.data(), stored.size())).ok()) {
                throw std::runtime_error("checkpoint file " + flash_file + " does not belong to this model; remove it to start over");
            }
        }
        check(checkpoints.init(), "checkpoint init failed");
        edgeist::CheckpointInfo loaded;
        check(checkpoints.load_latest(working_span, &loaded), "checkpoint load failed");
        std::cout << "[node " << options.node << "] weights loaded from checkpoint generation " << loaded.sequence << "\n";
    }
    const auto save_flash = [&] {
        if (use_checkpoints) {
            save_file(flash_file, std::as_const(flash).image());
        }
    };

    edgeist::MemoryReport report;
    check(edgeist::MemoryPlanner::estimate(info, config, partitions[self], report), "memory planning failed");
    std::size_t node_bytes = 0;
    check(Node::arena_bytes(info, table, self, node_bytes), "node buffer planning failed");
    std::vector<std::byte> scratch(2U * report.total_peak_sram_bytes + node_bytes + 64U * 1024U);
    edgeist::ScratchArena arena { ByteSpan(scratch.data(), scratch.size()) };
    edgeist::SramStorage storage { working_span };
    edgeist::ModelRuntime runtime;
    check(runtime.init(edgeist::ModelView { model_span, ConstByteSpan(working.data(), working.size()) }, storage, arena, config, partitions[self]),
        "runtime init failed");

    std::cout << "[node " << options.node << "] " << (self == 0U ? "coordinator" : "worker") << " of " << node_count << " nodes, layers ["
              << partitions[self].first_layer << ", " << partitions[self].last_layer << ") of " << layer_count << ", "
              << (training ? "training" : "inference-only") << " session, planned peak SRAM " << report.total_peak_sram_bytes
              << " bytes, node buffers " << node_bytes << " bytes\n";

    PosixTcpTransport transport;
    check(transport.init(cluster), "transport init failed");
    check(transport.connect(options.connect_timeout_ms), "connecting to the other nodes failed");

    NodeConfig node_config;
    node_config.partitions = table;
    auto* checkpoint_manager = use_checkpoints ? &checkpoints : nullptr;

    if (self != 0U) {
        Worker worker;
        check(worker.init(transport, runtime, working_span, node_config, arena, checkpoint_manager), "worker init failed");
        const auto status = worker.serve(options.idle_timeout_ms);
        save_flash();
        const auto& stats = worker.stats();
        std::cout << "[node " << options.node << "] served " << stats.frames_received << " frames, sent " << stats.frames_sent << ", reported "
                  << stats.errors_reported << " errors\n";
        if (stats.errors_reported > 0U) {
            std::cout << "[node " << options.node << "] last refused request: " << edgeist::to_string(stats.last_request_error.code) << ": "
                      << stats.last_request_error.message << "\n";
        }
        check(status, "worker stopped");
        return 0;
    }

    // --- Coordinator ---------------------------------------------------------------
    std::size_t classes = 0;
    std::size_t input_elements = 0;
    check(info.output.elements(classes), "model output shape invalid");
    check(info.input.elements(input_elements), "model input shape invalid");
    if (input_elements != edgeist::desktop::kMnistPixels) {
        throw std::runtime_error("the dataset has 784 values per record, but the model input has " + std::to_string(input_elements));
    }
    MnistDataset train_set;
    MnistDataset test_set;
    if (!options.train_images.empty()) {
        if (!training) {
            throw std::runtime_error("--train-images given, but this is an inference-only session (or a build without training support)");
        }
        train_set = load_dataset(options.train_images, classes);
    }
    if (!options.test_images.empty()) {
        test_set = load_dataset(options.test_images, classes);
    }

    Coordinator coordinator;
    check(coordinator.init(transport, runtime, working_span, node_config, arena, checkpoint_manager), "coordinator init failed");
    // Errors raised by another node name that node; its own output says why.
    const auto check_cluster = [&](edgeist::Status status, const std::string& what) {
        const auto origin = coordinator.stats().last_error_origin;
        check(status, origin == kNoNode ? what : what + " (reported by node " + std::to_string(origin) + ")");
    };
    check_cluster(coordinator.start_session(), "session handshake failed");
    std::cout << "Session started with " << node_count - 1U << " worker(s), checkpoint generation " << coordinator.generation() << "\n";
    const std::vector<std::byte> initial = working; // what this run started from, for --verify

    const auto started = std::chrono::steady_clock::now();
    const auto distributed = run_workload(Engine { &coordinator, nullptr }, options, config, train_set, test_set, classes, true);
    const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    std::cout << "Distributed run: " << distributed.losses.size() << " training samples, " << coordinator.stats().frames_sent << " frames sent, "
              << seconds << " s\n";

    if (training && !distributed.losses.empty()) {
        if (use_checkpoints) {
            check_cluster(coordinator.commit(), "checkpoint commit failed");
            std::cout << "Committed checkpoint generation " << coordinator.generation() << " on all nodes\n";
        } else {
            check_cluster(coordinator.sync_weights(), "weight synchronisation failed");
        }
    }
    check_cluster(coordinator.end_session(), "ending the session failed");
    save_flash();

    int exit_code = 0;
    if (options.verify) {
        // The same work on one runtime in this process, starting from the same weights.
        std::vector<std::byte> reference = initial;
        std::vector<std::byte> reference_scratch(scratch.size());
        edgeist::ScratchArena reference_arena { ByteSpan(reference_scratch.data(), reference_scratch.size()) };
        edgeist::SramStorage reference_storage { ByteSpan(reference.data(), reference.size()) };
        edgeist::ModelRuntime single;
        check(single.init(edgeist::ModelView { model_span, ConstByteSpan(reference.data(), reference.size()) }, reference_storage, reference_arena, config),
            "reference runtime init failed");
        const auto expected = run_workload(Engine { nullptr, &single }, options, config, train_set, test_set, classes, false);
        const bool outputs_equal = bit_identical(distributed.outputs_before, expected.outputs_before)
            && bit_identical(distributed.outputs_after, expected.outputs_after);
        const bool losses_equal = bit_identical(distributed.losses, expected.losses);
        const bool weights_equal = working == reference;
        std::cout << "Single-process check: inference outputs " << (outputs_equal ? "identical" : "DIFFERENT") << " ("
                  << distributed.outputs_before.size() + distributed.outputs_after.size() << " values), training losses "
                  << (losses_equal ? "identical" : "DIFFERENT") << " (" << distributed.losses.size() << " samples), parameters "
                  << (weights_equal ? "identical" : "DIFFERENT") << " (" << working.size() << " bytes)\n";
        exit_code = outputs_equal && losses_equal && weights_equal ? 0 : 4;
        if (!outputs_equal || !losses_equal) {
            // How far apart: a few last bits (another rounding somewhere) or wrong values (corrupted data).
            const auto describe = [](const char* what, const std::vector<float>& got, const std::vector<float>& want) {
                std::size_t differing = 0;
                std::size_t first = got.size();
                double largest = 0.0;
                for (std::size_t i = 0; i < std::min(got.size(), want.size()); ++i) {
                    if (std::memcmp(&got[i], &want[i], sizeof(float)) != 0) {
                        ++differing;
                        first = std::min(first, i);
                        largest = std::max(largest, std::fabs(static_cast<double>(got[i]) - static_cast<double>(want[i])));
                    }
                }
                std::cout << "  " << what << ": " << differing << " of " << got.size() << " values differ";
                if (differing > 0U) {
                    std::cout << ", the first at " << first << " (" << got[first] << " instead of " << want[first] << "), largest difference "
                              << largest;
                }
                std::cout << "\n";
            };
            describe("outputs before training", distributed.outputs_before, expected.outputs_before);
            describe("training losses", distributed.losses, expected.losses);
            describe("outputs after training", distributed.outputs_after, expected.outputs_after);
        }
    }
    return exit_code;
}

} // namespace

int main(int argc, char** argv)
{
    try {
        Options options;
        if (!parse_arguments(argc, argv, options)) {
            print_usage(argv[0]);
            return 2;
        }
        return run(options);
    } catch (const std::exception& ex) {
        std::cerr << "[node] " << ex.what() << "\n";
        return 1;
    }
}
