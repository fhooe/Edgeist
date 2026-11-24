// edgeist-train-compare: the device side of examples/train_compare on the host.
//
// Reads the files of a case (written by export_case.py), runs the device program
// (device/src/runner.cpp, the code the firmware runs) and writes its text log:
//
//   edgeist-train-compare --case build/train_compare/mobilenet --log build/train_compare/mobilenet/device.log
//
// compare.py then compares that log with the result of the PC training. See README.md.
//
// --nodes N runs the same case on an in-process cluster of N nodes (Coordinator on node 0,
// CaseWorker on threads, connected by the loopback transport): what the boards of a
// distributed run compute, on the host. Every node holds the partition image of its own
// layers only (doc/file_format.md, section 3.3), as on the boards: the images split_case.py
// wrote (--node-images), or the images this program cuts out of the complete ones. --cuts
// lists where a model may be split.

#include "train_compare/runner.hpp"

#include "default_partitions.hpp"
#include "edgeist/distributed/host_loopback.hpp"
#include "edgeist/runtime/checkpoint.hpp"
#include "edgeist/runtime/model_format.hpp"
#include "edgeist/runtime/partition_image.hpp"

#include <chrono>
#include <memory>
#include <thread>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#ifndef EDGEIST_TRAIN_COMPARE_VERSION
#define EDGEIST_TRAIN_COMPARE_VERSION "unknown"
#endif

namespace {

using edgeist::ByteSpan;
using edgeist::ConstByteSpan;
using edgeist::Span;
using edgeist::Status;
namespace tc = edgeist::train_compare;

struct Options {
    std::string model;
    std::string trainable;
    std::string dataset;
    std::string recipe;
    std::string log;
    std::string save_trainable;
    std::size_t arena_bytes { 0 }; // 0: what the case needs
    bool plan_only { false };
    bool log_outputs { true };
    bool log_parameters { true };
    bool timing { false };
    std::size_t nodes { 0 }; // > 1: in-process cluster
    std::vector<std::uint32_t> split; // first layer of node 1, 2, ...; empty: default_partitions()
    std::string node_images; // directory with node<k>/model.hex and node<k>/model_trainable.hex (split_case.py)
    std::string write_node_images; // where to write the partition images of the nodes
    bool cuts { false };
    bool plan_ranges { false };
};

void print_usage(const char* executable)
{
    std::cout << "Usage: " << executable << " --case <dir> [options]\n"
              << "       " << executable << " --model <file> --trainable <file> --dataset <file> --recipe <file> [options]\n"
              << "\n"
              << "Runs the device program of examples/train_compare on the host: evaluates the model, trains it as the\n"
              << "recipe says, evaluates again and writes the text log that compare.py reads.\n"
              << "\n"
              << "  --case <dir>             Directory written by export_case.py: model.hex, model_trainable.hex,\n"
              << "                           dataset.bin, recipe.bin\n"
              << "  --model, --trainable, --dataset, --recipe <file>\n"
              << "                           The four files one by one (each overrides the file of --case)\n"
              << "  --log <file>             Write the log to <file> and a summary to standard output\n"
              << "                           (default: the log goes to standard output)\n"
              << "  --plan-only              Print the configuration and the memory plan, execute nothing\n"
              << "  --arena-bytes <n>        Size of the arena (default: what the case needs); use the value of the\n"
              << "                           firmware, EDGEIST_BOARD_ARENA_BYTES, to check that the case fits\n"
              << "  --no-outputs             Leave the model outputs of the evaluation samples out of the log\n"
              << "  --no-parameters          Leave the trained parameters out of the log (their checksum stays)\n"
              << "  --timing                 Add \"time\" lines, as the firmware does: time spent in the runtime calls.\n"
              << "                           The log then differs from run to run\n"
              << "  --save-trainable <file>  Write the trainable image after training\n"
              << "  --nodes <n>              Run on an in-process cluster of n nodes (coordinator and n-1 workers on\n"
              << "                           threads, loopback transport) and report the arena peak of every node\n"
              << "  --split <a,b,...>        With --nodes: first layer of node 1, 2, ... (default: layers divided evenly\n"
              << "                           on valid cuts)\n"
              << "                           Every node holds the partition image of its own layers only; this program\n"
              << "                           cuts them out of the complete images unless --node-images names them\n"
              << "  --node-images <dir>      The partition images of the nodes as split_case.py writes them:\n"
              << "                           <dir>/node<k>/model.hex and model_trainable.hex; the partition table is\n"
              << "                           the one of the images (implies --nodes)\n"
              << "  --write-node-images <dir>  With --nodes: write the partition image of every node there, in the\n"
              << "                           layout of --node-images\n"
              << "  --cuts                   List the layers and where the model may be split between two nodes\n"
              << "  --plan-ranges            For every layer range a node could own (from one valid cut to another):\n"
              << "                           the arena it needs and its trainable image (split_case.py --planner)\n"
              << "  --version, -V            Show the version\n"
              << "  --help, -h               Show this help\n";
}

auto load_file(const std::string& path, std::vector<std::byte>& data) -> bool
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "cannot open " << path << "\n";
        return false;
    }
    in.seekg(0, std::ios::end);
    const auto size = in.tellg();
    in.seekg(0, std::ios::beg);
    if (size < 0) {
        std::cerr << "cannot read " << path << "\n";
        return false;
    }
    data.resize(static_cast<std::size_t>(size));
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size));
    if (!in) {
        std::cerr << "cannot read " << path << "\n";
        return false;
    }
    return true;
}

auto parse_size(const std::string& text, std::size_t& out) -> bool
{
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos) {
        return false;
    }
    char* end = nullptr;
    const auto value = std::strtoull(text.c_str(), &end, 10);
    if (end == nullptr || *end != '\0' || value > std::numeric_limits<std::size_t>::max()) {
        return false;
    }
    out = static_cast<std::size_t>(value);
    return true;
}

// Returns 0 to continue, otherwise the exit code + 1.
auto parse_arguments(int argc, char** argv, Options& options) -> int
{
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return 1;
        }
        if (arg == "--version" || arg == "-V") {
            std::cout << "edgeist-train-compare version " << EDGEIST_TRAIN_COMPARE_VERSION << ", training "
                      << (EDGEIST_ENABLE_TRAINING != 0 ? "enabled" : "compiled out") << "\n";
            return 1;
        }
        if (arg == "--case" && has_value) {
            const std::string directory = argv[++i];
            const auto fill = [&](std::string& path, const char* name) {
                if (path.empty()) {
                    path = directory + "/" + name;
                }
            };
            fill(options.model, "model.hex");
            fill(options.trainable, "model_trainable.hex");
            fill(options.dataset, "dataset.bin");
            fill(options.recipe, "recipe.bin");
        } else if (arg == "--model" && has_value) {
            options.model = argv[++i];
        } else if (arg == "--trainable" && has_value) {
            options.trainable = argv[++i];
        } else if (arg == "--dataset" && has_value) {
            options.dataset = argv[++i];
        } else if (arg == "--recipe" && has_value) {
            options.recipe = argv[++i];
        } else if (arg == "--log" && has_value) {
            options.log = argv[++i];
        } else if (arg == "--save-trainable" && has_value) {
            options.save_trainable = argv[++i];
        } else if (arg == "--arena-bytes" && has_value && parse_size(argv[i + 1], options.arena_bytes) && options.arena_bytes > 0U) {
            ++i;
        } else if (arg == "--plan-only") {
            options.plan_only = true;
        } else if (arg == "--no-outputs") {
            options.log_outputs = false;
        } else if (arg == "--no-parameters") {
            options.log_parameters = false;
        } else if (arg == "--timing") {
            options.timing = true;
        } else if (arg == "--nodes" && has_value && parse_size(argv[i + 1], options.nodes) && options.nodes >= 1U && options.nodes <= 16U) {
            ++i;
        } else if (arg == "--split" && has_value) {
            const std::string text = argv[++i];
            std::size_t start = 0;
            while (start <= text.size()) {
                const auto comma = text.find(',', start);
                const std::string item = text.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
                std::size_t value = 0;
                if (!parse_size(item, value)) {
                    std::cerr << "--split expects layer indices separated by commas\n";
                    return 3;
                }
                options.split.push_back(static_cast<std::uint32_t>(value));
                if (comma == std::string::npos) {
                    break;
                }
                start = comma + 1U;
            }
        } else if (arg == "--node-images" && has_value) {
            options.node_images = argv[++i];
        } else if (arg == "--write-node-images" && has_value) {
            options.write_node_images = argv[++i];
        } else if (arg == "--cuts") {
            options.cuts = true;
        } else if (arg == "--plan-ranges") {
            options.plan_ranges = true;
        } else {
            std::cerr << "unknown or incomplete argument: " << arg << "\n";
            print_usage(argv[0]);
            return 3;
        }
    }
    if (options.model.empty() || options.trainable.empty() || options.dataset.empty() || options.recipe.empty()) {
        std::cerr << "--case, or all of --model, --trainable, --dataset and --recipe, is required\n";
        print_usage(argv[0]);
        return 3;
    }
    return 0;
}

class StreamSink final : public tc::LineSink {
public:
    explicit StreamSink(std::ostream& out)
        : out_(out)
    {
    }

    auto write_line(const char* text, std::size_t length) noexcept -> void override
    {
        out_.write(text, static_cast<std::streamsize>(length));
        out_.put('\n');
    }

private:
    std::ostream& out_;
};

auto steady_micros(void* /*context*/) noexcept -> std::uint64_t
{
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::microseconds>(now).count());
}

auto print_status(const char* what, edgeist::Status status) -> void
{
    std::cerr << what << ": " << edgeist::to_string(status.code) << ": " << status.message << "\n";
}

// Every layer, and whether a second node may start there (a cut not inside a skip connection).
auto print_cuts(const edgeist::ModelInfo& info) -> void
{
    const auto count = static_cast<std::uint32_t>(info.layers.size());
    std::cout << "layer kind valid_cut_before\n";
    for (std::uint32_t layer = 0; layer < count; ++layer) {
        bool valid = false;
        if (layer > 0U) {
            const edgeist::PartitionConfig table[] { { 0U, layer }, { layer, count } };
            valid = edgeist::distributed::validate_partition_table(info, edgeist::ConstSpan<edgeist::PartitionConfig>(table, 2U)).ok();
        }
        const auto name = edgeist::layer_name(info.layers[layer].id);
        std::cout << layer << " " << std::string(name.data(), name.size()) << " " << (valid ? "yes" : "no") << "\n";
    }
}

// For every range [first, last) between two boundaries (0, a valid cut, the layer count): what a
// node that owns it needs, as node 0 when the range begins with layer 0, otherwise as a worker
// between the nodes of the layers in front and behind it.
auto print_range_plans(const tc::CaseFiles& files, const edgeist::ModelInfo& info) -> int
{
    const auto count = static_cast<std::uint32_t>(info.layers.size());
    std::vector<std::uint32_t> bounds { 0U };
    for (std::uint32_t layer = 1; layer < count; ++layer) {
        if (edgeist::is_valid_partition_cut(info, layer)) {
            bounds.push_back(layer);
        }
    }
    bounds.push_back(count);
    std::cout << "range_plans layers=" << count << " ranges=" << bounds.size() * (bounds.size() - 1U) / 2U << "\n";
    for (std::size_t i = 0; i + 1U < bounds.size(); ++i) {
        for (std::size_t j = i + 1U; j < bounds.size(); ++j) {
            std::vector<edgeist::PartitionConfig> table;
            if (bounds[i] > 0U) {
                table.push_back(edgeist::PartitionConfig { 0U, bounds[i] });
            }
            const std::size_t node = table.size();
            table.push_back(edgeist::PartitionConfig { bounds[i], bounds[j] });
            if (bounds[j] < count) {
                table.push_back(edgeist::PartitionConfig { bounds[j], count });
            }
            tc::Requirements needs;
            const auto status = tc::node_requirements(files, edgeist::ConstSpan<edgeist::PartitionConfig>(table.data(), table.size()), node, needs);
            if (!status.ok()) {
                print_status("a range cannot be planned", status);
                return 1;
            }
            std::cout << "range first=" << bounds[i] << " last=" << bounds[j] << " arena=" << needs.arena_bytes << " weights=" << needs.weights_bytes
                      << " peak=" << needs.memory.total_peak_sram_bytes << "\n";
        }
    }
    return 0;
}

// The partition table of an in-process cluster: --split, or the layers divided evenly.
auto make_partitions(const edgeist::ModelInfo& info, const Options& options, std::vector<edgeist::PartitionConfig>& partitions) -> edgeist::Status
{
    partitions.assign(options.nodes, edgeist::PartitionConfig {});
    const auto count = static_cast<std::uint32_t>(info.layers.size());
    if (options.split.empty()) {
        EDGEIST_RETURN_IF_ERROR(edgeist::examples::default_partitions(info, edgeist::Span<edgeist::PartitionConfig>(partitions.data(), partitions.size())));
    } else {
        if (options.split.size() + 1U != options.nodes) {
            return edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "--split needs one layer index for every node but node 0");
        }
        std::uint32_t first = 0;
        for (std::size_t node = 0; node < options.nodes; ++node) {
            const std::uint32_t last = node + 1U < options.nodes ? options.split[node] : count;
            partitions[node] = edgeist::PartitionConfig { first, last };
            first = last;
        }
    }
    return edgeist::distributed::validate_partition_table(info, edgeist::ConstSpan<edgeist::PartitionConfig>(partitions.data(), partitions.size()));
}

// The partition images of the nodes of an in-process cluster, one pair per node.
struct NodeImages {
    std::vector<edgeist::PartitionImages> images;
};

// Loads <dir>/node0, <dir>/node1, ... (as many as there are) and derives the partition table
// from their partition descriptors.
auto load_node_images(const std::string& directory, NodeImages& nodes, std::vector<edgeist::PartitionConfig>& partitions) -> edgeist::Status
{
    nodes.images.clear();
    partitions.clear();
    for (std::size_t node = 0; node < 16U; ++node) {
        const auto folder = directory + "/node" + std::to_string(node);
        if (!std::filesystem::exists(folder + "/model.hex")) {
            break;
        }
        edgeist::PartitionImages images;
        if (!load_file(folder + "/model.hex", images.model) || !load_file(folder + "/model_trainable.hex", images.trainable)) {
            return edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "a partition image of --node-images cannot be read");
        }
        edgeist::ModelInfo info;
        EDGEIST_RETURN_IF_ERROR(edgeist::validate_model(ConstByteSpan(images.model.data(), images.model.size()),
            ConstByteSpan(images.trainable.data(), images.trainable.size()), &info));
        if (!info.partition_image.partial) {
            return edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "--node-images holds a complete image instead of a partition image");
        }
        partitions.push_back(edgeist::PartitionConfig { info.partition_image.first_layer, info.partition_image.last_layer });
        nodes.images.push_back(std::move(images));
    }
    if (nodes.images.empty()) {
        return edgeist::make_status(edgeist::ErrorCode::InvalidArgument, "--node-images: the directory holds no node0/model.hex");
    }
    return Status::success();
}

// The partition images of every node, cut out of the complete images (write_partition_image).
auto cut_node_images(const tc::CaseFiles& files, const std::vector<edgeist::PartitionConfig>& partitions, NodeImages& nodes) -> edgeist::Status
{
    nodes.images.assign(partitions.size(), edgeist::PartitionImages {});
    for (std::size_t node = 0; node < partitions.size(); ++node) {
        EDGEIST_RETURN_IF_ERROR(edgeist::write_partition_image(files.model, files.trainable, partitions[node], nodes.images[node]));
    }
    return Status::success();
}

auto write_file(const std::string& path, const std::vector<std::byte>& data) -> bool
{
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    return static_cast<bool>(out);
}

auto write_node_images(const std::string& directory, const NodeImages& nodes) -> bool
{
    for (std::size_t node = 0; node < nodes.images.size(); ++node) {
        const auto folder = directory + "/node" + std::to_string(node);
        std::error_code error;
        std::filesystem::create_directories(folder, error);
        if (error || !write_file(folder + "/model.hex", nodes.images[node].model) || !write_file(folder + "/model_trainable.hex", nodes.images[node].trainable)) {
            std::cerr << "cannot write " << folder << "\n";
            return false;
        }
    }
    return true;
}

// One worker of an in-process cluster: its own memory, its runtime and its thread.
struct HostWorker {
    std::vector<std::byte> arena;
    std::vector<std::byte> weights;
    std::vector<char> line;
    std::unique_ptr<edgeist::distributed::LoopbackTransport> transport;
    tc::CaseWorker worker;
    edgeist::Status result {};
    std::thread thread;
};

} // namespace

int main(int argc, char** argv)
{
    Options options;
    if (const int parsed = parse_arguments(argc, argv, options); parsed != 0) {
        return parsed - 1;
    }
    std::vector<std::byte> model;
    std::vector<std::byte> trainable;
    std::vector<std::byte> dataset;
    std::vector<std::byte> recipe;
    if (!load_file(options.model, model) || !load_file(options.trainable, trainable) || !load_file(options.dataset, dataset)
        || !load_file(options.recipe, recipe)) {
        return 1;
    }
    const tc::CaseFiles files { ConstByteSpan(model.data(), model.size()), ConstByteSpan(trainable.data(), trainable.size()),
        ConstByteSpan(dataset.data(), dataset.size()), ConstByteSpan(recipe.data(), recipe.size()) };

    edgeist::ModelInfo info;
    std::vector<edgeist::PartitionConfig> partitions;
    NodeImages node_images;
    if (!options.node_images.empty()) {
        // The partition table is the one of the images.
        if (const auto loaded = load_node_images(options.node_images, node_images, partitions); !loaded.ok()) {
            print_status("the node images cannot be used", loaded);
            return 1;
        }
        if (options.nodes > 1U && options.nodes != partitions.size()) {
            std::cerr << "--nodes " << options.nodes << " but --node-images holds the images of " << partitions.size() << " nodes\n";
            return 1;
        }
        options.nodes = partitions.size();
    }
    if (options.cuts || options.nodes > 1U) {
        if (const auto valid = edgeist::validate_model(files.model, files.trainable, &info); !valid.ok()) {
            print_status("the model cannot be read", valid);
            return 1;
        }
    }
    if (options.plan_ranges) {
        if (const auto valid = edgeist::validate_model(files.model, files.trainable, &info); !valid.ok()) {
            print_status("the model cannot be read", valid);
            return 1;
        }
        return print_range_plans(files, info);
    }
    if (options.cuts) {
        print_cuts(info);
        return 0;
    }
    if (options.nodes > 1U && options.node_images.empty()) {
        if (const auto made = make_partitions(info, options, partitions); !made.ok()) {
            print_status("the partition table cannot be used", made);
            return 1;
        }
        // Every node holds the partition image of its own layers only, as on the boards.
        if (const auto cut = cut_node_images(files, partitions, node_images); !cut.ok()) {
            print_status("the partition images cannot be cut", cut);
            return 1;
        }
    } else if (options.nodes > 1U) {
        // The images of --node-images belong to this case and form a table of it.
        if (const auto table = edgeist::distributed::validate_partition_table(info, edgeist::ConstSpan<edgeist::PartitionConfig>(partitions.data(), partitions.size()));
            !table.ok()) {
            print_status("the node images do not form a partition table of the model", table);
            return 1;
        }
        if (!options.split.empty()) {
            for (std::size_t node = 1; node < partitions.size(); ++node) {
                if (options.split.size() + 1U != partitions.size() || options.split[node - 1U] != partitions[node].first_layer) {
                    std::cerr << "--split differs from the partition table of the node images\n";
                    return 1;
                }
            }
        }
        for (const auto& images : node_images.images) {
            edgeist::ModelInfo part;
            const auto status = edgeist::validate_model(ConstByteSpan(images.model.data(), images.model.size()),
                ConstByteSpan(images.trainable.data(), images.trainable.size()), &part);
            if (!status.ok() || part.partition_image.complete_model_crc != edgeist::model_fingerprint(files.model)
                || part.partition_image.complete_trainable_crc != edgeist::crc32(files.trainable)) {
                std::cerr << "the node images were not cut from the model and the trainable image of this case\n";
                return 1;
            }
        }
    }
    if (options.nodes > 1U && !options.write_node_images.empty() && !write_node_images(options.write_node_images, node_images)) {
        return 1;
    }

    // The arena: what the case needs, or the size given on the command line. A case that
    // cannot be planned gets no arena; run_case() then reports why in the log.
    tc::Requirements requirements;
    const auto planned = tc::case_requirements(files, requirements);
    // In a cluster node 0 also holds the frame buffers of the protocol: generous on the host, the
    // peak is reported.
    const std::size_t cluster_reserve = options.nodes > 1U ? (1U << 20U) : 0U;
    std::vector<std::byte> arena(options.plan_only ? 0U : (options.arena_bytes != 0U ? options.arena_bytes : requirements.arena_bytes + cluster_reserve));
    // The files of node 0: in a cluster its partition image, the data set and the recipe.
    const tc::CaseFiles node0_files = options.nodes > 1U
        ? tc::CaseFiles { ConstByteSpan(node_images.images[0].model.data(), node_images.images[0].model.size()),
              ConstByteSpan(node_images.images[0].trainable.data(), node_images.images[0].trainable.size()), files.dataset, files.recipe }
        : files;
    std::vector<std::byte> weights(node0_files.trainable.size());
    std::vector<char> line(2U * tc::kMinLineChars);
    const tc::Workspace workspace { ByteSpan(arena.data(), arena.size()), ByteSpan(weights.data(), weights.size()), Span<char>(line.data(), line.size()) };

    std::ofstream log_file;
    if (!options.log.empty()) {
        log_file.open(options.log, std::ios::binary | std::ios::trunc);
        if (!log_file) {
            std::cerr << "cannot write " << options.log << "\n";
            return 1;
        }
    }
    StreamSink sink(options.log.empty() ? std::cout : log_file);
    tc::RunOptions run_options;
    run_options.log_outputs = options.log_outputs;
    run_options.log_parameters = options.log_parameters;
    run_options.plan_only = options.plan_only;
    run_options.clock = options.timing ? &steady_micros : nullptr;
    tc::RunSummary summary;

    // --- In-process cluster: workers on threads, node 0 here -------------------------------------
    edgeist::distributed::LoopbackHub hub(static_cast<edgeist::distributed::NodeIndex>(options.nodes > 1U ? options.nodes : 1U));
    std::unique_ptr<edgeist::distributed::LoopbackTransport> transport0;
    std::vector<std::unique_ptr<HostWorker>> workers;
    tc::ClusterRun cluster;
    if (options.nodes > 1U) {
        transport0 = std::make_unique<edgeist::distributed::LoopbackTransport>(hub, 0);
        for (std::size_t node = 1; node < options.nodes; ++node) {
            // A worker holds its partition image and the recipe; it needs no data set.
            const auto& images = node_images.images[node];
            const tc::CaseFiles worker_files { ConstByteSpan(images.model.data(), images.model.size()), ConstByteSpan(images.trainable.data(), images.trainable.size()),
                ConstByteSpan(), files.recipe };
            auto worker = std::make_unique<HostWorker>();
            worker->arena.resize(requirements.arena_bytes + (1U << 20U)); // generous on the host; the peak is reported
            worker->weights.resize(images.trainable.size());
            worker->line.resize(tc::kMinLineChars);
            worker->transport = std::make_unique<edgeist::distributed::LoopbackTransport>(hub, static_cast<edgeist::distributed::NodeIndex>(node));
            const tc::Workspace worker_space { ByteSpan(worker->arena.data(), worker->arena.size()), ByteSpan(worker->weights.data(), worker->weights.size()),
                Span<char>(worker->line.data(), worker->line.size()) };
            if (const auto ready = worker->worker.init(worker_files, worker_space, *worker->transport,
                    edgeist::ConstSpan<edgeist::PartitionConfig>(partitions.data(), partitions.size()));
                !ready.ok()) {
                print_status("a worker cannot start", ready);
                return 1;
            }
            workers.push_back(std::move(worker));
        }
        for (auto& worker : workers) {
            HostWorker* w = worker.get();
            w->thread = std::thread([w] { w->result = w->worker.serve(60000U); });
        }
        cluster.transport = transport0.get();
        cluster.partitions = edgeist::ConstSpan<edgeist::PartitionConfig>(partitions.data(), partitions.size());
        run_options.cluster = &cluster;
    }
    const auto status = tc::run_case(node0_files, workspace, sink, run_options, &summary);
    if (options.nodes > 1U && (!status.ok() || options.plan_only)) {
        // No session ended the workers' serve(): a failed run, or a plan without a run.
        for (std::size_t node = 1; node < options.nodes; ++node) {
            hub.disconnect(static_cast<edgeist::distributed::NodeIndex>(node));
        }
    }
    for (auto& worker : workers) {
        worker->thread.join();
    }
    if (!options.log.empty()) {
        log_file.flush();
        if (!log_file) {
            std::cerr << "cannot write " << options.log << "\n";
            return 1;
        }
    }
    if (!status.ok()) {
        print_status(planned.ok() ? "the run failed" : "the case cannot be run", status);
        return 1;
    }

    if (!options.log.empty()) {
        // The log went to a file: say on standard output what happened.
        const auto& memory = requirements.memory;
        std::cout << "Memory plan: " << memory.total_peak_sram_bytes << " bytes of runtime buffers + " << requirements.sample_buffer_bytes
                  << " bytes of sample buffers; arena " << arena.size() << " bytes";
        if (!options.plan_only) {
            std::cout << ", peak use " << summary.arena_peak_bytes << " bytes";
        }
        std::cout << "\nFlash: model " << model.size() << " + trainable image " << trainable.size() << " + data set " << dataset.size() << " + recipe "
                  << recipe.size() << " = " << requirements.flash_bytes << " bytes; SRAM copy of the trained parameters " << requirements.weights_bytes << " bytes\n";
        if (!options.plan_only) {
            std::cout << "Accuracy before training: " << summary.correct_before << " of " << summary.eval_count << "\n";
            if (summary.trained) {
                std::cout << "Training: " << summary.steps << " steps, loss " << summary.first_step_loss << " -> " << summary.last_step_loss << "\n"
                          << "Accuracy after training: " << summary.correct_after << " of " << summary.eval_count << "\n";
            } else {
                std::cout << "Training is compiled out of this build (EDGEIST_ENABLE_TRAINING=OFF)\n";
            }
        }
        if (options.nodes > 1U) {
            // Every node holds its partition image: these are the bytes its firmware embeds.
            const auto images = [&node_images](std::size_t node) {
                return ", model image " + std::to_string(node_images.images[node].model.size()) + " bytes, trainable image "
                    + std::to_string(node_images.images[node].trainable.size()) + " bytes";
            };
            std::cout << "Cluster of " << options.nodes << " nodes, each with the partition image of its own layers:\n  node 0: layers ["
                      << partitions[0].first_layer << ", " << partitions[0].last_layer << "), arena peak " << summary.arena_peak_bytes << " bytes" << images(0)
                      << " (coordinator)\n";
            for (std::size_t node = 1; node < options.nodes; ++node) {
                const auto& worker = *workers[node - 1U];
                std::cout << "  node " << node << ": layers [" << partitions[node].first_layer << ", " << partitions[node].last_layer << "), arena peak "
                          << worker.worker.arena_peak() << " bytes" << images(node) << ", " << worker.worker.stats().frames_received << " frames received\n";
            }
        }
        std::cout << "Log written to " << options.log << "\n";
    }
    if (!options.save_trainable.empty() && !options.plan_only) {
        // In a cluster the complete trained image is the trainable images of the nodes, one behind
        // the other (the windows of their partitions, doc/file_format.md section 3.3).
        std::vector<std::byte> trained = weights;
        for (const auto& worker : workers) {
            trained.insert(trained.end(), worker->weights.begin(), worker->weights.end());
        }
        if (trained.size() != trainable.size() || !write_file(options.save_trainable, trained)) {
            std::cerr << "cannot write " << options.save_trainable << "\n";
            return 1;
        }
    }
    return 0;
}
