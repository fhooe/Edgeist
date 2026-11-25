// edgeist-plan-model: the memory plans of the Edgeist runtime for the control dashboard.
//
// The dashboard asks this program, not a model of its own, what a node needs: it calls the
// runtime's MemoryPlanner::estimate() (the plan ModelRuntime::init allocates by) and
// Node::arena_bytes() (the protocol buffers of a cluster node), and composes a node's arena
// as the train_compare firmware of examples/train_compare/cluster_test.py does
// (examples/train_compare/device/src/runner.cpp, fill_requirements() and node_requirements()):
//
//   arena = planned peak + sample buffers (node 0 only) + 256 bytes reserve + protocol buffers
//
// once with the runtime in inference (RuntimeMode::InferenceOnly) and once in the training
// mode of the test. Output: JSON on standard output; exit status 2 with {"error": ...} when
// the model or the partition table cannot be used.
//
//   edgeist-plan-model describe --model m.hex --trainable t.hex
//   edgeist-plan-model plan     --model m.hex --trainable t.hex [--split a,b,...] [--single]
//                               [--mode inference|full|last_layer|frozen_prefix] [--frozen-prefix n]
//                               [--optimizer sgd|momentum|adam] [--bptt-window n]
//   edgeist-plan-model ranges   (the options of plan): every layer range a node could own, as
//                               edgeist-train-compare --plan-ranges prints them
//
// Built by build_planner.sh against the host build of the repository (build/host-release).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "edgeist/distributed/node.hpp"
#include "edgeist/runtime/memory.hpp"
#include "edgeist/runtime/model_format.hpp"
#include "edgeist/runtime/partition.hpp"
#include "edgeist/runtime/partition_image.hpp"
#include "edgeist/runtime/training_config.hpp"

namespace {

using edgeist::ConstByteSpan;
using edgeist::ConstSpan;
using edgeist::MemoryReport;
using edgeist::ModelInfo;
using edgeist::PartitionConfig;

// examples/train_compare/device/src/runner.cpp: kArenaReserveBytes, kSampleAlignment.
constexpr std::size_t kArenaReserveBytes = 256;
constexpr std::size_t kSampleAlignment = 16;
// alignof(std::max_align_t) of the 32-bit boards (arm-none-eabi, Xtensa, RISC-V): Node::arena_bytes
// adds four of them; this program runs on the host, where it is 16.
constexpr std::size_t kBoardMaxAlign = 8;

struct Options {
    std::string command;
    std::string model;
    std::string trainable;
    std::vector<std::uint32_t> split;
    bool single { false };
    std::string mode { "full" };
    std::uint32_t frozen_prefix { 0 };
    std::string optimizer { "sgd" };
    std::uint32_t bptt_window { 0 };
};

[[noreturn]] void fail(const std::string& message)
{
    std::string escaped;
    for (const char c : message) {
        if (c == '"' || c == '\\') {
            escaped += '\\';
        }
        escaped += (c == '\n') ? ' ' : c;
    }
    std::cout << "{\"error\": \"" << escaped << "\"}\n";
    std::exit(2);
}

auto load(const std::string& path) -> std::vector<std::byte>
{
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        fail("cannot open " + path);
    }
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<std::byte> out(bytes.size());
    std::transform(bytes.begin(), bytes.end(), out.begin(), [](char c) { return static_cast<std::byte>(c); });
    return out;
}

auto parse_number(const std::string& text, const char* what) -> std::uint32_t
{
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos || text.size() > 9) {
        fail(std::string(what) + ": expected a number, got '" + text + "'");
    }
    return static_cast<std::uint32_t>(std::strtoul(text.c_str(), nullptr, 10));
}

auto parse(int argc, char** argv) -> Options
{
    Options options;
    if (argc < 2) {
        fail("usage: edgeist-plan-model describe|plan|ranges --model <file> --trainable <file> [options]");
    }
    options.command = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) {
                fail(arg + " needs a value");
            }
            return argv[++i];
        };
        if (arg == "--model") {
            options.model = value();
        } else if (arg == "--trainable") {
            options.trainable = value();
        } else if (arg == "--split") {
            std::stringstream list(value());
            std::string item;
            while (std::getline(list, item, ',')) {
                if (!item.empty()) {
                    options.split.push_back(parse_number(item, "--split"));
                }
            }
        } else if (arg == "--single") {
            options.single = true;
        } else if (arg == "--mode") {
            options.mode = value();
        } else if (arg == "--frozen-prefix") {
            options.frozen_prefix = parse_number(value(), "--frozen-prefix");
        } else if (arg == "--optimizer") {
            options.optimizer = value();
        } else if (arg == "--bptt-window") {
            options.bptt_window = parse_number(value(), "--bptt-window");
        } else {
            fail("unknown option " + arg);
        }
    }
    if (options.model.empty() || options.trainable.empty()) {
        fail("--model and --trainable are required");
    }
    if (options.command != "describe" && options.command != "plan" && options.command != "ranges") {
        fail("unknown command " + options.command + " (describe, plan, ranges)");
    }
    return options;
}

// The configuration of the runtime for the training mode of the test; inference: InferenceOnly.
auto training_config(const Options& options, bool inference) -> edgeist::TrainingConfig
{
    edgeist::TrainingConfig config;
    config.trainable_storage = edgeist::StorageKind::Sram; // every firmware keeps an SRAM working copy
    if (options.optimizer == "sgd") {
        config.optimizer = edgeist::OptimizerKind::Sgd;
    } else if (options.optimizer == "momentum") {
        config.optimizer = edgeist::OptimizerKind::Momentum;
    } else if (options.optimizer == "adam") {
        config.optimizer = edgeist::OptimizerKind::Adam;
    } else {
        fail("unknown optimizer " + options.optimizer + " (sgd, momentum, adam)");
    }
    config.bptt_window = options.bptt_window;
    if (inference || options.mode == "inference") {
        config.mode = edgeist::RuntimeMode::InferenceOnly;
    } else if (options.mode == "full") {
        config.mode = edgeist::RuntimeMode::FullTraining;
    } else if (options.mode == "last_layer") {
        config.mode = edgeist::RuntimeMode::LastLayerTraining;
    } else if (options.mode == "frozen_prefix") {
        config.mode = edgeist::RuntimeMode::FrozenLayerTraining;
        config.frozen_prefix_layers = options.frozen_prefix;
    } else {
        fail("unknown mode " + options.mode + " (inference, full, last_layer, frozen_prefix)");
    }
    return config;
}

auto sample_buffer_bytes(std::size_t elements) -> std::size_t
{
    return (elements * sizeof(float) + kSampleAlignment - 1U) / kSampleAlignment * kSampleAlignment;
}

auto shape(const edgeist::TensorShape& s) -> std::string
{
    return "[" + std::to_string(s.channels) + ", " + std::to_string(s.height) + ", " + std::to_string(s.width) + "]";
}

auto report_json(const MemoryReport& r) -> std::string
{
    std::ostringstream os;
    os << "{\"peak\": " << r.total_peak_sram_bytes << ", \"activations\": " << r.activation_scratch_bytes
       << ", \"held_activations\": " << r.activation_hold_bytes << ", \"saved\": " << r.persistent_sram_bytes
       << ", \"gradients\": " << r.gradient_bytes << ", \"held_gradients\": " << r.gradient_hold_bytes
       << ", \"optimizer_state\": " << r.optimizer_state_bytes << ", \"temporaries\": " << r.temporary_bytes
       << ", \"recurrent_state\": " << r.recurrent_state_bytes << ", \"bptt_cache\": " << r.bptt_cache_bytes << "}";
    return os.str();
}

void check(const edgeist::Status& status, const std::string& what)
{
    if (!status.ok()) {
        fail(what + ": " + std::string(edgeist::to_string(status.code)) + ": " + std::string(status.message));
    }
}

auto estimate(const ModelInfo& info, const edgeist::TrainingConfig& config, PartitionConfig range, const std::string& what) -> MemoryReport
{
    MemoryReport report;
    check(edgeist::MemoryPlanner::estimate(info, config, range, report), what);
    return report;
}

struct Model {
    std::vector<std::byte> model;
    std::vector<std::byte> trainable;
    ModelInfo info;
    std::size_t inputs { 0 };
    std::size_t outputs { 0 };
};

auto describe(const Model& m) -> int
{
    const auto& info = m.info;
    std::ostringstream os;
    os << "{\"model_bytes\": " << m.model.size() << ", \"trainable_bytes\": " << m.trainable.size() << ", \"layout\": " << static_cast<int>(info.format_layout)
       << ", \"partition_image\": " << (info.partition_image.partial ? "true" : "false") << ", \"input\": " << shape(info.input)
       << ", \"output\": " << shape(info.output) << ", \"inputs\": " << m.inputs << ", \"outputs\": " << m.outputs << ", \"layers\": [";
    for (std::size_t i = 0; i < info.layers.size(); ++i) {
        const auto& layer = info.layers[i];
        os << (i ? ", " : "") << "{\"index\": " << i << ", \"kind\": \"" << edgeist::layer_name(layer.id) << "\", \"input\": " << shape(layer.input)
           << ", \"output\": " << shape(layer.output) << ", \"weights_trainable\": " << layer.weights_trainable << ", \"bias_trainable\": " << layer.bias_trainable
           << ", \"weights_frozen\": " << layer.weights_frozen << ", \"bias_frozen\": " << layer.bias_frozen
           << ", \"recurrent\": " << (edgeist::layer_is_recurrent(layer.id) ? "true" : "false") << ", \"bytes\": " << (layer.next_file_offset - layer.file_offset) << "}";
    }
    os << "], \"cuts\": [";
    bool first = true;
    for (std::size_t boundary = 1; boundary < info.layers.size(); ++boundary) {
        if (edgeist::is_valid_partition_cut(info, boundary)) {
            os << (first ? "" : ", ") << boundary;
            first = false;
        }
    }
    // The blocks of the trainable image, layer by layer (weights, then bias): what a node that runs
    // these layers trains, at these offsets of the complete image.
    os << "], \"blocks\": [";
    edgeist::PartitionRange whole;
    if (edgeist::describe_partition(info, edgeist::PartitionConfig { 0U, static_cast<std::uint32_t>(info.layers.size()) }, whole).ok()) {
        std::size_t cursor = 0;
        edgeist::ParameterBlock block;
        bool first_block = true;
        while (edgeist::next_parameter_block(info, whole, cursor, block)) {
            os << (first_block ? "" : ", ") << "{\"layer\": " << block.layer << ", \"offset\": " << block.offset << ", \"bytes\": " << block.bytes << "}";
            first_block = false;
        }
    }
    os << "], \"host_max_align\": " << alignof(std::max_align_t) << ", \"board_max_align\": " << kBoardMaxAlign << "}\n";
    std::cout << os.str();
    return 0;
}

// A node of a cluster holds the partition image of its layers when the model has layout 3
// (cluster_test.py, split_case.py); a layout-2 model can only be given to every node whole.
auto partition_images(const Model& m, bool cluster) -> bool
{
    return cluster && m.info.format_layout == edgeist::kFormatLayout3;
}

// What node `node` of the table needs: the runtime's plans and the parts of its arena.
auto node_json(const Model& m, const Options& options, const std::vector<PartitionConfig>& table, std::size_t node, bool cluster, bool images) -> std::string
{
    const auto& info = m.info;
    const bool partial = partition_images(m, cluster);
    const auto& range = table[node];
    const auto last = range.last_layer == edgeist::kPartitionEnd ? info.layers.size() : range.last_layer;
    const auto inference = estimate(info, training_config(options, true), range, "inference plan");
    const bool trains = options.mode != "inference";
    MemoryReport training;
    if (trains) {
        training = estimate(info, training_config(options, false), range, "training plan");
    }
    std::size_t protocol = 0;
    if (cluster) {
        check(edgeist::distributed::Node::arena_bytes(info, ConstSpan<PartitionConfig>(table.data(), table.size()), static_cast<edgeist::distributed::NodeIndex>(node), protocol),
            "protocol buffers");
    }
    const std::size_t samples = node == 0U ? sample_buffer_bytes(m.inputs) + 2U * sample_buffer_bytes(m.outputs) : 0U;
    std::size_t window_offset = 0;
    std::size_t window_bytes = m.trainable.size(); // a complete image: the whole trainable image in SRAM
    if (partial) {
        check(edgeist::trainable_window(info, range.first_layer, last, window_offset, window_bytes), "trainable window");
    }
    std::ostringstream os;
    os << "{\"node\": " << node << ", \"first\": " << range.first_layer << ", \"last\": " << last << ", \"inference\": " << report_json(inference);
    if (trains) {
        os << ", \"training\": " << report_json(training);
    }
    // Arena of the node as the train_compare firmware composes it, with the protocol buffers of
    // this host (alignof(std::max_align_t) 16) and of a 32-bit board (8).
    const std::size_t board_protocol = cluster ? protocol - 4U * alignof(std::max_align_t) + 4U * kBoardMaxAlign : 0U;
    os << ", \"protocol_buffers\": " << protocol << ", \"protocol_buffers_board\": " << board_protocol << ", \"sample_buffers\": " << samples
       << ", \"reserve\": " << kArenaReserveBytes << ", \"arena_inference\": " << inference.total_peak_sram_bytes + samples + kArenaReserveBytes + protocol;
    if (trains) {
        os << ", \"arena_training\": " << training.total_peak_sram_bytes + samples + kArenaReserveBytes + protocol;
    }
    os << ", \"window_offset\": " << window_offset << ", \"weights_bytes\": " << window_bytes;
    if (images) {
        std::size_t model_bytes = m.model.size();
        std::size_t trainable_bytes = m.trainable.size();
        if (partial) {
            edgeist::PartitionImages part;
            check(edgeist::write_partition_image(ConstByteSpan(m.model.data(), m.model.size()), ConstByteSpan(m.trainable.data(), m.trainable.size()), range, part),
                "partition image");
            model_bytes = part.model.size();
            trainable_bytes = part.trainable.size();
        }
        os << ", \"image_model_bytes\": " << model_bytes << ", \"image_trainable_bytes\": " << trainable_bytes;
    }
    os << "}";
    return os.str();
}

auto plan(const Model& m, const Options& options) -> int
{
    const auto count = static_cast<std::uint32_t>(m.info.layers.size());
    if (options.single && !options.split.empty()) {
        fail("--single takes no --split: one board runs every layer");
    }
    std::vector<PartitionConfig> table;
    std::uint32_t first = 0;
    for (const auto boundary : options.split) {
        table.push_back(PartitionConfig { first, boundary });
        first = boundary;
    }
    table.push_back(PartitionConfig { first, count });
    if (table.size() > edgeist::distributed::kMaxNodes) {
        fail("at most " + std::to_string(edgeist::distributed::kMaxNodes) + " nodes");
    }
    const bool cluster = !options.single;
    if (cluster) {
        check(edgeist::distributed::validate_partition_table(m.info, ConstSpan<PartitionConfig>(table.data(), table.size())), "partition table");
    }
    std::ostringstream os;
    os << "{\"layers\": " << count << ", \"cluster\": " << (cluster ? "true" : "false") << ", \"partition_images\": " << (partition_images(m, cluster) ? "true" : "false")
       << ", \"nodes\": [";
    for (std::size_t node = 0; node < table.size(); ++node) {
        os << (node ? ", " : "") << node_json(m, options, table, node, cluster, true);
    }
    os << "]}\n";
    std::cout << os.str();
    return 0;
}

// Every range from one valid cut to another, as edgeist-train-compare --plan-ranges plans them:
// the node owns [first, last) in the table {[0, first), [first, last), [last, count)}.
auto ranges(const Model& m, const Options& options) -> int
{
    const auto& info = m.info;
    const auto count = static_cast<std::uint32_t>(info.layers.size());
    std::vector<std::uint32_t> bounds { 0U };
    for (std::uint32_t layer = 1; layer < count; ++layer) {
        if (edgeist::is_valid_partition_cut(info, layer)) {
            bounds.push_back(layer);
        }
    }
    bounds.push_back(count);
    std::ostringstream os;
    os << "{\"layers\": " << count << ", \"partition_images\": " << (partition_images(m, true) ? "true" : "false") << ", \"ranges\": [";
    bool first_entry = true;
    for (std::size_t i = 0; i + 1U < bounds.size(); ++i) {
        for (std::size_t j = i + 1U; j < bounds.size(); ++j) {
            std::vector<PartitionConfig> table;
            if (bounds[i] > 0U) {
                table.push_back(PartitionConfig { 0U, bounds[i] });
            }
            const std::size_t node = table.size();
            table.push_back(PartitionConfig { bounds[i], bounds[j] });
            if (bounds[j] < count) {
                table.push_back(PartitionConfig { bounds[j], count });
            }
            os << (first_entry ? "" : ", ") << node_json(m, options, table, node, true, false);
            first_entry = false;
        }
    }
    os << "]}\n";
    std::cout << os.str();
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    const auto options = parse(argc, argv);
    Model m;
    m.model = load(options.model);
    m.trainable = load(options.trainable);
    check(edgeist::validate_model(ConstByteSpan(m.model.data(), m.model.size()), ConstByteSpan(m.trainable.data(), m.trainable.size()), &m.info),
        "the model cannot be read");
    if (m.info.partition_image.partial) {
        fail("this is the partition image of one node; give the complete model image and its trainable image");
    }
    check(m.info.input.elements(m.inputs), "model input");
    check(m.info.output.elements(m.outputs), "model output");
    if (options.command == "describe") {
        return describe(m);
    }
    if (options.command == "plan") {
        return plan(m, options);
    }
    return ranges(m, options);
}
