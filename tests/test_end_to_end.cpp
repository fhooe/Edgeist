// End-to-end tests: whole networks that combine what the work packages of version 2.1.0 added.
//
//   mbv1, mbv2            MobileNetV1 and MobileNetV2 style networks: depthwise and pointwise
//                         convolutions with a fused ReLU6, inverted residual blocks with Add,
//                         global average pooling, a Linear classifier; in fp32 (all layers
//                         trained) and in int8 with scales from the model (zero points,
//                         per-channel weight scales, the convolutions frozen in the model
//                         image, the head trained from 8-bit pixels)
//   lstm_cls, gru_cls     recurrent classifiers
//   stack                 LSTM -> GRU
//   skip_gru              a GRU inside a skip connection
//
// For every network and every training run of tools/golden_end_to_end.py:
//
//   1. one runtime: inference (every layer output) and training against the golden model;
//   2. the same over in-process partitions at every valid cut: the same bits;
//   3. the same over the loopback cluster, with a two-phase commit on all nodes: the same bits;
//   4. training that is interrupted by a checkpoint commit and a reboot from flash: the
//      same bits as the uninterrupted run (with SGD, which has no optimizer state);
//
// and for an int8 MobileNetV2 and an LSTM the cluster over TCP sockets (posix_tcp). The last
// tests look at what a checkpoint holds for these models.
//
// The networks, their parameters and samples are described once, in the golden module; the
// builders below repeat the structure, and the comparison with the golden numbers shows that
// the two descriptions are the same network.
#include "cluster_support.hpp"

#include <functional>

namespace {

using namespace testsupport;
using edgeist::ActivationKind;
using edgeist::ByteSpan;
using edgeist::ConstByteSpan;
using edgeist::ConstSpan;
using edgeist::DataEncodingId;
using edgeist::ErrorCode;
using edgeist::Span;

// --- The networks of tools/golden_end_to_end.py ---------------------------------------------

constexpr std::uint32_t kSteps = 6; // time steps of the recurrent networks
constexpr std::uint32_t kBatch = 2;

auto mbv1_spec() -> std::vector<LayerSpec>
{
    const auto relu6 = ActivationKind::ReLU6;
    return { conv2d(3, 4, 8, 8, 3, 1, 2).fused(relu6), conv2d(4, 4, 4, 4, 3, 1, 1).grouped(4).fused(relu6), conv2d(4, 8, 4, 4, 1, 0, 1).fused(relu6),
        conv2d(8, 8, 4, 4, 3, 1, 2).grouped(8).fused(relu6), conv2d(8, 8, 2, 2, 1, 0, 1).fused(relu6), adaptive_avgpool2d(8, 2, 2, 1, 1), flatten(8),
        linear(8, 3), softmax(3) };
}

auto mbv2_spec() -> std::vector<LayerSpec>
{
    const auto relu6 = ActivationKind::ReLU6;
    return {
        conv2d(3, 4, 8, 8, 3, 1, 2).fused(relu6), // 0: stem
        conv2d(4, 8, 4, 4, 1, 0, 1).fused(relu6), // 1: block A, expansion
        conv2d(8, 8, 4, 4, 3, 1, 1).grouped(8).fused(relu6), // 2: depthwise
        conv2d(8, 4, 4, 4, 1, 0, 1), // 3: linear projection
        add(64, 0, 3, 4), // 4: skip over block A
        conv2d(4, 8, 4, 4, 1, 0, 1).fused(relu6), // 5: block B, expansion
        conv2d(8, 8, 4, 4, 3, 1, 2).grouped(8).fused(relu6), // 6: depthwise, stride 2
        conv2d(8, 6, 2, 2, 1, 0, 1), // 7: projection
        conv2d(6, 12, 2, 2, 1, 0, 1).fused(relu6), // 8: block C, expansion
        conv2d(12, 12, 2, 2, 3, 1, 1).grouped(12).fused(relu6), // 9: depthwise
        conv2d(12, 6, 2, 2, 1, 0, 1), // 10: projection
        add(24, 7, 10, 6), // 11: skip over block C
        conv2d(6, 8, 2, 2, 1, 0, 1).fused(relu6), // 12: last convolution
        adaptive_avgpool2d(8, 2, 2, 1, 1), // 13
        flatten(8), // 14
        linear(8, 3), // 15
        softmax(3), // 16
    };
}

auto lstm_cls_spec() -> std::vector<LayerSpec>
{
    return { lstm(3, 6, kSteps), linear(6, 3), softmax(3) };
}

auto gru_cls_spec() -> std::vector<LayerSpec>
{
    return { gru(3, 6, kSteps), linear(6, 3) };
}

auto stack_spec() -> std::vector<LayerSpec>
{
    return { lstm(3, 5, kSteps).sequences(), gru(5, 4, kSteps), linear(4, 3), softmax(3) };
}

auto skip_gru_spec() -> std::vector<LayerSpec>
{
    return { linear(2 * kSteps, 2 * kSteps).fused(ActivationKind::Tanh), gru(2, 2, kSteps).sequences(), add(2 * kSteps, 0, 1), linear(2 * kSteps, 3),
        softmax(3) };
}

// The convolution weights are `factor` times the generated ones (golden: CONV_WEIGHT_FACTOR).
// The builder gives every layer with parameters two seeds, in layer order.
void scale_conv_weights(std::vector<LayerSpec>& spec, float factor)
{
    std::size_t seed = 1;
    for (auto& layer : spec) {
        const bool has_parameters = layer.kind == LayerSpec::Kind::Linear || layer.kind == LayerSpec::Kind::Conv2d || layer.kind == LayerSpec::Kind::Lstm
            || layer.kind == LayerSpec::Kind::Gru || layer.kind == LayerSpec::Kind::BatchNorm1d || layer.kind == LayerSpec::Kind::BatchNorm2d;
        if (layer.kind == LayerSpec::Kind::Conv2d) {
            auto weights = exact_params(static_cast<std::size_t>(layer.b) * (layer.a / layer.groups) * layer.e * layer.e, seed);
            for (auto& weight : weights) {
                weight *= factor;
            }
            layer = layer.with_weights(std::move(weights));
        }
        if (has_parameters) {
            seed += 2U;
        }
    }
}

// --- A training run on a model -----------------------------------------------------------------

// The samples of a run: float inputs, and for the int8 networks the 8-bit pixels they come
// from (input = pixel * input scale, which is what train_sample_u8() and inference_u8()
// stand for).
struct Scenario {
    std::string name;
    BuiltModel built;
    edgeist::TrainingConfig config;
    DataEncodingId encoding { DataEncodingId::Float32 };
    std::vector<std::vector<float>> inputs;
    std::vector<std::vector<std::uint8_t>> pixels;
    std::vector<std::vector<float>> targets;

    [[nodiscard]] auto samples() const -> std::size_t { return inputs.size(); }
    [[nodiscard]] auto from_pixels() const -> bool { return !pixels.empty(); }
    // The micro batches: kBatch samples each, the last one shorter when the samples run out.
    [[nodiscard]] auto batches() const -> std::vector<std::pair<std::size_t, std::size_t>>
    {
        std::vector<std::pair<std::size_t, std::size_t>> list;
        for (std::size_t start = 0; start < samples(); start += kBatch) {
            list.emplace_back(start, std::min<std::size_t>(kBatch, samples() - start));
        }
        return list;
    }
};

struct Outcome {
    std::vector<float> losses;
    std::vector<std::byte> image; // the trainable image afterwards
    std::vector<float> output; // inference on sample 0 afterwards
};

void expect_same_bits(const std::vector<float>& actual, const std::vector<float>& expected, const std::string& what)
{
    if (actual.size() != expected.size()) {
        fail("vectors have the same size", __FILE__, __LINE__, what + ": " + std::to_string(actual.size()) + " vs " + std::to_string(expected.size()));
        return;
    }
    for (std::size_t i = 0; i < actual.size(); ++i) {
        if (std::memcmp(&actual[i], &expected[i], sizeof(float)) != 0) {
            fail("values are bit-identical", __FILE__, __LINE__, what + "[" + std::to_string(i) + "] " + std::to_string(actual[i]) + " vs " + std::to_string(expected[i]));
            return;
        }
    }
}

#if EDGEIST_ENABLE_TRAINING
void expect_same_outcome(const Outcome& actual, const Outcome& expected, const std::string& what)
{
    expect_same_bits(actual.losses, expected.losses, what + ": losses");
    if (actual.image != expected.image) {
        fail("trainable images are identical", __FILE__, __LINE__, what);
    }
    expect_same_bits(actual.output, expected.output, what + ": output");
}
#endif

// One runtime that owns the whole model, on a working copy of the trainable image.
struct Device {
    const Scenario& scenario;
    std::vector<std::byte> image;
    std::vector<std::byte> scratch;
    edgeist::ScratchArena arena;
    edgeist::SramStorage storage;
    edgeist::ModelRuntime runtime;

    Device(const Scenario& run, const std::vector<std::byte>& start_image)
        : scenario(run)
        , image(start_image)
        , scratch(1U << 20U)
        , arena(ByteSpan(scratch.data(), scratch.size()))
        , storage(ByteSpan(image.data(), image.size()))
    {
        EXPECT_OK(runtime.init(edgeist::ModelView { model_span(scenario.built), ConstByteSpan(image.data(), image.size()) }, storage, arena, scenario.config));
    }

    [[nodiscard]] auto infer(std::size_t sample) -> std::vector<float>
    {
        std::vector<float> output(scenario.built.output_elements, 0.0F);
        const Span<float> out(output.data(), output.size());
        if (scenario.from_pixels()) {
            const auto& pixels = scenario.pixels[sample];
            EXPECT_OK(runtime.inference_u8(ConstSpan<std::uint8_t>(pixels.data(), pixels.size()), out));
        } else {
            const auto& input = scenario.inputs[sample];
            EXPECT_OK(runtime.inference(ConstSpan<float>(input.data(), input.size()), out));
        }
        return output;
    }

#if EDGEIST_ENABLE_TRAINING
    // The micro batches [first, last) of the scenario.
    void train(std::size_t first, std::size_t last, std::vector<float>& losses)
    {
        const auto batches = scenario.batches();
        for (std::size_t batch = first; batch < last && batch < batches.size(); ++batch) {
            EXPECT_OK(runtime.begin_micro_batch());
            for (std::size_t sample = batches[batch].first; sample < batches[batch].first + batches[batch].second; ++sample) {
                const auto& target = scenario.targets[sample];
                float loss = 0.0F;
                if (scenario.from_pixels()) {
                    const auto& pixels = scenario.pixels[sample];
                    EXPECT_OK(runtime.train_sample_u8(ConstSpan<std::uint8_t>(pixels.data(), pixels.size()), ConstSpan<float>(target.data(), target.size()), &loss));
                } else {
                    const auto& input = scenario.inputs[sample];
                    EXPECT_OK(runtime.train_sample(ConstSpan<float>(input.data(), input.size()), ConstSpan<float>(target.data(), target.size()), &loss));
                }
                losses.push_back(loss);
            }
            EXPECT_OK(runtime.apply_updates(static_cast<std::uint32_t>(batches[batch].second)));
        }
    }
#endif
};

auto all_valid_cuts(const BuiltModel& built) -> std::vector<std::uint32_t>
{
    const auto info = parse_built(built);
    std::vector<std::uint32_t> cuts(info.layers.size(), 0U);
    std::size_t count = 0;
    EXPECT_OK(edgeist::valid_partition_cuts(info, Span<std::uint32_t>(cuts.data(), cuts.size()), count));
    cuts.resize(count);
    return cuts;
}

// Two partitions at every valid cut, and one partition per valid cut.
auto partition_splits(const BuiltModel& built) -> std::vector<std::vector<std::uint32_t>>
{
    const auto cuts = all_valid_cuts(built);
    std::vector<std::vector<std::uint32_t>> splits;
    for (const auto cut : cuts) {
        splits.push_back({ 0U, cut });
    }
    std::vector<std::uint32_t> every { 0U };
    every.insert(every.end(), cuts.begin(), cuts.end());
    splits.push_back(every);
    return splits;
}

#if EDGEIST_ENABLE_TRAINING
// Splits for a cluster of two and of three nodes, at valid cuts near the middle and the thirds.
auto cluster_splits(const BuiltModel& built) -> std::vector<std::vector<std::uint32_t>>
{
    const auto cuts = all_valid_cuts(built);
    if (cuts.empty()) {
        fail("the model can be cut", __FILE__, __LINE__);
        return {};
    }
    std::vector<std::vector<std::uint32_t>> splits { { 0U, cuts[cuts.size() / 2U] } };
    if (cuts.size() >= 2U) {
        const auto first = cuts[(cuts.size() - 1U) / 3U];
        const auto second = cuts[std::max((2U * cuts.size()) / 3U, (cuts.size() - 1U) / 3U + 1U)];
        splits.push_back({ 0U, first, second });
    }
    return splits;
}
#endif

using Nodes = std::vector<std::unique_ptr<LocalPartition>>;

auto make_nodes(const Scenario& scenario, const std::vector<std::uint32_t>& starts) -> Nodes
{
    Nodes nodes;
    for (const auto& partition : make_partitions(starts)) {
        nodes.push_back(std::make_unique<LocalPartition>(scenario.built, scenario.config, partition));
    }
    return nodes;
}

auto chain_inference(Nodes& nodes, const std::vector<float>& input) -> std::vector<float>
{
    std::vector<float> activation = input;
    for (auto& node : nodes) {
        std::vector<float> next(node->runtime.partition_output_elements(), 0.0F);
        EXPECT_OK(node->runtime.forward_partition(ConstSpan<float>(activation.data(), activation.size()), Span<float>(next.data(), next.size())));
        activation = std::move(next);
    }
    return activation;
}

#if EDGEIST_ENABLE_TRAINING
auto train_single(const Scenario& scenario) -> Outcome
{
    Outcome outcome;
    Device device(scenario, scenario.built.trainable);
    device.train(0U, scenario.batches().size(), outcome.losses);
    EXPECT_EQ(device.runtime.stats().optimizer_steps, static_cast<std::uint32_t>(scenario.batches().size()));
    outcome.image = device.image;
    outcome.output = device.infer(0U);
    return outcome;
}

// The run over one runtime per layer range. The partitions exchange float32 activations and
// gradients; with gradient clipping they form the norm together, as the coordinator does.
auto train_partitioned(const Scenario& scenario, const std::vector<std::uint32_t>& starts) -> Outcome
{
    Outcome outcome;
    auto nodes = make_nodes(scenario, starts);
    for (const auto& [start, count] : scenario.batches()) {
        for (auto& node : nodes) {
            EXPECT_OK(node->runtime.begin_micro_batch());
        }
        for (std::size_t sample = start; sample < start + count; ++sample) {
            std::vector<float> activation = scenario.inputs[sample];
            for (auto& node : nodes) {
                std::vector<float> next(node->runtime.partition_output_elements(), 0.0F);
                EXPECT_OK(node->runtime.forward_partition(ConstSpan<float>(activation.data(), activation.size()), Span<float>(next.data(), next.size()),
                    edgeist::ForwardMode::Training));
                activation = std::move(next);
            }
            float loss = 0.0F;
            (void)backward_through_partitions(nodes, scenario.targets[sample], &loss);
            outcome.losses.push_back(loss);
        }
        const auto samples = static_cast<std::uint32_t>(count);
        float factor = 1.0F;
        if (scenario.config.gradient_clip_norm > 0.0F) {
            float square_sum = 0.0F;
            for (auto& node : nodes) {
                EXPECT_OK(node->runtime.gradient_square_sum(samples, square_sum));
            }
            factor = edgeist::ModelRuntime::gradient_clip_factor(scenario.config.gradient_clip_norm, square_sum);
        }
        for (auto& node : nodes) {
            EXPECT_OK(node->runtime.apply_clipped_updates(samples, factor));
        }
    }
    const auto info = parse_built(scenario.built);
    outcome.image = scenario.built.trainable;
    for (auto& node : nodes) {
        copy_partition_parameters(info, node->runtime.partition(), node->trainable, outcome.image);
    }
    outcome.output = chain_inference(nodes, scenario.inputs[0]);
    return outcome;
}

// The run through the coordinator of a cluster, followed by a commit on all nodes. Checks that
// every node holds and has stored the image that is returned.
auto train_cluster(const Scenario& scenario, const std::vector<std::uint32_t>& starts, const TransportList& transports, const std::string& what) -> Outcome
{
    Outcome outcome;
    TestCluster cluster(scenario.built, scenario.config, starts, transports);
    cluster.start();
    EXPECT_OK(cluster.coordinator.start_session());
    for (const auto& [start, count] : scenario.batches()) {
        EXPECT_OK(cluster.coordinator.begin_micro_batch());
        for (std::size_t sample = start; sample < start + count; ++sample) {
            const auto& input = scenario.inputs[sample];
            const auto& target = scenario.targets[sample];
            float loss = 0.0F;
            EXPECT_OK(cluster.coordinator.train_sample(ConstSpan<float>(input.data(), input.size()), ConstSpan<float>(target.data(), target.size()), &loss));
            outcome.losses.push_back(loss);
        }
        EXPECT_OK(cluster.coordinator.apply_updates(static_cast<std::uint32_t>(count)));
    }
    outcome.output.assign(scenario.built.output_elements, 0.0F);
    EXPECT_OK(cluster.coordinator.inference(ConstSpan<float>(scenario.inputs[0].data(), scenario.inputs[0].size()),
        Span<float>(outcome.output.data(), outcome.output.size())));
    EXPECT_OK(cluster.coordinator.commit());
    EXPECT_EQ(cluster.coordinator.generation(), 1U);
    outcome.image = cluster.devices[0]->sram;
    for (std::size_t node = 0; node < starts.size(); ++node) {
        const std::string tag = what + ": node " + std::to_string(node);
        EXPECT_EQ(cluster.devices[node]->runtime.stats().optimizer_steps, static_cast<std::uint32_t>(scenario.batches().size()));
        if (cluster.devices[node]->sram != outcome.image) {
            fail("every node holds the complete trained image", __FILE__, __LINE__, tag);
        }
        edgeist::CheckpointInfo info;
        if (cluster.committed_image(node, &info) != outcome.image) {
            fail("every node has committed the complete trained image", __FILE__, __LINE__, tag);
        }
        EXPECT_EQ(info.sequence, 1U);
        EXPECT_EQ(info.payload_bytes, static_cast<std::uint32_t>(scenario.built.trainable.size()));
    }
    EXPECT_OK(cluster.coordinator.end_session());
    cluster.stop_and_expect_clean_workers();
    return outcome;
}

// Training that is interrupted after `first_batches` micro batches: the image is committed to
// flash, the device reboots (a new CheckpointManager scans the flash, a new runtime is
// initialised on what it loads) and trains the rest.
auto train_with_reboot(const Scenario& scenario, std::size_t first_batches, const std::string& what) -> Outcome
{
    Outcome outcome;
    const auto& factory = scenario.built.trainable;
    const auto fingerprint = edgeist::model_fingerprint(model_span(scenario.built));
    const std::size_t sectors = std::max<std::size_t>(16U, 2U * ((factory.size() + 2U * edgeist::kCheckpointHeaderBytes + 255U) / 256U));
    edgeist::SimulatedFlashDriver flash(sectors * 256U, 256U, 16U);
    std::vector<float> before_reboot;
    {
        edgeist::CheckpointManager checkpoints(flash, ConstByteSpan(factory.data(), factory.size()), fingerprint);
        EXPECT_OK(checkpoints.init());
        std::vector<std::byte> image(factory.size());
        edgeist::CheckpointInfo info;
        EXPECT_OK(checkpoints.load_latest(ByteSpan(image.data(), image.size()), &info));
        EXPECT_TRUE(info.source == edgeist::CheckpointSource::Factory);
        Device device(scenario, image);
        device.train(0U, first_batches, outcome.losses);
        EXPECT_OK(checkpoints.commit(ConstByteSpan(device.image.data(), device.image.size()), &info));
        EXPECT_EQ(info.sequence, 1U);
        // A checkpoint is the trainable image: nothing of the model image, no state.
        EXPECT_EQ(info.payload_bytes, static_cast<std::uint32_t>(factory.size()));
        before_reboot = device.infer(1U);
    }
    edgeist::CheckpointManager checkpoints(flash, ConstByteSpan(factory.data(), factory.size()), fingerprint);
    EXPECT_OK(checkpoints.init());
    std::vector<std::byte> image(factory.size());
    edgeist::CheckpointInfo info;
    EXPECT_OK(checkpoints.load_latest(ByteSpan(image.data(), image.size()), &info));
    EXPECT_TRUE(info.source != edgeist::CheckpointSource::Factory);
    EXPECT_EQ(info.sequence, 1U);
    Device device(scenario, image);
    expect_same_bits(device.infer(1U), before_reboot, what + ": inference after the reboot");
    device.train(first_batches, scenario.batches().size(), outcome.losses);
    outcome.image = device.image;
    outcome.output = device.infer(0U);
    return outcome;
}
#endif

// --- The float32 networks ----------------------------------------------------------------------

struct FloatNetwork {
    const char* name;
    std::function<std::vector<LayerSpec>()> spec;
    edgeist::LossKind loss;
    bool scaled_convolutions;
};

auto float_networks() -> const std::vector<FloatNetwork>&
{
    static const std::vector<FloatNetwork> networks {
        { "mbv1", mbv1_spec, edgeist::LossKind::CrossEntropy, true },
        { "mbv2", mbv2_spec, edgeist::LossKind::CrossEntropy, true },
        { "lstm_cls", lstm_cls_spec, edgeist::LossKind::CrossEntropy, false },
        { "gru_cls", gru_cls_spec, edgeist::LossKind::SoftmaxCrossEntropy, false },
        { "stack", stack_spec, edgeist::LossKind::CrossEntropy, false },
        { "skip_gru", skip_gru_spec, edgeist::LossKind::CrossEntropy, false },
    };
    return networks;
}

auto build_float(const FloatNetwork& network, const GoldenMap& golden) -> BuiltModel
{
    auto spec = network.spec();
    if (network.scaled_convolutions) {
        scale_conv_weights(spec, static_cast<float>(require_key(golden, "conv_weight_factor").at(0)));
    }
    return build_model(spec);
}

auto float_inputs(const BuiltModel& built, const GoldenMap& golden, std::size_t count) -> std::vector<std::vector<float>>
{
    const auto factor = static_cast<float>(require_key(golden, "input_factor").at(0));
    std::vector<std::vector<float>> inputs;
    for (std::size_t sample = 0; sample < count; ++sample) {
        auto input = exact_inputs(built.input_elements, sample);
        for (auto& value : input) {
            value *= factor;
        }
        inputs.push_back(std::move(input));
    }
    return inputs;
}

#if EDGEIST_ENABLE_TRAINING
auto one_hot_targets(const BuiltModel& built, std::size_t count) -> std::vector<std::vector<float>>
{
    std::vector<std::vector<float>> targets;
    for (std::size_t sample = 0; sample < count; ++sample) {
        targets.push_back(exact_targets(built.output_elements, sample, TargetMode::OneHot));
    }
    return targets;
}

// The training runs of the golden module (RUNS): key, mode, optimizer and what else the run sets.
struct FloatRun {
    const char* network;
    const char* key;
    edgeist::OptimizerKind optimizer;
    edgeist::RuntimeMode mode { edgeist::RuntimeMode::FullTraining };
    std::uint32_t frozen_prefix { 0 };
    std::uint32_t window { 0 };
    float clip_norm { 0.0F };
};

auto float_runs() -> const std::vector<FloatRun>&
{
    using edgeist::OptimizerKind;
    using edgeist::RuntimeMode;
    static const std::vector<FloatRun> runs {
        { "mbv1", "sgd", OptimizerKind::Sgd },
        { "mbv1", "adam", OptimizerKind::Adam },
        { "mbv2", "sgd", OptimizerKind::Sgd },
        { "mbv2", "momentum", OptimizerKind::Momentum },
        { "lstm_cls", "head_sgd", OptimizerKind::Sgd, RuntimeMode::LastLayerTraining },
        { "lstm_cls", "bptt_sgd", OptimizerKind::Sgd, RuntimeMode::FullTraining, 0, kSteps },
        { "lstm_cls", "bptt_adam_clip", OptimizerKind::Adam, RuntimeMode::FullTraining, 0, kSteps, 0.05F },
        { "gru_cls", "tbptt_sgd", OptimizerKind::Sgd, RuntimeMode::FullTraining, 0, 3 },
        { "gru_cls", "bptt_adam_uneven", OptimizerKind::Adam, RuntimeMode::FullTraining, 0, kSteps },
        { "stack", "bptt_sgd", OptimizerKind::Sgd, RuntimeMode::FullTraining, 0, kSteps },
        { "stack", "prefix_momentum", OptimizerKind::Momentum, RuntimeMode::FrozenLayerTraining, 1, 4 },
        { "skip_gru", "bptt_sgd", OptimizerKind::Sgd, RuntimeMode::FullTraining, 0, kSteps },
        { "skip_gru", "bptt_adam", OptimizerKind::Adam, RuntimeMode::FullTraining, 0, kSteps },
    };
    return runs;
}

auto network_of(const FloatRun& run) -> const FloatNetwork&
{
    for (const auto& network : float_networks()) {
        if (std::string(network.name) == run.network) {
            return network;
        }
    }
    fail("the run names a network", __FILE__, __LINE__, run.network);
    return float_networks().front();
}

auto float_scenario(const FloatRun& run) -> Scenario
{
    const auto& network = network_of(run);
    const auto golden = run_python_case(std::string("e2e_") + network.name + "_fp32");
    const std::string key = run.key;
    Scenario scenario;
    scenario.name = std::string(network.name) + " fp32 " + key;
    scenario.built = build_float(network, golden);
    scenario.config.mode = run.mode;
    scenario.config.frozen_prefix_layers = run.frozen_prefix;
    scenario.config.optimizer = run.optimizer;
    scenario.config.loss = network.loss;
    scenario.config.learning_rate = static_cast<float>(require_key(golden, key + "_learning_rate").at(0));
    scenario.config.micro_batch_size = kBatch;
    scenario.config.bptt_window = run.window;
    scenario.config.gradient_clip_norm = run.clip_norm;
    const auto count = static_cast<std::size_t>(require_key(golden, key + "_samples").at(0));
    scenario.inputs = float_inputs(scenario.built, golden, count);
    scenario.targets = one_hot_targets(scenario.built, count);
    return scenario;
}

constexpr double kTrainingTolerance = 2.0e-6;
#endif

// Golden tolerances (also kTrainingTolerance above). The reference computes in float64; the
// runtime in float32, through up to thirteen convolutions and three optimizer steps. The
// largest differences measured are 1.2e-6 for a layer output (of values up to 15) and
// 2.4e-7 for a loss, a parameter or an output after training.
constexpr double kTraceTolerance = 5.0e-6;

void test_float_inference_matches_the_golden_model_on_one_runtime_and_on_partitions()
{
    for (const auto& network : float_networks()) {
        const std::string name = std::string(network.name) + " fp32";
        const auto golden = run_python_case(std::string("e2e_") + network.name + "_fp32");
        const auto built = build_float(network, golden);
        edgeist::TrainingConfig config;
        config.mode = edgeist::RuntimeMode::InferenceOnly;
        const auto& trace = require_key(golden, "trace");
        const auto& outputs = require_key(golden, "output");
        const std::size_t samples = outputs.size() / built.output_elements;
        EXPECT_EQ(samples, 2U);
        const auto inputs = float_inputs(built, golden, samples);
        std::vector<float> all_traces;
        std::vector<float> all_outputs;
        Scenario scenario;
        scenario.built = built;
        scenario.config = config;
        for (std::size_t sample = 0; sample < samples; ++sample) {
            const auto run = run_model(built, config, inputs[sample]);
            EXPECT_OK(run.status);
            all_traces.insert(all_traces.end(), run.trace.begin(), run.trace.end());
            all_outputs.insert(all_outputs.end(), run.output.begin(), run.output.end());
            for (const auto& starts : partition_splits(built)) {
                auto nodes = make_nodes(scenario, starts);
                expect_same_bits(chain_inference(nodes, inputs[sample]), run.output,
                    name + " sample " + std::to_string(sample) + " over " + std::to_string(starts.size()) + " partitions, second at layer " + std::to_string(starts[1]));
            }
        }
        expect_vector_near(all_traces, trace, kTraceTolerance, name + " layer outputs");
        expect_vector_near(all_outputs, outputs, kTraceTolerance, name + " output");
    }
}

#if EDGEIST_ENABLE_TRAINING
void test_float_training_matches_the_golden_model_and_partitions_match_one_runtime()
{
    for (const auto& run : float_runs()) {
        const auto scenario = float_scenario(run);
        const auto golden = run_python_case(std::string("e2e_") + run.network + "_fp32");
        const std::string key = run.key;
        const auto single = train_single(scenario);
        expect_vector_near(single.losses, require_key(golden, key + "_losses"), kTrainingTolerance, scenario.name + " losses");
        expect_vector_near(decode_trainable(single.image, DataEncodingId::Float32), require_key(golden, key + "_final_trainable"), kTrainingTolerance,
            scenario.name + " parameters");
        expect_vector_near(single.output, require_key(golden, key + "_final_output"), kTrainingTolerance, scenario.name + " output after training");
        EXPECT_TRUE(single.image != scenario.built.trainable);
        for (const auto& starts : partition_splits(scenario.built)) {
            expect_same_outcome(train_partitioned(scenario, starts), single,
                scenario.name + " over " + std::to_string(starts.size()) + " partitions, second at layer " + std::to_string(starts[1]));
        }
    }
}

void test_float_training_over_the_loopback_cluster()
{
    for (const auto& run : float_runs()) {
        const auto scenario = float_scenario(run);
        const auto single = train_single(scenario);
        for (const auto& starts : cluster_splits(scenario.built)) {
            const std::string what = scenario.name + " on " + std::to_string(starts.size()) + " loopback nodes";
            LoopbackLinks links(starts.size());
            expect_same_outcome(train_cluster(scenario, starts, links.transports(), what), single, what);
        }
    }
}

void test_float_training_continues_after_a_checkpoint_and_a_reboot()
{
    for (const auto& run : float_runs()) {
        if (run.optimizer != edgeist::OptimizerKind::Sgd) {
            continue; // the optimizer state is not part of a checkpoint (tests/test_optimizer_steps.cpp)
        }
        const auto scenario = float_scenario(run);
        const auto single = train_single(scenario);
        for (std::size_t first = 1; first < scenario.batches().size(); ++first) {
            const std::string what = scenario.name + ", reboot after " + std::to_string(first) + " micro batches";
            expect_same_outcome(train_with_reboot(scenario, first, what), single, what);
        }
    }
}
#endif

// --- The int8 networks ------------------------------------------------------------------------------

struct QuantNetwork {
    const char* name;
    std::function<std::vector<LayerSpec>()> spec;
    std::size_t head; // the Linear layer
};

auto quant_networks() -> const std::vector<QuantNetwork>&
{
    static const std::vector<QuantNetwork> networks { { "mbv1", mbv1_spec, 7U }, { "mbv2", mbv2_spec, 15U } };
    return networks;
}

struct QuantModel {
    BuiltModel built;
    std::vector<TensorQuant> tensors; // tensor 0 is the model input
    std::vector<std::size_t> layer_elements;
};

// The network in int8 with the quantisation parameters of the golden case. `frozen`: the
// convolutions lie in the model image and the trainable image is the head alone.
auto build_quant(const QuantNetwork& network, const GoldenMap& golden, bool frozen = true) -> QuantModel
{
    auto spec = network.spec();
    scale_conv_weights(spec, static_cast<float>(require_key(golden, "conv_weight_factor").at(0)));
    if (frozen) {
        for (auto& layer : spec) {
            if (layer.kind == LayerSpec::Kind::Conv2d) {
                layer = layer.as_frozen();
            }
        }
    }
    QuantModel model;
    BuildOptions options;
    options.encoding = DataEncodingId::Int8;
    model.tensors = apply_golden_quant(spec, options, require_key(golden, "quant"), require_key(golden, "wscales"));
    model.built = build_model(spec, options);
    for (const auto& layer : parse_built(model.built).layers) {
        std::size_t elements = 0;
        EXPECT_OK(layer.output_elements(elements));
        model.layer_elements.push_back(elements);
    }
    return model;
}

auto int8_config() -> edgeist::TrainingConfig
{
    edgeist::TrainingConfig config;
    config.mode = edgeist::RuntimeMode::InferenceOnly;
    config.inference_data_type = edgeist::NumericDataType::Int8;
    config.training_data_type = edgeist::NumericDataType::Int8;
    return config;
}

auto pixel_samples(const QuantModel& model, const GoldenMap& golden) -> std::vector<std::vector<std::uint8_t>>
{
    const auto& values = require_key(golden, "pixels");
    const std::size_t n = model.built.input_elements;
    std::vector<std::vector<std::uint8_t>> samples;
    for (std::size_t start = 0; start + n <= values.size(); start += n) {
        std::vector<std::uint8_t> pixels(n);
        for (std::size_t i = 0; i < n; ++i) {
            pixels[i] = static_cast<std::uint8_t>(values[start + i]);
        }
        samples.push_back(std::move(pixels));
    }
    return samples;
}

// The float values that the pixels stand for: pixel * input scale.
auto as_floats(const std::vector<std::uint8_t>& pixels, float input_scale) -> std::vector<float>
{
    std::vector<float> values(pixels.size());
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        values[i] = static_cast<float>(pixels[i]) * input_scale;
    }
    return values;
}

void test_int8_inference_matches_the_golden_model_value_by_value()
{
    for (const auto& network : quant_networks()) {
        const std::string name = std::string(network.name) + " int8";
        const auto golden = run_python_case(std::string("e2e_") + network.name + "_int8");
        const auto model = build_quant(network, golden);
        const auto pixels = pixel_samples(model, golden);
        const auto& trace_q = require_key(golden, "trace");
        const auto& outputs = require_key(golden, "output");
        EXPECT_EQ(model.tensors[0].zero_point, -128);
        std::size_t per_sample = 0;
        for (const auto elements : model.layer_elements) {
            per_sample += elements;
        }
        const std::size_t samples = outputs.size() / model.built.output_elements;
        EXPECT_EQ(samples, 3U);
        EXPECT_EQ(trace_q.size(), samples * per_sample);
        // The frozen convolutions are read in place: the trainable image is the head alone.
        const auto info = parse_built(model.built);
        const auto& head = info.layers[network.head];
        EXPECT_EQ(model.built.trainable.size(), head.weights_trainable + head.bias_trainable * sizeof(float));
        Scenario scenario;
        scenario.built = model.built;
        scenario.config = int8_config();
        for (std::size_t sample = 0; sample < samples && (sample + 1U) * per_sample <= trace_q.size(); ++sample) {
            const std::string what = name + " sample " + std::to_string(sample);
            // Every layer output is the golden int8 value, decoded with the scale and zero point of its tensor.
            std::vector<float> expected;
            std::size_t cursor = sample * per_sample;
            for (std::size_t layer = 0; layer < model.layer_elements.size(); ++layer) {
                const auto& quant = model.tensors[layer + 1U];
                for (std::size_t i = 0; i < model.layer_elements[layer]; ++i) {
                    expected.push_back(static_cast<float>(static_cast<int>(trace_q[cursor++]) - quant.zero_point) * quant.scale);
                }
            }
            const auto from_pixels = run_model(model.built, scenario.config, {}, &pixels[sample]);
            EXPECT_OK(from_pixels.status);
            expect_same_bits(from_pixels.trace, expected, what + ": layer outputs from pixels");
            expect_vector_near(from_pixels.output,
                std::vector<double>(outputs.begin() + static_cast<std::ptrdiff_t>(sample * model.built.output_elements),
                    outputs.begin() + static_cast<std::ptrdiff_t>((sample + 1U) * model.built.output_elements)),
                1.0e-7, what + ": output");
            // inference() on pixel * input scale is the same computation, and so is every chain of partitions.
            const auto input = as_floats(pixels[sample], model.tensors[0].scale);
            const auto from_floats = run_model(model.built, scenario.config, input);
            EXPECT_OK(from_floats.status);
            expect_same_bits(from_floats.trace, from_pixels.trace, what + ": layer outputs from floats");
            for (const auto& starts : partition_splits(model.built)) {
                auto nodes = make_nodes(scenario, starts);
                expect_same_bits(chain_inference(nodes, input), from_pixels.output,
                    what + " over " + std::to_string(starts.size()) + " partitions, second at layer " + std::to_string(starts[1]));
            }
        }
        // The same network with the convolutions in the trainable image computes the same values.
        const auto unfrozen = build_quant(network, golden, false);
        EXPECT_TRUE(unfrozen.built.trainable.size() > model.built.trainable.size());
        expect_same_bits(run_model(unfrozen.built, scenario.config, {}, &pixels[0]).trace, run_model(model.built, scenario.config, {}, &pixels[0]).trace,
            name + ": frozen and trainable placement");
    }
}

#if EDGEIST_ENABLE_TRAINING
struct QuantRun {
    const char* network;
    const char* key;
    edgeist::OptimizerKind optimizer;
};

auto quant_runs() -> const std::vector<QuantRun>&
{
    static const std::vector<QuantRun> runs { { "mbv1", "sgd", edgeist::OptimizerKind::Sgd }, { "mbv1", "adam", edgeist::OptimizerKind::Adam },
        { "mbv2", "sgd", edgeist::OptimizerKind::Sgd }, { "mbv2", "momentum", edgeist::OptimizerKind::Momentum } };
    return runs;
}

auto quant_network_of(const QuantRun& run) -> const QuantNetwork&
{
    for (const auto& network : quant_networks()) {
        if (std::string(network.name) == run.network) {
            return network;
        }
    }
    fail("the run names a network", __FILE__, __LINE__, run.network);
    return quant_networks().front();
}

// Head training from pixels: LastLayerTraining in int8, the cross-entropy on the Softmax output.
auto quant_scenario(const QuantRun& run, QuantModel* model_out = nullptr) -> Scenario
{
    const auto& network = quant_network_of(run);
    const auto golden = run_python_case(std::string("e2e_") + network.name + "_int8");
    const auto model = build_quant(network, golden);
    Scenario scenario;
    scenario.name = std::string(network.name) + " int8 " + run.key;
    scenario.built = model.built;
    scenario.encoding = DataEncodingId::Int8;
    scenario.config = int8_config();
    scenario.config.mode = edgeist::RuntimeMode::LastLayerTraining;
    scenario.config.optimizer = run.optimizer;
    scenario.config.loss = edgeist::LossKind::CrossEntropy;
    scenario.config.learning_rate = static_cast<float>(require_key(golden, std::string(run.key) + "_learning_rate").at(0));
    scenario.config.micro_batch_size = kBatch;
    scenario.pixels = pixel_samples(model, golden);
    EXPECT_EQ(scenario.pixels.size(), static_cast<std::size_t>(require_key(golden, "samples").at(0)));
    for (const auto& pixels : scenario.pixels) {
        scenario.inputs.push_back(as_floats(pixels, model.tensors[0].scale));
    }
    scenario.targets = one_hot_targets(scenario.built, scenario.pixels.size());
    if (model_out != nullptr) {
        *model_out = model;
    }
    return scenario;
}

void test_int8_head_training_from_pixels_matches_the_golden_model_and_partitions()
{
    for (const auto& run : quant_runs()) {
        QuantModel model;
        const auto scenario = quant_scenario(run, &model);
        const auto& network = quant_network_of(run);
        const auto golden = run_python_case(std::string("e2e_") + network.name + "_int8");
        const std::string key = run.key;
        const auto single = train_single(scenario);

        // The int8 weights of the head are the golden ones, value by value; its float32 bias and
        // the losses agree as far as the C library allows (Adam calls pow()).
        const auto info = parse_built(scenario.built);
        const auto& head = info.layers[network.head];
        const auto& weights_q = require_key(golden, key + "_head_weights_q");
        EXPECT_EQ(static_cast<std::size_t>(head.weights_trainable), weights_q.size());
        bool moved = false;
        for (std::size_t i = 0; i < head.weights_trainable && i < weights_q.size(); ++i) {
            const auto trained = static_cast<int>(static_cast<std::int8_t>(single.image.at(head.offsets.weightsTrainableOffset + i)));
            if (trained != static_cast<int>(weights_q[i])) {
                fail("trained int8 weight equals the golden model", __FILE__, __LINE__,
                    scenario.name + " weight " + std::to_string(i) + ": " + std::to_string(trained) + " vs " + std::to_string(weights_q[i]));
            }
            moved = moved || single.image[head.offsets.weightsTrainableOffset + i] != scenario.built.trainable[head.offsets.weightsTrainableOffset + i];
        }
        EXPECT_TRUE(moved);
        std::vector<float> bias(head.bias_trainable);
        std::memcpy(bias.data(), single.image.data() + head.offsets.biasTrainableOffset, bias.size() * sizeof(float));
        expect_vector_near(bias, require_key(golden, key + "_head_bias"), run.optimizer == edgeist::OptimizerKind::Adam ? 1.0e-6 : 1.0e-8,
            scenario.name + " bias");
        expect_vector_near(single.losses, require_key(golden, key + "_losses"), 1.0e-5, scenario.name + " losses");
        const auto& output_q = require_key(golden, key + "_final_output_q");
        const auto& out_quant = model.tensors.back();
        EXPECT_EQ(single.output.size(), output_q.size());
        for (std::size_t i = 0; i < single.output.size() && i < output_q.size(); ++i) {
            EXPECT_EQ(single.output[i], static_cast<float>(static_cast<int>(output_q[i]) - out_quant.zero_point) * out_quant.scale);
        }

        // train_sample() on pixel * input scale is train_sample_u8(), bit for bit.
        auto floats = scenario;
        floats.pixels.clear();
        expect_same_outcome(train_single(floats), single, scenario.name + ": train_sample() on the float samples");
        // Partitions take the float samples; every cut gives the same bits.
        for (const auto& starts : partition_splits(scenario.built)) {
            expect_same_outcome(train_partitioned(scenario, starts), single,
                scenario.name + " over " + std::to_string(starts.size()) + " partitions, second at layer " + std::to_string(starts[1]));
        }
    }
}

void test_int8_head_training_over_the_loopback_cluster()
{
    for (const auto& run : quant_runs()) {
        const auto scenario = quant_scenario(run);
        const auto single = train_single(scenario);
        for (const auto& starts : cluster_splits(scenario.built)) {
            const std::string what = scenario.name + " on " + std::to_string(starts.size()) + " loopback nodes";
            LoopbackLinks links(starts.size());
            expect_same_outcome(train_cluster(scenario, starts, links.transports(), what), single, what);
        }
    }
}

void test_int8_head_training_continues_after_a_checkpoint_and_a_reboot()
{
    for (const auto& run : quant_runs()) {
        if (run.optimizer != edgeist::OptimizerKind::Sgd) {
            continue;
        }
        const auto scenario = quant_scenario(run);
        const auto single = train_single(scenario);
        for (std::size_t first = 1; first < scenario.batches().size(); ++first) {
            const std::string what = scenario.name + ", reboot after " + std::to_string(first) + " micro batches";
            expect_same_outcome(train_with_reboot(scenario, first, what), single, what);
        }
    }
}

// --- The cluster over TCP ----------------------------------------------------------------------

#if EDGEIST_TEST_HAS_POSIX_TCP
void test_training_over_tcp_matches_one_device()
{
    // An int8 MobileNetV2 whose head is trained, on two and three nodes ...
    {
        const auto scenario = quant_scenario(quant_runs()[2]);
        EXPECT_TRUE(scenario.name == "mbv2 int8 sgd");
        const auto single = train_single(scenario);
        for (const auto& starts : cluster_splits(scenario.built)) {
            const std::string what = scenario.name + " on " + std::to_string(starts.size()) + " nodes over TCP";
            TcpLinks links(starts.size());
            expect_same_outcome(train_cluster(scenario, starts, links.transports(), what), single, what);
        }
    }
    // ... and an LSTM classifier trained through time with Adam and gradient clipping: the norm
    // of the gradient is formed over the nodes (GradientNorm), the step is applied with Update.
    for (const auto& run : float_runs()) {
        if (std::string(run.network) != "lstm_cls" || std::string(run.key) != "bptt_adam_clip") {
            continue;
        }
        const auto scenario = float_scenario(run);
        const auto single = train_single(scenario);
        for (const auto& starts : cluster_splits(scenario.built)) {
            const std::string what = scenario.name + " on " + std::to_string(starts.size()) + " nodes over TCP";
            TcpLinks links(starts.size());
            expect_same_outcome(train_cluster(scenario, starts, links.transports(), what), single, what);
        }
    }
}
#endif

// --- What a checkpoint holds for these models -------------------------------------------------------

void test_checkpoints_hold_the_trainable_image_of_the_new_models_and_nothing_else()
{
    // The int8 MobileNetV1 with frozen convolutions: 24 int8 weights and 3 float32 bias values.
    const auto scenario = quant_scenario(quant_runs()[0]);
    const auto& factory = scenario.built.trainable;
    EXPECT_EQ(factory.size(), 24U + 3U * sizeof(float));
    const auto fingerprint = edgeist::model_fingerprint(model_span(scenario.built));
    edgeist::SimulatedFlashDriver flash(16U * 256U, 256U, 16U);
    edgeist::CheckpointManager checkpoints(flash, ConstByteSpan(factory.data(), factory.size()), fingerprint);
    EXPECT_OK(checkpoints.init());
    Device device(scenario, factory);
    std::vector<float> losses;
    device.train(0U, 1U, losses);
    edgeist::CheckpointInfo info;
    EXPECT_OK(checkpoints.commit(ConstByteSpan(device.image.data(), device.image.size()), &info));
    EXPECT_EQ(info.payload_bytes, 36U);
    const auto first = device.image;

    // A power cut in the middle of the next commit leaves the first checkpoint in place.
    device.train(1U, 2U, losses);
    EXPECT_TRUE(device.image != first);
    flash.arm_power_loss(40U);
    EXPECT_TRUE(!checkpoints.commit(ConstByteSpan(device.image.data(), device.image.size())).ok());
    flash.power_cycle();
    {
        edgeist::CheckpointManager rebooted(flash, ConstByteSpan(factory.data(), factory.size()), fingerprint);
        EXPECT_OK(rebooted.init());
        std::vector<std::byte> image(factory.size());
        EXPECT_OK(rebooted.load_latest(ByteSpan(image.data(), image.size()), &info));
        EXPECT_EQ(info.sequence, 1U);
        EXPECT_TRUE(image == first);
    }

    // The fingerprint covers the model image with its frozen weights and its scales: a model
    // that differs in one frozen weight, or in one weight scale, does not load this checkpoint.
    const auto& network = quant_networks()[0];
    const auto golden = run_python_case("e2e_mbv1_int8");
    const auto layers = parse_built(scenario.built).layers;
    for (const bool change_scale : { false, true }) {
        auto other = build_quant(network, golden).built;
        EXPECT_TRUE(other.model == scenario.built.model);
        const auto& stem = layers[0];
        const std::size_t position = change_scale ? stem.file_offset + stem.weight_scales_offset + 1U : stem.file_offset + stem.offsets.weightsFrozenOffset + 5U;
        other.model.at(position) ^= std::byte { 0x04 };
        EXPECT_OK(edgeist::validate_model(model_span(other), trainable_span(other)));
        edgeist::CheckpointManager foreign(flash, ConstByteSpan(factory.data(), factory.size()), edgeist::model_fingerprint(model_span(other)));
        EXPECT_OK(foreign.init());
        std::vector<std::byte> image(factory.size());
        EXPECT_OK(foreign.load_latest(ByteSpan(image.data(), image.size()), &info));
        EXPECT_TRUE(info.source == edgeist::CheckpointSource::Factory);
        EXPECT_TRUE(image == factory);
    }

    // The state of a recurrent layer is not part of a checkpoint either: with KeepAcrossCalls, the
    // first call after a reboot starts from zero like the first call of any new runtime.
    for (const auto& run : float_runs()) {
        if (std::string(run.key) != "head_sgd") {
            continue;
        }
        auto keep = float_scenario(run);
        keep.config.recurrent_state_mode = edgeist::RecurrentStateMode::KeepAcrossCalls;
        const auto& image = keep.built.trainable;
        edgeist::SimulatedFlashDriver recurrent_flash(64U * 256U, 256U, 16U);
        const auto recurrent_fingerprint = edgeist::model_fingerprint(model_span(keep.built));
        edgeist::CheckpointManager manager(recurrent_flash, ConstByteSpan(image.data(), image.size()), recurrent_fingerprint);
        EXPECT_OK(manager.init());
        Device running(keep, image);
        const auto first_call = running.infer(0U);
        const auto second_call = running.infer(0U);
        EXPECT_TRUE(first_call != second_call); // the state was carried over
        EXPECT_OK(manager.commit(ConstByteSpan(running.image.data(), running.image.size()), &info));
        EXPECT_EQ(info.payload_bytes, static_cast<std::uint32_t>(image.size()));
        edgeist::CheckpointManager rebooted(recurrent_flash, ConstByteSpan(image.data(), image.size()), recurrent_fingerprint);
        EXPECT_OK(rebooted.init());
        std::vector<std::byte> loaded(image.size());
        EXPECT_OK(rebooted.load_latest(ByteSpan(loaded.data(), loaded.size())));
        Device after(keep, loaded);
        expect_same_bits(after.infer(0U), first_call, "the first call after a reboot starts from a zero state");
    }
}
#endif

// A cut inside an inverted residual block is not a partition boundary.
void test_the_skip_connections_limit_the_cuts()
{
    const auto golden = run_python_case("e2e_mbv2_fp32");
    const auto built = build_float(float_networks()[1], golden);
    const std::vector<std::uint32_t> expected { 1, 5, 6, 7, 8, 12, 13, 14, 15, 16 };
    EXPECT_TRUE(all_valid_cuts(built) == expected);
    edgeist::TrainingConfig config;
    for (const std::uint32_t inside : { 2U, 3U, 4U, 9U, 10U, 11U }) {
        std::vector<std::byte> trainable = built.trainable;
        std::vector<std::byte> scratch(1U << 18U);
        edgeist::ScratchArena arena { ByteSpan(scratch.data(), scratch.size()) };
        edgeist::SramStorage storage { ByteSpan(trainable.data(), trainable.size()) };
        edgeist::ModelRuntime runtime;
        EXPECT_CODE(runtime.init(edgeist::ModelView { model_span(built), trainable_span(built) }, storage, arena, config,
                        edgeist::PartitionConfig { inside, edgeist::kPartitionEnd }),
            ErrorCode::InvalidArgument);
    }
}

} // namespace

int main()
{
    RUN_TEST(test_float_inference_matches_the_golden_model_on_one_runtime_and_on_partitions);
    RUN_TEST(test_int8_inference_matches_the_golden_model_value_by_value);
    RUN_TEST(test_the_skip_connections_limit_the_cuts);
#if EDGEIST_ENABLE_TRAINING
    RUN_TEST(test_float_training_matches_the_golden_model_and_partitions_match_one_runtime);
    RUN_TEST(test_float_training_over_the_loopback_cluster);
    RUN_TEST(test_float_training_continues_after_a_checkpoint_and_a_reboot);
    RUN_TEST(test_int8_head_training_from_pixels_matches_the_golden_model_and_partitions);
    RUN_TEST(test_int8_head_training_over_the_loopback_cluster);
    RUN_TEST(test_int8_head_training_continues_after_a_checkpoint_and_a_reboot);
#if EDGEIST_TEST_HAS_POSIX_TCP
    RUN_TEST(test_training_over_tcp_matches_one_device);
#endif
    RUN_TEST(test_checkpoints_hold_the_trainable_image_of_the_new_models_and_nothing_else);
#endif
    return testsupport::finish("Edgeist end-to-end");
}
