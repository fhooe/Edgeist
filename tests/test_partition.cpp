// F5 (runtime part): a model split into contiguous layer ranges must compute exactly
// what a single ModelRuntime computes. No transport is involved here; the partitions
// live in one process and hand activations and gradients to each other directly.
#include "test_support.hpp"

#include <memory>

namespace {

using namespace testsupport;
using edgeist::ConstSpan;
using edgeist::ErrorCode;
using edgeist::ForwardMode;
using edgeist::PartitionConfig;
using edgeist::Span;

const std::vector<LayerSpec> kMlp { linear(6, 8), relu(8), linear(8, 6), relu(6), linear(6, 4), softmax(4) };
const std::vector<LayerSpec> kConv { conv2d(1, 2, 6, 6, 3, 0, 1), relu(32), maxpool2d(2, 4, 4, 2, 2), flatten(8), linear(8, 3), softmax(3) };
const std::vector<LayerSpec> kDropoutMlp { linear(6, 8), relu(8), dropout(8, 0.25F), linear(8, 6), relu(6), dropout(6, 0.5F), linear(6, 4), softmax(4) };

using Partitions = std::vector<std::unique_ptr<LocalPartition>>;

auto make_local_partitions(const BuiltModel& built, const edgeist::TrainingConfig& config, const std::vector<std::uint32_t>& starts) -> Partitions
{
    Partitions nodes;
    for (const auto& partition : make_partitions(starts)) {
        nodes.push_back(std::make_unique<LocalPartition>(built, config, partition));
    }
    return nodes;
}

auto chain_inference(Partitions& nodes, const std::vector<float>& input) -> std::vector<float>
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
// Same loop as run_single_device_training(), with the layers spread over partitions.
auto run_partitioned_training(const TrainSetup& setup, const std::vector<std::uint32_t>& starts, bool hand_over_rng = true) -> TrainResult
{
    TrainResult result;
    const auto built = build_model(setup.spec, setup.encoding);
    const auto config = make_training_config(setup);
    auto nodes = make_local_partitions(built, config, starts);
    std::uint32_t rng_state = config.deterministic_seed;

    for (std::size_t start = 0; start < setup.samples; start += setup.batch) {
        const auto count = std::min<std::size_t>(setup.batch, setup.samples - start);
        for (auto& node : nodes) {
            EXPECT_OK(node->runtime.begin_micro_batch());
        }
        for (std::size_t s = start; s < start + count; ++s) {
            std::vector<float> activation = exact_inputs(built.input_elements, s);
            const auto target = exact_targets(built.output_elements, s, setup.targets);
            for (auto& node : nodes) {
                if (hand_over_rng) {
                    node->runtime.set_dropout_rng_state(rng_state);
                }
                std::vector<float> next(node->runtime.partition_output_elements(), 0.0F);
                EXPECT_OK(node->runtime.forward_partition(ConstSpan<float>(activation.data(), activation.size()),
                    Span<float>(next.data(), next.size()), ForwardMode::Training));
                rng_state = node->runtime.dropout_rng_state();
                activation = std::move(next);
            }
            float loss = 0.0F;
            std::vector<float> grad(nodes.back()->runtime.partition_input_elements(), 0.0F);
            EXPECT_OK(nodes.back()->runtime.loss_backward_partition(ConstSpan<float>(target.data(), target.size()),
                Span<float>(grad.data(), grad.size()), &loss));
            result.losses.push_back(loss);
            for (std::size_t k = nodes.size() - 1U; k-- > 0;) {
                std::vector<float> next(nodes[k]->runtime.partition_input_elements(), 0.0F);
                EXPECT_OK(nodes[k]->runtime.backward_partition(ConstSpan<float>(grad.data(), grad.size()), Span<float>(next.data(), next.size())));
                grad = std::move(next);
            }
        }
        for (auto& node : nodes) {
            EXPECT_OK(node->runtime.apply_updates(static_cast<std::uint32_t>(count)));
        }
    }

    // Every partition trained only its own layers; the complete model is the union.
    edgeist::ModelInfo info;
    EXPECT_OK(edgeist::validate_model(edgeist::ConstByteSpan(built.model.data(), built.model.size()),
        edgeist::ConstByteSpan(built.trainable.data(), built.trainable.size()), &info));
    std::vector<std::byte> merged = built.trainable;
    for (auto& node : nodes) {
        copy_partition_parameters(info, node->runtime.partition(), node->trainable, merged);
    }
    result.final_trainable = decode_trainable(merged, setup.encoding);
    result.final_output = chain_inference(nodes, exact_inputs(built.input_elements, 0));
    return result;
}

void expect_partitioned_equals_single(const std::string& name, const TrainSetup& setup, const std::string& golden_case = {})
{
    const auto single = run_single_device_training(setup);
    const std::size_t layer_count = setup.spec.size();
    const std::vector<std::vector<std::uint32_t>> splits {
        { 0, static_cast<std::uint32_t>(layer_count / 2U) },
        { 0, static_cast<std::uint32_t>(layer_count / 3U), static_cast<std::uint32_t>(2U * layer_count / 3U) },
        { 0, 1 },
        { 0, static_cast<std::uint32_t>(layer_count - 1U) },
    };
    for (const auto& starts : splits) {
        const auto tag = name + " split into " + std::to_string(starts.size()) + " at layer " + std::to_string(starts[1]);
        const auto partitioned = run_partitioned_training(setup, starts);
        // Identical float operations in identical order: the results are bit-identical.
        expect_vectors_close(partitioned.losses, single.losses, 0.0, tag + " losses");
        expect_vectors_close(partitioned.final_trainable, single.final_trainable, 0.0, tag + " final trainable");
        expect_vectors_close(partitioned.final_output, single.final_output, 0.0, tag + " final output");
        if (!golden_case.empty()) {
            const auto golden = run_python_case(golden_case);
            expect_vector_near(partitioned.losses, require_key(golden, "losses"), 1.0e-5, tag + " losses vs python");
            expect_vector_near(partitioned.final_trainable, require_key(golden, "final_trainable"), 1.0e-5, tag + " trainable vs python");
            expect_vector_near(partitioned.final_output, require_key(golden, "final_output"), 1.0e-5, tag + " output vs python");
        }
    }
    if (!golden_case.empty()) {
        const auto golden = run_python_case(golden_case);
        expect_vector_near(single.losses, require_key(golden, "losses"), 1.0e-5, name + " single-device losses vs python");
        expect_vector_near(single.final_trainable, require_key(golden, "final_trainable"), 1.0e-5, name + " single-device trainable vs python");
    }
}

auto setup_for(const std::vector<LayerSpec>& spec, edgeist::OptimizerKind optimizer, float learning_rate) -> TrainSetup
{
    TrainSetup setup;
    setup.spec = spec;
    setup.optimizer = optimizer;
    setup.learning_rate = learning_rate;
    setup.batch = 2;
    setup.samples = 8;
    return setup;
}

void test_partitioned_mlp_training_matches_single_device_and_python()
{
    expect_partitioned_equals_single("mlp sgd", setup_for(kMlp, edgeist::OptimizerKind::Sgd, 0.05F), "dist_mlp_sgd");
    expect_partitioned_equals_single("mlp adam", setup_for(kMlp, edgeist::OptimizerKind::Adam, 0.01F), "dist_mlp_adam");
    expect_partitioned_equals_single("mlp momentum", setup_for(kMlp, edgeist::OptimizerKind::Momentum, 0.05F));
}

void test_partitioned_conv_training_matches_single_device_and_python()
{
    expect_partitioned_equals_single("conv sgd", setup_for(kConv, edgeist::OptimizerKind::Sgd, 0.05F), "dist_conv_sgd");
    expect_partitioned_equals_single("conv adam", setup_for(kConv, edgeist::OptimizerKind::Adam, 0.01F), "dist_conv_adam");
}

void test_partitioned_dropout_needs_the_rng_handover()
{
    const auto setup = setup_for(kDropoutMlp, edgeist::OptimizerKind::Sgd, 0.05F);
    expect_partitioned_equals_single("dropout mlp", setup, "dist_dropout_sgd");

    // Without the handover every partition restarts the mask sequence, so the masks
    // (and therefore the losses) differ from the single-device run.
    const auto single = run_single_device_training(setup);
    const auto independent = run_partitioned_training(setup, { 0, 3, 6 }, false);
    bool differs = false;
    for (std::size_t i = 0; i < single.losses.size(); ++i) {
        differs = differs || single.losses[i] != independent.losses[i];
    }
    EXPECT_TRUE(differs);
}

void test_partitioned_training_modes_and_losses()
{
    auto last_layer = setup_for(kMlp, edgeist::OptimizerKind::Sgd, 0.05F);
    last_layer.mode = edgeist::RuntimeMode::LastLayerTraining;
    expect_partitioned_equals_single("mlp last-layer", last_layer);

    auto frozen = setup_for(kMlp, edgeist::OptimizerKind::Adam, 0.01F);
    frozen.mode = edgeist::RuntimeMode::FrozenLayerTraining;
    frozen.frozen_prefix_layers = 2;
    expect_partitioned_equals_single("mlp frozen prefix", frozen);

    // MSE on a Softmax output exercises the Softmax Jacobian on the last partition.
    auto mse = setup_for(kMlp, edgeist::OptimizerKind::Sgd, 0.05F);
    mse.loss = edgeist::LossKind::MeanSquaredError;
    expect_partitioned_equals_single("mlp mse", mse);

    auto logits = setup_for({ linear(6, 8), relu(8), linear(8, 6), relu(6), linear(6, 4) }, edgeist::OptimizerKind::Sgd, 0.05F);
    logits.loss = edgeist::LossKind::SoftmaxCrossEntropy;
    expect_partitioned_equals_single("mlp softmax-ce on logits", logits);
}

void test_partitioned_fp16_training_matches_single_device()
{
    auto setup = setup_for(kMlp, edgeist::OptimizerKind::Sgd, 0.05F);
    setup.encoding = edgeist::DataEncodingId::Float16;
    expect_partitioned_equals_single("mlp fp16", setup);
    // fp16 really is in effect: the result differs from the fp32 run.
    const auto fp16 = run_single_device_training(setup);
    setup.encoding = edgeist::DataEncodingId::Float32;
    const auto fp32 = run_single_device_training(setup);
    bool differs = false;
    for (std::size_t i = 0; i < fp16.final_trainable.size(); ++i) {
        differs = differs || fp16.final_trainable[i] != fp32.final_trainable[i];
    }
    EXPECT_TRUE(differs);
}

void test_partition_training_call_order_is_checked()
{
    const auto built = build_model(kMlp);
    auto setup = setup_for(kMlp, edgeist::OptimizerKind::Sgd, 0.05F);
    auto nodes = make_local_partitions(built, make_training_config(setup), { 0, 2, 4 });
    const auto input = exact_inputs(6, 0);
    const auto target = exact_targets(4, 0, TargetMode::OneHot);
    std::vector<float> a(8), b(6), c(4), g(6);

    // Whole-model entry points are refused on a partial runtime.
    EXPECT_CODE(nodes[0]->runtime.inference(ConstSpan<float>(input.data(), input.size()), Span<float>(c.data(), c.size())), ErrorCode::InvalidArgument);
    EXPECT_CODE(nodes[0]->runtime.train_sample(ConstSpan<float>(input.data(), input.size()), ConstSpan<float>(target.data(), target.size())),
        ErrorCode::InvalidArgument);

    // Backward needs a training forward first.
    EXPECT_CODE(nodes[0]->runtime.backward_partition(ConstSpan<float>(a.data(), a.size()), Span<float>()), ErrorCode::InvalidArgument);
    EXPECT_OK(nodes[0]->runtime.forward_partition(ConstSpan<float>(input.data(), input.size()), Span<float>(a.data(), a.size())));
    EXPECT_CODE(nodes[0]->runtime.backward_partition(ConstSpan<float>(a.data(), a.size()), Span<float>()), ErrorCode::InvalidArgument); // inference forward does not count

    EXPECT_OK(nodes[0]->runtime.forward_partition(ConstSpan<float>(input.data(), input.size()), Span<float>(a.data(), a.size()), ForwardMode::Training));
    // The loss belongs to the partition with the last layer only.
    EXPECT_CODE(nodes[0]->runtime.loss_backward_partition(ConstSpan<float>(target.data(), target.size()), Span<float>()), ErrorCode::InvalidArgument);
    EXPECT_OK(nodes[1]->runtime.forward_partition(ConstSpan<float>(a.data(), a.size()), Span<float>(b.data(), b.size()), ForwardMode::Training));
    EXPECT_OK(nodes[2]->runtime.forward_partition(ConstSpan<float>(b.data(), b.size()), Span<float>(c.data(), c.size()), ForwardMode::Training));
    EXPECT_CODE(nodes[2]->runtime.loss_backward_partition(ConstSpan<float>(target.data(), 2), Span<float>(g.data(), g.size())), ErrorCode::BufferTooSmall);
    // A failed call consumed the pending forward; the sample has to be replayed.
    EXPECT_CODE(nodes[2]->runtime.loss_backward_partition(ConstSpan<float>(target.data(), target.size()), Span<float>(g.data(), g.size())),
        ErrorCode::InvalidArgument);
    EXPECT_OK(nodes[2]->runtime.forward_partition(ConstSpan<float>(b.data(), b.size()), Span<float>(c.data(), c.size()), ForwardMode::Training));
    EXPECT_OK(nodes[2]->runtime.loss_backward_partition(ConstSpan<float>(target.data(), target.size()), Span<float>(g.data(), g.size())));
    EXPECT_CODE(nodes[1]->runtime.backward_partition(ConstSpan<float>(g.data(), 2), Span<float>()), ErrorCode::BufferTooSmall);
    EXPECT_CODE(nodes[2]->runtime.loss_backward_partition(ConstSpan<float>(target.data(), target.size()), Span<float>()), ErrorCode::InvalidArgument);

    // Too-small activation buffers are rejected before anything runs.
    EXPECT_CODE(nodes[0]->runtime.forward_partition(ConstSpan<float>(input.data(), 3), Span<float>(a.data(), a.size()), ForwardMode::Training),
        ErrorCode::BufferTooSmall);
    EXPECT_CODE(nodes[0]->runtime.forward_partition(ConstSpan<float>(input.data(), input.size()), Span<float>(a.data(), 2), ForwardMode::Training),
        ErrorCode::BufferTooSmall);
}
#endif // EDGEIST_ENABLE_TRAINING

void test_partition_config_is_validated()
{
    const auto built = build_model(kMlp);
    edgeist::ModelInfo info;
    EXPECT_OK(edgeist::validate_model(edgeist::ConstByteSpan(built.model.data(), built.model.size()),
        edgeist::ConstByteSpan(built.trainable.data(), built.trainable.size()), &info));

    edgeist::PartitionRange range;
    EXPECT_OK(edgeist::resolve_partition(info, PartitionConfig {}, range));
    EXPECT_TRUE(range.whole_model && range.owns_last_layer);
    EXPECT_EQ(range.first, 0U);
    EXPECT_EQ(range.last, 6U);
    EXPECT_EQ(range.input_elements, 6U);
    EXPECT_EQ(range.output_elements, 4U);

    EXPECT_OK(edgeist::resolve_partition(info, PartitionConfig { 2, 4 }, range));
    EXPECT_TRUE(!range.whole_model && !range.owns_last_layer);
    EXPECT_EQ(range.input_elements, 8U);
    EXPECT_EQ(range.output_elements, 6U);
    EXPECT_OK(edgeist::resolve_partition(info, PartitionConfig { 4, edgeist::kPartitionEnd }, range));
    EXPECT_TRUE(!range.whole_model && range.owns_last_layer);

    EXPECT_CODE(edgeist::resolve_partition(info, PartitionConfig { 3, 3 }, range), ErrorCode::InvalidArgument);
    EXPECT_CODE(edgeist::resolve_partition(info, PartitionConfig { 4, 2 }, range), ErrorCode::InvalidArgument);
    EXPECT_CODE(edgeist::resolve_partition(info, PartitionConfig { 0, 7 }, range), ErrorCode::InvalidArgument);
    EXPECT_CODE(edgeist::resolve_partition(info, PartitionConfig { 6, edgeist::kPartitionEnd }, range), ErrorCode::InvalidArgument);

    std::vector<std::byte> scratch(1U << 16U);
    edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
    auto trainable = built.trainable;
    edgeist::SramStorage storage { edgeist::ByteSpan(trainable.data(), trainable.size()) };
    edgeist::ModelRuntime runtime;
    EXPECT_CODE(runtime.init(edgeist::ModelView { edgeist::ConstByteSpan(built.model.data(), built.model.size()),
                                 edgeist::ConstByteSpan(built.trainable.data(), built.trainable.size()) },
                    storage, arena, edgeist::TrainingConfig {}, PartitionConfig { 5, 3 }),
        ErrorCode::InvalidArgument);

    // Parameter blocks of a range: layer 2 (Linear 8->6) owns weights and bias, layer 3 (ReLU) nothing.
    EXPECT_OK(edgeist::resolve_partition(info, PartitionConfig { 2, 4 }, range));
    std::size_t cursor = 0;
    edgeist::ParameterBlock block;
    EXPECT_TRUE(edgeist::next_parameter_block(info, range, cursor, block));
    EXPECT_EQ(block.layer, 2U);
    EXPECT_EQ(block.offset, (6U * 8U + 8U) * sizeof(float));
    EXPECT_EQ(block.bytes, 8U * 6U * sizeof(float));
    EXPECT_TRUE(edgeist::next_parameter_block(info, range, cursor, block));
    EXPECT_EQ(block.bytes, 6U * sizeof(float));
    EXPECT_TRUE(!edgeist::next_parameter_block(info, range, cursor, block));
}

void test_partitioned_inference_matches_single_device()
{
    for (const auto encoding : { edgeist::DataEncodingId::Float32, edgeist::DataEncodingId::Float16, edgeist::DataEncodingId::Int8 }) {
        for (const auto* spec : { &kMlp, &kConv }) {
            const auto built = build_model(*spec, encoding);
            TrainSetup setup;
            setup.spec = *spec;
            setup.encoding = encoding;
            auto config = make_training_config(setup);
            config.mode = edgeist::RuntimeMode::InferenceOnly;
            config.quantization.activation_scale = 1.0F / 16.0F;

            auto whole = make_local_partitions(built, config, { 0 });
            for (const auto& starts : std::vector<std::vector<std::uint32_t>> { { 0, 3 }, { 0, 2, 4 }, { 0, 1, 2, 3, 4, 5 } }) {
                auto nodes = make_local_partitions(built, config, starts);
                for (std::size_t sample = 0; sample < 4; ++sample) {
                    const auto input = exact_inputs(built.input_elements, sample);
                    std::vector<float> expected(built.output_elements, 0.0F);
                    EXPECT_OK(whole[0]->runtime.inference(ConstSpan<float>(input.data(), input.size()), Span<float>(expected.data(), expected.size())));
                    expect_vectors_close(chain_inference(nodes, input), expected, 0.0,
                        "partitioned inference, encoding " + std::to_string(static_cast<int>(encoding)) + ", " + std::to_string(starts.size()) + " partitions");
                }
            }
        }
    }
}

void test_each_partition_plans_memory_for_its_own_layers()
{
    const auto built = build_model(kConv);
    edgeist::ModelInfo info;
    EXPECT_OK(edgeist::validate_model(edgeist::ConstByteSpan(built.model.data(), built.model.size()),
        edgeist::ConstByteSpan(built.trainable.data(), built.trainable.size()), &info));
    edgeist::TrainingConfig config;
#if EDGEIST_ENABLE_TRAINING
    config.mode = edgeist::RuntimeMode::FullTraining;
    config.optimizer = edgeist::OptimizerKind::Adam;
#endif

    edgeist::MemoryReport whole;
    EXPECT_OK(edgeist::MemoryPlanner::estimate(info, config, whole));
    edgeist::MemoryReport same;
    EXPECT_OK(edgeist::MemoryPlanner::estimate(info, config, PartitionConfig {}, same));
    EXPECT_EQ(same.total_peak_sram_bytes, whole.total_peak_sram_bytes);

    // Conv2d/ReLU/MaxPool (32-element activations) on one node, Flatten/Linear/Softmax (8 elements) on the other.
    edgeist::MemoryReport front;
    edgeist::MemoryReport back;
    EXPECT_OK(edgeist::MemoryPlanner::estimate(info, config, PartitionConfig { 0, 3 }, front));
    EXPECT_OK(edgeist::MemoryPlanner::estimate(info, config, PartitionConfig { 3, edgeist::kPartitionEnd }, back));
    EXPECT_TRUE(back.activation_scratch_bytes < front.activation_scratch_bytes);
    EXPECT_EQ(front.activation_scratch_bytes, whole.activation_scratch_bytes);
    EXPECT_EQ(back.activation_scratch_bytes, 2U * 8U * sizeof(float));
    EXPECT_TRUE(back.total_peak_sram_bytes < whole.total_peak_sram_bytes);
    // Inference needs two activation buffers of the largest layer, which the front partition owns;
    // training additionally retains per-layer state, so there the front partition is smaller too.
    EXPECT_TRUE(front.total_peak_sram_bytes <= whole.total_peak_sram_bytes);
#if EDGEIST_ENABLE_TRAINING
    EXPECT_TRUE(front.total_peak_sram_bytes < whole.total_peak_sram_bytes);
#endif
    EXPECT_EQ(front.gradient_bytes + back.gradient_bytes, whole.gradient_bytes);
    EXPECT_EQ(front.optimizer_state_bytes + back.optimizer_state_bytes, whole.optimizer_state_bytes);
    EXPECT_EQ(front.persistent_sram_bytes + back.persistent_sram_bytes, whole.persistent_sram_bytes);
    edgeist::MemoryReport invalid;
    EXPECT_CODE(edgeist::MemoryPlanner::estimate(info, config, PartitionConfig { 4, 4 }, invalid), ErrorCode::InvalidArgument);

    // The arena use of real runtimes follows the plan: the small partition needs far less.
    auto whole_runtime = make_local_partitions(built, config, { 0 });
    auto nodes = make_local_partitions(built, config, { 0, 3 });
    EXPECT_TRUE(nodes[1]->arena.peak() < nodes[0]->arena.peak());
    EXPECT_TRUE(nodes[0]->arena.peak() <= whole_runtime[0]->arena.peak());
#if EDGEIST_ENABLE_TRAINING
    EXPECT_TRUE(nodes[0]->arena.peak() < whole_runtime[0]->arena.peak());
#endif
    std::cout << "    arena peak: whole model " << whole_runtime[0]->arena.peak() << " bytes, layers 0-2 " << nodes[0]->arena.peak()
              << " bytes, layers 3-5 " << nodes[1]->arena.peak() << " bytes\n";
    EXPECT_EQ(nodes[1]->runtime.memory_report().total_peak_sram_bytes, back.total_peak_sram_bytes);
}

} // namespace

int main()
{
    RUN_TEST(test_partition_config_is_validated);
    RUN_TEST(test_partitioned_inference_matches_single_device);
    RUN_TEST(test_each_partition_plans_memory_for_its_own_layers);
#if EDGEIST_ENABLE_TRAINING
    RUN_TEST(test_partitioned_mlp_training_matches_single_device_and_python);
    RUN_TEST(test_partitioned_conv_training_matches_single_device_and_python);
    RUN_TEST(test_partitioned_dropout_needs_the_rng_handover);
    RUN_TEST(test_partitioned_training_modes_and_losses);
    RUN_TEST(test_partitioned_fp16_training_matches_single_device);
    RUN_TEST(test_partition_training_call_order_is_checked);
#endif
    return testsupport::finish("Edgeist partition");
}
