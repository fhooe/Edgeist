// The optimizer step count: Adam's time step is the number of the optimizer step that a
// runtime applies (RuntimeStats::optimizer_steps + 1), whatever the sizes of the micro
// batches are. Before version 2.1.0 it was derived as trained samples / samples of the
// batch, which is the step number only for micro batches of one size.
//
// Golden references: tools/golden_optimizer_steps.py. The tests cover one runtime,
// in-process partitions and the loopback cluster, a micro batch that is given up,
// calls that fail, re-initialisation, and checkpoints (the optimizer state, the count
// included, lives in RAM and is neither stored in a checkpoint nor reset by loading one).
#include "cluster_support.hpp"

#include <numeric>

namespace {

using namespace testsupport;
using edgeist::ByteSpan;
using edgeist::ConstByteSpan;
using edgeist::ConstSpan;
using edgeist::ErrorCode;
using edgeist::Span;

// DIST_MLP and DIST_CONV of tools/python_golden_model.py.
const std::vector<LayerSpec> kMlp { linear(6, 8), relu(8), linear(8, 6), relu(6), linear(6, 4), softmax(4) };
const std::vector<LayerSpec> kConv { conv2d(1, 2, 6, 6, 3, 0, 1), relu(32), maxpool2d(2, 4, 4, 2, 2), flatten(8), linear(8, 3), softmax(3) };

#if EDGEIST_ENABLE_TRAINING

// A training with one micro batch per entry of `sizes`; the samples start again at sample 0
// after `sample_count` samples (train() of tools/golden_optimizer_steps.py).
struct StepsSetup {
    std::vector<LayerSpec> spec;
    edgeist::OptimizerKind optimizer { edgeist::OptimizerKind::Adam };
    float learning_rate { 0.01F };
    std::vector<std::uint32_t> sizes;
    std::size_t sample_count { 10 };
    edgeist::DataEncodingId encoding { edgeist::DataEncodingId::Float32 };
    edgeist::RuntimeMode mode { edgeist::RuntimeMode::FullTraining };
};

auto config_of(const StepsSetup& setup) -> edgeist::TrainingConfig
{
    TrainSetup train;
    train.spec = setup.spec;
    train.optimizer = setup.optimizer;
    train.learning_rate = setup.learning_rate;
    train.batch = setup.sizes.empty() ? 1U : setup.sizes.front();
    train.encoding = setup.encoding;
    train.mode = setup.mode;
    return make_training_config(train);
}

auto total_samples(const StepsSetup& setup) -> std::uint32_t
{
    return std::accumulate(setup.sizes.begin(), setup.sizes.end(), 0U);
}

struct Sample {
    std::vector<float> input;
    std::vector<float> target;
};

auto sample_at(const BuiltModel& built, const StepsSetup& setup, std::size_t position) -> Sample
{
    const std::size_t index = position % setup.sample_count;
    return { exact_inputs(built.input_elements, index), exact_targets(built.output_elements, index, TargetMode::OneHot) };
}

// One runtime that owns the whole model.
struct Single {
    BuiltModel built;
    std::vector<std::byte> scratch;
    edgeist::ScratchArena arena;
    edgeist::SramStorage storage;
    edgeist::ModelRuntime runtime;

    Single(BuiltModel model, const edgeist::TrainingConfig& config)
        : built(std::move(model))
        , scratch(1U << 20U)
        , arena(ByteSpan(scratch.data(), scratch.size()))
        , storage(ByteSpan(built.trainable.data(), built.trainable.size()))
    {
        EXPECT_OK(init(config));
    }

    [[nodiscard]] auto init(const edgeist::TrainingConfig& config) -> edgeist::Status
    {
        return runtime.init(edgeist::ModelView { model_span(built), trainable_span(built) }, storage, arena, config);
    }

    // Overwrites the working image in place (the storage backend points at it).
    void set_image(const std::vector<std::byte>& image)
    {
        EXPECT_EQ(image.size(), built.trainable.size());
        std::copy(image.begin(), image.begin() + static_cast<std::ptrdiff_t>(std::min(image.size(), built.trainable.size())), built.trainable.begin());
    }

    // One micro batch of `size` samples from `position` on, and its optimizer step.
    void train_batch(const StepsSetup& setup, std::size_t& position, std::uint32_t size, std::vector<float>& losses)
    {
        EXPECT_OK(runtime.begin_micro_batch());
        for (std::uint32_t i = 0; i < size; ++i) {
            const auto sample = sample_at(built, setup, position++);
            float loss = 0.0F;
            EXPECT_OK(runtime.train_sample(ConstSpan<float>(sample.input.data(), sample.input.size()),
                ConstSpan<float>(sample.target.data(), sample.target.size()), &loss));
            losses.push_back(loss);
        }
        EXPECT_OK(runtime.apply_updates(size));
    }

    [[nodiscard]] auto output_for_sample_0() -> std::vector<float>
    {
        std::vector<float> output(built.output_elements, 0.0F);
        const auto probe = exact_inputs(built.input_elements, 0);
        EXPECT_OK(runtime.inference(ConstSpan<float>(probe.data(), probe.size()), Span<float>(output.data(), output.size())));
        return output;
    }
};

auto run_single(const StepsSetup& setup) -> TrainResult
{
    BuildOptions options;
    options.encoding = setup.encoding;
    Single device(build_model(setup.spec, options), config_of(setup));
    TrainResult result;
    std::size_t position = 0;
    for (const auto size : setup.sizes) {
        device.train_batch(setup, position, size, result.losses);
    }
    EXPECT_EQ(device.runtime.stats().optimizer_steps, static_cast<std::uint32_t>(setup.sizes.size()));
    EXPECT_EQ(device.runtime.stats().trained_samples, total_samples(setup));
    result.final_trainable = decode_trainable(device.built.trainable, setup.encoding);
    result.final_output = device.output_for_sample_0();
    return result;
}

// The same training over one runtime per layer range.
auto run_partitioned(const StepsSetup& setup, const std::vector<std::uint32_t>& starts) -> TrainResult
{
    BuildOptions options;
    options.encoding = setup.encoding;
    const auto built = build_model(setup.spec, options);
    const auto config = config_of(setup);
    std::vector<std::unique_ptr<LocalPartition>> nodes;
    for (const auto& partition : make_partitions(starts)) {
        nodes.push_back(std::make_unique<LocalPartition>(built, config, partition));
    }
    TrainResult result;
    std::size_t position = 0;
    for (const auto size : setup.sizes) {
        for (auto& node : nodes) {
            EXPECT_OK(node->runtime.begin_micro_batch());
        }
        for (std::uint32_t i = 0; i < size; ++i) {
            const auto sample = sample_at(built, setup, position++);
            std::vector<float> activation = sample.input;
            for (auto& node : nodes) {
                std::vector<float> next(node->runtime.partition_output_elements(), 0.0F);
                EXPECT_OK(node->runtime.forward_partition(ConstSpan<float>(activation.data(), activation.size()), Span<float>(next.data(), next.size()),
                    edgeist::ForwardMode::Training));
                activation = std::move(next);
            }
            float loss = 0.0F;
            (void)backward_through_partitions(nodes, sample.target, &loss);
            result.losses.push_back(loss);
        }
        for (auto& node : nodes) {
            EXPECT_OK(node->runtime.apply_updates(size));
        }
    }
    const auto info = parse_built(built);
    std::vector<std::byte> merged = built.trainable;
    for (auto& node : nodes) {
        // Every partition has applied every step, also one that trains nothing.
        EXPECT_EQ(node->runtime.stats().optimizer_steps, static_cast<std::uint32_t>(setup.sizes.size()));
        copy_partition_parameters(info, node->runtime.partition(), node->trainable, merged);
    }
    result.final_trainable = decode_trainable(merged, setup.encoding);
    std::vector<float> activation = exact_inputs(built.input_elements, 0);
    for (auto& node : nodes) {
        std::vector<float> next(node->runtime.partition_output_elements(), 0.0F);
        EXPECT_OK(node->runtime.forward_partition(ConstSpan<float>(activation.data(), activation.size()), Span<float>(next.data(), next.size())));
        activation = std::move(next);
    }
    result.final_output = activation;
    return result;
}

auto max_difference(const std::vector<float>& a, const std::vector<double>& b) -> double
{
    double worst = 0.0;
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        worst = std::max(worst, std::fabs(static_cast<double>(a[i]) - b[i]));
    }
    return worst;
}

auto setup_from_golden(const GoldenMap& golden, const std::vector<LayerSpec>& spec, edgeist::OptimizerKind optimizer, float learning_rate) -> StepsSetup
{
    StepsSetup setup;
    setup.spec = spec;
    setup.optimizer = optimizer;
    setup.learning_rate = learning_rate;
    for (const double size : require_key(golden, "batch_sizes")) {
        setup.sizes.push_back(static_cast<std::uint32_t>(size));
    }
    setup.sample_count = static_cast<std::size_t>(require_key(golden, "sample_count").at(0));
    return setup;
}

void expect_golden(const std::string& name, const std::vector<LayerSpec>& spec, edgeist::OptimizerKind optimizer, float learning_rate)
{
    const auto golden = run_python_case(name);
    const auto setup = setup_from_golden(golden, spec, optimizer, learning_rate);
    const auto result = run_single(setup);
    expect_vector_near(result.losses, require_key(golden, "losses"), 1.0e-5, name + " losses");
    expect_vector_near(result.final_trainable, require_key(golden, "final_trainable"), 1.0e-5, name + " parameters");
    expect_vector_near(result.final_output, require_key(golden, "final_output"), 1.0e-5, name + " output");
    // What the sample ratio of the versions before 2.1.0 would have given: Adam is visibly
    // off it, SGD and Momentum never depended on the step number.
    const double off_ratio = max_difference(result.final_trainable, require_key(golden, "final_trainable_sample_ratio"));
    if (optimizer == edgeist::OptimizerKind::Adam) {
        EXPECT_TRUE(off_ratio > 1.0e-4);
    } else {
        EXPECT_TRUE(off_ratio <= 1.0e-5);
    }
}

void test_adam_time_step_is_the_optimizer_step_with_unequal_batches()
{
    // apply_updates(4), apply_updates(4), apply_updates(2): the third step is step 3, not 10 / 2 = 5.
    expect_golden("adam_steps_mlp", kMlp, edgeist::OptimizerKind::Adam, 0.01F);
    // Two epochs with a shorter last batch each, on a convolutional network.
    expect_golden("adam_steps_conv_epochs", kConv, edgeist::OptimizerKind::Adam, 0.01F);
    // Growing batches: 1, 2, 3, 4 samples.
    expect_golden("adam_steps_growing", kMlp, edgeist::OptimizerKind::Adam, 0.01F);
}

void test_sgd_and_momentum_with_unequal_batches()
{
    expect_golden("sgd_steps_mlp", kMlp, edgeist::OptimizerKind::Sgd, 0.05F);
    expect_golden("momentum_steps_mlp", kMlp, edgeist::OptimizerKind::Momentum, 0.05F);
}

void test_partitions_agree_on_the_step_number()
{
    StepsSetup setup;
    setup.spec = kMlp;
    setup.sizes = { 4, 4, 2, 3, 1 };
    for (const auto encoding : { edgeist::DataEncodingId::Float32, edgeist::DataEncodingId::Float16, edgeist::DataEncodingId::Int8 }) {
        setup.encoding = encoding;
        for (const auto mode : { edgeist::RuntimeMode::FullTraining, edgeist::RuntimeMode::LastLayerTraining }) {
            setup.mode = mode;
            const auto single = run_single(setup);
            for (const auto& starts : std::vector<std::vector<std::uint32_t>> { { 0, 3 }, { 0, 2, 4 }, { 0, 1 }, { 0, 5 } }) {
                const auto tag = std::string(edgeist::numeric_data_type_name(edgeist::data_encoding_to_numeric_type(encoding)))
                    + (mode == edgeist::RuntimeMode::FullTraining ? " full" : " last layer") + ", " + std::to_string(starts.size()) + " partitions from layer "
                    + std::to_string(starts[1]);
                const auto partitioned = run_partitioned(setup, starts);
                expect_vectors_close(partitioned.losses, single.losses, 0.0, tag + ": losses");
                expect_vectors_close(partitioned.final_trainable, single.final_trainable, 0.0, tag + ": parameters");
                expect_vectors_close(partitioned.final_output, single.final_output, 0.0, tag + ": output");
            }
        }
    }
    setup.spec = kConv;
    setup.encoding = edgeist::DataEncodingId::Float32;
    setup.mode = edgeist::RuntimeMode::FullTraining;
    setup.sizes = { 3, 3, 2, 3, 3, 2 };
    setup.sample_count = 8;
    const auto single = run_single(setup);
    const auto partitioned = run_partitioned(setup, { 0, 2, 4 });
    expect_vectors_close(partitioned.losses, single.losses, 0.0, "conv over three partitions: losses");
    expect_vectors_close(partitioned.final_trainable, single.final_trainable, 0.0, "conv over three partitions: parameters");
}

// The sensor application (boards/common/app/app_sensors.cpp) runs the model on every window
// while it collects the windows of a micro batch: an inference between the train_sample() calls
// of a micro batch must leave the accumulated gradients, the step and the weights as they are.
void test_inference_inside_a_micro_batch_changes_nothing()
{
    for (const auto optimizer : { edgeist::OptimizerKind::Sgd, edgeist::OptimizerKind::Adam }) {
        StepsSetup setup;
        setup.spec = kMlp;
        setup.optimizer = optimizer;
        setup.sizes = { 4, 4, 3 };
        Single plain(build_model(setup.spec), config_of(setup));
        Single probed(build_model(setup.spec), config_of(setup));
        std::size_t plain_position = 0;
        std::size_t probed_position = 0;
        std::vector<float> plain_losses;
        std::vector<float> probed_losses;
        for (const auto size : setup.sizes) {
            plain.train_batch(setup, plain_position, size, plain_losses);
            EXPECT_OK(probed.runtime.begin_micro_batch());
            for (std::uint32_t i = 0; i < size; ++i) {
                (void)probed.output_for_sample_0();
                const auto sample = sample_at(probed.built, setup, probed_position++);
                float loss = 0.0F;
                EXPECT_OK(probed.runtime.train_sample(ConstSpan<float>(sample.input.data(), sample.input.size()),
                    ConstSpan<float>(sample.target.data(), sample.target.size()), &loss));
                probed_losses.push_back(loss);
                (void)probed.output_for_sample_0();
            }
            EXPECT_OK(probed.runtime.apply_updates(size));
        }
        EXPECT_TRUE(plain_losses == probed_losses);
        EXPECT_TRUE(plain.built.trainable == probed.built.trainable);
        EXPECT_TRUE(plain.output_for_sample_0() == probed.output_for_sample_0());
        EXPECT_EQ(plain.runtime.stats().optimizer_steps, probed.runtime.stats().optimizer_steps);
    }
}

void test_a_micro_batch_that_is_given_up_is_not_a_step()
{
    StepsSetup setup;
    setup.spec = kMlp;
    setup.sizes = { 2, 2, 2 };
    const auto reference = run_single(setup);

    // The same three steps; between the first and the second, two samples are trained and
    // thrown away with begin_micro_batch(). They count as trained samples, not as a step.
    Single device(build_model(setup.spec), config_of(setup));
    std::vector<float> losses;
    std::size_t position = 0;
    device.train_batch(setup, position, 2U, losses);
    EXPECT_OK(device.runtime.begin_micro_batch());
    for (std::size_t i = 0; i < 2U; ++i) {
        const auto sample = sample_at(device.built, setup, 7U + i);
        EXPECT_OK(device.runtime.train_sample(ConstSpan<float>(sample.input.data(), sample.input.size()),
            ConstSpan<float>(sample.target.data(), sample.target.size())));
    }
    EXPECT_EQ(device.runtime.stats().optimizer_steps, 1U);
    device.train_batch(setup, position, 2U, losses);
    device.train_batch(setup, position, 2U, losses);
    EXPECT_EQ(device.runtime.stats().optimizer_steps, 3U);
    EXPECT_EQ(device.runtime.stats().trained_samples, 8U);
    expect_vectors_close(losses, reference.losses, 0.0, "losses around a discarded micro batch");
    expect_vectors_close(decode_trainable(device.built.trainable, setup.encoding), reference.final_trainable, 0.0, "parameters around a discarded micro batch");
}

void test_a_call_that_fails_is_not_a_step()
{
    StepsSetup setup;
    setup.spec = kMlp;
    setup.sizes = { 2, 2 };
    const auto reference = run_single(setup);

    Single device(build_model(setup.spec), config_of(setup));
    std::vector<float> losses;
    std::size_t position = 0;
    device.train_batch(setup, position, 2U, losses);
    EXPECT_CODE(device.runtime.apply_updates(0U), ErrorCode::InvalidArgument);
    EXPECT_CODE(device.runtime.apply_clipped_updates(2U, 1.5F), ErrorCode::InvalidArgument);
    EXPECT_CODE(device.runtime.apply_clipped_updates(0U, 1.0F), ErrorCode::InvalidArgument);
    EXPECT_EQ(device.runtime.stats().optimizer_steps, 1U);
    device.train_batch(setup, position, 2U, losses);
    EXPECT_EQ(device.runtime.stats().optimizer_steps, 2U);
    expect_vectors_close(decode_trainable(device.built.trainable, setup.encoding), reference.final_trainable, 0.0, "parameters after refused calls");

    // An inference-only runtime has no optimizer and counts nothing.
    auto inference_only = config_of(setup);
    inference_only.mode = edgeist::RuntimeMode::InferenceOnly;
    Single reader(build_model(setup.spec), inference_only);
    EXPECT_CODE(reader.runtime.apply_updates(1U), ErrorCode::DisabledFeature);
    EXPECT_EQ(reader.runtime.stats().optimizer_steps, 0U);
}

void test_init_restarts_the_optimizer()
{
    StepsSetup setup;
    setup.spec = kMlp;
    setup.sizes = { 4, 4, 2 };
    const auto reference = run_single(setup);

    Single device(build_model(setup.spec), config_of(setup));
    const auto factory = device.built.trainable;
    std::vector<float> first;
    std::size_t position = 0;
    for (const auto size : setup.sizes) {
        device.train_batch(setup, position, size, first);
    }
    EXPECT_EQ(device.runtime.stats().optimizer_steps, 3U);
    expect_vectors_close(first, reference.losses, 0.0, "first run");

    // init() of the same object on the factory weights: moments and count start again, so
    // the second run is the first one, bit for bit.
    device.set_image(factory);
    EXPECT_OK(device.init(config_of(setup)));
    EXPECT_EQ(device.runtime.stats().optimizer_steps, 0U);
    EXPECT_EQ(device.runtime.stats().trained_samples, 0U);
    std::vector<float> second;
    position = 0;
    for (const auto size : setup.sizes) {
        device.train_batch(setup, position, size, second);
    }
    expect_vectors_close(second, reference.losses, 0.0, "second run after init()");
    expect_vectors_close(decode_trainable(device.built.trainable, setup.encoding), reference.final_trainable, 0.0, "parameters of the second run");
}

// A device with a checkpoint flash: the working image is the trainable image of `device`.
struct Flash {
    std::vector<std::byte> factory;
    edgeist::SimulatedFlashDriver driver;
    edgeist::CheckpointManager checkpoints;

    explicit Flash(const BuiltModel& built)
        : factory(built.trainable)
        , driver(16U * 256U, 256U, 16U)
        , checkpoints(driver, ConstByteSpan(factory.data(), factory.size()), edgeist::model_fingerprint(model_span(built)))
    {
        EXPECT_OK(checkpoints.init());
    }
};

void test_checkpoints_do_not_carry_the_optimizer_state()
{
    StepsSetup setup;
    setup.spec = kMlp;
    setup.sizes = { 4, 2, 3, 1 };
    const auto config = config_of(setup);

    // Device A: two steps, commit, two more steps.
    Single a(build_model(setup.spec), config);
    Flash flash(a.built);
    std::vector<float> losses_a;
    std::size_t position = 0;
    a.train_batch(setup, position, setup.sizes[0], losses_a);
    a.train_batch(setup, position, setup.sizes[1], losses_a);
    const auto committed = a.built.trainable;
    const std::size_t committed_position = position;
    edgeist::CheckpointInfo info;
    EXPECT_OK(flash.checkpoints.commit(ConstByteSpan(a.built.trainable.data(), a.built.trainable.size()), &info));
    // The checkpoint is the trainable image and nothing else.
    EXPECT_EQ(info.payload_bytes, static_cast<std::uint32_t>(committed.size()));
    EXPECT_EQ(a.runtime.stats().optimizer_steps, 2U); // a commit does not touch the runtime
    a.train_batch(setup, position, setup.sizes[2], losses_a);
    a.train_batch(setup, position, setup.sizes[3], losses_a);
    EXPECT_EQ(a.runtime.stats().optimizer_steps, 4U);

    // A reboot: a new runtime on the image that load_latest() returns. Its optimizer starts
    // at step 0 with empty moments, exactly like a runtime that is given the committed
    // weights as its factory image.
    BuiltModel rebooted_model = build_model(setup.spec);
    edgeist::CheckpointManager after_reboot(flash.driver, ConstByteSpan(flash.factory.data(), flash.factory.size()),
        edgeist::model_fingerprint(model_span(rebooted_model)));
    EXPECT_OK(after_reboot.init());
    EXPECT_OK(after_reboot.load_latest(ByteSpan(rebooted_model.trainable.data(), rebooted_model.trainable.size()), &info));
    EXPECT_EQ(info.sequence, 1U);
    EXPECT_TRUE(rebooted_model.trainable == committed);
    Single rebooted(std::move(rebooted_model), config);
    EXPECT_EQ(rebooted.runtime.stats().optimizer_steps, 0U);
    BuiltModel fresh_model = build_model(setup.spec);
    fresh_model.trainable = committed;
    Single fresh(std::move(fresh_model), config);
    std::vector<float> losses_rebooted;
    std::vector<float> losses_fresh;
    std::size_t position_rebooted = committed_position;
    std::size_t position_fresh = committed_position;
    for (const std::size_t step : { 2U, 3U }) {
        rebooted.train_batch(setup, position_rebooted, setup.sizes[step], losses_rebooted);
        fresh.train_batch(setup, position_fresh, setup.sizes[step], losses_fresh);
    }
    EXPECT_EQ(rebooted.runtime.stats().optimizer_steps, 2U);
    expect_vectors_close(losses_rebooted, losses_fresh, 0.0, "losses after a reboot");
    EXPECT_TRUE(rebooted.built.trainable == fresh.built.trainable);
    // Device A went on with its moments and with steps 3 and 4: other parameters.
    EXPECT_TRUE(rebooted.built.trainable != a.built.trainable);

    // A rollback without a reboot: load_latest() into the image of a runtime that keeps
    // running replaces the weights and nothing else. The optimizer keeps its moments and
    // its count, so the next step is step 5. The twin went the same way and gets the
    // committed bytes by a plain copy.
    Single twin(build_model(setup.spec), config);
    std::vector<float> losses_twin;
    position = 0;
    for (const auto size : setup.sizes) {
        twin.train_batch(setup, position, size, losses_twin);
    }
    expect_vectors_close(losses_twin, losses_a, 0.0, "the twin of device A");
    EXPECT_OK(flash.checkpoints.load_latest(ByteSpan(a.built.trainable.data(), a.built.trainable.size())));
    EXPECT_TRUE(a.built.trainable == committed);
    EXPECT_EQ(a.runtime.stats().optimizer_steps, 4U);
    twin.set_image(committed);
    std::vector<float> after_rollback_a;
    std::vector<float> after_rollback_twin;
    std::size_t position_a = committed_position;
    std::size_t position_twin = committed_position;
    a.train_batch(setup, position_a, 3U, after_rollback_a);
    twin.train_batch(setup, position_twin, 3U, after_rollback_twin);
    EXPECT_EQ(a.runtime.stats().optimizer_steps, 5U);
    expect_vectors_close(after_rollback_a, after_rollback_twin, 0.0, "losses after a rollback");
    EXPECT_TRUE(a.built.trainable == twin.built.trainable);
    // The rebooted device made its step 1 from the same weights on the same samples: with
    // empty moments and t = 1 it moved elsewhere.
    Single restarted(build_model(setup.spec), config);
    restarted.set_image(committed);
    EXPECT_OK(restarted.init(config));
    std::vector<float> losses_restarted;
    std::size_t position_restarted = committed_position;
    restarted.train_batch(setup, position_restarted, 3U, losses_restarted);
    expect_vectors_close(losses_restarted, after_rollback_a, 0.0, "the losses of the first batch only depend on the weights");
    EXPECT_TRUE(restarted.built.trainable != a.built.trainable);
}

// --- The loopback cluster -------------------------------------------------------------------

void train_batch(TestCluster& cluster, const StepsSetup& setup, std::size_t& position, std::uint32_t size, std::vector<float>& losses)
{
    EXPECT_OK(cluster.coordinator.begin_micro_batch());
    for (std::uint32_t i = 0; i < size; ++i) {
        const auto sample = sample_at(cluster.built, setup, position++);
        float loss = 0.0F;
        EXPECT_OK(cluster.coordinator.train_sample(ConstSpan<float>(sample.input.data(), sample.input.size()),
            ConstSpan<float>(sample.target.data(), sample.target.size()), &loss));
        losses.push_back(loss);
    }
    EXPECT_OK(cluster.coordinator.apply_updates(size));
}

void test_cluster_counts_the_steps_on_every_node()
{
    StepsSetup setup;
    setup.spec = kMlp;
    setup.sizes = { 4, 4, 2, 3 };
    const auto single = run_single(setup);
    for (const auto& starts : std::vector<std::vector<std::uint32_t>> { { 0, 3 }, { 0, 2, 4 } }) {
        const auto tag = "adam with unequal batches on " + std::to_string(starts.size()) + " nodes";
        LoopbackLinks links(starts.size());
        TestCluster cluster(build_model(setup.spec), config_of(setup), starts, links.transports());
        cluster.start();
        EXPECT_OK(cluster.coordinator.start_session());
        std::vector<float> losses;
        std::size_t position = 0;
        for (const auto size : setup.sizes) {
            train_batch(cluster, setup, position, size, losses);
        }
        std::vector<float> output(cluster.built.output_elements, 0.0F);
        const auto probe = exact_inputs(cluster.built.input_elements, 0);
        EXPECT_OK(cluster.coordinator.inference(ConstSpan<float>(probe.data(), probe.size()), Span<float>(output.data(), output.size())));
        EXPECT_OK(cluster.coordinator.commit());
        expect_vectors_close(losses, single.losses, 0.0, tag + ": losses vs single device");
        expect_vectors_close(output, single.final_output, 0.0, tag + ": inference vs single device");
        for (std::size_t node = 0; node < starts.size(); ++node) {
            EXPECT_EQ(cluster.devices[node]->runtime.stats().optimizer_steps, static_cast<std::uint32_t>(setup.sizes.size()));
            expect_vectors_close(decode_trainable(cluster.devices[node]->sram, setup.encoding), single.final_trainable, 0.0,
                tag + ": parameters of node " + std::to_string(node));
            expect_vectors_close(floats_from_bytes(cluster.committed_image(node)), single.final_trainable, 0.0,
                tag + ": checkpoint of node " + std::to_string(node));
        }
        EXPECT_OK(cluster.coordinator.end_session());
        cluster.stop_and_expect_clean_workers();
    }
}

void test_cluster_abort_is_not_a_step()
{
    StepsSetup setup;
    setup.spec = kMlp;
    setup.sizes = { 2, 2, 2 };
    const auto single = run_single(setup);

    LoopbackLinks links(3);
    TestCluster cluster(build_model(setup.spec), config_of(setup), { 0, 2, 4 }, links.transports());
    cluster.start();
    EXPECT_OK(cluster.coordinator.start_session());
    std::vector<float> losses;
    std::size_t position = 0;
    train_batch(cluster, setup, position, 2U, losses);
    // A whole micro batch is trained on all nodes and then given up without a rollback.
    EXPECT_OK(cluster.coordinator.begin_micro_batch());
    for (std::size_t i = 0; i < 2U; ++i) {
        const auto sample = sample_at(cluster.built, setup, 7U + i);
        EXPECT_OK(cluster.coordinator.train_sample(ConstSpan<float>(sample.input.data(), sample.input.size()),
            ConstSpan<float>(sample.target.data(), sample.target.size())));
    }
    EXPECT_OK(cluster.coordinator.abort());
    train_batch(cluster, setup, position, 2U, losses);
    train_batch(cluster, setup, position, 2U, losses);
    EXPECT_OK(cluster.coordinator.sync_weights());
    expect_vectors_close(losses, single.losses, 0.0, "cluster losses around an aborted micro batch");
    for (std::size_t node = 0; node < 3U; ++node) {
        EXPECT_EQ(cluster.devices[node]->runtime.stats().optimizer_steps, 3U);
        EXPECT_EQ(cluster.devices[node]->runtime.stats().trained_samples, 8U);
        expect_vectors_close(decode_trainable(cluster.devices[node]->sram, setup.encoding), single.final_trainable, 0.0,
            "parameters of node " + std::to_string(node) + " around an aborted micro batch");
    }
    EXPECT_OK(cluster.coordinator.end_session());
    cluster.stop_and_expect_clean_workers();
}

// The limit that doc/distributed_protocol.md describes: an Update that reaches only some
// nodes forces a rollback of the weights, and the optimizer state is not part of it. The
// node that applied the step has made one optimizer step more than the others. Re-initialising
// the runtimes restarts the optimizer on all of them, and the cluster is one device again.
void test_cluster_rollback_keeps_the_optimizer_state_and_reinit_restarts_it()
{
    StepsSetup setup;
    setup.spec = kMlp;
    setup.sizes = { 2, 2, 2 };
    const auto config = config_of(setup);

    LoopbackLinks links(3);
    TestCluster cluster(build_model(setup.spec), config, { 0, 2, 4 }, links.transports());
    cluster.start();
    EXPECT_OK(cluster.coordinator.start_session());
    std::vector<float> losses;
    std::size_t position = 0;
    train_batch(cluster, setup, position, 2U, losses);
    EXPECT_OK(cluster.coordinator.commit());
    const auto committed = cluster.committed_image(0);

    // The Update of the second batch reaches node 1 and is lost on its way to node 2.
    EXPECT_OK(cluster.coordinator.begin_micro_batch());
    const auto sample = sample_at(cluster.built, setup, position);
    EXPECT_OK(cluster.coordinator.train_sample(ConstSpan<float>(sample.input.data(), sample.input.size()),
        ConstSpan<float>(sample.target.data(), sample.target.size())));
    constexpr std::size_t kTypeOffset = 5; // message type inside a frame header
    links.hub.drop_next(0, 2, kTypeOffset, static_cast<std::byte>(edgeist::distributed::MessageType::Update));
    EXPECT_CODE(cluster.coordinator.apply_updates(1U), ErrorCode::Timeout);
    EXPECT_TRUE(cluster.coordinator.needs_abort());
    EXPECT_OK(cluster.coordinator.abort()); // rolls every node back to the committed weights
    for (std::size_t node = 0; node < 3U; ++node) {
        EXPECT_TRUE(cluster.devices[node]->sram == committed);
    }
    EXPECT_EQ(cluster.devices[0]->runtime.stats().optimizer_steps, 1U);
    EXPECT_EQ(cluster.devices[1]->runtime.stats().optimizer_steps, 2U); // it applied the step that was rolled back
    EXPECT_EQ(cluster.devices[2]->runtime.stats().optimizer_steps, 1U);
    EXPECT_OK(cluster.coordinator.end_session());
    cluster.stop_and_expect_clean_workers();

    // Restart of the optimizer: every runtime is initialised again (the nodes keep their
    // images and their flash) and a new session starts.
    for (std::size_t node = 0; node < 3U; ++node) {
        EXPECT_OK(cluster.init_runtime(node, config));
        EXPECT_EQ(cluster.devices[node]->runtime.stats().optimizer_steps, 0U);
        auto& device = *cluster.devices[node];
        const ByteSpan image(device.sram.data(), device.sram.size());
        if (node == 0U) {
            EXPECT_OK(cluster.coordinator.init(*links.nodes[node], device.runtime, image, cluster.node_config, device.arena, &device.checkpoints));
        } else {
            EXPECT_OK(cluster.workers[node - 1U]->init(*links.nodes[node], device.runtime, image, cluster.node_config, device.arena, &device.checkpoints));
        }
    }
    cluster.start();
    EXPECT_OK(cluster.coordinator.start_session());
    EXPECT_EQ(cluster.coordinator.generation(), 1U);
    std::vector<float> cluster_losses;
    std::size_t cluster_position = position;
    train_batch(cluster, setup, cluster_position, 2U, cluster_losses);
    train_batch(cluster, setup, cluster_position, 2U, cluster_losses);
    EXPECT_OK(cluster.coordinator.sync_weights());

    // One device that starts from the committed weights.
    BuiltModel model = build_model(setup.spec);
    model.trainable = committed;
    Single single(std::move(model), config);
    std::vector<float> single_losses;
    std::size_t single_position = position;
    single.train_batch(setup, single_position, 2U, single_losses);
    single.train_batch(setup, single_position, 2U, single_losses);
    expect_vectors_close(cluster_losses, single_losses, 0.0, "losses after the restart of the optimizer");
    for (std::size_t node = 0; node < 3U; ++node) {
        EXPECT_EQ(cluster.devices[node]->runtime.stats().optimizer_steps, 2U);
        EXPECT_TRUE(cluster.devices[node]->sram == single.built.trainable);
    }
    EXPECT_OK(cluster.coordinator.end_session());
    cluster.stop_and_expect_clean_workers();
}

#else // !EDGEIST_ENABLE_TRAINING

void test_training_is_compiled_out()
{
    edgeist::TrainingConfig config;
    config.mode = edgeist::RuntimeMode::InferenceOnly;
    const auto built = build_model(kMlp);
    LocalPartition node(built, config, edgeist::PartitionConfig {});
    EXPECT_CODE(node.runtime.apply_updates(1U), ErrorCode::DisabledFeature);
    EXPECT_CODE(node.runtime.apply_clipped_updates(1U, 1.0F), ErrorCode::DisabledFeature);
    EXPECT_EQ(node.runtime.stats().optimizer_steps, 0U);
    (void)kConv;
}

#endif

} // namespace

int main()
{
#if EDGEIST_ENABLE_TRAINING
    RUN_TEST(test_adam_time_step_is_the_optimizer_step_with_unequal_batches);
    RUN_TEST(test_sgd_and_momentum_with_unequal_batches);
    RUN_TEST(test_partitions_agree_on_the_step_number);
    RUN_TEST(test_inference_inside_a_micro_batch_changes_nothing);
    RUN_TEST(test_a_micro_batch_that_is_given_up_is_not_a_step);
    RUN_TEST(test_a_call_that_fails_is_not_a_step);
    RUN_TEST(test_init_restarts_the_optimizer);
    RUN_TEST(test_checkpoints_do_not_carry_the_optimizer_state);
    RUN_TEST(test_cluster_counts_the_steps_on_every_node);
    RUN_TEST(test_cluster_abort_is_not_a_step);
    RUN_TEST(test_cluster_rollback_keeps_the_optimizer_state_and_reinit_restarts_it);
#else
    RUN_TEST(test_training_is_compiled_out);
#endif
    return testsupport::finish("Edgeist optimizer step");
}
