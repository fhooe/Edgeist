// Frozen parameter blocks (doc/quantisation.md, "Frozen parameter blocks"): a weight block or a
// bias block that lies in the model image is read in place, gets no gradient, no optimizer
// state and no update, and still passes the gradient on to the layers in front of it.
//
//   - a model computes the same bits whether its blocks are frozen or trainable, in every
//     execution type and layout, with weights and bias frozen independently;
//   - training a head behind frozen layers is training the same head in a trainable model
//     whose front layers the training mode leaves out, and is what the golden model computes;
//   - a frozen layer between two trained ones passes the gradient through;
//   - the memory report counts trainable blocks only;
//   - a block that is partly frozen is rejected at init;
//   - updates, checkpoints and the parameter blocks of a partition carry trainable blocks only;
//   - a cluster of nodes (distributed/) runs and trains a model with frozen blocks and with
//     quantisation parameters like one device;
//   - LSTM and GRU layers follow the same rules: their frozen blocks are read in place, and a
//     frozen recurrent layer behind a trained layer passes the gradient through its window.
#include "random_tensors.hpp"
#include "test_support.hpp"

#include "edgeist/distributed/host_loopback.hpp"
#include "edgeist/distributed/node.hpp"

#include <memory>
#include <thread>

namespace {

using namespace testsupport;
using edgeist::ActivationKind;
using edgeist::ConstSpan;
using edgeist::DataEncodingId;
using edgeist::ErrorCode;
using edgeist::RuntimeMode;
using edgeist::Span;

auto config_for(DataEncodingId encoding, RuntimeMode mode = RuntimeMode::InferenceOnly) -> edgeist::TrainingConfig
{
    edgeist::TrainingConfig config;
    config.mode = mode;
    config.inference_data_type = edgeist::data_encoding_to_numeric_type(encoding);
    config.training_data_type = config.inference_data_type;
    config.quantization.weight_scale = kTestParamScale;
    config.quantization.bias_scale = kTestParamScale;
    return config;
}

auto build(const std::vector<LayerSpec>& spec, DataEncodingId encoding, std::uint8_t layout = edgeist::kFormatLayout3) -> BuiltModel
{
    BuildOptions options;
    options.encoding = encoding;
    options.layout = layout;
    return build_model(spec, options);
}

auto with_frozen(std::vector<LayerSpec> spec, const std::vector<std::size_t>& layers) -> std::vector<LayerSpec>
{
    for (const auto index : layers) {
        spec.at(index) = spec.at(index).as_frozen();
    }
    return spec;
}

auto has_params(const LayerSpec& spec) -> bool
{
    return spec.kind == LayerSpec::Kind::Linear || spec.kind == LayerSpec::Kind::Conv2d || spec.kind == LayerSpec::Kind::BatchNorm1d
        || spec.kind == LayerSpec::Kind::BatchNorm2d;
}

auto layers_with_params(const std::vector<LayerSpec>& spec) -> std::vector<std::size_t>
{
    std::vector<std::size_t> layers;
    for (std::size_t i = 0; i < spec.size(); ++i) {
        if (has_params(spec[i])) {
            layers.push_back(i);
        }
    }
    return layers;
}

struct Net {
    const char* name;
    std::vector<LayerSpec> spec;
    bool layout2; // can be written in layout 2 as well
};

auto nets() -> std::vector<Net>
{
    return {
        { "mlp", { linear(6, 8), relu(8), linear(8, 6), tanh_layer(6), linear(6, 4), softmax(4) }, true },
        { "conv",
            { conv2d(2, 4, 6, 6, 3, 1, 1), relu(144), maxpool2d(4, 6, 6, 2, 2), conv2d(4, 4, 3, 3, 3, 1, 1).grouped(4), batchnorm2d(4, 9),
                conv2d(4, 6, 3, 3, 1, 0, 1), flatten(54), dropout(54, 0.25F), linear(54, 5), batchnorm1d(5), linear(5, 3), softmax(3) },
            true },
        { "fused residual",
            { linear(4, 8).fused(ActivationKind::ReLU6), linear(8, 8), linear(8, 8).fused(ActivationKind::Tanh), add(8, 0, 2).fused(ActivationKind::ReLU),
                linear(8, 3) },
            false },
    };
}

// --- Frozen and trainable variants compute the same -----------------------------------------------------

void expect_same_inference(const std::string& what, const BuiltModel& reference, const BuiltModel& variant, DataEncodingId encoding)
{
    for (std::size_t sample = 0; sample < 3U; ++sample) {
        const auto input = exact_inputs(reference.input_elements, sample);
        const auto expected = run_model(reference, config_for(encoding), input);
        const auto actual = run_model(variant, config_for(encoding), input);
        EXPECT_OK(expected.status);
        if (!actual.status.ok()) {
            fail("the frozen variant is executed", __FILE__, __LINE__, what + ": " + status_text(actual.status));
            return;
        }
        expect_same_bits(actual.trace, expected.trace, what + " trace, sample " + std::to_string(sample));
        expect_same_bits(actual.output, expected.output, what + " output, sample " + std::to_string(sample));
    }
}

void test_frozen_and_trainable_models_compute_the_same()
{
    std::size_t variants = 0;
    for (const auto& net : nets()) {
        const auto with_blocks = layers_with_params(net.spec);
        for (const auto encoding : { DataEncodingId::Float32, DataEncodingId::Float16, DataEncodingId::Int8 }) {
            for (const auto layout : { edgeist::kFormatLayout3, edgeist::kFormatLayout2 }) {
                if (layout == edgeist::kFormatLayout2 && !net.layout2) {
                    continue;
                }
                const std::string what = std::string(net.name) + " " + std::string(edgeist::numeric_data_type_name(edgeist::data_encoding_to_numeric_type(encoding)))
                    + " layout " + std::to_string(layout);
                const auto reference = build(net.spec, encoding, layout);
                // Everything frozen: the trainable image is empty.
                const auto all = build(with_frozen(net.spec, with_blocks), encoding, layout);
                EXPECT_EQ(all.trainable.size(), 0U);
                EXPECT_EQ(all.model.size(), reference.model.size() + reference.trainable.size());
                expect_same_inference(what + ", all frozen", reference, all, encoding);
                // Every single layer frozen, and every second one.
                for (const auto index : with_blocks) {
                    expect_same_inference(what + ", layer " + std::to_string(index) + " frozen", reference,
                        build(with_frozen(net.spec, { index }), encoding, layout), encoding);
                    ++variants;
                }
                std::vector<std::size_t> alternate;
                for (std::size_t i = 0; i < with_blocks.size(); i += 2U) {
                    alternate.push_back(with_blocks[i]);
                }
                expect_same_inference(what + ", every second layer frozen", reference, build(with_frozen(net.spec, alternate), encoding, layout), encoding);
                if (layout != edgeist::kFormatLayout3) {
                    continue;
                }
                // Weights and bias of a layer are independent: one of them frozen, the other trainable.
                for (const auto block : { ParamBlock::Weights, ParamBlock::Bias }) {
                    auto mixed = all;
                    for (const auto index : with_blocks) {
                        thaw_block(mixed, index, block);
                    }
                    const auto info = parse_built(mixed);
                    for (const auto index : with_blocks) {
                        const auto& layer = info.layers[index];
                        EXPECT_TRUE(block == ParamBlock::Bias ? (layer.bias_frozen == 0U && layer.weights_trainable == 0U)
                                                              : (layer.weights_frozen == 0U && layer.bias_trainable == 0U));
                        EXPECT_TRUE(layer.has_trainable_params() && layer.has_params());
                    }
                    expect_same_inference(what + (block == ParamBlock::Bias ? ", weights frozen" : ", bias frozen"), reference, mixed, encoding);
                    ++variants;
                }
            }
        }
    }
    EXPECT_TRUE(variants > 60U);
}

// A model whose blocks are all frozen needs no trainable image: it runs with an empty read-only
// storage, as from flash, and computes what the model with a trainable image computes.
void test_all_frozen_model_runs_from_flash()
{
    const auto net = nets().at(1);
    for (const auto encoding : { DataEncodingId::Float32, DataEncodingId::Int8 }) {
        const auto reference = build(net.spec, encoding);
        const auto frozen = build(with_frozen(net.spec, layers_with_params(net.spec)), encoding);
        std::vector<std::byte> scratch(1U << 18U);
        edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
        edgeist::FlashStorage storage { edgeist::ConstByteSpan() };
        auto config = config_for(encoding);
        config.trainable_storage = edgeist::StorageKind::Flash;
        edgeist::ModelRuntime runtime;
        EXPECT_OK(runtime.init(edgeist::ModelView { model_span(frozen), edgeist::ConstByteSpan() }, storage, arena, config));
        EXPECT_EQ(runtime.memory_report().trainable_storage_bytes, 0U);
        EXPECT_EQ(runtime.memory_report().trainable_sram_bytes, 0U);
        EXPECT_EQ(runtime.memory_report().model_flash_bytes, frozen.model.size());
        const auto input = exact_inputs(frozen.input_elements, 2);
        std::vector<float> output(frozen.output_elements, 0.0F);
        EXPECT_OK(runtime.inference(ConstSpan<float>(input), Span<float>(output)));
        expect_same_bits(output, run_model(reference, config_for(encoding), input).output, "all frozen, empty flash storage");
    }
}

// LSTM and GRU: W_ih and W_hh are one weight block, b_ih and b_hh one bias block. Layers 1 and 2.
auto recurrent_spec() -> std::vector<LayerSpec>
{
    return { linear(6, 6), gru(2, 4, 3).sequences(), lstm(4, 5, 3), linear(5, 3), softmax(3) };
}

void test_frozen_recurrent_blocks_compute_the_same()
{
    const auto spec = recurrent_spec();
    std::size_t variants = 0;
    for (const auto encoding : { DataEncodingId::Float32, DataEncodingId::Float16, DataEncodingId::Int8 }) {
        const std::string what = "recurrent " + std::string(edgeist::numeric_data_type_name(edgeist::data_encoding_to_numeric_type(encoding)));
        const auto reference = build(spec, encoding);
        for (const auto& frozen_layers : std::vector<std::vector<std::size_t>> { { 1 }, { 2 }, { 1, 2 }, { 0, 1, 2, 3 } }) {
            const auto frozen = build(with_frozen(spec, frozen_layers), encoding);
            EXPECT_OK(edgeist::require_supported_parameter_blocks(parse_built(frozen)));
            expect_same_inference(what + ", " + std::to_string(frozen_layers.size()) + " layers frozen from layer " + std::to_string(frozen_layers.front()),
                reference, frozen, encoding);
            ++variants;
        }
        // One block of each recurrent layer frozen, the other one trainable.
        for (const auto block : { ParamBlock::Weights, ParamBlock::Bias }) {
            auto mixed = build(with_frozen(spec, { 1, 2 }), encoding);
            thaw_block(mixed, 1, block);
            thaw_block(mixed, 2, block);
            const auto info = parse_built(mixed);
            EXPECT_TRUE(info.layers[1].has_trainable_params() && info.layers[2].has_trainable_params());
            EXPECT_TRUE(block == ParamBlock::Bias ? info.layers[1].weights_frozen != 0U : info.layers[1].bias_frozen != 0U);
            expect_same_inference(what + (block == ParamBlock::Bias ? ", weights frozen" : ", bias frozen"), reference, mixed, encoding);
            ++variants;
        }
    }
    EXPECT_EQ(variants, 18U);
    // A recurrent block that is partly frozen is rejected like every other one.
    auto split = build(with_frozen(spec, { 2 }), DataEncodingId::Float32);
    split_block(split, 2, ParamBlock::Weights, 7);
    EXPECT_CODE(edgeist::require_supported_parameter_blocks(parse_built(split)), ErrorCode::UnsupportedLayer);
}

// --- Training -------------------------------------------------------------------------------------------------

#if EDGEIST_ENABLE_TRAINING
auto plan_for(DataEncodingId encoding, RuntimeMode mode, edgeist::OptimizerKind optimizer, std::uint32_t prefix = 0) -> TrainingPlan
{
    TrainingPlan plan;
    plan.config = config_for(encoding, mode);
    plan.config.optimizer = optimizer;
    plan.config.loss = edgeist::LossKind::CrossEntropy;
    plan.config.learning_rate = optimizer == edgeist::OptimizerKind::Adam ? 0.01F : 0.05F;
    plan.config.micro_batch_size = 2;
    plan.config.frozen_prefix_layers = prefix;
    plan.targets = TargetMode::OneHot;
    plan.samples = 6;
    return plan;
}

// Bytes of the trainable blocks of layer `index` in a trainable image, weights then bias.
auto layer_blocks(const BuiltModel& built, const std::vector<std::byte>& trainable, std::size_t index) -> std::vector<std::byte>
{
    const auto info = parse_built(built);
    const auto& layer = info.layers.at(index);
    std::vector<std::byte> bytes;
    const auto append = [&](std::size_t offset, std::size_t count, DataEncodingId encoding) {
        const auto size = count * edgeist::data_encoding_bytes(encoding);
        bytes.insert(bytes.end(), trainable.begin() + static_cast<std::ptrdiff_t>(offset), trainable.begin() + static_cast<std::ptrdiff_t>(offset + size));
    };
    append(layer.offsets.weightsTrainableOffset, layer.weights_trainable, layer.data_encoding);
    append(layer.offsets.biasTrainableOffset, layer.bias_trainable, layer.bias_encoding);
    return bytes;
}

auto frozen_head_spec() -> std::vector<LayerSpec>
{
    return { conv2d(1, 2, 6, 6, 3, 0, 1), relu(32), maxpool2d(2, 4, 4, 2, 2), flatten(8), linear(8, 6), relu(6), linear(6, 3), softmax(3) };
}

auto frozen_middle_spec() -> std::vector<LayerSpec>
{
    return { linear(6, 8), relu(8), linear(8, 6).fused(ActivationKind::Tanh), linear(6, 4), softmax(4) };
}

// The golden model trains the head and leaves the layers in front of it alone; the runtime does
// the same with the front layers frozen in the model image, in every training mode.
void test_golden_head_behind_frozen_layers()
{
    const auto spec = frozen_head_spec();
    for (const auto& [optimizer_name, optimizer] :
        { std::pair<const char*, edgeist::OptimizerKind> { "sgd", edgeist::OptimizerKind::Sgd }, { "adam", edgeist::OptimizerKind::Adam } }) {
        const auto golden = run_python_case(std::string("frozen_head_") + optimizer_name);
        const auto frozen = build(with_frozen(spec, { 0, 4 }), DataEncodingId::Float32);
        EXPECT_EQ(frozen.trainable.size(), (18U + 3U) * sizeof(float)); // the head and nothing else
        // Inference before any training.
        std::vector<float> inference;
        for (std::size_t sample = 0; sample < 2U; ++sample) {
            const auto run = run_model(frozen, config_for(DataEncodingId::Float32), exact_inputs(frozen.input_elements, sample));
            inference.insert(inference.end(), run.output.begin(), run.output.end());
        }
        expect_vector_near(inference, require_key(golden, "inference"), 1.0e-6, "frozen head inference");

        TrainingRun reference;
        for (const auto mode : { RuntimeMode::FullTraining, RuntimeMode::LastLayerTraining, RuntimeMode::FrozenLayerTraining }) {
            const std::string what = std::string("frozen head ") + optimizer_name + " mode " + std::to_string(static_cast<int>(mode));
            const auto plan = plan_for(DataEncodingId::Float32, mode, optimizer, 2);
            const auto run = train_model(frozen, plan);
            expect_vector_near(run.losses, require_key(golden, "losses"), 1.0e-5, what + " losses");
            expect_vector_near(floats_from_bytes(run.trainable), require_key(golden, "final_trainable"), 1.0e-5, what + " head");
            expect_vector_near(run.final_output, require_key(golden, "final_output"), 1.0e-5, what + " output");
            if (mode == RuntimeMode::FullTraining) {
                reference = run;
                // The gradient at the model input: it passed through the frozen layers.
                const auto partitioned = train_partitioned(frozen, plan, { 0U });
                expect_vector_near(partitioned.input_gradients, require_key(golden, "input_gradients"), 1.0e-6, what + " input gradients");
                expect_same_bits(partitioned.losses, run.losses, what + " partition calls");
            } else {
                expect_same_bits(run.losses, reference.losses, what + " losses against full training");
                EXPECT_TRUE(run.trainable == reference.trainable);
            }
        }
        // The same head in a model whose front layers are trainable blocks that the mode leaves out.
        const auto trainable = build(spec, DataEncodingId::Float32);
        for (const auto& [mode, prefix] : { std::pair<RuntimeMode, std::uint32_t> { RuntimeMode::LastLayerTraining, 0U }, { RuntimeMode::FrozenLayerTraining, 5U } }) {
            const auto run = train_model(trainable, plan_for(DataEncodingId::Float32, mode, optimizer, prefix));
            expect_same_bits(run.losses, reference.losses, "front layers left out by the mode: losses");
            expect_same_bits(run.final_output, reference.final_output, "front layers left out by the mode: output");
            EXPECT_TRUE(layer_blocks(trainable, run.trainable, 6) == reference.trainable);
            EXPECT_TRUE(layer_blocks(trainable, run.trainable, 0) == layer_blocks(trainable, trainable.trainable, 0));
            EXPECT_TRUE(layer_blocks(trainable, run.trainable, 4) == layer_blocks(trainable, trainable.trainable, 4));
        }
    }
}

// Layers 0 and 3 are trained, layer 2 between them is frozen: its input gradient reaches layer 0.
void test_golden_frozen_layer_between_trained_layers()
{
    const auto spec = frozen_middle_spec();
    for (const auto& [optimizer_name, optimizer] :
        { std::pair<const char*, edgeist::OptimizerKind> { "sgd", edgeist::OptimizerKind::Sgd }, { "adam", edgeist::OptimizerKind::Adam } }) {
        const auto golden = run_python_case(std::string("frozen_middle_") + optimizer_name);
        const auto frozen = build(with_frozen(spec, { 2 }), DataEncodingId::Float32);
        const auto plan = plan_for(DataEncodingId::Float32, RuntimeMode::FullTraining, optimizer);
        const auto run = train_model(frozen, plan);
        const std::string what = std::string("frozen middle ") + optimizer_name;
        expect_vector_near(run.losses, require_key(golden, "losses"), 1.0e-5, what + " losses");
        expect_vector_near(floats_from_bytes(run.trainable), require_key(golden, "final_trainable"), 1.0e-5, what + " trained layers");
        expect_vector_near(run.final_output, require_key(golden, "final_output"), 1.0e-5, what + " output");
        // Layer 0 changed, so the gradient came through the frozen layer.
        EXPECT_TRUE(layer_blocks(frozen, run.trainable, 0) != layer_blocks(frozen, frozen.trainable, 0));
        // Every valid cut, also the ones next to the frozen layer.
        for (const auto& starts : std::vector<std::vector<std::uint32_t>> { { 0, 1 }, { 0, 2 }, { 0, 3 }, { 0, 4 }, { 0, 2, 3 } }) {
            const auto partitioned = train_partitioned(frozen, plan, starts);
            const std::string split = what + " split at " + std::to_string(starts[1]);
            expect_same_bits(partitioned.losses, run.losses, split + " losses");
            EXPECT_TRUE(partitioned.trainable == run.trainable);
            expect_same_bits(partitioned.final_output, run.final_output, split + " output");
        }
    }
}

// For every network, type and optimizer: the last layer with parameters trained behind frozen
// layers, against the fully trainable model in LastLayerTraining. Bit for bit.
void test_head_behind_frozen_layers_equals_last_layer_training()
{
    for (const auto& net : nets()) {
        const auto with_blocks = layers_with_params(net.spec);
        const std::size_t head = with_blocks.back();
        std::vector<std::size_t> front(with_blocks.begin(), with_blocks.end() - 1);
        for (const auto encoding : { DataEncodingId::Float32, DataEncodingId::Float16, DataEncodingId::Int8 }) {
            for (const auto optimizer : { edgeist::OptimizerKind::Sgd, edgeist::OptimizerKind::Momentum, edgeist::OptimizerKind::Adam }) {
                const std::string what = std::string(net.name) + " " + std::string(edgeist::numeric_data_type_name(edgeist::data_encoding_to_numeric_type(encoding)))
                    + " optimizer " + std::to_string(static_cast<int>(optimizer));
                auto plan = plan_for(encoding, RuntimeMode::LastLayerTraining, optimizer);
                if (net.spec.back().kind != LayerSpec::Kind::Softmax) {
                    plan.config.loss = edgeist::LossKind::MeanSquaredError;
                    plan.targets = TargetMode::Regression;
                }
                const auto trainable = build(net.spec, encoding);
                const auto expected = train_model(trainable, plan);
                const auto frozen = build(with_frozen(net.spec, front), encoding);
                for (const auto mode : { RuntimeMode::LastLayerTraining, RuntimeMode::FullTraining }) {
                    auto frozen_plan = plan;
                    frozen_plan.config.mode = mode;
                    const auto actual = train_model(frozen, frozen_plan);
                    expect_same_bits(actual.losses, expected.losses, what + " losses");
                    expect_same_bits(actual.final_output, expected.final_output, what + " output");
                    EXPECT_TRUE(actual.trainable == layer_blocks(trainable, expected.trainable, head));
                    if (actual.trainable == frozen.trainable) { // something was trained
                        fail("the head changed", __FILE__, __LINE__, what);
                    }
                }
            }
        }
    }
}

// One block of a layer frozen, the other trained: a Linear layer with MSE in fp32, where the
// update can be written down.
void test_one_block_of_a_layer_trained()
{
    const std::uint32_t in = 4;
    const std::uint32_t out = 3;
    const float lr = 0.05F;
    for (const auto trained : { ParamBlock::Weights, ParamBlock::Bias }) {
        auto built = build({ linear(in, out).as_frozen() }, DataEncodingId::Float32);
        thaw_block(built, 0, trained);
        const auto weights = exact_params(in * out, 1);
        const auto bias = exact_params(out, 2);
        auto plan = plan_for(DataEncodingId::Float32, RuntimeMode::FullTraining, edgeist::OptimizerKind::Sgd);
        plan.config.loss = edgeist::LossKind::MeanSquaredError;
        plan.config.learning_rate = lr;
        plan.config.micro_batch_size = 1;
        plan.targets = TargetMode::Regression;
        plan.samples = 3;
        const auto run = train_model(built, plan);

        auto w = weights;
        auto b = bias;
        for (std::size_t s = 0; s < 3U; ++s) {
            const auto x = exact_inputs(in, s);
            const auto t = exact_targets(out, s, TargetMode::Regression);
            for (std::uint32_t o = 0; o < out; ++o) {
                double y = b[o];
                for (std::uint32_t i = 0; i < in; ++i) {
                    y += static_cast<double>(x[i]) * w[o * in + i];
                }
                const double g = 2.0 * (y - t[o]) / out;
                if (trained == ParamBlock::Bias) {
                    b[o] = static_cast<float>(b[o] - lr * g);
                } else {
                    for (std::uint32_t i = 0; i < in; ++i) {
                        w[o * in + i] = static_cast<float>(w[o * in + i] - lr * g * x[i]);
                    }
                }
            }
        }
        const auto trained_values = floats_from_bytes(run.trainable);
        const auto& expected = trained == ParamBlock::Bias ? b : w;
        EXPECT_EQ(trained_values.size(), expected.size());
        for (std::size_t i = 0; i < expected.size() && i < trained_values.size(); ++i) {
            EXPECT_NEAR(trained_values[i], expected[i], 1.0e-6);
        }
        EXPECT_TRUE(trained_values != (trained == ParamBlock::Bias ? bias : weights));
        // Memory: the gradient of the trained block only.
        const auto info = parse_built(built);
        edgeist::MemoryReport report;
        EXPECT_OK(edgeist::MemoryPlanner::estimate(info, plan.config, report));
        EXPECT_EQ(report.gradient_bytes, expected.size() * sizeof(float));
        EXPECT_EQ(report.trainable_storage_bytes, expected.size() * sizeof(float));
        EXPECT_EQ(info.layers[0].training_parameter_elements(), expected.size());
    }

    // BatchNorm: gamma belongs to the weight block, beta to the bias block.
    for (const auto trained : { ParamBlock::Weights, ParamBlock::Bias }) {
        auto built = build({ linear(4, 5).as_frozen(), batchnorm1d(5).as_frozen(), linear(5, 2).as_frozen() }, DataEncodingId::Float32);
        thaw_block(built, 1, trained);
        auto plan = plan_for(DataEncodingId::Float32, RuntimeMode::FullTraining, edgeist::OptimizerKind::Adam);
        plan.config.loss = edgeist::LossKind::MeanSquaredError;
        plan.targets = TargetMode::Regression;
        const auto run = train_model(built, plan);
        const auto before = floats_from_bytes(built.trainable);
        const auto after = floats_from_bytes(run.trainable);
        EXPECT_EQ(after.size(), 10U); // gamma and running mean, or beta and running variance
        for (std::size_t i = 0; i < 5U; ++i) {
            EXPECT_TRUE(after[i] != before[i]); // gamma or beta moved
            EXPECT_TRUE(after[5U + i] == before[5U + i]); // the running statistic did not
        }
        const auto info = parse_built(built);
        EXPECT_EQ(info.layers[1].trained_weight_elements(), trained == ParamBlock::Weights ? 5U : 0U);
        EXPECT_EQ(info.layers[1].trained_bias_elements(), trained == ParamBlock::Bias ? 5U : 0U);
        edgeist::MemoryReport report;
        EXPECT_OK(edgeist::MemoryPlanner::estimate(info, plan.config, report));
        EXPECT_EQ(report.gradient_bytes, 5U * sizeof(float));
        EXPECT_EQ(report.optimizer_state_bytes, 2U * 5U * sizeof(float));
    }
}

// What "trained" means is decided in one place (training_plan.hpp) for the runtime, the memory
// planner and the plan of the recurrent layers: a layer with a trainable block that the mode
// selects. With frozen blocks the last layer of LastLayerTraining is the last layer that has a
// trainable block, and the backward pass ends at the first trained layer. Checked for every mode
// and several ways of freezing against a table that the test derives from the specification.
void test_modes_and_frozen_blocks_agree_on_what_is_trained()
{
    struct Variant {
        const char* name;
        std::size_t net;
        std::vector<std::size_t> frozen;
    };
    // mlp: Linear layers 0, 2, 4. conv: parameters in layers 0, 3, 4, 5, 8, 9, 10.
    const std::vector<Variant> variants {
        { "mlp, nothing frozen", 0, {} },
        { "mlp, head frozen", 0, { 4 } },
        { "mlp, front and head frozen", 0, { 0, 4 } },
        { "mlp, front frozen", 0, { 0, 2 } },
        { "conv, front frozen", 1, { 0, 3, 4, 5 } },
        { "conv, tail frozen", 1, { 8, 9, 10 } },
        { "conv, every second frozen", 1, { 0, 4, 8, 10 } },
    };
    std::size_t checked = 0;
    std::size_t shortened = 0;
    for (const auto& variant : variants) {
        const auto net = nets().at(variant.net);
        const auto built = build(with_frozen(net.spec, variant.frozen), DataEncodingId::Float32);
        const auto info = parse_built(built);
        const std::size_t layer_count = info.layers.size();
        std::vector<bool> has_trainable_block(layer_count, false);
        for (const auto index : layers_with_params(net.spec)) {
            has_trainable_block[index] = std::find(variant.frozen.begin(), variant.frozen.end(), index) == variant.frozen.end();
        }
        for (const auto mode : { RuntimeMode::FullTraining, RuntimeMode::LastLayerTraining, RuntimeMode::FrozenLayerTraining }) {
            for (const std::uint32_t prefix : { 0U, 3U, 9U }) {
                if (mode != RuntimeMode::FrozenLayerTraining && prefix != 0U) {
                    continue;
                }
                const std::string what = std::string(variant.name) + ", mode " + std::to_string(static_cast<int>(mode)) + ", prefix " + std::to_string(prefix);
                auto plan = plan_for(DataEncodingId::Float32, mode, edgeist::OptimizerKind::Sgd, prefix);
                plan.samples = 2;
                // The table.
                std::vector<bool> trained(layer_count, false);
                std::size_t last_with_block = layer_count;
                for (std::size_t i = 0; i < layer_count; ++i) {
                    last_with_block = has_trainable_block[i] ? i : last_with_block;
                }
                std::size_t first_trained = layer_count;
                std::size_t trained_elements = 0;
                for (std::size_t i = 0; i < layer_count; ++i) {
                    trained[i] = has_trainable_block[i]
                        && (mode == RuntimeMode::FullTraining || (mode == RuntimeMode::FrozenLayerTraining && i >= prefix)
                            || (mode == RuntimeMode::LastLayerTraining && i == last_with_block));
                    if (trained[i]) {
                        first_trained = std::min(first_trained, i);
                        trained_elements += info.layers[i].training_parameter_elements();
                    }
                }
                // The one implementation ...
                for (std::size_t i = 0; i < layer_count; ++i) {
                    EXPECT_TRUE(edgeist::training_mode_trains_layer(info, plan.config, i) == trained[i]);
                }
                EXPECT_EQ(edgeist::first_trained_layer(info, plan.config), first_trained);
                // ... the memory planner ...
                edgeist::MemoryReport report;
                EXPECT_OK(edgeist::MemoryPlanner::estimate(info, plan.config, report));
                EXPECT_EQ(report.gradient_bytes, trained_elements * sizeof(float));
                // ... and the runtime: exactly the trained layers change in an optimizer step.
                const auto run = train_model(built, plan);
                for (std::size_t i = 0; i < layer_count; ++i) {
                    const bool changed = layer_blocks(built, run.trainable, i) != layer_blocks(built, built.trainable, i);
                    if (changed != trained[i]) {
                        fail("the runtime trains the layers that the mode selects", __FILE__, __LINE__, what + ", layer " + std::to_string(i));
                    }
                }
                // Partitions: the one with the first trained layer needs the gradient at its output, the
                // ones in front of it have no backward pass, and nobody needs a gradient at an input in
                // front of the first trained layer. The result is that of one runtime.
                const std::vector<std::uint32_t> starts = variant.net == 0 ? std::vector<std::uint32_t> { 0, 2, 4 } : std::vector<std::uint32_t> { 0, 3, 6, 10 };
                for (std::size_t k = 0; k < starts.size(); ++k) {
                    const std::uint32_t last = k + 1U < starts.size() ? starts[k + 1U] : edgeist::kPartitionEnd;
                    LocalPartition node(built, plan.config, edgeist::PartitionConfig { starts[k], last });
                    const auto& range = node.runtime.partition();
                    EXPECT_TRUE(node.runtime.needs_output_gradient() == (first_trained < range.last));
                    EXPECT_TRUE(node.runtime.input_gradient_is_needed() == (first_trained < range.first));
                    shortened += first_trained >= range.last ? 1U : 0U;
                }
                const auto partitioned = train_partitioned(built, plan, starts);
                expect_same_bits(partitioned.losses, run.losses, what + ": partitions, losses");
                if (partitioned.trainable != run.trainable) {
                    fail("partitions train what one runtime trains", __FILE__, __LINE__, what);
                }
                ++checked;
            }
        }
    }
    EXPECT_EQ(checked, variants.size() * 5U);
    EXPECT_TRUE(shortened >= 20U); // partitions that lie in front of the first trained layer
}

// Gradient clipping (TrainingConfig::gradient_clip_norm) and parameter blocks. The norm is taken
// over the averaged gradients of the trained blocks: a frozen block has no gradient and adds
// nothing, a float32 bias beside int8 weights counts like every other block, and the factor
// reaches every block that is updated.
void test_gradient_clipping_covers_trained_blocks()
{
    // One Linear layer with int8 weights, a scale per row and a float32 bias: both blocks
    // trainable, the weights alone (bias frozen), the bias alone (weights frozen), nothing.
    BuildOptions options;
    options.encoding = DataEncodingId::Int8;
    options.input_scale = 0.02F;
    options.input_zero_point = -9;
    const auto layer = linear(5, 3).scales({ 1.0F / 90.0F, 1.0F / 120.0F, 1.0F / 150.0F }).bias_as(DataEncodingId::Float32).quant(0.03F, 4);
    const auto both = build_model({ layer }, options);
    const auto none = build_model({ layer.as_frozen() }, options);
    auto weights_only = none;
    thaw_block(weights_only, 0, ParamBlock::Weights);
    auto bias_only = none;
    thaw_block(bias_only, 0, ParamBlock::Bias);
    expect_same_inference("weights with scales trainable, bias frozen", both, weights_only, DataEncodingId::Int8);
    expect_same_inference("bias trainable, weights with scales frozen", both, bias_only, DataEncodingId::Int8);

    auto config = config_for(DataEncodingId::Int8, RuntimeMode::FullTraining);
    config.loss = edgeist::LossKind::MeanSquaredError;
    config.learning_rate = 0.05F;
    config.micro_batch_size = 2;
    // Two samples accumulated; the runtime is left before the optimizer step.
    const auto accumulate = [](LocalPartition& node) {
        EXPECT_OK(node.runtime.begin_micro_batch());
        for (std::size_t sample = 0; sample < 2U; ++sample) {
            const auto input = exact_inputs(5, sample);
            const auto target = exact_targets(3, sample, TargetMode::Regression);
            EXPECT_OK(node.runtime.train_sample(ConstSpan<float>(input), ConstSpan<float>(target)));
        }
    };
    const auto square_sum = [&](const BuiltModel& built, float start) {
        LocalPartition node(built, config, edgeist::PartitionConfig {});
        accumulate(node);
        float sum = start;
        EXPECT_OK(node.runtime.gradient_square_sum(2, sum));
        return sum;
    };
    const float sum_both = square_sum(both, 0.0F);
    const float sum_weights = square_sum(weights_only, 0.0F);
    const float sum_bias = square_sum(bias_only, 0.0F);
    // The blocks of the layer in their order, weights before bias: the sum over both blocks is the
    // sum over the weights continued with the bias. Bit for bit, so no other element takes part.
    const float continued = square_sum(bias_only, sum_weights);
    expect_same_bits(std::vector<float> { continued }, std::vector<float> { sum_both }, "square sum of the weight block continued with the bias block");
    EXPECT_TRUE(sum_weights > 0.0F && sum_bias > 0.0F && sum_both > sum_weights && sum_both > sum_bias);
    expect_same_bits(std::vector<float> { square_sum(none, 0.0F) }, std::vector<float> { 0.0F }, "square sum without a trained block");

    // apply_updates() computes its factor from these sums, and the factor reaches the int8 weights
    // with their row scales as well as the float32 bias.
    struct Blocks {
        const char* name;
        const BuiltModel* built;
        float sum;
    };
    for (const auto& blocks : { Blocks { "both blocks", &both, sum_both }, Blocks { "weights", &weights_only, sum_weights }, Blocks { "bias", &bias_only, sum_bias } }) {
        const float clip_norm = 0.5F * std::sqrt(blocks.sum);
        const float factor = edgeist::ModelRuntime::gradient_clip_factor(clip_norm, blocks.sum);
        EXPECT_TRUE(factor > 0.45F && factor < 0.55F);
        auto clipping = config;
        clipping.gradient_clip_norm = clip_norm;
        LocalPartition clipped(*blocks.built, clipping, edgeist::PartitionConfig {});
        LocalPartition by_factor(*blocks.built, config, edgeist::PartitionConfig {});
        LocalPartition plain(*blocks.built, config, edgeist::PartitionConfig {});
        accumulate(clipped);
        accumulate(by_factor);
        accumulate(plain);
        EXPECT_OK(clipped.runtime.apply_updates(2));
        EXPECT_OK(by_factor.runtime.apply_clipped_updates(2, factor));
        EXPECT_OK(plain.runtime.apply_updates(2));
        if (clipped.trainable != by_factor.trainable) {
            fail("apply_updates clips with the factor of the trained blocks", __FILE__, __LINE__, blocks.name);
        }
        if (clipped.trainable == plain.trainable || plain.trainable == blocks.built->trainable) {
            fail("the clip factor reaches the trained block", __FILE__, __LINE__, blocks.name);
        }
    }

    // A head behind frozen layers is clipped like the same head in a model with trainable blocks
    // whose front layers the mode leaves out: the same blocks are trained, so the norm is the same.
    const auto net = nets().at(1); // conv
    const auto with_blocks = layers_with_params(net.spec);
    const std::vector<std::size_t> front(with_blocks.begin(), with_blocks.end() - 1);
    for (const auto encoding : { DataEncodingId::Float32, DataEncodingId::Int8 }) {
        for (const auto optimizer : { edgeist::OptimizerKind::Sgd, edgeist::OptimizerKind::Adam }) {
            const std::string what = "clipped head, " + std::string(edgeist::numeric_data_type_name(edgeist::data_encoding_to_numeric_type(encoding)))
                + " optimizer " + std::to_string(static_cast<int>(optimizer));
            auto plan = plan_for(encoding, RuntimeMode::LastLayerTraining, optimizer);
            const auto unclipped = train_model(build(net.spec, encoding), plan);
            // Small enough to clip, and for int8 large enough for the clipped step to move a weight.
            plan.config.gradient_clip_norm = encoding == DataEncodingId::Int8 ? 0.25F : 0.02F;
            const auto trainable = build(net.spec, encoding);
            const auto expected = train_model(trainable, plan);
            const auto frozen = build(with_frozen(net.spec, front), encoding);
            for (const auto mode : { RuntimeMode::LastLayerTraining, RuntimeMode::FullTraining }) {
                auto frozen_plan = plan;
                frozen_plan.config.mode = mode;
                const auto actual = train_model(frozen, frozen_plan);
                expect_same_bits(actual.losses, expected.losses, what + " losses");
                EXPECT_TRUE(actual.trainable == layer_blocks(trainable, expected.trainable, with_blocks.back()));
                EXPECT_TRUE(actual.trainable != frozen.trainable);
                // Adam divides the step by the size of the gradient, so a factor hardly shows in it.
                if (optimizer == edgeist::OptimizerKind::Sgd) {
                    EXPECT_TRUE(actual.trainable != layer_blocks(trainable, unclipped.trainable, with_blocks.back()));
                }
            }
        }
    }
}

// Frozen blocks of recurrent layers in training. The reference is the model with trainable
// blocks; one optimizer step on a micro batch of two samples, so that both models compute their
// gradients from the same parameters.
void test_training_with_frozen_recurrent_blocks()
{
    const auto spec = recurrent_spec();
    for (const auto encoding : { DataEncodingId::Float32, DataEncodingId::Float16 }) {
        for (const auto optimizer : { edgeist::OptimizerKind::Sgd, edgeist::OptimizerKind::Adam }) {
            const std::string what = "recurrent " + std::string(edgeist::numeric_data_type_name(edgeist::data_encoding_to_numeric_type(encoding)))
                + " optimizer " + std::to_string(static_cast<int>(optimizer));
            const auto trainable = build(spec, encoding);
            auto plan = plan_for(encoding, RuntimeMode::FullTraining, optimizer);
            plan.config.bptt_window = 3;
            plan.samples = 2;
            const auto reference = train_model(trainable, plan);

            // The GRU frozen between trained layers: the gradient passes through its window, layer 0
            // gets the update it gets in the reference, and the GRU itself stays as it is.
            const auto frozen_gru = build(with_frozen(spec, { 1 }), encoding);
            const auto through = train_model(frozen_gru, plan);
            expect_same_bits(through.losses, reference.losses, what + ": frozen GRU, losses");
            for (const std::size_t layer : { std::size_t { 0 }, std::size_t { 2 }, std::size_t { 3 } }) {
                if (layer_blocks(frozen_gru, through.trainable, layer) != layer_blocks(trainable, reference.trainable, layer)) {
                    fail("a layer beside a frozen recurrent layer is trained as in the trainable model", __FILE__, __LINE__, what + ", layer " + std::to_string(layer));
                }
            }
            EXPECT_TRUE(layer_blocks(frozen_gru, through.trainable, 0) != layer_blocks(frozen_gru, frozen_gru.trainable, 0));
            EXPECT_EQ(parse_built(frozen_gru).layers[1].training_parameter_elements(), 0U);
            // In partitions, with the frozen layer on either side of a cut and alone on a node.
            for (const auto& starts : std::vector<std::vector<std::uint32_t>> { { 0, 1 }, { 0, 2 }, { 0, 1, 2 }, { 0, 3 } }) {
                const auto partitioned = train_partitioned(frozen_gru, plan, starts);
                expect_same_bits(partitioned.losses, through.losses, what + ": frozen GRU in partitions, losses");
                EXPECT_TRUE(partitioned.trainable == through.trainable);
            }
            // Without a window the gradient cannot pass the frozen layer to the trained layer in front of it.
            auto no_window = plan;
            no_window.config.bptt_window = 0;
            edgeist::MemoryReport report;
            EXPECT_CODE(edgeist::MemoryPlanner::estimate(parse_built(frozen_gru), no_window.config, report), ErrorCode::InvalidArgument);

            // One block of each recurrent layer trained, the other frozen.
            for (const auto block : { ParamBlock::Weights, ParamBlock::Bias }) {
                auto mixed = build(with_frozen(spec, { 1, 2 }), encoding);
                thaw_block(mixed, 1, block);
                thaw_block(mixed, 2, block);
                const auto run = train_model(mixed, plan);
                expect_same_bits(run.losses, reference.losses, what + ": one recurrent block trained, losses");
                const auto reference_info = parse_built(trainable);
                for (const std::size_t layer : { std::size_t { 0 }, std::size_t { 3 } }) {
                    EXPECT_TRUE(layer_blocks(mixed, run.trainable, layer) == layer_blocks(trainable, reference.trainable, layer));
                }
                for (const std::size_t layer : { std::size_t { 1 }, std::size_t { 2 } }) {
                    // layer_blocks() of the reference is weights then bias; the mixed model has one of them.
                    const auto both = layer_blocks(trainable, reference.trainable, layer);
                    const auto weight_bytes
                        = static_cast<std::ptrdiff_t>(reference_info.layers[layer].weights_trainable * edgeist::data_encoding_bytes(encoding));
                    const std::vector<std::byte> expected = block == ParamBlock::Weights ? std::vector<std::byte>(both.begin(), both.begin() + weight_bytes)
                                                                                         : std::vector<std::byte>(both.begin() + weight_bytes, both.end());
                    if (layer_blocks(mixed, run.trainable, layer) != expected) {
                        fail("the trained block of a recurrent layer gets the update of the trainable model", __FILE__, __LINE__,
                            what + ", layer " + std::to_string(layer) + (block == ParamBlock::Bias ? ", bias" : ", weights"));
                    }
                    EXPECT_TRUE(layer_blocks(mixed, run.trainable, layer) != layer_blocks(mixed, mixed.trainable, layer));
                }
                // Gradients and optimizer state for the trained blocks only, and init takes what the planner says.
                const auto info = parse_built(mixed);
                std::size_t elements = 0;
                for (const auto& layer : info.layers) {
                    elements += layer.training_parameter_elements();
                }
                EXPECT_OK(edgeist::MemoryPlanner::estimate(info, plan.config, report));
                EXPECT_EQ(report.gradient_bytes, elements * sizeof(float));
                const std::size_t gru_block = block == ParamBlock::Weights ? 3U * 4U * (2U + 4U) : 2U * 3U * 4U;
                const std::size_t lstm_block = block == ParamBlock::Weights ? 4U * 5U * (4U + 5U) : 2U * 4U * 5U;
                EXPECT_EQ(elements, (36U + 6U) + gru_block + lstm_block + (15U + 3U));
            }

            // The head behind frozen recurrent layers needs no window: the model with trainable blocks
            // in LastLayerTraining computes the same.
            auto head_plan = plan_for(encoding, RuntimeMode::LastLayerTraining, optimizer);
            const auto expected_head = train_model(trainable, head_plan);
            const auto frozen_front = build(with_frozen(spec, { 0, 1, 2 }), encoding);
            for (const auto mode : { RuntimeMode::LastLayerTraining, RuntimeMode::FullTraining, RuntimeMode::FrozenLayerTraining }) {
                auto frozen_plan = head_plan;
                frozen_plan.config.mode = mode;
                const auto head = train_model(frozen_front, frozen_plan);
                expect_same_bits(head.losses, expected_head.losses, what + ": head behind frozen recurrent layers, losses");
                EXPECT_TRUE(head.trainable == layer_blocks(trainable, expected_head.trainable, 3));
                EXPECT_TRUE(head.trainable != frozen_front.trainable);
            }
        }
    }
}
#endif

// --- Memory ---------------------------------------------------------------------------------------------------

// The report of a model with frozen blocks against the same model with trainable blocks: what is
// frozen moves from the trainable image into the model image, and training memory is needed for
// trainable blocks only. init() takes from the arena what the planner announced.
void test_memory_report_counts_trainable_blocks_only()
{
    const auto net = nets().at(1); // conv
    const auto with_blocks = layers_with_params(net.spec);
    const std::vector<std::size_t> front(with_blocks.begin(), with_blocks.end() - 1);
    for (const auto encoding : { DataEncodingId::Float32, DataEncodingId::Int8 }) {
        const auto trainable = build(net.spec, encoding);
        const auto frozen = build(with_frozen(net.spec, front), encoding);
        const auto trainable_info = parse_built(trainable);
        const auto frozen_info = parse_built(frozen);
        const auto& head = frozen_info.layers[with_blocks.back()];
        const std::size_t element = edgeist::data_encoding_bytes(encoding);
        const std::size_t head_elements = static_cast<std::size_t>(head.weights_trainable) + head.bias_trainable;
        EXPECT_EQ(frozen.trainable.size(), head_elements * element);

        edgeist::MemoryReport plain;
        edgeist::MemoryReport report;
        EXPECT_OK(edgeist::MemoryPlanner::estimate(trainable_info, config_for(encoding), plain));
        EXPECT_OK(edgeist::MemoryPlanner::estimate(frozen_info, config_for(encoding), report));
        EXPECT_EQ(report.trainable_storage_bytes, head_elements * element);
        EXPECT_EQ(report.trainable_sram_bytes, head_elements * element);
        EXPECT_EQ(report.model_flash_bytes + report.trainable_storage_bytes, plain.model_flash_bytes + plain.trainable_storage_bytes);
        EXPECT_EQ(report.activation_scratch_bytes, plain.activation_scratch_bytes);
        EXPECT_EQ(report.total_peak_sram_bytes, plain.total_peak_sram_bytes);
        EXPECT_EQ(report.gradient_bytes + report.optimizer_state_bytes, 0U);
        auto flash = config_for(encoding);
        flash.trainable_storage = edgeist::StorageKind::Flash;
        EXPECT_OK(edgeist::MemoryPlanner::estimate(frozen_info, flash, report));
        EXPECT_EQ(report.trainable_sram_bytes, 0U);

#if EDGEIST_ENABLE_TRAINING
        // Full training of the frozen model needs the gradients and optimizer state of the head only,
        // exactly what last-layer training of the trainable model needs; full training of that one needs all.
        auto full = config_for(encoding, RuntimeMode::FullTraining);
        full.optimizer = edgeist::OptimizerKind::Adam;
        auto last = full;
        last.mode = RuntimeMode::LastLayerTraining;
        edgeist::MemoryReport frozen_full;
        edgeist::MemoryReport trainable_last;
        edgeist::MemoryReport trainable_full;
        EXPECT_OK(edgeist::MemoryPlanner::estimate(frozen_info, full, frozen_full));
        EXPECT_OK(edgeist::MemoryPlanner::estimate(trainable_info, last, trainable_last));
        EXPECT_OK(edgeist::MemoryPlanner::estimate(trainable_info, full, trainable_full));
        EXPECT_EQ(frozen_full.gradient_bytes, head_elements * sizeof(float));
        EXPECT_EQ(frozen_full.optimizer_state_bytes, 2U * head_elements * sizeof(float));
        EXPECT_EQ(frozen_full.gradient_bytes, trainable_last.gradient_bytes);
        EXPECT_EQ(frozen_full.optimizer_state_bytes, trainable_last.optimizer_state_bytes);
        EXPECT_TRUE(trainable_full.gradient_bytes > frozen_full.gradient_bytes);
        // The rest of the plan follows the backward pass (training_plan.hpp). FullTraining plans
        // it through all layers, so the frozen model differs from the trainable one only in
        // gradients and optimizer state; LastLayerTraining plans it from the head on, for the
        // frozen model as for the trainable one, and needs less.
        edgeist::MemoryReport frozen_last;
        EXPECT_OK(edgeist::MemoryPlanner::estimate(frozen_info, last, frozen_last));
        EXPECT_EQ(frozen_last.total_peak_sram_bytes, trainable_last.total_peak_sram_bytes);
        EXPECT_EQ(frozen_full.total_peak_sram_bytes - frozen_full.gradient_bytes - frozen_full.optimizer_state_bytes,
            trainable_full.total_peak_sram_bytes - trainable_full.gradient_bytes - trainable_full.optimizer_state_bytes);
        EXPECT_TRUE(frozen_last.total_peak_sram_bytes < frozen_full.total_peak_sram_bytes);
        EXPECT_TRUE(frozen_last.persistent_sram_bytes < frozen_full.persistent_sram_bytes);
        EXPECT_TRUE(frozen_last.temporary_bytes < frozen_full.temporary_bytes);
        std::size_t all_elements = 0;
        for (const auto& layer : trainable_info.layers) {
            all_elements += layer.training_parameter_elements();
        }
        EXPECT_EQ(trainable_full.gradient_bytes, all_elements * sizeof(float));

        // The arena: what the report says, plus the padding in front of the aligned blocks.
        for (const auto* config : { &full, &last }) {
            auto image = frozen.trainable;
            std::vector<std::byte> scratch(1U << 18U);
            edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
            edgeist::SramStorage storage { edgeist::ByteSpan(image.data(), image.size()) };
            edgeist::ModelRuntime runtime;
            EXPECT_OK(runtime.init(edgeist::ModelView { model_span(frozen), edgeist::ConstByteSpan(image.data(), image.size()) }, storage, arena, *config));
            const auto& planned = runtime.memory_report();
            EXPECT_EQ(planned.gradient_bytes, frozen_full.gradient_bytes);
            EXPECT_TRUE(arena.used() >= planned.total_peak_sram_bytes);
            EXPECT_TRUE(arena.used() <= planned.total_peak_sram_bytes + 12U * alignof(std::max_align_t));
        }
#endif
    }
}

// MobileNetV1 with width multiplier 0.25 for a 96 x 96 RGB input and two classes in int8, as an
// exporter writes it (mobilenet_v1_quarter() in test_support.hpp). `trainable_head` leaves the
// classifier in the trainable image; everything else is frozen.
auto mobilenet_v1_quarter(bool trainable_head) -> BuiltModel
{
    return testsupport::mobilenet_v1_quarter(DataEncodingId::Int8, trainable_head ? ReferencePlacement::TrainableHead : ReferencePlacement::Frozen);
}

// The numbers of the worked example in doc/quantisation.md, from the planner; init() takes them
// from the arena. (The board has 640 KiB of RAM.)
void test_mobilenet_memory_for_the_board()
{
    const std::size_t kib = 1024;
    const auto inference_model = mobilenet_v1_quarter(false);
    const auto info = parse_built(inference_model);
    EXPECT_EQ(info.layers.size(), 30U);
    EXPECT_EQ(inference_model.trainable.size(), 0U);
    auto config = config_for(DataEncodingId::Int8);
    config.trainable_storage = edgeist::StorageKind::Flash;
    edgeist::MemoryReport inference;
    EXPECT_OK(edgeist::MemoryPlanner::estimate(info, config, inference));
    std::cout << "  MobileNetV1 0.25, 96x96x3, int8, all weights frozen: model image " << inference.model_flash_bytes << " bytes, activation buffers "
              << inference.activation_scratch_bytes << ", peak SRAM " << inference.total_peak_sram_bytes << "\n";
    EXPECT_EQ(inference.model_flash_bytes, 232822U);
    EXPECT_EQ(inference.trainable_storage_bytes, 0U);
    EXPECT_EQ(inference.trainable_sram_bytes, 0U);
    EXPECT_EQ(inference.activation_scratch_bytes, 2U * 16U * 48U * 48U); // the output of the first pointwise layer, twice
    EXPECT_EQ(inference.total_peak_sram_bytes, inference.activation_scratch_bytes);
    EXPECT_TRUE(inference.total_peak_sram_bytes < 640U * kib);
    std::vector<std::byte> scratch(1U << 20U);
    edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
    edgeist::FlashStorage flash { edgeist::ConstByteSpan() };
    edgeist::ModelRuntime runtime;
    EXPECT_OK(runtime.init(edgeist::ModelView { model_span(inference_model), edgeist::ConstByteSpan() }, flash, arena, config));
    EXPECT_TRUE(arena.used() >= inference.total_peak_sram_bytes && arena.used() <= inference.total_peak_sram_bytes + 4U * alignof(std::max_align_t));

    // One image through the whole network, read from flash and fed as 8-bit pixels.
    std::vector<std::uint8_t> pixels(inference_model.input_elements);
    for (std::size_t i = 0; i < pixels.size(); ++i) {
        pixels[i] = static_cast<std::uint8_t>((i * 37U + 11U) % 256U);
    }
    std::vector<float> logits(2, 0.0F);
    EXPECT_OK(runtime.inference_u8(ConstSpan<std::uint8_t>(pixels), Span<float>(logits)));
    EXPECT_TRUE(std::isfinite(logits[0]) && std::isfinite(logits[1]) && (logits[0] != 0.0F || logits[1] != 0.0F));

    // The same weights as a trainable image would need this much SRAM in addition.
    std::size_t parameter_bytes = 0;
    for (const auto& layer : info.layers) {
        parameter_bytes += layer.weights_frozen * edgeist::data_encoding_bytes(layer.data_encoding)
            + layer.bias_frozen * edgeist::data_encoding_bytes(layer.bias_encoding);
    }
    std::cout << "  parameter blocks: " << parameter_bytes << " bytes\n";
    EXPECT_EQ(parameter_bytes, 219064U); // 208112 int8 weights and 2738 float32 bias values

#if EDGEIST_ENABLE_TRAINING
    const auto head_model = mobilenet_v1_quarter(true);
    const auto head_info = parse_built(head_model);
    EXPECT_EQ(head_model.trainable.size(), 2U * 256U + 2U * sizeof(float));
    for (const auto optimizer : { edgeist::OptimizerKind::Sgd, edgeist::OptimizerKind::Adam }) {
        auto training = config_for(DataEncodingId::Int8, RuntimeMode::LastLayerTraining);
        training.loss = edgeist::LossKind::SoftmaxCrossEntropy;
        training.optimizer = optimizer;
        edgeist::MemoryReport report;
        EXPECT_OK(edgeist::MemoryPlanner::estimate(head_info, training, report));
        std::cout << "  head training, optimizer " << static_cast<int>(optimizer) << ": trainable image " << report.trainable_sram_bytes
                  << ", activation buffers " << report.activation_scratch_bytes << ", saved tensors " << report.persistent_sram_bytes
                  << ", gradient buffers " << report.temporary_bytes << ", gradients " << report.gradient_bytes << ", optimizer state "
                  << report.optimizer_state_bytes << ", peak SRAM " << report.total_peak_sram_bytes << " + " << report.trainable_sram_bytes << "\n";
        EXPECT_EQ(report.trainable_storage_bytes, 520U);
        EXPECT_EQ(report.trainable_sram_bytes, 520U);
        EXPECT_EQ(report.activation_scratch_bytes, 73728U);
        // The backward pass is the head alone, and the memory follows it (training_plan.hpp): the
        // input of the head is saved, 256 int8 values, and the two float32 gradient buffers hold
        // 256 values each. Before the memory followed the pass, the inputs of all 30 layers were
        // saved (259712 bytes) and the gradient buffers had the size of the largest tensor
        // (2 * 36864 * 4 = 294912 bytes): 630408 bytes with SGD and 634520 with Adam.
        EXPECT_EQ(report.persistent_sram_bytes, 256U);
        EXPECT_EQ(report.temporary_bytes, 2U * 256U * sizeof(float));
        EXPECT_EQ(report.total_peak_sram_bytes, optimizer == edgeist::OptimizerKind::Adam ? 82200U : 78088U);
        EXPECT_EQ(report.gradient_bytes, 514U * sizeof(float));
        EXPECT_EQ(report.optimizer_state_bytes, optimizer == edgeist::OptimizerKind::Adam ? 2U * 514U * sizeof(float) : 0U);
        EXPECT_TRUE(report.total_peak_sram_bytes + report.trainable_sram_bytes < 100U * kib);
        auto image = head_model.trainable;
        edgeist::SramStorage storage { edgeist::ByteSpan(image.data(), image.size()) };
        edgeist::ScratchArena training_arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
        edgeist::ModelRuntime trainer;
        EXPECT_OK(trainer.init(edgeist::ModelView { model_span(head_model), edgeist::ConstByteSpan(image.data(), image.size()) }, storage, training_arena,
            training));
        EXPECT_TRUE(training_arena.used() >= report.total_peak_sram_bytes
            && training_arena.used() <= report.total_peak_sram_bytes + 12U * alignof(std::max_align_t));
        // FrozenLayerTraining from the head on is the same plan; FullTraining trains the same two
        // blocks but plans the backward pass through all layers, as it always does.
        auto prefix = training;
        prefix.mode = RuntimeMode::FrozenLayerTraining;
        prefix.frozen_prefix_layers = 29;
        edgeist::MemoryReport prefix_report;
        EXPECT_OK(edgeist::MemoryPlanner::estimate(head_info, prefix, prefix_report));
        EXPECT_EQ(prefix_report.total_peak_sram_bytes, report.total_peak_sram_bytes);
        auto full = training;
        full.mode = RuntimeMode::FullTraining;
        edgeist::MemoryReport full_report;
        EXPECT_OK(edgeist::MemoryPlanner::estimate(head_info, full, full_report));
        EXPECT_EQ(full_report.gradient_bytes, report.gradient_bytes);
        EXPECT_EQ(full_report.persistent_sram_bytes, 259712U);
        EXPECT_EQ(full_report.temporary_bytes, 2U * 36864U * sizeof(float));
        EXPECT_EQ(full_report.total_peak_sram_bytes, optimizer == edgeist::OptimizerKind::Adam ? 634520U : 630408U);

        // One 8-bit frame is trained on as it is (train_sample_u8): 27648 bytes, where the float
        // sample that train_sample() takes is 110592 bytes that the application would have to
        // find beside the runtime. Both give the same loss and the same head.
        EXPECT_EQ(pixels.size(), 27648U);
        std::vector<float> as_float(pixels.size());
        for (std::size_t i = 0; i < pixels.size(); ++i) {
            as_float[i] = static_cast<float>(pixels[i]) * head_info.input_scale;
        }
        EXPECT_EQ(as_float.size() * sizeof(float), 110592U);
        const std::vector<float> target { 0.0F, 1.0F };
        float loss_u8 = 0.0F;
        EXPECT_OK(trainer.begin_micro_batch());
        EXPECT_OK(trainer.train_sample_u8(ConstSpan<std::uint8_t>(pixels), ConstSpan<float>(target), &loss_u8));
        EXPECT_OK(trainer.apply_updates(1));
        auto float_image = head_model.trainable;
        edgeist::SramStorage float_storage { edgeist::ByteSpan(float_image.data(), float_image.size()) };
        std::vector<std::byte> float_scratch(1U << 18U);
        edgeist::ScratchArena float_arena { edgeist::ByteSpan(float_scratch.data(), float_scratch.size()) };
        edgeist::ModelRuntime float_trainer;
        EXPECT_OK(float_trainer.init(edgeist::ModelView { model_span(head_model), edgeist::ConstByteSpan(float_image.data(), float_image.size()) }, float_storage,
            float_arena, training));
        float loss_float = 0.0F;
        EXPECT_OK(float_trainer.begin_micro_batch());
        EXPECT_OK(float_trainer.train_sample(ConstSpan<float>(as_float), ConstSpan<float>(target), &loss_float));
        EXPECT_OK(float_trainer.apply_updates(1));
        expect_same_bits(std::vector<float> { loss_u8 }, std::vector<float> { loss_float }, "MobileNet: train_sample_u8 against train_sample");
        EXPECT_TRUE(image == float_image);
        EXPECT_TRUE(std::isfinite(loss_u8) && loss_u8 > 0.0F);
    }

    // What fits the board: the frozen feature extractor as one inference-only runtime and the head as a
    // second runtime that is trained on its output (two layer ranges of the same model on one device).
    const std::uint32_t head_layer = 29;
    auto features_config = config_for(DataEncodingId::Int8);
    auto head_config = config_for(DataEncodingId::Int8, RuntimeMode::LastLayerTraining);
    head_config.loss = edgeist::LossKind::SoftmaxCrossEntropy;
    head_config.learning_rate = 0.05F;
    edgeist::MemoryReport features_report;
    edgeist::MemoryReport head_report;
    EXPECT_OK(edgeist::MemoryPlanner::estimate(head_info, features_config, edgeist::PartitionConfig { 0, head_layer }, features_report));
    EXPECT_OK(edgeist::MemoryPlanner::estimate(head_info, head_config, edgeist::PartitionConfig { head_layer, edgeist::kPartitionEnd }, head_report));
    std::cout << "  two runtimes: features " << features_report.total_peak_sram_bytes << " bytes, head " << head_report.total_peak_sram_bytes << " bytes\n";
    EXPECT_EQ(features_report.total_peak_sram_bytes, 73728U);
    EXPECT_EQ(head_report.total_peak_sram_bytes, 4872U);
    EXPECT_TRUE(features_report.total_peak_sram_bytes + head_report.total_peak_sram_bytes + head_report.trainable_sram_bytes < 100U * kib);
    // Two samples: the head trained this way is the head that one runtime trains in LastLayerTraining.
    TrainingPlan plan;
    plan.config = head_config;
    plan.config.micro_batch_size = 2;
    plan.targets = TargetMode::OneHot;
    plan.samples = 2;
    const auto single = train_model(head_model, plan);
    LocalPartition features(head_model, features_config, edgeist::PartitionConfig { 0, head_layer });
    LocalPartition head(head_model, plan.config, edgeist::PartitionConfig { head_layer, edgeist::kPartitionEnd });
    EXPECT_OK(head.runtime.begin_micro_batch());
    std::vector<float> losses;
    for (std::size_t sample = 0; sample < 2U; ++sample) {
        const auto input = exact_inputs(head_model.input_elements, sample);
        const auto target = exact_targets(2, sample, TargetMode::OneHot);
        std::vector<float> feature(256, 0.0F);
        std::vector<float> output(2, 0.0F);
        float loss = 0.0F;
        EXPECT_OK(features.runtime.forward_partition(ConstSpan<float>(input), Span<float>(feature)));
        EXPECT_OK(head.runtime.forward_partition(ConstSpan<float>(feature), Span<float>(output), edgeist::ForwardMode::Training));
        EXPECT_OK(head.runtime.loss_backward_partition(ConstSpan<float>(target), Span<float>(), &loss));
        losses.push_back(loss);
    }
    EXPECT_OK(head.runtime.apply_updates(2));
    expect_same_bits(losses, single.losses, "head trained by a second runtime: losses");
    EXPECT_TRUE(head.trainable == single.trainable);
    EXPECT_TRUE(head.trainable != head_model.trainable);
#endif
}

// --- What init rejects ---------------------------------------------------------------------------------------------

void test_partly_frozen_blocks_are_rejected_at_init()
{
    for (const auto block : { ParamBlock::Weights, ParamBlock::Bias }) {
        for (const auto encoding : { DataEncodingId::Float32, DataEncodingId::Int8 }) {
            auto built = build({ linear(6, 4).as_frozen(), relu(4), linear(4, 3) }, encoding);
            split_block(built, 0, block, 2);
            edgeist::ModelInfo info;
            EXPECT_OK(edgeist::validate_model(model_span(built), trainable_span(built), &info)); // valid as a format
            EXPECT_TRUE(block == ParamBlock::Weights ? (info.layers[0].weights_frozen == 22U && info.layers[0].weights_trainable == 2U)
                                                     : (info.layers[0].bias_frozen == 2U && info.layers[0].bias_trainable == 2U));
            const auto expect = [&](edgeist::Status status, const char* where) {
                if (status.code != ErrorCode::UnsupportedLayer || std::string(status.message).find("partly frozen") == std::string::npos) {
                    fail("a partly frozen block is rejected", __FILE__, __LINE__, std::string(where) + ": " + status_text(status));
                }
            };
            // At init, not at the first inference; and by everything that plans for the model.
            std::vector<RuntimeMode> modes { RuntimeMode::InferenceOnly };
#if EDGEIST_ENABLE_TRAINING
            modes.insert(modes.end(), { RuntimeMode::FullTraining, RuntimeMode::LastLayerTraining, RuntimeMode::FrozenLayerTraining });
#endif
            for (const auto mode : modes) {
                auto config = config_for(encoding, mode);
                config.loss = edgeist::LossKind::MeanSquaredError;
                auto image = built.trainable;
                std::vector<std::byte> scratch(1U << 16U);
                edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
                edgeist::SramStorage storage { edgeist::ByteSpan(image.data(), image.size()) };
                edgeist::ModelRuntime runtime;
                const edgeist::ModelView view { model_span(built), edgeist::ConstByteSpan(image.data(), image.size()) };
                expect(runtime.init(view, storage, arena, config), "init");
                expect(runtime.init(view, storage, arena, config, edgeist::PartitionConfig { 1, 3 }), "init of a partition without the layer");
                edgeist::MemoryReport report;
                expect(edgeist::MemoryPlanner::estimate(info, config, report), "memory planner");
            }
            edgeist::PartitionRange range;
            expect(edgeist::resolve_partition(info, edgeist::PartitionConfig {}, range), "resolve_partition");
            expect(edgeist::require_supported_parameter_blocks(info), "require_supported_parameter_blocks");
            EXPECT_OK(edgeist::require_supported_quantisation(info));
        }
    }
    // A frozen layer has to be stored in the execution type like a trainable one.
    const auto frozen_int8 = build({ linear(6, 4).as_frozen(), relu(4), linear(4, 3).as_frozen() }, DataEncodingId::Int8);
    auto image = frozen_int8.trainable;
    std::vector<std::byte> scratch(1U << 16U);
    edgeist::ScratchArena arena { edgeist::ByteSpan(scratch.data(), scratch.size()) };
    edgeist::SramStorage storage { edgeist::ByteSpan(image.data(), image.size()) };
    edgeist::ModelRuntime runtime;
    const edgeist::ModelView view { model_span(frozen_int8), edgeist::ConstByteSpan(image.data(), image.size()) };
    EXPECT_CODE(runtime.init(view, storage, arena, config_for(DataEncodingId::Float32)), ErrorCode::UnsupportedDataEncoding);
    EXPECT_OK(runtime.init(view, storage, arena, config_for(DataEncodingId::Int8)));
    // Frozen blocks of recurrent layers are executed like those of every other layer
    // (test_frozen_recurrent_blocks_compute_the_same).
    edgeist::ModelInfo info;
    const auto recurrent = build({ lstm(3, 4, 5).as_frozen(), linear(4, 2) }, DataEncodingId::Float32);
    EXPECT_OK(edgeist::validate_model(model_span(recurrent), trainable_span(recurrent), &info));
    EXPECT_OK(edgeist::require_supported_parameter_blocks(info));
}

// --- Updates, parameter blocks of a partition, checkpoints ----------------------------------------------------------

void test_frozen_blocks_are_not_part_of_the_trainable_image()
{
    const auto net = nets().at(0); // mlp: Linear layers 0, 2, 4
    auto built = build(with_frozen(net.spec, { 0, 2 }), DataEncodingId::Float32);
    thaw_block(built, 2, ParamBlock::Bias);
    const auto info = parse_built(built);
    // next_parameter_block lists what weight synchronisation transfers: trainable blocks only.
    edgeist::PartitionRange whole;
    EXPECT_OK(edgeist::resolve_partition(info, edgeist::PartitionConfig {}, whole));
    std::vector<edgeist::ParameterBlock> blocks;
    std::size_t cursor = 0;
    edgeist::ParameterBlock block;
    std::size_t covered = 0;
    while (edgeist::next_parameter_block(info, whole, cursor, block)) {
        blocks.push_back(block);
        covered += block.bytes;
    }
    EXPECT_EQ(blocks.size(), 3U); // bias of layer 2, weights and bias of layer 4
    EXPECT_EQ(covered, built.trainable.size());
    EXPECT_EQ(covered, (6U + 24U + 4U) * sizeof(float));
    EXPECT_TRUE(blocks[0].layer == 2U && blocks[1].layer == 4U && blocks[2].layer == 4U);
    edgeist::PartitionRange front;
    EXPECT_OK(edgeist::resolve_partition(info, edgeist::PartitionConfig { 0, 2 }, front));
    cursor = 0;
    EXPECT_TRUE(!edgeist::next_parameter_block(info, front, cursor, block)); // layer 0 is frozen altogether

#if EDGEIST_ENABLE_TRAINING
    // Training changes the trainable image and nothing else; the model image is what it was.
    const auto model_before = built.model;
    auto plan = plan_for(DataEncodingId::Float32, RuntimeMode::FullTraining, edgeist::OptimizerKind::Momentum);
    const auto run = train_model(built, plan);
    EXPECT_TRUE(built.model == model_before);
    EXPECT_TRUE(run.trainable != built.trainable);
    EXPECT_TRUE(layer_blocks(built, run.trainable, 2) != layer_blocks(built, built.trainable, 2));
    for (const auto& starts : std::vector<std::vector<std::uint32_t>> { { 0, 2 }, { 0, 3 }, { 0, 1, 4 } }) {
        const auto partitioned = train_partitioned(built, plan, starts);
        expect_same_bits(partitioned.losses, run.losses, "partitions with frozen blocks, second at " + std::to_string(starts[1]));
        EXPECT_TRUE(partitioned.trainable == run.trainable);
    }

    // A checkpoint holds the trainable image, i.e. the trainable blocks: it is as small as they are,
    // and a model restored from it computes what the trained model computes.
    edgeist::SimulatedFlashDriver flash(2048, 512, 16);
    edgeist::CheckpointManager checkpoints(flash, trainable_span(built), edgeist::model_fingerprint(model_span(built)));
    EXPECT_OK(checkpoints.init());
    edgeist::CheckpointInfo committed;
    EXPECT_OK(checkpoints.commit(edgeist::ConstByteSpan(run.trainable.data(), run.trainable.size()), &committed));
    std::vector<std::byte> restored(built.trainable.size());
    EXPECT_OK(checkpoints.load_latest(edgeist::ByteSpan(restored.data(), restored.size())));
    EXPECT_TRUE(restored == run.trainable);
    auto restored_model = built;
    restored_model.trainable = restored;
    const auto input = exact_inputs(built.input_elements, 0);
    expect_same_bits(run_model(restored_model, config_for(DataEncodingId::Float32), input).output, run.final_output, "model restored from a checkpoint");
#endif
}

// --- A cluster of nodes ---------------------------------------------------------------------------------------------
//
// One device per layer range over the in-process loopback transport, as in tests/test_distributed.cpp.

struct Device {
    std::vector<std::byte> factory;
    std::vector<std::byte> sram;
    std::vector<std::byte> scratch;
    edgeist::ScratchArena arena;
    edgeist::SramStorage storage;
    edgeist::ModelRuntime runtime;
    std::size_t flash_sectors;
    edgeist::SimulatedFlashDriver flash;
    edgeist::CheckpointManager checkpoints;
    edgeist::distributed::LoopbackTransport transport;

    Device(const BuiltModel& built, edgeist::distributed::LoopbackHub& hub, edgeist::distributed::NodeIndex index)
        : factory(built.trainable)
        , sram(built.trainable)
        , scratch(1U << 20U)
        , arena(edgeist::ByteSpan(scratch.data(), scratch.size()))
        , storage(edgeist::ByteSpan(sram.data(), sram.size()))
        , flash_sectors(std::max<std::size_t>(16U, 2U * ((built.trainable.size() + 2U * edgeist::kCheckpointHeaderBytes + 255U) / 256U)))
        , flash(flash_sectors * 256U, 256U, 16U)
        , checkpoints(flash, edgeist::ConstByteSpan(factory.data(), factory.size()), edgeist::model_fingerprint(model_span(built)))
        , transport(hub, index)
    {
    }
};

struct Cluster {
    BuiltModel built;
    std::vector<edgeist::PartitionConfig> partitions;
    edgeist::distributed::NodeConfig node_config;
    edgeist::distributed::LoopbackHub hub;
    std::vector<std::unique_ptr<Device>> devices;
    edgeist::distributed::Coordinator coordinator;
    std::vector<std::unique_ptr<edgeist::distributed::Worker>> workers;
    std::vector<std::thread> threads;
    std::vector<edgeist::Status> worker_results;

    Cluster(const BuiltModel& model, const edgeist::TrainingConfig& config, const std::vector<std::uint32_t>& starts)
        : built(model)
        , partitions(make_partitions(starts))
        , hub(static_cast<edgeist::distributed::NodeIndex>(starts.size()))
    {
        node_config.partitions = ConstSpan<edgeist::PartitionConfig>(partitions.data(), partitions.size());
        node_config.io_timeout_ms = 1000;
        node_config.flash_timeout_ms = 1000;
        worker_results.assign(starts.size(), edgeist::Status::success());
        for (std::size_t i = 0; i < starts.size(); ++i) {
            devices.push_back(std::make_unique<Device>(built, hub, static_cast<edgeist::distributed::NodeIndex>(i)));
            auto& device = *devices.back();
            const edgeist::ByteSpan image(device.sram.data(), device.sram.size());
            EXPECT_OK(device.checkpoints.init());
            EXPECT_OK(device.checkpoints.load_latest(image));
            EXPECT_OK(device.runtime.init(edgeist::ModelView { model_span(built), trainable_span(built) }, device.storage, device.arena, config, partitions[i]));
            if (i == 0) {
                EXPECT_OK(coordinator.init(device.transport, device.runtime, image, node_config, device.arena, &device.checkpoints));
            } else {
                workers.push_back(std::make_unique<edgeist::distributed::Worker>());
                EXPECT_OK(workers.back()->init(device.transport, device.runtime, image, node_config, device.arena, &device.checkpoints));
            }
        }
    }

    ~Cluster() { stop(); }

    void start()
    {
        for (std::size_t i = 0; i < workers.size(); ++i) {
            threads.emplace_back([this, i] { worker_results[i + 1U] = workers[i]->serve(3000); });
        }
    }

    // Ends the session if it is still open and waits for the worker threads.
    void stop()
    {
        if (coordinator.session_active()) {
            (void)coordinator.end_session();
        }
        for (auto& thread : threads) {
            if (thread.joinable()) {
                thread.join();
            }
        }
        threads.clear();
    }
};

// A quantised model whose feature extractor is frozen (per-channel weight scales, zero points, a
// float32 bias), and an fp32 model with a frozen layer between two trained ones.
auto quantised_frozen_model() -> BuiltModel
{
    const auto f32 = DataEncodingId::Float32;
    BuildOptions options;
    options.encoding = DataEncodingId::Int8;
    options.input_scale = 0.01F;
    options.input_zero_point = 7;
    return build_model({ conv2d(2, 4, 5, 5, 3, 1, 2)
                               .fused(ActivationKind::ReLU6)
                               .scales({ 1.0F / 90.0F, 1.0F / 120.0F, 1.0F / 150.0F, 1.0F / 200.0F })
                               .bias_as(f32)
                               .quant(0.02F, -128)
                               .as_frozen(),
                           conv2d(4, 4, 3, 3, 3, 1, 1).grouped(4).fused(ActivationKind::ReLU6).scales({ 0.01F }).bias_as(f32).quant(0.02F, -128).as_frozen(),
                           adaptive_avgpool2d(4, 3, 3, 1, 1).quant(0.01F, -128), flatten(4).quant(0.01F, -128),
                           linear(4, 3).scales({ 1.0F / 127.0F }).bias_as(f32).quant(0.03F, 3), softmax(3).quant(1.0F / 256.0F, -128) },
        options);
}

void test_cluster_with_frozen_and_quantised_models()
{
    struct Case {
        const char* name;
        BuiltModel built;
        DataEncodingId encoding;
        std::vector<std::vector<std::uint32_t>> splits;
    };
    const std::vector<Case> cases {
        { "quantised, frozen features", quantised_frozen_model(), DataEncodingId::Int8, { { 0, 2 }, { 0, 4 }, { 0, 1, 4 } } },
        { "fp32, frozen layer between trained ones", build(with_frozen({ linear(6, 8), relu(8), linear(8, 6).fused(ActivationKind::Tanh), linear(6, 4), softmax(4) }, { 2 }), DataEncodingId::Float32),
            DataEncodingId::Float32, { { 0, 2 }, { 0, 3 }, { 0, 2, 3 } } },
    };
    for (const auto& c : cases) {
        // Inference: the chain of nodes computes the bits of one runtime.
        for (const auto& starts : c.splits) {
            const std::string what = std::string(c.name) + " on " + std::to_string(starts.size()) + " nodes, second at layer " + std::to_string(starts[1]);
            Cluster cluster(c.built, config_for(c.encoding), starts);
            cluster.start();
            EXPECT_OK(cluster.coordinator.start_session());
            for (std::size_t sample = 0; sample < 3U; ++sample) {
                const auto input = exact_inputs(c.built.input_elements, sample);
                std::vector<float> actual(c.built.output_elements, 0.0F);
                EXPECT_OK(cluster.coordinator.inference(ConstSpan<float>(input), Span<float>(actual)));
                expect_same_bits(actual, run_model(c.built, config_for(c.encoding), input).output, what + " inference");
            }
            EXPECT_OK(cluster.coordinator.end_session());
            cluster.stop();
            for (std::size_t i = 1; i < starts.size(); ++i) {
                EXPECT_OK(cluster.worker_results[i]);
            }
        }
#if EDGEIST_ENABLE_TRAINING
        // Training with weight synchronisation and a commit: what one device computes, and every
        // node ends with the same trainable image, which holds the trainable blocks only.
        // The second round clips the gradient: the norm is summed over the trained blocks of all
        // nodes and the factor travels in the Update message.
        std::vector<std::byte> unclipped;
        for (const float clip_norm : { 0.0F, 0.03F }) {
            auto plan = plan_for(c.encoding, RuntimeMode::FullTraining, edgeist::OptimizerKind::Sgd);
            plan.config.gradient_clip_norm = clip_norm;
            const auto single = train_model(c.built, plan);
            EXPECT_TRUE(single.trainable != c.built.trainable);
            if (clip_norm == 0.0F) {
                unclipped = single.trainable;
            } else {
                EXPECT_TRUE(single.trainable != unclipped);
            }
            for (const auto& starts : c.splits) {
                const std::string what = std::string(c.name) + (clip_norm > 0.0F ? " trained with clipping on " : " trained on ") + std::to_string(starts.size())
                    + " nodes, second at layer " + std::to_string(starts[1]);
                Cluster cluster(c.built, plan.config, starts);
                cluster.start();
                EXPECT_OK(cluster.coordinator.start_session());
                std::vector<float> losses;
                for (std::size_t start = 0; start < plan.samples; start += plan.config.micro_batch_size) {
                    const auto count = std::min<std::size_t>(plan.config.micro_batch_size, plan.samples - start);
                    EXPECT_OK(cluster.coordinator.begin_micro_batch());
                    for (std::size_t s = start; s < start + count; ++s) {
                        const auto input = exact_inputs(c.built.input_elements, s);
                        const auto target = exact_targets(c.built.output_elements, s, plan.targets);
                        float loss = 0.0F;
                        EXPECT_OK(cluster.coordinator.train_sample(ConstSpan<float>(input), ConstSpan<float>(target), &loss));
                        losses.push_back(loss);
                    }
                    EXPECT_OK(cluster.coordinator.apply_updates(static_cast<std::uint32_t>(count)));
                }
                const auto probe = exact_inputs(c.built.input_elements, 0);
                std::vector<float> output(c.built.output_elements, 0.0F);
                EXPECT_OK(cluster.coordinator.inference(ConstSpan<float>(probe), Span<float>(output)));
                EXPECT_OK(cluster.coordinator.commit());
                expect_same_bits(losses, single.losses, what + " losses");
                expect_same_bits(output, single.final_output, what + " output");
                for (std::size_t node = 0; node < starts.size(); ++node) {
                    if (cluster.devices[node]->sram != single.trainable) {
                        fail("every node holds the trained image after the commit", __FILE__, __LINE__, what + ", node " + std::to_string(node));
                    }
                }
                EXPECT_OK(cluster.coordinator.end_session());
                cluster.stop();
                for (std::size_t i = 1; i < starts.size(); ++i) {
                    EXPECT_OK(cluster.worker_results[i]);
                }
            }
        }
#endif
    }
}

} // namespace

int main()
{
    RUN_TEST(test_frozen_and_trainable_models_compute_the_same);
    RUN_TEST(test_all_frozen_model_runs_from_flash);
    RUN_TEST(test_frozen_recurrent_blocks_compute_the_same);
    RUN_TEST(test_memory_report_counts_trainable_blocks_only);
    RUN_TEST(test_mobilenet_memory_for_the_board);
    RUN_TEST(test_partly_frozen_blocks_are_rejected_at_init);
    RUN_TEST(test_frozen_blocks_are_not_part_of_the_trainable_image);
    RUN_TEST(test_cluster_with_frozen_and_quantised_models);
#if EDGEIST_ENABLE_TRAINING
    RUN_TEST(test_golden_head_behind_frozen_layers);
    RUN_TEST(test_golden_frozen_layer_between_trained_layers);
    RUN_TEST(test_head_behind_frozen_layers_equals_last_layer_training);
    RUN_TEST(test_one_block_of_a_layer_trained);
    RUN_TEST(test_modes_and_frozen_blocks_agree_on_what_is_trained);
    RUN_TEST(test_gradient_clipping_covers_trained_blocks);
    RUN_TEST(test_training_with_frozen_recurrent_blocks);
#endif
    return testsupport::finish("frozen block");
}
