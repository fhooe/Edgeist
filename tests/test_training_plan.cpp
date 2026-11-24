// Memory of partial training (runtime/include/edgeist/runtime/training_plan.hpp,
// doc/on_device_training.md): the backward pass of a model ends at the first layer that the
// training mode trains, and what a runtime keeps for the pass follows it.
//
//   - plan_backward(): which layers of a layer range the pass is planned for, in every mode and
//     for every partition, against a table that the test derives itself;
//   - what the plan saves: FullTraining and inference plans are what they are for a pass through
//     all layers, the two partial modes keep copies, gradient buffers, gradient slots, pooling
//     indices and dropout masks for the layers of the pass only, and a partition in front of the
//     first trained layer keeps nothing for a backward pass;
//   - MemoryPlanner::estimate is what ModelRuntime::init reports and takes from the arena;
//   - the shortened plan computes the bits of the whole one: the reference is the same model with
//     the layers in front of the first trained layer frozen, trained in FullTraining, which plans
//     the pass through all layers;
//   - the gradient at the input of a range can be asked for exactly where the pass is planned
//     through all layers of the range.
#include "random_tensors.hpp"
#include "test_support.hpp"

namespace {

using namespace testsupport;
using edgeist::ActivationKind;
using edgeist::ConstSpan;
using edgeist::DataEncodingId;
using edgeist::ErrorCode;
using edgeist::RuntimeMode;
using edgeist::Span;

struct Net {
    const char* name;
    std::vector<LayerSpec> spec;
    std::vector<std::size_t> with_params;
    edgeist::LossKind loss;
    TargetMode targets;
};

auto nets() -> std::vector<Net>
{
    return {
        { "mlp", { linear(6, 8), relu(8), linear(8, 6), tanh_layer(6), linear(6, 4), softmax(4) }, { 0, 2, 4 }, edgeist::LossKind::CrossEntropy,
            TargetMode::OneHot },
        // Two max-pooling layers and two dropout layers, so that some lie in front of the pass and some in it.
        { "conv",
            { conv2d(2, 4, 8, 8, 3, 1, 1), relu(256), maxpool2d(4, 8, 8, 2, 2), dropout(64, 0.25F), conv2d(4, 4, 4, 4, 3, 1, 1).fused(ActivationKind::ReLU6),
                maxpool2d(4, 4, 4, 2, 2), flatten(16), dropout(16, 0.5F), linear(16, 5), relu(5), linear(5, 3), softmax(3) },
            { 0, 4, 8, 10 }, edgeist::LossKind::CrossEntropy, TargetMode::OneHot },
        // Tensor 2 (the output of layer 1) is held from layer 2 to the Add in layer 5; tensor 7 from layer 7 to the Add in layer 9.
        { "skip",
            { linear(4, 8), relu(8), linear(8, 8), relu(8), linear(8, 8), add(8, 1, 4), linear(8, 8).fused(ActivationKind::Tanh), linear(8, 8), relu(8),
                add(8, 6, 8), linear(8, 3) },
            { 0, 2, 4, 6, 7, 10 }, edgeist::LossKind::MeanSquaredError, TargetMode::Regression },
        // Starts with layers that have nothing to train.
        { "flatten first", { flatten(6), relu(6), linear(6, 5), relu(5), linear(5, 3), softmax(3) }, { 2, 4 }, edgeist::LossKind::CrossEntropy, TargetMode::OneHot },
    };
}

auto config_for(const Net& net, DataEncodingId encoding, RuntimeMode mode, std::uint32_t prefix = 0, edgeist::OptimizerKind optimizer = edgeist::OptimizerKind::Sgd)
    -> edgeist::TrainingConfig
{
    edgeist::TrainingConfig config;
    config.mode = mode;
    config.inference_data_type = edgeist::data_encoding_to_numeric_type(encoding);
    config.training_data_type = config.inference_data_type;
    config.quantization.weight_scale = kTestParamScale;
    config.quantization.bias_scale = kTestParamScale;
    config.optimizer = optimizer;
    config.loss = net.loss;
    config.learning_rate = optimizer == edgeist::OptimizerKind::Adam ? 0.01F : 0.05F;
    config.micro_batch_size = 2;
    config.frozen_prefix_layers = prefix;
    return config;
}

struct Mode {
    const char* name;
    RuntimeMode mode;
    std::uint32_t prefix;
};

auto modes() -> std::vector<Mode>
{
    std::vector<Mode> all { { "inference", RuntimeMode::InferenceOnly, 0 } };
#if EDGEIST_ENABLE_TRAINING
    all.push_back({ "full", RuntimeMode::FullTraining, 0 });
    all.push_back({ "last layer", RuntimeMode::LastLayerTraining, 0 });
    for (const std::uint32_t prefix : { 0U, 1U, 3U, 5U, 8U, 20U }) {
        all.push_back({ "frozen prefix", RuntimeMode::FrozenLayerTraining, prefix });
    }
#endif
    return all;
}

// The whole model and both sides of every valid cut.
auto partitions_of(const edgeist::ModelInfo& info) -> std::vector<edgeist::PartitionConfig>
{
    std::vector<std::uint32_t> cuts(info.layers.size());
    std::size_t count = 0;
    EXPECT_OK(edgeist::valid_partition_cuts(info, Span<std::uint32_t>(cuts), count));
    std::vector<edgeist::PartitionConfig> partitions { edgeist::PartitionConfig {} };
    for (std::size_t i = 0; i < count; ++i) {
        partitions.push_back({ 0U, cuts[i] });
        partitions.push_back({ cuts[i], edgeist::kPartitionEnd });
    }
    return partitions;
}

// The first layer that the mode trains, written down without the runtime.
auto first_trained_of(const Net& net, const edgeist::TrainingConfig& config) -> std::size_t
{
    if (config.mode == RuntimeMode::InferenceOnly) {
        return net.spec.size();
    }
    if (config.mode == RuntimeMode::LastLayerTraining) {
        return net.with_params.back();
    }
    for (const auto layer : net.with_params) {
        if (config.mode == RuntimeMode::FullTraining || layer >= config.frozen_prefix_layers) {
            return layer;
        }
    }
    return net.spec.size();
}

// --- The plan ------------------------------------------------------------------------------------------------

void test_backward_plan_of_every_mode_and_partition()
{
    std::size_t whole_pass = 0;
    std::size_t shortened = 0;
    std::size_t none = 0;
    for (const auto& net : nets()) {
        const auto built = build_model(net.spec);
        const auto info = parse_built(built);
        for (const auto& mode : modes()) {
            const auto config = config_for(net, DataEncodingId::Float32, mode.mode, mode.prefix);
            const std::size_t first_trained = first_trained_of(net, config);
            EXPECT_EQ(edgeist::first_trained_layer(info, config), first_trained);
            for (const auto partition : partitions_of(info)) {
                edgeist::PartitionRange range;
                EXPECT_OK(edgeist::resolve_partition(info, partition, range));
                const auto plan = edgeist::plan_backward(info, range, config);
                const std::string what = std::string(net.name) + ", " + mode.name + " " + std::to_string(mode.prefix) + ", layers " + std::to_string(range.first)
                    + " to " + std::to_string(range.last);
                // The table of training_plan.hpp.
                std::size_t expected = range.last;
                if (mode.mode == RuntimeMode::FullTraining || (mode.mode != RuntimeMode::InferenceOnly && first_trained <= range.first)) {
                    expected = range.first;
                } else if (mode.mode != RuntimeMode::InferenceOnly && first_trained < range.last) {
                    expected = first_trained;
                }
                if (plan.first_layer != expected || plan.first_trained != first_trained || plan.runs != (expected < range.last)
                    || plan.input_gradient != (expected == range.first && expected < range.last)) {
                    fail("the backward pass is planned as the table says", __FILE__, __LINE__, what + ": first layer " + std::to_string(plan.first_layer));
                }
                whole_pass += plan.input_gradient ? 1U : 0U;
                shortened += plan.runs && !plan.input_gradient ? 1U : 0U;
                none += plan.runs ? 0U : 1U;
                for (std::size_t layer = range.first; layer < range.last; ++layer) {
                    EXPECT_TRUE(plan.runs_through(layer) == (layer >= expected));
                }
                // Somebody reads the gradient of a tensor when its producer is part of the pass, or
                // when it is the input of a range whose pass gets that far.
                for (std::size_t tensor = range.first; tensor <= range.last; ++tensor) {
                    const bool read = expected < range.last && (tensor > expected || (tensor == expected && expected == range.first));
                    EXPECT_TRUE(plan.gradient_is_read(tensor) == read);
                }
                // The runtime plans with it and says so.
                LocalPartition node(built, config, partition);
                EXPECT_TRUE(node.runtime.provides_input_gradient() == plan.input_gradient);
                EXPECT_TRUE(node.runtime.needs_output_gradient() == (first_trained < range.last));
                EXPECT_TRUE(node.runtime.input_gradient_is_needed() == (first_trained < range.first));
                // Whoever needs a gradient at its input gets it from the partition behind.
                EXPECT_TRUE(!node.runtime.input_gradient_is_needed() || node.runtime.provides_input_gradient());
            }
        }
    }
    EXPECT_TRUE(none >= 20U);
#if EDGEIST_ENABLE_TRAINING
    EXPECT_TRUE(whole_pass >= 50U && shortened >= 50U);
#else
    EXPECT_EQ(whole_pass + shortened, 0U);
#endif
    // The two plans that need no mode.
    edgeist::PartitionRange range;
    range.first = 3;
    range.last = 7;
    EXPECT_TRUE(!edgeist::BackwardPlan::none(range).runs && !edgeist::BackwardPlan::none(range).runs_through(6));
    EXPECT_TRUE(edgeist::BackwardPlan::all(range).input_gradient && edgeist::BackwardPlan::all(range).runs_through(3));
    EXPECT_TRUE(edgeist::BackwardPlan::all(range).gradient_is_read(3) && !edgeist::BackwardPlan::none(range).gradient_is_read(7));
    // plan_graph refuses a plan that does not belong to the range.
    const auto built = build_model(nets().at(0).spec);
    const auto info = parse_built(built);
    edgeist::PartitionRange whole;
    EXPECT_OK(edgeist::resolve_partition(info, edgeist::PartitionConfig {}, whole));
    edgeist::GraphPlan graph;
    auto wrong = edgeist::BackwardPlan::all(whole);
    wrong.first_layer = info.layers.size() + 1U;
    EXPECT_CODE(edgeist::plan_graph(info, whole, wrong, Span<edgeist::TensorPlan>(), graph), ErrorCode::InvalidArgument);
    wrong = edgeist::BackwardPlan::all(whole);
    wrong.runs = false;
    EXPECT_CODE(edgeist::plan_graph(info, whole, wrong, Span<edgeist::TensorPlan>(), graph), ErrorCode::InvalidArgument);
}

// --- What the plan keeps -----------------------------------------------------------------------------------------

// What a runtime keeps for the backward pass of [range.first, range.last) that begins at layer
// `pass_first`, summed up from the layers in plain loops. Chains and graphs: a copy of the first
// input of every layer of the pass but Add, and of the output of a layer of the pass with a fused
// activation unless a copy of that tensor is kept anyway or it is the output of the range.
struct Kept {
    std::size_t saved_elements { 0 };
    std::size_t gradient_elements { 0 }; // each of the two buffers
    std::size_t argmax_elements { 0 };
    std::size_t mask_bytes { 0 };
};

auto kept_for(const edgeist::ModelInfo& info, const edgeist::PartitionRange& range, std::size_t pass_first, bool training) -> Kept
{
    Kept kept;
    if (!training) {
        return kept;
    }
    std::vector<bool> saved(info.layers.size() + 1U, false);
    std::size_t shared_argmax = 0;
    std::size_t shared_masks = 0;
    for (std::size_t i = range.first; i < range.last; ++i) {
        const auto& layer = info.layers[i];
        const auto in = edgeist::tensor_elements_or_zero(layer.input);
        const auto out = edgeist::tensor_elements_or_zero(layer.output);
        const bool pool = layer.id == edgeist::LayerId::MaxPool2d;
        const bool drop = layer.id == edgeist::LayerId::Dropout;
        if (i < pass_first) {
            shared_argmax = std::max(shared_argmax, pool ? out : 0U);
            shared_masks = std::max(shared_masks, drop ? in : 0U);
            continue;
        }
        kept.gradient_elements = std::max({ kept.gradient_elements, in, out });
        kept.argmax_elements += pool ? out : 0U;
        kept.mask_bytes += drop ? in : 0U;
        if (layer.id != edgeist::LayerId::Add) {
            saved[edgeist::input_tensor(layer, 0U)] = true;
        }
        if (layer.activation != ActivationKind::None && i + 1U < range.last) {
            saved[edgeist::output_tensor(i)] = true;
        }
    }
    for (std::size_t tensor = range.first; tensor < range.last; ++tensor) {
        if (saved[tensor]) {
            kept.saved_elements += tensor == range.first ? range.input_elements : edgeist::tensor_elements_or_zero(info.layers[tensor - 1U].output);
        }
    }
    if (range.owns_last_layer) {
        kept.gradient_elements = std::max(kept.gradient_elements, range.output_elements); // the model output and the loss gradient
    }
    kept.argmax_elements += shared_argmax;
    kept.mask_bytes += shared_masks;
    return kept;
}

void test_memory_follows_the_backward_pass()
{
    std::size_t compared = 0;
    std::size_t smaller = 0;
    std::size_t nothing_kept = 0;
    for (const auto& net : nets()) {
        for (const auto encoding : { DataEncodingId::Float32, DataEncodingId::Float16, DataEncodingId::Int8 }) {
            const auto built = build_model(net.spec, encoding);
            const auto info = parse_built(built);
            const std::size_t element = edgeist::data_encoding_bytes(encoding);
            for (const auto& mode : modes()) {
                for (const auto optimizer : { edgeist::OptimizerKind::Sgd, edgeist::OptimizerKind::Adam }) {
                    const auto config = config_for(net, encoding, mode.mode, mode.prefix, optimizer);
                    const bool training = mode.mode != RuntimeMode::InferenceOnly;
                    const std::size_t first_trained = first_trained_of(net, config);
                    for (const auto partition : partitions_of(info)) {
                        edgeist::PartitionRange range;
                        EXPECT_OK(edgeist::resolve_partition(info, partition, range));
                        const std::string what = std::string(net.name) + ", type " + std::to_string(static_cast<int>(encoding)) + ", " + mode.name + " "
                            + std::to_string(mode.prefix) + ", layers " + std::to_string(range.first) + " to " + std::to_string(range.last);
                        std::size_t pass_first = range.last;
                        if (training) {
                            pass_first = (mode.mode == RuntimeMode::FullTraining || first_trained <= range.first) ? range.first : std::min(first_trained, range.last);
                        }
                        const auto kept = kept_for(info, range, pass_first, training);
                        edgeist::MemoryReport report;
                        EXPECT_OK(edgeist::MemoryPlanner::estimate(info, config, partition, report));
                        // Saved tensors and dropout masks; the two gradient buffers and the pooling indices.
                        if (report.persistent_sram_bytes != kept.saved_elements * element + kept.mask_bytes
                            || report.temporary_bytes != 2U * kept.gradient_elements * sizeof(float) + kept.argmax_elements * sizeof(std::uint32_t)) {
                            fail("the report counts what the backward pass keeps", __FILE__, __LINE__,
                                what + ": persistent " + std::to_string(report.persistent_sram_bytes) + ", temporary " + std::to_string(report.temporary_bytes));
                        }
                        // The pass through all layers of the range, as FullTraining plans it: never less.
                        auto full = config;
                        full.mode = training ? RuntimeMode::FullTraining : RuntimeMode::InferenceOnly;
                        edgeist::MemoryReport whole;
                        EXPECT_OK(edgeist::MemoryPlanner::estimate(info, full, partition, whole));
                        EXPECT_EQ(report.activation_scratch_bytes, whole.activation_scratch_bytes);
                        EXPECT_EQ(report.activation_hold_bytes, whole.activation_hold_bytes);
                        EXPECT_TRUE(report.persistent_sram_bytes <= whole.persistent_sram_bytes && report.temporary_bytes <= whole.temporary_bytes
                            && report.gradient_hold_bytes <= whole.gradient_hold_bytes);
                        if (pass_first == range.first && training) {
                            EXPECT_EQ(report.persistent_sram_bytes, whole.persistent_sram_bytes);
                            EXPECT_EQ(report.temporary_bytes, whole.temporary_bytes);
                            EXPECT_EQ(report.gradient_hold_bytes, whole.gradient_hold_bytes);
                        }
                        smaller += report.persistent_sram_bytes + report.temporary_bytes + report.gradient_hold_bytes
                                < whole.persistent_sram_bytes + whole.temporary_bytes + whole.gradient_hold_bytes
                            ? 1U
                            : 0U;
                        // A partition in front of the first trained layer has no backward pass: beside the
                        // forward pass it only keeps the block that its pooling and dropout layers write to.
                        if (training && pass_first == range.last && !range.owns_last_layer) {
                            EXPECT_EQ(kept.saved_elements + kept.gradient_elements, 0U);
                            EXPECT_EQ(report.gradient_bytes + report.optimizer_state_bytes + report.gradient_hold_bytes, 0U);
                            EXPECT_EQ(report.total_peak_sram_bytes,
                                report.activation_scratch_bytes + report.activation_hold_bytes + kept.mask_bytes + kept.argmax_elements * sizeof(std::uint32_t));
                            ++nothing_kept;
                        }
                        // init reports the estimate and takes it from the arena (plus padding in front of
                        // at most nine aligned blocks, and the index scratch of an inference runtime).
                        LocalPartition node(built, config, partition);
                        if (node.runtime.memory_report().to_json() != report.to_json()) {
                            fail("init reports the estimate", __FILE__, __LINE__, what);
                        }
                        std::size_t unreported = 0;
                        for (std::size_t i = range.first; i < range.last && !training; ++i) {
                            if (info.layers[i].id == edgeist::LayerId::MaxPool2d) {
                                unreported = std::max(unreported, edgeist::tensor_elements_or_zero(info.layers[i].output) * sizeof(std::uint32_t));
                            }
                        }
                        const auto planned = report.total_peak_sram_bytes + unreported;
                        if (node.arena.used() < planned || node.arena.used() - planned > 9U * (alignof(std::max_align_t) - 1U)) {
                            fail("init takes the estimate from the arena", __FILE__, __LINE__,
                                what + ": used " + std::to_string(node.arena.used()) + ", planned " + std::to_string(planned));
                        }
                        ++compared;
                    }
                }
            }
        }
    }
#if EDGEIST_ENABLE_TRAINING
    EXPECT_TRUE(compared >= 500U);
    EXPECT_TRUE(smaller >= 300U && nothing_kept >= 100U);
#else
    // Inference plans only: every network, type and partition once per optimizer setting.
    EXPECT_TRUE(compared >= 100U);
    EXPECT_EQ(smaller + nothing_kept, 0U);
#endif
}

#if EDGEIST_ENABLE_TRAINING
// A skip connection that starts in front of the first trained layer: the held tensor keeps its
// hold slot for the forward pass, and no gradient slot, because nobody reads the sum.
void test_gradient_slots_follow_the_backward_pass()
{
    const auto net = nets().at(2); // skip
    const auto built = build_model(net.spec);
    const auto info = parse_built(built);
    struct Case {
        std::uint32_t prefix;
        std::size_t gradient_slot_elements; // of the two held tensors, 8 values each
    };
    // First trained layer 0: both gradients are read. 2 or 4: tensor 2 is produced by layer 1, in
    // front of the pass; tensor 7 behind it. 7: tensor 7 is the input of the first trained layer,
    // and what that layer and the Add pass back to it is read by nobody. 10: the head alone.
    for (const auto& c : { Case { 0, 16 }, Case { 2, 8 }, Case { 4, 8 }, Case { 6, 8 }, Case { 7, 0 }, Case { 10, 0 } }) {
        const auto config = config_for(net, DataEncodingId::Float32, RuntimeMode::FrozenLayerTraining, c.prefix);
        edgeist::MemoryReport report;
        EXPECT_OK(edgeist::MemoryPlanner::estimate(info, config, report));
        // The two hold slots of the forward pass do not overlap in time and share one slot of 8 values.
        EXPECT_EQ(report.activation_hold_bytes, 8U * sizeof(float));
        edgeist::PartitionRange range;
        EXPECT_OK(edgeist::resolve_partition(info, edgeist::PartitionConfig {}, range));
        std::vector<edgeist::TensorPlan> tensors(info.layers.size() + 1U);
        edgeist::GraphPlan graph;
        EXPECT_OK(edgeist::plan_graph(info, range, edgeist::plan_backward(info, range, config), Span<edgeist::TensorPlan>(tensors), graph));
        const std::size_t held = (tensors[2].gradient_held ? 8U : 0U) + (tensors[7].gradient_held ? 8U : 0U);
        EXPECT_EQ(held, c.gradient_slot_elements);
        EXPECT_TRUE(tensors[2].hold_slot != edgeist::kNoTensorIndex && tensors[7].hold_slot != edgeist::kNoTensorIndex);
        EXPECT_EQ(report.gradient_hold_bytes, graph.gradient_hold_elements * sizeof(float));
        EXPECT_EQ(report.gradient_hold_bytes, c.gradient_slot_elements != 0U ? 8U * sizeof(float) : 0U); // one shared slot, or none
    }
}

// --- The shortened plan computes what the whole one computes -------------------------------------------------------

auto frozen_in_front(std::vector<LayerSpec> spec, const std::vector<std::size_t>& with_params, std::size_t first_trained) -> std::vector<LayerSpec>
{
    for (const auto layer : with_params) {
        if (layer < first_trained) {
            spec.at(layer) = spec.at(layer).as_frozen();
        }
    }
    return spec;
}

// Bytes of the trainable blocks of the layers from `first` on, in layer order.
auto blocks_from(const BuiltModel& built, const std::vector<std::byte>& image, std::size_t first) -> std::vector<std::byte>
{
    const auto info = parse_built(built);
    std::vector<std::byte> bytes;
    for (std::size_t i = first; i < info.layers.size(); ++i) {
        const auto& layer = info.layers[i];
        const auto append = [&](std::size_t offset, std::size_t count, DataEncodingId encoding) {
            const auto size = count * edgeist::data_encoding_bytes(encoding);
            bytes.insert(bytes.end(), image.begin() + static_cast<std::ptrdiff_t>(offset), image.begin() + static_cast<std::ptrdiff_t>(offset + size));
        };
        append(layer.offsets.weightsTrainableOffset, layer.weights_trainable, layer.data_encoding);
        append(layer.offsets.biasTrainableOffset, layer.bias_trainable, layer.bias_encoding);
    }
    return bytes;
}

// FrozenLayerTraining keeps nothing for the layers in front of the first trained layer. The same
// layers are trained when the blocks in front of it are frozen in the model image and the mode is
// FullTraining, and FullTraining plans the backward pass through all layers: both must give the
// same losses, the same trained blocks and the same output. One runtime, and every pair of
// partitions (which hand the dropout generator on as a cluster does).
void test_shortened_pass_computes_the_bits_of_the_whole_pass()
{
    std::size_t runs = 0;
    for (const auto& net : nets()) {
        for (const auto encoding : { DataEncodingId::Float32, DataEncodingId::Int8 }) {
            for (const auto first_trained : net.with_params) {
                for (const auto optimizer : { edgeist::OptimizerKind::Sgd, edgeist::OptimizerKind::Adam }) {
                    const std::string what = std::string(net.name) + ", type " + std::to_string(static_cast<int>(encoding)) + ", trained from layer "
                        + std::to_string(first_trained) + ", optimizer " + std::to_string(static_cast<int>(optimizer));
                    TrainingPlan shortened;
                    shortened.config = config_for(net, encoding, RuntimeMode::FrozenLayerTraining, static_cast<std::uint32_t>(first_trained), optimizer);
                    shortened.targets = net.targets;
                    shortened.samples = 6;
                    TrainingPlan whole = shortened;
                    whole.config.mode = RuntimeMode::FullTraining;
                    const auto trainable = build_model(net.spec, encoding);
                    const auto frozen = build_model(frozen_in_front(net.spec, net.with_params, first_trained), encoding);

                    const auto reference = train_model(frozen, whole);
                    const auto actual = train_model(trainable, shortened);
                    expect_same_bits(actual.losses, reference.losses, what + ": losses");
                    expect_same_bits(actual.final_output, reference.final_output, what + ": output");
                    if (blocks_from(trainable, actual.trainable, first_trained) != reference.trainable) {
                        fail("the shortened pass trains what the whole pass trains", __FILE__, __LINE__, what);
                    }
                    EXPECT_TRUE(reference.trainable != frozen.trainable);
                    // Less memory for it, unless the first layer of the model is the first trained layer.
                    edgeist::MemoryReport small;
                    edgeist::MemoryReport large;
                    EXPECT_OK(edgeist::MemoryPlanner::estimate(parse_built(trainable), shortened.config, small));
                    EXPECT_OK(edgeist::MemoryPlanner::estimate(parse_built(frozen), whole.config, large));
                    EXPECT_TRUE(first_trained == 0U ? small.total_peak_sram_bytes == large.total_peak_sram_bytes
                                                    : small.total_peak_sram_bytes < large.total_peak_sram_bytes);
                    // LastLayerTraining is the same plan as a prefix that ends at the last layer with parameters.
                    if (first_trained == net.with_params.back()) {
                        auto last = shortened;
                        last.config.mode = RuntimeMode::LastLayerTraining;
                        const auto head = train_model(trainable, last);
                        expect_same_bits(head.losses, reference.losses, what + ": last layer, losses");
                        EXPECT_TRUE(head.trainable == actual.trainable);
                        edgeist::MemoryReport last_report;
                        EXPECT_OK(edgeist::MemoryPlanner::estimate(parse_built(trainable), last.config, last_report));
                        EXPECT_TRUE(last_report.to_json() == small.to_json());
                    }
                    // In two partitions at every valid cut.
                    if (optimizer == edgeist::OptimizerKind::Sgd) {
                        for (const auto partition : partitions_of(parse_built(trainable))) {
                            if (partition.first_layer == 0U) {
                                continue;
                            }
                            const auto split = train_partitioned(trainable, shortened, { 0U, partition.first_layer });
                            expect_same_bits(split.losses, reference.losses, what + ": cut at " + std::to_string(partition.first_layer) + ", losses");
                            if (blocks_from(trainable, split.trainable, first_trained) != reference.trainable) {
                                fail("partitions with a shortened pass train what the whole pass trains", __FILE__, __LINE__,
                                    what + ", cut at " + std::to_string(partition.first_layer));
                            }
                            EXPECT_TRUE(split.input_gradients.empty() == (first_trained != 0U));
                        }
                    }
                    ++runs;
                }
            }
        }
    }
    EXPECT_TRUE(runs >= 2U * 2U * 15U);
}

// --- Asking for the gradient at the input of a range ---------------------------------------------------------------

void test_input_gradient_where_the_pass_is_planned()
{
    const auto net = nets().at(0); // mlp: Linear layers 0, 2, 4
    const auto built = build_model(net.spec);
    const auto input = exact_inputs(6, 1);
    const auto target = exact_targets(4, 1, net.targets);
    const auto forward = [&](LocalPartition& node, const std::vector<float>& in) {
        std::vector<float> out(node.runtime.partition_output_elements(), 0.0F);
        EXPECT_OK(node.runtime.forward_partition(ConstSpan<float>(in), Span<float>(out), edgeist::ForwardMode::Training));
        return out;
    };
    // The whole model: FullTraining returns the gradient at the model input, and so does a mode
    // whose first trained layer is layer 0. The bits are the same.
    std::vector<float> reference;
    for (const auto& mode : { Mode { "full", RuntimeMode::FullTraining, 0 }, Mode { "frozen prefix", RuntimeMode::FrozenLayerTraining, 0 } }) {
        LocalPartition node(built, config_for(net, DataEncodingId::Float32, mode.mode, mode.prefix), edgeist::PartitionConfig {});
        EXPECT_TRUE(node.runtime.provides_input_gradient());
        (void)forward(node, input);
        std::vector<float> gradient(6, 0.0F);
        EXPECT_OK(node.runtime.loss_backward_partition(ConstSpan<float>(target), Span<float>(gradient)));
        EXPECT_TRUE(std::any_of(gradient.begin(), gradient.end(), [](float v) { return v != 0.0F; }));
        if (reference.empty()) {
            reference = gradient;
        }
        expect_same_bits(gradient, reference, std::string("gradient at the model input, ") + mode.name);
    }
    // Modes that train from a later layer on keep nothing for the layers in front of it.
    for (const auto& mode : { Mode { "last layer", RuntimeMode::LastLayerTraining, 0 }, Mode { "frozen prefix", RuntimeMode::FrozenLayerTraining, 1 },
             Mode { "frozen prefix", RuntimeMode::FrozenLayerTraining, 20 } }) {
        LocalPartition node(built, config_for(net, DataEncodingId::Float32, mode.mode, mode.prefix), edgeist::PartitionConfig {});
        EXPECT_TRUE(!node.runtime.provides_input_gradient());
        (void)forward(node, input);
        std::vector<float> gradient(6, 7.0F);
        const auto status = node.runtime.loss_backward_partition(ConstSpan<float>(target), Span<float>(gradient));
        EXPECT_CODE(status, ErrorCode::InvalidArgument);
        EXPECT_TRUE(std::string(status.message).find("no backward pass is planned through its first layers") != std::string::npos);
        EXPECT_TRUE(std::all_of(gradient.begin(), gradient.end(), [](float v) { return v == 7.0F; })); // nothing was written
        EXPECT_EQ(node.runtime.stats().trained_samples, 0U);
        // The forward is used up; the sample is replayed without the request.
        EXPECT_CODE(node.runtime.loss_backward_partition(ConstSpan<float>(target), Span<float>()), ErrorCode::InvalidArgument);
        (void)forward(node, input);
        EXPECT_OK(node.runtime.loss_backward_partition(ConstSpan<float>(target), Span<float>()));
        EXPECT_EQ(node.runtime.stats().trained_samples, 1U);
    }

    // Three partitions, trained from layer 2 on (FrozenLayerTraining with a prefix of 2):
    //   [0, 2)  in front of the first trained layer: no backward pass, no gradient in or out;
    //   [2, 4)  begins with the first trained layer: needs the gradient at its output, and its pass
    //           reaches its first layer, so it could return the one at its input (nobody needs it);
    //   [4, 6)  behind it: must deliver the gradient at its input.
    const auto config = config_for(net, DataEncodingId::Float32, RuntimeMode::FrozenLayerTraining, 2);
    LocalPartition front(built, config, edgeist::PartitionConfig { 0, 2 });
    LocalPartition middle(built, config, edgeist::PartitionConfig { 2, 4 });
    LocalPartition back(built, config, edgeist::PartitionConfig { 4, edgeist::kPartitionEnd });
    EXPECT_TRUE(!front.runtime.provides_input_gradient() && !front.runtime.needs_output_gradient() && !front.runtime.input_gradient_is_needed());
    EXPECT_TRUE(middle.runtime.provides_input_gradient() && middle.runtime.needs_output_gradient() && !middle.runtime.input_gradient_is_needed());
    EXPECT_TRUE(back.runtime.provides_input_gradient() && back.runtime.needs_output_gradient() && back.runtime.input_gradient_is_needed());
    // The partition in front has no memory for a backward pass at all.
    EXPECT_EQ(front.runtime.memory_report().total_peak_sram_bytes, front.runtime.memory_report().activation_scratch_bytes);
    const auto a = forward(front, input);
    const auto b = forward(middle, a);
    (void)forward(back, b);
    std::vector<float> at_back(6, 0.0F);
    std::vector<float> at_middle(8, 0.0F);
    EXPECT_OK(back.runtime.loss_backward_partition(ConstSpan<float>(target), Span<float>(at_back)));
    EXPECT_OK(middle.runtime.backward_partition(ConstSpan<float>(at_back), Span<float>(at_middle)));
    EXPECT_TRUE(std::any_of(at_middle.begin(), at_middle.end(), [](float v) { return v != 0.0F; }));
    // Asked for the gradient at its input, the partition in front says that it has no pass; given
    // a gradient that it does not need, or none, it closes its forward and counts the sample.
    std::vector<float> at_front(6, 0.0F);
    EXPECT_CODE(front.runtime.backward_partition(ConstSpan<float>(at_middle), Span<float>(at_front)), ErrorCode::InvalidArgument);
    (void)forward(front, input);
    EXPECT_OK(front.runtime.backward_partition(ConstSpan<float>(at_middle), Span<float>()));
    (void)forward(front, input);
    EXPECT_OK(front.runtime.backward_partition(ConstSpan<float>(), Span<float>()));
    EXPECT_EQ(front.runtime.stats().trained_samples, 2U);
}
#endif

} // namespace

int main()
{
    RUN_TEST(test_backward_plan_of_every_mode_and_partition);
    RUN_TEST(test_memory_follows_the_backward_pass);
#if EDGEIST_ENABLE_TRAINING
    RUN_TEST(test_gradient_slots_follow_the_backward_pass);
    RUN_TEST(test_shortened_pass_computes_the_bits_of_the_whole_pass);
    RUN_TEST(test_input_gradient_where_the_pass_is_planned);
#endif
    return testsupport::finish("training plan");
}
