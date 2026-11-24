// Partition images (doc/file_format.md, section 3.3): the model image and the trainable image of
// one node of a cluster, which hold the parameter blocks of the node's own layers only, and the
// headers and predecessor tables of every layer.
//
//   - cutting: write_partition_image() for every partition that a model can be divided into
//     (chains, a residual graph, a recurrent stack, int8 with weight scales and frozen blocks);
//     what an image holds and what not; the windows of a table form the complete trainable
//     image; the planning functions see the model as the complete image does;
//   - reading: ModelView::validate accepts partition images and turns down broken ones;
//   - the runtime and the memory planner: a partition image runs its own layers only, with the
//     bits of the complete image (inference and training);
//   - the cluster (loopback transport, a thread per worker): every node holds only its partition
//     image; inference, training, read_trainable(), commit, reboot from the checkpoints and the
//     handshake, bit for bit against one device; mixed with a coordinator that holds the
//     complete image.
#include "random_tensors.hpp"
#include "test_support.hpp"

#include "edgeist/distributed/host_loopback.hpp"
#include "edgeist/distributed/node.hpp"

#include <map>
#include <memory>
#include <thread>

namespace {

using namespace testsupport;
using namespace edgeist::distributed;
using edgeist::ByteSpan;
using edgeist::ConstByteSpan;
using edgeist::ConstSpan;
using edgeist::DataEncodingId;
using edgeist::ErrorCode;
using edgeist::ModelInfo;
using edgeist::PartitionConfig;
using edgeist::PartitionImages;
using edgeist::Span;
using edgeist::Status;

void expect_status(Status status, ErrorCode code, const std::string& message_part, const std::string& name)
{
    if (status.code != code || status.message.find(message_part) == std::string_view::npos) {
        fail("status has the expected code and message", __FILE__, __LINE__,
            name + ": got " + status_text(status) + ", expected " + std::string(edgeist::to_string(code)) + " with \"" + message_part + "\"");
    }
}

auto span_of(const std::vector<std::byte>& bytes) -> ConstByteSpan { return ConstByteSpan(bytes.data(), bytes.size()); }

auto same_shape(const edgeist::TensorShape& a, const edgeist::TensorShape& b) -> bool
{
    return a.channels == b.channels && a.height == b.height && a.width == b.width;
}

auto validate(const PartitionImages& images, ModelInfo* info = nullptr) -> Status
{
    return edgeist::validate_model(span_of(images.model), span_of(images.trainable), info);
}

auto info_of(const BuiltModel& built) -> ModelInfo
{
    ModelInfo info;
    EXPECT_OK(edgeist::validate_model(model_span(built), trainable_span(built), &info));
    return info;
}

auto info_of(const PartitionImages& images) -> ModelInfo
{
    ModelInfo info;
    EXPECT_OK(validate(images, &info));
    return info;
}

auto cut(const BuiltModel& built, PartitionConfig partition) -> PartitionImages
{
    PartitionImages images;
    EXPECT_OK(edgeist::write_partition_image(model_span(built), trainable_span(built), partition, images));
    return images;
}

auto inference_config(DataEncodingId encoding) -> edgeist::TrainingConfig
{
    edgeist::TrainingConfig config;
    config.mode = edgeist::RuntimeMode::InferenceOnly;
    config.inference_data_type = edgeist::data_encoding_to_numeric_type(encoding);
    config.training_data_type = config.inference_data_type;
    config.quantization.weight_scale = kTestParamScale;
    config.quantization.bias_scale = kTestParamScale;
    return config;
}

// Every boundary a partition may begin or end at: 0, the valid cuts, the layer count.
auto boundaries(const ModelInfo& info) -> std::vector<std::uint32_t>
{
    std::vector<std::uint32_t> cuts(info.layers.size());
    std::size_t count = 0;
    EXPECT_OK(edgeist::valid_partition_cuts(info, Span<std::uint32_t>(cuts.data(), cuts.size()), count));
    cuts.resize(count);
    cuts.insert(cuts.begin(), 0U);
    cuts.push_back(static_cast<std::uint32_t>(info.layers.size()));
    return cuts;
}

auto split_name(const std::vector<std::uint32_t>& starts) -> std::string
{
    std::string name = "split";
    for (const auto start : starts) {
        name += " " + std::to_string(start);
    }
    return name;
}

// --- Models ------------------------------------------------------------------------------------

const std::vector<LayerSpec> kMlp { linear(6, 8), relu(8), linear(8, 6), relu(6), linear(6, 4), softmax(4) };
const std::vector<LayerSpec> kConv { conv2d(1, 2, 6, 6, 3, 0, 1), relu(32), maxpool2d(2, 4, 4, 2, 2), flatten(8), linear(8, 3), softmax(3) };
// A skip from layer 1 to layer 4: cuts 3 and 4 lie inside it.
const std::vector<LayerSpec> kResidual { linear(6, 8), relu(8), linear(8, 8), relu(8), add(8, 1, 3), linear(8, 4), softmax(4) };
// The feature layers frozen in the model image, the head in the trainable image: the nodes in
// front of the head have nothing to train and an empty trainable image.
const std::vector<LayerSpec> kFrozenFeatures { linear(6, 8).as_frozen(), relu(8), linear(8, 6).as_frozen(), relu(6), linear(6, 4), softmax(4) };
const std::vector<LayerSpec> kRecurrent { lstm(3, 5, 6).sequences(), gru(5, 4, 6), linear(4, 3) };

struct NamedModel {
    std::string name;
    BuiltModel built;
    edgeist::TrainingConfig inference;
};

auto models() -> std::vector<NamedModel>
{
    std::vector<NamedModel> list;
    for (const auto encoding : { DataEncodingId::Float32, DataEncodingId::Float16, DataEncodingId::Int8 }) {
        list.push_back({ "mlp " + type_name(edgeist::data_encoding_to_numeric_type(encoding)), build_model(kMlp, encoding), inference_config(encoding) });
    }
    list.push_back({ "conv", build_model(kConv), inference_config(DataEncodingId::Float32) });
    list.push_back({ "residual", build_model(kResidual), inference_config(DataEncodingId::Float32) });
    list.push_back({ "frozen features", build_model(kFrozenFeatures), inference_config(DataEncodingId::Float32) });
    list.push_back({ "recurrent", build_model(kRecurrent), inference_config(DataEncodingId::Float32) });
    // int8 with a scale per tensor, weight scales per output channel, a float32 bias, frozen
    // features in the model image and a trainable classifier.
    auto mobilenet_config = inference_config(DataEncodingId::Int8);
    list.push_back({ "mobilenet int8", mobilenet_v1_quarter(DataEncodingId::Int8, ReferencePlacement::TrainableHead), mobilenet_config });
    return list;
}

// --- Cutting -------------------------------------------------------------------------------------

void expect_same_layer(const edgeist::LayerInfo& a, const edgeist::LayerInfo& b, const std::string& what)
{
    std::size_t in_a = 0;
    std::size_t in_b = 0;
    std::size_t out_a = 0;
    std::size_t out_b = 0;
    EXPECT_OK(a.input_elements(in_a));
    EXPECT_OK(b.input_elements(in_b));
    EXPECT_OK(a.output_elements(out_a));
    EXPECT_OK(b.output_elements(out_b));
    const bool same = a.id == b.id && a.layer_nr == b.layer_nr && a.predecessor_count == b.predecessor_count && a.predecessors == b.predecessors
        && a.header_bytes == b.header_bytes && in_a == in_b && out_a == out_b && a.second_input_elements == b.second_input_elements
        && a.data_encoding == b.data_encoding && a.bias_encoding == b.bias_encoding && a.weights_frozen == b.weights_frozen
        && a.weights_trainable == b.weights_trainable && a.bias_frozen == b.bias_frozen && a.bias_trainable == b.bias_trainable
        && a.offsets.weightsTrainableOffset == b.offsets.weightsTrainableOffset && a.offsets.biasTrainableOffset == b.offsets.biasTrainableOffset
        && a.kernel == b.kernel && a.dilation == b.dilation && a.groups == b.groups && a.activation == b.activation && a.output_scale == b.output_scale
        && a.output_zero_point == b.output_zero_point && a.weight_scale_count == b.weight_scale_count && a.hidden_size == b.hidden_size
        && a.time_steps == b.time_steps && a.return_sequences == b.return_sequences;
    if (!same) {
        fail("the partition image describes the layer as the complete image does", __FILE__, __LINE__, what);
    }
}

void test_every_partition_of_a_model_can_be_cut()
{
    std::size_t images_cut = 0;
    for (const auto& model : models()) {
        const auto& built = model.built;
        const auto info = info_of(built);
        const auto bounds = boundaries(info);
        const auto complete_crc = edgeist::crc32(trainable_span(built));
        for (std::size_t i = 0; i + 1U < bounds.size(); ++i) {
            for (std::size_t j = i + 1U; j < bounds.size(); ++j) {
                const PartitionConfig partition { bounds[i], bounds[j] };
                const std::string what = model.name + " [" + std::to_string(bounds[i]) + ", " + std::to_string(bounds[j]) + ")";
                const auto images = cut(built, partition);
                ModelInfo part;
                EXPECT_OK(validate(images, &part));
                ++images_cut;
                const auto& image = part.partition_image;
                EXPECT_TRUE(image.partial);
                EXPECT_EQ(image.first_layer, bounds[i]);
                EXPECT_EQ(image.last_layer, bounds[j]);
                EXPECT_EQ(image.complete_model_bytes, built.model.size());
                EXPECT_EQ(image.complete_trainable_bytes, built.trainable.size());
                EXPECT_EQ(image.complete_model_crc, edgeist::model_fingerprint(model_span(built)));
                EXPECT_EQ(image.complete_trainable_crc, complete_crc);
                EXPECT_EQ(edgeist::complete_model_fingerprint(part, span_of(images.model)), edgeist::model_fingerprint(model_span(built)));
                EXPECT_EQ(edgeist::complete_model_fingerprint(info, model_span(built)), edgeist::model_fingerprint(model_span(built)));

                // The model header and every layer header as in the complete image.
                EXPECT_EQ(part.layers.size(), info.layers.size());
                EXPECT_TRUE(same_shape(part.input, info.input) && same_shape(part.output, info.output));
                EXPECT_EQ(part.input_scale, info.input_scale);
                EXPECT_EQ(part.input_zero_point, info.input_zero_point);
                edgeist::ModelView view(span_of(images.model), span_of(images.trainable));
                EXPECT_OK(view.validate());
                edgeist::ModelView complete_view(model_span(built), trainable_span(built));
                EXPECT_OK(complete_view.validate());
                for (std::size_t l = 0; l < part.layers.size() && l < info.layers.size(); ++l) {
                    const auto& layer = part.layers[l];
                    const auto& original = info.layers[l];
                    expect_same_layer(layer, original, what + " layer " + std::to_string(l));
                    const bool own = l >= bounds[i] && l < bounds[j];
                    EXPECT_EQ(part.holds_parameters(l), own);
                    EXPECT_TRUE(info.holds_parameters(l));
                    EXPECT_EQ(layer.file_offset % 4U, 0U);
                    if (own) {
                        // Frozen blocks and weight scales: the bytes of the complete image.
                        EXPECT_EQ(layer.next_file_offset - layer.file_offset, edgeist::align_up(original.next_file_offset - original.file_offset, 4U));
                        EXPECT_TRUE(std::equal(built.model.begin() + static_cast<std::ptrdiff_t>(original.file_offset),
                            built.model.begin() + static_cast<std::ptrdiff_t>(original.next_file_offset),
                            images.model.begin() + static_cast<std::ptrdiff_t>(layer.file_offset)));
                        for (std::size_t k = 0; k < layer.weight_scale_count; ++k) {
                            float a = 0.0F;
                            float b = 0.0F;
                            EXPECT_OK(view.weight_scale(layer, k, a));
                            EXPECT_OK(complete_view.weight_scale(original, k, b));
                            EXPECT_EQ(bits_of(a), bits_of(b));
                        }
                    } else {
                        // Header and predecessor table only; no offset points into the layer.
                        EXPECT_EQ(layer.next_file_offset - layer.file_offset,
                            edgeist::align_up(layer.header_bytes + 2U * static_cast<std::size_t>(layer.predecessor_count), 4U));
                        EXPECT_EQ(layer.offsets.weightsFrozenOffset, 0U);
                        EXPECT_EQ(layer.offsets.biasFrozenOffset, 0U);
                        EXPECT_EQ(layer.weight_scales_offset, 0U);
                        if (layer.weight_scale_count != 0U) {
                            float scale = 0.0F;
                            EXPECT_CODE(view.weight_scale(layer, 0, scale), ErrorCode::OutOfBounds);
                        }
                    }
                }
                // The trainable image is the window of the partition in the complete one.
                std::size_t offset = 0;
                std::size_t bytes = 0;
                EXPECT_OK(edgeist::trainable_window(info, bounds[i], bounds[j], offset, bytes));
                EXPECT_EQ(image.trainable_offset, offset);
                EXPECT_EQ(images.trainable.size(), bytes);
                EXPECT_TRUE(std::equal(images.trainable.begin(), images.trainable.end(), built.trainable.begin() + static_cast<std::ptrdiff_t>(offset)));
                std::size_t same_offset = 0;
                std::size_t same_bytes = 0;
                EXPECT_OK(edgeist::trainable_window(part, bounds[i], bounds[j], same_offset, same_bytes));
                EXPECT_EQ(same_offset, offset);
                EXPECT_EQ(same_bytes, bytes);

                // The planning functions see the model as the complete image does.
                EXPECT_TRUE(boundaries(part) == bounds);
                edgeist::PartitionRange own_range;
                edgeist::PartitionRange reference;
                EXPECT_OK(edgeist::resolve_partition(part, partition, own_range));
                EXPECT_OK(edgeist::resolve_partition(info, partition, reference));
                EXPECT_TRUE(own_range.first == reference.first && own_range.last == reference.last && own_range.input_elements == reference.input_elements
                    && own_range.output_elements == reference.output_elements && own_range.owns_last_layer == reference.owns_last_layer);
                for (std::size_t a = 0; a + 1U < bounds.size(); ++a) {
                    for (std::size_t b = a + 1U; b < bounds.size(); ++b) {
                        if (bounds.size() > 8U && a != 0U && b + 1U != bounds.size() && a != i) {
                            continue; // a model with many cuts: the ranges that touch its ends, and those that begin with this one
                        }
                        const PartitionConfig other { bounds[a], bounds[b] };
                        edgeist::PartitionRange described;
                        EXPECT_OK(edgeist::describe_partition(part, other, described));
                        if (a != i || b != j) {
                            expect_status(edgeist::resolve_partition(part, other, described), ErrorCode::InvalidArgument, "partition image", what + " runs another range");
                        }
                    }
                }
                edgeist::MemoryReport own_plan;
                edgeist::MemoryReport complete_plan;
                EXPECT_OK(edgeist::MemoryPlanner::estimate(part, model.inference, partition, own_plan));
                EXPECT_OK(edgeist::MemoryPlanner::estimate(info, model.inference, partition, complete_plan));
                EXPECT_EQ(own_plan.model_flash_bytes, images.model.size());
                EXPECT_EQ(own_plan.trainable_storage_bytes, images.trainable.size());
                EXPECT_EQ(own_plan.total_peak_sram_bytes, complete_plan.total_peak_sram_bytes);
                EXPECT_EQ(own_plan.activation_scratch_bytes, complete_plan.activation_scratch_bytes);
                EXPECT_EQ(own_plan.activation_hold_bytes, complete_plan.activation_hold_bytes);
                if (bounds[i] != 0U || bounds[j] != info.layers.size()) {
                    edgeist::MemoryReport whole;
                    expect_status(edgeist::MemoryPlanner::estimate(part, model.inference, whole), ErrorCode::InvalidArgument, "partition image",
                        what + " planned as the whole model");
                }
                // A partition image is cut out of the complete image only.
                PartitionImages again;
                expect_status(edgeist::write_partition_image(span_of(images.model), span_of(images.trainable), partition, again), ErrorCode::InvalidArgument,
                    "partition image already", what + " cut again");
            }
        }
        // The windows of a table lie one behind the other and form the complete trainable image:
        // one node per segment between two neighbouring boundaries.
        std::vector<std::byte> joined;
        for (std::size_t i = 0; i + 1U < bounds.size(); ++i) {
            const auto images = cut(built, PartitionConfig { bounds[i], bounds[i + 1U] });
            joined.insert(joined.end(), images.trainable.begin(), images.trainable.end());
        }
        EXPECT_TRUE(joined == built.trainable);
    }
    EXPECT_TRUE(images_cut >= 60U);
    std::cout << "    " << images_cut << " partition images cut and checked\n";
}

void test_what_cannot_be_cut()
{
    const auto built = build_model(kMlp);
    PartitionImages images;
    expect_status(edgeist::write_partition_image(model_span(built), trainable_span(built), PartitionConfig { 2, 2 }, images), ErrorCode::InvalidArgument,
        "non-empty", "empty range");
    expect_status(edgeist::write_partition_image(model_span(built), trainable_span(built), PartitionConfig { 4, 7 }, images), ErrorCode::InvalidArgument,
        "non-empty", "range behind the model");
    // A partition cannot begin or end inside a skip connection.
    const auto residual = build_model(kResidual);
    expect_status(edgeist::write_partition_image(model_span(residual), trainable_span(residual), PartitionConfig { 3, 7 }, images),
        ErrorCode::InvalidArgument, "skip connection", "cut inside a skip");
    expect_status(edgeist::write_partition_image(model_span(residual), trainable_span(residual), PartitionConfig { 0, 4 }, images),
        ErrorCode::InvalidArgument, "skip connection", "end inside a skip");
    // Layout 2 has no flags field.
    BuildOptions layout2;
    layout2.layout = edgeist::kFormatLayout2;
    const auto old = build_model(kMlp, layout2);
    expect_status(edgeist::write_partition_image(model_span(old), trainable_span(old), PartitionConfig { 0, 2 }, images), ErrorCode::InvalidArgument,
        "layout 3", "layout 2");
    // A trainable image whose blocks are not stored in the order of the layers has no window per
    // partition: here the weights of layer 0 move behind the blocks of layer 4.
    auto shuffled = build_model({ linear(6, 8).as_frozen(), relu(8), linear(8, 6), relu(6), linear(6, 4), softmax(4) });
    thaw_block(shuffled, 0, ParamBlock::Weights);
    EXPECT_OK(edgeist::validate_model(model_span(shuffled), trainable_span(shuffled)));
    expect_status(edgeist::write_partition_image(model_span(shuffled), trainable_span(shuffled), PartitionConfig { 0, 2 }, images),
        ErrorCode::InvalidArgument, "order of the layers", "blocks out of order");
    // ... while the whole model is one window.
    EXPECT_OK(edgeist::write_partition_image(model_span(shuffled), trainable_span(shuffled), PartitionConfig { 0, edgeist::kPartitionEnd }, images));
    // A broken complete image is turned down with the reader's status.
    auto broken = built;
    broken.model[2] = std::byte { 0 };
    EXPECT_CODE(edgeist::write_partition_image(model_span(broken), trainable_span(broken), PartitionConfig { 0, 2 }, images), ErrorCode::InvalidModel);
}

// --- Reading -------------------------------------------------------------------------------------

// The images of layers [2, 5) of the MLP with a changed descriptor, model header or layer.
struct Patchable {
    BuiltModel complete = build_model(kMlp);
    PartitionImages images = cut(complete, PartitionConfig { 2, 5 });

    [[nodiscard]] auto descriptor_offset() const -> std::size_t
    {
        return sizeof(edgeist::ModelHeaderV3) + complete.layer_offsets.size() * sizeof(std::uint32_t);
    }
    template <typename Change>
    [[nodiscard]] auto with_descriptor(Change&& change) const -> PartitionImages
    {
        auto copy = images;
        edgeist::PartitionDescriptorV3 descriptor {};
        std::memcpy(&descriptor, copy.model.data() + descriptor_offset(), sizeof(descriptor));
        change(descriptor);
        std::memcpy(copy.model.data() + descriptor_offset(), &descriptor, sizeof(descriptor));
        return copy;
    }
    // The header of layer `index` (a Linear layer) of the partition image.
    template <typename Change>
    [[nodiscard]] auto with_linear(std::size_t index, Change&& change) const -> PartitionImages
    {
        auto copy = images;
        const auto info = info_of(images);
        edgeist::LinearHeaderV3 header {};
        std::memcpy(&header, copy.model.data() + info.layers[index].file_offset, sizeof(header));
        change(header);
        std::memcpy(copy.model.data() + info.layers[index].file_offset, &header, sizeof(header));
        return copy;
    }
};

void test_broken_partition_images_are_turned_down()
{
    const Patchable p;
    EXPECT_OK(validate(p.images));
    const auto check = [](const PartitionImages& images, ErrorCode code, const std::string& part, const std::string& name) {
        expect_status(validate(images), code, part, name);
    };
    check(p.with_descriptor([](auto& d) { d.descriptorBytes = 36; }), ErrorCode::InvalidModel, "unknown size", "descriptor size");
    check(p.with_descriptor([](auto& d) { d.reserved = 1; }), ErrorCode::InvalidModel, "reserved field of the partition descriptor", "reserved");
    check(p.with_descriptor([](auto& d) { d.lastLayer = d.firstLayer; }), ErrorCode::InvalidModel, "no layer range", "empty range");
    check(p.with_descriptor([](auto& d) { d.lastLayer = 7; }), ErrorCode::InvalidModel, "no layer range", "range behind the model");
    check(p.with_descriptor([](auto& d) { d.trainableOffset = d.completeTrainableBytes; }), ErrorCode::InvalidModel, "outside the complete trainable image",
        "window behind the complete image");
    // The descriptor names a window that is not the window of its layers.
    {
        auto moved = p.with_descriptor([](auto& d) {
            d.trainableOffset += 4U;
            d.trainableBytes -= 4U;
        });
        moved.trainable.erase(moved.trainable.begin(), moved.trainable.begin() + 4);
        check(moved, ErrorCode::OutOfBounds, "outside trainable storage", "shifted window");
    }
    {
        auto shorter = p.with_descriptor([](auto& d) { d.trainableBytes -= 4U; });
        shorter.trainable.resize(shorter.trainable.size() - 4U);
        check(shorter, ErrorCode::OutOfBounds, "outside trainable storage", "shorter window");
    }
    {
        // The last window reaches to the end of the complete image: 4 bytes more of both is a
        // consistent image, 4 bytes more of the complete image alone is not.
        auto longer = p.with_descriptor([](auto& d) {
            d.trainableBytes += 4U;
            d.completeTrainableBytes += 4U;
        });
        longer.trainable.resize(longer.trainable.size() + 4U);
        EXPECT_OK(validate(longer));
        auto gap = p.with_descriptor([](auto& d) {
            d.trainableBytes += 4U;
            d.completeTrainableBytes += 8U;
        });
        gap.trainable.resize(gap.trainable.size() + 4U);
        check(gap, ErrorCode::InvalidModel, "not the window of its layers", "window that ends in front of the next one");
    }
    // The trainable image of another partition, or the complete one.
    check(PartitionImages { p.images.model, p.complete.trainable }, ErrorCode::InvalidModel, "does not belong to this partition image", "complete trainable image");
    check(PartitionImages { p.images.model, cut(p.complete, PartitionConfig { 0, 2 }).trainable }, ErrorCode::InvalidModel, "does not belong",
        "trainable image of another partition");
    // Bit 0 of the flags is the only known one.
    {
        auto flags = p.images;
        edgeist::ModelHeaderV3 header {};
        std::memcpy(&header, flags.model.data(), sizeof(header));
        header.flags = 3;
        std::memcpy(flags.model.data(), &header, sizeof(header));
        check(flags, ErrorCode::InvalidModel, "unknown flag bits", "flag bit 1");
        header.flags = 1;
        header.headerSize = static_cast<std::uint16_t>(header.headerSize - 4U);
        std::memcpy(flags.model.data(), &header, sizeof(header));
        check(flags, ErrorCode::InvalidModel, "no room for the partition descriptor", "header size");
    }
    // A layer outside the partition has no blocks of its own: layer 0 is a Linear layer.
    check(p.with_linear(0, [](auto& h) { h.offsets.weightsFrozenOffset = 8; }), ErrorCode::InvalidModel, "frozen block and mask offsets must be 0",
        "frozen offset outside the partition");
    check(p.with_linear(0, [](auto& h) { h.offsets.biasMaskOffset = 8; }), ErrorCode::InvalidModel, "frozen block and mask offsets must be 0",
        "mask offset outside the partition");
    check(p.with_linear(0, [](auto& h) { h.quant.weightScalesOffset = 8; }), ErrorCode::InvalidModel, "weight scales offset must be 0",
        "weight scales outside the partition");
    // ... and its trainable blocks lie in the complete image, outside the window.
    check(p.with_linear(0, [](auto& h) { h.offsets.weightsTrainableOffset = 4000U; }), ErrorCode::OutOfBounds, "outside the complete trainable image",
        "block behind the complete image");
    const auto window_start = static_cast<std::uint32_t>(info_of(p.images).partition_image.trainable_offset);
    check(p.with_linear(0, [window_start](auto& h) { h.offsets.biasTrainableOffset = window_start; }), ErrorCode::InvalidModel,
        "lies in the trainable window", "block of another node in the window");
    // A layer of the partition keeps its blocks in the window.
    check(p.with_linear(2, [](auto& h) { h.offsets.weightsTrainableOffset = 0U; }), ErrorCode::OutOfBounds, "outside trainable storage",
        "own block in front of the window");
}

// --- The runtime ----------------------------------------------------------------------------------

// One node of an in-process chain: the partition image, its trainable image as storage, a runtime.
struct ImageNode {
    PartitionImages images;
    std::vector<std::byte> scratch;
    edgeist::ScratchArena arena;
    edgeist::SramStorage storage;
    edgeist::ModelRuntime runtime;

    ImageNode(PartitionImages images_, const edgeist::TrainingConfig& config, PartitionConfig partition)
        : images(std::move(images_))
        , scratch(1U << 20U)
        , arena(ByteSpan(scratch.data(), scratch.size()))
        , storage(ByteSpan(images.trainable.data(), images.trainable.size()))
    {
        EXPECT_OK(runtime.init(edgeist::ModelView { span_of(images.model), span_of(images.trainable) }, storage, arena, config, partition));
    }
};

// One ImageNode per segment of `starts` (as make_partitions()).
auto image_nodes(const BuiltModel& built, const edgeist::TrainingConfig& config, const std::vector<std::uint32_t>& starts)
    -> std::vector<std::unique_ptr<ImageNode>>
{
    std::vector<std::unique_ptr<ImageNode>> nodes;
    for (const auto& partition : make_partitions(starts)) {
        nodes.push_back(std::make_unique<ImageNode>(cut(built, partition), config, partition));
    }
    return nodes;
}

auto forward_chain(std::vector<std::unique_ptr<ImageNode>>& nodes, std::vector<float> activation, edgeist::ForwardMode mode) -> std::vector<float>
{
    for (auto& node : nodes) {
        std::vector<float> next(node->runtime.partition_output_elements(), 0.0F);
        EXPECT_OK(node->runtime.forward_partition(ConstSpan<float>(activation), Span<float>(next), mode));
        activation = std::move(next);
    }
    return activation;
}

// Valid tables of a model: two nodes at every valid cut, and one node per segment.
auto tables_of(const ModelInfo& info) -> std::vector<std::vector<std::uint32_t>>
{
    const auto bounds = boundaries(info);
    std::vector<std::vector<std::uint32_t>> tables;
    for (std::size_t i = 1; i + 1U < bounds.size(); ++i) {
        tables.push_back({ 0U, bounds[i] });
    }
    tables.push_back(std::vector<std::uint32_t>(bounds.begin(), bounds.end() - 1));
    return tables;
}

void test_partition_images_infer_like_the_complete_image()
{
    std::size_t runs = 0;
    for (const auto& model : models()) {
        const auto& built = model.built;
        const auto info = info_of(built);
        LocalPartition single(built, model.inference, PartitionConfig {});
        for (const auto& starts : tables_of(info)) {
            auto nodes = image_nodes(built, model.inference, starts);
            for (std::size_t sample = 0; sample < 2U; ++sample) {
                const auto input = exact_inputs(built.input_elements, sample);
                std::vector<float> expected(built.output_elements, 0.0F);
                EXPECT_OK(single.runtime.inference(ConstSpan<float>(input), Span<float>(expected)));
                expect_same_bits(forward_chain(nodes, input, edgeist::ForwardMode::Inference), expected, model.name + " " + split_name(starts));
            }
            ++runs;
        }
    }
    std::cout << "    " << runs << " partitionings with partition images\n";

    // A runtime runs the layers of its partition image, nothing else.
    const auto built = build_model(kMlp);
    const auto images = cut(built, PartitionConfig { 2, 4 });
    auto trainable = images.trainable;
    std::vector<std::byte> scratch(1U << 20U);
    edgeist::ScratchArena arena { ByteSpan(scratch.data(), scratch.size()) };
    edgeist::SramStorage storage { ByteSpan(trainable.data(), trainable.size()) };
    edgeist::ModelRuntime runtime;
    const edgeist::ModelView view { span_of(images.model), span_of(trainable) };
    const auto config = inference_config(DataEncodingId::Float32);
    expect_status(runtime.init(view, storage, arena, config), ErrorCode::InvalidArgument, "partition image", "the whole model");
    expect_status(runtime.init(view, storage, arena, config, PartitionConfig { 2, 5 }), ErrorCode::InvalidArgument, "partition image", "a longer range");
    expect_status(runtime.init(view, storage, arena, config, PartitionConfig { 0, 2 }), ErrorCode::InvalidArgument, "partition image", "another range");
    EXPECT_OK(runtime.init(view, storage, arena, config, PartitionConfig { 2, 4 }));
    // The image of the whole model is a partition image like the others and runs everything.
    const auto whole = cut(built, PartitionConfig { 0, edgeist::kPartitionEnd });
    auto whole_trainable = whole.trainable;
    EXPECT_TRUE(whole_trainable == built.trainable);
    edgeist::SramStorage whole_storage { ByteSpan(whole_trainable.data(), whole_trainable.size()) };
    edgeist::ModelRuntime whole_runtime;
    EXPECT_OK(whole_runtime.init(edgeist::ModelView { span_of(whole.model), span_of(whole_trainable) }, whole_storage, arena, config));
    const auto input = exact_inputs(built.input_elements, 3);
    std::vector<float> a(built.output_elements, 0.0F);
    std::vector<float> b(built.output_elements, 0.0F);
    EXPECT_OK(whole_runtime.inference(ConstSpan<float>(input), Span<float>(a)));
    EXPECT_OK(run_model(built, config, input).status);
    expect_same_bits(a, run_model(built, config, input).output, "image of the whole model");
}

#if EDGEIST_ENABLE_TRAINING
struct TrainCase {
    std::string name;
    std::vector<LayerSpec> spec;
    edgeist::TrainingConfig config;
    TargetMode targets { TargetMode::OneHot };
};

auto train_config(edgeist::OptimizerKind optimizer, edgeist::LossKind loss, DataEncodingId encoding = DataEncodingId::Float32) -> edgeist::TrainingConfig
{
    auto config = inference_config(encoding);
    config.mode = edgeist::RuntimeMode::FullTraining;
    config.optimizer = optimizer;
    config.loss = loss;
    config.learning_rate = optimizer == edgeist::OptimizerKind::Adam ? 0.01F : 0.05F;
    config.micro_batch_size = 2;
    return config;
}

auto train_cases() -> std::vector<TrainCase>
{
    std::vector<TrainCase> cases;
    cases.push_back({ "mlp sgd", kMlp, train_config(edgeist::OptimizerKind::Sgd, edgeist::LossKind::CrossEntropy) });
    cases.push_back({ "mlp adam fp16", kMlp, train_config(edgeist::OptimizerKind::Adam, edgeist::LossKind::CrossEntropy, DataEncodingId::Float16) });
    cases.push_back({ "residual momentum", kResidual, train_config(edgeist::OptimizerKind::Momentum, edgeist::LossKind::CrossEntropy) });
    auto head = train_config(edgeist::OptimizerKind::Sgd, edgeist::LossKind::CrossEntropy);
    head.mode = edgeist::RuntimeMode::LastLayerTraining;
    cases.push_back({ "frozen features, head", kFrozenFeatures, head });
    auto recurrent = train_config(edgeist::OptimizerKind::Adam, edgeist::LossKind::SoftmaxCrossEntropy);
    recurrent.bptt_window = 4;
    recurrent.gradient_clip_norm = 0.5F;
    cases.push_back({ "recurrent adam, clipped", kRecurrent, recurrent });
    return cases;
}

// Trains over one ImageNode per segment; returns losses, the trained trainable images of the
// nodes, one behind the other, and the output for sample 0.
auto train_on_partition_images(const BuiltModel& built, const TrainCase& c, const std::vector<std::uint32_t>& starts, std::size_t samples) -> TrainingRun
{
    TrainingRun result;
    auto nodes = image_nodes(built, c.config, starts);
    const std::size_t batch = c.config.micro_batch_size;
    for (std::size_t start = 0; start < samples; start += batch) {
        for (auto& node : nodes) {
            EXPECT_OK(node->runtime.begin_micro_batch());
        }
        const auto count = std::min<std::size_t>(batch, samples - start);
        for (std::size_t s = start; s < start + count; ++s) {
            (void)forward_chain(nodes, exact_inputs(built.input_elements, s), edgeist::ForwardMode::Training);
            float loss = 0.0F;
            (void)backward_through_partitions(nodes, exact_targets(built.output_elements, s, c.targets), &loss);
            result.losses.push_back(loss);
        }
        // Gradient clipping over all partitions, as the coordinator of a cluster does it.
        float factor = 1.0F;
        if (c.config.gradient_clip_norm > 0.0F) {
            float sum = 0.0F;
            for (auto& node : nodes) {
                EXPECT_OK(node->runtime.gradient_square_sum(static_cast<std::uint32_t>(count), sum));
            }
            factor = edgeist::ModelRuntime::gradient_clip_factor(c.config.gradient_clip_norm, sum);
        }
        for (auto& node : nodes) {
            EXPECT_OK(node->runtime.apply_clipped_updates(static_cast<std::uint32_t>(count), factor));
        }
    }
    for (auto& node : nodes) {
        result.trainable.insert(result.trainable.end(), node->images.trainable.begin(), node->images.trainable.end());
    }
    result.final_output = forward_chain(nodes, exact_inputs(built.input_elements, 0), edgeist::ForwardMode::Inference);
    return result;
}

void test_partition_images_train_like_the_complete_image()
{
    constexpr std::size_t kSamples = 6;
    for (const auto& c : train_cases()) {
        BuildOptions options;
        options.encoding = edgeist::numeric_type_to_data_encoding(c.config.training_data_type);
        const auto built = build_model(c.spec, options);
        TrainingPlan plan;
        plan.config = c.config;
        plan.samples = kSamples;
        plan.targets = c.targets;
        const auto single = train_model(built, plan);
        for (const auto& starts : tables_of(info_of(built))) {
            const auto run = train_on_partition_images(built, c, starts, kSamples);
            const std::string what = c.name + " " + split_name(starts);
            expect_same_bits(run.losses, single.losses, what + " losses");
            EXPECT_TRUE(run.trainable == single.trainable);
            expect_same_bits(run.final_output, single.final_output, what + " output");
        }
    }
}
#endif

// --- The cluster -------------------------------------------------------------------------------------

// One device of a cluster with the images it embeds: its partition image, or the complete image.
struct Device {
    PartitionImages images; // what the firmware of this device would embed
    std::vector<std::byte> sram;
    std::vector<std::byte> scratch;
    edgeist::ScratchArena arena;
    edgeist::SramStorage storage;
    edgeist::ModelRuntime runtime;
    std::size_t flash_sectors;
    edgeist::SimulatedFlashDriver flash;
    edgeist::CheckpointManager checkpoints;
    LoopbackTransport transport;

    Device(PartitionImages images_, LoopbackHub& hub, NodeIndex index)
        : images(std::move(images_))
        , sram(images.trainable)
        , scratch(1U << 20U)
        , arena(ByteSpan(scratch.data(), scratch.size()))
        , storage(ByteSpan(sram.data(), sram.size()))
        , flash_sectors(std::max<std::size_t>(16U, 2U * ((images.trainable.size() + 2U * edgeist::kCheckpointHeaderBytes + 255U) / 256U)))
        , flash(flash_sectors * 256U, 256U, 16U)
        , checkpoints(flash, span_of(images.trainable), edgeist::model_fingerprint(span_of(images.model)))
        , transport(hub, index)
    {
    }

    [[nodiscard]] auto image() -> ByteSpan { return ByteSpan(sram.data(), sram.size()); }

    // What a freshly booted device loads from its flash.
    [[nodiscard]] auto committed(edgeist::CheckpointInfo* info = nullptr) -> std::vector<std::byte>
    {
        edgeist::CheckpointManager fresh(flash, span_of(images.trainable), edgeist::model_fingerprint(span_of(images.model)));
        EXPECT_OK(fresh.init());
        std::vector<std::byte> loaded(images.trainable.size());
        EXPECT_OK(fresh.load_latest(ByteSpan(loaded.data(), loaded.size()), info));
        return loaded;
    }
};

// What the nodes hold: every node its partition image, node 0 the complete images and the
// workers their partition images, or every node the complete images.
enum class CoordinatorImage { Partition, Complete, AllComplete };

struct Cluster {
    BuiltModel built;
    std::vector<PartitionConfig> partitions;
    NodeConfig node_config;
    LoopbackHub hub;
    std::vector<std::unique_ptr<Device>> devices;
    Coordinator coordinator;
    std::vector<std::unique_ptr<Worker>> workers;
    std::vector<std::thread> threads;
    std::vector<Status> worker_results;
    std::vector<Status> init_results;

    Cluster(BuiltModel model, const edgeist::TrainingConfig& config, const std::vector<std::uint32_t>& starts,
        CoordinatorImage coordinator_image = CoordinatorImage::Partition, bool sync_full_image = false)
        : built(std::move(model))
        , partitions(make_partitions(starts))
        , hub(static_cast<NodeIndex>(starts.size()))
    {
        node_config.partitions = ConstSpan<PartitionConfig>(partitions.data(), partitions.size());
        node_config.io_timeout_ms = 1000;
        node_config.flash_timeout_ms = 1000;
        node_config.sync_full_image = sync_full_image;
        worker_results.assign(starts.size(), Status::success());
        for (std::size_t i = 0; i < starts.size(); ++i) {
            const bool complete = (i == 0U && coordinator_image == CoordinatorImage::Complete) || coordinator_image == CoordinatorImage::AllComplete;
            devices.push_back(std::make_unique<Device>(complete ? PartitionImages { built.model, built.trainable } : cut(built, partitions[i]), hub,
                static_cast<NodeIndex>(i)));
            auto& device = *devices.back();
            EXPECT_OK(device.checkpoints.init());
            EXPECT_OK(device.checkpoints.load_latest(device.image()));
            EXPECT_OK(device.runtime.init(edgeist::ModelView { span_of(device.images.model), ConstByteSpan(device.sram.data(), device.sram.size()) },
                device.storage, device.arena, config, partitions[i]));
            Status status;
            if (i == 0U) {
                status = coordinator.init(device.transport, device.runtime, device.image(), node_config, device.arena, &device.checkpoints);
            } else {
                workers.push_back(std::make_unique<Worker>());
                // A worker with a partition image cannot synchronise complete images; to test the
                // refusal in the handshake, its own configuration does not ask for that.
                NodeConfig own = node_config;
                own.sync_full_image = false;
                status = workers.back()->init(device.transport, device.runtime, device.image(), own, device.arena, &device.checkpoints);
            }
            init_results.push_back(status);
        }
    }

    ~Cluster() { stop(); }

    void start()
    {
        for (std::size_t i = 0; i < workers.size(); ++i) {
            threads.emplace_back([this, i] { worker_results[i + 1U] = workers[i]->serve(3000); });
        }
    }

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

    // The complete trainable image, read range by range from the nodes that train it.
    [[nodiscard]] auto read_complete_image(std::size_t piece) -> std::vector<std::byte>
    {
        std::vector<std::byte> image(coordinator.complete_trainable_bytes());
        std::size_t offset = 0;
        for (std::size_t node = 0; node < partitions.size(); ++node) {
            std::size_t window = 0;
            std::size_t bytes = 0;
            EXPECT_OK(edgeist::trainable_window(devices[0]->runtime.model_view().info(), partitions[node].first_layer,
                partitions[node].last_layer == edgeist::kPartitionEnd ? devices[0]->runtime.model_view().info().layers.size() : partitions[node].last_layer, window,
                bytes));
            EXPECT_EQ(window, offset);
            for (std::size_t done = 0; done < bytes; done += piece) {
                const auto count = std::min(piece, bytes - done);
                EXPECT_OK(coordinator.read_trainable(window + done, ByteSpan(image.data() + window + done, count)));
            }
            offset += bytes;
        }
        EXPECT_EQ(offset, image.size());
        return image;
    }
};

#if EDGEIST_ENABLE_TRAINING
auto train_on_cluster(Cluster& cluster, const TrainCase& c, std::size_t samples, std::vector<float>& losses) -> std::vector<float>
{
    const std::size_t batch = c.config.micro_batch_size;
    for (std::size_t start = 0; start < samples; start += batch) {
        EXPECT_OK(cluster.coordinator.begin_micro_batch());
        const auto count = std::min<std::size_t>(batch, samples - start);
        for (std::size_t s = start; s < start + count; ++s) {
            const auto input = exact_inputs(cluster.built.input_elements, s);
            const auto target = exact_targets(cluster.built.output_elements, s, c.targets);
            float loss = 0.0F;
            EXPECT_OK(cluster.coordinator.train_sample(ConstSpan<float>(input), ConstSpan<float>(target), &loss));
            losses.push_back(loss);
        }
        EXPECT_OK(cluster.coordinator.apply_updates(static_cast<std::uint32_t>(count)));
    }
    std::vector<float> output(cluster.built.output_elements, 0.0F);
    const auto probe = exact_inputs(cluster.built.input_elements, 0);
    EXPECT_OK(cluster.coordinator.inference(ConstSpan<float>(probe), Span<float>(output)));
    return output;
}

void test_a_cluster_of_partition_images_trains_like_one_device()
{
    constexpr std::size_t kSamples = 6;
    for (const auto& c : train_cases()) {
        BuildOptions options;
        options.encoding = edgeist::numeric_type_to_data_encoding(c.config.training_data_type);
        const auto built = build_model(c.spec, options);
        TrainingPlan plan;
        plan.config = c.config;
        plan.samples = kSamples;
        plan.targets = c.targets;
        const auto single = train_model(built, plan);
        const auto tables = tables_of(info_of(built));
        for (const auto& starts : { tables.front(), tables.back() }) {
            const std::string what = c.name + " on a cluster, " + split_name(starts);
            Cluster cluster(built, c.config, starts);
            for (const auto& status : cluster.init_results) {
                EXPECT_OK(status);
            }
            EXPECT_TRUE(cluster.coordinator.holds_partition_image());
            cluster.start();
            EXPECT_OK(cluster.coordinator.start_session());
            std::vector<float> losses;
            const auto output = train_on_cluster(cluster, c, kSamples, losses);
            expect_same_bits(losses, single.losses, what + " losses");
            expect_same_bits(output, single.final_output, what + " output");
            // The trained parameters, read from the nodes that hold them, in pieces of any size.
            EXPECT_TRUE(cluster.read_complete_image(5) == single.trainable);
            EXPECT_TRUE(cluster.read_complete_image(4096) == single.trainable);
            // A range may not cross from one window into the next.
            if (starts.size() > 1U && !cluster.devices[0]->sram.empty()) {
                std::vector<std::byte> across(cluster.devices[0]->sram.size() + 1U);
                expect_status(cluster.coordinator.read_trainable(0, ByteSpan(across.data(), across.size())), ErrorCode::InvalidArgument, "crosses",
                    what + " range across two windows");
            }
            // The coordinator holds its partition only: it cannot collect the others.
            expect_status(cluster.coordinator.sync_weights(), ErrorCode::InvalidArgument, "partition image", what + " sync_weights");
            // Commit: every node persists the parameters it holds, nodes with an empty image as well.
            EXPECT_OK(cluster.coordinator.commit());
            EXPECT_EQ(cluster.coordinator.generation(), 1U);
            std::size_t offset = 0;
            for (std::size_t node = 0; node < starts.size(); ++node) {
                auto& device = *cluster.devices[node];
                edgeist::CheckpointInfo info;
                const auto committed = device.committed(&info);
                EXPECT_EQ(info.sequence, 1U);
                EXPECT_TRUE(committed == device.sram);
                EXPECT_TRUE(std::equal(committed.begin(), committed.end(), single.trainable.begin() + static_cast<std::ptrdiff_t>(offset)));
                offset += committed.size();
            }
            EXPECT_EQ(offset, single.trainable.size());
            EXPECT_OK(cluster.coordinator.end_session());
            cluster.stop();
            for (std::size_t i = 1; i < starts.size(); ++i) {
                EXPECT_OK(cluster.worker_results[i]);
                EXPECT_EQ(cluster.workers[i - 1U]->stats().errors_reported, 0U);
            }

            // Every board reboots: its SRAM image is lost and loaded again from its own checkpoint,
            // and the cluster continues with the trained model.
            for (std::size_t node = 0; node < starts.size(); ++node) {
                auto& device = *cluster.devices[node];
                std::fill(device.sram.begin(), device.sram.end(), std::byte { 0 });
                edgeist::CheckpointManager manager(device.flash, span_of(device.images.trainable), edgeist::model_fingerprint(span_of(device.images.model)));
                EXPECT_OK(manager.init());
                EXPECT_EQ(manager.latest().sequence, 1U);
                EXPECT_OK(manager.load_latest(device.image()));
            }
            cluster.start();
            EXPECT_OK(cluster.coordinator.start_session());
            EXPECT_EQ(cluster.coordinator.generation(), 1U);
            EXPECT_TRUE(cluster.read_complete_image(64) == single.trainable);
            std::vector<float> after(built.output_elements, 0.0F);
            const auto probe = exact_inputs(built.input_elements, 0);
            EXPECT_OK(cluster.coordinator.inference(ConstSpan<float>(probe), Span<float>(after)));
            expect_same_bits(after, single.final_output, what + " after the reboot");
            EXPECT_OK(cluster.coordinator.end_session());
            cluster.stop();
        }
    }
}

void test_a_coordinator_with_the_complete_image()
{
    // The coordinator keeps the complete image (for a log of the trained parameters, say), the
    // workers their partition images: sync_weights() collects into the coordinator's image, and
    // its checkpoint holds the complete trained model.
    constexpr std::size_t kSamples = 6;
    const TrainCase c { "mlp adam", kMlp, train_config(edgeist::OptimizerKind::Adam, edgeist::LossKind::CrossEntropy) };
    const auto built = build_model(c.spec);
    TrainingPlan plan;
    plan.config = c.config;
    plan.samples = kSamples;
    const auto single = train_model(built, plan);
    const std::vector<std::uint32_t> starts { 0, 2, 4 };
    Cluster cluster(built, c.config, starts, CoordinatorImage::Complete);
    for (const auto& status : cluster.init_results) {
        EXPECT_OK(status);
    }
    EXPECT_TRUE(!cluster.coordinator.holds_partition_image());
    cluster.start();
    EXPECT_OK(cluster.coordinator.start_session());
    std::vector<float> losses;
    const auto output = train_on_cluster(cluster, c, kSamples, losses);
    expect_same_bits(losses, single.losses, "mixed cluster losses");
    expect_same_bits(output, single.final_output, "mixed cluster output");
    EXPECT_TRUE(cluster.read_complete_image(7) == single.trainable);
    EXPECT_OK(cluster.coordinator.commit());
    EXPECT_TRUE(cluster.devices[0]->sram == single.trainable);
    EXPECT_TRUE(cluster.devices[0]->committed() == single.trainable);
    for (std::size_t node = 1; node < starts.size(); ++node) {
        EXPECT_TRUE(cluster.devices[node]->committed() == cluster.devices[node]->sram);
    }
    EXPECT_OK(cluster.coordinator.end_session());
    cluster.stop();
    for (std::size_t i = 1; i < starts.size(); ++i) {
        EXPECT_OK(cluster.worker_results[i]);
    }
}
#endif

void test_the_handshake_with_partition_images()
{
    const auto built = build_model(kMlp);
    const auto config = inference_config(DataEncodingId::Float32);
    const std::vector<std::uint32_t> starts { 0, 2, 4 };

    // A node with a partition image cannot synchronise complete images.
    {
        Cluster cluster(built, config, starts, CoordinatorImage::Partition, true);
        expect_status(cluster.init_results[0], ErrorCode::InvalidArgument, "sync_full_image", "coordinator with sync_full_image");
    }
    // A coordinator with the complete image that asks for complete images is turned down by
    // the workers that hold partition images.
    {
        Cluster cluster(built, config, starts, CoordinatorImage::Complete, true);
        for (const auto& status : cluster.init_results) {
            EXPECT_OK(status);
        }
        cluster.start();
        expect_status(cluster.coordinator.start_session(), ErrorCode::InvalidArgument, "a remote node", "session with complete-image sync");
        EXPECT_EQ(cluster.coordinator.stats().last_error_origin, 1U);
        EXPECT_TRUE(cluster.workers[0]->stats().last_request_error.message.find("partition image") != std::string_view::npos);
        cluster.hub.disconnect(1);
        cluster.hub.disconnect(2);
        cluster.stop();
    }
    // Inference over a mixed cluster without it.
    {
        Cluster cluster(built, config, starts, CoordinatorImage::Complete);
        cluster.start();
        EXPECT_OK(cluster.coordinator.start_session());
        LocalPartition single(built, config, PartitionConfig {});
        const auto input = exact_inputs(built.input_elements, 1);
        std::vector<float> expected(built.output_elements, 0.0F);
        std::vector<float> actual(built.output_elements, 0.0F);
        EXPECT_OK(single.runtime.inference(ConstSpan<float>(input), Span<float>(expected)));
        EXPECT_OK(cluster.coordinator.inference(ConstSpan<float>(input), Span<float>(actual)));
        expect_same_bits(actual, expected, "mixed cluster inference");
        EXPECT_OK(cluster.coordinator.end_session());
        cluster.stop();
    }
    // The partition image of another model: the identity of the complete model differs. (The
    // values of trainable blocks are not part of it: they change with every training step.)
    {
        Cluster cluster(built, config, starts);
        auto other_spec = kMlp;
        other_spec[0] = other_spec[0].as_frozen();
        const auto other = build_model(other_spec);
        auto& device = *cluster.devices[2];
        device.images = cut(other, cluster.partitions[2]);
        device.sram = device.images.trainable;
        device.storage = edgeist::SramStorage(device.image());
        EXPECT_OK(device.runtime.init(edgeist::ModelView { span_of(device.images.model), ConstByteSpan(device.sram.data(), device.sram.size()) }, device.storage,
            device.arena, config, cluster.partitions[2]));
        cluster.workers[1] = std::make_unique<Worker>();
        EXPECT_OK(cluster.workers[1]->init(device.transport, device.runtime, device.image(), cluster.node_config, device.arena, &device.checkpoints));
        cluster.start();
        EXPECT_CODE(cluster.coordinator.start_session(), ErrorCode::InvalidModel);
        cluster.hub.disconnect(1);
        cluster.hub.disconnect(2);
        cluster.stop();
    }
    // Complete images whose trainable blocks are not stored in the order of the layers (a block
    // moved to the end): the nodes have no windows, so read_trainable() is not available, and
    // everything else works as before partition images existed.
    {
        auto shuffled = build_model({ linear(6, 8).as_frozen(), relu(8), linear(8, 6), relu(6), linear(6, 4), softmax(4) });
        thaw_block(shuffled, 0, ParamBlock::Weights);
        Cluster cluster(shuffled, config, starts, CoordinatorImage::AllComplete);
        for (const auto& status : cluster.init_results) {
            EXPECT_OK(status);
        }
        cluster.start();
        EXPECT_OK(cluster.coordinator.start_session());
        std::vector<std::byte> piece(4);
        expect_status(cluster.coordinator.read_trainable(0, ByteSpan(piece.data(), piece.size())), ErrorCode::InvalidArgument, "order of the layers",
            "read_trainable without windows");
        EXPECT_OK(cluster.coordinator.sync_weights());
        LocalPartition single(shuffled, config, PartitionConfig {});
        const auto input = exact_inputs(shuffled.input_elements, 2);
        std::vector<float> expected(shuffled.output_elements, 0.0F);
        std::vector<float> actual(shuffled.output_elements, 0.0F);
        EXPECT_OK(single.runtime.inference(ConstSpan<float>(input), Span<float>(expected)));
        EXPECT_OK(cluster.coordinator.inference(ConstSpan<float>(input), Span<float>(actual)));
        expect_same_bits(actual, expected, "complete images out of layer order");
        EXPECT_OK(cluster.coordinator.end_session());
        cluster.stop();
    }
    // A worker serves only the bytes its image holds.
    {
        Cluster cluster(built, config, starts);
        cluster.start();
        EXPECT_OK(cluster.coordinator.start_session());
        std::vector<std::byte> piece(4);
        EXPECT_OK(cluster.coordinator.read_trainable(cluster.devices[0]->sram.size(), ByteSpan(piece.data(), piece.size())));
        EXPECT_CODE(cluster.coordinator.read_trainable(built.trainable.size(), ByteSpan(piece.data(), piece.size())), ErrorCode::OutOfBounds);
        EXPECT_OK(cluster.coordinator.end_session());
        cluster.stop();
    }
}

} // namespace

int main()
{
    RUN_TEST(test_every_partition_of_a_model_can_be_cut);
    RUN_TEST(test_what_cannot_be_cut);
    RUN_TEST(test_broken_partition_images_are_turned_down);
    RUN_TEST(test_partition_images_infer_like_the_complete_image);
#if EDGEIST_ENABLE_TRAINING
    RUN_TEST(test_partition_images_train_like_the_complete_image);
    RUN_TEST(test_a_cluster_of_partition_images_trains_like_one_device);
    RUN_TEST(test_a_coordinator_with_the_complete_image);
#endif
    RUN_TEST(test_the_handshake_with_partition_images);
    return testsupport::finish("Edgeist partition image");
}
