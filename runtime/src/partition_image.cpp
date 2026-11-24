#include "edgeist/runtime/partition_image.hpp"

#include "edgeist/runtime/checked_math.hpp"
#include "edgeist/runtime/checkpoint.hpp"

#include <cstddef>
#include <cstring>
#include <limits>
#include <utility>

namespace edgeist {

namespace {

    // Blobs of a partition image start on multiples of this, as in the exporter's images.
    constexpr std::size_t kBlobAlignment = 4;

    // In the layout-3 headers with parameters, ParamOffsets lies directly in front of the
    // TensorQuant trailer, which ends the header.
    template <typename Header>
    constexpr auto offsets_in_front_of_trailer() noexcept -> bool
    {
        return offsetof(Header, offsets) + sizeof(ParamOffsets) == offsetof(Header, quant) && offsetof(Header, quant) + sizeof(TensorQuant) == sizeof(Header);
    }
    static_assert(offsets_in_front_of_trailer<LinearHeaderV3>() && offsets_in_front_of_trailer<Conv2dHeaderV3>());
    static_assert(offsets_in_front_of_trailer<BatchNorm1dHeaderV3>() && offsets_in_front_of_trailer<BatchNorm2dHeaderV3>());
    static_assert(offsets_in_front_of_trailer<RecurrentHeaderV3>());

    [[nodiscard]] auto has_param_offsets(LayerId id) noexcept -> bool
    {
        return id == LayerId::Linear || id == LayerId::Conv2d || id == LayerId::BatchNorm1d || id == LayerId::BatchNorm2d || layer_is_recurrent(id);
    }

    auto put_zero_u32(std::vector<std::byte>& bytes, std::size_t at) noexcept -> void
    {
        std::memset(bytes.data() + at, 0, sizeof(std::uint32_t));
    }

    template <typename T>
    auto append(std::vector<std::byte>& bytes, const T& value) -> void
    {
        const auto* raw = reinterpret_cast<const std::byte*>(&value);
        bytes.insert(bytes.end(), raw, raw + sizeof(T));
    }

    auto pad(std::vector<std::byte>& bytes) -> void
    {
        bytes.resize(align_up(bytes.size(), kBlobAlignment), std::byte { 0 });
    }

    // Every trainable block of the layers [first, last) lies in the window, every other block
    // outside of it: the window is the trainable image of the partition and nothing else.
    [[nodiscard]] auto blocks_follow_the_window(const ModelInfo& info, std::size_t first, std::size_t last, std::size_t window_offset,
        std::size_t window_bytes) noexcept -> bool
    {
        const std::size_t window_end = window_offset + window_bytes;
        for (std::size_t i = 0; i < info.layers.size(); ++i) {
            const auto& layer = info.layers[i];
            const bool own = i >= first && i < last;
            const std::size_t starts[] = { layer.offsets.weightsTrainableOffset, layer.offsets.biasTrainableOffset };
            const std::size_t sizes[] = { static_cast<std::size_t>(layer.weights_trainable) * data_encoding_bytes(layer.data_encoding),
                static_cast<std::size_t>(layer.bias_trainable) * data_encoding_bytes(layer.bias_encoding) };
            for (std::size_t k = 0; k < 2U; ++k) {
                if (sizes[k] == 0U) {
                    continue;
                }
                const std::size_t end = starts[k] + sizes[k];
                const bool inside = starts[k] >= window_offset && end <= window_end;
                const bool outside = end <= window_offset || starts[k] >= window_end;
                if (own ? !inside : !outside) {
                    return false;
                }
            }
        }
        return true;
    }

} // namespace

auto write_partition_image(ConstByteSpan model, ConstByteSpan trainable, PartitionConfig partition, PartitionImages& out) -> Status
{
    out = PartitionImages {};
    ModelInfo info;
    EDGEIST_RETURN_IF_ERROR(validate_model(model, trainable, &info));
    if (info.format_layout < kFormatLayout3) {
        return make_status(ErrorCode::InvalidArgument, "a partition image needs layout 3: its model header has the flags field");
    }
    if (info.partition_image.partial) {
        return make_status(ErrorCode::InvalidArgument, "the model image is a partition image already: partition images are cut out of the complete image");
    }
    if (model.size() > std::numeric_limits<std::uint32_t>::max() || trainable.size() > std::numeric_limits<std::uint32_t>::max()) {
        return make_status(ErrorCode::InvalidArgument, "the images are larger than the 32-bit fields of the partition descriptor");
    }
    const std::size_t count = info.layers.size();
    const std::size_t first = partition.first_layer;
    const std::size_t last = partition.last_layer == kPartitionEnd ? count : static_cast<std::size_t>(partition.last_layer);
    if (first >= last || last > count) {
        return make_status(ErrorCode::InvalidArgument, "partition must be a non-empty layer range inside the model");
    }
    if (!is_valid_partition_cut(info, first) || !is_valid_partition_cut(info, last)) {
        return make_status(ErrorCode::InvalidArgument, "a partition image cannot begin or end inside a skip connection");
    }
    std::size_t window_offset = 0;
    std::size_t window_bytes = 0;
    const auto window = trainable_window(info, first, last, window_offset, window_bytes);
    if (!window.ok() || !blocks_follow_the_window(info, first, last, window_offset, window_bytes)) {
        return make_status(ErrorCode::InvalidArgument,
            "the trainable image is not stored in the order of the layers: the blocks of the partition are not one range of it");
    }

    // The layers: those of the partition as they are, the others as header and predecessor table.
    const std::size_t table_end = sizeof(ModelHeaderV3) + count * sizeof(std::uint32_t);
    const std::size_t header_size = table_end + sizeof(PartitionDescriptorV3);
    std::vector<std::uint32_t> offsets;
    offsets.reserve(count);
    std::vector<std::byte> body;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& layer = info.layers[i];
        if (header_size + body.size() > std::numeric_limits<std::uint32_t>::max()) {
            return make_status(ErrorCode::InvalidArgument, "the partition image would be larger than 4 GiB");
        }
        offsets.push_back(static_cast<std::uint32_t>(header_size + body.size()));
        const auto* start = model.data() + layer.file_offset;
        const std::size_t at = body.size();
        if (i >= first && i < last) {
            body.insert(body.end(), start, start + (layer.next_file_offset - layer.file_offset));
            pad(body);
            continue;
        }
        const std::size_t kept = layer.header_bytes + static_cast<std::size_t>(layer.predecessor_count) * sizeof(std::uint16_t);
        body.insert(body.end(), start, start + kept);
        pad(body);
        // The blocks in the bytes of the layer are not stored: their offsets become 0.
        const std::size_t trailer = at + layer.header_bytes - sizeof(TensorQuant);
        put_zero_u32(body, trailer + offsetof(TensorQuant, weightScalesOffset));
        if (has_param_offsets(layer.id)) {
            const std::size_t params = trailer - sizeof(ParamOffsets);
            put_zero_u32(body, params + offsetof(ParamOffsets, pruningMaskOffset));
            put_zero_u32(body, params + offsetof(ParamOffsets, weightsMaskOffset));
            put_zero_u32(body, params + offsetof(ParamOffsets, weightsFrozenOffset));
            put_zero_u32(body, params + offsetof(ParamOffsets, biasMaskOffset));
            put_zero_u32(body, params + offsetof(ParamOffsets, biasFrozenOffset));
        }
    }

    ModelHeaderV3 header {};
    std::memcpy(&header, model.data(), sizeof(header));
    header.headerSize = static_cast<std::uint16_t>(header_size);
    header.flags = static_cast<std::uint16_t>(header.flags | kModelFlagPartitionImage);
    PartitionDescriptorV3 descriptor {};
    descriptor.descriptorBytes = static_cast<std::uint16_t>(sizeof(PartitionDescriptorV3));
    descriptor.firstLayer = static_cast<std::uint16_t>(first);
    descriptor.lastLayer = static_cast<std::uint16_t>(last);
    descriptor.reserved = 0;
    descriptor.completeModelBytes = static_cast<std::uint32_t>(model.size());
    descriptor.completeModelCrc = crc32(model);
    descriptor.completeTrainableBytes = static_cast<std::uint32_t>(trainable.size());
    descriptor.completeTrainableCrc = crc32(trainable);
    descriptor.trainableOffset = static_cast<std::uint32_t>(window_offset);
    descriptor.trainableBytes = static_cast<std::uint32_t>(window_bytes);

    PartitionImages images;
    images.model.reserve(header_size + body.size());
    append(images.model, header);
    for (const auto offset : offsets) {
        append(images.model, offset);
    }
    append(images.model, descriptor);
    images.model.insert(images.model.end(), body.begin(), body.end());
    images.trainable.assign(trainable.data() + window_offset, trainable.data() + window_offset + window_bytes);

    // What was written must be a valid partition image of exactly this range.
    ModelInfo written;
    const auto status = validate_model(ConstByteSpan(images.model.data(), images.model.size()), ConstByteSpan(images.trainable.data(), images.trainable.size()), &written);
    if (!status.ok() || !written.partition_image.partial || written.partition_image.first_layer != first || written.partition_image.last_layer != last) {
        return make_status(ErrorCode::InvalidModel, "the partition image that was cut does not pass validation");
    }
    out = std::move(images);
    return Status::success();
}

auto complete_model_fingerprint(const ModelInfo& info, ConstByteSpan model) noexcept -> std::uint32_t
{
    return info.partition_image.partial ? info.partition_image.complete_model_crc : model_fingerprint(model);
}

} // namespace edgeist
