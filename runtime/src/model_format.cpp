#include "edgeist/runtime/model_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>

namespace edgeist {

namespace {

    // What the per-layer parsers need besides the layer itself.
    struct Reader {
        ConstByteSpan model {};
        std::size_t trainable_size { 0 };
        std::uint8_t layout { kFormatLayout2 };
        // Partition images (doc/file_format.md, section 3.3): where the trainable image lies in
        // the complete one, the size of the complete one, and whether the image holds the
        // parameter blocks of the layer that is being read (always true in a complete image).
        std::size_t trainable_offset { 0 };
        std::size_t complete_trainable_size { 0 };
        bool holds_parameters { true };
    };

    template <typename T>
    [[nodiscard]] auto read_struct(ConstByteSpan bytes, std::size_t offset, T& out) noexcept -> Status
    {
        if (offset > bytes.size() || sizeof(T) > bytes.size() - offset) {
            return make_status(ErrorCode::InvalidModel, "binary model is truncated while reading a structure");
        }
        std::memcpy(&out, bytes.data() + offset, sizeof(T));
        return Status::success();
    }

    [[nodiscard]] auto read_u32(ConstByteSpan bytes, std::size_t offset, std::uint32_t& out) noexcept -> Status
    {
        return read_struct(bytes, offset, out);
    }

    // Ids 17 to 20 exist in layout 3 only; in a layout-2 model they are unknown ids, as before.
    [[nodiscard]] auto known_layer_id(std::uint8_t raw, std::uint8_t layout, LayerId& id) noexcept -> bool
    {
        switch (static_cast<LayerId>(raw)) {
        case LayerId::Linear:
        case LayerId::Flatten:
        case LayerId::Conv2d:
        case LayerId::Dropout:
        case LayerId::MaxPool2d:
        case LayerId::ReLU:
        case LayerId::Softmax:
        case LayerId::AdaptiveAvgPool1d:
        case LayerId::AdaptiveAvgPool2d:
        case LayerId::BatchNorm1d:
        case LayerId::BatchNorm2d:
        case LayerId::ReLU6:
        case LayerId::Sigmoid:
        case LayerId::Tanh:
        case LayerId::HardSigmoid:
        case LayerId::HardSwish:
            id = static_cast<LayerId>(raw);
            return true;
        case LayerId::Add:
        case LayerId::Mul:
        case LayerId::LSTM:
        case LayerId::GRU:
            if (layout < kFormatLayout3) {
                return false;
            }
            id = static_cast<LayerId>(raw);
            return true;
        }
        return false;
    }

    [[nodiscard]] auto validate_nonzero(std::uint32_t value, const char* message) noexcept -> Status
    {
        if (value == 0U) {
            return make_status(ErrorCode::ShapeMismatch, message);
        }
        return Status::success();
    }

    [[nodiscard]] auto range_in_bytes(std::size_t total, std::size_t offset, std::size_t count, std::size_t element_size, const char* message) noexcept -> Status
    {
        if (count == 0U) {
            return Status::success();
        }
        std::size_t end = 0;
        if (!checked_add_mul(offset, count, element_size, end) || end > total) {
            return make_status(ErrorCode::OutOfBounds, message);
        }
        return Status::success();
    }

    // Bytes at the start of a layer that hold its header and its predecessor table.
    [[nodiscard]] auto header_and_table_bytes(const LayerInfo& info) noexcept -> std::size_t
    {
        return info.header_bytes + static_cast<std::size_t>(info.predecessor_count) * sizeof(std::uint16_t);
    }

    // A block of `count` elements inside the layer's own bytes (frozen parameters, weight
    // scales). In layout 3 it must also lie behind the header and the predecessor table.
    [[nodiscard]] auto block_in_layer(const Reader& reader, const LayerInfo& info, std::size_t offset, std::size_t count, std::size_t element_size,
        const char* outside_message, const char* overlap_message) noexcept -> Status
    {
        if (count == 0U) {
            return Status::success();
        }
        EDGEIST_RETURN_IF_ERROR(range_in_bytes(info.next_file_offset - info.file_offset, offset, count, element_size, outside_message));
        if (reader.layout >= kFormatLayout3 && offset < header_and_table_bytes(info)) {
            return make_status(ErrorCode::OutOfBounds, overlap_message);
        }
        return Status::success();
    }

    // A trainable block of `count` values at `offset`, an offset in the complete trainable
    // image. A block of a layer whose parameters the image holds lies in the trainable image
    // that came with the model image: the complete one, or the window of a partition image.
    // The block of a layer outside the partition of a partition image lies in the complete
    // trainable image and outside that window: another node holds it.
    [[nodiscard]] auto trainable_block(const Reader& reader, std::size_t offset, std::size_t count, std::size_t element_size,
        const char* outside_message) noexcept -> Status
    {
        if (count == 0U) {
            return Status::success();
        }
        if (reader.holds_parameters) {
            if (offset < reader.trainable_offset) {
                return make_status(ErrorCode::OutOfBounds, outside_message);
            }
            return range_in_bytes(reader.trainable_size, offset - reader.trainable_offset, count, element_size, outside_message);
        }
        EDGEIST_RETURN_IF_ERROR(range_in_bytes(reader.complete_trainable_size, offset, count, element_size,
            "trainable block of a layer outside the partition lies outside the complete trainable image"));
        const auto end = offset + count * element_size; // no overflow: range_in_bytes checked it
        if (reader.trainable_size != 0U && offset < reader.trainable_offset + reader.trainable_size && end > reader.trainable_offset) {
            return make_status(ErrorCode::InvalidModel, "a trainable block of a layer outside the partition lies in the trainable window of the partition image");
        }
        return Status::success();
    }

    [[nodiscard]] auto validate_param_offsets(const Reader& reader, const LayerInfo& info) noexcept -> Status
    {
        const auto element_size = data_encoding_bytes(info.data_encoding);
        if (element_size == 0U || !is_supported_runtime_encoding(info.data_encoding)) {
            return make_status(ErrorCode::UnsupportedDataEncoding, "layer parameter encoding must be int8, fp16, or fp32");
        }
        const auto bias_element_size = data_encoding_bytes(info.bias_encoding);
        if (bias_element_size == 0U || !is_supported_runtime_encoding(info.bias_encoding)) {
            return make_status(ErrorCode::UnsupportedDataEncoding, "layer bias encoding must be int8, fp16, or fp32");
        }
        EDGEIST_RETURN_IF_ERROR(trainable_block(reader, info.offsets.weightsTrainableOffset, info.weights_trainable, element_size, "trainable weight block outside trainable storage"));
        EDGEIST_RETURN_IF_ERROR(trainable_block(reader, info.offsets.biasTrainableOffset, info.bias_trainable, bias_element_size, "trainable bias block outside trainable storage"));
        if (!reader.holds_parameters) {
            // A layer outside the partition of a partition image is stored without the blocks
            // in its own bytes; the offsets that would point at them are 0.
            if (info.offsets.weightsFrozenOffset != 0U || info.offsets.biasFrozenOffset != 0U || info.offsets.pruningMaskOffset != 0U
                || info.offsets.weightsMaskOffset != 0U || info.offsets.biasMaskOffset != 0U) {
                return make_status(ErrorCode::InvalidModel,
                    "a layer outside the partition of a partition image holds no blocks of its own: its frozen block and mask offsets must be 0");
            }
            return Status::success();
        }
        const auto layer_bytes = info.next_file_offset - info.file_offset;
        EDGEIST_RETURN_IF_ERROR(block_in_layer(reader, info, info.offsets.weightsFrozenOffset, info.weights_frozen, element_size,
            "frozen weight block outside layer blob", "frozen weight block overlaps the layer header"));
        EDGEIST_RETURN_IF_ERROR(block_in_layer(reader, info, info.offsets.biasFrozenOffset, info.bias_frozen, bias_element_size,
            "frozen bias block outside layer blob", "frozen bias block overlaps the layer header"));
        if (info.offsets.pruningMaskOffset != 0U && info.offsets.pruningMaskOffset >= layer_bytes) {
            return make_status(ErrorCode::OutOfBounds, "pruning mask offset outside layer blob");
        }
        if (info.offsets.weightsMaskOffset != 0U && info.offsets.weightsMaskOffset >= layer_bytes) {
            return make_status(ErrorCode::OutOfBounds, "weights mask offset outside layer blob");
        }
        if (info.offsets.biasMaskOffset != 0U && info.offsets.biasMaskOffset >= layer_bytes) {
            return make_status(ErrorCode::OutOfBounds, "bias mask offset outside layer blob");
        }
        return Status::success();
    }

    // --- Header fields --------------------------------------------------------------------
    //
    // The parsers below are templates over the packed header struct of one layout. Fields
    // that both layouts have are read through the same code; the fields that only layout 3
    // has are picked up where the struct has them.

    // Whether a header struct has a field. Detection traits rather than requires-expressions,
    // so that compilers without concepts build this file too (the GCC 8 of the ESP8266).
    template <typename Header, typename = void>
    struct has_quant : std::false_type { };
    template <typename Header>
    struct has_quant<Header, std::void_t<decltype(std::declval<const Header&>().quant)>> : std::true_type { };

    template <typename Header, typename = void>
    struct has_bias_encoding : std::false_type { };
    template <typename Header>
    struct has_bias_encoding<Header, std::void_t<decltype(std::declval<const Header&>().biasEncoding)>> : std::true_type { };

    template <typename Header, typename = void>
    struct has_activation : std::false_type { };
    template <typename Header>
    struct has_activation<Header, std::void_t<decltype(std::declval<const Header&>().activation)>> : std::true_type { };

    // Reads the header and takes the prefix and, in layout 3, the quantisation trailer.
    template <typename Header>
    [[nodiscard]] auto begin_layer(const Reader& reader, LayerInfo& info, Header& header) noexcept -> Status
    {
        EDGEIST_RETURN_IF_ERROR(read_struct(reader.model, info.file_offset, header));
        info.header_bytes = sizeof(Header);
        info.layer_nr = header.layerNr;
        info.predecessor_count = header.predecessorNr;
        if constexpr (has_quant<Header>::value) {
            info.output_scale = header.quant.outputScale;
            info.output_zero_point = header.quant.outputZeroPoint;
            info.weight_scale_count = header.quant.weightScaleCount;
            info.weight_scales_offset = header.quant.weightScalesOffset;
        }
        return Status::success();
    }

    // Encodings, amounts and offsets of the parameter blocks. Layout 2 has no biasEncoding:
    // the bias is stored like the weights.
    template <typename Header>
    auto take_parameter_fields(const Header& header, LayerInfo& info) noexcept -> void
    {
        info.data_encoding = static_cast<DataEncodingId>(header.dataEncoding);
        info.bias_encoding = info.data_encoding;
        if constexpr (has_bias_encoding<Header>::value) {
            info.bias_encoding = static_cast<DataEncodingId>(header.biasEncoding);
        }
        info.weights_frozen = header.weightsAmountFrozen;
        info.weights_trainable = header.weightsAmountTrainable;
        info.bias_frozen = header.biasAmountFrozen;
        info.bias_trainable = header.biasAmountTrainable;
        info.offsets = header.offsets;
    }

    // Fused activation; None where the header has no such field (layout 2).
    template <typename Header>
    [[nodiscard]] auto take_activation(const Header& header, LayerInfo& info) noexcept -> Status
    {
        if constexpr (has_activation<Header>::value) {
            if (!known_activation_kind(header.activation, info.activation)) {
                return make_status(ErrorCode::InvalidModel, "unknown fused activation in layer header");
            }
        }
        (void)header;
        (void)info;
        return Status::success();
    }

    // --- One parser per header type ---------------------------------------------------------

    template <typename Header>
    [[nodiscard]] auto parse_linear(const Reader& reader, LayerInfo& info) noexcept -> Status
    {
        Header header {};
        EDGEIST_RETURN_IF_ERROR(begin_layer(reader, info, header));
        info.input = TensorShape { 1, 1, header.dimensionInputX };
        info.output = TensorShape { 1, 1, header.dimensionOutputX };
        take_parameter_fields(header, info);
        EDGEIST_RETURN_IF_ERROR(take_activation(header, info));
        EDGEIST_RETURN_IF_ERROR(validate_nonzero(header.dimensionInputX, "linear input dimension is zero"));
        EDGEIST_RETURN_IF_ERROR(validate_nonzero(header.dimensionOutputX, "linear output dimension is zero"));
        if (!is_supported_runtime_encoding(info.data_encoding)) {
            return make_status(ErrorCode::UnsupportedDataEncoding, "linear parameter encoding must be int8, fp16, or fp32");
        }
        const auto expected_w = static_cast<std::uint64_t>(header.dimensionInputX) * header.dimensionOutputX;
        if (expected_w != static_cast<std::uint64_t>(info.weights_frozen) + info.weights_trainable) {
            return make_status(ErrorCode::ShapeMismatch, "linear weight count does not match layer dimensions");
        }
        if (header.dimensionOutputX != static_cast<std::uint64_t>(info.bias_frozen) + info.bias_trainable) {
            return make_status(ErrorCode::ShapeMismatch, "linear bias count does not match output dimension");
        }
        return validate_param_offsets(reader, info);
    }

    template <typename Header>
    [[nodiscard]] auto parse_conv2d(const Reader& reader, LayerInfo& info) noexcept -> Status
    {
        Header header {};
        EDGEIST_RETURN_IF_ERROR(begin_layer(reader, info, header));
        info.input = TensorShape { header.channelsIn, header.dimensionInputY, header.dimensionInputX };
        info.output = TensorShape { header.channelsOut, header.dimensionOutputY, header.dimensionOutputX };
        take_parameter_fields(header, info);
        EDGEIST_RETURN_IF_ERROR(take_activation(header, info));
        info.kernel = { header.kernelSize[0], header.kernelSize[1], header.padding[0], header.padding[1],
            header.stride[0], header.stride[1] };
        info.dilation = { header.dilation[0], header.dilation[1] };
        info.groups = header.groups == 0U ? 1U : header.groups;
        std::size_t ignored = 0;
        EDGEIST_RETURN_IF_ERROR(info.input.elements(ignored));
        EDGEIST_RETURN_IF_ERROR(info.output.elements(ignored));
        if (!is_supported_runtime_encoding(info.data_encoding)) {
            return make_status(ErrorCode::UnsupportedDataEncoding, "conv parameter encoding must be int8, fp16, or fp32");
        }
        if (info.groups == 0U || header.channelsIn % info.groups != 0U || header.channelsOut % info.groups != 0U) {
            return make_status(ErrorCode::ShapeMismatch, "conv groups do not divide channel counts");
        }
        const auto expected_w = static_cast<std::uint64_t>(header.channelsOut) * (header.channelsIn / info.groups)
            * header.kernelSize[0] * header.kernelSize[1];
        if (expected_w != static_cast<std::uint64_t>(info.weights_frozen) + info.weights_trainable) {
            return make_status(ErrorCode::ShapeMismatch, "conv weight count does not match layer dimensions");
        }
        if (header.channelsOut != static_cast<std::uint64_t>(info.bias_frozen) + info.bias_trainable) {
            return make_status(ErrorCode::ShapeMismatch, "conv bias count does not match output channels");
        }
        return validate_param_offsets(reader, info);
    }

    template <typename Header>
    [[nodiscard]] auto parse_max_pool2d(const Reader& reader, LayerInfo& info) noexcept -> Status
    {
        Header header {};
        EDGEIST_RETURN_IF_ERROR(begin_layer(reader, info, header));
        info.input = TensorShape { header.channelsIn, header.dimensionInputY, header.dimensionInputX };
        info.output = TensorShape { header.channelsOut, header.dimensionOutputY, header.dimensionOutputX };
        const auto stride = header.stride == 0U ? 1U : header.stride;
        info.kernel = { header.kernelSize, header.kernelSize, header.padding, header.padding, stride, stride };
        info.dilation = { header.dilation == 0U ? 1U : header.dilation, header.dilation == 0U ? 1U : header.dilation };
        std::size_t ignored = 0;
        EDGEIST_RETURN_IF_ERROR(info.input.elements(ignored));
        EDGEIST_RETURN_IF_ERROR(info.output.elements(ignored));
        if (header.channelsIn != header.channelsOut) {
            return make_status(ErrorCode::ShapeMismatch, "max pool input/output channels must match");
        }
        return Status::success();
    }

    template <typename Header>
    [[nodiscard]] auto parse_unary(const Reader& reader, LayerInfo& info) noexcept -> Status
    {
        Header header {};
        EDGEIST_RETURN_IF_ERROR(begin_layer(reader, info, header));
        info.input = TensorShape { 1, 1, header.dimensionInputX };
        info.output = TensorShape { 1, 1, header.dimensionOutputX };
        EDGEIST_RETURN_IF_ERROR(validate_nonzero(header.dimensionInputX, "unary layer input dimension is zero"));
        EDGEIST_RETURN_IF_ERROR(validate_nonzero(header.dimensionOutputX, "unary layer output dimension is zero"));
        if (info.id == LayerId::Softmax || info.id == LayerId::Flatten || layer_activation_kind(info.id) != ActivationKind::None) {
            if (header.dimensionInputX != header.dimensionOutputX) {
                return make_status(ErrorCode::ShapeMismatch, "unary layer input/output dimensions must match");
            }
        }
        return Status::success();
    }

    template <typename Header>
    [[nodiscard]] auto parse_batch_norm1d(const Reader& reader, LayerInfo& info) noexcept -> Status
    {
        Header header {};
        EDGEIST_RETURN_IF_ERROR(begin_layer(reader, info, header));
        info.input = TensorShape { 1, 1, header.dimensionInputX };
        info.output = TensorShape { 1, 1, header.dimensionOutputX };
        take_parameter_fields(header, info);
        EDGEIST_RETURN_IF_ERROR(validate_nonzero(header.dimensionInputX, "batchnorm1d input dimension is zero"));
        if (header.dimensionInputX != header.dimensionOutputX) {
            return make_status(ErrorCode::ShapeMismatch, "batchnorm1d input/output dimensions must match");
        }
        if (!is_supported_runtime_encoding(info.data_encoding)) {
            return make_status(ErrorCode::UnsupportedDataEncoding, "batchnorm parameter encoding must be int8, fp16, or fp32");
        }
        const auto expected_params = static_cast<std::uint64_t>(header.dimensionOutputX) * 2U;
        if (expected_params != static_cast<std::uint64_t>(info.weights_frozen) + info.weights_trainable
            || expected_params != static_cast<std::uint64_t>(info.bias_frozen) + info.bias_trainable) {
            return make_status(ErrorCode::ShapeMismatch, "batchnorm1d parameter blocks must contain affine and running-stat values");
        }
        return validate_param_offsets(reader, info);
    }

    template <typename Header>
    [[nodiscard]] auto parse_batch_norm2d(const Reader& reader, LayerInfo& info) noexcept -> Status
    {
        Header header {};
        EDGEIST_RETURN_IF_ERROR(begin_layer(reader, info, header));
        info.input = TensorShape { header.channelsIn, 1, header.dimensionInputX / std::max<std::uint16_t>(header.channelsIn, 1) };
        info.output = TensorShape { header.channelsOut, 1, header.dimensionOutputX / std::max<std::uint16_t>(header.channelsOut, 1) };
        take_parameter_fields(header, info);
        if (header.channelsIn == 0U || header.channelsOut == 0U || header.dimensionInputX % header.channelsIn != 0U || header.dimensionOutputX % header.channelsOut != 0U) {
            return make_status(ErrorCode::ShapeMismatch, "batchnorm2d flattened dimensions are not divisible by channels");
        }
        if (header.channelsIn != header.channelsOut || header.dimensionInputX != header.dimensionOutputX) {
            return make_status(ErrorCode::ShapeMismatch, "batchnorm2d input/output shapes must match");
        }
        if (!is_supported_runtime_encoding(info.data_encoding)) {
            return make_status(ErrorCode::UnsupportedDataEncoding, "batchnorm parameter encoding must be int8, fp16, or fp32");
        }
        const auto expected_params = static_cast<std::uint64_t>(header.channelsOut) * 2U;
        if (expected_params != static_cast<std::uint64_t>(info.weights_frozen) + info.weights_trainable
            || expected_params != static_cast<std::uint64_t>(info.bias_frozen) + info.bias_trainable) {
            return make_status(ErrorCode::ShapeMismatch, "batchnorm2d parameter blocks must contain affine and running-stat values");
        }
        return validate_param_offsets(reader, info);
    }

    template <typename Header>
    [[nodiscard]] auto parse_adaptive_avg_pool1d(const Reader& reader, LayerInfo& info) noexcept -> Status
    {
        Header header {};
        EDGEIST_RETURN_IF_ERROR(begin_layer(reader, info, header));
        info.input = TensorShape { header.channelsIn, 1, header.dimensionInputX };
        info.output = TensorShape { header.channelsOut, 1, header.dimensionOutputX };
        std::size_t ignored = 0;
        EDGEIST_RETURN_IF_ERROR(info.input.elements(ignored));
        EDGEIST_RETURN_IF_ERROR(info.output.elements(ignored));
        if (header.channelsIn != header.channelsOut) {
            return make_status(ErrorCode::ShapeMismatch, "adaptive avg pool1d channels must match");
        }
        return Status::success();
    }

    template <typename Header>
    [[nodiscard]] auto parse_adaptive_avg_pool2d(const Reader& reader, LayerInfo& info) noexcept -> Status
    {
        Header header {};
        EDGEIST_RETURN_IF_ERROR(begin_layer(reader, info, header));
        info.input = TensorShape { header.channelsIn, header.dimensionInputY, header.dimensionInputX };
        info.output = TensorShape { header.channelsOut, header.dimensionOutputY, header.dimensionOutputX };
        std::size_t ignored = 0;
        EDGEIST_RETURN_IF_ERROR(info.input.elements(ignored));
        EDGEIST_RETURN_IF_ERROR(info.output.elements(ignored));
        if (header.channelsIn != header.channelsOut) {
            return make_status(ErrorCode::ShapeMismatch, "adaptive avg pool2d channels must match");
        }
        return Status::success();
    }

    template <typename Header>
    [[nodiscard]] auto parse_dropout(const Reader& reader, LayerInfo& info) noexcept -> Status
    {
        Header header {};
        EDGEIST_RETURN_IF_ERROR(begin_layer(reader, info, header));
        info.input = TensorShape { 1, 1, header.dimensionInputX };
        info.output = TensorShape { 1, 1, header.dimensionOutputX };
        info.dropout_rate = header.dropoutRate;
        // Written so that a NaN rate is rejected too.
        if (header.dimensionInputX != header.dimensionOutputX || !(header.dropoutRate >= 0.0F && header.dropoutRate < 1.0F)) {
            return make_status(ErrorCode::ShapeMismatch, "invalid dropout dimensions or rate");
        }
        return validate_nonzero(header.dimensionInputX, "dropout dimension is zero");
    }

    // Add and Mul (layout 3). The tensors are described by element counts; the shape is
    // { channels, 1, elements / channels }, like the one of BatchNorm2d.
    [[nodiscard]] auto parse_binary(const Reader& reader, LayerInfo& info) noexcept -> Status
    {
        BinaryHeaderV3 header {};
        EDGEIST_RETURN_IF_ERROR(begin_layer(reader, info, header));
        EDGEIST_RETURN_IF_ERROR(take_activation(header, info));
        if (header.reserved != 0U) {
            return make_status(ErrorCode::InvalidModel, "reserved field of a binary layer header must be zero");
        }
        if (header.channels == 0U || header.dimensionInputX == 0U || header.dimensionInputX % header.channels != 0U) {
            return make_status(ErrorCode::ShapeMismatch, "binary layer elements must be a non-zero multiple of its channels");
        }
        EDGEIST_RETURN_IF_ERROR(validate_nonzero(header.dimensionInput2X, "binary layer second input dimension is zero"));
        info.input = TensorShape { header.channels, 1, header.dimensionInputX / header.channels };
        info.output = info.input;
        info.second_input_elements = header.dimensionInput2X;
        if (info.id == LayerId::Add && header.dimensionInput2X != header.dimensionInputX) {
            return make_status(ErrorCode::ShapeMismatch, "add needs two inputs with the same element count");
        }
        if (info.id == LayerId::Mul && header.dimensionInput2X != header.dimensionInputX && header.dimensionInput2X != header.channels) {
            return make_status(ErrorCode::ShapeMismatch, "mul second input must have the elements of the first input or one value per channel");
        }
        return Status::success();
    }

    // LSTM and GRU (layout 3).
    [[nodiscard]] auto parse_recurrent(const Reader& reader, LayerInfo& info) noexcept -> Status
    {
        RecurrentHeaderV3 header {};
        EDGEIST_RETURN_IF_ERROR(begin_layer(reader, info, header));
        take_parameter_fields(header, info);
        if (header.reserved != 0U || (header.flags & static_cast<std::uint8_t>(~kRecurrentFlagReturnSequences)) != 0U) {
            return make_status(ErrorCode::InvalidModel, "reserved field or flag bits of a recurrent layer header must be zero");
        }
        if (header.inputSize == 0U || header.hiddenSize == 0U || header.timeSteps == 0U) {
            return make_status(ErrorCode::ShapeMismatch, "recurrent layer input size, hidden size and time steps must be non-zero");
        }
        info.input_size = header.inputSize;
        info.hidden_size = header.hiddenSize;
        info.time_steps = header.timeSteps;
        info.return_sequences = (header.flags & kRecurrentFlagReturnSequences) != 0U;
        info.input = TensorShape { header.timeSteps, 1, header.inputSize };
        info.output = TensorShape { info.return_sequences ? header.timeSteps : 1U, 1, header.hiddenSize };
        std::size_t ignored = 0;
        EDGEIST_RETURN_IF_ERROR(info.input.elements(ignored));
        EDGEIST_RETURN_IF_ERROR(info.output.elements(ignored));
        if (!is_supported_runtime_encoding(info.data_encoding)) {
            return make_status(ErrorCode::UnsupportedDataEncoding, "recurrent parameter encoding must be int8, fp16, or fp32");
        }
        const std::uint64_t gate_rows = static_cast<std::uint64_t>(recurrent_gate_count(info.id)) * header.hiddenSize;
        const std::uint64_t expected_w = gate_rows * (static_cast<std::uint64_t>(header.inputSize) + header.hiddenSize);
        if (expected_w != static_cast<std::uint64_t>(info.weights_frozen) + info.weights_trainable) {
            return make_status(ErrorCode::ShapeMismatch, "recurrent weight count must be G*H*(I+H)");
        }
        if (2U * gate_rows != static_cast<std::uint64_t>(info.bias_frozen) + info.bias_trainable) {
            return make_status(ErrorCode::ShapeMismatch, "recurrent bias count must be 2*G*H");
        }
        return validate_param_offsets(reader, info);
    }

    [[nodiscard]] auto parse_layer(const Reader& reader, LayerInfo& info) noexcept -> Status
    {
        const bool v3 = reader.layout >= kFormatLayout3;
        switch (info.id) {
        case LayerId::Linear:
            return v3 ? parse_linear<LinearHeaderV3>(reader, info) : parse_linear<LinearHeader>(reader, info);
        case LayerId::Conv2d:
            return v3 ? parse_conv2d<Conv2dHeaderV3>(reader, info) : parse_conv2d<Conv2dHeader>(reader, info);
        case LayerId::MaxPool2d:
            return v3 ? parse_max_pool2d<MaxPool2dHeaderV3>(reader, info) : parse_max_pool2d<MaxPool2dHeader>(reader, info);
        case LayerId::ReLU:
        case LayerId::ReLU6:
        case LayerId::Sigmoid:
        case LayerId::Tanh:
        case LayerId::HardSigmoid:
        case LayerId::HardSwish:
        case LayerId::Softmax:
        case LayerId::Flatten:
            return v3 ? parse_unary<UnaryHeaderV3>(reader, info) : parse_unary<UnaryHeader>(reader, info);
        case LayerId::BatchNorm1d:
            return v3 ? parse_batch_norm1d<BatchNorm1dHeaderV3>(reader, info) : parse_batch_norm1d<BatchNorm1dHeader>(reader, info);
        case LayerId::BatchNorm2d:
            return v3 ? parse_batch_norm2d<BatchNorm2dHeaderV3>(reader, info) : parse_batch_norm2d<BatchNorm2dHeader>(reader, info);
        case LayerId::AdaptiveAvgPool1d:
            return v3 ? parse_adaptive_avg_pool1d<AdaptiveAvgPool1dHeaderV3>(reader, info)
                      : parse_adaptive_avg_pool1d<AdaptiveAvgPool1dHeader>(reader, info);
        case LayerId::AdaptiveAvgPool2d:
            return v3 ? parse_adaptive_avg_pool2d<AdaptiveAvgPool2dHeaderV3>(reader, info)
                      : parse_adaptive_avg_pool2d<AdaptiveAvgPool2dHeader>(reader, info);
        case LayerId::Dropout:
            return v3 ? parse_dropout<DropoutHeaderV3>(reader, info) : parse_dropout<DropoutHeader>(reader, info);
        case LayerId::Add:
        case LayerId::Mul:
            return parse_binary(reader, info);
        case LayerId::LSTM:
        case LayerId::GRU:
            return parse_recurrent(reader, info);
        }
        return make_status(ErrorCode::UnsupportedLayer, "unsupported layer id in model image");
    }

    // --- Predecessor table -------------------------------------------------------------------
    //
    // predecessorNr entries of u16 directly behind the layer header. An entry is the number
    // of the layer whose output this layer reads and must be smaller than the layer's own
    // number. Layer 0 has no layer before it: it reads the model input, and its entry is 0.
    // An omitted table (predecessorNr = 0) means "the previous layer".
    //
    // Layout 2 keeps the checks it always had: any number of entries, and the entries of
    // layer 0 are not looked at. Layout 3 is strict: the table is omitted or has one entry
    // per input (binary layers: exactly two), the entry of layer 0 must be 0, and layer 0
    // cannot be a binary layer. Only layer 0 reads the model input.
    //
    // The inputs are stored resolved in info.predecessors (see LayerInfo).
    [[nodiscard]] auto read_predecessors(const Reader& reader, LayerInfo& info) noexcept -> Status
    {
        const std::size_t count = info.predecessor_count;
        const std::size_t inputs = layer_input_count(info.id);
        std::size_t end = 0;
        if (!checked_add(info.file_offset + info.header_bytes, count * sizeof(std::uint16_t), end) || end > info.next_file_offset
            || end > reader.model.size()) {
            return make_status(ErrorCode::InvalidModel, "layer predecessor table is truncated");
        }
        if (reader.layout >= kFormatLayout3) {
            if (inputs == 2U && count != 2U) {
                return make_status(ErrorCode::InvalidModel, "a binary layer needs exactly two predecessors");
            }
            if (inputs == 1U && count > 1U) {
                return make_status(ErrorCode::InvalidModel, "a layer with one input has at most one predecessor");
            }
            if (info.layer_nr == 0U && inputs != 1U) {
                return make_status(ErrorCode::InvalidModel, "the first layer reads the model input and cannot be a binary layer");
            }
        }
        std::array<std::uint16_t, 2> listed { 0, 0 };
        for (std::size_t i = 0; i < count; ++i) {
            std::uint16_t pred = 0;
            EDGEIST_RETURN_IF_ERROR(read_struct(reader.model, info.file_offset + info.header_bytes + i * sizeof(std::uint16_t), pred));
            if (info.layer_nr != 0U && pred >= info.layer_nr) {
                return make_status(ErrorCode::InvalidModel, "layer predecessor points to current or future layer");
            }
            if (info.layer_nr == 0U && reader.layout >= kFormatLayout3 && pred != 0U) {
                return make_status(ErrorCode::InvalidModel, "the predecessor entry of the first layer must be 0 (the model input)");
            }
            if (i < listed.size()) {
                listed[i] = pred;
            }
        }
        info.predecessors = { kPredecessorModelInput, kPredecessorNone };
        for (std::size_t k = 0; k < inputs; ++k) {
            if (info.layer_nr == 0U) {
                info.predecessors[k] = kPredecessorModelInput;
            } else if (k < count) {
                info.predecessors[k] = listed[k];
            } else {
                info.predecessors[k] = static_cast<std::uint16_t>(info.layer_nr - 1U);
            }
        }
        return Status::success();
    }

    // --- Quantisation (layout 3) -------------------------------------------------------------

    [[nodiscard]] auto validate_scale(float scale, std::int16_t zero_point, const char* scale_message, const char* zero_point_message) noexcept -> Status
    {
        if (!std::isfinite(scale) || scale < 0.0F) {
            return make_status(ErrorCode::InvalidModel, scale_message);
        }
        if (zero_point < -128 || zero_point > 127 || (scale == 0.0F && zero_point != 0)) {
            return make_status(ErrorCode::InvalidModel, zero_point_message);
        }
        return Status::success();
    }

    // Number of weight scales that means "one per output channel"; 0 for a layer that can
    // only have one scale for all its weights.
    [[nodiscard]] auto per_channel_scale_count(const LayerInfo& info) noexcept -> std::uint32_t
    {
        if (info.id == LayerId::Linear) {
            return info.output.width;
        }
        return info.id == LayerId::Conv2d ? info.output.channels : 0U;
    }

    [[nodiscard]] auto layer_has_weights(LayerId id) noexcept -> bool
    {
        return id == LayerId::Linear || id == LayerId::Conv2d || id == LayerId::BatchNorm1d || id == LayerId::BatchNorm2d
            || layer_is_recurrent(id);
    }

    // The trailer of a layer; needs the predecessor count for the position of the scales.
    [[nodiscard]] auto validate_quantisation(const Reader& reader, const LayerInfo& info) noexcept -> Status
    {
        EDGEIST_RETURN_IF_ERROR(validate_scale(info.output_scale, info.output_zero_point,
            "output scale of a layer must be 0 (not specified) or a positive finite number",
            "output zero point of a layer must be an int8 value and 0 without an output scale"));
        if (!reader.holds_parameters && info.weight_scales_offset != 0U) {
            // The weight scales of a layer outside the partition are not stored; the count stays.
            return make_status(ErrorCode::InvalidModel,
                "a layer outside the partition of a partition image holds no weight scales: its weight scales offset must be 0");
        }
        if (info.weight_scale_count == 0U) {
            return Status::success();
        }
        if (!layer_has_weights(info.id)) {
            return make_status(ErrorCode::InvalidModel, "a layer without weights cannot have weight scales");
        }
        if (info.weight_scale_count != 1U && info.weight_scale_count != per_channel_scale_count(info)) {
            return make_status(ErrorCode::InvalidModel, "weight scale count must be 0, 1 or the number of output channels");
        }
        if (!reader.holds_parameters) {
            return Status::success();
        }
        EDGEIST_RETURN_IF_ERROR(block_in_layer(reader, info, info.weight_scales_offset, info.weight_scale_count, sizeof(float),
            "weight scales outside layer blob", "weight scales overlap the layer header"));
        for (std::size_t i = 0; i < info.weight_scale_count; ++i) {
            float scale = 0.0F;
            EDGEIST_RETURN_IF_ERROR(read_struct(reader.model, info.file_offset + info.weight_scales_offset + i * sizeof(float), scale));
            if (!std::isfinite(scale) || scale <= 0.0F) {
                return make_status(ErrorCode::InvalidModel, "weight scales must be positive finite numbers");
            }
        }
        return Status::success();
    }

} // namespace

ModelView::ModelView(ConstByteSpan model, ConstByteSpan trainable) noexcept
    : model_(model)
    , trainable_(trainable)
{
}

auto ModelView::validate() -> Status
{
    info_ = {};
    if (model_.data() == nullptr || model_.size() == 0U) {
        return make_status(ErrorCode::NullPointer, "model buffer is null or empty");
    }
    if (model_.size() < sizeof(ModelHeaderPrefix)) {
        return make_status(ErrorCode::InvalidModel, "model is shorter than the fixed header");
    }

    EDGEIST_RETURN_IF_ERROR(read_struct(model_, 0, info_.header));
    info_.model_bytes = model_.size();
    info_.trainable_bytes = trainable_.size();

    if (info_.header.magicNumber != kNmcfMagic) {
        return make_status(ErrorCode::InvalidModel, "invalid NMCF magic number");
    }
    const auto layout = format_layout_of_version(info_.header.version);
    if (layout == 0U) {
        return make_status(ErrorCode::InvalidModel, "model format version is newer than this runtime reads (layout 3, version 03.xx.xx)");
    }
    info_.format_layout = layout;
    Reader reader { model_, trainable_.size(), layout };

    std::size_t fixed_header_bytes = sizeof(ModelHeaderPrefix);
    bool partial = false;
    if (layout >= kFormatLayout3) {
        fixed_header_bytes = sizeof(ModelHeaderV3);
        if (model_.size() < fixed_header_bytes) {
            return make_status(ErrorCode::InvalidModel, "model is shorter than the fixed header");
        }
        ModelHeaderV3 header {};
        EDGEIST_RETURN_IF_ERROR(read_struct(model_, 0, header));
        info_.input_scale = header.inputScale;
        info_.input_zero_point = header.inputZeroPoint;
        EDGEIST_RETURN_IF_ERROR(validate_scale(info_.input_scale, info_.input_zero_point,
            "input scale of the model must be 0 (not specified) or a positive finite number",
            "input zero point of the model must be an int8 value and 0 without an input scale"));
        if ((header.flags & static_cast<std::uint16_t>(~kModelFlagsKnown)) != 0U) {
            return make_status(ErrorCode::InvalidModel, "unknown flag bits in the model header");
        }
        partial = (header.flags & kModelFlagPartitionImage) != 0U;
    }

    const std::uint16_t max_layers = layout >= kFormatLayout3 ? kMaxLayerCount : kMaxLayerCountLayout2;
    if (info_.header.layerNrs == 0U || info_.header.layerNrs > max_layers) {
        return make_status(ErrorCode::InvalidModel, "invalid layer count");
    }
    const std::size_t layer_count = info_.header.layerNrs;
    std::size_t min_header_size = 0;
    if (!checked_add(fixed_header_bytes, layer_count * sizeof(std::uint32_t), min_header_size)) {
        return make_status(ErrorCode::OutOfBounds, "header size overflow");
    }
    if (info_.header.headerSize < min_header_size || info_.header.headerSize > model_.size()) {
        return make_status(ErrorCode::InvalidModel, "headerSize is outside valid range");
    }
    info_.input = TensorShape { info_.header.channelsIn, info_.header.dimensionInputY, info_.header.dimensionInputX };
    info_.output = TensorShape { info_.header.channelsOut, info_.header.dimensionOutputY, info_.header.dimensionOutputX };
    std::size_t model_input_elements = 0;
    std::size_t model_output_elements = 0;
    EDGEIST_RETURN_IF_ERROR(info_.input.elements(model_input_elements));
    EDGEIST_RETURN_IF_ERROR(info_.output.elements(model_output_elements));

    // Which parameters the image holds: those of every layer, or, in a partition image, those
    // of the layer range of its descriptor, which lies directly behind the offset table.
    auto& image = info_.partition_image;
    image = PartitionImageInfo {};
    image.last_layer = static_cast<std::uint16_t>(layer_count);
    image.complete_model_bytes = model_.size();
    image.complete_trainable_bytes = trainable_.size();
    PartitionDescriptorV3 descriptor {};
    if (partial) {
        if (info_.header.headerSize < min_header_size + sizeof(descriptor)) {
            return make_status(ErrorCode::InvalidModel, "headerSize leaves no room for the partition descriptor behind the offset table");
        }
        EDGEIST_RETURN_IF_ERROR(read_struct(model_, min_header_size, descriptor));
        if (descriptor.descriptorBytes != sizeof(descriptor)) {
            return make_status(ErrorCode::InvalidModel, "the partition descriptor has an unknown size");
        }
        if (descriptor.reserved != 0U) {
            return make_status(ErrorCode::InvalidModel, "reserved field of the partition descriptor must be zero");
        }
        if (descriptor.firstLayer >= descriptor.lastLayer || descriptor.lastLayer > layer_count) {
            return make_status(ErrorCode::InvalidModel, "the partition descriptor names no layer range of the model");
        }
        if (descriptor.trainableOffset > descriptor.completeTrainableBytes
            || descriptor.trainableBytes > descriptor.completeTrainableBytes - descriptor.trainableOffset) {
            return make_status(ErrorCode::InvalidModel, "the trainable window of the partition descriptor lies outside the complete trainable image");
        }
        if (trainable_.size() != descriptor.trainableBytes) {
            return make_status(ErrorCode::InvalidModel,
                "the trainable image does not belong to this partition image: its size is not the one the partition descriptor gives");
        }
        image.partial = true;
        image.first_layer = descriptor.firstLayer;
        image.last_layer = descriptor.lastLayer;
        image.trainable_offset = descriptor.trainableOffset;
        image.complete_model_bytes = descriptor.completeModelBytes;
        image.complete_model_crc = descriptor.completeModelCrc;
        image.complete_trainable_bytes = descriptor.completeTrainableBytes;
        image.complete_trainable_crc = descriptor.completeTrainableCrc;
    }
    reader.trainable_offset = image.trainable_offset;
    reader.complete_trainable_size = image.complete_trainable_bytes;

    std::vector<std::uint32_t> offsets(layer_count);
    for (std::size_t i = 0; i < layer_count; ++i) {
        EDGEIST_RETURN_IF_ERROR(read_u32(model_, fixed_header_bytes + i * sizeof(std::uint32_t), offsets[i]));
        if (offsets[i] < info_.header.headerSize || offsets[i] >= model_.size()) {
            return make_status(ErrorCode::InvalidModel, "layer offset outside model image");
        }
        if (i > 0 && offsets[i] <= offsets[i - 1]) {
            return make_status(ErrorCode::InvalidModel, "layer offsets must be strictly increasing");
        }
    }

    info_.layers.reserve(layer_count);
    for (std::size_t i = 0; i < layer_count; ++i) {
        // The id is the first byte of the layer prefix in both layouts.
        std::uint8_t raw_id = 0;
        EDGEIST_RETURN_IF_ERROR(read_struct(model_, offsets[i], raw_id));
        LayerInfo info {};
        if (!known_layer_id(raw_id, layout, info.id)) {
            return make_status(ErrorCode::UnsupportedLayer, "unsupported layer id in model image");
        }
        info.file_offset = offsets[i];
        info.next_file_offset = (i + 1U < layer_count) ? offsets[i + 1U] : model_.size();
        if (info.next_file_offset <= info.file_offset) {
            return make_status(ErrorCode::InvalidModel, "invalid layer byte range");
        }
        const auto layer_bytes = info.next_file_offset - info.file_offset;
        Reader layer_reader = reader;
        layer_reader.holds_parameters = info_.holds_parameters(i);

        EDGEIST_RETURN_IF_ERROR(parse_layer(layer_reader, info));

        if (info.header_bytes > layer_bytes) {
            return make_status(ErrorCode::InvalidModel, "layer header exceeds its byte range");
        }
        if (info.layer_nr != i) {
            return make_status(ErrorCode::InvalidModel, "layerNr does not match offset table order");
        }
        EDGEIST_RETURN_IF_ERROR(read_predecessors(layer_reader, info));
        if (layout >= kFormatLayout3) {
            EDGEIST_RETURN_IF_ERROR(validate_quantisation(layer_reader, info));
        }
        info_.layers.push_back(info);
    }
    if (partial) {
        // The trainable image of the partition is its window of the complete one: the blocks of
        // its layers lie inside (checked layer by layer above), and so the windows of the
        // partitions of a table lie one behind the other.
        std::size_t window_offset = 0;
        std::size_t window_bytes = 0;
        EDGEIST_RETURN_IF_ERROR(trainable_window(info_, image.first_layer, image.last_layer, window_offset, window_bytes));
        if (window_offset != descriptor.trainableOffset || window_bytes != descriptor.trainableBytes) {
            return make_status(ErrorCode::InvalidModel, "the trainable window of the partition descriptor is not the window of its layers");
        }
    }

    // Tensor sizes along the predecessor table: every input of a layer has the element
    // count of the output it reads. Layout 2 never compared the model header with the
    // layers and still does not; layout 3 requires the model input to fit the first layer
    // and the model output to be the output of the last layer.
    for (const auto& layer : info_.layers) {
        std::size_t expected = 0;
        EDGEIST_RETURN_IF_ERROR(layer.input_elements(expected));
        for (std::size_t k = 0; k < layer.input_count(); ++k) {
            if (k == 1U) {
                expected = layer.second_input_elements;
            }
            const auto pred = layer.predecessors[k];
            if (pred == kPredecessorModelInput) {
                if (layout >= kFormatLayout3 && model_input_elements != expected) {
                    return make_status(ErrorCode::ShapeMismatch, "input size of the first layer does not match the model input");
                }
                continue;
            }
            std::size_t produced = 0;
            EDGEIST_RETURN_IF_ERROR(info_.layers[pred].output_elements(produced));
            if (produced != expected) {
                return make_status(ErrorCode::ShapeMismatch, "layer input size does not match the output of its predecessor");
            }
        }
    }
    if (layout >= kFormatLayout3) {
        std::size_t last_out = 0;
        EDGEIST_RETURN_IF_ERROR(info_.layers.back().output_elements(last_out));
        if (last_out != model_output_elements) {
            return make_status(ErrorCode::ShapeMismatch, "output size of the last layer does not match the model output");
        }
    }

    return Status::success();
}

auto ModelView::weight_scale(const LayerInfo& layer, std::size_t index, float& out) const noexcept -> Status
{
    if (index >= layer.weight_scale_count) {
        return make_status(ErrorCode::OutOfBounds, "weight scale index outside the scales of the layer");
    }
    if (!info_.holds_parameters(layer.layer_nr)) {
        return make_status(ErrorCode::OutOfBounds, "the partition image does not hold the weight scales of this layer");
    }
    std::size_t offset = 0;
    if (!checked_add(layer.file_offset, layer.weight_scales_offset, offset) || !checked_add_mul(offset, index, sizeof(float), offset)) {
        return make_status(ErrorCode::OutOfBounds, "weight scale offset overflow");
    }
    return read_struct(model_, offset, out);
}

auto trainable_window(const ModelInfo& info, std::size_t first_layer, std::size_t last_layer, std::size_t& offset, std::size_t& bytes) noexcept
    -> Status
{
    const auto count = info.layers.size();
    if (first_layer > last_layer || last_layer > count) {
        return make_status(ErrorCode::InvalidArgument, "the layer range of a trainable window lies outside the model");
    }
    // begin(l): where the window of a range that starts with layer l begins.
    const auto begin = [&info, count](std::size_t layer) noexcept -> std::size_t {
        if (layer == 0U) {
            return 0U;
        }
        std::size_t smallest = info.partition_image.complete_trainable_bytes;
        for (std::size_t i = layer; i < count; ++i) {
            const auto& candidate = info.layers[i];
            if (candidate.weights_trainable != 0U) {
                smallest = std::min<std::size_t>(smallest, candidate.offsets.weightsTrainableOffset);
            }
            if (candidate.bias_trainable != 0U) {
                smallest = std::min<std::size_t>(smallest, candidate.offsets.biasTrainableOffset);
            }
        }
        return smallest;
    };
    const auto start = begin(first_layer);
    const auto end = begin(last_layer);
    if (end < start) {
        return make_status(ErrorCode::InvalidModel,
            "the trainable image is not stored in the order of the layers: the layer range has no window of its own in it");
    }
    offset = start;
    bytes = end - start;
    return Status::success();
}

auto validate_model(ConstByteSpan model, ConstByteSpan trainable, ModelInfo* out) -> Status
{
    ModelView view(model, trainable);
    EDGEIST_RETURN_IF_ERROR(view.validate());
    if (out != nullptr) {
        *out = view.take_info(); // one copy of the layer table on the heap, not two
    }
    return Status::success();
}

} // namespace edgeist
