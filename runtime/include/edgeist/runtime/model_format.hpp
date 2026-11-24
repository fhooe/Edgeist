#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

#include "edgeist/runtime/activations.hpp"
#include "edgeist/runtime/numeric.hpp"
#include "edgeist/runtime/span.hpp"
#include "edgeist/runtime/status.hpp"
#include "edgeist/runtime/tensor.hpp"

namespace edgeist {

inline constexpr std::uint32_t kNmcfMagic = 0x46434D4EU;

// --- Format layouts ---------------------------------------------------------------------
//
// The byte layout of a model image follows from the major number of the 8-byte `version`
// field ("MM.mm.pp", see format_layout_of_version). Layout 2 is the format of every model
// written before layout 3 existed; layout 3 adds a 16-bit layer number, the TensorQuant
// trailer, fused activations, 16-bit convolution groups, and the binary and recurrent
// layers. doc/file_format.md describes both byte for byte.
//
// Both layouts are parsed into the same LayerInfo/ModelInfo. Nothing outside
// model_format.cpp interprets the raw header of a layer; the packed structs below are
// public only for writers (tests, tools, examples).
inline constexpr std::uint8_t kFormatLayout2 = 2;
inline constexpr std::uint8_t kFormatLayout3 = 3;

// Layout 3. A layout-2 model holds at most kMaxLayerCountLayout2 layers, because its
// layer number is one byte.
inline constexpr std::uint16_t kMaxLayerCount = 4096;
inline constexpr std::uint16_t kMaxLayerCountLayout2 = 256;

// Values of LayerInfo::predecessors that are not a layer number.
inline constexpr std::uint16_t kPredecessorModelInput = 0xFFFFU; // the layer reads the model input
inline constexpr std::uint16_t kPredecessorNone = 0xFFFEU; // unused entry (the layer has one input)

enum class LayerId : std::uint8_t {
    Linear = 1,
    Flatten = 2,
    Conv2d = 3,
    Dropout = 4,
    MaxPool2d = 5,
    ReLU = 6,
    Softmax = 7,
    AdaptiveAvgPool1d = 8,
    AdaptiveAvgPool2d = 9,
    BatchNorm1d = 10,
    BatchNorm2d = 11,
    // Standalone activation layers; they use UnaryHeader like ReLU.
    ReLU6 = 12,
    Sigmoid = 13,
    Tanh = 14,
    HardSigmoid = 15,
    HardSwish = 16,
    // Layout 3 only.
    Add = 17, // element-wise sum of two inputs (BinaryHeaderV3)
    Mul = 18, // element-wise product; second input: same size or one value per channel
    LSTM = 19, // RecurrentHeaderV3
    GRU = 20, // RecurrentHeaderV3
};

enum class DataEncodingId : std::uint8_t {
    Float32 = 0,
    Float16 = 1,
    Float64 = 2,
    Int32 = 3,
    Int64 = 4,
    Int8 = 5,
};

[[nodiscard]] constexpr auto data_encoding_bytes(DataEncodingId encoding) noexcept -> std::size_t
{
    switch (encoding) {
    case DataEncodingId::Float32:
        return 4U;
    case DataEncodingId::Float16:
        return 2U;
    case DataEncodingId::Float64:
        return 8U;
    case DataEncodingId::Int32:
        return 4U;
    case DataEncodingId::Int64:
        return 8U;
    case DataEncodingId::Int8:
        return 1U;
    }
    return 0U;
}

[[nodiscard]] constexpr auto is_supported_runtime_encoding(DataEncodingId encoding) noexcept -> bool
{
    return encoding == DataEncodingId::Float32 || encoding == DataEncodingId::Float16 || encoding == DataEncodingId::Int8;
}

[[nodiscard]] constexpr auto data_encoding_to_numeric_type(DataEncodingId encoding) noexcept -> NumericDataType
{
    switch (encoding) {
    case DataEncodingId::Int8:
        return NumericDataType::Int8;
    case DataEncodingId::Float16:
        return NumericDataType::Float16;
    case DataEncodingId::Float32:
    case DataEncodingId::Float64:
    case DataEncodingId::Int32:
    case DataEncodingId::Int64:
        return NumericDataType::Float32;
    }
    return NumericDataType::Float32;
}

[[nodiscard]] constexpr auto numeric_type_to_data_encoding(NumericDataType type) noexcept -> DataEncodingId
{
    switch (type) {
    case NumericDataType::Int8:
        return DataEncodingId::Int8;
    case NumericDataType::Float16:
        return DataEncodingId::Float16;
    case NumericDataType::Float32:
        return DataEncodingId::Float32;
    }
    return DataEncodingId::Float32;
}

[[nodiscard]] constexpr auto layer_name(LayerId id) noexcept -> std::string_view
{
    switch (id) {
    case LayerId::Linear:
        return "Linear";
    case LayerId::Flatten:
        return "Flatten";
    case LayerId::Conv2d:
        return "Conv2D";
    case LayerId::Dropout:
        return "Dropout";
    case LayerId::MaxPool2d:
        return "MaxPool2D";
    case LayerId::ReLU:
        return "ReLU";
    case LayerId::Softmax:
        return "Softmax";
    case LayerId::AdaptiveAvgPool1d:
        return "AdaptiveAvgPool1D";
    case LayerId::AdaptiveAvgPool2d:
        return "AdaptiveAvgPool2D";
    case LayerId::BatchNorm1d:
        return "BatchNorm1D";
    case LayerId::BatchNorm2d:
        return "BatchNorm2D";
    case LayerId::ReLU6:
        return "ReLU6";
    case LayerId::Sigmoid:
        return "Sigmoid";
    case LayerId::Tanh:
        return "Tanh";
    case LayerId::HardSigmoid:
        return "HardSigmoid";
    case LayerId::HardSwish:
        return "HardSwish";
    case LayerId::Add:
        return "Add";
    case LayerId::Mul:
        return "Mul";
    case LayerId::LSTM:
        return "LSTM";
    case LayerId::GRU:
        return "GRU";
    }
    return "Unknown";
}

// Function applied by a standalone activation layer; ActivationKind::None for every
// other layer. All layers with a kind other than None are executed by
// layers::ActivationLayer.
[[nodiscard]] constexpr auto layer_activation_kind(LayerId id) noexcept -> ActivationKind
{
    switch (id) {
    case LayerId::ReLU:
        return ActivationKind::ReLU;
    case LayerId::ReLU6:
        return ActivationKind::ReLU6;
    case LayerId::Sigmoid:
        return ActivationKind::Sigmoid;
    case LayerId::Tanh:
        return ActivationKind::Tanh;
    case LayerId::HardSigmoid:
        return ActivationKind::HardSigmoid;
    case LayerId::HardSwish:
        return ActivationKind::HardSwish;
    case LayerId::Linear:
    case LayerId::Flatten:
    case LayerId::Conv2d:
    case LayerId::Dropout:
    case LayerId::MaxPool2d:
    case LayerId::Softmax:
    case LayerId::AdaptiveAvgPool1d:
    case LayerId::AdaptiveAvgPool2d:
    case LayerId::BatchNorm1d:
    case LayerId::BatchNorm2d:
    case LayerId::Add:
    case LayerId::Mul:
    case LayerId::LSTM:
    case LayerId::GRU:
        break;
    }
    return ActivationKind::None;
}

// Add and Mul: two inputs, described by BinaryHeaderV3.
[[nodiscard]] constexpr auto layer_is_binary(LayerId id) noexcept -> bool
{
    return id == LayerId::Add || id == LayerId::Mul;
}

// LSTM and GRU: described by RecurrentHeaderV3.
[[nodiscard]] constexpr auto layer_is_recurrent(LayerId id) noexcept -> bool
{
    return id == LayerId::LSTM || id == LayerId::GRU;
}

// Number of tensors a layer reads: 2 for the binary layers, 1 for every other layer.
[[nodiscard]] constexpr auto layer_input_count(LayerId id) noexcept -> std::size_t
{
    return layer_is_binary(id) ? 2U : 1U;
}

// Gates per hidden unit, G in the parameter counts of a recurrent layer: 4 for LSTM
// (order i, f, g, o), 3 for GRU (order r, z, n), 0 for every other layer.
[[nodiscard]] constexpr auto recurrent_gate_count(LayerId id) noexcept -> std::uint32_t
{
    if (id == LayerId::LSTM) {
        return 4U;
    }
    return id == LayerId::GRU ? 3U : 0U;
}

// Layout that the `version` field of a model header selects, from its major number (the
// first two bytes): not two ASCII digits, or 00 to 02 -> layout 2; 03 -> layout 3.
// Returns 0 for a major number above 03: such a model is newer than this reader.
[[nodiscard]] constexpr auto format_layout_of_version(const std::array<std::uint8_t, 8>& version) noexcept -> std::uint8_t
{
    const auto is_digit = [](std::uint8_t c) noexcept { return c >= static_cast<std::uint8_t>('0') && c <= static_cast<std::uint8_t>('9'); };
    if (!is_digit(version[0]) || !is_digit(version[1])) {
        return kFormatLayout2;
    }
    const auto major = static_cast<unsigned>(version[0] - static_cast<std::uint8_t>('0')) * 10U
        + static_cast<unsigned>(version[1] - static_cast<std::uint8_t>('0'));
    if (major <= kFormatLayout2) {
        return kFormatLayout2;
    }
    return major == kFormatLayout3 ? kFormatLayout3 : std::uint8_t { 0 };
}

// --- Layout 2 ------------------------------------------------------------------------------
//
// The structs keep the names they had before layout 3 existed. ModelHeaderPrefix is also
// the first part of the layout-3 model header, and ParamOffsets is used by both layouts.
#pragma pack(push, 1)
struct ModelHeaderPrefix {
    std::uint16_t headerSize;
    std::uint32_t magicNumber;
    std::array<std::uint8_t, 8> version;
    std::uint16_t layerNrs;
    std::uint16_t channelsIn;
    std::uint32_t dimensionInputX;
    std::uint32_t dimensionInputY;
    std::uint16_t channelsOut;
    std::uint32_t dimensionOutputX;
    std::uint32_t dimensionOutputY;
};

struct LayerPrefix {
    std::uint8_t id;
    std::uint8_t layerNr;
    std::uint8_t predecessorNr;
};

struct ParamOffsets {
    std::uint32_t pruningMaskOffset;
    std::uint32_t weightsMaskOffset;
    std::uint32_t weightsTrainableOffset;
    std::uint32_t weightsFrozenOffset;
    std::uint32_t biasMaskOffset;
    std::uint32_t biasTrainableOffset;
    std::uint32_t biasFrozenOffset;
};

struct LinearHeader {
    std::uint8_t id;
    std::uint8_t layerNr;
    std::uint8_t predecessorNr;
    std::uint32_t dimensionInputX;
    std::uint32_t dimensionOutputX;
    std::uint8_t dataEncoding;
    std::uint32_t weightsAmountFrozen;
    std::uint32_t weightsAmountTrainable;
    std::uint16_t biasAmountFrozen;
    std::uint32_t biasAmountTrainable;
    ParamOffsets offsets;
};

struct Conv2dHeader {
    std::uint8_t id;
    std::uint8_t layerNr;
    std::uint8_t predecessorNr;
    std::uint32_t dimensionInputX;
    std::uint32_t dimensionInputY;
    std::uint32_t dimensionOutputX;
    std::uint32_t dimensionOutputY;
    std::uint16_t channelsIn;
    std::uint16_t channelsOut;
    std::array<std::uint8_t, 2> kernelSize;
    std::array<std::uint8_t, 2> padding;
    std::array<std::uint8_t, 2> stride;
    std::array<std::uint8_t, 2> dilation;
    std::uint8_t groups;
    std::uint8_t dataEncoding;
    std::uint32_t weightsAmountFrozen;
    std::uint32_t weightsAmountTrainable;
    std::uint16_t biasAmountFrozen;
    std::uint32_t biasAmountTrainable;
    ParamOffsets offsets;
};

struct MaxPool2dHeader {
    std::uint8_t id;
    std::uint8_t layerNr;
    std::uint8_t predecessorNr;
    std::uint32_t dimensionInputX;
    std::uint32_t dimensionInputY;
    std::uint32_t dimensionOutputX;
    std::uint32_t dimensionOutputY;
    std::uint16_t channelsIn;
    std::uint16_t channelsOut;
    std::uint8_t kernelSize;
    std::uint8_t padding;
    std::uint8_t stride;
    std::uint8_t dilation;
};

struct UnaryHeader {
    std::uint8_t id;
    std::uint8_t layerNr;
    std::uint8_t predecessorNr;
    std::uint32_t dimensionInputX;
    std::uint32_t dimensionOutputX;
};

struct BatchNorm1dHeader {
    std::uint8_t id;
    std::uint8_t layerNr;
    std::uint8_t predecessorNr;
    std::uint32_t dimensionInputX;
    std::uint32_t dimensionOutputX;
    std::uint8_t dataEncoding;
    std::uint32_t weightsAmountFrozen;
    std::uint32_t weightsAmountTrainable;
    std::uint16_t biasAmountFrozen;
    std::uint32_t biasAmountTrainable;
    ParamOffsets offsets;
};

struct BatchNorm2dHeader {
    std::uint8_t id;
    std::uint8_t layerNr;
    std::uint8_t predecessorNr;
    std::uint32_t dimensionInputX;
    std::uint32_t dimensionOutputX;
    std::uint16_t channelsIn;
    std::uint16_t channelsOut;
    std::uint8_t dataEncoding;
    std::uint32_t weightsAmountFrozen;
    std::uint32_t weightsAmountTrainable;
    std::uint16_t biasAmountFrozen;
    std::uint32_t biasAmountTrainable;
    ParamOffsets offsets;
};

struct AdaptiveAvgPool1dHeader {
    std::uint8_t id;
    std::uint8_t layerNr;
    std::uint8_t predecessorNr;
    std::uint32_t dimensionInputX;
    std::uint32_t dimensionOutputX;
    std::uint16_t channelsIn;
    std::uint16_t channelsOut;
};

struct AdaptiveAvgPool2dHeader {
    std::uint8_t id;
    std::uint8_t layerNr;
    std::uint8_t predecessorNr;
    std::uint32_t dimensionInputX;
    std::uint32_t dimensionInputY;
    std::uint32_t dimensionOutputX;
    std::uint32_t dimensionOutputY;
    std::uint16_t channelsIn;
    std::uint16_t channelsOut;
};

struct DropoutHeader {
    std::uint8_t id;
    std::uint8_t layerNr;
    std::uint8_t predecessorNr;
    std::uint32_t dimensionInputX;
    std::uint32_t dimensionOutputX;
    float dropoutRate;
};

// --- Layout 3 ------------------------------------------------------------------------------
//
// Differences to layout 2: the layer prefix is id: u8, layerNr: u16, predecessorNr: u8;
// every layer header ends with a TensorQuant trailer; the model header has three more
// fields; Linear and Conv2d carry biasEncoding and a fused activation; Conv2d groups are
// 16 bit. As in layout 2, the predecessor table (predecessorNr entries of u16) follows
// the layer header directly, i.e. it comes after the trailer.

// Quantisation of a layer's output and weights; the last 12 bytes of every layer header.
struct TensorQuant {
    float outputScale; // 0.0 = not specified (use QuantizationConfig)
    std::int16_t outputZeroPoint; // int8 zero point of the layer output, -128..127; 0 when outputScale is 0
    std::uint16_t weightScaleCount; // 0 = not specified, 1 = per layer, output channels = per channel
    std::uint32_t weightScalesOffset; // float32[weightScaleCount]; byte offset from the start of the layer, like weightsFrozenOffset
};

// The offset table (layerNrs entries of u32) follows this header.
struct ModelHeaderV3 {
    std::uint16_t headerSize;
    std::uint32_t magicNumber;
    std::array<std::uint8_t, 8> version;
    std::uint16_t layerNrs;
    std::uint16_t channelsIn;
    std::uint32_t dimensionInputX;
    std::uint32_t dimensionInputY;
    std::uint16_t channelsOut;
    std::uint32_t dimensionOutputX;
    std::uint32_t dimensionOutputY;
    float inputScale; // 0.0 = not specified
    std::int16_t inputZeroPoint; // -128..127; 0 when inputScale is 0
    std::uint16_t flags; // kModelFlag*; 0 for a complete image
};

// Bits of ModelHeaderV3::flags. Every other bit must be 0.
//
// kModelFlagPartitionImage: a *partition image*, the image of one node of a cluster. It
// holds the parameters of the layers [firstLayer, lastLayer) of its PartitionDescriptorV3
// only, which follows the offset table; every other layer keeps its header and its
// predecessor table, so that shapes, cuts and the graph are known on every node.
// doc/file_format.md, section 3.3.
inline constexpr std::uint16_t kModelFlagPartitionImage = 0x0001U;
inline constexpr std::uint16_t kModelFlagsKnown = kModelFlagPartitionImage;

// Behind the offset table of a partition image (headerSize includes it).
struct PartitionDescriptorV3 {
    std::uint16_t descriptorBytes; // sizeof(PartitionDescriptorV3): 32
    std::uint16_t firstLayer; // the image holds the parameter blocks of the layers [firstLayer, lastLayer)
    std::uint16_t lastLayer; // exclusive; firstLayer < lastLayer <= layerNrs
    std::uint16_t reserved; // 0
    // The complete images the partition image was cut from. completeModelCrc is
    // model_fingerprint() of the complete model image: the identity of the model that the
    // nodes of a cluster compare.
    std::uint32_t completeModelBytes;
    std::uint32_t completeModelCrc;
    std::uint32_t completeTrainableBytes;
    std::uint32_t completeTrainableCrc;
    // The trainable image of the partition is the byte range [trainableOffset,
    // trainableOffset + trainableBytes) of the complete trainable image (its *window*,
    // trainable_window()). The trainable offsets in the layer headers stay offsets in the
    // complete trainable image.
    std::uint32_t trainableOffset;
    std::uint32_t trainableBytes;
};

struct LayerPrefixV3 {
    std::uint8_t id;
    std::uint16_t layerNr;
    std::uint8_t predecessorNr;
};

struct LinearHeaderV3 {
    std::uint8_t id;
    std::uint16_t layerNr;
    std::uint8_t predecessorNr;
    std::uint32_t dimensionInputX;
    std::uint32_t dimensionOutputX;
    std::uint8_t dataEncoding;
    std::uint8_t biasEncoding; // DataEncodingId of the bias blocks
    std::uint8_t activation; // ActivationKind applied to the output
    std::uint32_t weightsAmountFrozen;
    std::uint32_t weightsAmountTrainable;
    std::uint16_t biasAmountFrozen;
    std::uint32_t biasAmountTrainable;
    ParamOffsets offsets;
    TensorQuant quant;
};

struct Conv2dHeaderV3 {
    std::uint8_t id;
    std::uint16_t layerNr;
    std::uint8_t predecessorNr;
    std::uint32_t dimensionInputX;
    std::uint32_t dimensionInputY;
    std::uint32_t dimensionOutputX;
    std::uint32_t dimensionOutputY;
    std::uint16_t channelsIn;
    std::uint16_t channelsOut;
    std::array<std::uint8_t, 2> kernelSize;
    std::array<std::uint8_t, 2> padding;
    std::array<std::uint8_t, 2> stride;
    std::array<std::uint8_t, 2> dilation;
    std::uint16_t groups;
    std::uint8_t dataEncoding;
    std::uint8_t biasEncoding; // DataEncodingId of the bias blocks
    std::uint8_t activation; // ActivationKind applied to the output
    std::uint32_t weightsAmountFrozen;
    std::uint32_t weightsAmountTrainable;
    std::uint16_t biasAmountFrozen;
    std::uint32_t biasAmountTrainable;
    ParamOffsets offsets;
    TensorQuant quant;
};

struct MaxPool2dHeaderV3 {
    std::uint8_t id;
    std::uint16_t layerNr;
    std::uint8_t predecessorNr;
    std::uint32_t dimensionInputX;
    std::uint32_t dimensionInputY;
    std::uint32_t dimensionOutputX;
    std::uint32_t dimensionOutputY;
    std::uint16_t channelsIn;
    std::uint16_t channelsOut;
    std::uint8_t kernelSize;
    std::uint8_t padding;
    std::uint8_t stride;
    std::uint8_t dilation;
    TensorQuant quant;
};

// Flatten, ReLU, Softmax, ReLU6, Sigmoid, Tanh, HardSigmoid, HardSwish.
struct UnaryHeaderV3 {
    std::uint8_t id;
    std::uint16_t layerNr;
    std::uint8_t predecessorNr;
    std::uint32_t dimensionInputX;
    std::uint32_t dimensionOutputX;
    TensorQuant quant;
};

struct BatchNorm1dHeaderV3 {
    std::uint8_t id;
    std::uint16_t layerNr;
    std::uint8_t predecessorNr;
    std::uint32_t dimensionInputX;
    std::uint32_t dimensionOutputX;
    std::uint8_t dataEncoding;
    std::uint32_t weightsAmountFrozen;
    std::uint32_t weightsAmountTrainable;
    std::uint16_t biasAmountFrozen;
    std::uint32_t biasAmountTrainable;
    ParamOffsets offsets;
    TensorQuant quant;
};

struct BatchNorm2dHeaderV3 {
    std::uint8_t id;
    std::uint16_t layerNr;
    std::uint8_t predecessorNr;
    std::uint32_t dimensionInputX;
    std::uint32_t dimensionOutputX;
    std::uint16_t channelsIn;
    std::uint16_t channelsOut;
    std::uint8_t dataEncoding;
    std::uint32_t weightsAmountFrozen;
    std::uint32_t weightsAmountTrainable;
    std::uint16_t biasAmountFrozen;
    std::uint32_t biasAmountTrainable;
    ParamOffsets offsets;
    TensorQuant quant;
};

struct AdaptiveAvgPool1dHeaderV3 {
    std::uint8_t id;
    std::uint16_t layerNr;
    std::uint8_t predecessorNr;
    std::uint32_t dimensionInputX;
    std::uint32_t dimensionOutputX;
    std::uint16_t channelsIn;
    std::uint16_t channelsOut;
    TensorQuant quant;
};

struct AdaptiveAvgPool2dHeaderV3 {
    std::uint8_t id;
    std::uint16_t layerNr;
    std::uint8_t predecessorNr;
    std::uint32_t dimensionInputX;
    std::uint32_t dimensionInputY;
    std::uint32_t dimensionOutputX;
    std::uint32_t dimensionOutputY;
    std::uint16_t channelsIn;
    std::uint16_t channelsOut;
    TensorQuant quant;
};

struct DropoutHeaderV3 {
    std::uint8_t id;
    std::uint16_t layerNr;
    std::uint8_t predecessorNr;
    std::uint32_t dimensionInputX;
    std::uint32_t dimensionOutputX;
    float dropoutRate;
    TensorQuant quant;
};

// Add and Mul. predecessorNr is 2: the table names the first and the second input.
struct BinaryHeaderV3 {
    std::uint8_t id;
    std::uint16_t layerNr;
    std::uint8_t predecessorNr;
    std::uint32_t dimensionInputX; // elements of the first input and of the output
    std::uint32_t dimensionInput2X; // elements of the second input (Add: equal to dimensionInputX; Mul: that or channels)
    std::uint16_t channels; // channels of the first input and of the output; divides dimensionInputX
    std::uint8_t activation; // ActivationKind applied to the output
    std::uint8_t reserved; // 0
    TensorQuant quant;
};

// LSTM and GRU. With G = recurrent_gate_count(id), I = inputSize and H = hiddenSize the
// weight blocks hold W_ih (G*H rows of I values) followed by W_hh (G*H rows of H values),
// G*H*(I+H) values in total, and the bias blocks hold b_ih (G*H) followed by b_hh (G*H).
// Rows are in PyTorch's gate order: i, f, g, o for LSTM and r, z, n for GRU.
struct RecurrentHeaderV3 {
    std::uint8_t id;
    std::uint16_t layerNr;
    std::uint8_t predecessorNr;
    std::uint16_t inputSize; // I, features per time step
    std::uint16_t hiddenSize; // H
    std::uint32_t timeSteps; // T
    std::uint8_t flags; // bit 0: the output is the whole sequence; other bits 0
    std::uint8_t dataEncoding;
    std::uint8_t biasEncoding; // DataEncodingId of the bias blocks
    std::uint8_t reserved; // 0
    std::uint32_t weightsAmountFrozen;
    std::uint32_t weightsAmountTrainable;
    std::uint32_t biasAmountFrozen;
    std::uint32_t biasAmountTrainable;
    ParamOffsets offsets;
    TensorQuant quant;
};
#pragma pack(pop)

inline constexpr std::uint8_t kRecurrentFlagReturnSequences = 0x01U;

// The byte sizes are part of the format (doc/file_format.md lists them).
static_assert(sizeof(ModelHeaderPrefix) == 36 && sizeof(ParamOffsets) == 28 && sizeof(LayerPrefix) == 3);
static_assert(sizeof(LinearHeader) == 54 && sizeof(Conv2dHeader) == 75 && sizeof(MaxPool2dHeader) == 27 && sizeof(UnaryHeader) == 11);
static_assert(sizeof(BatchNorm1dHeader) == 54 && sizeof(BatchNorm2dHeader) == 58 && sizeof(AdaptiveAvgPool1dHeader) == 15);
static_assert(sizeof(AdaptiveAvgPool2dHeader) == 23 && sizeof(DropoutHeader) == 15);
static_assert(sizeof(TensorQuant) == 12 && sizeof(ModelHeaderV3) == 44 && sizeof(LayerPrefixV3) == 4);
static_assert(sizeof(LinearHeaderV3) == 69 && sizeof(Conv2dHeaderV3) == 91 && sizeof(MaxPool2dHeaderV3) == 40 && sizeof(UnaryHeaderV3) == 24);
static_assert(sizeof(BatchNorm1dHeaderV3) == 67 && sizeof(BatchNorm2dHeaderV3) == 71 && sizeof(AdaptiveAvgPool1dHeaderV3) == 28);
static_assert(sizeof(AdaptiveAvgPool2dHeaderV3) == 36 && sizeof(DropoutHeaderV3) == 28);
static_assert(sizeof(BinaryHeaderV3) == 28 && sizeof(RecurrentHeaderV3) == 72);
static_assert(sizeof(PartitionDescriptorV3) == 32);

// One layer as the reader understood it, the same for both layouts. Fields that a layout
// or a layer type does not have keep the defaults given here.
struct LayerInfo {
    LayerId id { LayerId::Linear };
    std::uint16_t layer_nr { 0 }; // position in the offset table
    // Entries of the predecessor table in the file; 0 when the table is omitted.
    std::uint8_t predecessor_count { 0 };
    // Where the inputs come from, resolved by the reader: the number of the layer whose
    // output is the input, or kPredecessorModelInput. predecessors[1] is kPredecessorNone
    // unless the layer is binary. An omitted table is resolved to the previous layer, so
    // a plain chain reads { kPredecessorModelInput, kPredecessorNone } for layer 0 and
    // { i - 1, kPredecessorNone } for layer i, whether its tables are written or not.
    std::array<std::uint16_t, 2> predecessors { kPredecessorModelInput, kPredecessorNone };
    std::size_t file_offset { 0 };
    std::size_t next_file_offset { 0 };
    std::size_t header_bytes { 0 }; // the layout's header struct, including the trailer in layout 3
    TensorShape input {}; // the first (or only) input
    TensorShape output {};
    std::uint32_t second_input_elements { 0 }; // binary layers: elements of the second input
    DataEncodingId data_encoding { DataEncodingId::Float32 }; // weight blocks
    DataEncodingId bias_encoding { DataEncodingId::Float32 }; // bias blocks; equals data_encoding in layout 2
    std::uint32_t weights_frozen { 0 };
    std::uint32_t weights_trainable { 0 };
    std::uint32_t bias_frozen { 0 };
    std::uint32_t bias_trainable { 0 };
    ParamOffsets offsets {};
    std::array<std::uint32_t, 6> kernel { 1, 1, 0, 0, 1, 1 }; // kH, kW, padH, padW, strideH, strideW.
    std::array<std::uint32_t, 2> dilation { 1, 1 };
    std::uint32_t groups { 1 };
    float dropout_rate { 0.0F };
    // Fused activation of Linear, Conv2d, Add and Mul: applied to the layer's float result
    // before it is stored. None in layout 2 and for every other layer.
    ActivationKind activation { ActivationKind::None };
    // Quantisation trailer (layout 3). 0.0 and 0 mean "not specified": the tensor then
    // uses the scales of QuantizationConfig.
    float output_scale { 0.0F };
    std::int16_t output_zero_point { 0 };
    std::uint16_t weight_scale_count { 0 }; // 0, 1 (per layer) or one per output channel
    std::uint32_t weight_scales_offset { 0 }; // from file_offset; see ModelView::weight_scale
    // Recurrent layers (LSTM, GRU): input is { time_steps, 1, input_size }, output is
    // { time_steps, 1, hidden_size } with return_sequences and { 1, 1, hidden_size } without.
    std::uint32_t input_size { 0 };
    std::uint32_t hidden_size { 0 };
    std::uint32_t time_steps { 0 };
    bool return_sequences { false };

    [[nodiscard]] auto input_elements(std::size_t& out) const noexcept -> Status { return input.elements(out); }
    [[nodiscard]] auto output_elements(std::size_t& out) const noexcept -> Status { return output.elements(out); }
    [[nodiscard]] auto input_count() const noexcept -> std::size_t { return layer_input_count(id); }
    [[nodiscard]] auto has_trainable_params() const noexcept -> bool { return (weights_trainable + bias_trainable) > 0U; }
    [[nodiscard]] auto has_params() const noexcept -> bool
    {
        return has_trainable_params() || weights_frozen != 0U || bias_frozen != 0U;
    }
    [[nodiscard]] auto batch_norm_channels() const noexcept -> std::size_t
    {
        return id == LayerId::BatchNorm1d ? output.width : output.channels;
    }
    // Values of the weight block and of the bias block that training updates, i.e. the
    // elements of their gradients: the trainable values; for BatchNorm the first half of a
    // block (gamma, beta), the second half being running statistics. 0 for a frozen block.
    [[nodiscard]] auto trained_weight_elements() const noexcept -> std::size_t
    {
        if (id == LayerId::BatchNorm1d || id == LayerId::BatchNorm2d) {
            return weights_trainable != 0U ? batch_norm_channels() : 0U;
        }
        return weights_trainable;
    }
    [[nodiscard]] auto trained_bias_elements() const noexcept -> std::size_t
    {
        if (id == LayerId::BatchNorm1d || id == LayerId::BatchNorm2d) {
            return bias_trainable != 0U ? batch_norm_channels() : 0U;
        }
        return bias_trainable;
    }
    [[nodiscard]] auto training_parameter_elements() const noexcept -> std::size_t
    {
        return trained_weight_elements() + trained_bias_elements();
    }
};

// Which parameters a model image holds (doc/file_format.md, section 3.3). A complete image
// holds those of every layer; a partition image those of the layers [first_layer,
// last_layer). Every LayerInfo is complete in both: header fields, parameter amounts and
// encodings, predecessors.
struct PartitionImageInfo {
    bool partial { false }; // a partition image
    std::uint16_t first_layer { 0 };
    std::uint16_t last_layer { 0 }; // exclusive; the layer count for a complete image
    // Where byte 0 of the trainable image lies in the complete trainable image: the trainable
    // offsets in LayerInfo::offsets are offsets in the complete image, and offset -
    // trainable_offset addresses the trainable image (and the storage) of this image.
    // 0 for a complete image.
    std::size_t trainable_offset { 0 };
    // Sizes of the complete images (for a complete image: model_bytes and trainable_bytes).
    std::size_t complete_model_bytes { 0 };
    std::size_t complete_trainable_bytes { 0 };
    // CRC-32 of the complete images as the partition descriptor records them; 0 for a
    // complete image, whose checksums the reader does not compute (model_fingerprint()).
    std::uint32_t complete_model_crc { 0 };
    std::uint32_t complete_trainable_crc { 0 };
};

struct ModelInfo {
    ModelHeaderPrefix header {}; // the part of the model header that both layouts share
    std::uint8_t format_layout { kFormatLayout2 }; // kFormatLayout2 or kFormatLayout3
    TensorShape input {};
    TensorShape output {};
    // int8 quantisation of the model input (layout 3); 0.0 = not specified.
    float input_scale { 0.0F };
    std::int16_t input_zero_point { 0 };
    std::vector<LayerInfo> layers;
    std::size_t model_bytes { 0 };
    std::size_t trainable_bytes { 0 }; // of the trainable image given with the model image
    PartitionImageInfo partition_image {};

    // True when the image holds the parameter blocks of layer `index`: frozen blocks and
    // weight scales in the model image, trainable blocks in the trainable image. Always true
    // for a complete image.
    [[nodiscard]] auto holds_parameters(std::size_t index) const noexcept -> bool
    {
        return !partition_image.partial || (index >= partition_image.first_layer && index < partition_image.last_layer);
    }
};

// The window of the layers [first_layer, last_layer) in the complete trainable image: the
// bytes [offset, offset + bytes) that the partition image of these layers holds as its
// trainable image (doc/file_format.md, section 3.3). With begin(0) = 0, begin(layer count) =
// the size of the complete image, and begin(l) otherwise the smallest offset of a trainable
// block of a layer from l on (the size of the complete image when there is none), the window
// is [begin(first_layer), begin(last_layer)). The windows of a partition table therefore lie
// one behind the other and together form the complete trainable image. Works on the layer
// headers alone, so every node computes the windows of all nodes. InvalidArgument for a
// range outside the model; InvalidModel when begin(last_layer) < begin(first_layer), i.e. the
// trainable image is not stored in the order of the layers.
[[nodiscard]] auto trainable_window(const ModelInfo& info, std::size_t first_layer, std::size_t last_layer, std::size_t& offset,
    std::size_t& bytes) noexcept -> Status;

class ModelView {
public:
    ModelView() = default;
    ModelView(ConstByteSpan model, ConstByteSpan trainable) noexcept;

    // Parses and checks the model image of either layout. A model that passes is valid as
    // a *format*; whether this runtime can execute it is decided by ModelRuntime::init
    // (see pending_features.hpp for what is parsed but not executed yet). A partition image
    // (layout 3, doc/file_format.md section 3.3) is accepted with its own trainable image,
    // the window of the complete one; ModelInfo::partition_image says which layers it holds.
    [[nodiscard]] auto validate() -> Status;
    [[nodiscard]] auto info() const noexcept -> const ModelInfo& { return info_; }
    // Moves the parsed description out of the view (which keeps an empty one): for a caller
    // that wants the description and not the view, without a second copy of the layer
    // table on the heap.
    [[nodiscard]] auto take_info() noexcept -> ModelInfo { return std::move(info_); }
    [[nodiscard]] auto model_bytes() const noexcept -> ConstByteSpan { return model_; }
    [[nodiscard]] auto trainable_bytes() const noexcept -> ConstByteSpan { return trainable_; }

    // Weight scale `index` (< layer.weight_scale_count) of a layer of the validated model.
    // The scales are float32 values in the model image and need not be aligned there.
    // OutOfBounds for a layer whose parameters a partition image does not hold.
    [[nodiscard]] auto weight_scale(const LayerInfo& layer, std::size_t index, float& out) const noexcept -> Status;

private:
    ConstByteSpan model_ {};
    ConstByteSpan trainable_ {};
    ModelInfo info_ {};
};

[[nodiscard]] auto validate_model(ConstByteSpan model, ConstByteSpan trainable, ModelInfo* out = nullptr) -> Status;

} // namespace edgeist
