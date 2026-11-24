#include "train_compare/case_files.hpp"

#include <cmath>
#include <cstring>

#include "edgeist/runtime/checkpoint.hpp"

namespace edgeist::train_compare {

namespace {
    constexpr std::size_t kDatasetHeaderBytes = 48;
    constexpr std::size_t kRecipeHeaderBytes = 64;
    constexpr std::uint16_t kFormatVersion = 1;

    [[nodiscard]] auto u8_at(ConstByteSpan bytes, std::size_t offset) noexcept -> std::uint32_t
    {
        return static_cast<std::uint32_t>(bytes[offset]);
    }

    [[nodiscard]] auto u16_at(ConstByteSpan bytes, std::size_t offset) noexcept -> std::uint32_t
    {
        return u8_at(bytes, offset) | (u8_at(bytes, offset + 1U) << 8U);
    }

    [[nodiscard]] auto u32_at(ConstByteSpan bytes, std::size_t offset) noexcept -> std::uint32_t
    {
        return u16_at(bytes, offset) | (u16_at(bytes, offset + 2U) << 16U);
    }

    [[nodiscard]] auto f32_at(ConstByteSpan bytes, std::size_t offset) noexcept -> float
    {
        const std::uint32_t bits = u32_at(bytes, offset);
        float value = 0.0F;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }

    [[nodiscard]] auto has_magic(ConstByteSpan bytes, std::string_view magic) noexcept -> bool
    {
        for (std::size_t i = 0; i < magic.size(); ++i) {
            if (static_cast<char>(bytes[i]) != magic[i]) {
                return false;
            }
        }
        return true;
    }

    // CRC of a file whose last four header bytes hold the checksum of everything else.
    [[nodiscard]] auto file_crc(ConstByteSpan file, std::size_t header_bytes) noexcept -> std::uint32_t
    {
        return crc32(file.subspan(header_bytes, file.size()), crc32(file.subspan(0U, header_bytes - 4U)));
    }

    [[nodiscard]] auto parse_data_type(std::uint32_t code, NumericDataType& out) noexcept -> bool
    {
        switch (code) {
        case 0U:
            out = NumericDataType::Int8;
            return true;
        case 1U:
            out = NumericDataType::Float16;
            return true;
        case 2U:
            out = NumericDataType::Float32;
            return true;
        default:
            return false;
        }
    }
} // namespace

auto DatasetView::parse(ConstByteSpan file) noexcept -> Status
{
    if (file.data() == nullptr || file.size() < kDatasetHeaderBytes) {
        return make_status(ErrorCode::InvalidArgument, "data set: the file is shorter than its header");
    }
    if (!has_magic(file, "TCDS") || u16_at(file, 4U) != kFormatVersion || u16_at(file, 6U) != kDatasetHeaderBytes || u8_at(file, 9U) != 0U) {
        return make_status(ErrorCode::InvalidArgument, "data set: not a data set file of version 1");
    }
    const auto encoding = u8_at(file, 8U);
    if (encoding > static_cast<std::uint32_t>(SampleEncoding::Float32)) {
        return make_status(ErrorCode::InvalidArgument, "data set: unknown sample encoding");
    }
    encoding_ = static_cast<SampleEncoding>(encoding);
    classes_ = u16_at(file, 10U);
    dims_ = { u32_at(file, 12U), u32_at(file, 16U), u32_at(file, 20U) };
    elements_ = u32_at(file, 24U);
    train_count_ = u32_at(file, 28U);
    eval_count_ = u32_at(file, 32U);
    scale_ = f32_at(file, 36U);
    record_bytes_ = u32_at(file, 40U);
    crc_ = u32_at(file, 44U);

    const std::uint64_t element_bytes = encoding_ == SampleEncoding::U8 ? 1U : 4U;
    const std::uint64_t product = static_cast<std::uint64_t>(dims_[0]) * dims_[1];
    if (elements_ == 0U || product > 0xFFFFFFFFU || product * dims_[2] != elements_ || elements_ * element_bytes + 1U != record_bytes_) {
        return make_status(ErrorCode::InvalidArgument, "data set: sample dimensions and record size do not agree");
    }
    if (classes_ < 2U || classes_ > 255U) {
        return make_status(ErrorCode::InvalidArgument, "data set: the number of classes must be between 2 and 255");
    }
    const std::uint64_t records = static_cast<std::uint64_t>(train_count_) + eval_count_;
    if (records * record_bytes_ != file.size() - kDatasetHeaderBytes) {
        return make_status(ErrorCode::InvalidArgument, "data set: the file size does not match the number of records");
    }
    if (!(std::isfinite(scale_) && scale_ > 0.0F)) {
        return make_status(ErrorCode::InvalidArgument, "data set: the scale must be a positive finite number");
    }
    if (file_crc(file, kDatasetHeaderBytes) != crc_) {
        return make_status(ErrorCode::ChecksumMismatch, "data set: the checksum is wrong");
    }
    records_ = file.subspan(kDatasetHeaderBytes, file.size());
    for (std::uint64_t record = 0; record < records; ++record) {
        if (u8_at(records_, static_cast<std::size_t>(record * record_bytes_ + record_bytes_ - 1U)) >= classes_) {
            return make_status(ErrorCode::InvalidArgument, "data set: a label is outside of the classes");
        }
    }
    return Status::success();
}

auto DatasetView::load(Split split, std::uint32_t index, Span<float> input, std::uint32_t& label) const noexcept -> Status
{
    if (index >= count(split)) {
        return make_status(ErrorCode::OutOfBounds, "data set: sample index outside of the split");
    }
    if (input.data() == nullptr || input.size() < elements_) {
        return make_status(ErrorCode::BufferTooSmall, "data set: input buffer too small for a sample");
    }
    const std::size_t record = static_cast<std::size_t>(index) + (split == Split::Eval ? train_count_ : 0U);
    const auto bytes = records_.subspan(record * record_bytes_, record_bytes_);
    if (encoding_ == SampleEncoding::U8) {
        for (std::size_t i = 0; i < elements_; ++i) {
            input[i] = static_cast<float>(u8_at(bytes, i)) * scale_;
        }
    } else {
        for (std::size_t i = 0; i < elements_; ++i) {
            input[i] = f32_at(bytes, 4U * i);
        }
    }
    label = u8_at(bytes, record_bytes_ - 1U);
    return Status::success();
}

auto DatasetView::pixels(Split split, std::uint32_t index, ConstSpan<std::uint8_t>& sample, std::uint32_t& label) const noexcept -> Status
{
    if (encoding_ != SampleEncoding::U8) {
        return make_status(ErrorCode::InvalidArgument, "data set: the samples are not 8-bit values");
    }
    if (index >= count(split)) {
        return make_status(ErrorCode::OutOfBounds, "data set: sample index outside of the split");
    }
    const std::size_t record = static_cast<std::size_t>(index) + (split == Split::Eval ? train_count_ : 0U);
    const auto bytes = records_.subspan(record * record_bytes_, record_bytes_);
    sample = ConstSpan<std::uint8_t>(reinterpret_cast<const std::uint8_t*>(bytes.data()), elements_);
    label = u8_at(bytes, record_bytes_ - 1U);
    return Status::success();
}

auto RecipeView::parse(ConstByteSpan file) noexcept -> Status
{
    if (file.data() == nullptr || file.size() < kRecipeHeaderBytes) {
        return make_status(ErrorCode::InvalidArgument, "recipe: the file is shorter than its header");
    }
    if (!has_magic(file, "TCRC") || u16_at(file, 4U) != kFormatVersion || u16_at(file, 6U) != kRecipeHeaderBytes || u16_at(file, 14U) != 0U) {
        return make_status(ErrorCode::InvalidArgument, "recipe: not a recipe file of version 1");
    }
    switch (u8_at(file, 8U)) {
    case 1U:
        mode = RuntimeMode::FullTraining;
        break;
    case 2U:
        mode = RuntimeMode::LastLayerTraining;
        break;
    default:
        return make_status(ErrorCode::InvalidArgument, "recipe: unknown mode");
    }
    switch (u8_at(file, 9U)) {
    case 1U:
        loss = LossKind::SoftmaxCrossEntropy;
        break;
    case 2U:
        loss = LossKind::MeanSquaredError;
        break;
    case 3U:
        loss = LossKind::SigmoidBinaryCrossEntropy;
        break;
    default:
        return make_status(ErrorCode::InvalidArgument, "recipe: unknown loss");
    }
    switch (u8_at(file, 10U)) {
    case 0U:
        optimizer = OptimizerKind::Sgd;
        break;
    case 1U:
        optimizer = OptimizerKind::Momentum;
        break;
    case 2U:
        optimizer = OptimizerKind::Adam;
        break;
    default:
        return make_status(ErrorCode::InvalidArgument, "recipe: unknown optimizer");
    }
    if (!parse_data_type(u8_at(file, 11U), inference_data_type) || !parse_data_type(u8_at(file, 12U), training_data_type)) {
        return make_status(ErrorCode::InvalidArgument, "recipe: unknown data type");
    }
    if (u8_at(file, 13U) > 1U) {
        return make_status(ErrorCode::InvalidArgument, "recipe: unknown recurrent state mode");
    }
    keep_state_across_calls = u8_at(file, 13U) == 1U;
    micro_batch_size = u32_at(file, 16U);
    steps = u32_at(file, 20U);
    bptt_window = u32_at(file, 24U);
    learning_rate = f32_at(file, 28U);
    momentum = f32_at(file, 32U);
    beta1 = f32_at(file, 36U);
    beta2 = f32_at(file, 40U);
    epsilon = f32_at(file, 44U);
    gradient_clip_norm = f32_at(file, 48U);
    order_count_ = u32_at(file, 52U);
    train_count = u32_at(file, 56U);
    crc = u32_at(file, 60U);

    if (micro_batch_size == 0U || steps == 0U || static_cast<std::uint64_t>(micro_batch_size) * steps != order_count_) {
        return make_status(ErrorCode::InvalidArgument, "recipe: steps and micro_batch_size must be positive and match the sample order");
    }
    if (static_cast<std::uint64_t>(order_count_) * 4U != file.size() - kRecipeHeaderBytes) {
        return make_status(ErrorCode::InvalidArgument, "recipe: the file size does not match the sample order");
    }
    for (const float value : { learning_rate, momentum, beta1, beta2, epsilon, gradient_clip_norm }) {
        if (!std::isfinite(value) || value < 0.0F) {
            return make_status(ErrorCode::InvalidArgument, "recipe: a number is negative or not finite");
        }
    }
    if (learning_rate <= 0.0F) {
        return make_status(ErrorCode::InvalidArgument, "recipe: the learning rate must be positive");
    }
    if (file_crc(file, kRecipeHeaderBytes) != crc) {
        return make_status(ErrorCode::ChecksumMismatch, "recipe: the checksum is wrong");
    }
    order_ = file.subspan(kRecipeHeaderBytes, file.size());
    for (std::uint32_t position = 0; position < order_count_; ++position) {
        if (order(position) >= train_count) {
            return make_status(ErrorCode::InvalidArgument, "recipe: the sample order names a training sample that does not exist");
        }
    }
    return Status::success();
}

auto RecipeView::order(std::uint32_t position) const noexcept -> std::uint32_t
{
    return u32_at(order_, static_cast<std::size_t>(position) * 4U);
}

auto mode_name(RuntimeMode mode) noexcept -> std::string_view
{
    switch (mode) {
    case RuntimeMode::InferenceOnly:
        return "inference_only";
    case RuntimeMode::FullTraining:
        return "full";
    case RuntimeMode::LastLayerTraining:
        return "last_layer";
    case RuntimeMode::FrozenLayerTraining:
        return "frozen_prefix";
    }
    return "unknown";
}

auto loss_name(LossKind loss) noexcept -> std::string_view
{
    switch (loss) {
    case LossKind::CrossEntropy:
        return "cross_entropy";
    case LossKind::SoftmaxCrossEntropy:
        return "softmax_cross_entropy";
    case LossKind::MeanSquaredError:
        return "mse";
    case LossKind::SigmoidBinaryCrossEntropy:
        return "sigmoid_bce";
    }
    return "unknown";
}

auto optimizer_name(OptimizerKind optimizer) noexcept -> std::string_view
{
    switch (optimizer) {
    case OptimizerKind::Sgd:
        return "sgd";
    case OptimizerKind::Momentum:
        return "momentum";
    case OptimizerKind::Adam:
        return "adam";
    }
    return "unknown";
}

} // namespace edgeist::train_compare
