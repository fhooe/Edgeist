#pragma once

// Readers for the two files of a case that are not NMCF images: the data set
// (dataset.bin) and the packed training recipe (recipe.bin). Both are written by
// examples/train_compare/export_case.py; the byte layouts are documented in
// train_compare/dataset.py and train_compare/recipe.py and in the README.
//
// The readers work on the bytes in place (flash on a microcontroller): nothing is copied,
// nothing is allocated, and multi-byte values are read byte by byte, so the files need no
// alignment.

#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "edgeist/runtime/span.hpp"
#include "edgeist/runtime/status.hpp"
#include "edgeist/runtime/training_config.hpp"

namespace edgeist::train_compare {

enum class SampleEncoding : std::uint8_t {
    U8 = 0, // one byte per value; the model input is float32(byte) * scale
    Float32 = 1, // little-endian float32, used as stored
};

enum class Split : std::uint8_t {
    Train = 0,
    Eval = 1,
};

class DatasetView {
public:
    // Checks the header, the file size, the checksum and every label.
    [[nodiscard]] auto parse(ConstByteSpan file) noexcept -> Status;

    [[nodiscard]] auto encoding() const noexcept -> SampleEncoding { return encoding_; }
    [[nodiscard]] auto classes() const noexcept -> std::uint32_t { return classes_; }
    [[nodiscard]] auto dims() const noexcept -> const std::array<std::uint32_t, 3>& { return dims_; }
    [[nodiscard]] auto elements() const noexcept -> std::uint32_t { return elements_; }
    [[nodiscard]] auto count(Split split) const noexcept -> std::uint32_t { return split == Split::Train ? train_count_ : eval_count_; }
    [[nodiscard]] auto scale() const noexcept -> float { return scale_; }
    [[nodiscard]] auto crc() const noexcept -> std::uint32_t { return crc_; }

    // Writes sample `index` of `split` to `input` as float32 model input (elements() values)
    // and its class to `label`. The conversion is the one both sides use:
    // float32(byte) * scale for u8 samples, the stored value for float32 samples.
    [[nodiscard]] auto load(Split split, std::uint32_t index, Span<float> input, std::uint32_t& label) const noexcept -> Status;

    // The stored bytes of sample `index` of `split` (elements() values, in the order of the
    // model input) and its class, for a data set of 8-bit samples: what
    // ModelRuntime::inference_u8 and train_sample_u8 take. Nothing is copied; `sample`
    // points into the file.
    [[nodiscard]] auto pixels(Split split, std::uint32_t index, ConstSpan<std::uint8_t>& sample, std::uint32_t& label) const noexcept -> Status;

private:
    ConstByteSpan records_ {};
    std::array<std::uint32_t, 3> dims_ {};
    std::uint32_t classes_ { 0 };
    std::uint32_t elements_ { 0 };
    std::uint32_t train_count_ { 0 };
    std::uint32_t eval_count_ { 0 };
    std::uint32_t record_bytes_ { 0 };
    std::uint32_t crc_ { 0 };
    float scale_ { 1.0F };
    SampleEncoding encoding_ { SampleEncoding::U8 };
};

// The packed recipe. The enumerations are those of the runtime; the file stores its own
// codes, which RecipeView::parse translates.
class RecipeView {
public:
    [[nodiscard]] auto parse(ConstByteSpan file) noexcept -> Status;

    RuntimeMode mode { RuntimeMode::InferenceOnly };
    LossKind loss { LossKind::SoftmaxCrossEntropy };
    OptimizerKind optimizer { OptimizerKind::Sgd };
    NumericDataType inference_data_type { NumericDataType::Float32 };
    NumericDataType training_data_type { NumericDataType::Float32 };
    bool keep_state_across_calls { false };
    std::uint32_t micro_batch_size { 0 };
    std::uint32_t steps { 0 };
    std::uint32_t bptt_window { 0 };
    float learning_rate { 0.0F };
    float momentum { 0.0F };
    float beta1 { 0.0F };
    float beta2 { 0.0F };
    float epsilon { 0.0F };
    float gradient_clip_norm { 0.0F };
    std::uint32_t train_count { 0 }; // size of the train split the order refers to
    std::uint32_t crc { 0 };

    // Number of training samples in total: steps * micro_batch_size.
    [[nodiscard]] auto order_count() const noexcept -> std::uint32_t { return order_count_; }
    // Index of the train sample that is used as training sample number `position`.
    [[nodiscard]] auto order(std::uint32_t position) const noexcept -> std::uint32_t;

private:
    ConstByteSpan order_ {};
    std::uint32_t order_count_ { 0 };
};

// Names used in the log and in recipe.json.
[[nodiscard]] auto mode_name(RuntimeMode mode) noexcept -> std::string_view;
[[nodiscard]] auto loss_name(LossKind loss) noexcept -> std::string_view;
[[nodiscard]] auto optimizer_name(OptimizerKind optimizer) noexcept -> std::string_view;

} // namespace edgeist::train_compare
