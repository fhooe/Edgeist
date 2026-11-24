#include "edgeist/runtime/layers/kernels.hpp"

#include <algorithm>
#include <cstdint>

#include "edgeist/runtime/checked_math.hpp"
#include "edgeist/runtime/parallel.hpp"
#include "typed_access.hpp"

namespace edgeist::layers::kernels {

namespace {
    using detail::AnyCodec;
    using detail::Fp16Codec;
    using detail::Fp32Codec;
    using detail::Int8Codec;

    // --- Loops: one instance per combination of element types ---------------------------------

    // y[r] = y[r] + x[0] * W[r][0] + ... + x[cols-1] * W[r][cols-1], left to right.
    template <typename WeightCodec, typename VectorCodec>
    auto accumulate_rows(WeightCodec w, const std::byte* weights, VectorCodec x, const std::byte* vector, float* y, std::size_t rows,
        std::size_t cols) noexcept -> void
    {
        const std::size_t wb = w.bytes();
        const std::size_t xb = x.bytes();
        for (std::size_t r = 0; r < rows; ++r) {
            const std::byte* row = weights + r * cols * wb;
            float acc = y[r];
            for (std::size_t c = 0; c < cols; ++c) {
                acc += x.load(vector + c * xb) * w.load(row + c * wb);
            }
            y[r] = acc;
        }
    }

    // out[c] = out[c] + g[0] * W[0][c] + ... + g[rows-1] * W[rows-1][c], top to bottom, for the
    // columns [first, last) of the `cols` columns.
    template <typename WeightCodec>
    auto accumulate_columns(WeightCodec w, const std::byte* weights, const float* g, float* out, std::size_t rows, std::size_t cols,
        std::size_t first, std::size_t last) noexcept -> void
    {
        const std::size_t wb = w.bytes();
        for (std::size_t r = 0; r < rows; ++r) {
            const std::byte* row = weights + r * cols * wb;
            const float go = g[r];
            for (std::size_t c = first; c < last; ++c) {
                out[c] += go * w.load(row + c * wb);
            }
        }
    }

    // gradient[r][c] += g[r] * x[c].
    template <typename VectorCodec>
    auto accumulate_outer(VectorCodec x, const std::byte* vector, const float* g, float* gradient, std::size_t rows, std::size_t cols) noexcept -> void
    {
        const std::size_t xb = x.bytes();
        for (std::size_t r = 0; r < rows; ++r) {
            float* row = gradient + r * cols;
            const float go = g[r];
            for (std::size_t c = 0; c < cols; ++c) {
                row[c] += go * x.load(vector + c * xb);
            }
        }
    }

    // --- The loops on the cores (parallel.hpp) -------------------------------------------------------
    //
    // Rows of matvec and rank1_accumulate, columns of matvec_transposed: each is formed by one
    // thread, in the order of the loops above, and the work of a row or column is its length.

    template <typename WeightCodec, typename VectorCodec>
    auto rows_on_cores(WeightCodec w, const std::byte* weights, VectorCodec x, const std::byte* vector, float* y, std::size_t rows,
        std::size_t cols) noexcept -> void
    {
        parallel_for(rows, cols, [&](std::size_t begin, std::size_t end) noexcept {
            accumulate_rows(w, weights + begin * cols * w.bytes(), x, vector, y + begin, end - begin, cols);
        });
    }

    template <typename WeightCodec>
    auto columns_on_cores(WeightCodec w, const std::byte* weights, const float* g, float* out, std::size_t rows, std::size_t cols) noexcept -> void
    {
        parallel_for(cols, rows, [&](std::size_t begin, std::size_t end) noexcept { accumulate_columns(w, weights, g, out, rows, cols, begin, end); });
    }

    template <typename VectorCodec>
    auto outer_on_cores(VectorCodec x, const std::byte* vector, const float* g, float* gradient, std::size_t rows, std::size_t cols) noexcept -> void
    {
        parallel_for(rows, cols, [&](std::size_t begin, std::size_t end) noexcept {
            accumulate_outer(x, vector, g + begin, gradient + begin * cols, end - begin, cols);
        });
    }

    // --- Argument checks ----------------------------------------------------------------------------

    [[nodiscard]] auto float_view(ConstSpan<float> values) noexcept -> ConstTypedTensorView
    {
        return { ConstByteSpan(reinterpret_cast<const std::byte*>(values.data()), values.size_bytes()), NumericDataType::Float32, values.size(), 1.0F };
    }

    [[nodiscard]] auto check_span(const float* data, std::size_t size, std::size_t needed, const char* too_small, const char* null) noexcept -> Status
    {
        if (size < needed) {
            return make_status(ErrorCode::BufferTooSmall, too_small);
        }
        if (needed != 0U && data == nullptr) {
            return make_status(ErrorCode::NullPointer, null);
        }
        return Status::success();
    }

    // The view as a tensor of `elements` elements, validated.
    [[nodiscard]] auto check_view(ConstTypedTensorView& view, std::size_t elements, const char* message) noexcept -> Status
    {
        std::size_t bytes = 0;
        if (!checked_mul(elements, sizeof(float), bytes)) {
            return make_status(ErrorCode::OutOfBounds, "matrix kernel element count overflow");
        }
        view.elements = elements;
        return validate_typed_tensor(view, message);
    }

    [[nodiscard]] auto check_matrix(ConstTypedTensorView& weights, std::size_t rows, std::size_t cols) noexcept -> Status
    {
        std::size_t count = 0;
        if (!checked_mul(rows, cols, count)) {
            return make_status(ErrorCode::OutOfBounds, "matrix kernel element count overflow");
        }
        return check_view(weights, count, "matrix kernel weight tensor invalid");
    }

    // --- Dispatch on the element types -----------------------------------------------------------------

    // `weights` and `x` are validated. Uniform types and a float32 vector have loops of their own.
    auto run_rows(ConstTypedTensorView weights, ConstTypedTensorView x, float* y, std::size_t rows, std::size_t cols) noexcept -> void
    {
        const std::byte* w = weights.bytes.data();
        const std::byte* v = x.bytes.data();
        if (x.type == NumericDataType::Float32) {
            switch (weights.type) {
            case NumericDataType::Float32:
                rows_on_cores(Fp32Codec(), w, Fp32Codec(), v, y, rows, cols);
                return;
            case NumericDataType::Float16:
                rows_on_cores(Fp16Codec(), w, Fp32Codec(), v, y, rows, cols);
                return;
            case NumericDataType::Int8:
                rows_on_cores(detail::codec_of<Int8Codec>(weights), w, Fp32Codec(), v, y, rows, cols);
                return;
            }
        }
        if (x.type == NumericDataType::Float16 && weights.type == NumericDataType::Float16) {
            rows_on_cores(Fp16Codec(), w, Fp16Codec(), v, y, rows, cols);
            return;
        }
        if (x.type == NumericDataType::Int8 && weights.type == NumericDataType::Int8) {
            rows_on_cores(detail::codec_of<Int8Codec>(weights), w, detail::codec_of<Int8Codec>(x), v, y, rows, cols);
            return;
        }
        rows_on_cores(detail::codec_of<AnyCodec>(weights), w, detail::codec_of<AnyCodec>(x), v, y, rows, cols);
    }

    [[nodiscard]] auto checked_rows(ConstTypedTensorView weights, const ConstTypedTensorView* bias, ConstTypedTensorView x, Span<float> y,
        std::size_t rows, std::size_t cols) noexcept -> Status
    {
        EDGEIST_RETURN_IF_ERROR(check_matrix(weights, rows, cols));
        EDGEIST_RETURN_IF_ERROR(check_view(x, cols, "matrix kernel vector tensor invalid"));
        EDGEIST_RETURN_IF_ERROR(check_span(y.data(), y.size(), rows, "matrix kernel output span too small", "matrix kernel output span is null"));
        if (bias != nullptr) {
            ConstTypedTensorView b = *bias;
            EDGEIST_RETURN_IF_ERROR(check_view(b, rows, "matrix kernel bias tensor invalid"));
            for (std::size_t r = 0; r < rows; ++r) {
                y[r] = detail::load_element(b, r);
            }
        }
        run_rows(weights, x, y.data(), rows, cols);
        return Status::success();
    }
} // namespace

auto matvec(ConstTypedTensorView weights, ConstTypedTensorView bias, ConstSpan<float> x, Span<float> y, std::size_t rows, std::size_t cols) noexcept
    -> Status
{
    EDGEIST_RETURN_IF_ERROR(check_span(x.data(), x.size(), cols, "matrix kernel vector span too small", "matrix kernel vector span is null"));
    return checked_rows(weights, &bias, float_view(x), y, rows, cols);
}

auto matvec(ConstTypedTensorView weights, ConstTypedTensorView bias, ConstTypedTensorView x, Span<float> y, std::size_t rows, std::size_t cols) noexcept
    -> Status
{
    return checked_rows(weights, &bias, x, y, rows, cols);
}

auto matvec_accumulate(ConstTypedTensorView weights, ConstSpan<float> x, Span<float> y, std::size_t rows, std::size_t cols) noexcept -> Status
{
    EDGEIST_RETURN_IF_ERROR(check_span(x.data(), x.size(), cols, "matrix kernel vector span too small", "matrix kernel vector span is null"));
    return checked_rows(weights, nullptr, float_view(x), y, rows, cols);
}

auto matvec_accumulate(ConstTypedTensorView weights, ConstTypedTensorView x, Span<float> y, std::size_t rows, std::size_t cols) noexcept -> Status
{
    return checked_rows(weights, nullptr, x, y, rows, cols);
}

auto matvec_transposed(ConstTypedTensorView weights, ConstSpan<float> g, Span<float> out, std::size_t rows, std::size_t cols, bool accumulate) noexcept
    -> Status
{
    EDGEIST_RETURN_IF_ERROR(check_matrix(weights, rows, cols));
    EDGEIST_RETURN_IF_ERROR(check_span(g.data(), g.size(), rows, "matrix kernel gradient span too small", "matrix kernel gradient span is null"));
    EDGEIST_RETURN_IF_ERROR(check_span(out.data(), out.size(), cols, "matrix kernel output span too small", "matrix kernel output span is null"));
    if (!accumulate) {
        std::fill(out.begin(), out.begin() + cols, 0.0F);
    }
    const std::byte* w = weights.bytes.data();
    switch (weights.type) {
    case NumericDataType::Float32:
        columns_on_cores(Fp32Codec(), w, g.data(), out.data(), rows, cols);
        break;
    case NumericDataType::Float16:
        columns_on_cores(Fp16Codec(), w, g.data(), out.data(), rows, cols);
        break;
    case NumericDataType::Int8:
        columns_on_cores(detail::codec_of<Int8Codec>(weights), w, g.data(), out.data(), rows, cols);
        break;
    }
    return Status::success();
}

auto rank1_accumulate(ConstSpan<float> g, ConstSpan<float> x, Span<float> gradient, std::size_t rows, std::size_t cols) noexcept -> Status
{
    EDGEIST_RETURN_IF_ERROR(check_span(x.data(), x.size(), cols, "matrix kernel vector span too small", "matrix kernel vector span is null"));
    return rank1_accumulate(g, float_view(x), gradient, rows, cols);
}

auto rank1_accumulate(ConstSpan<float> g, ConstTypedTensorView x, Span<float> gradient, std::size_t rows, std::size_t cols) noexcept -> Status
{
    std::size_t count = 0;
    if (!checked_mul(rows, cols, count)) {
        return make_status(ErrorCode::OutOfBounds, "matrix kernel element count overflow");
    }
    EDGEIST_RETURN_IF_ERROR(check_view(x, cols, "matrix kernel vector tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(check_span(g.data(), g.size(), rows, "matrix kernel gradient span too small", "matrix kernel gradient span is null"));
    EDGEIST_RETURN_IF_ERROR(check_span(gradient.data(), gradient.size(), count, "matrix kernel output span too small", "matrix kernel output span is null"));
    const std::byte* v = x.bytes.data();
    switch (x.type) {
    case NumericDataType::Float32:
        outer_on_cores(Fp32Codec(), v, g.data(), gradient.data(), rows, cols);
        break;
    case NumericDataType::Float16:
        outer_on_cores(Fp16Codec(), v, g.data(), gradient.data(), rows, cols);
        break;
    case NumericDataType::Int8:
        outer_on_cores(detail::codec_of<Int8Codec>(x), v, g.data(), gradient.data(), rows, cols);
        break;
    }
    return Status::success();
}

} // namespace edgeist::layers::kernels
