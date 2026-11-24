#pragma once

// Matrix-vector kernels for layers with a dense weight matrix: Linear today, the gates of the
// recurrent layers next. They exist so that such layers share one set of inner loops with a
// fixed, documented order of operations.
//
// Operands
//
//   W          `rows` x `cols` weights, row major (element W[r][c] is number r * cols + c),
//              in a typed tensor: fp32, fp16 or int8. An int8 element counts as
//              q * weights.scale, like read_typed_value() returns it.
//   b          `rows` bias values in a typed tensor of any type.
//   x          the vector W is multiplied with: `cols` values, either a float32 span or a
//              typed tensor (the input of a layer in its execution type).
//   y, g, out  float32 spans.
//
// The element counts are `rows` and `cols`; the `elements` fields of the views are not looked
// at, and the byte spans and float spans only have to be large enough (more is fine).
// rows == 0 or cols == 0 is not an error: with cols == 0 a sum is its start value.
//
// Order of operations. All arithmetic is float32, one operation at a time, in the order
// written below (the runtime is compiled without floating-point contraction when
// EDGEIST_DETERMINISTIC_MATH is on, so results are reproducible bit for bit):
//
//   matvec              y[r] = (...((b[r] + x[0] * W[r][0]) + x[1] * W[r][1]) + ...) + x[cols-1] * W[r][cols-1]
//   matvec_accumulate   the same sum, starting from the value y[r] holds instead of b[r]
//   matvec_transposed   out[c] = (...((s + g[0] * W[0][c]) + g[1] * W[1][c]) + ...) + g[rows-1] * W[rows-1][c]
//                       with s = +0 (accumulate == false) or s = the value out[c] holds
//   rank1_accumulate    G[r * cols + c] = G[r * cols + c] + g[r] * x[c]
//
// Rows are independent of each other in matvec, columns in matvec_transposed; only the order
// within one sum matters, and it is ascending in the index that is summed over. That is what
// lets a board with a second core share the work (parallel.hpp): the rows of matvec and
// rank1_accumulate and the columns of matvec_transposed are handed to the cores in chunks, and
// each is formed by one core in the order above, so the results are the same bits.
//
// Typical uses: y = W x + b is matvec; W_ih x + b_ih + W_hh h + b_hh is matvec followed by
// matvec_accumulate for the second product (and an addition of the second bias by the
// caller); the gradient with respect to the vector is matvec_transposed (W^T g); the
// gradient with respect to the weights is rank1_accumulate (G += g x^T), which adds to what
// G holds, so a caller that does not accumulate over samples or time steps zeroes G first.
//
// Aliasing. The output span (y, out, G) must not overlap any input of the same call: the
// kernels read inputs after they have written parts of the output. Inputs may overlap each
// other.
//
// Errors. BufferTooSmall when a span is shorter than rows or cols require; NullPointer for a
// null span that would have to hold elements; OutOfBounds when rows * cols overflows; the
// status of validate_typed_tensor() for an invalid view (unknown type, bytes missing, int8
// scale not finite and positive). Nothing is written when an error is returned.
//
// No kernel allocates, and none keeps state.

#include <cstddef>

#include "edgeist/runtime/numeric.hpp"
#include "edgeist/runtime/span.hpp"
#include "edgeist/runtime/status.hpp"

namespace edgeist::layers::kernels {

// y[r] = b[r] + sum over c of x[c] * W[r][c], for r = 0 .. rows - 1.
[[nodiscard]] auto matvec(ConstTypedTensorView weights, ConstTypedTensorView bias, ConstSpan<float> x, Span<float> y,
    std::size_t rows, std::size_t cols) noexcept -> Status;
[[nodiscard]] auto matvec(ConstTypedTensorView weights, ConstTypedTensorView bias, ConstTypedTensorView x, Span<float> y,
    std::size_t rows, std::size_t cols) noexcept -> Status;

// y[r] = y[r] + sum over c of x[c] * W[r][c]: the sum continues from the value in y[r].
[[nodiscard]] auto matvec_accumulate(ConstTypedTensorView weights, ConstSpan<float> x, Span<float> y,
    std::size_t rows, std::size_t cols) noexcept -> Status;
[[nodiscard]] auto matvec_accumulate(ConstTypedTensorView weights, ConstTypedTensorView x, Span<float> y,
    std::size_t rows, std::size_t cols) noexcept -> Status;

// out[c] = sum over r of g[r] * W[r][c], for c = 0 .. cols - 1 (the product with the
// transposed matrix). With `accumulate` the sums continue from the values in `out`;
// without, they start from +0.
[[nodiscard]] auto matvec_transposed(ConstTypedTensorView weights, ConstSpan<float> g, Span<float> out,
    std::size_t rows, std::size_t cols, bool accumulate) noexcept -> Status;

// gradient[r * cols + c] += g[r] * x[c] for a `rows` x `cols` float32 matrix `gradient`.
[[nodiscard]] auto rank1_accumulate(ConstSpan<float> g, ConstSpan<float> x, Span<float> gradient,
    std::size_t rows, std::size_t cols) noexcept -> Status;
[[nodiscard]] auto rank1_accumulate(ConstSpan<float> g, ConstTypedTensorView x, Span<float> gradient,
    std::size_t rows, std::size_t cols) noexcept -> Status;

} // namespace edgeist::layers::kernels
