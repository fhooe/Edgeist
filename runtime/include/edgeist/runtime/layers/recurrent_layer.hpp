#pragma once

// LSTM (layer id 19) and GRU (layer id 20): one layer, one direction, PyTorch's equations and
// parameter layout (doc/next_version_plan.md section 3.2, doc/recurrent_layers.md).
//
// Sizes: I input features, H hidden units, T time steps, G gates per unit (4 for LSTM in
// the order i, f, g, o; 3 for GRU in the order r, z, n).
//
// Tensors
//
//   input    T rows of I values, time major: element (t, i) is number t * I + i. A typed
//            tensor in the execution type of the runtime.
//   output   with return_sequences T rows of H values (the hidden state after every step),
//            without it H values (the hidden state after the last step). A typed tensor.
//   weights  W_ih (G*H rows of I values) followed by W_hh (G*H rows of H values), row major.
//   bias     b_ih (G*H values) followed by b_hh (G*H values).
//            Both are typed tensors: fp32, fp16 or int8 (an int8 element counts as q * scale).
//   state    float32: h (H values), for LSTM followed by c (H values). The layer starts
//            from the state it is given and leaves the state after the last step; a caller
//            that wants a sequence to start from zero fills it with zeros first.
//
// Everything between input and output is float32: the gate sums, the gates and the state.
// The hidden state is rounded to the output tensor's type only where it is stored in the
// output; the next step continues from the float32 value.
//
// One step, with x the row of the input and h, c the state (all sums left to right, one
// float32 operation at a time, formed by the kernels of kernels.hpp):
//
//   LSTM   a   = ((b_ih + W_ih x) + W_hh h) + b_hh                       4H gate sums
//          i   = sigmoid(a[0 .. H))        f = sigmoid(a[H .. 2H))
//          g   = tanh(a[2H .. 3H))         o = sigmoid(a[3H .. 4H))
//          c'  = f * c + i * g
//          h'  = o * tanh(c')
//
//   GRU    a   = ((b_ih + W_ih x) + W_hh h) + b_hh    for the rows of r and z (the first 2H)
//          r   = sigmoid(a[0 .. H))        z = sigmoid(a[H .. 2H))
//          gi  = b_in + W_in x             gh = b_hn + W_hn h            (the rows of n)
//          n   = tanh(gi + r * gh)
//          h'  = (1 - z) * n + z * h
//
// These are PyTorch's nn.LSTM and nn.GRU; weight_ih_l0, weight_hh_l0, bias_ih_l0 and
// bias_hh_l0 are the four blocks in that order. PyTorch adds the two products of a gate as
// (W_ih x + b_ih) + (W_hh h + b_hh); the order above differs from that in the last bit only.
//
// Training: truncated back-propagation through time. forward() can keep what the backward
// pass of the last `cached_steps` steps needs (the cache), and backward() walks through
// these steps from the last to the first:
//
// - the gradient at the output enters at every cached step (return_sequences) or at the
//   last step;
// - the gradients of the weights and the bias are summed over the cached steps;
// - the gradient at the input is computed for the cached steps and is zero for the steps
//   before them;
// - nothing is passed to the state before the first cached step: the gradient is cut there.
//   cached_steps == T is full back-propagation through time, in which the state the
//   sequence started from is a constant.
//
// No kernel allocates. Scratch and cache are float32 spans of the caller; their sizes are
// given by the functions of RecurrentLayer below.

#include <cstddef>
#include <cstdint>

#include "edgeist/runtime/layers/common.hpp"

namespace edgeist::layers {

enum class RecurrentKind : std::uint8_t {
    Lstm = 0,
    Gru = 1,
};

struct RecurrentShape {
    RecurrentKind kind { RecurrentKind::Lstm };
    std::uint32_t input_size { 1 }; // I
    std::uint32_t hidden_size { 1 }; // H
    std::uint32_t time_steps { 1 }; // T
    bool return_sequences { false }; // output: all T hidden states instead of the last one
};

class RecurrentLayer final {
public:
    // G: 4 for LSTM (i, f, g, o), 3 for GRU (r, z, n).
    [[nodiscard]] static constexpr auto gate_count(RecurrentKind kind) noexcept -> std::size_t
    {
        return kind == RecurrentKind::Lstm ? 4U : 3U;
    }

    // float32 elements of the state: h, and c for LSTM.
    [[nodiscard]] static constexpr auto state_elements(RecurrentKind kind, std::size_t hidden_size) noexcept -> std::size_t
    {
        return (kind == RecurrentKind::Lstm ? 2U : 1U) * hidden_size;
    }

    // float32 elements forward() needs as scratch: the gate buffer, 4H for both kinds (the
    // GRU keeps the two parts of its n gate apart).
    [[nodiscard]] static constexpr auto forward_scratch_elements(RecurrentKind /*kind*/, std::size_t hidden_size) noexcept -> std::size_t
    {
        return 4U * hidden_size;
    }

    // float32 elements backward() needs as scratch: the gradients at the gate sums (4H) and
    // the gradient that travels from step to step (at h, and at c for LSTM).
    [[nodiscard]] static constexpr auto backward_scratch_elements(RecurrentKind kind, std::size_t hidden_size) noexcept -> std::size_t
    {
        return 4U * hidden_size + state_elements(kind, hidden_size);
    }

    // float32 elements of the cache per cached step: the state before the step and the gate
    // buffer after it. LSTM: h, c, i, f, g, o (6H). GRU: h, r, z, n, W_hn h + b_hn (5H).
    [[nodiscard]] static constexpr auto cache_elements_per_step(RecurrentKind kind, std::size_t hidden_size) noexcept -> std::size_t
    {
        return state_elements(kind, hidden_size) + 4U * hidden_size;
    }

    // Steps that truncated back-propagation with the window `bptt_window` covers: the last
    // min(bptt_window, time_steps) steps of the sequence.
    [[nodiscard]] static constexpr auto cached_steps(std::uint32_t time_steps, std::uint32_t bptt_window) noexcept -> std::uint32_t
    {
        return bptt_window < time_steps ? bptt_window : time_steps;
    }

    // Runs the layer over the T steps of `input`, starting from `state`, and leaves the state
    // after the last step in `state`.
    //
    // scratch       at least forward_scratch_elements() values; contents do not matter.
    // cached_steps  0, or the number of steps at the end of the sequence (at most T) whose
    //               values are kept in `cache` for backward(); `cache` then holds at least
    //               cached_steps * cache_elements_per_step() values, the first cached step
    //               first.
    //
    // The output must not overlap the input or the state. Errors: ShapeMismatch for a size
    // of zero, InvalidArgument for cached_steps > T, OutOfBounds when an element count
    // overflows, BufferTooSmall and NullPointer for the spans, and the status of
    // validate_typed_tensor() for the views. Nothing is written when an error is returned.
    [[nodiscard]] static auto forward(const RecurrentShape& shape, ConstTypedTensorView input, ConstTypedTensorView weights,
        ConstTypedTensorView bias, Span<float> state, Span<float> scratch, MutableTypedTensorView output, Span<float> cache = {},
        std::uint32_t cached_steps = 0) noexcept -> Status;

    // Back-propagation through the last `cached_steps` steps (1 to T) of the sequence that
    // the preceding forward() call with the same `cached_steps` ran.
    //
    // input           the input of that forward() call.
    // grad_output     gradient at the output: T * H values with return_sequences, else H.
    // cache           what that forward() call wrote.
    // scratch         at least backward_scratch_elements() values.
    // grad_input      T * I values. Steps before the cached ones get zeros. With
    //                 input_gradient == false the gradient at the input is not computed and
    //                 all T * I values are zero.
    // grad_weights    G*H*(I+H) values in the layout of `weights`; the gradient is added to
    //                 them, or with accumulate == false they are zeroed first.
    // grad_bias       2*G*H values in the layout of `bias`; as grad_weights.
    // gradients       which of the two parameter blocks get a gradient. A block that is not
    //                 trained (a frozen block, or a layer that the training mode leaves as
    //                 it is) gets none: its span is not looked at and may be empty. The
    //                 gradient at the input does not depend on it.
    //
    // The gradient spans must not overlap each other, the scratch or an input. Errors as for
    // forward(); InvalidArgument for cached_steps == 0 or cached_steps > T.
    [[nodiscard]] static auto backward(const RecurrentShape& shape, ConstTypedTensorView input, ConstSpan<float> grad_output,
        ConstTypedTensorView weights, ConstSpan<float> cache, std::uint32_t cached_steps, Span<float> scratch, Span<float> grad_input,
        Span<float> grad_weights, Span<float> grad_bias, bool accumulate, bool input_gradient = true,
        ParameterGradients gradients = ParameterGradients::all()) noexcept -> Status;
};

} // namespace edgeist::layers
