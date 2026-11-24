#include "edgeist/runtime/layers/recurrent_layer.hpp"

#include <algorithm>

#include "edgeist/runtime/checked_math.hpp"
#include "edgeist/runtime/layers/kernels.hpp"
#include "typed_access.hpp"

// LSTM and GRU. The equations, the order of every sum and the layout of scratch and cache
// are described in the header; the sums are formed by the kernels of kernels.hpp and the
// gate functions by the activation module, so this file contains no inner product of its own.

namespace edgeist::layers {

namespace {

    // Element counts of one layer, checked for overflow once.
    struct Sizes {
        std::size_t inputs { 0 }; // I
        std::size_t hidden { 0 }; // H
        std::size_t steps { 0 }; // T
        std::size_t rows { 0 }; // G * H: rows of W_ih and W_hh
        std::size_t input_elements { 0 }; // T * I
        std::size_t output_elements { 0 }; // T * H or H
        std::size_t weights_ih { 0 }; // G * H * I
        std::size_t weights_hh { 0 }; // G * H * H
        std::size_t state { 0 };
        std::size_t cache_per_step { 0 };
    };

    [[nodiscard]] auto resolve_sizes(const RecurrentShape& shape, Sizes& n) noexcept -> Status
    {
        if (shape.kind != RecurrentKind::Lstm && shape.kind != RecurrentKind::Gru) {
            return make_status(ErrorCode::InvalidArgument, "recurrent layer kind is neither LSTM nor GRU");
        }
        if (shape.input_size == 0U || shape.hidden_size == 0U || shape.time_steps == 0U) {
            return make_status(ErrorCode::ShapeMismatch, "recurrent layer input size, hidden size and time steps must be non-zero");
        }
        n.inputs = shape.input_size;
        n.hidden = shape.hidden_size;
        n.steps = shape.time_steps;
        n.state = RecurrentLayer::state_elements(shape.kind, n.hidden);
        n.cache_per_step = RecurrentLayer::cache_elements_per_step(shape.kind, n.hidden);
        std::size_t all_hidden = 0;
        std::size_t weights = 0;
        if (!checked_mul(RecurrentLayer::gate_count(shape.kind), n.hidden, n.rows) || !checked_mul(n.steps, n.inputs, n.input_elements)
            || !checked_mul(n.steps, n.hidden, all_hidden) || !checked_mul(n.rows, n.inputs, n.weights_ih)
            || !checked_mul(n.rows, n.hidden, n.weights_hh) || !checked_add(n.weights_ih, n.weights_hh, weights)) {
            return make_status(ErrorCode::OutOfBounds, "recurrent layer element count overflow");
        }
        n.output_elements = shape.return_sequences ? all_hidden : n.hidden;
        return Status::success();
    }

    [[nodiscard]] auto require_floats(const float* data, std::size_t size, std::size_t needed, const char* too_small, const char* null) noexcept -> Status
    {
        if (size < needed) {
            return make_status(ErrorCode::BufferTooSmall, too_small);
        }
        if (needed != 0U && data == nullptr) {
            return make_status(ErrorCode::NullPointer, null);
        }
        return Status::success();
    }

    // Elements [offset, offset + elements) of a validated view.
    [[nodiscard]] auto subview(ConstTypedTensorView tensor, std::size_t offset, std::size_t elements) noexcept -> ConstTypedTensorView
    {
        const auto element_bytes = numeric_data_type_bytes(tensor.type);
        return { tensor.bytes.subspan(offset * element_bytes, elements * element_bytes), tensor.type, elements, tensor.scale };
    }

    // The four parameter blocks of a layer.
    struct Parameters {
        ConstTypedTensorView w_ih {};
        ConstTypedTensorView w_hh {};
        ConstTypedTensorView b_ih {};
        ConstTypedTensorView b_hh {};
    };

    [[nodiscard]] auto split_parameters(ConstTypedTensorView weights, ConstTypedTensorView bias, const Sizes& n) noexcept -> Parameters
    {
        return { subview(weights, 0U, n.weights_ih), subview(weights, n.weights_ih, n.weights_hh), subview(bias, 0U, n.rows),
            subview(bias, n.rows, n.rows) };
    }

    [[nodiscard]] auto const_floats(const float* data, std::size_t count) noexcept -> ConstSpan<float>
    {
        return ConstSpan<float>(data, count);
    }

    // y[r] += b[r] for the first `rows` values of a bias block.
    auto add_bias(ConstTypedTensorView bias, float* y, std::size_t rows) noexcept -> void
    {
        for (std::size_t r = 0; r < rows; ++r) {
            y[r] += detail::load_element(bias, r);
        }
    }

    // --- One step forward ---------------------------------------------------------------------------
    //
    // `a` is the gate buffer (4H values), `state` the state the step starts from and leaves.

    // After the call a = [i, f, g, o].
    [[nodiscard]] auto lstm_gates(const Parameters& p, const Sizes& n, ConstTypedTensorView x, const float* h, float* a) noexcept -> Status
    {
        const std::size_t hidden = n.hidden;
        EDGEIST_RETURN_IF_ERROR(kernels::matvec(p.w_ih, p.b_ih, x, Span<float>(a, n.rows), n.rows, n.inputs));
        EDGEIST_RETURN_IF_ERROR(kernels::matvec_accumulate(p.w_hh, const_floats(h, hidden), Span<float>(a, n.rows), n.rows, hidden));
        add_bias(p.b_hh, a, n.rows);
        EDGEIST_RETURN_IF_ERROR(activations::sigmoid(const_floats(a, 2U * hidden), Span<float>(a, 2U * hidden)));
        EDGEIST_RETURN_IF_ERROR(activations::tanh(const_floats(a + 2U * hidden, hidden), Span<float>(a + 2U * hidden, hidden)));
        return activations::sigmoid(const_floats(a + 3U * hidden, hidden), Span<float>(a + 3U * hidden, hidden));
    }

    auto lstm_update(const Sizes& n, const float* a, float* state) noexcept -> void
    {
        const std::size_t hidden = n.hidden;
        float* h = state;
        float* c = state + hidden;
        for (std::size_t j = 0; j < hidden; ++j) {
            c[j] = a[hidden + j] * c[j] + a[j] * a[2U * hidden + j];
            h[j] = a[3U * hidden + j] * activations::tanh(c[j]);
        }
    }

    // After the call a = [r, z, n, W_hn h + b_hn].
    [[nodiscard]] auto gru_gates(const Parameters& p, const Sizes& n, ConstTypedTensorView x, const float* h, float* a) noexcept -> Status
    {
        const std::size_t hidden = n.hidden;
        const auto state = const_floats(h, hidden);
        EDGEIST_RETURN_IF_ERROR(kernels::matvec(p.w_ih, p.b_ih, x, Span<float>(a, n.rows), n.rows, n.inputs));
        EDGEIST_RETURN_IF_ERROR(kernels::matvec_accumulate(subview(p.w_hh, 0U, 2U * hidden * hidden), state, Span<float>(a, 2U * hidden), 2U * hidden, hidden));
        add_bias(p.b_hh, a, 2U * hidden);
        EDGEIST_RETURN_IF_ERROR(kernels::matvec(subview(p.w_hh, 2U * hidden * hidden, hidden * hidden), subview(p.b_hh, 2U * hidden, hidden), state,
            Span<float>(a + 3U * hidden, hidden), hidden, hidden));
        EDGEIST_RETURN_IF_ERROR(activations::sigmoid(const_floats(a, 2U * hidden), Span<float>(a, 2U * hidden)));
        for (std::size_t j = 0; j < hidden; ++j) {
            a[2U * hidden + j] = activations::tanh(a[2U * hidden + j] + a[j] * a[3U * hidden + j]);
        }
        return Status::success();
    }

    auto gru_update(const Sizes& n, const float* a, float* h) noexcept -> void
    {
        const std::size_t hidden = n.hidden;
        for (std::size_t j = 0; j < hidden; ++j) {
            const float z = a[hidden + j];
            h[j] = (1.0F - z) * a[2U * hidden + j] + z * h[j];
        }
    }

    // --- One step backward --------------------------------------------------------------------------
    //
    // `block` is the cache of the step, `d` the buffer for the gradients at the gate sums (4H),
    // `carry` the gradient that travels to the step before (at h, for LSTM followed by the one
    // at c), `gout` the gradient at the output of this step or null.

    // Leaves d = gradients at the sums of [i, f, g, o] and carry[H .. 2H) = gradient at the c
    // the step started from. carry[0 .. H) is read; the caller overwrites it afterwards.
    [[nodiscard]] auto lstm_step_gradients(const Sizes& n, const float* block, const float* gout, float* d, float* carry) noexcept -> Status
    {
        const std::size_t hidden = n.hidden;
        const float* c_before = block + hidden;
        const float* i = block + 2U * hidden;
        const float* f = block + 3U * hidden;
        const float* g = block + 4U * hidden;
        const float* o = block + 5U * hidden;
        float* dc = carry + hidden;
        for (std::size_t j = 0; j < hidden; ++j) {
            const float dh = gout != nullptr ? carry[j] + gout[j] : carry[j];
            const float tanh_c = activations::tanh(f[j] * c_before[j] + i[j] * g[j]);
            const float dc_j = dc[j] + (dh * o[j]) * activations::tanh_derivative(tanh_c);
            d[j] = dc_j * g[j];
            d[hidden + j] = dc_j * c_before[j];
            d[2U * hidden + j] = dc_j * i[j];
            d[3U * hidden + j] = dh * tanh_c;
            dc[j] = dc_j * f[j];
        }
        EDGEIST_RETURN_IF_ERROR(activations::sigmoid_derivative(const_floats(i, 2U * hidden), const_floats(d, 2U * hidden), Span<float>(d, 2U * hidden)));
        EDGEIST_RETURN_IF_ERROR(
            activations::tanh_derivative(const_floats(g, hidden), const_floats(d + 2U * hidden, hidden), Span<float>(d + 2U * hidden, hidden)));
        return activations::sigmoid_derivative(const_floats(o, hidden), const_floats(d + 3U * hidden, hidden), Span<float>(d + 3U * hidden, hidden));
    }

    // Leaves d = gradients at [the sum of r, the sum of z, W_in x + b_in, W_hn h + b_hn] and
    // carry = the part of the gradient at the h the step started from that does not pass
    // through W_hh (dh * z).
    [[nodiscard]] auto gru_step_gradients(const Sizes& n, const float* block, const float* gout, float* d, float* carry) noexcept -> Status
    {
        const std::size_t hidden = n.hidden;
        const float* h_before = block;
        const float* r = block + hidden;
        const float* z = block + 2U * hidden;
        const float* nn = block + 3U * hidden;
        const float* gh = block + 4U * hidden;
        for (std::size_t j = 0; j < hidden; ++j) {
            const float dh = gout != nullptr ? carry[j] + gout[j] : carry[j];
            d[2U * hidden + j] = dh * (1.0F - z[j]);
            d[hidden + j] = dh * (h_before[j] - nn[j]);
            carry[j] = dh * z[j];
        }
        EDGEIST_RETURN_IF_ERROR(
            activations::tanh_derivative(const_floats(nn, hidden), const_floats(d + 2U * hidden, hidden), Span<float>(d + 2U * hidden, hidden)));
        EDGEIST_RETURN_IF_ERROR(
            activations::sigmoid_derivative(const_floats(z, hidden), const_floats(d + hidden, hidden), Span<float>(d + hidden, hidden)));
        for (std::size_t j = 0; j < hidden; ++j) {
            d[j] = d[2U * hidden + j] * gh[j];
            d[3U * hidden + j] = d[2U * hidden + j] * r[j];
        }
        return activations::sigmoid_derivative(const_floats(r, hidden), const_floats(d, hidden), Span<float>(d, hidden));
    }

} // namespace

auto RecurrentLayer::forward(const RecurrentShape& shape, ConstTypedTensorView input, ConstTypedTensorView weights, ConstTypedTensorView bias,
    Span<float> state, Span<float> scratch, MutableTypedTensorView output, Span<float> cache, std::uint32_t cached_steps) noexcept -> Status
{
    Sizes n;
    EDGEIST_RETURN_IF_ERROR(resolve_sizes(shape, n));
    if (cached_steps > shape.time_steps) {
        return make_status(ErrorCode::InvalidArgument, "recurrent layer cannot cache more steps than the sequence has");
    }
    input.elements = n.input_elements;
    weights.elements = n.weights_ih + n.weights_hh;
    bias.elements = 2U * n.rows;
    output.elements = n.output_elements;
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(input, "recurrent input tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(weights, "recurrent weight tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(bias, "recurrent bias tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(output, "recurrent output tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(require_floats(state.data(), state.size(), n.state, "recurrent state span too small", "recurrent state span is null"));
    EDGEIST_RETURN_IF_ERROR(require_floats(scratch.data(), scratch.size(), forward_scratch_elements(shape.kind, n.hidden),
        "recurrent scratch span too small", "recurrent scratch span is null"));
    std::size_t cache_elements = 0;
    if (!checked_mul(cached_steps, n.cache_per_step, cache_elements)) {
        return make_status(ErrorCode::OutOfBounds, "recurrent layer element count overflow");
    }
    EDGEIST_RETURN_IF_ERROR(require_floats(cache.data(), cache.size(), cache_elements, "recurrent cache span too small", "recurrent cache span is null"));

    const Parameters p = split_parameters(weights, bias, n);
    const bool lstm = shape.kind == RecurrentKind::Lstm;
    const auto out_codec = detail::codec_of<detail::AnyCodec>(output);
    const std::size_t first_cached = n.steps - cached_steps;
    float* a = scratch.data();
    float* h = state.data();
    for (std::size_t t = 0; t < n.steps; ++t) {
        const auto x = subview(input, t * n.inputs, n.inputs);
        EDGEIST_RETURN_IF_ERROR(lstm ? lstm_gates(p, n, x, h, a) : gru_gates(p, n, x, h, a));
        if (t >= first_cached) {
            // The state before the step, then the gate buffer.
            float* block = cache.data() + (t - first_cached) * n.cache_per_step;
            std::copy(h, h + n.state, block);
            std::copy(a, a + 4U * n.hidden, block + n.state);
        }
        if (lstm) {
            lstm_update(n, a, h);
        } else {
            gru_update(n, a, h);
        }
        if (shape.return_sequences || t + 1U == n.steps) {
            std::byte* at = output.bytes.data() + (shape.return_sequences ? t * n.hidden : 0U) * out_codec.bytes();
            for (std::size_t j = 0; j < n.hidden; ++j) {
                out_codec.store(at + j * out_codec.bytes(), h[j]);
            }
        }
    }
    return Status::success();
}

auto RecurrentLayer::backward(const RecurrentShape& shape, ConstTypedTensorView input, ConstSpan<float> grad_output, ConstTypedTensorView weights,
    ConstSpan<float> cache, std::uint32_t cached_steps, Span<float> scratch, Span<float> grad_input, Span<float> grad_weights, Span<float> grad_bias,
    bool accumulate, bool input_gradient, ParameterGradients gradients) noexcept -> Status
{
    Sizes n;
    EDGEIST_RETURN_IF_ERROR(resolve_sizes(shape, n));
    if (cached_steps == 0U || cached_steps > shape.time_steps) {
        return make_status(ErrorCode::InvalidArgument, "recurrent backward needs between one and all steps of the sequence in the cache");
    }
    input.elements = n.input_elements;
    weights.elements = n.weights_ih + n.weights_hh;
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(input, "recurrent backward input tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(weights, "recurrent backward weight tensor invalid"));
    std::size_t cache_elements = 0;
    if (!checked_mul(cached_steps, n.cache_per_step, cache_elements)) {
        return make_status(ErrorCode::OutOfBounds, "recurrent layer element count overflow");
    }
    EDGEIST_RETURN_IF_ERROR(require_floats(grad_output.data(), grad_output.size(), n.output_elements, "recurrent backward grad_output too small",
        "recurrent backward grad_output is null"));
    EDGEIST_RETURN_IF_ERROR(
        require_floats(cache.data(), cache.size(), cache_elements, "recurrent backward cache span too small", "recurrent backward cache span is null"));
    EDGEIST_RETURN_IF_ERROR(require_floats(scratch.data(), scratch.size(), backward_scratch_elements(shape.kind, n.hidden),
        "recurrent backward scratch span too small", "recurrent backward scratch span is null"));
    EDGEIST_RETURN_IF_ERROR(require_floats(grad_input.data(), grad_input.size(), n.input_elements, "recurrent backward grad_input too small",
        "recurrent backward grad_input is null"));
    if (gradients.weights) {
        EDGEIST_RETURN_IF_ERROR(require_floats(grad_weights.data(), grad_weights.size(), n.weights_ih + n.weights_hh,
            "recurrent backward grad_weights too small", "recurrent backward grad_weights is null"));
    }
    if (gradients.bias) {
        EDGEIST_RETURN_IF_ERROR(require_floats(grad_bias.data(), grad_bias.size(), 2U * n.rows, "recurrent backward grad_bias too small",
            "recurrent backward grad_bias is null"));
    }

    const bool lstm = shape.kind == RecurrentKind::Lstm;
    const std::size_t hidden = n.hidden;
    const std::size_t first_cached = n.steps - cached_steps;
    const ConstTypedTensorView w_ih = subview(weights, 0U, n.weights_ih);
    const ConstTypedTensorView w_hh = subview(weights, n.weights_ih, n.weights_hh);
    float* d = scratch.data();
    float* carry = scratch.data() + 4U * hidden;
    std::fill(carry, carry + n.state, 0.0F);
    if (!accumulate && gradients.weights) {
        std::fill(grad_weights.begin(), grad_weights.begin() + (n.weights_ih + n.weights_hh), 0.0F);
    }
    if (!accumulate && gradients.bias) {
        std::fill(grad_bias.begin(), grad_bias.begin() + 2U * n.rows, 0.0F);
    }
    // Steps before the cached ones get no gradient; without input_gradient no step does.
    std::fill(grad_input.begin(), grad_input.begin() + (input_gradient ? first_cached * n.inputs : n.input_elements), 0.0F);
    // The spans of a block without a gradient stay empty and are not used below.
    const Span<float> grad_w_ih = gradients.weights ? Span<float>(grad_weights.data(), n.weights_ih) : Span<float>();
    const Span<float> grad_w_hh = gradients.weights ? Span<float>(grad_weights.data() + n.weights_ih, n.weights_hh) : Span<float>();
    float* grad_b_ih = gradients.bias ? grad_bias.data() : nullptr;
    float* grad_b_hh = gradients.bias ? grad_bias.data() + n.rows : nullptr;

    for (std::size_t t = n.steps; t-- > first_cached;) {
        const float* block = cache.data() + (t - first_cached) * n.cache_per_step;
        const auto h_before = const_floats(block, hidden);
        const auto x = subview(input, t * n.inputs, n.inputs);
        const float* gout = shape.return_sequences ? grad_output.data() + t * hidden : (t + 1U == n.steps ? grad_output.data() : nullptr);
        EDGEIST_RETURN_IF_ERROR(lstm ? lstm_step_gradients(n, block, gout, d, carry) : gru_step_gradients(n, block, gout, d, carry));

        // The side of the input: b_ih, W_ih and x.
        const auto d_rows = const_floats(d, n.rows);
        if (gradients.bias) {
            for (std::size_t r = 0; r < n.rows; ++r) {
                grad_b_ih[r] += d[r];
            }
        }
        if (gradients.weights) {
            EDGEIST_RETURN_IF_ERROR(kernels::rank1_accumulate(d_rows, x, grad_w_ih, n.rows, n.inputs));
        }
        if (input_gradient) {
            EDGEIST_RETURN_IF_ERROR(kernels::matvec_transposed(w_ih, d_rows, Span<float>(grad_input.data() + t * n.inputs, n.inputs), n.rows, n.inputs, false));
        }
        // The side of the state: b_hh, W_hh and h. For the n gate of a GRU this side has the
        // gradient at W_hn h + b_hn in place of the one at W_in x + b_in.
        if (!lstm) {
            std::copy(d + 3U * hidden, d + 4U * hidden, d + 2U * hidden);
        }
        if (gradients.bias) {
            for (std::size_t r = 0; r < n.rows; ++r) {
                grad_b_hh[r] += d[r];
            }
        }
        if (gradients.weights) {
            EDGEIST_RETURN_IF_ERROR(kernels::rank1_accumulate(d_rows, h_before, grad_w_hh, n.rows, hidden));
        }
        if (t > first_cached) {
            // The gradient at the h this step started from. An LSTM passes it through W_hh only;
            // a GRU adds it to the direct part that is already in `carry`.
            EDGEIST_RETURN_IF_ERROR(kernels::matvec_transposed(w_hh, d_rows, Span<float>(carry, hidden), n.rows, hidden, !lstm));
        }
    }
    return Status::success();
}

} // namespace edgeist::layers
