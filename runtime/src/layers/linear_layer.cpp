#include "edgeist/runtime/layers/linear_layer.hpp"

#include <algorithm>
#include <cstdint>

#include "edgeist/runtime/layers/kernels.hpp"
#include "edgeist/runtime/parallel.hpp"
#include "typed_access.hpp"

// Linear: output[o] = activation(bias[o] + sum over i of input[i] * weights[o][i]), the sum
// formed in ascending i, starting from the bias. The float work is done by the shared
// kernels of kernels.hpp; the results are bit for bit those of the loop over
// read_typed_value()/write_typed_value() that this file used to be
// (tests/reference_layers.hpp, tests/test_conv_groups.cpp). The kernels, and the rows of the
// int8 path, are shared out to the cores of a board that has more than one (parallel.hpp).
//
// int8 (doc/quantisation.md): an input element stands for (q - zero_point) * scale, a weight
// for q * scale with one scale for the layer or one per output row. A row is accumulated as
// integers, and linear_int8_output() turns the sum into the output value.

namespace edgeist::layers {

namespace {
    using detail::Int8Rescale;

    [[nodiscard]] auto all_int8(ConstTypedTensorView input, ConstTypedTensorView weights, MutableTypedTensorView output) noexcept -> bool
    {
        return input.type == NumericDataType::Int8 && weights.type == NumericDataType::Int8 && output.type == NumericDataType::Int8;
    }

    // Elements [offset, offset + elements) of a validated view.
    [[nodiscard]] auto subview(ConstTypedTensorView tensor, std::size_t offset, std::size_t elements) noexcept -> ConstTypedTensorView
    {
        const auto element_bytes = numeric_data_type_bytes(tensor.type);
        return { tensor.bytes.subspan(offset * element_bytes, elements * element_bytes), tensor.type, elements, tensor.scale, tensor.zero_point };
    }

    // Taps that an int32 sum holds whatever the tensors contain: a tap is at most 255 * 128
    // in magnitude (see int8_sum_fits_int32 in conv2d_layer.cpp).
    constexpr std::uint32_t kInt32Taps = 32768;

    // The only place where int8 inputs and weights of a Linear layer are multiplied: the
    // integer sum of (x_q - zero_point) * w_q of one output row. The sum is formed in int32
    // for a block of taps and collected in int64, so it cannot overflow for any row length.
    [[nodiscard]] auto int8_row_sum(const std::int8_t* x, const std::int8_t* row, std::uint32_t count, std::int32_t zero_point) noexcept -> std::int64_t
    {
        std::int64_t acc_q = 0;
        for (std::uint32_t first = 0; first < count; first += kInt32Taps) {
            const std::uint32_t end = count - first > kInt32Taps ? first + kInt32Taps : count;
            std::int32_t block = 0;
            for (std::uint32_t in = first; in < end; ++in) {
                block += (static_cast<std::int32_t>(x[in]) - zero_point) * static_cast<std::int32_t>(row[in]);
            }
            acc_q += block;
        }
        return acc_q;
    }

    // The only place where the integer accumulator of an int8 Linear layer becomes an output
    // value: acc_q is the sum of (x_q - input zero point) * w_q of output `out`, bias_value its
    // bias as a real number. The float value is acc_q * input scale * weight scale of the row
    // + bias; the fused activation is applied to it, and quantize_int8() rounds it to the
    // output scale and adds the output zero point.
    [[nodiscard]] inline auto linear_int8_output(const Int8Rescale& rescale, std::uint32_t out, float bias_value, std::int64_t acc_q) noexcept
        -> std::int8_t
    {
        const float acc = static_cast<float>(acc_q) * rescale.input_scale * rescale.weight_scale_of(out) + bias_value;
        return quantize_int8(rescale.activation != ActivationKind::None ? activations::value(rescale.activation, acc) : acc, rescale.output_scale,
            rescale.output_zero_point);
    }

    // Rows of the float path that are computed before their results are stored in the output type.
    constexpr std::size_t kRowBlock = 32;

    // One scale for the whole layer is the scale of the weight tensor; what is left in
    // `scales` afterwards is one scale per output row, or nothing.
    auto fold_layer_scale(ConstTypedTensorView& weights, WeightScales& scales) noexcept -> void
    {
        if (scales.count == 1U) {
            weights.scale = scales.at(0U);
            scales = {};
        }
    }
} // namespace

auto LinearLayer::forward(ConstTypedTensorView input, ConstTypedTensorView weights, ConstTypedTensorView bias,
    MutableTypedTensorView output, std::uint32_t input_size, std::uint32_t output_size, ActivationKind activation, WeightScales scales) noexcept
    -> Status
{
    ActivationKind known = ActivationKind::None;
    if (!known_activation_kind(static_cast<std::uint8_t>(activation), known)) {
        return make_status(ErrorCode::InvalidArgument, "linear fused activation is not an ActivationKind");
    }
    const bool fused = activation != ActivationKind::None;
    input.elements = input_size;
    weights.elements = static_cast<std::size_t>(input_size) * output_size;
    bias.elements = output_size;
    output.elements = output_size;
    EDGEIST_RETURN_IF_ERROR(validate_weight_scales(scales, output_size, weights.type));
    fold_layer_scale(weights, scales);
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(input, "linear input tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(weights, "linear weight tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(bias, "linear bias tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(output, "linear output tensor invalid"));

    if (all_int8(input, weights, output)) {
        // Integer accumulation; one conversion per output.
        const auto* x = reinterpret_cast<const std::int8_t*>(input.bytes.data());
        const auto* w = reinterpret_cast<const std::int8_t*>(weights.bytes.data());
        auto* y = reinterpret_cast<std::int8_t*>(output.bytes.data());
        const Int8Rescale rescale { input.scale, weights.scale, output.scale, activation, input.zero_point, output.zero_point, scales };
        // One output row per item, on the cores of the board (parallel.hpp).
        parallel_for(output_size, input_size, [&](std::size_t first, std::size_t last) noexcept {
            for (std::size_t out = first; out < last; ++out) {
                const std::int64_t acc_q = int8_row_sum(x, w + out * input_size, input_size, input.zero_point);
                y[out] = linear_int8_output(rescale, static_cast<std::uint32_t>(out), detail::load_element(bias, out), acc_q);
            }
        });
        return Status::success();
    }

    // Float accumulation of the decoded values, a block of rows at a time: the sums of a block
    // are float32 values on the stack, get the fused activation, and are stored in the output
    // type. With one weight scale per row a block is one row.
    const detail::AnyCodec out_codec(output.type, output.scale, output.zero_point);
    const std::size_t row_block = scales.empty() ? kRowBlock : 1U;
    float sums[kRowBlock];
    for (std::size_t first = 0; first < output_size; first += row_block) {
        const std::size_t rows = std::min<std::size_t>(row_block, output_size - first);
        ConstTypedTensorView block = subview(weights, first * input_size, rows * input_size);
        block.scale = scales.of_channel(first, weights.scale);
        EDGEIST_RETURN_IF_ERROR(kernels::matvec(block, subview(bias, first, rows), input, Span<float>(sums, rows), rows, input_size));
        std::byte* at = output.bytes.data() + first * out_codec.bytes();
        for (std::size_t r = 0; r < rows; ++r) {
            out_codec.store(at + r * out_codec.bytes(), fused ? activations::value(activation, sums[r]) : sums[r]);
        }
    }
    return Status::success();
}

auto LinearLayer::backward(ConstTypedTensorView input, ConstSpan<float> grad_output, ConstTypedTensorView weights,
    Span<float> grad_input, Span<float> grad_weights, Span<float> grad_bias,
    std::uint32_t input_size, std::uint32_t output_size, bool accumulate) noexcept -> Status
{
    return backward(input, grad_output, weights, grad_input, grad_weights, grad_bias, input_size, output_size, accumulate, ParameterGradients::all(),
        WeightScales {});
}

auto LinearLayer::backward(ConstTypedTensorView input, ConstSpan<float> grad_output, ConstTypedTensorView weights,
    Span<float> grad_input, Span<float> grad_weights, Span<float> grad_bias,
    std::uint32_t input_size, std::uint32_t output_size, bool accumulate, ParameterGradients gradients, WeightScales scales) noexcept -> Status
{
    input.elements = input_size;
    weights.elements = static_cast<std::size_t>(input_size) * output_size;
    EDGEIST_RETURN_IF_ERROR(validate_weight_scales(scales, output_size, weights.type));
    fold_layer_scale(weights, scales);
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(input, "linear backward input tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(validate_typed_tensor(weights, "linear backward weight tensor invalid"));
    EDGEIST_RETURN_IF_ERROR(require_span_size(grad_output.size(), output_size, "linear backward grad_output too small"));
    EDGEIST_RETURN_IF_ERROR(require_span_size(grad_input.size(), input_size, "linear backward grad_input too small"));
    if (gradients.weights) {
        EDGEIST_RETURN_IF_ERROR(
            require_span_size(grad_weights.size(), static_cast<std::size_t>(input_size) * output_size, "linear backward grad_weights too small"));
    }
    if (gradients.bias) {
        EDGEIST_RETURN_IF_ERROR(require_span_size(grad_bias.size(), output_size, "linear backward grad_bias too small"));
    }

    std::fill(grad_input.begin(), grad_input.begin() + input_size, 0.0F);
    if (gradients.weights && !accumulate) {
        std::fill(grad_weights.begin(), grad_weights.begin() + static_cast<std::size_t>(input_size) * output_size, 0.0F);
    }
    if (gradients.bias && !accumulate) {
        std::fill(grad_bias.begin(), grad_bias.begin() + output_size, 0.0F);
    }

    // grad_bias += g, grad_weights += g x^T, grad_input = W^T g. Every element of the three
    // gets its contributions in ascending order of the output index, as in a single loop over
    // the outputs.
    if (gradients.bias) {
        for (std::uint32_t out = 0; out < output_size; ++out) {
            grad_bias[out] += grad_output[out];
        }
    }
    if (gradients.weights) {
        EDGEIST_RETURN_IF_ERROR(kernels::rank1_accumulate(grad_output, input, grad_weights, output_size, input_size));
    }
    if (scales.empty()) {
        return kernels::matvec_transposed(weights, grad_output, grad_input, output_size, input_size, true);
    }
    // One weight scale per row: the same sum, row by row, each row with its scale.
    for (std::uint32_t out = 0; out < output_size; ++out) {
        ConstTypedTensorView row = subview(weights, static_cast<std::size_t>(out) * input_size, input_size);
        row.scale = scales.at(out);
        EDGEIST_RETURN_IF_ERROR(kernels::matvec_transposed(row, grad_output.subspan(out, 1U), grad_input, 1U, input_size, true));
    }
    return Status::success();
}

} // namespace edgeist::layers
