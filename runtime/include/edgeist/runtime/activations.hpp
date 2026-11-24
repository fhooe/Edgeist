#pragma once

// Shared activation functions.
//
// One implementation serves the standalone activation layers (layers/activation_layer.hpp),
// fused activations inside other layers, the gates of recurrent layers and the sigmoid of
// the BCE loss.
//
// Definitions (x: input, y = f(x): output):
//
//   None         f(x) = x
//   ReLU         f(x) = max(0, x)
//   ReLU6        f(x) = min(max(0, x), 6)
//   Sigmoid      f(x) = 1 / (1 + exp(-x)), evaluated without overflow for large |x|
//   Tanh         f(x) = tanh(x)                       (edgeist::math::tanh)
//   HardSigmoid  f(x) = ReLU6(x + 3) / 6
//   HardSwish    f(x) = x * ReLU6(x + 3) / 6
//
// Derivatives. Every derivative is computed from the *output* y, except the one of
// HardSwish: that function is not monotonic, so its output does not determine its slope,
// and the kernels need the *input* x (activation_derivative_needs_input). The value handed
// to a derivative kernel is called the `reference`.
//
//   None         1
//   ReLU         1 for y > 0, else 0
//   ReLU6        1 for 0 < y < 6, else 0
//   Sigmoid      y * (1 - y)
//   Tanh         1 - y * y
//   HardSigmoid  1/6 for 0 < y < 1, else 0
//   HardSwish    0 for x < -3;  x / 3 + 1/2 for -3 <= x <= 3;  1 for x > 3
//
// Convention at the kinks: ReLU (x = 0), ReLU6 (x = 0, x = 6) and HardSigmoid (x = -3,
// x = 3) take the derivative of the flat side, 0. HardSwish uses the middle branch on the
// closed interval, so f'(-3) = -1/2 and f'(3) = 3/2. tools/python_golden_model.py uses the
// same convention. The first three follow the computed output: a HardSigmoid input so
// close to 3 that x + 3 rounds to 6 has the output 1 and therefore the derivative 0.
//
// Gradient kernels compute grad_input[i] = grad_output[i] * f'(reference[i]) and write
// exactly +0 where f' is 0, whatever grad_output[i] holds.
//
// Non-finite inputs get no special treatment. ReLU and ReLU6 map NaN to 0, as the ReLU
// layer always did.
//
// Aliasing: all kernels work element by element and read an element before they write
// it, so the spans of one call may be the same memory (output == input, grad_input ==
// grad_output, grad_input == reference). Spans that overlap without being identical are
// not supported. A typed tensor can be processed in place when both views have the same
// data type.
//
// No kernel allocates. The typed kernels keep a small fixed buffer on the stack.
//
// All arithmetic of this module is compiled into the runtime library (activations.cpp);
// this header contains none. The results therefore follow the floating-point options of
// the library (EDGEIST_DETERMINISTIC_MATH: no contraction, no fast-math) and not those of
// the including translation unit. Sigmoid and Tanh use the runtime's exp and tanh
// (edgeist/runtime/math.hpp), as Softmax and the losses do, which give the same bits on
// every platform; the C library's would not.

#include <cstddef>
#include <cstdint>
#include <string_view>

#include "edgeist/runtime/numeric.hpp"
#include "edgeist/runtime/span.hpp"
#include "edgeist/runtime/status.hpp"

namespace edgeist {

// The numeric values are part of the model format (fused `activation` fields); never renumber.
enum class ActivationKind : std::uint8_t {
    None = 0,
    ReLU = 1,
    ReLU6 = 2,
    Sigmoid = 3,
    Tanh = 4,
    HardSigmoid = 5,
    HardSwish = 6,
};

[[nodiscard]] constexpr auto activation_kind_name(ActivationKind kind) noexcept -> std::string_view
{
    switch (kind) {
    case ActivationKind::None:
        return "None";
    case ActivationKind::ReLU:
        return "ReLU";
    case ActivationKind::ReLU6:
        return "ReLU6";
    case ActivationKind::Sigmoid:
        return "Sigmoid";
    case ActivationKind::Tanh:
        return "Tanh";
    case ActivationKind::HardSigmoid:
        return "HardSigmoid";
    case ActivationKind::HardSwish:
        return "HardSwish";
    }
    return "Unknown";
}

// Converts a raw byte (for example a model-format field) into an ActivationKind.
// Returns false and leaves `kind` untouched when the value is not defined.
[[nodiscard]] constexpr auto known_activation_kind(std::uint8_t raw, ActivationKind& kind) noexcept -> bool
{
    switch (static_cast<ActivationKind>(raw)) {
    case ActivationKind::None:
    case ActivationKind::ReLU:
    case ActivationKind::ReLU6:
    case ActivationKind::Sigmoid:
    case ActivationKind::Tanh:
    case ActivationKind::HardSigmoid:
    case ActivationKind::HardSwish:
        kind = static_cast<ActivationKind>(raw);
        return true;
    }
    return false;
}

// True when the derivative kernels of `kind` need the function's input as reference.
// For every other kind the reference is the function's output.
[[nodiscard]] constexpr auto activation_derivative_needs_input(ActivationKind kind) noexcept -> bool
{
    return kind == ActivationKind::HardSwish;
}

namespace activations {

    // --- Scalar helpers -----------------------------------------------------------

    [[nodiscard]] auto relu(float x) noexcept -> float;
    [[nodiscard]] auto relu6(float x) noexcept -> float;
    [[nodiscard]] auto sigmoid(float x) noexcept -> float;
    [[nodiscard]] auto tanh(float x) noexcept -> float;
    [[nodiscard]] auto hard_sigmoid(float x) noexcept -> float;
    [[nodiscard]] auto hard_swish(float x) noexcept -> float;

    // f'(x), computed from the output y = f(x) (hard_swish_derivative: from the input x).
    [[nodiscard]] auto relu_derivative(float y) noexcept -> float;
    [[nodiscard]] auto relu6_derivative(float y) noexcept -> float;
    [[nodiscard]] auto sigmoid_derivative(float y) noexcept -> float;
    [[nodiscard]] auto tanh_derivative(float y) noexcept -> float;
    [[nodiscard]] auto hard_sigmoid_derivative(float y) noexcept -> float;
    [[nodiscard]] auto hard_swish_derivative(float x) noexcept -> float;

    // Dispatch on the kind. `reference` is the output, or the input when
    // activation_derivative_needs_input(kind). A value that is not an ActivationKind is
    // treated like None; check untrusted values with known_activation_kind first.
    [[nodiscard]] auto value(ActivationKind kind, float x) noexcept -> float;
    [[nodiscard]] auto derivative(ActivationKind kind, float reference) noexcept -> float;

    // --- float32 span kernels -------------------------------------------------------
    //
    // Value kernels write output[i] = f(input[i]) for every element of `input`.
    // Gradient kernels write grad_input[i] = grad_output[i] * f'(reference[i]) for every
    // element of the reference (the first argument, named after what it has to hold).
    // The other spans must be at least as long (BufferTooSmall otherwise); a null span
    // with a non-zero element count is a NullPointer error. An empty input is not an error.

    [[nodiscard]] auto relu(ConstSpan<float> input, Span<float> output) noexcept -> Status;
    [[nodiscard]] auto relu6(ConstSpan<float> input, Span<float> output) noexcept -> Status;
    [[nodiscard]] auto sigmoid(ConstSpan<float> input, Span<float> output) noexcept -> Status;
    [[nodiscard]] auto tanh(ConstSpan<float> input, Span<float> output) noexcept -> Status;
    [[nodiscard]] auto hard_sigmoid(ConstSpan<float> input, Span<float> output) noexcept -> Status;
    [[nodiscard]] auto hard_swish(ConstSpan<float> input, Span<float> output) noexcept -> Status;

    [[nodiscard]] auto relu_derivative(ConstSpan<float> output, ConstSpan<float> grad_output, Span<float> grad_input) noexcept -> Status;
    [[nodiscard]] auto relu6_derivative(ConstSpan<float> output, ConstSpan<float> grad_output, Span<float> grad_input) noexcept -> Status;
    [[nodiscard]] auto sigmoid_derivative(ConstSpan<float> output, ConstSpan<float> grad_output, Span<float> grad_input) noexcept -> Status;
    [[nodiscard]] auto tanh_derivative(ConstSpan<float> output, ConstSpan<float> grad_output, Span<float> grad_input) noexcept -> Status;
    [[nodiscard]] auto hard_sigmoid_derivative(ConstSpan<float> output, ConstSpan<float> grad_output, Span<float> grad_input) noexcept -> Status;
    [[nodiscard]] auto hard_swish_derivative(ConstSpan<float> input, ConstSpan<float> grad_output, Span<float> grad_input) noexcept -> Status;

    // The same kernels selected by kind. None copies the values or gradients unchanged.
    // InvalidArgument for a value that is not an ActivationKind.
    [[nodiscard]] auto apply(ActivationKind kind, ConstSpan<float> input, Span<float> output) noexcept -> Status;
    [[nodiscard]] auto apply_derivative(ActivationKind kind, ConstSpan<float> reference, ConstSpan<float> grad_output,
        Span<float> grad_input) noexcept -> Status;

    // --- Typed tensor kernels (fp32, fp16, int8) --------------------------------------
    //
    // Elements are decoded to float32, passed through the float kernels above and encoded
    // again, exactly as read_typed_value/write_typed_value would do. int8 tensors with
    // equal input and output scale take an integer path for ReLU and ReLU6 that produces
    // the same values.

    // output[i] = f(input[i]). ShapeMismatch unless both views have the same element count.
    [[nodiscard]] auto apply(ActivationKind kind, ConstTypedTensorView input, MutableTypedTensorView output) noexcept -> Status;

    // grad_input[i] = grad_output[i] * f'(reference[i]) with a typed reference: the stored
    // output of the function, or its input when activation_derivative_needs_input(kind).
    [[nodiscard]] auto apply_derivative(ActivationKind kind, ConstTypedTensorView reference, ConstSpan<float> grad_output,
        Span<float> grad_input) noexcept -> Status;

    // Same, for callers that kept the function's *input*, whatever the kind: where the
    // derivative needs the output, it is recomputed as f(input) in float32 first.
    [[nodiscard]] auto apply_derivative_from_input(ActivationKind kind, ConstTypedTensorView input, ConstSpan<float> grad_output,
        Span<float> grad_input) noexcept -> Status;

} // namespace activations

} // namespace edgeist
