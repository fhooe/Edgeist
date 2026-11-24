# Activation functions

One module implements the activation functions of the runtime. The standalone activation
layers, the fused activations of `Linear`, `Conv2d` and `Add`, the gates of `LSTM` and
`GRU` and the sigmoid of the binary cross-entropy loss all call it, so a function has one
definition, one derivative and one convention at its kinks wherever it appears.

Code: `runtime/include/edgeist/runtime/activations.hpp` (the interface, with the
conventions in its header comment), `runtime/src/activations.cpp`,
`runtime/include/edgeist/runtime/layers/activation_layer.hpp` (the standalone layer).
Tests: `tests/test_activations.cpp`, `tests/test_fused_activation.cpp`. Golden model:
`tools/golden_activations.py`, `tools/golden_fused_activation.py`,
`tools/golden_sigmoid_bce.py`.

## 1. Functions

`ActivationKind` numbers the functions. The numbers are part of the model format (the
`activation` field of a layer header, [`file_format.md`](file_format.md), section 4) and
never change.

| `ActivationKind` | Value | `f(x)` | `f'` | Standalone layer id |
| --- | ---: | --- | --- | ---: |
| `None` | 0 | `x` | 1 | – |
| `ReLU` | 1 | `max(0, x)` | 1 for `y > 0`, else 0 | 6 |
| `ReLU6` | 2 | `min(max(0, x), 6)` | 1 for `0 < y < 6`, else 0 | 12 |
| `Sigmoid` | 3 | `1 / (1 + exp(-x))` | `y * (1 - y)` | 13 |
| `Tanh` | 4 | `tanh(x)` | `1 - y * y` | 14 |
| `HardSigmoid` | 5 | `ReLU6(x + 3) / 6` | 1/6 for `0 < y < 1`, else 0 | 15 |
| `HardSwish` | 6 | `x * ReLU6(x + 3) / 6` | 0 for `x < -3`; `x / 3 + 1/2` for `-3 <= x <= 3`; 1 for `x > 3` | 16 |

`y` is the output `f(x)`. These are the definitions of PyTorch (`nn.ReLU6`, `nn.Hardsigmoid`,
`nn.Hardswish`).

- **The derivative is computed from the output** for every function except `HardSwish`.
  `HardSwish` is not monotonic, so its output does not determine its slope; its derivative
  needs the input (`activation_derivative_needs_input()`).
- **At the kinks** `ReLU` (at 0), `ReLU6` (at 0 and 6) and `HardSigmoid` (at -3 and 3) take
  the derivative of the flat side, 0. `HardSwish` uses its middle branch on the closed
  interval: `f'(-3) = -1/2`, `f'(3) = 3/2`. The first three follow the computed output: a
  `HardSigmoid` input so close to 3 that `x + 3` rounds to 6 has the output 1 and the
  derivative 0.
- **`Sigmoid`** is evaluated as `1 / (1 + exp(-x))` for `x >= 0` and as
  `exp(x) / (1 + exp(x))` for `x < 0`: `exp` is only called with a non-positive argument
  and cannot overflow.
- A gradient kernel writes exactly `+0` where the derivative is 0, whatever the incoming
  gradient holds.
- Inputs that are not finite get no special treatment. `ReLU` and `ReLU6` map NaN to 0.

All arithmetic is float32 and is compiled into the runtime library, so it follows the
floating-point options of the library (`EDGEIST_DETERMINISTIC_MATH`: no contraction, no
fast-math) and not those of the caller. `Sigmoid` and `Tanh` call the runtime's own `exp` and
`tanh` (`math.hpp`, since 2026-11-23), as `Softmax` and the losses do: they give the same bits
on every platform, which the functions of the C libraries did not
([`testing.md`](testing.md), section 7). Everything else is exact arithmetic on float32
values and gives the same bits everywhere.

## 2. Interface

`edgeist::activations` offers each function on three levels:

- **Scalars**: `relu(x)`, `sigmoid(x)`, ..., `relu_derivative(y)`, ...,
  `hard_swish_derivative(x)`, and `value(kind, x)`, `derivative(kind, reference)`.
- **float32 spans**: `apply(kind, input, output)` and
  `apply_derivative(kind, reference, grad_output, grad_input)`, which computes
  `grad_input[i] = grad_output[i] * f'(reference[i])`. The reference is the output of the
  function, or its input for `HardSwish`.
- **Typed tensors** (fp32, fp16, int8): `apply(kind, input_view, output_view)` and
  `apply_derivative(kind, reference_view, grad_output, grad_input)`. Elements are decoded
  to float32, passed through the float kernel and encoded again.
  `apply_derivative_from_input()` is for a caller that kept the input of the function,
  whatever the kind: where the derivative needs the output, `f(input)` is recomputed in
  float32.

Kernels work element by element and read an element before they write it: the spans of a
call may be the same memory, but must not overlap partly. No kernel allocates. Errors are
`BufferTooSmall`, `NullPointer`, `ShapeMismatch` (typed views of different element counts)
and `InvalidArgument` (a value that is not an `ActivationKind`).

## 3. Standalone layers

The layers `ReLU`, `ReLU6`, `Sigmoid`, `Tanh`, `HardSigmoid` and `HardSwish` have the
unary header of the model format (24 bytes in layout 3) and no parameters. Input and
output are tensors in the execution type of the runtime.

- **fp32 and fp16**: the function of the decoded value, rounded to the tensor type.
- **int8**: the function of the real value `(q - zeroPoint) * scale`, quantised with the
  scale and zero point of the output tensor. `ReLU` and `ReLU6` whose input and output
  share scale and zero point stay on the integer grid (`max(q, zeroPoint)`, for `ReLU6`
  also `min(., quantize(6))`), which gives the same stored values
  ([`quantisation.md`](quantisation.md), section 1.5).
- **Backward**: `ModelRuntime` saves the input of every layer that the backward pass runs
  through. `ActivationLayer::backward` recomputes `f(input)` in float32 where the
  derivative is defined on the output. A standalone `HardSwish` is therefore trainable.

## 4. Fused activations

`Linear`, `Conv2d` and `Add` have an `activation` field in layout 3. In layout 2 it is
implied to be `None`.

- The function is applied to the **float32 result of the layer, before the result is
  written in the type of the tensor**. In fp32 this is bit for bit the standalone layer
  directly behind the layer. In fp16 and int8 it is not: the value between the layer and
  the function is not rounded to the tensor type. A fused activation is more accurate and
  saves a tensor.
- **Backward**: a layer with a fused activation keeps its stored output and nothing else.
  The gradient is multiplied by the derivative computed from that output.
- **Fused `HardSwish` cannot be trained through**, because its derivative needs the value
  before the function. `ModelRuntime::init` returns `UnsupportedLayer` when the planned
  backward pass (`plan_backward`) runs through a layer with a fused `HardSwish`: always in
  `FullTraining`, in `LastLayerTraining` and `FrozenLayerTraining` only when the layer lies
  at or behind the first trained layer. Inference executes it, and a classifier behind
  fused `HardSwish` layers can be retrained (MobileNetV3-Small). The exporter fuses
  `HardSwish` only into layers that no gradient reaches (`--fuse_hardswish frozen`, the
  default); a model whose layers in front of a `HardSwish` are to be trained on the device
  needs `--fuse_hardswish never` ([`exporter.md`](exporter.md), section 4).
- A final layer with a fused `Sigmoid` counts as a model that ends in a sigmoid for
  `LossKind::SigmoidBinaryCrossEntropy` ([`on_device_training.md`](on_device_training.md),
  "Loss functions").

## 5. Other users

- **Recurrent gates** ([`recurrent_layers.md`](recurrent_layers.md)): `sigmoid` and `tanh`
  of this module, always in float32.
- **Sigmoid binary cross-entropy** (`losses.cpp`): the gradient `(sigmoid(z) - t) / n`
  uses the shared sigmoid.
- **Exporter**: the numpy executor of `nmcm` implements the same definitions; the
  cross-check (`tests/test_exporter_crosscheck.cpp`) executes models with all six fused
  kinds in the runtime and compares every layer output.

## 6. Tests

`tools/golden_activations.py` computes values and gradients of all functions at ordinary
points, at the kinks and next to them, typed kernels in fp16 and int8, layers in whole
models, and training runs through every function with SGD and Adam (cases `act_*`).
`tools/golden_fused_activation.py` does the same for fused activations in `Linear` and
`Conv2d` (cases `fused_*`), `tools/golden_sigmoid_bce.py` for the loss on models that end
in a sigmoid (cases `bce_*`, `sigmoid_bce_probabilities`). `tests/test_activations.cpp`
and `tests/test_fused_activation.cpp` compare the kernels, the layers and the runtime with
these cases. They also check the derivatives against central differences, the kernels in
place, the argument errors, the int8 integer paths against the float path, that inference
and training with a fused activation in fp32 equal the standalone layer bit for bit, that
a fused `HardSwish` is refused for training, and models with activation layers at
partition boundaries.
