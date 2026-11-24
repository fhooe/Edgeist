# Convolution: depthwise, pointwise and grouped

MobileNet consists almost entirely of depthwise 3x3 and pointwise 1x1
convolutions. Edgeist has no layer types for them: both are parameter
combinations of `Conv2d`, and `Conv2DLayer` chooses a loop for them from its
parameters. This document describes how they are expressed, which loop runs
when, what is guaranteed about the results, the matrix kernels that `Linear`
shares with the recurrent layers, and what was measured.

Sources: `runtime/src/layers/conv2d_layer.cpp`, `linear_layer.cpp`,
`kernels.cpp`, `typed_access.hpp`; headers under
`runtime/include/edgeist/runtime/layers/`. Tests: `tests/test_conv_groups.cpp`,
`tests/test_matrix_kernels.cpp`. Golden model: `tools/golden_conv_groups.py`.

Related pages: [`quantisation.md`](quantisation.md) (int8 with scales from the model),
[`activations.md`](activations.md) (fused activations),
[`recurrent_layers.md`](recurrent_layers.md) (the other user of the matrix kernels),
[`memory_budget.md`](memory_budget.md) (a MobileNetV1 on the board); index:
[`README.md`](README.md).

## 1. How a convolution is described

`Conv2DParams` (and the `Conv2d` layer header, see `doc/file_format.md`) holds
the channel counts, the input and output size, kernel, padding, stride and
dilation per direction, `groups`, and the fused activation.

`groups` splits the channels into that many independent convolutions. With
`cin_g = channels_in / groups` and `cout_g = channels_out / groups`, output
channel `oc` belongs to group `oc / cout_g` and reads the input channels
`group * cin_g .. group * cin_g + cin_g - 1`. Both channel counts must be
multiples of `groups`. The weight block holds
`channels_out x cin_g x kernel_h x kernel_w` values in that order, the bias
block `channels_out` values. This is the layout of PyTorch's
`nn.Conv2d(..., groups=g)`, so an exporter copies the tensors unchanged.

| Convolution | Parameters | PyTorch |
| --- | --- | --- |
| depthwise 3x3 | `groups = channels_in = channels_out`, kernel 3, padding 1 | `nn.Conv2d(c, c, 3, padding=1, groups=c)` |
| depthwise with channel multiplier m | `groups = channels_in`, `channels_out = m * channels_in` | `nn.Conv2d(c, m * c, 3, padding=1, groups=c)` |
| pointwise | kernel 1, padding 0 | `nn.Conv2d(cin, cout, 1)` |
| grouped | `1 < groups < channels_in` | `nn.Conv2d(cin, cout, k, groups=g)` |

`groups` has 8 bits in model-format layout 2 and 16 bits in layout 3; the
golden cases include 260 and 300 groups.

The value of an output element is

```
bias[oc] + sum over icg, ky, kx of x[group * cin_g + icg][oy * stride + ky * dilation - pad][ox * ...] * w[oc][icg][ky][kx]
```

where positions outside the input contribute nothing. The sum starts from the
bias and runs with `icg` outermost and `kx` innermost. The fused activation
(`Conv2DParams::activation`) is applied to this float value before it is stored
in the type of the output tensor (plan section 4).

An output size that is not what the usual formula gives is not an error of the
layer: rows and columns that reach beyond the input see fewer taps, like those
at the padded border.

## 2. Which loop runs

`Conv2DLayer::path(params)` returns the path that `forward` and `backward`
take. The rules, in this order:

| Path | Condition |
| --- | --- |
| `Pointwise` | kernel 1x1, padding 0 in both directions, at least one input channel, and every output position inside the input: `(output - 1) * stride < input` for height and width. Any `groups`, any stride; the dilation has no meaning for a 1x1 kernel. |
| `Depthwise` | not pointwise, and `channels_in == groups` (one input channel per group). Any channel multiplier, kernel, padding, stride and dilation. A plain convolution of a single input channel (`channels_in == groups == 1`) is of this kind, too. |
| `Generic` | everything else, including a 1x1 kernel with padding or with an output that reaches beyond the input, and parameters that the layer rejects. |

A 1x1 depthwise convolution is pointwise. The paths differ in speed only; all
three compute the same bits.

Independently of the path, the element types decide which copy of the loop
runs:

| Tensors | Loop |
| --- | --- |
| input, weights and output fp32 | float accumulation, elements read as float32 |
| input, weights and output fp16 | float accumulation, elements decoded from fp16 |
| input, weights and output int8 | int32 accumulation of `x_q * w_q`, one conversion per output element (section 4) |
| any other combination | float accumulation of the decoded values on the generic path, with the type looked at per element |

The bias may have any type in all four cases; it is read once per output
channel. The backward pass makes the same distinction for the types of input
and weights (int8 values enter the gradients as `q * scale`).

`ModelRuntime` always passes input, weights and output in the execution type,
so it uses one of the first three rows. The last row keeps direct callers
working, for example a float32 output of int8 tensors.

What a path does:

- **All paths** validate the tensor views once and then read through raw
  pointers (`typed_access.hpp`), without the per-element validation of
  `read_typed_value()`/`write_typed_value()`. The data need not be aligned:
  parameter blocks sit at arbitrary offsets of a model image.
- **Generic and depthwise** compute, per output row and per output column, the
  range of kernel indices that lie inside the input. Outputs in the interior
  (the whole kernel inside the input) take that range without a search; only
  border outputs walk along the kernel. No tap is tested individually. A kernel
  row is then one run of multiply-adds; the three-element row of a 3x3 kernel
  has no loop.
- **Depthwise** has no loop over input channels: one channel plane and one
  kernel slice per output channel. The outputs of a row that see the whole
  width of the kernel are formed eight at a time, like the pointwise ones below
  (`kDepthwiseTile`); the border columns one by one.
- **Pointwise** has no kernel loops and no ranges: one run over the input
  channels of the group, for **eight neighbouring output elements of a row at
  once** (`run_tile()`, `kPointwiseTile`), the rest of a row one element at a
  time with four taps per loop pass. Each of the eight has its own sum, formed
  in the order of section 3 (input channels ascending, starting with the bias),
  so the bits are those of one element at a time; what changes is the memory
  traffic and the waiting. One element alone reads one value per input channel
  plane, a channel plane apart (50 KB in the 112 x 112 layers of MobileNetV2),
  and every addition waits for the one before it; the tile reads each weight
  once for eight elements and the eight inputs of a channel next to each other
  (one cache line of the ARM1176), and its eight sums do not wait for each
  other (the floating-point adder of the ARM1176 of the Raspberry Pi Zero W
  takes 8 cycles).

The small functions of the inner loops are forced inline
(`EDGEIST_LAYER_INLINE`: `always_inline` for GCC and Clang, `__forceinline`
for MSVC, plain `inline` elsewhere). The firmware is built for size, and at
`-Os` a compiler would otherwise call a function per kernel row.

## 3. The bit-identity guarantee

Before the fast paths, `Conv2d` and `Linear` were one generic loop each that
read and wrote every element through `read_typed_value()` and
`write_typed_value()`. `tests/reference_layers.hpp` keeps these loops as they
were. The guarantee is:

> For the same arguments, `Conv2DLayer::forward`, `Conv2DLayer::backward`,
> `LinearLayer::forward` and `LinearLayer::backward` return the same `Status`
> and write the same bytes as the reference loops: in fp32, fp16 and int8, in
> mixed types, with and without a fused activation, with `accumulate` on and
> off and with `compute_parameter_gradients` on and off.

It holds because the order of the floating-point operations is unchanged: a
sum starts from the same value and adds the same products one after the other,
and every element of a gradient receives its contributions in the same order.
The paths only find the operands differently. The runtime must be built with
`EDGEIST_DETERMINISTIC_MATH` (no contraction, no fast-math), which is the
default.

It holds on two cores as well. On a board with a second core
(`edgeist/runtime/parallel.hpp`) the forward pass of `Conv2d` is split by
output channel, `matvec` and `rank1_accumulate` by row and
`matvec_transposed` by column; each channel, row or column is formed by one
core in the order above. The backward pass of `Conv2d` is not split: the
input gradient receives the contributions of all output channels of a group
in channel order, which a split by output channel would change. CTest runs
the tests of this section a second and a third time with an executor that
takes the chunks in reverse order and with a second thread
([`testing.md`](testing.md)).

What the tests compare, bit for bit (`tests/test_conv_groups.cpp`):

- 1500 random convolutions forward and 1200 backward: depthwise with and
  without multiplier, pointwise with up to 11 channels per group, grouped,
  plain; different kernels, paddings, strides and dilations per direction; 1x1
  inputs and kernels; kernels larger than the padded input; output sizes that
  differ from the formula; every fused activation; data at odd addresses;
- the shapes of the golden model and 27 special ones (all taps outside the
  input, strides, dilations and paddings far beyond the input, empty tensors)
  in every type and with every flag;
- every one of the 65536 fp16 bit patterns as an input element and as a weight;
- the int8 output of a layer against `quantize_int8()` of its float result, for
  values on and next to every rounding and clamping boundary, arbitrary float
  bit patterns and eight output scales;
- 600 random `Linear` layers forward and backward, and invalid arguments for
  both layers.

Limits of the guarantee:

- It is about finite values. A NaN stays a NaN, but which of two NaN operands
  gives its payload is not specified.
- The reference computed tap positions in `int`. The paths compute them in 64
  bits. The two agree whenever `(output - 1) * stride + (kernel - 1) * dilation`
  and the padding are below 2^31; beyond that the reference overflowed, and the
  paths skip the taps that are mathematically outside the input.
- The tensors and spans of a call must not overlap (this was never supported).

## 4. int8

With int8 input, weights and output the taps are accumulated in `int32`
(`Int8Forward::taps` and `run` for `Conv2d`, `int8_row_sum` for `Linear`; these
are the only places where int8 values are multiplied). The accumulator becomes
an output value in exactly one function per layer type:

```
conv_int8_output(rescale, out_channel, bias_value, acc_q)      conv2d_layer.cpp
linear_int8_output(rescale, out, bias_value, acc_q)            linear_layer.cpp
```

Both compute `acc_q * input_scale * weight_scale` plus the bias in float32,
apply the fused activation, and call
`quantize_int8(value, output_scale, output_zero_point)`. `Int8Rescale`
(`typed_access.hpp`) holds what they need: the scales and zero points of the
input and output views, and the weight scales, where
`weight_scale_of(out_channel)` is the scale of the weight view or, for a layer
with weight scales of its own, the one of the layer or of the channel. A tap
is `(x_q - input_zero_point) * w_q`. The bias of a channel is read once with
`detail::load_element(bias, channel)`, whatever its type. A model without
quantisation parameters has the zero points 0 and one weight scale, and
computes the bits it always did. The sum is an `int32`; a convolution with more
taps per output element than `int32` can hold in the worst case (65793, or
131071 with the input zero point 0) runs the generic loop with an `int64` sum,
and `Linear` collects blocks of 32768 taps in `int64`. `doc/quantisation.md`
describes the semantics.

The conversion keeps the float rescale of the plan (decision 4): two
multiplications and an addition, the call of the fused activation, and
`quantize_int8()` with its division and rounding, once per output element. On
the host this is most of the time of an int8 layer with few taps per output
element. In an experiment that replaced the conversion by a cast (wrong
results, only to see its share), the depthwise 3x3 layer with 8 channels at
48x48 went from 0.35 ms to 0.12 ms, the pointwise layer 8 -> 16 from 0.67 ms to
0.18 ms, and the pointwise layers 64 -> 64 and 128 -> 128 from 0.40 ms and
0.30 ms to 0.21 ms each. A second experiment replaced `std::round` by an exact
rounding with a truncation, in place and without the call; it changed nothing
measurable on the host and was dropped, so that `quantize_int8()` stays the
one definition of the rounding.

## 5. Shared matrix kernels

`edgeist/runtime/layers/kernels.hpp` declares the kernels of a layer with a
dense weight matrix. `W` is `rows x cols`, row major, in a typed tensor (fp32,
fp16 or int8, an int8 element counting as `q * scale`); results are float32.

```cpp
namespace edgeist::layers::kernels {
// y[r] = b[r] + sum over c of x[c] * W[r][c]
Status matvec(ConstTypedTensorView weights, ConstTypedTensorView bias, ConstSpan<float> x, Span<float> y, size_t rows, size_t cols);
Status matvec(ConstTypedTensorView weights, ConstTypedTensorView bias, ConstTypedTensorView x, Span<float> y, size_t rows, size_t cols);
// y[r] = y[r] + sum over c of x[c] * W[r][c]
Status matvec_accumulate(ConstTypedTensorView weights, ConstSpan<float> x, Span<float> y, size_t rows, size_t cols);
Status matvec_accumulate(ConstTypedTensorView weights, ConstTypedTensorView x, Span<float> y, size_t rows, size_t cols);
// out[c] = sum over r of g[r] * W[r][c]            (W^T g)
Status matvec_transposed(ConstTypedTensorView weights, ConstSpan<float> g, Span<float> out, size_t rows, size_t cols, bool accumulate);
// gradient[r * cols + c] += g[r] * x[c]            (G += g x^T)
Status rank1_accumulate(ConstSpan<float> g, ConstSpan<float> x, Span<float> gradient, size_t rows, size_t cols);
Status rank1_accumulate(ConstSpan<float> g, ConstTypedTensorView x, Span<float> gradient, size_t rows, size_t cols);
}
```

(All are `[[nodiscard]]`, `noexcept` and return by trailing type in the
header.) The contracts, stated in full in the header:

- **Sizes** come from `rows` and `cols`; the `elements` fields of the views are
  ignored, and spans may be longer than needed. Zero rows or columns are not an
  error.
- **Order.** A sum is formed left to right in float32, one operation at a
  time: `matvec` starts from `b[r]` and adds `x[c] * W[r][c]` for ascending
  `c`; `matvec_accumulate` starts from the value in `y[r]`;
  `matvec_transposed` adds `g[r] * W[r][c]` for ascending `r`, starting from +0
  or, with `accumulate`, from the value in `out[c]`.
- **Aliasing.** The output span must not overlap an input of the same call.
  Inputs may overlap each other.
- **Errors.** `BufferTooSmall`, `NullPointer`, `OutOfBounds` (for
  `rows * cols`), and the status of `validate_typed_tensor()`. Nothing is
  written when an error is returned.

`LinearLayer` is built from them: its float forward pass is `matvec` on blocks
of 32 rows, whose sums get the fused activation and are stored in the output
type; its backward pass is `rank1_accumulate` for the weight gradient and
`matvec_transposed` for the input gradient. A recurrent gate is `matvec` for
`W_ih x + b_ih` with the input in the tensor type, followed by
`matvec_accumulate` for `W_hh h` with the state in float32
(`test_two_products_into_one_sum`).

## 6. Measurements on the host

`edgeist_conv_bench` (`tests/bench/bench_conv.cpp`) times the kernels against
the reference loops and checks that both produce the same bytes. It is built
with the tests and is not a CTest test.

```
cmake --preset host-release
cmake --build --preset host-release --target edgeist_conv_bench
build/host-release/tests/edgeist_conv_bench          # forward, fp32 and int8
build/host-release/tests/edgeist_conv_bench --all    # also fp16, backward, Linear
```

**These are numbers of the development machine, not of the microcontroller.**
They were taken in a shared two-core virtual machine (Intel Xeon at 2.1 GHz,
g++ 13.3, `-O3`, x86-64 without extensions beyond SSE2), as the best of five
batches per row; repeated runs differ by about 10 %. The layers are those of
MobileNetV1 with width multiplier 0.25 for a 96x96 RGB input, each with a fused
ReLU6. Times are milliseconds per call.

Forward:

| Layer | Path | Type | Old | New | Old / new |
| --- | --- | --- | ---: | ---: | ---: |
| conv 3x3 stride 2, 3 -> 8, 96 -> 48 | generic | fp32 | 5.07 | 0.479 | 10.6 |
| | | int8 | 2.80 | 0.598 | 4.7 |
| depthwise 3x3, 8 channels, 48x48 | depthwise | fp32 | 1.89 | 0.235 | 8.0 |
| | | int8 | 1.32 | 0.352 | 3.7 |
| pointwise 8 -> 16, 48x48 | pointwise | fp32 | 3.91 | 0.431 | 9.1 |
| | | int8 | 2.83 | 0.669 | 4.2 |
| depthwise 3x3 stride 2, 16 channels, 48 -> 24 | depthwise | fp32 | 1.00 | 0.129 | 7.8 |
| | | int8 | 0.731 | 0.192 | 3.8 |
| depthwise 3x3, 64 channels, 12x12 | depthwise | fp32 | 0.970 | 0.146 | 6.7 |
| | | int8 | 0.676 | 0.183 | 3.7 |
| pointwise 64 -> 64, 12x12 | pointwise | fp32 | 6.37 | 0.380 | 16.8 |
| | | int8 | 3.52 | 0.404 | 8.7 |
| depthwise 3x3, 128 channels, 6x6 | depthwise | fp32 | 0.468 | 0.0666 | 7.0 |
| | | int8 | 0.307 | 0.0923 | 3.3 |
| pointwise 128 -> 128, 6x6 | pointwise | fp32 | 6.62 | 0.369 | 17.9 |
| | | int8 | 3.23 | 0.301 | 10.7 |

With `--all`, from the same run: fp16 forward is 3.6 to 4.8 times faster on
these layers; the backward pass with parameter gradients 3.1 to 3.6 times
(depthwise and the first convolution) and 11 to 23 times (pointwise) in fp32,
3.9 to 8.5 times in int8; `Linear` 256 -> 10 is 46 times faster forward in
fp32, 10 times in fp16, unchanged in int8 (its integer loop existed already),
and 16 times faster backward in fp32 and int8.

How to read them:

- The old int8 loop already multiplied raw `int8` values; it only paid for the
  index functions, the bounds test per tap and the bias read per element.
  Its gain is therefore smaller than that of the float loops, which called
  `read_typed_value()` twice per tap.
- fp32 is limited by the chain of float additions that the fixed order of the
  sum requires; the host cannot vectorise it, and neither path tries.
- On a Cortex-M33 the relations differ: a function call and the validation
  that the old loop paid per tap are relatively more expensive there, the
  per-element conversion of int8 (a float division and a rounding) too, and
  there is no out-of-order execution that hides loop overhead. The loops of
  this page have not been timed one by one on a board; whole models have
  ([`../boards/README.md`](../boards/README.md) and the READMEs of the boards:
  a MobileNetV1 0.25 at 32 x 32 takes 23.0 ms per sample on the Cortex-M33 of
  the NUCLEO-H563ZI and 7.4 ms on the Cortex-M55 of the NUCLEO-N657X0-Q).

Code size. The three source files were compiled for the Cortex-M33 with
clang 18 (`--target=arm-none-eabi -mcpu=cortex-m33 -mfpu=fpv5-sp-d16
-mfloat-abi=hard`, with the host's C++ headers; objects only, not linked, not
run), because no `arm-none-eabi-gcc` was at hand when this was measured (the
sizes of whole firmware images built with it since: [`stm32h563zi.md`](stm32h563zi.md)):

| Object, `.text` bytes | Before, `-Os` | After, `-Os` | Before, `-Oz` | After, `-Oz` |
| --- | ---: | ---: | ---: | ---: |
| `conv2d_layer.cpp` | 2638 | 19586 | 2464 | 15522 |
| `linear_layer.cpp` | 1616 | 1852 | 1532 | 1858 |
| `kernels.cpp` | – | 3764 | – | 3438 |

The loops cost about 20 KiB of flash at `-Os` and 16 KiB at `-Oz`. Of the
`Conv2d` object at `-Os`, forward is about 9.6 KiB and backward about 7.9 KiB
(ten loop nests each: three paths times three types, plus the mixed-type
loop). An inference-only firmware that is linked with `--gc-sections` does not
contain the backward pass.

## 7. What is not done

- **No SIMD**, no intrinsics, no CMSIS-NN or CMSIS-DSP. The source is portable
  C++20 and is the same for the host and the board.
- **No integer-only requantisation.** int8 layers keep the float rescale after
  the integer accumulation (plan, decision 4), and the conversion of an output
  element is as expensive as before (section 4). It is the largest remaining
  cost of int8 depthwise layers. The quantisation work package added zero
  points and per-channel scales to that function and left its arithmetic as it
  was (`doc/quantisation.md`, section 6).
- **No different order of summation**, hence no im2col and no reordering of
  the input for pointwise convolution, whose input channels lie one channel
  plane apart in memory. The tiles of section 2 block over output elements
  only: each element keeps its order.
- **The backward pass on one core.** Section 3: a split that keeps the order
  would need a second loop nest by input channel for the input gradient.
- **fp16** decodes two fp16 values per tap (in place for zeros and normal
  numbers, through `float16_bits_to_float32()` for the rest) and converts every
  output element with `float32_to_float16_bits()`; weights are not decoded once
  per channel.
- **`ModelRuntime`** has a loop of its own for the input gradient of a `Linear`
  layer that is not trained (`backward_impl` in `model_runtime.cpp`, which
  belonged to another work package). `kernels::matvec_transposed(weights, g,
  out, rows, cols, false)` computes the same bits.
- **The board.** When this page was written the firmware could not be built and
  nothing ran on hardware (see the code-size note above for what was compiled).
  Since 2026-11-19 it runs on boards; the kernels' speed there is that of whole
  models, section 6.

## 8. Golden cases

`tools/golden_conv_groups.py` extends the golden model
(`tools/python_golden_model.py` computes `groups` and `dilation` in
`make_net()`, `layer_forward()` and `layer_backward()`):

| Case | Content |
| --- | --- |
| `convg_layers` | Fourteen single convolutions: depthwise 3x3 with stride 1 and 2, on a non-square input with fused ReLU6, without padding, with channel multiplier 2; pointwise, with stride 2 and fused ReLU, with two groups; grouped with 2 and 4 groups; dilation 2 with two groups and depthwise; 300 groups (depthwise) and 260 groups (two channels each). For each: inference in fp32, fp16 and int8, and the gradients with respect to input, weights and bias. |
| `convg_mobile_inference` | A MobileNetV1-style stack (3x3 stem with stride 2, twice depthwise 3x3 and pointwise 1x1, all with fused ReLU6) in fp32, fp16 and int8, and with inputs that saturate ReLU6. |
| `convg_mobile_sgd`, `_adam` | The stack with a classifier, trained for three steps. |
| `convg_grouped_sgd`, `_adam` | Grouped convolution, a channel multiplier with stride 2 and a grouped pointwise convolution, trained. |
| `convg_dilated_sgd`, `_adam` | Dilation combined with groups, trained with a regression loss. |

The fp16 and int8 cases are free of rounding ties (the runtime rounds a half
away from zero, Python to even): int8 uses the weight scale 1/63, for which a
sum never lies exactly between two integers, and fp16 uses weights `k/63` and
inputs `j/61`. The golden model forms these sums in float32 in the order of the
runtime, so the C++ tests compare them exactly. Before it prints a number, the
module checks that a grouped convolution equals the independent convolutions
of its groups and that a dilated convolution equals the one with a
zero-stuffed kernel.
