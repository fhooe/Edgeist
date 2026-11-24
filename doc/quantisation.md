# Quantisation from the model, 8-bit input, frozen parameter blocks

An int8 model can carry its own quantisation parameters: a scale and a zero point per
tensor, a weight scale per layer or per output channel, and a float32 bias. The runtime
executes such a model in int8, takes 8-bit pixels as input without a float copy
(`inference_u8`), trains the classifier head of such a model, and reads parameter blocks
that are frozen in the model image in place, so that only what is trained needs RAM.

Code: `runtime/src/numeric.cpp` (the conversions), `runtime/src/layers/typed_access.hpp`
(`Int8Rescale`, codecs), `conv2d_layer.cpp` and `linear_layer.cpp` (integer accumulation),
`runtime/src/model_runtime.cpp` (per-tensor parameters, parameter views, `inference_u8`,
updates), `runtime/src/model_requirements.cpp` (what is rejected). Golden model:
`tools/golden_quant.py`. Tests: `tests/test_quantisation.cpp`,
`tests/test_frozen_blocks.cpp`. The byte format of the fields is specified in
`doc/file_format.md` (sections 3.1, 5.2, 5.3 and 9).

Related pages: [`file_format.md`](file_format.md) (where scales and frozen blocks are
stored), [`exporter.md`](exporter.md) (calibration, `--frozen_placement`),
[`convolution.md`](convolution.md) (the int8 loops),
[`on_device_training.md`](on_device_training.md) (memory of partial training),
[`memory_budget.md`](memory_budget.md) (the numbers of section 5.2 next to the other
reference models), [`hardware_acceleration.md`](hardware_acceleration.md) (int8 `Linear` and
`Conv2d` layers of an inference in an NPU, and why its results are not these bits); index:
[`README.md`](README.md).

## 1. Semantics

### 1.1 Tensors

Tensor `0` is the model input and tensor `i + 1` the output of layer `i`
(`doc/graph_execution.md`). An int8 element `q` of tensor `t` stands for the real number

```
real = (q - zeroPoint[t]) * scale[t]
```

| Tensor | Scale | Zero point |
| --- | --- | --- |
| model input | `inputScale` of the model header | `inputZeroPoint` |
| output of layer `i` | `outputScale` of the layer's trailer | `outputZeroPoint` |
| either, when the scale is 0.0 ("not specified") | `QuantizationConfig::activation_scale` (default 1/64) | 0 |

`ModelRuntime::tensor_scale()` and `tensor_zero_point()` are the one place that looks this
up; every tensor view (`ConstTypedTensorView`, `MutableTypedTensorView`) carries `scale`
and `zero_point`. Scales and zero points describe int8 tensors only: with fp32 or fp16 as
execution type they are not looked at.

### 1.2 Weights and bias

Weights are symmetric, without a zero point: an int8 weight `q` of output channel `c`
(output row `c` of a `Linear` layer) stands for

```
real = q * weightScale[c]
```

| `weightScaleCount` | Weight scale of channel `c` |
| --- | --- |
| 0 | `QuantizationConfig::weight_scale` (default 1/64) for the whole layer, as before |
| 1 | the one scale of the layer |
| number of output channels | scale `c` |

The scales are read in place from the model image (`layers::WeightScales`: float32 values
at any address, read byte-wise); they take no RAM.

The bias has its own encoding (`biasEncoding`). A float32 bias is used as it is. An int8
bias, which is only possible without weight scales, stands for
`q * QuantizationConfig::bias_scale`, as before.

### 1.3 Rounding, zero point, saturation

```
quantize_int8(value, scale, zeroPoint)  = clamp(round(value / scale) + zeroPoint, -128, 127)
dequantize_int8(q, scale, zeroPoint)    = float(q - zeroPoint) * scale
```

- The division is a float32 division. `round` is `std::round`: to the nearest integer, an
  exact half **away from zero** (2.5 becomes 3, -2.5 becomes -3). This is the rounding the
  runtime always had.
- The zero point is added **after** the rounding. (Adding it before would round a negative
  half differently: with zero point 3, -2.5 gives -3 + 3 = 0, not round(0.5) = 1.) The
  exporter's simulation does the same.
- The result saturates at -128 and 127. A value that is not finite stands for the real
  number 0 and gives the zero point.
- Every stored value survives decoding and encoding: `quantize(dequantize(q)) == q` for
  every `q` and zero point. Layers that only move or select values therefore do not change
  them, and a tensor crosses a partition boundary as float32 without loss.
- The functions without a zero point are the ones with zero point 0, bit for bit.

### 1.4 Linear and Conv2d

With int8 input, weights and output, an output element of channel `c` is

```
acc   = sum over the taps of (x_q - zeroPoint_in) * w_q               integers
value = float(acc) * scale_in * weightScale[c] + bias[c]              float32, in this order
q     = quantize_int8(activation(value), scale_out, zeroPoint_out)
```

- A padded position of a convolution is the real number 0. It has no tap: nothing is
  added for it, whatever the zero point of the input is.
- The fused activation is applied to the float32 value; nothing is rounded in between.
- The sum is kept in `int32`. A tap is at most `max(128 + zp, 127 - zp) * 128` in
  magnitude, so `int32` holds 131071 taps with zero point 0 and 65793 taps with any zero
  point. A convolution with more taps per output element
  (`channelsIn / groups * kernelH * kernelW`) accumulates in `int64`; `Linear` sums blocks
  of 32768 taps in `int32` and collects them in `int64`. No input can overflow a sum.
- The accumulator becomes an output value in exactly one function per layer type,
  `conv_int8_output()` and `linear_int8_output()`. The three convolution paths (generic,
  depthwise, pointwise) share it and compute the same bits.
- The rescale stays in float32 (plan, decision 4); there is no integer-only
  requantisation.
- This is what the software kernels compute, on the PC and on every board, bit for bit. An
  inference may hand these two layer kinds to a hardware accelerator instead
  (`AccelerationPolicy`, off by default): NNLite on the PSOC Edge gets the same quantisation as
  an integer bias, one multiplier per channel and a clamp, and answers within one step of the
  value above, not with its bits ([`hardware_acceleration.md`](hardware_acceleration.md)).

### 1.5 The other layers

Every other layer decodes its input to real numbers, computes in float32 in a fixed order
and quantises the result with the scale and zero point of its output tensor.

| Layer | What is computed on the real values |
| --- | --- |
| `ReLU`, `ReLU6`, `Sigmoid`, `Tanh`, `HardSigmoid`, `HardSwish` | the function. `ReLU` and `ReLU6` whose input and output share scale and zero point stay on the integer grid: `max(q, zeroPoint)`, for `ReLU6` also `min(., quantize(6))`. This equals the float computation for every stored value; with different scales or zero points the float computation runs. |
| `MaxPool2d` | the maximum over the positions inside the input; a padded position never wins. With the scale and zero point of its input the layer copies the selected stored values. A window that lies in the padding altogether gives the real number 0. |
| `AdaptiveAvgPool1d`, `AdaptiveAvgPool2d` | the float32 sum of the window, row by row, divided by the number of elements |
| `Add` | `first + second`, each input decoded with its own scale and zero point; then the fused activation |
| `Flatten`, `Dropout` (inference) | the identity: a byte copy when input and output share scale and zero point, a conversion value by value otherwise. `Dropout` in training scales the kept elements by `1 / (1 - rate)`; a dropped element is the real number 0, i.e. the zero point. |
| `Softmax` | softmax of the real values (a typical output is scale 1/256 with zero point -128) |
| `BatchNorm1d`, `BatchNorm2d` | `(x - mean) / sqrt(variance + 1e-5) * gamma + beta`. The parameters are int8 with the scales of `QuantizationConfig` (gamma and mean with `weight_scale`, beta and variance with `bias_scale`); a BatchNorm layer has no weight scales of its own. An exporter folds BatchNorm into the layer in front of it instead. |

The model output and the activation trace are the decoded values of the tensors,
`(q - zeroPoint) * scale`.

### 1.6 The backward pass

Gradients are float32. Where the backward pass reads a stored int8 tensor, it reads the
real numbers: a saved layer input as `(q - zeroPoint) * scale`, a weight as
`q * weightScale[c]`, and the stored output of a layer with a fused activation, from which
the derivative of the activation is computed, with the scale and zero point of that
output.

## 2. What a model must provide

Nothing: every scale is optional, per tensor and per layer. A model without any scale is
executed exactly as before this work, bit for bit. A model may give scales for some
tensors or layers only; each of them is then used where it is given and
`QuantizationConfig` everywhere else. A model that is meant to be self-contained (what the
exporter writes with `--quantize`) gives:

- `inputScale` and `inputZeroPoint` in the model header;
- `outputScale` and `outputZeroPoint` for every layer;
- weight scales (one, or one per output channel) and a float32 bias for every `Linear`
  and `Conv2d` layer, with int8 weights.

What would have no defined meaning is rejected by `resolve_partition()`, and with it by
`ModelRuntime::init`, `MemoryPlanner::estimate` and the distributed nodes
(`require_supported_quantisation()` in `model_requirements.hpp`):

| Model | Status |
| --- | --- |
| weight scales on a layer whose weights are not stored as int8 | `UnsupportedDataEncoding` |
| weight scales together with a bias that is not float32 (an int8 bias would need a scale of its own) | `UnsupportedDataEncoding` |
| weight scales on a layer other than `Linear` and `Conv2d` (`BatchNorm`, `LSTM`, `GRU`) | `UnsupportedLayer` |
| a bias in another encoding than the weights that is not float32, or any such difference on a layer other than `Linear` and `Conv2d` | `UnsupportedDataEncoding` |
| scales of any kind (input, output or weight) in a model with `LSTM` or `GRU` layers | `UnsupportedLayer` |

A float32 bias is accepted for `Linear` and `Conv2d` with weights of any encoding, also
without weight scales. As before, the weights of every layer must be stored in the
execution type (`UnsupportedDataEncoding` otherwise): an int8 model runs with
`inference_data_type = Int8`. This now includes layers whose blocks are frozen.

## 3. `inference_u8`

```cpp
auto inference_u8(ConstSpan<std::uint8_t> input, Span<float> output) noexcept -> Status;
auto inference_u8_with_trace(ConstSpan<std::uint8_t> input, Span<float> output, ActivationTraceBuffer& trace) noexcept -> Status;
```

- Needs a runtime that owns the whole model, `inference_data_type == Int8` and a model
  with `inputScale != 0`; `InvalidArgument` otherwise (`NotInitialized` before `init`,
  `BufferTooSmall` for spans that are too short).
- Element `i` of the first activation buffer becomes
  `clamp(input[i] + inputZeroPoint, -128, 127)`, written directly: there is no float copy
  of the image. `input` holds the elements in the order of the model input (channel major:
  all values of channel 0, then channel 1, ...).
- Everything behind that is `inference()`. The result is exactly that of `inference()` on
  the float values `input[i] * inputScale`, for every input (the tests compare all pixel
  values and whole models bit for bit).

The model's input scale is therefore the real value of one pixel step, and with
`inputZeroPoint = -128` (what the exporter writes) the pixels 0 to 255 use the whole int8
range without clamping. A network that was trained on normalised images
`(pixel * s - mean[c]) / std[c]` gets this normalisation folded into its first layer by the
exporter: `w' = w / std[c]`, `b' = b - sum over the taps of w * mean[c] / std[c]`.

This fold is exact everywhere except at the border of a zero-padded first convolution with
a mean that is not 0. The original model pads the *normalised* image with 0, which is the
colour `mean`; the folded model pads the pixels with the real number 0, which is black.
The folded bias subtracts `w * mean / std` for every tap of the kernel, also for the taps
that lie in the padding and have nothing to compensate. Output positions whose window
touches the padding differ by the sum of `w * mean / std` over the padded taps; all others
are exact. The exporter refuses this fold unless told to accept the difference
(`allow_border_mismatch`); with a mean of 0, or without padding in the first layer, there
is none. A zero point cannot repair it: it is one number per tensor, the means differ per
channel, and a zero point other than -128 would clamp bright pixels.

### 3.1 `train_sample_u8`

```cpp
auto train_sample_u8(ConstSpan<std::uint8_t> input, ConstSpan<float> expected_output, float* loss_out = nullptr) noexcept -> Status;
```

The same for training, with the same contract: a runtime that owns the whole model,
`training_data_type == Int8` and a model with `inputScale != 0`; `InvalidArgument`
otherwise, `BufferTooSmall` for an input span that is too short, `DisabledFeature` for a
runtime that does not train. Pixel `i` enters the input tensor as
`clamp(input[i] + inputZeroPoint, -128, 127)`, and everything behind that is
`train_sample()`: the loss, the accumulated gradients and the update are exactly those of
`train_sample()` on the float values `input[i] * inputScale` (golden cases
`quant_train_u8_sgd` and `quant_train_u8_adam`, and the MobileNetV1 of section 5.2). The
application needs no float32 copy of a camera frame, which would be four times the frame.

## 4. Training a quantised model

Training works on the same int8 tensors (`training_data_type = Int8`), as it did for int8
models without scales:

1. The forward pass is the int8 inference; the loss and its gradient are float32, taken
   on the decoded model output.
2. Every gradient that a layer stores or passes on is rounded to
   `QuantizationConfig::gradient_scale` (default 1/64) and clamped like an int8 value,
   i.e. to multiples of 1/64 between -2 and 127/64. The model does not carry a gradient
   scale.
3. Parameter gradients are formed from real numbers (section 1.6):
   `grad_weight[o][i] += g[o] * x[i]`, `grad_bias[o] += g[o]`.
4. `apply_updates()` decodes an int8 weight as `q * weightScale[c]`, takes the optimizer
   step (SGD, Momentum, Adam; state in float32) with the mean gradient, and stores
   `clamp(round(w / weightScale[c]), -128, 127)`, each output channel with its own scale. A
   float32 bias is updated as a float32 number and is not rounded.

Supported:

- **`Linear` layers with weight scales**, one for the layer or one per output row, with a
  float32 bias: the classifier head of a quantised model, with every optimizer and every
  training mode.
- Layers without weight scales (`Linear`, `Conv2d`, `BatchNorm`) as before, also when
  their input or output tensors have scales and zero points.
- The float32 bias of a `Conv2d` with weight scales, when its weights are frozen.
- Gradients pass through every executed layer, so `backward_partition()` returns the
  gradient at the input of a quantised partition wherever the backward pass is planned
  that far (`doc/on_device_training.md`, "Memory of partial training").

Rejected at `init` (`UnsupportedLayer`): a training mode that would train the **weights of
a `Conv2d` layer with weight scales**. Such a layer is executed and passes gradients on;
to keep it out of training, freeze its weights (section 5) or choose a mode that does not
train it (`LastLayerTraining`, `FrozenLayerTraining`).

What to keep in mind:

- The scales are those of the model and are not adapted. If training moves the output of
  the head beyond what its `outputScale` covers, the output saturates; a weight that
  should grow beyond `127 * weightScale` stays there.
- A step that changes a weight by less than half its scale changes nothing. The gradient
  rounding of step 2 removes gradients below 1/128, which in a deep network leaves little
  for layers far from the loss.
- The derivative of a fused activation is evaluated on the decoded stored output. For
  `ReLU6` the stored value of 6 is `round(6 / scale) * scale`, which can be slightly below
  6; such an element then counts as not saturated. This only matters for layers in front
  of a fused `ReLU6`, not for the head.

## 5. Frozen parameter blocks

A layer header says how many values of its weight block and of its bias block are
*trainable* (they lie in the trainable image) and how many are *frozen* (they lie in the
layer's bytes of the model image). The runtime executes blocks that are entirely one or
the other; the two blocks of a layer are independent.

- A frozen block is **read in place from the model image**, which can stay in flash. It
  has no working copy, no gradient and no optimizer state, and `apply_updates()` skips it.
- A layer with a frozen block still **passes the gradient on** to the layers in front of
  it, and a layer whose weights are frozen can have its bias trained, and the other way
  round. For `BatchNorm`, gamma belongs to the weight block and beta to the bias block.
- `LastLayerTraining` trains the last layer that has a trainable block. A model whose
  layers are frozen except for the head therefore trains the head in every training mode.
- The **trainable image** consists of the trainable blocks only. Checkpoints
  (`CheckpointManager`) store that image and nothing else; weight synchronisation between
  nodes goes through `next_parameter_block()`, which lists trainable blocks only. Neither
  needed a change.
- A model without any trainable block has an empty trainable image and runs with an empty
  read-only storage (`StorageKind::Flash`).
- Frozen blocks must be stored in the execution type, like trainable ones.

Rejected at `init`, by `MemoryPlanner::estimate` and by `resolve_partition()`
(`require_supported_parameter_blocks()`, `UnsupportedLayer`):

- a block with a frozen **and** a trainable part: the format does not say which values are
  the frozen ones (the mask offsets are reserved for that and unused).

`LSTM` and `GRU` layers follow the same rules: their weight block is `W_ih` followed by
`W_hh`, their bias block `b_ih` followed by `b_hh`, and each of the two is frozen or
trainable as a whole. A recurrent layer with frozen blocks that lies behind the first
trained layer passes the gradient on through its window (`TrainingConfig::bptt_window`,
[`recurrent_layers.md`](recurrent_layers.md)) and accumulates gradients for its trainable
block only.

Before this work a model with frozen blocks passed `init` and failed at the first
inference.

### 5.1 Memory

`MemoryReport` counts what is trainable:

| Field | With frozen blocks |
| --- | --- |
| `model_flash_bytes` | the model image, including the frozen blocks and the weight scales |
| `trainable_storage_bytes` | the trainable image: trainable blocks only |
| `trainable_sram_bytes` | the same for `StorageKind::Sram`, 0 for `Flash` and `External` |
| `gradient_bytes` | 4 bytes per trained value: the trainable blocks of the layers that the mode trains (for `BatchNorm` gamma and beta) |
| `optimizer_state_bytes` | one (`Momentum`) or two (`Adam`) times `gradient_bytes` |

The planner sums `LayerInfo::training_parameter_elements()`, which counts trainable
blocks. The rest of the training memory, saved layer inputs and gradient buffers, follows
the backward pass and with it the first layer that has a trainable block and is trained
(section 5.2; `doc/on_device_training.md`, "Memory of partial training").

### 5.2 Worked example: MobileNetV1 0.25 at 96 x 96, two classes

MobileNetV1 with width multiplier 0.25 for a 96 x 96 RGB image and two classes, BatchNorm
folded, ReLU6 fused, int8 with one weight scale per output channel and a float32 bias: 30
layers (stem, 13 depthwise and 13 pointwise convolutions, global average pooling, Flatten,
classifier). `tests/test_frozen_blocks.cpp` builds this model and pins the numbers below,
which are the planner's (`MemoryPlanner::estimate`; `init` takes them from the arena).

| | Bytes |
| --- | ---: |
| int8 weights (208112 values) | 208112 |
| float32 bias (2738 values) | 10952 |
| weight scales (2737 values, always in the model image) | 10948 |
| headers, offset table, predecessor tables | 2810 |
| **model image with every block frozen** | **232822** |

Where the parameters are:

| Parameters | Flash | SRAM for parameters |
| --- | ---: | ---: |
| frozen in the model image | 232822 | 0 |
| in a trainable image that is used from flash (`StorageKind::Flash`, inference only) | 13758 + 219064 | 0 |
| in a trainable image that is trained (`StorageKind::Sram`) | 13758 + 219064 | 219064 |
| the same network in fp32, trainable image in SRAM | about 846000 | 843400 |

Training needs a writable trainable image. Without frozen blocks that is the whole
parameter set, 214 KiB of SRAM for a network of which only the classifier (514 values, 520
bytes) is trained; with frozen blocks it is those 520 bytes.

Activations in int8: the largest tensor is the output of the first pointwise convolution,
16 x 48 x 48 = 36864 elements. The two activation buffers take 73728 bytes (72 KiB); in
fp32 they would take 294912. The 8-bit image (27648 bytes) is written into the first
buffer by `inference_u8`.

| Use | Planner: peak SRAM | Plus | Fits 640 KiB (655360 bytes)? |
| --- | ---: | --- | --- |
| inference, every block frozen | 73728 | the camera frame, 27648 | yes |
| head training in one runtime, SGD (`LastLayerTraining`) | 78088 | trainable image 520; the camera frame, 27648 (`train_sample_u8`) | yes |
| the same with Adam | 82200 | as above | yes |
| the same two blocks trained with `FullTraining`, SGD / Adam | 630408 / 634520 | as above | no |
| feature extractor as an inference-only runtime over layers 0 to 28, head as a second runtime over layer 29 | 73728 + 4872 | trainable image 520; a float32 sample, 110592 (a layer range takes float32 input); the 256 features as float32, 1024 | yes |

Head training in one runtime, `LastLayerTraining` with SGD:

| Part of the plan | Bytes | `MemoryReport` |
| --- | ---: | --- |
| two int8 activation buffers of the largest tensor (the forward pass, as for inference) | 73728 | `activation_scratch_bytes` |
| saved input of the head, 256 int8 values | 256 | `persistent_sram_bytes` |
| two float32 gradient buffers of 256 values | 2048 | `temporary_bytes` |
| float32 gradients of the head, 512 weights and 2 bias values | 2056 | `gradient_bytes` |
| optimizer state (Adam: two values per parameter, 4112) | 0 | `optimizer_state_bytes` |
| **peak SRAM** | **78088** | `total_peak_sram_bytes` |

The memory follows the backward pass (`doc/on_device_training.md`, "Memory of partial
training"): the pass of `LastLayerTraining` is the head alone, so the runtime saves the
input of the head and sizes its gradient buffers for the head. Before that, every training
mode saved the inputs of all 30 layers (259712 bytes) and kept two gradient buffers of the
largest tensor (294912 bytes), 630408 bytes with SGD; that is still the plan of
`FullTraining`, which trains the same two blocks of this model but plans the backward pass
through all layers. `FrozenLayerTraining` with `frozen_prefix_layers = 29` gives the plan
of `LastLayerTraining`.

`train_sample_u8()` (section 3.1) takes the 8-bit frame, so the sample costs its 27648
bytes and nothing else. `train_sample()` needs it as float32, 110592 bytes that the
application has to provide beside the runtime: 82944 bytes more than the frame, and more
than the whole training runtime. With the frame, the trainable image and SGD, head
training needs 78088 + 520 + 27648 = 106256 bytes of the 655360.

The arrangement of the last row, two runtimes over two layer ranges of the same model, is
no longer needed to fit the board. It still works and its two runtimes need about as much
(78600 bytes): one `ModelRuntime` is initialised for `PartitionConfig { 0, 29 }` with
`InferenceOnly`, a second one for `PartitionConfig { 29, kPartitionEnd }` with
`LastLayerTraining`; the first computes the 256 features with `forward_partition()`, the
second trains on them with `forward_partition(..., ForwardMode::Training)` and
`loss_backward_partition()`. But a runtime that owns a layer range takes float32 input, so
this arrangement needs the float32 sample that one runtime with `train_sample_u8()` avoids.
The test checks that both arrangements train the head to the same bits.

## 6. Limits

- **Bit identity ends at an accelerator.** Everything on this page is the arithmetic of the
  software kernels. A layer that runs in an NPU (`AccelerationPolicy::PreferHardware` or
  `RequireHardware`) is rounded by the NPU: close to these values, not equal to them
  ([`hardware_acceleration.md`](hardware_acceleration.md)).
- **Float rescale.** The conversion of an accumulator to an output value is two float32
  multiplications, an addition, the activation, a division and a rounding per output
  element (`doc/convolution.md`, section 4). There is no integer-only requantisation
  (multiplier and shift). The first target had an FPU; on the boards without one (the
  MCBSTM32F200, the CodeCell C6, the Heltec WiFi Kit 8) the rescale runs in software
  ([`roadmap.md`](roadmap.md), U6).
- **The conversion was not made faster.** `quantize_int8()` remains the one definition of
  the rounding. A conversion that multiplies by a reciprocal instead of dividing is not
  bit-identical on its own; it would need an exact fallback near every rounding boundary
  and a proof for all inputs, and its gain has not been measured on a board.
- **Recurrent layers are not quantised.** A model with `LSTM` or `GRU` layers must not
  carry scales. Their blocks can be frozen (section 5).
- **`BatchNorm` has no weight scales**; a standalone BatchNorm in an int8 model keeps the
  global parameter scales.
- **Training** updates weights with scales for `Linear` layers only (section 4); scales
  are never adapted.
- **`inference_u8` and `train_sample_u8` need the whole model.** A runtime that owns a
  layer range takes float32 input (`forward_partition`).
- **One zero point per tensor**, int8 only; there is no per-channel activation scale and
  no 16-bit activation.
- **`FullTraining` plans the whole backward pass**, also for a model whose only trainable
  blocks are in the head; `LastLayerTraining` and `FrozenLayerTraining` plan it from the
  first trained layer on (section 5.2).

## 7. Golden model and tests

`tools/golden_quant.py` computes the semantics of sections 1, 3, 4 and 5 independently of
the runtime: plain loops over Python integers and float32 arithmetic emulated with
correctly rounded float64 operations, so the int8 values of every layer without `exp()`
or `tanh()` are exact. Where `exp()` or `tanh()` enter (Softmax, Sigmoid, Tanh), the module
takes the correctly rounded value and the runtime its own functions
(`edgeist/runtime/math.hpp`), which round otherwise in a small share of cases; a value next to
a rounding boundary raises an error instead of being printed, and the cases use data without
such values. Adam's bias correction is formed as the runtime forms it. A case prints the quantisation parameters it used,
and the C++ tests build their models from these numbers.

| Case | Content |
| --- | --- |
| `quant_mobilenet` | MobileNetV1-style stack: stem, depthwise, pointwise (fused ReLU6, per-channel and per-layer scales), max pooling with padding, average pooling, Flatten, Dropout, classifier, Softmax; normal inputs and inputs that saturate |
| `quant_activations` | every standalone activation with equal and with different scales, a fused HardSigmoid, BatchNorm, pooling over a vector, Flatten and Dropout that convert between scales |
| `quant_residual` | a residual block of convolutions: `Add` of two tensors with different scales and zero points with a fused ReLU, an `Add` that reads one tensor twice |
| `quant_saturation` | sums beyond both ends of the int8 range, ReLU6 at its bound (fused and standalone) |
| `quant_partial` | scales for some tensors and layers only, a float32 bias without weight scales |
| `quant_inference_u8` | a model for 8-bit pixels |
| `quant_head_ce_*`, `quant_head_mse_*` | head training of a quantised model with SGD, Momentum and Adam: losses, int8 weights, float32 bias, output |
| `quant_train_u8_sgd`, `quant_train_u8_adam` | the same head trained on 8-bit samples (`train_sample_u8`): pixel + zero point in the input tensor |
| `frozen_head_*`, `frozen_middle_*` | fp32: a head trained behind frozen layers, and a frozen layer between two trained ones, with the gradient at the model input |

`tests/test_quantisation.cpp`: the golden cases value by value, also over every valid
partition cut; every layer kind (forward, and backward for `Linear` and `Conv2d`) against
plain loops on random int8 tensors with zero points, bit for bit; sums beyond `int32`;
`inference_u8` against `inference`; models without scales against digests recorded with
the runtime before this work (`tests/quantisation_legacy_cases.hpp`); default scales
written explicitly; what `init` rejects; head training against the golden model and
against plain loops, with and without gradient clipping; `train_sample_u8` against the
golden model and against `train_sample`.

`tests/test_frozen_blocks.cpp`: frozen and trainable variants of the same model (fp32,
fp16, int8, both layouts, weights and bias independently) compute the same bits; head
training behind frozen layers equals `LastLayerTraining` of the trainable model and the
golden model; the memory report; the MobileNetV1 numbers above; partly frozen blocks at
`init`; partitions, parameter blocks and checkpoints; and a cluster of nodes over the
loopback transport (`distributed/`) that runs and trains a model with frozen blocks and a
quantised model, with weight synchronisation and a commit, to the bits of one device,
also with gradient clipping; frozen blocks of `LSTM` and `GRU` layers; which layers each
mode trains when blocks are frozen; gradient clipping over trained blocks only.

`tests/test_training_plan.cpp`: the memory of partial training (section 5.2 and
`doc/on_device_training.md`): the planned backward pass of every mode and partition, the
report and the arena against formulas of its own, and the shortened pass against the whole
pass of the same model with frozen front layers, bit for bit.

The exporter's numpy simulation (`nmcm_common.executor.quantized`) is a third
implementation. `tests/CMakeLists.txt` executes its int8 and `inference_u8` models in the
runtime (`EDGEIST_EXPORTER_CROSSCHECK_INT8`, `EDGEIST_EXPORTER_CROSSCHECK_INFERENCE_U8`
set to `run`); every layer output of every sample agrees.
