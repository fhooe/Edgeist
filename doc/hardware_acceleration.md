# Hardware acceleration of inference

An inference can hand its `Linear` and `Conv2d` layers to an accelerator, a neural processing
unit of the chip. The runtime has the interface and the policy; the one backend so far is
NNLite, the small NPU of the PSOC Edge E84. Off by default, and for a reason that this page
states first:

**Results of an accelerator are not the bits of the PC.** The kernels of the runtime compute
the same bits on the PC and on every board (their own elementary functions, one order of
summation); `train_compare` and the single-process check of a cluster rely on that. An NPU
rounds in its own way. NNLite's result of a layer is at most one quantisation step away from
the software's for the same input, and through a model these differences add up
(section 4). Comparisons that require identical bits therefore run with the default policy,
`SoftwareOnly`; with an accelerator, compare with a tolerance.

Code: `runtime/include/edgeist/runtime/inference_accelerator.hpp` (interface, policy),
`runtime/src/model_runtime.cpp` (`offer_to_accelerator()`), `platform/psoc_edge`
(`nnlite_plan`, `nnlite_accelerator`), `boards/psoc-edge-e84-ai/starter/protection.c` (the
NPU handed to the firmware), `boards/psoc-edge-e84-ai/nnlite/app_nnlite_compare.cpp` (the
measurement on the kit). Tests: `tests/test_accelerator.cpp`, `tests/test_psoc_nnlite.cpp`.

Related pages: [`quantisation.md`](quantisation.md) (what an int8 layer computes),
[`convolution.md`](convolution.md) (the software kernels),
[`../boards/psoc-edge-e84-ai/README.md`](../boards/psoc-edge-e84-ai/README.md) (the kit),
[`roadmap.md`](roadmap.md), section 5 (where this work came from); index:
[`README.md`](README.md).

## 1. Using an accelerator

```cpp
#include "edgeist/platform/psoc_edge/nnlite_accelerator.hpp"

alignas(32) static std::byte workspace[64 * 1024];           // static data: on the kit in the SoCMEM
edgeist::platform::psoc_edge::NnliteAccelerator npu({ edgeist::ByteSpan(workspace) });
EDGEIST_RETURN_IF_ERROR(npu.init());

edgeist::TrainingConfig config;
config.inference_data_type = edgeist::NumericDataType::Int8;
config.acceleration_policy = edgeist::AccelerationPolicy::PreferHardware;
config.inference_accelerator = &npu;
EDGEIST_RETURN_IF_ERROR(runtime.init(view, storage, arena, config));
EDGEIST_RETURN_IF_ERROR(runtime.inference_u8(pixels, output));
// runtime.stats().accelerated_layers: Linear and Conv2d layers that ran in the NPU
```

`TrainingConfig` has two fields for it:

| Field | Default | |
| --- | --- | --- |
| `acceleration_policy` | `SoftwareOnly` | what an inference does with its `Linear` and `Conv2d` layers |
| `inference_accelerator` | `nullptr` | the accelerator; not owned, it must outlive the runtime |

| Policy | A layer the accelerator supports | A layer it does not support, or a call that fails | `init` |
| --- | --- | --- | --- |
| `SoftwareOnly` | software; the accelerator is not asked | | as before |
| `PreferHardware` | accelerator | software: the model always runs | accepts a missing or unavailable accelerator (everything then runs in software) |
| `RequireHardware` | accelerator | error: `UnsupportedLayer`, or the status of the accelerator | `NotInitialized` without an available accelerator |

- The policy speaks about `Linear` and `Conv2d`. Every other layer (activations, pooling,
  `Add`, `Mul`, `Softmax`, recurrent layers) runs in software under every policy, also under
  `RequireHardware`.
- **Inference only**: `inference()`, `inference_u8()`, their traced variants and
  `forward_partition()` in `ForwardMode::Inference`. A training forward pass, the backward
  pass and the optimizer run in software whatever the policy says: the backward pass reads
  what the forward pass stored, and both have to come from the same arithmetic. A runtime
  in a training mode may still use the accelerator for its inferences.
- After a failed call under `PreferHardware` the software kernel computes the whole output
  again; what the accelerator left in the output tensor does not matter.
- The memory plan (`MemoryPlanner::estimate`, the arena) does not depend on the policy: an
  accelerator brings its own working memory.
- `RuntimeStats` counts since `init()`, a layer once per inference that executes it:

| Counter | |
| --- | --- |
| `accelerated_layers` | `Linear` and `Conv2d` layers that the accelerator computed |
| `accelerator_fallbacks` | such layers that ran in software although the policy asked for hardware (`PreferHardware`) |
| `accelerator_errors` | calls of the accelerator that returned an error |

With `SoftwareOnly`, and for every training forward pass, the three stay as they are, and
the accelerator is not touched.

## 2. Writing an accelerator

`edgeist::InferenceAccelerator` has five functions:

```cpp
virtual auto is_available() const noexcept -> bool = 0;
virtual auto supports_linear(const LinearOperation&) const noexcept -> bool = 0;
virtual auto linear(const LinearOperation&) noexcept -> Status = 0;
virtual auto supports_conv2d(const Conv2dOperation&) const noexcept -> bool = 0;
virtual auto conv2d(const Conv2dOperation&) noexcept -> Status = 0;
```

- A `LinearOperation` or `Conv2dOperation` holds exactly the arguments of the software
  kernel (`layers::LinearLayer::forward`, `layers::Conv2DLayer::forward`): the tensor views
  with the scale and zero point of their tensors, the weight scales of the layer (none, one,
  or one per output channel; `WeightScales::of_channel(c, weights.scale)` is the scale of a
  channel in every case), the bias in its own type, the shape and the fused activation.
  `compute_in_software(operation)` runs the kernel on it: what an accelerator has to come
  close to.
- Tensors are stored channel major (channel, row, column), convolution weights as (output
  channel, input channel of the group, kernel row, kernel column).
- For every `Linear` and `Conv2d` layer of an inference the runtime asks `supports_*()`
  once and, after a yes, calls the function of the operation. It writes all output elements
  and returns success, or returns an error. `supports_*()` must be cheap.
- Calls come from the thread of the forward pass, one layer at a time, and return when the
  layer is computed.
- An implementation lives with the drivers of its chip, in `platform/<family>`, not in the
  runtime. A host test with an accelerator that calls `compute_in_software()` needs no
  hardware (`tests/test_accelerator.cpp`).

## 3. NNLite on the PSOC Edge E84

NNLite (MXNNLITE 2.0) is the NPU of the chip's low-power side: a multiply-accumulate
pipeline for 8-bit and 16-bit tensors that fetches activations, weights, bias and scale
factors itself as a bus master and writes the result. (The Ethos-U55 beside the Cortex-M55
is a different kind of work: it executes command streams that Arm's Vela compiler makes
from a model, which needs a path in the exporter.) `NnliteAccelerator` drives it through
Infineon's PDL (`cy_nnlite.c`), with the register sequence of Infineon's own kernels
(`cy_nn_kernel.c`) and without their RTOS layer, DMA queue and interrupt: one layer at a
time, polled.

### 3.1 What runs in the NPU

| Layer | In the NPU when |
| --- | --- |
| `Linear` | input, weights and output are int8 |
| `Conv2d`, one group | the same; any kernel, padding and stride |
| `Conv2d`, depthwise | the same; `groups == channelsIn == channelsOut` (one output channel per input channel) |

and in every case: no dilation; a fused activation of `None`, `ReLU` or `ReLU6`; shapes
inside the register fields of the NPU (a row of `width * channels` up to 131071 values, a
kernel footprint and the weights of one filter up to 262143, padding and stride up to
255); every channel's multiplier (below) in [2^-24, 1]; every bias inside 32 bits of
accumulator units; the layer fits the workspace. Everything else is not supported and, with
`PreferHardware`, runs in software: fp32 and fp16 models, a fused `Sigmoid`, `Tanh`,
`HardSigmoid` or `HardSwish`, dilated and grouped convolutions, a depthwise convolution with
a channel multiplier. `NnliteCounters::last_refusal` says why the last such layer was
refused (`nnlite::refusal_text()`).

### 3.2 From the model's quantisation to the NPU's registers

The NPU computes, for an output element of output channel `c`,

```
acc = bias_q[c] + sum over the taps of (x_q + inputOffset) * w_q       integers; a position outside the input is padValue
q   = clamp(round(acc * multiplier[c]) + outputOffset, clipMin, clipMax)
```

with a 32-bit integer bias and a float32 multiplier of which it uses 16 bits of mantissa;
`round` is to the nearest integer, an exact half upwards. The runtime computes
([`quantisation.md`](quantisation.md), section 1.4)

```
acc   = sum over the taps of (x_q - zeroPoint_in) * w_q
value = float(acc) * scale_in * weightScale[c] + bias[c]
q     = clamp(round(activation(value) / scale_out) + zeroPoint_out, -128, 127)
```

`nnlite::plan_linear()` and `plan_conv2d()` turn the second into the first:

| NPU | From the model | |
| --- | --- | --- |
| `inputOffset`, `padValue` | `-zeroPoint_in`, `zeroPoint_in` | zero points other than 0 are handled: a padded position adds `(zp - zp) * w = 0`, as in software |
| `multiplier[c]` | `scale_in * weightScale[c] / scale_out` | per output channel, from the scales of the tensors and of the layer; one weight scale for the layer gives the same value for every channel |
| `bias_q[c]` | `round(bias[c] / (scale_in * weightScale[c]))` | the float32 bias of this format in accumulator units, a half away from zero; an int8 bias of a model without weight scales is read with its scale first |
| `outputOffset` | `zeroPoint_out` | |
| `clipMin`, `clipMax` | -128 and 127; a fused `ReLU` raises the minimum to the stored value of 0, `ReLU6` also lowers the maximum to the stored value of 6 | a fused activation is a clamp of the stored value: rounding is monotone, so clamping after it equals the activation before it |

Tensors are copied into the NPU's layouts: activations row, column, channel; the weights of
a filter kernel row, kernel column, input channel; depthwise weights in stripes of four
channels (the NPU computes four channels side by side), each stripe kernel row, kernel
column, channel; the bias padded to a multiple of four values.

### 3.3 How far the result is from the software

For the same input, three things differ: the bias is rounded to accumulator units (at most
half a unit, which is half an output step times the multiplier); the multiplier has 16 bits
of mantissa (a relative error of at most 2^-16); and the NPU rounds an exact half upwards
where the software rounds it away from zero (-1.5 becomes -1 in the NPU and -2 in
software). With a multiplier of at most 1, which is why the plan refuses larger ones, an
output element is **at most one quantisation step** away from the software's. Most elements
are equal: of the 1,213,056 elements that the layers of the `train_compare` MobileNet
compute for 64 samples, 1,331 differ (0.11 %), each by one step.

`nnlite::reference_compute()` is this arithmetic as a function, for the host. On the kit
the NPU computed exactly its values: for every layer of that MobileNet over the 64 samples
(the CRC-32 of the NPU's output per layer equals the one computed on the PC) and for 6000
random layers (section 4).

Through a model the differences add up: a layer that received an input one step off can
answer more than one step away from what the software computes from its own input. The
comparison with a tolerance of one step is therefore a comparison **per layer on the same
input**, which is what the measurement on the kit does (section 4); the model outputs are
reported beside it.

### 3.4 Memory and the chip

- **Workspace.** The NPU reaches memory as a bus master of the Cortex-M33's side. It does not
  reach the DTCM of the Cortex-M55, where the stack is. The backend therefore copies the
  tensors of a layer into a workspace that the application provides: in the SoCMEM (on the
  kit all static data and the heap's first region are there; `init()` checks the address),
  starting on a cache line (32 bytes). `nnlite::workspace_bytes(model)` is the size a model
  needs: its largest layer with input, bias, multipliers, weights and output, each on its
  own cache lines, and two guards of 64 bytes. A layer that does not fit runs in software.
- **Order of the buffers.** In the workspace the buffers of a layer lie in this order:
  activations, a guard, bias, multipliers, weights, a guard, output
  (`nnlite::regions_of()`). The order is not a matter of taste: with the bias behind the
  weights the NPU computed wrong values for some layers (section 3.5). Nothing that the NPU
  fetches may follow a buffer that it streams.
- **Data cache.** The backend writes the cache over the staged tensors into the memory
  before it starts the NPU and invalidates the cache over the output afterwards.
- **Hand-over by the starter.** The registers of the NPU and the control of its peripheral
  group (its clock, CLK_HF0, the clock of the Cortex-M33; the firmware switches it on in
  `init()` and off in `deinit()`) are peripheral regions that the starter opens with the
  rest. The NPU's two bus masters (number 6 reads weights, bias and multipliers, number 9
  reads the activations and writes the output) need no change: the chip's boot firmware
  leaves them in protection context 5, the context of a non-secure Cortex-M33 application,
  and the starter opens the SoCMEM for the contexts 2, 5, 6 and 7. Their control registers
  could not be changed either: the regions that guard them admit protection context 0 only
  (the starter runs in context 2 and gets a bus error there). `starter_open_npu()` checks
  that both masters are in a context the SoCMEM is open for and says so in the handoff
  record (`BOARD_FEATURE_NNLITE`); `init()` fails with a firmware on an older starter.
- **Failures.** A layer that does not finish within the poll limit is aborted. After that,
  or after a bus error of one of the masters, the accelerator reports itself as not
  available, so that a runtime with `PreferHardware` goes on in software without waiting
  again for every layer. A saturation of the NPU's accumulator fails the layer (software
  computes it); a saturation of its scaling stage is counted
  (`NnliteCounters::scaling_saturations`): the value is clamped, as in software.

### 3.5 What the bring-up found

Three things that no document of the NPU says, measured on a PSOC Edge E84 AI Kit
(2026-11-24) with the random layers of the comparison firmware (section 4):

**The bias must not lie behind the weights.** With the buffers in the order activations,
weights, bias, multipliers, output, 95 of 6000 random layers were wrong: 2 of 1534 `Linear`
layers, 83 of 3026 convolutions with one group, 10 of 1440 depthwise convolutions. What was
wrong was always a single output channel (in a depthwise convolution the channels of one
stripe), at some or all positions, far off and mostly at a limit of the clamp. Which
channel: with five filters the fifth; with six to twelve mostly the first; in a depthwise
convolution of eight channels the channels 4 to 7. These are the channels for which the NPU
has to fetch a new word of bias values (it fetches four values, 128 bits, at a time). No
layer with at most four output channels, which has one such word, was wrong among about
1500. The errors were the same in every run, and they did not depend on what the unused
bytes of the workspace held (nine variations).

What the 95 layers have in common is an address: the word of bias values of the wrong
channel lay close behind the end of the weights, two fetch words (32 bytes) behind their
last word in 85 of the layers and one or three in the other ten. (The weights were followed
by the bias, with 0 to 31 bytes in between, depending on the size of the weights; every
layer with more than one bias word therefore had words at these distances, and 4 % of the
convolutions with more than four filters were wrong.) This reads as if the NPU read on past
the end of the weights and then took what it had read ahead for a bias word that it fetched
from the same addresses; its documentation and Infineon's kernels do not mention it.
Computing a layer in runs of at most four channels, each with one bias word, left 10 of the
6000 layers wrong: runs whose own bias word lay two words behind the end of their weights.
With bias and multipliers in front of the weights and a guard behind the weights, none of
the same 6000 layers was wrong, in each of three variants of the backend; the simplest of
them is the one that is kept (one run per layer, padding by the NPU, as in Infineon's
kernels). `tests/test_psoc_nnlite.cpp` pins the order.

**Rounding.** The NPU rounds `acc * multiplier` to the nearest integer and an exact half
upwards: 1.5 becomes 2 and -1.5 becomes -1, where the software gives 2 and -2. Measured
with powers of two as multipliers, with accumulators up to 2^30 and sums of up to 512
products; apart from the negative halves the NPU gave the values of the software's rounding
in all of them, and with this rounding the model of its arithmetic gives the NPU's values
for the 6000 random layers of section 4.

**A reset before every layer.** The backend sends the NPU its abort command and waits until
it is idle before it configures a layer. Without it, with the buffers still in the first
order, more layers were wrong (a convolution at its first position, a `Linear` layer in
every output). Whether the present order still needs the reset was not measured again; it
costs a register write.

## 4. Measurement on the kit

`boards/psoc-edge-e84-ai/nnlite/app_nnlite_compare.cpp` replaces the `train_compare`
application of the kit's firmware
([`../boards/psoc-edge-e84-ai/README.md`](../boards/psoc-edge-e84-ai/README.md), "NNLite").
It runs the evaluation samples of an int8 `train_compare` case in software, then with
`PreferHardware`, then once more with an accelerator that lets the NPU compute every layer
and the software kernel compute the same layer from the same input, and at the end 6000
random layers (`Linear`, convolutions with 1 to 12 filters and kernels of 1 to 5, depthwise
convolutions with 2 to 19 channels; paddings, strides, every zero point, the three clamps),
each by the NPU, by the software kernel and by `nnlite::reference_compute()`.

PSOC Edge E84 AI Kit, Cortex-M55 at 400 MHz, NNLite at 200 MHz, 2026-11-24. The case: the
int8 MobileNetV1 of `examples/train_compare` (width 0.25, 3 x 32 x 32 input, 14 layers,
12 of them `Linear` or `Conv2d`, quantisation per channel), its 64 evaluation samples, the
weights before training.

| | Software | NNLite |
| --- | --- | --- |
| Time per sample (`inference_u8`) | 19.2 ms | 8.0 ms |
| `Linear` and `Conv2d` layers in the NPU, per sample | 0 | 12 of 12 (no fallback, no error) |
| Workspace of the NPU | | 6784 bytes |

| Comparison | Result |
| --- | --- |
| Per layer, same input: 1,213,056 output elements | 1,331 differ (0.11 %), all by one step |
| NPU against `reference_compute()` on the PC, per layer (CRC-32 over the 64 samples) | equal for all 12 layers |
| Model outputs, software against NNLite: 640 values | 45 differ, all by one step; the same class for 64 of 64 samples |
| 6000 random layers, 796,734 output elements, 13.3 s | 463 differ from the software, all by one step; none differs from `reference_compute()` |

Per layer, time per sample in microseconds (the NPU's time includes copying the tensors
into the workspace and back):

| Layer | Positions | NNLite | Software |
| --- | --- | --- | --- |
| `Conv2d` 3 x 3, 3 to 8 channels, stride 2 | 256 | 1130 | 2988 |
| depthwise 3 x 3, 8 channels | 256 | 398 | 1622 |
| `Conv2d` 1 x 1, 8 to 16 | 256 | 677 | 2292 |
| depthwise 3 x 3, 16 channels, stride 2 | 64 | 263 | 793 |
| `Conv2d` 1 x 1, 16 to 32 | 64 | 577 | 1597 |
| depthwise 3 x 3, 32 channels | 64 | 385 | 2062 |
| `Conv2d` 1 x 1, 32 to 32 | 64 | 1011 | 2377 |
| depthwise 3 x 3, 32 channels, stride 2 | 16 | 215 | 436 |
| `Conv2d` 1 x 1, 32 to 64 | 16 | 627 | 1389 |
| depthwise 3 x 3, 64 channels | 16 | 307 | 903 |
| `Conv2d` 1 x 1, 64 to 64 | 16 | 1100 | 1643 |
| `Linear` 64 to 10 | 1 | 35 | 20 |

The model is 2.4 times as fast with the NPU. The gain is largest where a layer has much to
compute per weight (the depthwise convolutions, 2 to 5 times) and smallest where it has
many weights for few positions: the last pointwise convolution copies 4096 weights to
compute 16 positions, and the `Linear` layer is faster in software. A second run of the
same firmware gave 19.0 ms in software and 7.99 ms with the NPU.

## 5. What this means for the comparisons

- `examples/train_compare` (PC against device) and the single-process check of a cluster
  (`cluster_test.py`, `distribute_model.py`, the showcase) require identical bits. They run
  with the default policy, `SoftwareOnly`: the applications of `boards/common` never set an
  accelerator, and their results on the kit are what they were. Checked on the kit with
  this version of the runtime: `train_compare` of the int8 MobileNet passes `compare.py`,
  and the kit as node 1 of three (PC, kit, PC) passes the single-process check of
  `cluster_test.py` (inference outputs, training losses and parameters identical).
- The NPU is used by an application that chooses it. Such an application compares with a
  tolerance, or by the predicted class.
- Training is not affected under any policy: the trained weights are the bits of the
  software. Only the outputs of inferences differ.
- A cluster node could use an accelerator for the layers of its partition. Its output then
  differs from the other nodes' arithmetic like any accelerated inference; the check against
  a single process must then use a tolerance. Not done here.

## 6. Limits

- One backend: NNLite. The Ethos-U55 of the same chip is not used (it needs a path in the
  exporter).
- `Linear` and `Conv2d` only. NNLite could also pool, add and apply activations; the
  runtime offers it nothing but these two.
- Every call copies the tensors of the layer into the workspace and back, the weights
  included. For a layer with many weights and little work per weight this copy is a large
  part of the time (section 4). Weights that lie in memory the NPU reaches, in a layout it
  reads (a `Linear` layer, a 1 x 1 convolution), could be read in place; not done.
- The NPU is polled; the Cortex-M55 waits for it and does nothing else meanwhile.
- The applications of `boards/common` have no switch for an accelerator. The measurement
  firmware of the kit is the one user so far.
- What section 3.5 says about the NPU is measured, not documented: the rounding, and the
  rule for the order of the buffers, whose cause is inferred from which layers failed. 6000
  random layers and one model are what stands behind "the NPU computes what
  `reference_compute()` computes"; a shape or a placement outside them is not covered.
  After a change to the backend, to the layout of the workspace or to Infineon's driver,
  run the comparison firmware again: its last line says PASS only if no element of the
  random layers differs from the model of the arithmetic.
- Measured on one kit, with the workspace in the SoCMEM.

## 7. Tests

`tests/test_accelerator.cpp` (in all five host presets, with the three executors of
`parallel_for`): an accelerator that calls the software kernel, so that every comparison is
exact. The default asks nobody; every `Linear` and `Conv2d` layer of an inference is
offered, in fp32, fp16 and int8; what an operation carries; the fallback for unsupported
layers and for failed calls, with an accelerator that scribbles over the output before it
fails; `PreferHardware` without an accelerator; what `RequireHardware` refuses at `init` and
in an inference; `inference_u8`, the traced variants and partitions; the counters; the
memory plan; and training: losses and trained weights are the bits of a runtime without an
accelerator, with one that fails every call as well.

`tests/test_psoc_nnlite.cpp`: the hardware-independent half of the NNLite backend. Random
int8 layers (zero points, per-channel scales, float32 bias, the three clamps, padding up to
a whole kernel, strides, 1 to 13 filters, depthwise with 2 to 14 channels) are planned,
staged and run through the model of the NPU's arithmetic, and compared with the software
kernel: every element within one step, fewer than 5 % different. The rounding of that
model; the layouts with small examples; the order of the buffers in the workspace;
everything the plan refuses; the workspace of a model.

The half on the PDL needs the chip: section 4.
