# On-device training

Related pages: [`recurrent_layers.md`](recurrent_layers.md) (BPTT, gradient clipping),
[`quantisation.md`](quantisation.md) (int8 models, frozen blocks),
[`graph_execution.md`](graph_execution.md) (skip connections),
[`checkpointing.md`](checkpointing.md) (persisting weights),
[`memory_budget.md`](memory_budget.md) (numbers for the board), [`testing.md`](testing.md);
index: [`README.md`](README.md).

## Strategy model

Training behavior is configured through `edgeist::TrainingConfig`.

```cpp
edgeist::TrainingConfig cfg;
cfg.mode = edgeist::RuntimeMode::LastLayerTraining;
cfg.optimizer = edgeist::OptimizerKind::Sgd;
cfg.micro_batch_size = 4;
cfg.learning_rate = 0.001F;
cfg.trainable_storage = edgeist::StorageKind::Sram;
```

Modes (`TrainingConfig::mode`):

- **InferenceOnly:** no gradient buffers, no optimizer state, smallest RAM footprint.
- **FullTraining:** every layer with a trainable parameter block is trained.
- **LastLayerTraining:** only the last layer of the model with a trainable parameter block
  is trained.
- **FrozenLayerTraining:** the layers with a trainable parameter block at or behind
  `frozen_prefix_layers` are trained; the layers in front of that index are not.

A mode decides which layers are trained; the model decides which parameter blocks can be
trained at all. A weight block or bias block that the model stores as *frozen* (in the
model image) is read in place from flash, gets no gradient and no optimizer state, and is
never updated, whatever the mode; the layer still passes the gradient on to the layers in
front of it. Only the trainable blocks make up the trainable image, the SRAM working copy
and a checkpoint. See [`quantisation.md`](quantisation.md), section 5, for the rules and
for what this saves (a MobileNetV1 whose classifier alone is trainable has a trainable
image of 520 bytes instead of 214 KiB).

The backward pass runs from the last layer to the first layer that the mode trains and
stops there; the layers in front of it only take part in the forward pass, and the runtime
keeps nothing for a backward pass through them. See
[Memory of partial training](#memory-of-partial-training).

## Recurrent layers and gradient clipping

Three fields of `TrainingConfig` belong to models with `LSTM` or `GRU` layers and to
gradient clipping; [`recurrent_layers.md`](recurrent_layers.md) describes them in full.

| Field | Default | Meaning |
| --- | --- | --- |
| `recurrent_state_mode` | `RecurrentStateMode::ResetPerCall` | `ResetPerCall`: every inference or training call starts from a zero state. `KeepAcrossCalls`: the state carries over from call to call until `ModelRuntime::reset_state()`; the gradient never does. |
| `bptt_window` | 0 | 0: recurrent layers are frozen; a mode that would train one, or a layer in front of one, fails at `init`. K > 0: back-propagation through the last K time steps of a sequence (K at least the sequence length: all of them). |
| `gradient_clip_norm` | 0.0 | 0: off. Above 0: before the optimizer step the averaged gradient of a micro batch, all trained layers together, is multiplied by `min(1, gradient_clip_norm / (norm + 1e-6))`. Applies to every model. |

## Memory of partial training

A layer is *trained* when it has a trainable parameter block and the mode selects it
(`training_mode_trains_layer()` in `runtime/include/edgeist/runtime/training_plan.hpp`,
the one definition for the runtime, the memory planner and the recurrent layers). The
*first trained layer* is where the backward pass of the model ends. What a runtime keeps
for the backward pass follows the pass:

| Kept for the backward pass | For which layers |
| --- | --- |
| copy of the input of a layer (of every layer but `Add`), and of the output of a layer with a fused activation | the layers that the pass runs through |
| two float32 gradient buffers | sized for the largest input or output of a layer that the pass runs through |
| float32 slot in which the gradients of a held tensor are summed (skip connections, [`graph_execution.md`](graph_execution.md)) | held tensors whose producer is part of the pass |
| indices of `MaxPool2d`, masks of `Dropout` | one block per layer of the pass; the layers in front of it write into one shared block of the size of the largest of them, because a training forward still draws masks and selects maxima there |
| BPTT cache of a recurrent layer | recurrent layers at or behind the first trained layer ([`recurrent_layers.md`](recurrent_layers.md)) |

The layers that the pass is planned for (`plan_backward()`), for a runtime that owns the
layers `[first, last)`:

| Situation | Planned pass | Gradient at the input of the range |
| --- | --- | --- |
| a layer in front of the range is trained (a partition behind the first trained layer) | all layers of the range | delivered to the partition in front |
| the first trained layer is the first layer of the range | all layers of the range | available on request |
| the first trained layer lies inside the range | from that layer to the end of the range | not available |
| the first trained layer lies behind the range, or nothing is trained | none: the range keeps nothing for a backward pass | not available |
| `FullTraining`, whatever the model | all layers of the range | available on request |

`FullTraining` is planned for the whole pass on purpose: its memory plan does not depend
on which blocks a model stores as frozen, it is what it always was, and it is the mode in
which the gradient at the input of a model can always be asked for.
`LastLayerTraining` and `FrozenLayerTraining` get the shortened plan. To train the head of
a model whose other blocks are frozen with little memory, choose one of these two;
`FrozenLayerTraining` with `frozen_prefix_layers = 0` trains exactly what `FullTraining`
trains and plans the pass from the first layer that has a trainable block.

`MemoryPlanner::estimate` and `ModelRuntime::init` make this plan from the same functions
(`plan_backward()`, `plan_graph()`, `plan_backward_buffers()`), so the estimate is what
`init` takes from the arena. Results do not change: the shortened pass computes the bits
of the whole one, because the layers that are left out only computed gradients that nobody
read.

**The gradient at the input of a range.** `backward_partition()` and
`loss_backward_partition()` return it in `grad_out` where the pass is planned through all
layers of the range; `ModelRuntime::provides_input_gradient()` says whether that is so. It
is always so where a partition in front needs the gradient
(`input_gradient_is_needed()`), which is all that training needs. A call that asks for
`grad_out` anywhere else fails with `InvalidArgument` and uses up the pending forward:
the layers in front of the first trained layer kept no inputs. (Before the memory
followed the pass, such a call ran through all layers.)

Example, an MLP `Linear(6, 8)`, `ReLU`, `Linear(8, 6)`, `ReLU`, `Linear(6, 4)`, `Softmax`
in fp32, one runtime, Momentum (`tests/test_graph.cpp` pins the two partial modes):

| Mode | First trained layer | Saved tensors | Gradient buffers | Peak SRAM |
| --- | ---: | ---: | ---: | ---: |
| `FullTraining` | 0 | 152 (the inputs of all six layers) | 64 | 1384 |
| `FrozenLayerTraining`, prefix 2 | 2 | 96 (layers 2 to 5) | 64 | 880 (936 before) |
| `LastLayerTraining` | 4 | 40 (layers 4 and 5) | 48 | 376 (504 before) |

The saving grows with the distance between the input and the first trained layer; for a
convolutional network whose head alone is trained it is most of the training memory
([`quantisation.md`](quantisation.md), section 5.2: 78088 bytes instead of 630408 for a
MobileNetV1).

## Training on 8-bit samples

```cpp
auto train_sample_u8(ConstSpan<std::uint8_t> input, ConstSpan<float> expected_output, float* loss_out = nullptr) noexcept -> Status;
```

The counterpart of `inference_u8()` ([`quantisation.md`](quantisation.md), section 3) for
training, with the same contract: the runtime owns the whole model,
`training_data_type == Int8`, and the model gives its input scale (`inputScale != 0`);
`InvalidArgument` otherwise, `BufferTooSmall` for an input span that is too short. Element
`i` of the input tensor becomes `clamp(input[i] + inputZeroPoint, -128, 127)`; everything
behind that is `train_sample()`. Losses, gradients and updates are exactly those of
`train_sample()` on the float values `input[i] * inputScale`, so the two calls can be
mixed within a micro batch. What it saves is the float copy of the sample: an 8-bit
96 x 96 RGB frame is 27648 bytes, the float32 sample that `train_sample()` takes is 110592
bytes that the application would have to provide beside the runtime.

## Loss functions

`TrainingConfig::loss` selects the loss used by `train_sample`. The default is
`LossKind::CrossEntropy`, which is what the runtime always used before the
option existed.

| `LossKind` | Model output it expects | Value for one sample | Gradient handed to the last layer |
| --- | --- | --- | --- |
| `CrossEntropy` | probabilities; model **must** end in `Softmax` | `-sum_i t_i log(clamp(p_i, 1e-7, 1))` | `p - t` at the Softmax input (fused) |
| `SoftmaxCrossEntropy` | logits; model must **not** end in `Softmax` | `-sum_i t_i log_softmax(z)_i` | `softmax(z) - t` |
| `SigmoidBinaryCrossEntropy` | logits; model must **not** end in `Softmax` | `(1/n) sum_i max(z_i,0) - z_i t_i + log1p(exp(-abs(z_i)))` | `(sigmoid(z) - t) / n` |
| `SigmoidBinaryCrossEntropy` on a model that ends in a sigmoid | probabilities `p` of the final `Sigmoid` layer or fused `Sigmoid` | `(1/n) sum_i -(t_i log(clamp(p_i, 1e-7, 1)) + (1 - t_i) log(clamp(1 - p_i, 1e-7, 1)))` | `(p - t) / n` at the sigmoid input (fused) |
| `MeanSquaredError` | anything | `(1/n) sum_i (y_i - t_i)^2` | `2 (y - t) / n` |

- `ModelRuntime::init` returns `InvalidArgument` when a training mode is
  selected and the model does not end the way the loss expects. Inference-only
  initialisation ignores the loss.
- Reductions follow the pre-v2 `loss_function.h`: MSE and sigmoid-BCE average
  over the `n` output elements, both cross-entropies sum over the classes.
  Averaging over a micro-batch still happens in `apply_updates`.
- The logit losses are numerically stable: the maximum logit is subtracted
  before `exp`, and sigmoid-BCE uses the `max(z,0) - z t + log1p(exp(-|z|))`
  form. Unlike the old code, `SoftmaxCrossEntropy` does not clip the
  probability at `1e-12`; log-sum-exp is finite for any finite logits.
- `loss_out` and `RuntimeStats::last_loss` report the selected loss.
- `SigmoidBinaryCrossEntropy` applies the sigmoid itself. A model whose last
  layer is a `Sigmoid` layer, or a `Linear`/`Conv2d` layer with a fused
  `Sigmoid`, has applied it already: the runtime then evaluates the loss on
  these probabilities and takes the gradient at the input of the sigmoid, which
  passes it through unchanged. The parameters train exactly like those of the
  same model without the sigmoid; only the model output differs (probabilities
  instead of logits). With every other loss a final sigmoid is an ordinary
  activation with its real derivative.
- `Softmax` backward: the pass-through shortcut is used only for a final
  `Softmax` combined with `CrossEntropy`. In every other position or with every
  other loss the layer applies the Jacobian-vector product
  `dx_i = y_i (g_i - sum_j g_j y_j)`.

The kernels are available directly through `edgeist/runtime/losses.hpp`
(`losses::value`, `losses::gradient`, `parse_loss_kind`).

## Optimizers

The runtime includes:

- SGD: no optimizer state;
- Momentum: one state tensor per trainable parameter;
- Adam: two state tensors per trainable parameter and the number of optimizer steps.

Optimizer memory is included in `MemoryReport::optimizer_state_bytes`.

With `g` the gradient of a step (the sum over the samples of the micro batch divided by
their number, after gradient clipping) and `t` the number of the step, counted from 1:

```
sgd        p -= lr * g
momentum   v = momentum * v + g;  p -= lr * v
adam       m = beta1 * m + (1 - beta1) * g;  v = beta2 * v + (1 - beta2) * g * g
           p -= lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + epsilon)
```

**The step number is counted.** Every call of `apply_updates()` (or
`apply_clipped_updates()`) that returns success is one optimizer step;
`RuntimeStats::optimizer_steps` is the number of steps a runtime has applied since
`init()`, and Adam's `t` of the next call is that number plus one. The sizes of the micro
batches do not matter: a shorter last batch of an epoch is step number "previous + 1" like
any other. (Up to version 2.0.0 the runtime derived `t` as `trained_samples /
accumulated_samples`, which is the step number only while all micro batches have the same
size; with batches of 4, 4 and 2 samples the third step was computed with `t = 5`. Runs
with micro batches of one size are bit-identical before and after; see `CHANGELOG.md`.)
What follows from counting:

- A call that fails is not a step. Samples of a micro batch that is given up
  (`begin_micro_batch()` again, `Coordinator::abort()`) count in
  `RuntimeStats::trained_samples` and nowhere else.
- Every partition of a model counts its own steps. They agree because every node applies
  every step: a partition without trained layers counts as well. The count is not sent
  over the wire.
- The count belongs to the optimizer state and lives where the moments live, in RAM.
  `init()` sets moments and count to zero. A checkpoint holds the trainable image only, so
  a device that boots, loads its newest checkpoint and initialises its runtime continues
  with the trained weights and an optimizer that starts at step 1 with empty moments
  (exactly as if these weights were its factory image). `CheckpointManager::load_latest()`
  into the image of a runtime that keeps running replaces the weights and nothing else:
  moments and count stay as they are. `tests/test_optimizer_steps.cpp` pins all of this.

## Micro-batch accumulation

The runtime separates gradient accumulation from parameter updates:

```cpp
runtime.begin_micro_batch();
for (std::uint32_t sample = 0; sample < cfg.micro_batch_size; ++sample) {
    runtime.train_sample(input[sample], expected[sample]);
}
runtime.apply_updates(cfg.micro_batch_size);
```

This avoids holding a full batch in memory while producing the same averaged-gradient update as a host batch loop, within normal floating-point tolerance.

`apply_updates(n)` divides the accumulated gradient by `n`, the number of samples that were
trained since `begin_micro_batch()`. `n` may differ from call to call (the last batch of an
epoch is often shorter); `TrainingConfig::micro_batch_size` is the size the application
plans with: `init` requires it to be non-zero, and no computation uses it.

## Storage backends

Trainable weights are accessed through `StorageBackend`:

- `SramStorage`: direct mutable buffer for fastest training;
- `FlashStorage`: read-only image backend for inference or target flash drivers that stage writes elsewhere;
- `ExternalMemoryStorage`: host/portable implementation for optional external memory.

`TrainingConfig::trainable_storage` declares which of these the runtime is given, and `ModelRuntime::init` enforces it:

| `StorageKind` | Backend | Training | `MemoryReport::trainable_sram_bytes` |
| --- | --- | --- | --- |
| `Sram` (default) | writable SRAM working copy | allowed; a read-only backend is rejected with `StorageError` | size of the trainable image |
| `Flash` | read-only image used in place (factory image or a checkpoint slot) | rejected with `InvalidArgument` | `0` |
| `External` | writable memory outside the internal SRAM budget | allowed; a read-only backend is rejected with `StorageError` | `0` |

## Persisting retrained weights

Training never writes flash directly. It runs on an SRAM copy, and `CheckpointManager` persists that copy on request:

```cpp
edgeist::CheckpointManager checkpoints(flash_driver, factory_image, edgeist::model_fingerprint(model_image));
checkpoints.init();
checkpoints.load_latest(sram_image);   // newest valid checkpoint for this model, else the factory image
// ... train on SramStorage { sram_image } ...
checkpoints.commit(sram_image);        // erase inactive slot, program, read back, mark valid
checkpoints.restore_factory(sram_image); // the original weights are always available
```

Two A/B slots keep the previous checkpoint intact until the new one has been verified, so a power cut during a commit leaves either the old or the new weights. A header with CRC32, sequence number and model fingerprint prevents loading damaged data or weights that belong to another model. The container layout, recovery rules and wear considerations are in [`checkpointing.md`](checkpointing.md).

Embedded targets implement the four-function `FlashDriver` interface for their flash (`platform/<family>`: ten families, listed in [`checkpointing.md`](checkpointing.md), "Drivers"); hosts and tests use `SimulatedFlashDriver`, which can inject a power loss at any byte.

## Runtime allocation policy

Training and inference calls do not allocate dynamically. The runtime may use C++ containers during `init` on host builds, but all tensor work buffers are carved from the caller-provided `ScratchArena` before execution.

## Training a quantised model

An int8 model that carries its own scales (`quantisation.md`) is trained with
`training_data_type = Int8` like an int8 model without them: gradients are float32 and
rounded to `QuantizationConfig::gradient_scale`, a weight is decoded with the weight scale
of its layer or output channel, updated in float32 and stored on the grid of that scale
again, and a float32 bias is updated as a float32 number. `Linear` layers with weight
scales are trained (the classifier head, with every optimizer); a training mode that would
train the weights of a `Conv2d` layer with weight scales is rejected at `init`. Freeze such
layers in the model or keep them out of the mode. `quantisation.md`, section 4, has the
details and the caveats.

## What can be trained

`train_sample()` trains every model that the runtime executes, with every layer type:

| Layers | In a training mode |
| --- | --- |
| `Linear`, `Conv2d` (also grouped, depthwise, pointwise, dilated, with a fused activation) | weights and bias are trained |
| `BatchNorm1d`, `BatchNorm2d` | gamma and beta are trained. Mean and variance are the stored statistics: they are used as constants, as in inference, and are never updated (a sample is one call, there are no batch statistics) |
| `LSTM`, `GRU` | trained with `bptt_window > 0` ([`recurrent_layers.md`](recurrent_layers.md)) |
| `ReLU`, `ReLU6`, `Sigmoid`, `Tanh`, `HardSigmoid`, `HardSwish`, `Flatten`, `MaxPool2d`, `AdaptiveAvgPool1d`, `AdaptiveAvgPool2d`, `Softmax`, `Add` | no parameters; the gradient passes through ([`activations.md`](activations.md), [`graph_execution.md`](graph_execution.md) for skip connections) |
| `Dropout` | active in a training call (mask from `deterministic_seed`, kept elements scaled by `1 / (1 - rate)`), the identity in inference |

The parameters are stored and trained in `training_data_type` (fp32, fp16 or int8), which
must be the encoding of the weights in the model; gradients are computed in float32 and rounded to that
type where a layer hands them on, and the optimizer state is float32.

`ModelRuntime::init` refuses a training mode, with a status that says why, for

- a loss that does not fit the last layer ([Loss functions](#loss-functions));
- a runtime that owns a layer with a fused `HardSwish` (`UnsupportedLayer`; a standalone
  `HardSwish` layer is trainable);
- a mode that would train the weights of a `Conv2d` layer with weight scales
  (`UnsupportedLayer`; [Training a quantised model](#training-a-quantised-model));
- a mode that would train a recurrent layer, or a layer in front of one, with
  `bptt_window == 0` (`InvalidArgument`);
- `StorageKind::Flash` or a read-only storage backend ([Storage backends](#storage-backends));
- a negative or non-finite `gradient_clip_norm`, a `micro_batch_size` of 0.

Every training configuration that `init` accepts computes, on any valid partitioning and
on a cluster, the bits of a single runtime. [`testing.md`](testing.md) says how this and
the agreement with the reference model are tested.

## Recommended deployment strategies

### Tiny SRAM budget

Use `InferenceOnly` or `LastLayerTraining`, SGD, and SRAM trainable storage for only the final classifier. Keep feature-extractor weights frozen in flash: export them as frozen blocks of the model image, so that the trainable image holds the classifier alone.

`LastLayerTraining` keeps memory for the backward pass of the classifier only (see [Memory of partial training](#memory-of-partial-training)): beside the activation buffers of inference it needs the saved input of the head, two gradient buffers of that size, and the gradients and optimizer state of the head. One `ModelRuntime` is enough; `train_sample_u8()` takes an 8-bit frame as it is. `quantisation.md`, section 5.2, has the numbers for a MobileNetV1 (78088 bytes with SGD). `FullTraining` trains the same blocks of such a model but plans the backward pass through all layers; do not use it when memory is tight.

### Moderate SRAM budget

Use `FrozenLayerTraining` with a frozen convolutional stem and trainable dense head: the inputs of the stem are not saved and the gradient buffers are sized for the layers from `frozen_prefix_layers` on. Use micro-batch accumulation to reduce peak activation memory.

### High endurance concern

Avoid direct per-step flash writes. Accumulate updates in SRAM and call `CheckpointManager::commit()` periodically; the two slots alternate, and every commit is verified by read-back before it is marked valid.

### External memory available

Place optimizer state and rarely accessed trainable blocks in external memory. Keep current-layer activations and gradients in SRAM scratch.

## Determinism requirements

For reproducible target training:

- set `deterministic_seed`;
- document FPU mode and compiler flags;
- avoid fast-math and uncontrolled FMA contraction during validation;
- use identical batch ordering;
- compare layer outputs after every optimizer step during bring-up.

## Validation

Every behaviour on this page has a case in the Python golden model and a C++ test that
compares the runtime with it: losses, optimizers, modes, micro batches, partial training
memory, 8-bit samples, storage backends. [`testing.md`](testing.md) lists the test
programs; `tests/test_end_to_end.cpp` trains whole networks (MobileNet-style, LSTM, GRU)
on one runtime, on partitions, on a cluster and across a checkpoint.
