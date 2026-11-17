# On-device training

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

Supported modes:

- **InferenceOnly:** no gradient buffers, no optimizer state, smallest RAM footprint.
- **FullTraining:** all trainable parameter layers are eligible for gradient accumulation.
- **LastLayerTraining:** only the last parameterized layer is updated.
- **FrozenLayerTraining:** layers before `frozen_prefix_layers` are excluded from updates.

## Loss functions

`TrainingConfig::loss` selects the loss used by `train_sample`. The default is
`LossKind::CrossEntropy`, which is what the runtime always used before the
option existed.

| `LossKind` | Model output it expects | Value for one sample | Gradient handed to the last layer |
| --- | --- | --- | --- |
| `CrossEntropy` | probabilities; model **must** end in `Softmax` | `-sum_i t_i log(clamp(p_i, 1e-7, 1))` | `p - t` at the Softmax input (fused) |
| `SoftmaxCrossEntropy` | logits; model must **not** end in `Softmax` | `-sum_i t_i log_softmax(z)_i` | `softmax(z) - t` |
| `SigmoidBinaryCrossEntropy` | logits; model must **not** end in `Softmax` | `(1/n) sum_i max(z_i,0) - z_i t_i + log1p(exp(-abs(z_i)))` | `(sigmoid(z) - t) / n` |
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
- Adam: two state tensors per trainable parameter and a timestep.

Optimizer memory is included in `MemoryReport::optimizer_state_bytes`.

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

Embedded targets implement the four-function `FlashDriver` interface for their flash (`platform/stm32h5` for the STM32H5 family); hosts and tests use `SimulatedFlashDriver`, which can inject a power loss at any byte.

## Runtime allocation policy

Training and inference calls do not allocate dynamically. The runtime may use C++ containers during `init` on host builds, but all tensor work buffers are carved from the caller-provided `ScratchArena` before execution.

## Currently integrated graph-level training path

The generic `ModelRuntime::train_sample` path supports Linear/ReLU/Flatten/Softmax graphs with fully trainable contiguous float32 parameter blocks. This covers the common last-layer and small-MLP adaptation cases used on constrained devices.

Layer kernels and validation are present for Conv2D, BatchNorm, pooling, dropout, and adaptive pooling. Full mixed-graph training for Conv2D/BatchNorm/pooling/dropout is staged behind the same layer-kernel interfaces and memory planner, but target deployments should validate these paths layer-by-layer before enabling full graph updates.

## Recommended deployment strategies

### Tiny SRAM budget

Use `InferenceOnly` or `LastLayerTraining`, SGD, and SRAM trainable storage for only the final classifier. Keep feature-extractor weights frozen in flash.

### Moderate SRAM budget

Use `FrozenLayerTraining` with a frozen convolutional stem and trainable dense head. Use micro-batch accumulation to reduce peak activation memory.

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

## edgeist_V2 full-network training validation

The test suite now includes a full Linear/ReLU/Linear/Softmax training case. The C++ runtime and the Python golden model execute the same three SGD update steps and compare losses, final trainable parameters, and final inference output. This validates the generic full-training path for contiguous trainable Linear/ReLU/Flatten/Softmax graphs.
