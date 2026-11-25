# Plan: MobileNet, GRU and LSTM support

This file is the shared specification for the work that adds MobileNet (V1, V2),
GRU and LSTM support on top of the restored v2 feature set. It fixes the
interfaces that several work packages depend on, so that they can be built
independently and merged afterwards. Section 8 records what was actually built.

Branch: `feat/mobilenet-gru-lstm`, based on `feat/restore-v2-lost-features`
(`40e09c3`), which is based on `main` (`c31c625`).

## 1. Goals and non-goals

Goals:

- MobileNetV1: grouped convolution with more than 255 groups, ReLU6, fast
  depthwise and pointwise paths, int8 with per-layer and per-channel scales.
- MobileNetV2: execution of a graph with skip connections (`Add`), memory
  planning by tensor lifetime, partition cuts that respect skips.
- GRU and LSTM: sequence input, recurrent layers with state, inference and head
  training first, truncated backpropagation through time second.
- A shared activation-function module used by standalone activation layers, by
  fused activations in `Conv2d`/`Linear`, by the recurrent gates and by the BCE loss.
- Exporter (`nmcm`) support for all of the above.

Non-goals for this round: MobileNetV3 (`Mul`, squeeze-and-excitation),
bidirectional or projected recurrent layers, fully integer recurrent layers,
`Conv1d`, `Embedding`, asymmetric padding, integer-only requantisation.

## 2. Rules that apply to every work package

These carry over from the restore work and are not negotiable:

1. No regressions: the presets `host-debug`, `host-release`, `asan`, `ubsan`
   and `inference-only` build without warnings and all tests pass
   (`tools/run_host_presets.sh`).
2. Conventions: `Status` return values, `noexcept`, `Span`/`ConstSpan`, no
   exceptions, no RTTI; C++20; code must also compile for Cortex-M33 with
   `-fno-exceptions -fno-rtti` (no host-only headers in `runtime/`).
3. No heap allocation inside inference or training calls. Memory comes from the
   `ScratchArena` at `init`; `std::vector` is acceptable only where the existing
   code already uses it at init time (model parsing, per-layer offset tables).
4. Training stays optional: everything training-only is behind
   `EDGEIST_ENABLE_TRAINING`; the `inference-only` preset must not compile it.
5. No silent settings: a behaviour that changes results is an explicit field
   with a documented default; a model or configuration that asks for something
   unsupported fails at `init` (or at validation) with a `Status` that says why.
6. Every new numerical behaviour gets a golden-model case and a C++ test that
   compares against it. Golden cases for a topic live in
   `tools/golden_<topic>.py` (module exporting `CASES`; it may
   `import python_golden_model` for helpers). The whole `--case all` run is
   executed by every test binary and must stay fast (a few seconds in total).
7. New C++ tests go into their own `tests/test_<topic>.cpp`, registered with
   `edgeist_add_test`. Shared builders go into `tests/test_support.hpp` in a
   clearly delimited section per topic.
8. Third-party code (`third_party/`) is not modified.
9. Conventional Commits, one commit per coherent step, each ending with the
   two trailer lines given in the task description. No push, no changes to the
   git configuration, no rewriting of existing commits.

## 3. Model format: layout 3

The 8-byte `version` field of the model header holds ASCII `MM.mm.pp`. The
reader derives the layout from the major number:

| `version` major | Layout | Meaning |
| --- | --- | --- |
| not two ASCII digits, or `00` to `02` | 2 | everything exactly as before this work (existing models, the placeholder `00.00.00`, test models with `02.00.00`) |
| `03` | 3 | the layout described here |
| above `03` | – | rejected with a `Status` |

Both layouts are parsed into the same `LayerInfo`/`ModelInfo`; the rest of the
runtime never looks at raw headers of a specific layout. Writers (test
builders, `nmcm`, tools) write layout 3 by default and keep a layout-2 mode for
the compatibility tests.

### 3.1 Changes relative to layout 2

All structs stay `#pragma pack(1)`, little endian.

- Layer prefix: `id: u8`, `layerNr: u16`, `predecessorNr: u8` (was `u8`,
  `u8`, `u8`). `layerNr` still equals the position in the offset table.
  `kMaxLayerCount` becomes 4096.
- Every layout-3 layer header ends with a quantisation trailer:

  ```
  struct TensorQuant {          // 12 bytes
      float         outputScale;        // 0.0 = not specified (use QuantizationConfig)
      std::int16_t  outputZeroPoint;    // int8 zero point of the layer output
      std::uint16_t weightScaleCount;   // 0 = not specified, 1 = per layer, channelsOut = per channel
      std::uint32_t weightScalesOffset; // float32[weightScaleCount], same addressing as ParamOffsets
  };
  ```

- The model header gains, after the existing prefix fields:
  `inputScale: float32` (0.0 = not specified), `inputZeroPoint: i16`,
  `reserved: u16` (0).
- `Conv2d`: `groups` becomes `u16`; after `dataEncoding` come
  `biasEncoding: u8` (a `DataEncodingId`) and `activation: u8` (an
  `ActivationKind`).
- `Linear`: after `dataEncoding` come `biasEncoding: u8` and `activation: u8`.
- In layout 2, `biasEncoding` is implied to equal `dataEncoding` and
  `activation` is `None`.

### 3.2 Layer ids

| Id | Layer | Header | Layouts |
| --- | --- | --- | --- |
| 1 to 11 | existing layers | existing headers (layout 3: new prefix, trailer, fields above) | 2, 3 |
| 12 | `ReLU6` | unary | 2, 3 |
| 13 | `Sigmoid` | unary | 2, 3 |
| 14 | `Tanh` | unary | 2, 3 |
| 15 | `HardSigmoid` | unary | 2, 3 |
| 16 | `HardSwish` | unary | 2, 3 |
| 17 | `Add` | binary | 3 |
| 18 | `Mul` | binary (reserved in this round; executed since the MobileNetV3 work, see `graph_execution.md` section 3.1) | 3 |
| 19 | `LSTM` | recurrent | 3 |
| 20 | `GRU` | recurrent | 3 |

Binary header (after the prefix): `dimensionInputX: u32` (elements of the first
input and of the output), `dimensionInput2X: u32` (elements of the second
input; equal to the first for `Add`), `channels: u16`, `activation: u8`,
`reserved: u8`, then the trailer. `predecessorNr` must be 2.

Recurrent header (after the prefix): `inputSize: u16` (I), `hiddenSize: u16`
(H), `timeSteps: u32` (T), `flags: u8` (bit 0: return the whole sequence;
other bits 0), `dataEncoding: u8`, `biasEncoding: u8`, `reserved: u8`,
`weightsAmountFrozen: u32`, `weightsAmountTrainable: u32`,
`biasAmountFrozen: u32`, `biasAmountTrainable: u32`, `ParamOffsets`, trailer.

- Weights block: `W_ih` (G·H rows × I columns) followed by `W_hh` (G·H × H),
  row major. Bias block: `b_ih` (G·H) followed by `b_hh` (G·H). G is 4 for
  LSTM with gate order i, f, g, o and 3 for GRU with gate order r, z, n — the
  PyTorch layout, so an exporter copies tensors unchanged.
- Equations are PyTorch's. For GRU:
  `n = tanh(W_in x + b_in + r * (W_hn h + b_hn))`, `h' = (1 - z) * n + z * h`.
- Tensor shapes: a sequence is stored time major, one row of I features per
  step. As a `TensorShape` this is `{channels = T, height = 1, width = I}`, so
  the usual channel-major element order `t * I + i` applies. The output is
  `{T, 1, H}` with the return-sequence flag and `{1, 1, H}` (last step)
  without it. A model whose first layer is recurrent has `channelsIn = T`,
  `dimensionInputX = I`, `dimensionInputY = 1` in the model header.
- Stacked recurrent networks are consecutive layers; all but the last return
  the whole sequence.

### 3.3 Predecessors

The predecessor table (one `u16` per predecessor, directly after the layer
header) keeps its existing meaning; the work package for graph execution
documents the convention for the model input in `doc/file_format.md` and makes
the runtime use the table. Until then a model whose table is not the plain
chain is rejected at `init`.

## 4. Runtime interfaces fixed up front

Activation module (`edgeist/runtime/activations.hpp`, in the runtime library):

```
enum class ActivationKind : std::uint8_t {
    None = 0, ReLU = 1, ReLU6 = 2, Sigmoid = 3, Tanh = 4, HardSigmoid = 5, HardSwish = 6,
};
```

- One kernel pair per function: value, and derivative. The derivative is
  computed from the output for every function except `HardSwish`, which needs
  the input.
- `HardSigmoid(x) = ReLU6(x + 3) / 6`, `HardSwish(x) = x * ReLU6(x + 3) / 6`.
- A fused `activation` in `Conv2d`, `Linear` or `Add` is applied to the float
  result of the layer before it is written in the tensor's type. In fp32 this
  is bit-identical to the standalone layer placed directly behind it; in fp16
  and int8 the intermediate value is not rounded to the tensor type in
  between. Fused `HardSwish` in a layer that gradients must pass through is
  rejected at `init`.
- Derivative at the kinks: 0 for `ReLU` (at 0), `ReLU6` (at 0 and 6) and
  `HardSigmoid` (at -3 and 3); `HardSwish` uses its middle branch on the closed
  interval [-3, 3].

`LayerInfo` additions (filled by the reader for both layouts): `layer_nr` as
`u16`, `predecessors` (the first two table entries), `activation`,
`bias_encoding`, `output_scale`, `output_zero_point`, `weight_scale_count`,
`weight_scales_offset`, and for recurrent layers `input_size`, `hidden_size`,
`time_steps`, `return_sequences`. `ModelInfo` gains `format_layout`,
`input_scale`, `input_zero_point`.

Configuration additions in `TrainingConfig`:

| Field | Default | Meaning |
| --- | --- | --- |
| `recurrent_state_mode` | `RecurrentStateMode::ResetPerCall` | `ResetPerCall`: every inference or training call starts from a zero state. `KeepAcrossCalls`: the state carries over until `ModelRuntime::reset_state()`. |
| `bptt_window` | 0 | 0: recurrent layers cannot be trained; a mode that would train one fails at `init`. K > 0: backpropagation through the last K steps of the sequence (K ≥ T is full BPTT). |
| `gradient_clip_norm` | 0.0 | 0: off. Above 0: the accumulated gradient of a micro batch is scaled so that its global L2 norm does not exceed this value before the optimizer step. |

New public calls: `ModelRuntime::reset_state()`, and
`ModelRuntime::inference_u8(ConstSpan<std::uint8_t> input, Span<float> output)`
for 8-bit pixels (requires int8 inference and an input scale in the model; the
quantised input is `clamp(pixel + inputZeroPoint, -128, 127)`, so the model's
input scale is in pixel units and any mean/std normalisation is folded into
the first layer by the exporter).

Quantisation semantics when a model carries scales:

- Activations: `real = (q - zeroPoint) * scale` per tensor.
- Weights: symmetric; `real = q * weightScale[c]` with one scale per output
  channel (or one per layer).
- Bias of a layer with weight scales: stored as float32 (`biasEncoding`).
- A model without scales (`outputScale == 0`, `weightScaleCount == 0`) behaves
  exactly as before, using the global `QuantizationConfig`.

`MemoryReport` gains `recurrent_state_bytes` (also counted in
`persistent_sram_bytes`) and `bptt_cache_bytes`.

Distributed protocol: one new message that resets the recurrent state on all
nodes, and a new protocol version in the hello. Checkpoints and weight
synchronisation are unchanged (they carry the trainable image only).

## 5. Work packages

| WP | Content | Mainly touches | Runs |
| --- | --- | --- | --- |
| 1 | Activation module, standalone layers 12 to 16, BCE uses the shared sigmoid | `activations.*`, `layers/`, `model_format.*`, `model_runtime.cpp` | first |
| 2 | Layout 3 reader and writer-side test builders, `LayerInfo` additions, fused activation in `Conv2d`/`Linear` (forward and backward), `tools/validate_model.py`, `doc/file_format.md` | `model_format.*`, `model_runtime.cpp`, `tests/test_support.hpp` | after 1 |
| 3 | Graph execution from the predecessor table, `Add`, memory planning by lifetime, gradient summation at forks, partition-cut validation | `model_runtime.*`, `memory.*`, `partition.*` | after 2, parallel to 4 and 5 |
| 4 | Golden cases and tests for grouped convolution (depthwise, pointwise, grouped, more than 255 groups), fast depthwise and pointwise paths, per-encoding inner loops, shared matrix-vector kernel in `Linear` | `layers/conv2d_layer.*`, `layers/linear_layer.*` | after 2, parallel to 3 and 5 |
| 5 | Exporter: layout 3 writer, new layers, framework-neutral graph representation with passes (BatchNorm folding, activation fusion, splitting stacked recurrent layers, quantisation calibration), `torch.fx` front end | `nmcm/` | after 2, parallel to 3 and 4 |
| 6 | LSTM and GRU execution, state and state mode, head training, BPTT, gradient clipping, protocol reset message | new `layers/` files, `model_runtime.*`, `memory.*`, `training_config.hpp`, `distributed/` | after 3, parallel to 7 |
| 7 | Quantisation from the model: zero point, per-layer and per-channel scales, float bias, `inference_u8` | `numeric.*`, `model_runtime.*`, `layers/conv2d_layer.*`, `layers/linear_layer.*` | after 3 and 4, parallel to 6 |
| 8 | End-to-end tests (MobileNetV1-like, MobileNetV2-like, int8, GRU and LSTM classifiers, exporter round trip), memory report check for the board, README and `doc/` | `tests/`, `doc/`, `README.md` | last |

Until a later package implements it, a model that uses a not yet supported
feature is rejected at `init` with `ErrorCode::Unsupported` (or the closest
existing code): `Add`, `Mul`, `LSTM`, `GRU`, a non-chain predecessor table,
quantisation scales in the model.

## 6. Verification

- `tools/run_host_presets.sh` configures, builds and tests all five host
  presets and prints one line per preset; `PRESETS="host-debug"` restricts it.
- The firmware (`nucleo-h563zi-*` presets) cannot be built in the development
  sandbox used for this work (no `arm-none-eabi-gcc`); nothing here has run on
  hardware. Anything that could only be checked on the board is listed in
  section 8.
- PyTorch is not available in that sandbox either. Exporter code that needs
  `torch` at run time is kept thin and is listed in section 8 as not executed.

## 7. Decisions taken while fixing this plan

1. The layout number follows the `version` field. Existing test models already
   carry `02.00.00`, so the new layout is 3, not 2.
2. Depthwise and pointwise convolution stay parameter combinations of `Conv2d`
   (no new layer ids); fast paths are selected from the parameters.
3. A sequence is stored time major as `{T, 1, I}` so that no second element
   order is needed in the runtime.
4. Quantised layers keep the float rescale after the integer accumulation; the
   target has an FPU.
5. `Mul` only reserves its id; MobileNetV3 is out of scope for this round. (Done later: `Mul` and MobileNetV3-Small are supported, see `graph_execution.md` section 3.1.)

## 8. Status

State of the branch at version 2.1.0. Sections 1 to 7 are the plan as it was fixed
before the work; this section says what was built, where it deviates, and what is not
verified. The reference documentation is in the pages that each entry names
([`README.md`](README.md) is the index).

> **Update of 2026-11-24.** Sections 8.1 to 8.3 are the state of 2026-11-19, before the
> first board ran, and are kept as they were written. Since then the firmware is built
> with `arm-none-eabi-gcc` 14.2 and runs on thirteen boards, clusters of boards included;
> `Mul` and MobileNetV3-Small are supported; the runtime computes its elementary functions
> itself, so every board gives the bits of the PC; the tests that need PyTorch ran with
> PyTorch 2.15; the host suite has 101 tests (90 without training). The current account is
> [`../README.md`](../README.md), "Verification status"; the current list of open work is
> [`roadmap.md`](roadmap.md). Section 8.4 below says what became of each open point.

### 8.1 What holds for all work packages

- **Tested on the host only.** All five presets build without warnings and pass
  (`tools/run_host_presets.sh`; 59 tests, 56 in `inference-only`), on x86-64 Linux with
  g++ 13.3.
- **Never built with `arm-none-eabi-gcc`.** The compiler was not available. The firmware
  was compiled for the Cortex-M33 with `-fno-exceptions -fno-rtti` and linked with clang
  18 as a stand-in cross compiler, without a C library (default application in release
  and debug; the `train_compare` application for its default cases). The CI job
  `firmware`, which uses the GNU toolchain, has not run on these sources.
- **Never run on hardware.** No timing, no memory measurement, no console output and no
  network traffic of a board exists for this version. Every memory number is a number of
  the memory planner (which the host tests compare with what `init` takes from the
  arena), every time is a time of the host.
- **PyTorch was never available.** The two PyTorch front ends of the exporter and the
  PyTorch backend of `examples/train_compare` have only been exercised against a stand-in
  for the PyTorch API (`nmcm/tests/fake_torch.py`) and against hand-written `torch.fx`
  traces. The tests that need real PyTorch exist and skip themselves.
- **Host timings** (`doc/convolution.md`, section 6) were taken in a shared two-core
  virtual machine; they vary by about 10 % between runs and say nothing about the
  microcontroller.

### 8.2 Work packages

**WP 1: activation module.** Built as planned: `activations.hpp` with value and
derivative kernels for scalars, float spans and typed tensors, the standalone layers 12 to
16, the BCE loss on the shared sigmoid ([`activations.md`](activations.md)). Decisions:
derivatives come from the output except for `HardSwish`; kinks take the flat side; `ReLU`
and `ReLU6` on int8 tensors with equal scales stay on the integer grid.

**WP 2: layout 3.** Built as planned: reader for layouts 2 and 3 into one `LayerInfo`,
writers in the test builder and in `tools/`, `tools/validate_model.py` for both layouts,
fused activations in `Linear` and `Conv2d` ([`file_format.md`](file_format.md)).
Deviations: the ids 12 to 16 are also valid in layout 2; a fused `HardSwish` makes `init`
refuse every training mode of a runtime that owns the layer, not only the modes whose
gradient passes it; the status for unsupported features is `UnsupportedLayer`. Found on
the way: `validate_model.py` of `c31c625` rejected every valid model, and sigmoid-BCE on a
model that ends in a sigmoid applied the sigmoid twice (both fixed).

**WP 3: graph execution.** Built as planned: execution of the predecessor table, `Add`
with a fused activation, hold slots by tensor lifetime, gradient sums at forks, partition
cuts that respect skips ([`graph_execution.md`](graph_execution.md)). Decisions and
limits: the model input is read by layer 0 only (a rule of the format); at most 16 tensors
are held at once; an `Add` never writes in place; a layer whose output nobody reads makes
a model unexecutable. `resolve_partition` rejects a range that cannot be planned, so the
memory planner, the runtime and the distributed nodes give the same answer.

**WP 4: convolution.** Built as planned: golden cases and tests for grouped, depthwise,
pointwise and dilated convolution with up to 300 groups, loops per case and per data type,
matrix kernels shared by `Linear` and the recurrent layers
([`convolution.md`](convolution.md)). Decision: the fast loops keep the order of summation
of the reference loop, so their results are bit for bit the old ones; this rules out
SIMD-style reordering, blocking and im2col. Not verified: speed on the Cortex-M33; the
code-size table of the page comes from clang objects, not from the GNU toolchain.

**WP 5: exporter.** Built as planned: a framework-neutral graph, a numpy reference
executor, passes (BatchNorm folding, activation fusion, splitting of stacked recurrent
layers, int8 calibration) that are verified with the executor, writer and reader for both
layouts, front ends for forward hooks and `torch.fx` ([`exporter.md`](exporter.md)).
Deviations: the previous encoder classes were replaced, not extended, and six defects of
the previous exporter were found and are listed in section 10 of that page; the default of
`--frozen_placement` stayed `trainable`. Verified: every model of the cross-check is read
and executed by the C++ runtime and compared layer by layer with the executor. Not
verified: everything that needs PyTorch (see 8.1); `nmcm_generator` and `nmcm_packer` were
not run.

**WP 6: recurrent layers.** Built as planned: `LSTM` and `GRU` kernels, state per layer
with both state modes and `reset_state()`, head training, truncated BPTT, gradient
clipping for every model, the reset message in the protocol
([`recurrent_layers.md`](recurrent_layers.md)). Deviations: protocol version 2 has two
new messages, not one (`ResetState` and `GradientNorm`, which collects the norm for
clipping across nodes), and `Update` carries the clip factor; state and gates are float32
in every data type; a model with recurrent layers must not carry quantisation scales; a
recurrent layer in front of the first trained layer passes no gradient, with any window.

**WP 7: quantisation from the model.** Built as planned: zero points, scales per tensor,
weight scales per layer and per channel, float32 bias, `inference_u8`
([`quantisation.md`](quantisation.md)). Added beyond the plan: `train_sample_u8`, and
**frozen parameter blocks** that are read in place from the model image, so that the
trainable image, its SRAM copy and a checkpoint hold the trainable blocks only.
Deviations: the weights of a `Conv2d` layer with weight scales cannot be trained (the
classifier head, a `Linear` layer, can); `MemoryPlanner::estimate` nevertheless plans such
a configuration, which `init` then refuses. Two deviations of the exporter's int8
simulation from the runtime were found by the cross-check and corrected in the exporter.

**WP 8: end-to-end verification and documentation.** End-to-end tests of whole networks
on one runtime, on partitions, on the loopback cluster, over TCP and across a checkpoint
(`tests/test_end_to_end.cpp`); the board budget of the reference models pinned against the
memory planner ([`memory_budget.md`](memory_budget.md)); a comparison with the published
runtime on layout-2 models, bit for bit, with every difference listed
([`testing.md`](testing.md), section 4); README, changelog and the pages `activations.md`,
`architecture.md`, `testing.md`, `memory_budget.md`. Found and fixed in this package: the
time step of Adam was derived from the number of trained samples, which is the step number
only for batches of one size; it is now counted (`CHANGELOG.md`).

### 8.3 Built beyond the plan

- **Memory of partial training.** `LastLayerTraining` and `FrozenLayerTraining` keep
  memory for the backward pass from the first trained layer on (`training_plan.hpp`;
  [`on_device_training.md`](on_device_training.md)). Head training of the int8 MobileNetV1
  reference model needs 78,088 bytes of arena instead of the 630,408 bytes of a pass
  through all layers. A caller that asks a partition for a gradient outside the planned
  pass gets `InvalidArgument`.
- **`examples/train_compare`** and the firmware application `train_compare`: the same
  training on the PC and with the runtime, compared step by step
  (`examples/train_compare/README.md`).
- **Default partition tables** of the firmware and of `examples/distributed_host` that
  respect the valid cuts of a model.

### 8.4 Open

- (Done by hand since 2026-11-19; the CI job is still open.) Build the firmware with
  `arm-none-eabi-gcc` (CI) and run it on a NUCLEO-H563ZI: the default application, the
  `train_compare` cases, a cluster of boards
  ([`stm32h563zi.md`](stm32h563zi.md), `examples/train_compare/README.md`, section 8).
- (Done on 2026-11-24 with PyTorch 2.15, all passing.) Run the exporter tests and the
  `train_compare` tests with PyTorch
  (`nmcm/tests/test_frontend_torch.py`, `examples/train_compare/tests/test_torch.py`).
- (Partly done.) Run a real network: torchvision's pretrained MobileNetV2 and
  MobileNetV3-Small run in the camera application, on the Raspberry Pi Zero W with the
  bits of the PC (`examples/camera/README.md`). The reference models of
  [`memory_budget.md`](memory_budget.md) have still not been executed with trained weights.
- `MemoryPlanner::estimate` should refuse what `init` refuses (training the weights of a
  `Conv2d` layer with weight scales).
- (Done.) A fused `HardSwish` in front of the first trained layer no longer makes `init`
  refuse `LastLayerTraining` and `FrozenLayerTraining`: the check covers the layers of the
  planned backward pass ([`activations.md`](activations.md), section 4).
- Of the non-goals of section 1, `Mul` and MobileNetV3 have been added since. Still open:
  integer-only requantisation, quantised recurrent layers, `Conv1d`, `Embedding`.
