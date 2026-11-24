# Recurrent layers: LSTM and GRU

The runtime executes `LSTM` (layer id 19) and `GRU` (layer id 20) layers, keeps their
state between calls if asked to, trains the layers behind them, and trains the recurrent
layers themselves with truncated back-propagation through time (BPTT). This document
describes shapes and equations, the state modes, the two training stages, gradient
clipping, what it all costs in memory, and how an application uses it.

Code: `runtime/include/edgeist/runtime/layers/recurrent_layer.hpp` and
`runtime/src/layers/recurrent_layer.cpp` (the kernels),
`runtime/include/edgeist/runtime/recurrent_plan.hpp` and `runtime/src/recurrent_plan.cpp`
(what a runtime keeps for them and which configurations work),
`runtime/src/model_runtime.cpp` (execution), `runtime/src/memory.cpp` (the memory report),
`distributed/` (protocol version 2). Tests: `tests/test_recurrent.cpp`; reference model:
`tools/golden_recurrent.py`. The byte format of the layer header and of the parameter
blocks is specified in `doc/file_format.md`, sections 6.11 and 9.

Related pages: [`on_device_training.md`](on_device_training.md) (modes, losses, optimizers),
[`activations.md`](activations.md) (the gate functions), [`convolution.md`](convolution.md)
(the shared matrix kernels), [`distributed_protocol.md`](distributed_protocol.md) (protocol
version 2), [`memory_budget.md`](memory_budget.md) (the classifiers of the worked example on
the board); index: [`README.md`](README.md).

## 1. Layers and shapes

A recurrent layer has `I` input features, `H` hidden units and `T` time steps, all fixed
by its header.

- **Input:** a sequence of `T` rows of `I` values, time major: element `(t, i)` has the
  index `t * I + i`. As a tensor shape this is `{T, 1, I}`. A model whose first layer is
  recurrent takes `T * I` floats per call.
- **Output:** with the return-sequence flag the hidden state after every step, `T` rows of
  `H` values (`{T, 1, H}`); without it the hidden state after the last step, `H` values
  (`{1, 1, H}`).
- **Stacked layers** are consecutive layers; all but the last return the sequence. Dropout
  between stacked layers is a `Dropout` layer. The exporter splits `nn.LSTM(num_layers=2)`
  this way.
- A recurrent layer can stand anywhere a layer with one input can: in front of a `Linear`
  classifier (which reads the last step, or the flattened sequence of `T * H` values),
  behind other layers, inside a skip connection (`doc/graph_execution.md`), and as the
  first or last layer of a partition.
- One layer has one direction and one batch element per call.

Parameters, as in PyTorch (`weight_ih_l0`, `weight_hh_l0`, `bias_ih_l0`, `bias_hh_l0`
copied unchanged): the weight block is `W_ih` (`G * H` rows of `I` values) followed by
`W_hh` (`G * H` rows of `H` values), the bias block `b_ih` (`G * H`) followed by `b_hh`
(`G * H`). `G` is 4 for LSTM with the gate order i, f, g, o and 3 for GRU with r, z, n.

## 2. Equations

With `x` the row of the input and `h`, `c` the state before the step:

```
LSTM   a  = W_ih x + b_ih + W_hh h + b_hh
       i  = sigmoid(a_i)    f = sigmoid(a_f)    g = tanh(a_g)    o = sigmoid(a_o)
       c' = f * c + i * g
       h' = o * tanh(c')

GRU    r  = sigmoid(W_ir x + b_ir + W_hr h + b_hr)
       z  = sigmoid(W_iz x + b_iz + W_hz h + b_hz)
       n  = tanh(W_in x + b_in + r * (W_hn h + b_hn))
       h' = (1 - z) * n + z * h
```

These are the equations of `torch.nn.LSTM` and `torch.nn.GRU`.

Order of operations. Everything is float32, one operation at a time. A gate sum is formed
by the shared matrix kernels (`doc/convolution.md`, section 5) as
`((b_ih + W_ih x) + W_hh h) + b_hh`, every product sum left to right: `matvec` for the
input side, `matvec_accumulate` for the state side, then the second bias. The two parts of
the GRU's `n` gate are separate sums, `b_in + W_in x` and `b_hn + W_hn h`. PyTorch adds the
two sides of a gate as `(W_ih x + b_ih) + (W_hh h + b_hh)`; the results differ in rounding
only. `sigmoid` and `tanh` are those of the activation module (`activations.hpp`).

## 3. Execution types

The input and output tensors of a recurrent layer are in the execution type of the
runtime (fp32, fp16 or int8), like those of every other layer. Weights and bias are read
through the typed kernels, so the parameter encodings fp32, fp16 and int8 work as they do
for `Linear`: the encoding must be the execution type, and an int8 element counts as
`q * scale` with the scales of `QuantizationConfig`.

**State, gate sums and gates are always float32.** The hidden state is rounded to the
tensor type only where it is written into the output tensor; the next time step continues
from the float32 value. In an int8 or fp16 model the recurrent layer therefore loses
precision at its input and at its output, not inside. Consequences:

- Two calls that keep the state are bit for bit one call over both sequences, in every
  execution type.
- A recurrent layer is not an integer-only layer; it needs the FPU.

## 4. State

Every recurrent layer of a runtime has a state of its own: `h`, and `c` for an LSTM.
`ModelRuntime::init` sets it to zero. `TrainingConfig::recurrent_state_mode` decides what
a call starts from:

| Mode | A call starts from |
| --- | --- |
| `RecurrentStateMode::ResetPerCall` (default) | zero: a call is one complete sequence |
| `RecurrentStateMode::KeepAcrossCalls` | the state the previous call of the same runtime left |

**A call** is one forward pass of a runtime over its layers: `inference()`,
`inference_with_trace()`, the forward pass of `train_sample()`, or `forward_partition()`
in either mode. Precisely:

- Inference and training calls share the one state. With `KeepAcrossCalls` an inference
  call between two training calls advances the state that the second training call
  starts from.
- Every sample of a micro batch is a call. With `ResetPerCall` every sample starts from
  zero. With `KeepAcrossCalls` the state runs through the samples in the order in which
  they are presented; `begin_micro_batch()` and `apply_updates()` do not touch it. After
  an update the state is still the one computed with the weights before the update.
- A model that is split into partitions has one runtime per partition, and one sample is
  one `forward_partition()` call on each of them. Every runtime keeps the state of its own
  recurrent layers; the state never crosses a partition boundary. All runtimes of a model
  must use the same mode, and then the partitioned model computes what a single runtime
  computes, in both modes.
- The backward pass is not a call. `backward_partition()`, `loss_backward_partition()` and
  `apply_updates()` neither read nor change the state.
- A call that fails may have advanced the state of some layers. With `KeepAcrossCalls`,
  call `reset_state()` before the next sequence.

`ModelRuntime::reset_state()` sets the state of all recurrent layers of the runtime to
zero. It is always available after `init`, costs one pass over the state (`S * H` values
per layer), and returns `NotInitialized` before `init`. With `ResetPerCall` and for a
model without recurrent layers it has no effect. An unknown mode makes `init` fail with
`InvalidArgument` for a model with recurrent layers.

Typical uses of `KeepAcrossCalls`:

- **Streaming inference.** Export the model with `T = 1` (or a short window) and call it
  once per sample period; `reset_state()` starts a new stream. Single-step calls compute
  the sequence bit for bit.
- **Long sequences in chunks.** Present a recording as consecutive windows of `T` steps;
  call `reset_state()` between recordings.

## 5. Training

### 5.1 Where the backward pass ends

The backward pass of a model runs from the last layer to the **first trained layer** and
stops there: no layer in front of it needs a gradient. The first trained layer follows from
the training mode (`first_trained_layer()` in `training_plan.hpp`, the one definition that
the runtime, the memory planner and the plan of the recurrent layers share). "Parameters"
are trainable parameter blocks: a layer whose blocks are frozen in the model image counts
like a layer without parameters.

| Mode | First trained layer |
| --- | --- |
| `FullTraining` | the first layer with trainable parameters |
| `FrozenLayerTraining` | the first layer with trainable parameters at or behind `frozen_prefix_layers` |
| `LastLayerTraining` | the last layer with trainable parameters |

This also holds for models without recurrent layers. Before recurrent layers were
supported, the backward pass went through all layers that a runtime owns and computed
gradients in front of the first trained layer that nobody read. Leaving them out changes
no result: losses, parameters and outputs are bit for bit what they were; last-layer and
frozen-prefix training are faster.

The memory follows the pass (`doc/on_device_training.md`, "Memory of partial training"):

- `LastLayerTraining` and `FrozenLayerTraining` save layer inputs, size the gradient
  buffers and keep gradient slots, pooling indices and dropout masks only for the layers
  from the first trained layer on. A partition in front of that layer keeps nothing for a
  backward pass. `FullTraining` always plans the pass through all layers of a range; its
  memory plan is what it was.
- A caller that passes a `grad_out` span to `backward_partition()` or
  `loss_backward_partition()` asks for the gradient at the input of the partition. It gets
  it where the pass is planned through all owned layers
  (`ModelRuntime::provides_input_gradient()`): always when a layer in front of the
  partition is trained, when the first owned layer is the first trained layer, and in
  `FullTraining`. Elsewhere the call returns `InvalidArgument`.
- A layer with a fused `HardSwish` is refused only when the planned pass runs through it
  (`activations.md`, section 4).

### 5.2 Stage 1: frozen recurrent layers (`bptt_window == 0`)

With `TrainingConfig::bptt_window == 0`, the default, recurrent layers cannot be trained
and pass no gradient. A recurrent layer in front of the first trained layer is simply part
of the forward pass, so training the layers behind the recurrent layers works:

- `LastLayerTraining` on `LSTM -> Linear` trains the classifier.
- `FrozenLayerTraining` with `frozen_prefix_layers` behind the last recurrent layer trains
  everything behind it.

A configuration that would train a recurrent layer, or a layer in front of one, is
refused: `ModelRuntime::init` and `MemoryPlanner::estimate` return `InvalidArgument`
("TrainingConfig::bptt_window is 0, ..."). The check looks at the whole model, so every
partition of a model gives the same answer. A frozen recurrent layer keeps no cache;
asking a partition for the gradient at its input when such a layer is in the way returns
`InvalidArgument` before any gradient is accumulated.

### 5.3 Stage 2: truncated BPTT (`bptt_window == K > 0`)

With a window of `K` steps every recurrent layer at or behind the first trained layer is
back-propagated through, over the last `min(K, T)` steps of its sequence:

- A training forward keeps, for these steps, the state before the step and the gates
  (the BPTT cache, section 6).
- The backward pass walks through them from the last to the first. The gradient at the
  output enters at every one of these steps (return-sequence layers) or at the last step.
- The gradients of the weights and of the bias are **summed over these steps** and added
  to the accumulators of the micro batch.
- The gradient at the input is delivered **for these steps and is zero for the steps
  before them**. A trained layer in front of the recurrent layer receives its gradient
  through the window only.
- Nothing is passed to the state before the first of these steps: the gradient is cut
  there. Output gradients of return-sequence layers in front of the window are dropped.
- `K >= T` is full back-propagation through time. The result is exactly that of every
  larger window.

What truncated BPTT computes is the derivative of the loss in which everything in front of
the window (the earlier steps of the layer and the state they leave) is held constant. The
golden model checks its gradients against finite differences of exactly that function.

**`KeepAcrossCalls` during training: the state carries over, the gradient does not.** A
training call starts from the state the previous call left and treats it as a constant.
Back-propagation never reaches into an earlier call, whatever the window is: the window
counts steps of the current call only.

All optimizers (SGD, momentum, Adam) and all losses work as for other layers; recurrent
weights and biases are ordinary trainable parameter blocks. With fp16 or int8 as training
data type the gradients that a layer hands to the layer in front of it, and the
accumulated parameter gradients, are rounded to that type as for every layer
(`apply_gradient_precision`); the gradients that travel from step to step inside a
recurrent layer are float32, like its state.

### 5.4 Gradient clipping

`TrainingConfig::gradient_clip_norm` (default 0: off) limits the L2 norm of the gradient of
a micro batch. In `apply_updates()`, before the optimizer step:

```
g      = accumulated gradient / accumulated samples     all trained layers of the model
norm   = sqrt(sum of g * g)                             float32, in the order of the layers
factor = min(1, gradient_clip_norm / (norm + 1e-6))
g      = g * factor
```

This is `torch.nn.utils.clip_grad_norm_`. It applies to every model, not only to recurrent
ones. A value that is negative or not finite makes `init` fail with `InvalidArgument` for
a training mode. Gradients that are not finite are not repaired: an infinite norm gives the
factor 0, a NaN norm the factor 1.

The norm is taken over the whole model. A runtime that owns a partition only has the
gradients of its own layers, so `apply_updates()` on a partition with clipping returns
`InvalidArgument`. A partitioned run uses three calls instead:

```cpp
float sum = 0.0F;
for (auto& runtime : partitions) {                       // in the order of the layers
    runtime.gradient_square_sum(samples, sum);           // continues the sum
}
const float factor = edgeist::ModelRuntime::gradient_clip_factor(config.gradient_clip_norm, sum);
for (auto& runtime : partitions) {
    runtime.apply_clipped_updates(samples, factor);
}
```

The sum is continued from partition to partition, so it is formed in the order in which a
single runtime forms it, and the partitioned run is bit-identical. The distributed
`Coordinator` does this in `apply_updates()` (section 7).

## 6. Memory

A recurrent layer needs three kinds of float32 memory beside its tensors. With `S = 2` for
LSTM and `S = 1` for GRU:

| What | Elements | Reported as |
| --- | --- | --- |
| State of every recurrent layer of the range | `S * H` per layer | `MemoryReport::recurrent_state_bytes`, also part of `persistent_sram_bytes` |
| Gate buffer, shared by the recurrent layers of the range | the largest of `4 * H` (inference, frozen layer) and `(4 + S) * H` (layer that is back-propagated through) | part of `temporary_bytes` |
| BPTT cache of every recurrent layer at or behind the first trained layer | `min(K, T) * (S + 4) * H` per layer | `MemoryReport::bptt_cache_bytes` |

All three are multiplied by 4 bytes. They are part of `total_peak_sram_bytes` (the state
through `persistent_sram_bytes`, the gate buffer through `temporary_bytes`) and are printed
by `to_json()`. Per cached step an LSTM keeps `h`, `c`, `i`, `f`, `g`, `o` and a GRU keeps
`h`, `r`, `z`, `n` and `W_hn h + b_hn`.

The other numbers of the report follow the usual rules, which matter for sequences:

- `activation_scratch_bytes`: two buffers of the largest tensor; the input sequence of
  `T * I` values is often the largest.
- `persistent_sram_bytes` in a training mode: the saved inputs of the layers that the
  backward pass runs through (all layers in `FullTraining`, those from the first trained
  layer on otherwise), including the whole input sequence (`T * I` values in the training
  data type) of every recurrent layer among them, although the backward pass only reads
  the rows of the window.
- `temporary_bytes` in a training mode: two float32 gradient buffers of the largest input
  or output of a layer of the backward pass, and the gate buffer.
- `gradient_bytes`: `4 * G * H * (I + H + 2)` per trained recurrent layer;
  `optimizer_state_bytes` once more for momentum and twice for Adam.

`MemoryPlanner::estimate` and `ModelRuntime::init` use the same plan
(`plan_recurrent_layers`), so the estimate is the report of the runtime and predicts the
arena use up to the padding in front of aligned blocks. The three blocks are allocated
behind all others and only when the range has recurrent layers: a model without them
reports zeros and allocates exactly what it did before.

### Worked example

A sensor classifier: 128 time steps of 9 channels, one recurrent layer with 64 hidden
units, `Linear(64, 6)`, fp32, SGD (`tests/test_recurrent.cpp` pins these numbers). The
input sequence has 1152 values, so `activation_scratch_bytes` is `2 * 1152 * 4 = 9216` in
every row.

LSTM (`G = 4`, `S = 2`; 19,200 recurrent and 390 classifier parameters, a trainable image
of 78,360 bytes):

| | Inference | Head training, `K = 0` | Full training, `K = 16` | Full training, `K = 128` |
| --- | ---: | ---: | ---: | ---: |
| `recurrent_state_bytes` (`2 * 64 * 4`) | 512 | 512 | 512 | 512 |
| gate buffer in `temporary_bytes` | 1,024 | 1,024 | 1,536 | 1,536 |
| `bptt_cache_bytes` (`K * 6 * 64 * 4`) | 0 | 0 | 24,576 | 196,608 |
| `persistent_sram_bytes` | 512 | 768 | 5,376 | 5,376 |
| `gradient_bytes` | 0 | 1,560 | 78,360 | 78,360 |
| `temporary_bytes` | 1,024 | 1,536 | 10,752 | 10,752 |
| `total_peak_sram_bytes` | 10,752 | 13,080 | 128,280 | 300,312 |

GRU (`G = 3`, `S = 1`; 14,400 recurrent parameters):

| | Inference | Head training, `K = 0` | Full training, `K = 16` | Full training, `K = 128` |
| --- | ---: | ---: | ---: | ---: |
| `recurrent_state_bytes` | 256 | 256 | 256 | 256 |
| `bptt_cache_bytes` (`K * 5 * 64 * 4`) | 0 | 0 | 20,480 | 163,840 |
| `gradient_bytes` | 0 | 1,560 | 59,160 | 59,160 |
| `total_peak_sram_bytes` | 10,496 | 12,824 | 104,472 | 247,832 |

In the full-training columns `persistent_sram_bytes` is the saved input sequence
(`1152 * 4`), the saved input of the classifier (`64 * 4`) and the state;
`temporary_bytes` is two float32 gradient buffers of 1152 values and the gate buffer. Head
training (`LastLayerTraining`) keeps memory for the backward pass of the classifier only:
its saved input (`64 * 4`) and the state, and two gradient buffers of 64 values beside the
gate buffer. (Before the memory followed the backward pass, head training saved the input
sequence as well and had gradient buffers of 1152 values: 26,392 bytes for the LSTM and
26,136 for the GRU.) With Adam, head training of the LSTM needs 16,200 bytes. The
total does not contain the SRAM copy of the trainable image (`trainable_sram_bytes`). Adam
adds `2 * gradient_bytes` of optimizer state. Head training is what a small device can
afford; full BPTT over 128 steps is dominated by the cache, and a window of 16 steps
needs an eighth of it.

## 7. Partitions and the distributed stack

A partition boundary may lie in front of or behind a recurrent layer, and a recurrent
layer may be the only layer of a partition (`doc/graph_execution.md`, section 6, for the
general rule). Each partition plans state, gate buffer and cache for its own recurrent
layers. Split at any valid cut, a model computes the bits of a single runtime for
inference and training, in both state modes.

`ModelRuntime::needs_output_gradient()` and `ModelRuntime::input_gradient_is_needed()` say
how the backward pass crosses a partition: a partition whose layers all lie in front of
the first trained layer has no backward pass (`backward_partition()` accepts an empty
gradient and only closes the pending forward) and, outside `FullTraining`, keeps no memory
for one; a partition hands the gradient at its input to the partition before it only if a
layer in front of it is trained.

On a cluster (`doc/distributed_protocol.md`, protocol version 2):

- The state stays on the node that owns the layer and is never transmitted.
  `Coordinator::reset_state()` sends `ResetState` to every worker and resets node 0.
- A node whose range holds only frozen layers, for example node 0 with the recurrent
  feature extractor and node 1 with the trained classifier, runs the forward pass, and
  `Backward` reaches it without a gradient.
- With gradient clipping the coordinator collects the sum of squares from node to node
  (`GradientNorm`) and sends the factor in `Update`.
- `Coordinator::abort()` discards the micro batch but leaves the state alone. After a
  failed sample in `KeepAcrossCalls` mode the nodes may have advanced differently: call
  `Coordinator::reset_state()`.
- Checkpoints and weight synchronisation are unchanged. Recurrent weights are blocks of
  the trainable image; the state is not part of a checkpoint.

## 8. Using it from an application

Export the model with `nmcm` (`doc/exporter.md`; `nn.LSTM`/`nn.GRU` need the `fx` front
end). Then:

```cpp
// Inference: one call per sequence of T * I floats, time major.
edgeist::TrainingConfig config;                       // InferenceOnly, ResetPerCall
runtime.init(view, storage, arena, config);
runtime.inference(sequence, output);

// Streaming: a model exported with T = 1, one call per time step.
config.recurrent_state_mode = edgeist::RecurrentStateMode::KeepAcrossCalls;
runtime.init(view, storage, arena, config);
runtime.reset_state();                                // at the start of every stream
runtime.inference(sample, output);
```

Training an LSTM or GRU classifier (`LSTM -> Linear`, logits) on the device:

```cpp
edgeist::TrainingConfig config;
config.loss = edgeist::LossKind::SoftmaxCrossEntropy;
config.optimizer = edgeist::OptimizerKind::Sgd;       // or Adam: twice the gradient memory on top
config.learning_rate = 0.01F;
config.micro_batch_size = 8;

// (a) Head training: the recurrent layer stays as exported, the classifier adapts.
config.mode = edgeist::RuntimeMode::LastLayerTraining;

// (b) Training the recurrent layer as well: a window and, usually, clipping.
config.mode = edgeist::RuntimeMode::FullTraining;
config.bptt_window = 16;                              // steps to back-propagate through; >= T: all
config.gradient_clip_norm = 1.0F;

edgeist::MemoryReport report;
edgeist::MemoryPlanner::estimate(view.info(), config, report);   // does it fit?
runtime.init(view, storage, arena, config);

runtime.begin_micro_batch();
for (std::uint32_t i = 0; i < config.micro_batch_size; ++i) {
    runtime.train_sample(sequence[i], one_hot[i], &loss);        // T * I floats, one sequence per call
}
runtime.apply_updates(config.micro_batch_size);
```

With the default `ResetPerCall` every training sample and every inference call is a
sequence that starts from zero, which is how a classifier of fixed windows is trained in
PyTorch. The trained weights are persisted like all others (`doc/checkpointing.md`).

## 9. Limits

- One direction, one layer per layer header: no bidirectional layers, no projection
  (`proj_size`), no peephole connections, no layer normalisation inside the cell.
- State and gates are float32 in every execution type; there is no integer-only recurrent
  layer. int8 weights have one scale for the layer.
- The state starts from zero or from the previous call; an application cannot set or read
  it.
- `T` is fixed by the model. Shorter sequences have to be padded, or processed step by
  step with a `T = 1` model and `KeepAcrossCalls`.
- One sequence per call; a batch is a micro batch of calls.
- Truncated BPTT cuts the gradient at the window and at the start of the call. Training
  across calls with gradients (BPTT over a kept state) is not available.
- A training forward saves the whole input sequence of every recurrent layer that the
  backward pass runs through; only the window would be needed. (Layers in front of the
  first trained layer are not saved in `LastLayerTraining` and `FrozenLayerTraining`.)
- Parameter blocks of a recurrent layer that are stored frozen in the model image are read
  in place, like those of every other layer (`doc/quantisation.md`, section 5): the weight
  block (`W_ih`, `W_hh`) and the bias block (`b_ih`, `b_hh`) are each entirely frozen or
  entirely trainable. A frozen block gets no gradient; a recurrent layer with frozen blocks
  behind the first trained layer still needs a window, because the gradient passes it.
- A recurrent layer in front of the first trained layer passes no gradient, even with a
  window: a gradient at the input of a partition cannot be asked for through it.
- When this page was written nothing had run on a board. Since then (2026-11-19 to
  2026-11-23): `train_compare` with a GRU on the MCBSTM32F200 (PASS), the stacked LSTM and
  GRU cases distributed over the five Ethernet boards, and an LSTM over six boards on
  Ethernet and WLAN ([`../examples/train_compare/README.md`](../examples/train_compare/README.md),
  section 14).

## 10. Reference model and tests

`tools/golden_recurrent.py` implements the layers, the state modes, truncated BPTT, the
training modes and gradient clipping in plain Python on top of the base model. Before it
prints a case it checks one step against its closed form, a sequence against its steps and
against two calls that keep the state, every gradient of every network against finite
differences (from zero and from a kept state), a window of `K >= T` against the full
window, shorter windows against finite differences of the network in which everything in
front of the window is constant, and the norm that clipping leaves.

`tests/test_recurrent.cpp` compares the kernels and eleven networks with these cases
(inference in fp32, fp16 and int8; 48 training cases with SGD, momentum and Adam), runs every case
over every valid partitioning and requires the bits of a single runtime, checks both state
modes and `reset_state()`, the memory plan against formulas written down in the test and
against the arena, the configurations that `init` refuses, and that models without
recurrent layers train exactly as before. A second implementation of the layers inside the
test, with plain loops and one buffer per quantity, is compared bit for bit with the
kernels for random layers and with the runtime for random stacks, including the parameters
after an SGD step. Recurrent models also run on the in-process cluster of `distributed/`,
with `Coordinator::reset_state()` and gradient clipping over several nodes.

The exporter's numpy executor is a third implementation of the same equations; the
cross-check (`tests/test_exporter_crosscheck.cpp`, feature `recurrent`) executes the
exporter's LSTM and GRU models in the runtime and compares every layer output.
