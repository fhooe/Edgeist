# Graph execution

The runtime executes the graph that the predecessor tables of a model describe: layers
with one input, `Add` and `Mul` layers with two, and layer outputs that several later
layers read (skip connections, the squeeze-and-excitation blocks of MobileNetV3). This document describes which graphs are supported, how the runtime
keeps the tensors and gradients that a skip connection needs, what that costs in memory,
and where a model with skip connections may be cut into partitions.

Code: `runtime/include/edgeist/runtime/graph_plan.hpp` and `runtime/src/graph_plan.cpp`
(graph checks, lifetimes, hold slots, partition cuts), `runtime/src/model_runtime.cpp`
(execution), `runtime/src/layers/add_layer.cpp` and `runtime/src/layers/mul_layer.cpp`
(the `Add` and `Mul` kernels),
`runtime/src/memory.cpp` (the memory report). Tests: `tests/test_graph.cpp`; reference
model: `tools/golden_graph.py`. The byte format of the predecessor table is specified in
`doc/file_format.md`, section 8.

Related pages: [`file_format.md`](file_format.md) (predecessor tables),
[`on_device_training.md`](on_device_training.md) (training modes and their memory),
[`distributed_protocol.md`](distributed_protocol.md) (partitions on several devices),
[`architecture.md`](architecture.md); index: [`README.md`](README.md).

## 1. Tensors and layers

A model with `L` layers has `L + 1` tensors:

- tensor `0` is the model input;
- tensor `i + 1` is the output of layer `i`;
- tensor `L` is the model output.

A layer reads the tensors that its predecessor table names: `LayerInfo::predecessors[k]`
is a layer number `p` (the layer reads tensor `p + 1`) or `kPredecessorModelInput` (tensor
`0`). `input_tensor(layer, k)` and `output_tensor(layer_index)` in `graph_plan.hpp` do
this translation. Layers are executed in file order. A layer can only name earlier layers,
so the file order is a topological order of the graph and no sorting is needed.

## 2. Supported graphs

- Every layer has **one input**, except `Add` and `Mul`, which have **two**. Both inputs
  of an `Add` or a `Mul` may be the same tensor.
- The output of a layer may be read by **any number of later layers**. This covers skip
  connections (a residual block reads its input again at its `Add`), several blocks in a
  row, a tensor with three or more readers, and parallel branches that are joined by an
  `Add` (for example a convolution on the skip path).
- The **model input** is read by layer 0 only. This is a rule of the model format, which
  the reader enforces. A network whose first block has a skip connection from the input
  therefore starts with a layer that produces the block input (a stem convolution, or a
  `Flatten` layer as an identity).
- The **model output** is the output of the last layer.

Not executed, with the status that `ModelRuntime::init`, `MemoryPlanner::estimate`,
`resolve_partition` and the distributed nodes return:

| Model | Status |
| --- | --- |
| The output of a layer other than the last one is read by no layer | `UnsupportedLayer`, "the output of a layer is not read by any later layer" (`require_supported_graph`) |
| More than 16 tensors would have to be held at the same time (`kMaxHoldSlots`, section 4) | `UnsupportedLayer`, "the graph needs more tensors at the same time than the runtime can hold" (`plan_graph`) |
| A table that names the layer itself or a later layer, an `Add` as first layer, an `Add` without exactly two entries, inputs with the wrong element count | rejected by the reader (`ModelView::validate`) with `InvalidModel` or `ShapeMismatch`, as before |

Section 11 of [`file_format.md`](file_format.md) lists these rows next to everything
else that is valid but not executed.

## 3. The Add layer

`Add` (layer id 17) is the element-wise sum of two tensors with the same element count.

- Forward: `output[i] = activation(first[i] + second[i])`. The sum is formed in float32
  from the decoded inputs. The optional fused activation (the `activation` field of the
  header, the same `ActivationKind` as in `Linear` and `Conv2d`) is applied to that float
  sum, and the result is stored in the tensor's type once. In fp32 this gives the bits of
  a standalone activation layer behind the `Add`; in fp16 and int8 the sum is not rounded
  to the tensor type in between. In int8 the stored result saturates like every stored
  value.
- Backward: the gradient at the result goes to both inputs unchanged. With a fused
  activation it is first multiplied by the derivative of the activation, computed from the
  stored output of the layer, exactly as for `Linear` and `Conv2d`. A fused `HardSwish`,
  whose derivative needs the value before the activation, is therefore rejected at `init`
  for a training mode whose backward pass runs through the `Add` (`UnsupportedLayer`); a
  standalone `HardSwish` layer behind the `Add` is trainable.
- `SigmoidBinaryCrossEntropy` on a model whose last layer is an `Add` with a fused
  `Sigmoid` evaluates the loss on the probabilities and takes the gradient at the input
  of the sigmoid, as for a `Linear` layer with a fused `Sigmoid`.
- The layer has no parameters and keeps nothing for the backward pass.

### 3.1 The Mul layer

`Mul` (layer id 18) is the element-wise product of two tensors. The first input is a
channel-major tensor of `channels` x S elements (S = elements / channels, `channels` from
the header); the second has the same element count or **one value per channel**, which
then scales the S elements of its channel. The second form is the squeeze-and-excitation
of MobileNetV3: a block tensor times `HardSigmoid(fc2(ReLU(fc1(pool(x)))))`.

- Forward: `output[i] = activation(first[i] * second[j])` with `j = i` or `j = i / S`. The
  product is formed in float32 from the decoded inputs, the fused activation is applied to
  it and the result is stored in the tensor's type once, as for `Add`.
- Backward: with `g` the gradient at the product (after the derivative of a fused
  activation), the first input gets `g[i] * second[j]` and the second input gets
  `g[i] * first[i]`, summed over the S elements of a channel for one value per channel
  (in element order, starting with the first product). A layer that reads the same tensor
  twice passes back the sum of both shares, `2 * g[i] * x[i]`, at once.
- Unlike `Add`, a `Mul` needs **both inputs** for its backward pass: the training forward
  saves both (section 4.2). The share of an input that is not held is passed back last,
  because it becomes the next chain gradient; at most one input of a `Mul` can be such a
  tensor (section 4.3).
- The exporter writes `Mul` for `x * y`, `torch.mul`, `Tensor.mul` and `*=` of two tensors
  (a constant factor is not supported); a second input of shape `(C,)`, `(C, 1)` or
  `(C, 1, 1)` scales the channels of a first input with `C` channels. The operands are
  put in the order full tensor, scale, so `scale * x` (torchvision) and `x * scale` give
  the same image.

## 4. Where tensors live

### 4.1 Activation buffers and hold slots

A tensor that only the layer directly behind its producer reads never outlives that
layer. Such tensors alternate between the two **activation buffers**, each as large as the
largest tensor of the owned layer range. A plain chain consists of such tensors only, and
it is executed exactly as before graphs were supported.

A tensor with a reader further behind is **held**: its producer writes it into a **hold
slot**, every reader reads it from there, and the slot is free again after the last
reader. Nothing is copied to hold a tensor.

Hold slots are planned by `plan_graph`:

- The lifetime of a held tensor reaches from the layer that produces it to the last layer
  that reads it. (For the input of a partition: from the start of the partition.)
- Two tensors share a slot when their lifetimes do not overlap, i.e. when the last reader
  of one runs before the producer of the other. A layer that reads a held tensor and
  produces another one needs both at once, so they overlap.
- A slot is as large as the largest tensor it ever holds.
- Slots are assigned in one pass over the layers from the last to the first. A tensor is
  met at its last reader. It takes the smallest free slot that is large enough; if none
  is, the largest free slot is enlarged; if none is free, a new slot is opened.

The pass needs no memory besides a table of `kMaxHoldSlots` = 16 slots, so it runs
without the heap in `MemoryPlanner::estimate` as well. A graph that needs more than 16
slots at once is rejected. A chain needs none, a sequence of residual blocks two.

Example: two residual blocks of `Linear` layers in a row (the network `res_double` of the
tests), 9 layers, 10 tensors.

| Tensor | Elements | Produced by | Read by | Lives in |
| ---: | ---: | --- | --- | --- |
| 0 | 4 | model input | layer 0 | activation buffer |
| 1 | 8 | layer 0 `Linear` | layers 1 and 3 | hold slot 0, layers 0 to 3 |
| 2 | 8 | layer 1 `Linear` | layer 2 | activation buffer |
| 3 | 8 | layer 2 `Linear` | layer 3 | activation buffer |
| 4 | 8 | layer 3 `Add(0, 2)` | layers 4 and 6 | hold slot 1, layers 3 to 6 |
| 5 | 8 | layer 4 `Linear` | layer 5 | activation buffer |
| 6 | 8 | layer 5 `Linear` | layer 6 | activation buffer |
| 7 | 8 | layer 6 `Add(5, 3)` | layer 7 | activation buffer |
| 8 | 3 | layer 7 `Linear` | layer 8 | activation buffer |
| 9 | 3 | layer 8 `Softmax` | – (model output) | activation buffer |

Layer 3 reads tensor 1 while it writes tensor 4, so the two blocks need two slots. A
third block would use slot 0 again.

### 4.2 Training: saved tensors

The backward pass of a layer needs the input that the layer saw, and the derivative of a
fused activation is computed from the output that the layer stored. During a training
forward the runtime therefore keeps copies of tensors in the saved-activation block, each
tensor **once**, whoever and however many its readers are:

- every tensor that is the input of a layer other than `Add` (an `Add` needs neither of
  its inputs for the backward pass; a `Mul` needs both);
- the output of every layer with a fused activation, except the last layer of the owned
  range, whose output is kept as the float32 copy on which the loss is evaluated.

"Layer" means a layer that the backward pass runs through. `FullTraining` plans the pass
through all layers of the owned range; `LastLayerTraining` and `FrozenLayerTraining` plan
it from the first trained layer on, and a tensor that only layers in front of that layer
would need is not saved (`plan_backward()` in `training_plan.hpp`,
`doc/on_device_training.md`, "Memory of partial training").

In a chain with a pass through all layers these are the inputs of all layers, as before.
In a residual block the output of the last layer of the branch (without activation, read
by the `Add` only) is not saved.
`ModelRuntime::fused_activation_backward` reads the stored output from the copy of the
layer's output tensor; it does not matter whether that tensor is read by the next layer,
by a later one, by several, or by an `Add` as first or second input.

### 4.3 Training: gradients and their sum at a fork

The gradient of a tensor that is not held alternates between the two float32 gradient
buffers, as in a chain. The gradient of a held tensor is the **sum over its readers** of
the gradients they pass back. It is collected in a float32 **gradient hold slot** of the
same size as the tensor's hold slot and with the same lifetime:

- The backward pass visits the layers from the last to the first. The last reader of a
  held tensor is visited first and writes its share into the slot; every other reader adds
  its share.
- When the pass reaches the layer that produced the tensor, all readers have been
  visited and the slot holds the complete gradient at the output of that layer.
- A held tensor that was produced in front of the first layer of the backward pass has no
  gradient slot: the pass never reaches its producer, so the shares of its readers are
  dropped instead of summed.
- An `Add` that reads the same tensor with both inputs gives its share twice; a `Mul`
  gives the sum of its two shares once.
- The sum is formed in this order, reader by reader from the last to the first, the first
  input of an `Add` before its second. The golden model adds in the same order.

Gradient precision. With fp16 or int8 as training data type the runtime rounds every
gradient that a layer passes back to that type (`apply_gradient_precision`). At a fork
each share is rounded like that, and the sum is rounded again after every addition, so a
stored gradient always has the precision of the training data type. In fp32 nothing is
rounded.

## 5. Memory report

`MemoryReport` has two fields for graphs. Both are 0 for a plain chain.

| Field | Content |
| --- | --- |
| `activation_hold_bytes` | sum of the hold slots, in elements, times the element size of the activation buffers (inference data type; with a training mode the larger of inference and training data type) |
| `gradient_hold_bytes` | training modes only: the gradient slots times 4 (float32 gradients); with a backward pass through all layers the same number of elements as the hold slots |

Both are included in `total_peak_sram_bytes` and printed by `to_json()`. The other
fields keep their meaning; two of them change their value for graphs:

- `activation_scratch_bytes`: the two activation buffers of the largest tensor of the
  owned range, as before.
- `persistent_sram_bytes`: the saved tensors of section 4.2 (plus dropout masks). For a
  chain this is the saved input of every layer of the backward pass (of every layer in
  `FullTraining`, as before); for a graph it is at most that sum and usually less, because
  a tensor with several readers is saved once and the inputs of `Add` layers are not saved
  for the `Add`.
- `temporary_bytes`: the two gradient buffers, sized for the layers of the backward pass,
  and the pooling indices.
- `gradient_hold_bytes`: a held tensor gets a gradient slot when the backward pass reads
  the sum of its gradients, that is when the layer that produced it is part of the pass
  (or it is the input of a range whose pass reaches its first layer). A skip connection
  that starts in front of the first trained layer of `LastLayerTraining` or
  `FrozenLayerTraining` keeps its hold slot for the forward pass and no gradient slot.
  With a pass through all layers the gradient slots are the hold slots, as before.

For a plain chain in inference and in `FullTraining` every number of the report and the
arena use of `ModelRuntime::init` are what they were before graphs were executed;
`tests/test_graph.cpp` compares them with the earlier formulas and with numbers from an
earlier build. The two partial training modes need less since the memory follows the
backward pass; the same test states their formulas.

`MemoryPlanner::estimate` and `ModelRuntime::init` plan with the same function
(`plan_graph`), so the estimate is what `init` takes from the arena, apart from the
padding in front of the aligned blocks (at most `alignof(max_align_t) - 1` bytes each).
One buffer has never been part of the report and still is not: the index scratch of a
`MaxPool2d` layer when the runtime is initialised for inference only (4 bytes per output
element of the largest pooling layer).

Example: `res_double` from section 4.1 in fp32.

| | Inference | Full training, SGD |
| --- | ---: | ---: |
| `activation_scratch_bytes` | 64 | 64 |
| `activation_hold_bytes` | 64 | 64 |
| `gradient_hold_bytes` | 0 | 64 |
| `persistent_sram_bytes` | 0 | 188 |
| `gradient_bytes` | 0 | 1420 |
| `temporary_bytes` | 0 | 64 |
| `total_peak_sram_bytes` | 128 | 1864 |

The 188 bytes are tensors 0, 1, 2, 4, 5, 7 and 8 (47 elements): tensors 3 and 6 are read
by an `Add` only, and tensor 9 is the model output.

## 6. Partitions

A partition owns a contiguous layer range `[first, last)` (`partition.hpp`). **One tensor
crosses a partition boundary: the output of the last layer before it.** A model can be cut
in front of layer `b` exactly when no layer from `b` on reads a tensor older than that
output, i.e. when every layer `c >= b` only reads tensors `>= b`. In a chain every
boundary is a valid cut. In a model with skip connections a cut may lie in front of a
block (the tensor that crosses is the block input, which the block reads twice) or behind
its `Add`, but not inside the block.

- `is_valid_partition_cut(info, boundary)` answers the question for one boundary;
  boundary 0 and boundary `L` (the ends of the model) are always valid.
- `valid_partition_cuts(info, cuts, count)` lists the valid boundaries strictly inside the
  model in ascending order.
- `resolve_partition` rejects a range whose first or last boundary is not valid with
  `ErrorCode::InvalidArgument`: "partition starts inside a skip connection: ..." or
  "partition ends inside a skip connection: ...". `ModelRuntime::init` and
  `MemoryPlanner::estimate` return that status for such a partition.
- The distributed nodes resolve their partition table with the same function:
  `validate_partition_table`, `Node::arena_bytes` and `Node::init` (coordinator and
  workers) return the status before anything is allocated or sent.

The valid cuts of `res_double` are 1, 4, 7 and 8: in front of the first block, between
the blocks, behind the second block and in front of the `Softmax` layer.

The examples that split a model across nodes (`examples/distributed_host`, the
NUCLEO-H563ZI firmware) divide the layers evenly by default and move each boundary to the
closest valid cut: `default_partitions()` in `examples/common/include/default_partitions.hpp`.
For `res_double` and three nodes that gives the boundaries 4 and 7 instead of 3 and 6.

Inside its range a partition executes its part of the graph like a whole model. When a
partition starts at a block, its input is a held tensor: the input is written into the
hold slot directly, and the gradient that the partition hands back
(`backward_partition`, `loss_backward_partition`) is the sum over the readers of that
tensor. A model that is split at valid cuts computes the same bits as a single runtime,
for inference and for training; the tests check this for every valid cut.

Each partition plans its own hold slots, for the tensors that are held inside its range.

## 7. Limits

- A layer whose output nobody reads makes the model unexecutable (section 2); an exporter
  must not write such layers.
- At most 16 tensors can be held at the same time (`kMaxHoldSlots`).
- An `Add` does not write its result in place of a held input. Two blocks in a row
  therefore need two hold slots where an in-place `Add` would need one.
- The activation buffers are sized by the largest tensor of the range even when that
  tensor is held.
- In a training mode a held tensor that is also saved for the backward pass exists
  twice during the forward pass, in its hold slot and in the saved-activation block. The
  hold slot is what inference with the same runtime uses.
- The index scratch of `MaxPool2d` for inference is not part of the memory report
  (section 5).
- Skip connections cannot cross a partition boundary (section 6). A block is executed by
  one node.

## 8. Reference model and tests

`tools/golden_graph.py` executes graphs on top of the layer functions of
`tools/python_golden_model.py`: forward, backward with the gradient of a tensor summed
over its readers, and training with the existing losses and optimizers. Before it prints
a case it checks that a chain executed as a graph equals the base model, that `Add(x, x)`
equals a layer with doubled parameters, and that every gradient of every network agrees
with finite differences. Its networks: a residual block of `Linear` layers, a
convolutional block as in MobileNetV2 with `groups = 1`, two blocks in a row, an `Add`
with a fused ReLU, a tensor with three readers, a tensor that one `Add` reads twice, two
parallel branches, an `Add` with a fused `Sigmoid` as last layer, and five networks with
`Mul`: an excitation of `Linear` layers with a held first input, one with a held gate and
a fused `Tanh` on the `Mul`, a squeeze-and-excitation block with one value per channel,
the same with a held scale inside a residual block, and tensors multiplied with
themselves.

`tests/test_graph.cpp` compares the runtime with these cases (inference in fp32, fp16 and
int8, the trace, training with SGD and Adam), compares graphs with chains that compute the
same, checks the memory plan against the arena, runs every training mode over every valid
cut, and runs residual models on the in-process cluster of `distributed/`. It also
generates random graphs and compares the runtime, bit for bit, with a second executor in
the test that keeps every tensor and every gradient in a buffer of its own: outputs,
traces, the loss and the gradient at the model input.
