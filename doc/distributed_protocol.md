# Distributed execution protocol

`edgeist::distributed` runs one NMCF model on several devices. Each device
(node) executes a contiguous range of layers, a *partition*
(`runtime/include/edgeist/runtime/partition.hpp`). This document is the
specification of what the nodes send to each other. The constants live in
`distributed/include/edgeist/distributed/protocol.hpp`; the behaviour is
implemented in `distributed/src/node.cpp` and tested in
`tests/test_distributed.cpp`.

Related pages: [`transports.md`](transports.md),
[`checkpointing.md`](checkpointing.md) (the slots behind `Prepare` and
`Commit`), [`graph_execution.md`](graph_execution.md) (section 6: where a model
may be cut), [`recurrent_layers.md`](recurrent_layers.md) (section 7: state and
clipping on a cluster), [`stm32h563zi.md`](stm32h563zi.md) (a cluster of
boards); index: [`README.md`](README.md).

## Topology and roles

```
 input ──► node 0 ──Train──► node 1 ──Train──► … ──► node N-1   (loss here)
           coord.  ◄Backward─        ◄Backward─
              │                                          ▲
              └────────── control messages ──────────────┘   (0 ↔ every worker)
```

* Node `k` owns partition `k`. The partition table (`NodeConfig::partitions`)
  must cover the model without gaps, start at layer 0 and end at the last
  layer. 1 to 16 nodes (`kMaxNodes`).
* **Node 0 is the coordinator.** It owns the model input, the training loop and
  every control decision. All other nodes are **workers**: they only answer
  requests.
* Data travels along the chain `0 → 1 → … → N-1` and back, as in the pre-v2
  `Model::Train(…, Start, Stop, com_t*)`. Control messages go directly from
  node 0 to each worker.
* The loss is computed only by the node that owns the last layer. Its value is
  carried back to node 0 inside `Backward`.
* Every node trains only the parameters of its own layers. A node holds either
  the complete NMCF image and the complete trainable image, or the **partition
  image** of its own layers ([`file_format.md`](file_format.md), section 3.3):
  the headers and predecessor tables of all layers, the parameter blocks of its
  own, and as trainable image (in SRAM) the window of its layers in the complete
  trainable image. With partition images a model can be larger than any one
  node; "Partition images" below says what changes.

Streams are provided by a `Transport`
(`distributed/include/edgeist/distributed/transport.hpp`): reliable, ordered
byte streams between node indices. Connection roles are fixed so that no
configuration can deadlock: **the node with the lower index listens, the node
with the higher index connects**, and both then exchange an 8-byte hello
(magic `0x49484745` "EGHI", node index, node count, protocol version, one zero
byte) and reject a peer whose index, node count or protocol version does not
match.

## Frame format

Every message is one frame: a 20-byte header followed by the payload. All
integers and IEEE-754 floats are **little-endian**, whatever the CPU is.

| Offset | Size | Field | Value |
|---:|---:|---|---|
| 0 | 4 | magic | `0x50444745` (bytes `45 47 44 50`, "EGDP") |
| 4 | 1 | protocol version | `2` (see "Protocol versions" below) |
| 5 | 1 | message type | see below |
| 6 | 1 | sender | node index of the sender |
| 7 | 1 | flags | `0` |
| 8 | 4 | sequence | operation counter chosen by the coordinator; every reply echoes it |
| 12 | 4 | payload length | bytes that follow the header |
| 16 | 4 | CRC-32 | over header bytes 0..15 followed by the payload |

The CRC is the reflected CRC-32 (polynomial `0xEDB88320`, initial value and
final XOR `0xFFFFFFFF`), the same function the checkpoint container uses
(`edgeist::crc32`).

A receiver rejects a frame with

* `ProtocolError` — wrong magic or version, a sender field that differs from
  the stream the frame arrived on, or a payload larger than the receiver's
  frame buffer. The stream position is unknown afterwards; the connection has
  to be re-established.
* `ChecksumMismatch` — header and payload were read completely but the CRC
  does not match. The stream stays aligned, so the receiver answers with an
  `Error` frame and keeps serving.

Each node sizes its single frame buffer at `Node::init()` from the partition
table (largest of: its input or output activation plus the model output, a
256-byte weight chunk). `Node::arena_bytes()` returns the amount taken from the
`ScratchArena`. Nothing is allocated afterwards. Nodes with wide layers
therefore have larger buffers than nodes with narrow ones; a node never sends a
peer more than that peer's buffer holds, because activation sizes follow from
the partition table and weight chunks have one cluster-wide size (below).

## Messages

| Type | Code | Direction | Payload | Reply |
|---|---:|---|---|---|
| `StartSession` | `0x01` | 0 → worker | `u32` model fingerprint, `u32` training-config hash, `u32` first layer, `u32` last layer (exclusive), `u32` node count (bits 0..7) and session flags (bit 8: training; bit 9: the coordinator synchronises complete images, `NodeConfig::sync_full_image`) | `SessionAck` |
| `SessionAck` | `0x02` | worker → 0 | `u32` committed checkpoint generation, `u32` prepared generation (0: none) | – |
| `EndSession` | `0x03` | 0 → worker | – | `Ack` |
| `Train` | `0x10` | k → k+1 | `u32` dropout RNG state, `u32` activation count `A`, `u32` target count `T`, `A`×`f32` activations, `T`×`f32` expected output | `Backward` |
| `Backward` | `0x11` | k+1 → k | `f32` loss, `u32` dropout RNG state, `u32` gradient count `A`, `A`×`f32` gradient w.r.t. the activations received in `Train`; `A` is 0 when no layer of node `k` or in front of it is trained | – |
| `Inference` | `0x12` | k → k+1 | `u32` count, `f32` activations | `InferenceResult` |
| `InferenceResult` | `0x13` | k+1 → k | `u32` count, `f32` model output (relayed unchanged towards node 0) | – |
| `BeginBatch` | `0x20` | 0 → worker | – | `Ack` |
| `Update` | `0x21` | 0 → worker | `u32` accumulated samples, `f32` gradient clip factor (1.0: no clipping) | `Ack` |
| `ResetState` | `0x22` | 0 → worker | – | `Ack` |
| `GradientNorm` | `0x23` | 0 → worker | `u32` accumulated samples, `f32` sum of squared gradients so far | `Ack` whose value is the bit pattern of the continued sum (`f32`) |
| `Ack` | `0x30` | worker → 0 | `u32` acknowledged type, `u32` value | – |
| `Error` | `0x31` | any → requester | `u32` `edgeist::ErrorCode`, `u8` origin node, `u8` failed message type, 2 zero bytes | – |
| `ReadTrainable` | `0x40` | 0 → worker | `u32` byte offset, `u32` byte count | `TrainableData` |
| `TrainableData` | `0x41` | worker → 0 | `u32` byte offset, `u32` byte count, bytes of the trainable image | – |
| `WriteTrainable` | `0x42` | 0 → worker | `u32` byte offset, `u32` byte count, bytes | `Ack` |

The byte offsets of `ReadTrainable`, `TrainableData` and `WriteTrainable` are
offsets in the **complete** trainable image, also for a node that holds a
partition image; such a node answers for the bytes of its window and turns any
other range down with `Error(OutOfBounds)`.
| `Prepare` | `0x50` | 0 → worker | `u32` checkpoint generation | `Ack` |
| `Commit` | `0x51` | 0 → worker | `u32` checkpoint generation | `Ack` |
| `Abort` | `0x52` | 0 → worker | `u32` flags (bit 0: reload weights from the last committed checkpoint) | `Ack` |

Activations, gradients and targets are always `float32` on the wire,
independent of the model's parameter encoding (int8, fp16, fp32). Weight bytes
are the raw bytes of the trainable image in its NMCF encoding.

`Train` carries the expected output with the activations so that only node 0
needs the data set. It also carries the state of the dropout mask generator:
the generator is a single sequence that the single-device runtime advances
layer by layer, so each node continues where its predecessor stopped and hands
the state back in `Backward`. That is what makes a partitioned run with
dropout bit-identical to a single-device run.

### Mapping from the pre-v2 protocol

The old firmware (`examples/legacy/MC-Code/Allgemein/Retraining/inc/Protocol.h`
in `ee2dd89`) sent a bare `uint32_t` command followed by untyped data, with no
length check, checksum or acknowledgement.

| Pre-v2 | Now |
|---|---|
| `Start_Training` (local trigger of the training loop) | `StartSession` + `SessionAck`; the loop itself is the caller's code on node 0 |
| `Train` + length + activations + expected output | `Train` |
| gradient returned as raw bytes on the same socket | `Backward` |
| `initGradients()` at the start of each batch (local on every board) | `BeginBatch` |
| `Update` + batch size (broadcast) | `Update` |
| `Safe_and_Swap` (erase, save own weights, exchange them) | `Prepare` / `Commit` / `Abort` |
| `New_Sender`, `Write_Flash`, `Finished_Write_Flash`, `End_Update` (weight exchange of `UpdateFlash`) | `ReadTrainable`, `TrainableData`, `WriteTrainable` |
| `Inference` (local loop over embedded samples) | `Inference` / `InferenceResult` along the chain |
| `while(1);` on any error | `Error` frame, `Abort`, `EndSession` |

## Sessions

A worker is a state machine with two states.

```
            StartSession ok                    EndSession
   Idle ─────────────────────► InSession ─────────────────► Idle
     ▲   StartSession refused      │  any request: handled, answered
     └─────────────────────────────┘  with its reply or with Error
```

`StartSession` is the handshake. A worker refuses it with

* `InvalidModel` if the identity of its model differs: the CRC-32 of the complete
  NMCF image (`complete_model_fingerprint`: `model_fingerprint` of the image for
  a complete image, `completeModelCrc` of the partition descriptor for a
  partition image, so that both kinds of node agree on the same model),
* `InvalidArgument` if it holds a partition image and the coordinator
  synchronises complete images (session flag bit 9),
* `InvalidArgument` if `training_config_hash()` differs (mode, frozen prefix,
  loss, optimizer, learning rate, momentum, beta1, beta2, epsilon, inference
  and training value types, quantization scales, dropout seed, recurrent state
  mode, BPTT window, gradient clip norm) or if its layer range or node count
  differs,
* `DisabledFeature` if a training session is requested from a build with
  `EDGEIST_ENABLE_TRAINING=OFF`.

`micro_batch_size` is not part of the hash: the coordinator states the number
of accumulated samples in every `Update`.

Outside a session every request except `StartSession` is answered with
`Error(NotInitialized)`. Inside a session a worker accepts `Train` and
`Inference` only from its predecessor in the chain and every other request
only from node 0 (`ProtocolError` otherwise). Sequence numbers must increase;
a repeated or older number is answered with `Error(ProtocolError)`, which makes
a replayed frame harmless. `StartSession` resets the worker's sequence counter,
its gradient accumulators and any error state.

### Training

One micro-batch on the coordinator:

```cpp
coordinator.begin_micro_batch();            // BeginBatch to every worker
for (each sample) {
    coordinator.train_sample(x, y, &loss);  // Train down the chain, Backward up
}
coordinator.apply_updates(samples);         // Update to every worker
```

The calls have the meaning of the `ModelRuntime` calls of the same name. The
result is bit-identical to a single device that runs
`begin_micro_batch`/`train_sample`/`apply_updates` on the whole model, for
SGD, momentum and Adam (`tests/test_distributed.cpp`,
`tests/test_partition.cpp`).

**Frozen nodes.** The backward pass of a model ends at its first trained
layer. A node sends the gradient at its input in `Backward` only if a layer in
front of its partition is trained (`ModelRuntime::input_gradient_is_needed()`);
otherwise the gradient count is 0 and the frame carries the loss and the RNG
state only. A node whose partition lies entirely in front of the first trained
layer, for instance the frozen feature extractor of last-layer training or a
recurrent layer without a BPTT window, runs its forward pass and closes the
sample without a backward pass; in `LastLayerTraining` and
`FrozenLayerTraining` its runtime keeps no memory for one either
(`on_device_training.md`, "Memory of partial training"). Both sides derive the count from the model and
the training configuration, which the handshake has compared; a frame with
another count is a `ProtocolError`.

**Gradient clipping.** With `TrainingConfig::gradient_clip_norm > 0` the norm
is taken over the gradients of all nodes. `apply_updates()` first forms the sum
of the squared averaged gradients: node 0 starts it with its own layers
(`ModelRuntime::gradient_square_sum()`), then sends `GradientNorm` with the sum
so far to worker 1, which continues it with the gradients of its layers and
returns it in the value of its `Ack`, then to worker 2, and so on. The sum is
thus formed element by element in layer order, as on a single device. Node 0
computes the factor `min(1, clip / (sqrt(sum) + 1e-6))` and sends it in
`Update`; every node applies it with `ModelRuntime::apply_clipped_updates()`.
Without clipping no `GradientNorm` is sent and the factor is 1.0. A failure
while the sum is collected leaves all weights untouched (`needs_abort()`, no
forced rollback).

### Recurrent state

The hidden and cell state of a recurrent layer (`doc/recurrent_layers.md`)
lives on the node that owns the layer and is never transmitted. With
`RecurrentStateMode::KeepAcrossCalls` every node carries the state of its own
layers from one `Train` or `Inference` to the next.
`coordinator.reset_state()` sends `ResetState` to every worker and calls
`ModelRuntime::reset_state()` on node 0: afterwards the state of every
recurrent layer of the model is zero. It needs a session, works in inference
and training sessions and in both state modes, may be called while
`needs_abort()` is set, and is idempotent; if a worker does not answer, the
other nodes are still reset and the error is returned. `abort()` does not
reset the state: after a failed sample in `KeepAcrossCalls` mode the nodes may
have advanced differently, so call `reset_state()` before the next sequence.
The state is not part of a checkpoint.

### Inference

`coordinator.inference(input, output)` runs node 0's layers, sends
`Inference` down the chain and receives the model output in
`InferenceResult`. It works in an inference-only build and during a training
session.

### Weight synchronisation

`coordinator.sync_weights()` reads from every worker the parameter blocks of
that worker's layers (`ReadTrainable`/`TrainableData`) into node 0's trainable
image. With `NodeConfig::sync_full_image` (default) it then writes to every
worker the blocks that worker does not own (`WriteTrainable`), so each board
holds the complete trained model, as the old `UpdateFlash` did. Ranges larger
than one chunk are split. The chunk size is the payload capacity of the
smallest frame buffer in the cluster minus the 8-byte range header (at least
256 bytes); every node derives it from the partition table, so it needs no
negotiation. `sync_weights()` needs the complete trainable image on node 0;
with a partition image it returns `InvalidArgument`.

`coordinator.read_trainable(offset, destination)` copies a range of the
complete trainable image from the node that trains it: from node 0's own image,
or with `ReadTrainable` from the worker whose window holds it. The range must
lie in the window of one node. A coordinator that holds a partition image reads
the trained parameters of the others this way, piece by piece, without a copy
of the complete image (the device program of `examples/train_compare` logs them
so).

`coordinator.push_trainable(offset, bytes)` goes the other way: it writes a range of node 0's
trainable image to the workers whose images hold it, with `WriteTrainable`: to every worker with
`sync_full_image`, else to the worker in whose window the bytes lie. It is for parameters that did
not come from the session's training: the factory weights again (the sensor application's
`forget` in a cluster: node 0 copies its factory image and pushes it), or weights a tool put into
node 0's image. It needs a session and the complete trainable image on node 0; the optimizer
state of the nodes stays as it is (`test_weights_from_outside_reach_every_node`).

### Partition images

A node may hold the partition image of its layers instead of the complete
images ([`file_format.md`](file_format.md), section 3.3; written by
`edgeist::write_partition_image` or the exporter's `write_partition`). Every
layer header is part of every image, so every node resolves the whole partition
table (`describe_partition`), plans the frame buffers and computes the window
of every node (`trainable_window`): the windows of the table lie one behind the
other and form the complete trainable image. A node's runtime executes exactly
the layers of its partition image (`resolve_partition`). What changes:

| | Complete images | Partition images |
| --- | --- | --- |
| model image of a node | the whole model | headers of all layers, parameters of its own |
| trainable image in SRAM | the complete one | the window of its layers (empty for a node that trains nothing) |
| `StartSession` fingerprint | `model_fingerprint` of the image | `completeModelCrc` of the descriptor (the same value) |
| `NodeConfig::sync_full_image` | default `true` | must be `false` (`Node::init` returns `InvalidArgument` otherwise) |
| `sync_weights()` | collects into node 0 | `InvalidArgument` on a node 0 with a partition image |
| reading trained parameters | node 0's image after `sync_weights()` | `read_trainable()` from the nodes that train them |
| `commit()` | `sync_weights()`, then every node commits its image | every node commits the parameters it holds |
| repair at `start_session()` | from the node with the newest generation | not possible (no node holds another node's parameters): `ProtocolError`, as without `sync_full_image` |

The kinds may be mixed. A node 0 with the complete images and workers with
partition images is a cluster whose coordinator keeps a copy of everything:
`sync_weights()` collects the trained parameters into its image and its
checkpoint holds the complete model, while every worker holds and commits its
own window only (`sync_full_image` false).

Recurrent weights and biases are parameter blocks like all others
(`W_ih` and `W_hh` are the weight block, `b_ih` and `b_hh` the bias block of
the layer): they are synchronised and committed without any special case.

## Checkpoint commit

`coordinator.commit()` is `sync_weights()` followed by a two-phase commit over
the A/B checkpoint slots of every node (`doc/checkpointing.md`). A node 0 with a
partition image skips `sync_weights()`: every node commits the parameters it
holds, a node whose window is empty a checkpoint of 0 bytes, so that all nodes
keep the same generations.

1. **Prepare.** Node 0 writes the new image into its inactive slot with
   `CheckpointManager::prepare(image, generation)`: erased, programmed and read
   back, but without the commit marker, so a reboot still loads the old
   generation. It then sends `Prepare(generation)`; every worker does the same
   with its own image and acknowledges.
2. **Commit point.** When all workers acknowledged, node 0 calls
   `finalize()`, which programs its own commit marker. From this moment the
   generation is decided.
3. **Commit.** Node 0 sends `Commit(generation)`; every worker finalizes its
   prepared slot and acknowledges.

The generation number is one more than the highest generation any node
reported, so it is the same on all nodes.

| Failure | Outcome |
|---|---|
| Any `Prepare` fails or times out, or node 0's own `finalize()` fails | Node 0 discards its prepared slot and sends `Abort`. **No node switches.** `commit()` returns the error; training state is untouched and `commit()` can be repeated. |
| A `Commit` is lost or a worker resets after the commit point | That worker boots with the old generation and still holds the prepared slot. `commit()` returns the error. The next `start_session()` completes the commit (below). |
| Node 0 resets between Prepare and its own `finalize()` | Nobody committed. The next `start_session()` tells workers with a prepared slot to `Abort`. |

### Reconciliation at `start_session()`

Each `SessionAck` reports the worker's committed and prepared generation.
Node 0 then makes all nodes agree before the session is usable:

1. Node 0 discards a prepared slot of its own (it never reached the commit
   point).
2. A worker whose prepared generation equals node 0's committed generation
   missed the `Commit`: node 0 sends `Commit` again (**roll forward**). The
   worker finalizes the slot and reloads its SRAM image from it.
3. Any other prepared slot is discarded with `Abort`.
4. If the committed generations still differ (a board was replaced, a flash
   was erased), the node with the highest generation is the source of a
   **repair**: node 0 reads its complete image if the source is a worker,
   writes the image to all other nodes and commits it everywhere as generation
   `highest + 1`. Repair needs a `CheckpointManager` on node 0 and
   `sync_full_image`; otherwise `start_session()` fails with `ProtocolError`
   and no session is started. A cluster of partition images cannot be
   repaired this way: the parameters of a node exist on that node only.

`Coordinator::generation()` returns the generation all nodes agree on
(0: factory weights).

## Errors and recovery

A worker never stops on a failed request. It answers with `Error` and waits
for the next one; the coordinator decides. An `Error` that came from further
down the chain is passed on with the *origin* node unchanged, so node 0 knows
which node failed (`NodeStats::last_error_origin`).

| Event | What the coordinator sees | State afterwards |
|---|---|---|
| Corrupted frame anywhere on the chain | `train_sample()` returns `ChecksumMismatch` | `needs_abort()`; weights unchanged on all nodes |
| Layer or loss error on a worker | `train_sample()` returns that error | `needs_abort()`; weights unchanged |
| Worker does not answer | `Timeout`, or `TransportError` if the stream is down | `needs_abort()`; weights unchanged |
| `apply_updates()` fails on any node | the error | `needs_abort()`; some nodes may have applied the step, so the next `abort()` **always** rolls back |

Weights change only in `apply_updates()`. A failure during the forward or
backward pass of a micro-batch therefore leaves the SRAM weights of every node
as they were after the previous update, and the committed checkpoints are
never touched outside `commit()`.

While `needs_abort()` is set, `begin_micro_batch`, `train_sample`,
`apply_updates`, `sync_weights` and `commit` return `InvalidArgument`.
`coordinator.abort()` sends `Abort` to every worker: gradient accumulators are
cleared and prepared checkpoint slots discarded. With `rollback_weights`, or
automatically after a failed `apply_updates()`, every node also reloads its
last committed checkpoint into SRAM. After a successful `abort()` the
micro-batch is repeated from its first sample
(`test_corrupted_frame_aborts_the_batch_and_training_recovers`).

If `abort()` cannot reach a worker, the session stays unusable. The remaining
nodes keep their committed generation; after the failed node is back,
`start_session()` re-synchronises everything.

Limits of a rollback: optimizer state (momentum, Adam moments and the count of
optimizer steps, `RuntimeStats::optimizer_steps`) is kept in RAM and is
neither part of a checkpoint nor reset by a rollback, exactly as on a single
device that calls `CheckpointManager::load_latest()`. Every node counts the
`Update` messages it has applied; the count is not sent over the wire. While
every `Update` reaches every node the counts are equal, and a micro-batch that
is aborted before its `Update` changes nothing (an aborted batch is not a
step). After an `Update` that reached only some of the nodes, the nodes that
applied it have made one optimizer step more than the others: their moments
contain the gradient of the step that was rolled back and their Adam step
number is one ahead, on every later step. The weights are consistent again
after the rollback, the optimizers are not. To restart the optimizer on all
nodes, re-initialise the runtimes (`ModelRuntime::init`, then `Node::init`)
and start a new session; the cluster then trains like a single device that
starts from the committed weights
(`test_cluster_rollback_keeps_the_optimizer_state_and_reinit_restarts_it` in
`tests/test_optimizer_steps.cpp`).

## Timeouts

| Setting | Default | Used for |
|---|---:|---|
| `NodeConfig::io_timeout_ms` | 2000 | reply to a control message; the rest of a frame once its first byte arrived |
| `io_timeout_ms` × remaining hops | – | `Backward` / `InferenceResult`: node `k` waits `io_timeout_ms × (N-1-k)` (at least one `io_timeout_ms`) for the nodes behind it |
| `NodeConfig::flash_timeout_ms` | 30000 | `Prepare`, `Commit`, `Abort` with rollback (the worker erases and programs flash before it answers) |
| `NodeConfig::session_timeout_ms` | 30000 | `SessionAck` of each worker in `start_session()`: a worker answers only once its streams to all other nodes are up, which after a node restarted can take seconds longer than one control message |
| `Worker::serve(idle_timeout_ms)` | caller | how long a worker waits for the next request |

`Worker::serve()` returns `Timeout` when nothing arrives for the idle time and
`TransportError` when the stream to the coordinator (or the node's own link)
is down. Losing the next or previous node of the chain does not end the loop:
requests that need the missing node fail and are reported, and node 0 can
still abort or end the session. A node that stops in the middle of a frame is
reported as `TransportError`, never as an idle timeout.

All timeouts are checked by the transport; the protocol code never blocks
without one. On bare metal the `lwip_tcp` and `w5500` transports poll the
network stack inside `recv`/`poll_any`.

## Protocol versions

The version is the fifth byte of every frame and the seventh byte of the hello
of the socket transports. A node accepts its own version only; nodes of
different versions refuse each other's hello, and a frame of another version is
a `ProtocolError`.

| Version | Change |
|---:|---|
| 1 | first version of the v2 protocol |
| 2 | `ResetState` and `GradientNorm` are new; `Update` carries the gradient clip factor behind the sample count (8 bytes instead of 4); `Backward` carries no gradient when nothing in front of the sender is trained; the configuration hash covers `recurrent_state_mode`, `bptt_window` and `gradient_clip_norm` |

## What is tested

`tests/test_distributed.cpp` (CTest `edgeist_distributed_tests`) runs every
worker on its own thread over the in-process `host_loopback` transport, which
can corrupt or drop one chosen frame and disconnect a node.
`tests/test_posix_tcp.cpp` runs the same protocol over real TCP sockets on
`127.0.0.1`, and the CTest `edgeist_distributed_host_demo` runs it across three
processes (`examples/distributed_host`).

* frame encoding, CRC, magic, sender and size checks, hello and peer-table
  helpers;
* distributed inference equal to single-device inference for fp32, fp16 and
  int8 models on 1, 2 and 3 nodes (also in the `inference-only` preset);
* training on 2 and 3 nodes for an MLP, a small CNN and an MLP with dropout,
  with SGD and Adam: losses, final parameters and inference output
  bit-identical to one device and within 1e-5 of
  `tools/python_golden_model.py` (`dist_mlp_sgd`, `dist_mlp_adam`,
  `dist_conv_sgd`, `dist_conv_adam`, `dist_dropout_sgd`);
* after `commit()` the SRAM image and the flash checkpoint of every node equal
  the single-device parameters;
* handshake refusal for another model, another training configuration and
  another partition table;
* weight synchronisation and repair between nodes whose frame buffers differ
  in size;
* corrupted frame, node failure in the middle of a batch, failed update with
  forced rollback;
* power loss on a worker's flash during Prepare (nobody switches), lost
  `Commit` (rolled forward by the next session), erased flash on two of three
  nodes (repaired from the third).

`tests/test_partition_images.cpp` (CTest `edgeist_partition_image_tests`) runs
clusters whose nodes hold partition images:

* inference and training (SGD, momentum, Adam; a residual graph, frozen
  features with a trained head on the last node, stacked recurrent layers with
  BPTT and gradient clipping) on two nodes at every valid cut and on one node
  per segment: losses, outputs and parameters bit-identical to one device;
* `read_trainable()` of the complete trained image in pieces of every size,
  and the refusal of a range that crosses two windows;
* `commit()`: every node's checkpoint is its window of the trained image (nodes
  with an empty window included), and after a reboot of all boards from their
  checkpoints the cluster continues with the trained model;
* a node 0 with the complete images and workers with partition images:
  `sync_weights()` collects, node 0's checkpoint holds the complete model;
* the handshake: `sync_full_image` refused on a node with a partition image and
  by such a worker in `StartSession`, the partition image of another model
  refused with `InvalidModel`, and a worker answers for its own window only.

`tests/test_recurrent.cpp` runs recurrent models on the same in-process
cluster:

* inference with both state modes and `Coordinator::reset_state()` on 1 to 4
  nodes in fp32, fp16 and int8, bit-identical to one runtime;
* twelve training runs (frozen recurrent layers on nodes without a backward
  pass, full and truncated BPTT across nodes, state kept across training
  calls, gradient clipping with the norm over two and three nodes), each with
  weight synchronisation and a commit: losses, parameters, the SRAM image and
  the flash checkpoint of every node bit-identical to one device;
* protocol version 2 in frames and in the hello, refusal of version 1, and of
  a session between nodes whose BPTT windows differ.
