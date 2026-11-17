# Distributed execution protocol

`edgeist::distributed` runs one NMCF model on several devices. Each device
(node) executes a contiguous range of layers, a *partition*
(`runtime/include/edgeist/runtime/partition.hpp`). This document is the
specification of what the nodes send to each other. The constants live in
`distributed/include/edgeist/distributed/protocol.hpp`; the behaviour is
implemented in `distributed/src/node.cpp` and tested in
`tests/test_distributed.cpp`.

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
* Every node holds the complete NMCF image and a complete trainable image in
  SRAM, but trains only the parameters of its own layers.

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
| 4 | 1 | protocol version | `1` |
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
| `StartSession` | `0x01` | 0 → worker | `u32` model fingerprint, `u32` training-config hash, `u32` first layer, `u32` last layer (exclusive), `u32` node count (bits 0..7) and session flags (bit 8: training) | `SessionAck` |
| `SessionAck` | `0x02` | worker → 0 | `u32` committed checkpoint generation, `u32` prepared generation (0: none) | – |
| `EndSession` | `0x03` | 0 → worker | – | `Ack` |
| `Train` | `0x10` | k → k+1 | `u32` dropout RNG state, `u32` activation count `A`, `u32` target count `T`, `A`×`f32` activations, `T`×`f32` expected output | `Backward` |
| `Backward` | `0x11` | k+1 → k | `f32` loss, `u32` dropout RNG state, `u32` gradient count `A`, `A`×`f32` gradient w.r.t. the activations received in `Train` | – |
| `Inference` | `0x12` | k → k+1 | `u32` count, `f32` activations | `InferenceResult` |
| `InferenceResult` | `0x13` | k+1 → k | `u32` count, `f32` model output (relayed unchanged towards node 0) | – |
| `BeginBatch` | `0x20` | 0 → worker | – | `Ack` |
| `Update` | `0x21` | 0 → worker | `u32` accumulated samples | `Ack` |
| `Ack` | `0x30` | worker → 0 | `u32` acknowledged type, `u32` value | – |
| `Error` | `0x31` | any → requester | `u32` `edgeist::ErrorCode`, `u8` origin node, `u8` failed message type, 2 zero bytes | – |
| `ReadTrainable` | `0x40` | 0 → worker | `u32` byte offset, `u32` byte count | `TrainableData` |
| `TrainableData` | `0x41` | worker → 0 | `u32` byte offset, `u32` byte count, bytes of the trainable image | – |
| `WriteTrainable` | `0x42` | 0 → worker | `u32` byte offset, `u32` byte count, bytes | `Ack` |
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

* `InvalidModel` if the CRC-32 of its NMCF image (`model_fingerprint`) differs,
* `InvalidArgument` if `training_config_hash()` differs (mode, frozen prefix,
  loss, optimizer, learning rate, momentum, beta1, beta2, epsilon, inference
  and training value types, quantization scales, dropout seed) or if its layer
  range or node count differs,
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
negotiation.

## Checkpoint commit

`coordinator.commit()` is `sync_weights()` followed by a two-phase commit over
the A/B checkpoint slots of every node (`doc/checkpointing.md`).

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
   and no session is started.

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

Limits of a rollback: optimizer state (momentum, Adam moments and the Adam
step counter) is kept in RAM and is neither part of a checkpoint nor reset by
a rollback, exactly as on a single device that calls
`CheckpointManager::load_latest()`. To restart the optimizer as well,
re-initialise the runtimes and start a new session.

## Timeouts

| Setting | Default | Used for |
|---|---:|---|
| `NodeConfig::io_timeout_ms` | 2000 | reply to a control message; the rest of a frame once its first byte arrived |
| `io_timeout_ms` × remaining hops | – | `Backward` / `InferenceResult`: node `k` waits `io_timeout_ms × (N-1-k)` (at least one `io_timeout_ms`) for the nodes behind it |
| `NodeConfig::flash_timeout_ms` | 30000 | `Prepare`, `Commit`, `Abort` with rollback (the worker erases and programs flash before it answers) |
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
