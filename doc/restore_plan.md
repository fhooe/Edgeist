# Restore plan: features lost in the v2 refactor

This plan covers bringing back the device-side and distributed parts of Edgeist
(F1–F7) on top of the v2 runtime. The old implementations at `ee2dd89` are a
behavioural reference only; nothing is copied from their hot paths.

## 1. What exists today (HEAD `c31c625`)

- `runtime/` (`edgeist::runtime`): typed int8/fp16/fp32 kernels, `ModelView`
  validation, `ScratchArena`, `ModelRuntime` with `InferenceOnly`,
  `FullTraining`, `LastLayerTraining`, `FrozenLayerTraining`.
- Training is hard-wired to cross-entropy on probabilities; `Softmax` backward
  is a pass-through.
- `StorageBackend` has SRAM/flash/external classes, but nothing persists
  weights; `TrainingConfig::trainable_storage` is never read.
- Host examples only; no MCU target, no transports, no distributed code.

## 2. API changes

### Runtime (`runtime/`)

| Area | Change |
| --- | --- |
| `status.hpp` | New `ErrorCode`s: `Timeout`, `TransportError`, `ProtocolError`, `ChecksumMismatch` (+ `to_string`). |
| `training_config.hpp` | `enum class LossKind { CrossEntropy, SoftmaxCrossEntropy, MeanSquaredError, SigmoidBinaryCrossEntropy }`, `TrainingConfig::loss` (default `CrossEntropy`). |
| `losses.hpp` (new) | `losses::value`, `losses::gradient`, `parse_loss_kind`, `loss_kind_name`. Pure kernels, no allocation. |
| `layers/softmax_layer.hpp` | `SoftmaxLayer::backward_from_input` (real Jacobian-vector product computed from the saved logits). |
| `partition.hpp` (new) | `PartitionConfig { first_layer, last_layer }`, `ForwardMode`. |
| `model_runtime.hpp` | `init(..., PartitionConfig)` overload; `forward_partition`, `backward_partition`, `loss_backward_partition`; accessors for partition sizes, dropout RNG state and trained-sample count. Existing `init/inference/train_sample/apply_updates` keep their signatures and behaviour. |
| `memory.hpp` | `MemoryPlanner::estimate(..., PartitionConfig, ...)` overload; `MemoryReport::trainable_sram_bytes` (new key, existing keys unchanged). |
| `checkpoint.hpp` (new) | `FlashDriver`, `FlashGeometry`, `CheckpointManager`, `SimulatedFlashDriver`, `crc32`, `model_fingerprint`. |

### New libraries

| Target | Contents | Built for |
| --- | --- | --- |
| `edgeist::distributed` | `Transport`, wire protocol, `Coordinator`, `Worker` | host + MCU |
| `edgeist::transport_host_loopback` | in-process transport with fault injection | host |
| `edgeist::transport_posix_tcp` | TCP over BSD sockets | host (Linux/macOS) |
| `edgeist::transport_lwip_tcp` | lwIP raw-API TCP, cooperative polling | MCU (+ host loopback-netif test) |
| `edgeist::transport_w5500` | WIZnet socket layer behind `SpiBus`/`ChipSelect` | MCU + host compile check |
| `edgeist::platform_stm32h5` | HAL flash driver, DWT timing | MCU |

### New executables / presets

- `examples/desktop`: full MNIST train/eval CLI (`--validate-only` keeps the
  old behaviour).
- `examples/distributed_host`: N processes over `posix_tcp`.
- `examples/stm32-h563zi`: NUCLEO-H563ZI firmware.
- Presets `stm32h563zi-debug`, `stm32h563zi-release`
  (`cmake/toolchains/arm-none-eabi-gcc.cmake`).

## 3. Decisions on ambiguous points

1. **Loss/model compatibility is only checked when training is requested.**
   Inference-only users of a logits model with the default config must keep
   working exactly as today.
2. **`SoftmaxCrossEntropy` uses log-sum-exp without the old `1e-12` clip.** The
   old code clipped the probability before `log`; log-sum-exp is finite for any
   finite logits, so the clip is unnecessary. Values agree with the old
   formula whenever the old clip was inactive.
3. **Reduction** follows the old `loss_function.h`: MSE and sigmoid-BCE average
   over output elements, both cross-entropies sum over classes. Batch averaging
   stays in `apply_updates`.
4. **The old desktop gradient is not reproduced.** At `ee2dd89` the Softmax
   layer subtracted the target from the *loss gradient* (`softmax(p) - 2y`), and
   the reported loss was softmax-CE applied to probabilities. The new CLI uses
   the mathematically correct fused gradient `p - y`; the parity check reports
   both programs' accuracy on identical inputs.
5. **`trainable_storage` is wired, not removed.** `Sram`/`External` require a
   writable backend when training; `Flash` is inference-only (training is
   rejected with `InvalidArgument`) and pairs with
   `CheckpointManager::map_latest` for execute-in-place inference, which is what
   the old `inferenceFlash`/`inferenceSram` split offered. The planner reports
   the SRAM working copy in `trainable_sram_bytes`.
6. **Checkpoints store the whole trainable image**, also on partition nodes. A
   node only trains its own layers; the coordinator-driven weight sync fills in
   the rest before a commit, so every board ends up with the complete model as
   in the legacy `UpdateFlash`.
7. **Chain topology is kept** (legacy `Train(..., Start, Stop, com_t*)`):
   activations flow node 0 → 1 → … → N-1, gradients flow back. Node 0 is the
   coordinator; control messages are sent by node 0 to every worker.
8. **Connection roles**: for every pair the lower node index listens and the
   higher one connects; both sides then exchange an 8-byte hello (magic, node
   index, node count, protocol version). This
   replaces the parity-based `ServerOrClient` scheme.
9. **Dropout stays bit-identical when distributed**: the dropout RNG state
   travels with the activations, so the masks equal the single-device run.
10. **lwIP lives in `third_party/lwip`**, ST HAL/CMSIS/BSP stay under the board
    example (CubeMX regenerates them there), WIZnet ioLibrary lives in
    `third_party/wiznet_iolibrary`. All keep their license files and headers and
    are compiled without Edgeist warning flags.
11. **UART console**: the vendored HAL subset at `ee2dd89` had no UART module.
    `stm32h5xx_hal_uart*.{c,h}` of the same HAL release are added so the BSP
    COM port (ST-LINK VCP, USART3) can carry `printf`.
12. **Floats on the wire, encoded weights in the image.** Activations,
    gradients and targets are sent as little-endian `float32` for every model
    encoding; weight synchronisation moves the raw bytes of the trainable image.
13. **"Coordinated commit" is a two-phase commit with one commit point**: the
    coordinator's own `CheckpointManager::finalize()`. Before it, any failure
    aborts on all nodes; after it, a node that missed `Commit` is rolled forward
    by the next `start_session()`. Nodes whose committed generations differ for
    any other reason are repaired from the node with the newest generation.
14. **A failed micro-batch never changes weights.** Weights only change in
    `apply_updates()`. If that step fails on some node, the following `abort()`
    always reloads the last committed checkpoint on every node, because the
    nodes may otherwise disagree. Optimizer state is RAM-only (as on a single
    device) and is not rolled back.
15. **Workers never halt on an error** (the old firmware entered `while(1);`).
    A failed request is answered with an `Error` frame that names the node where
    the failure originated; losing a chain neighbour does not end a worker's
    serve loop, so the coordinator can still abort or end the session.
16. **Per-request sequence numbers** chosen by the coordinator are echoed by
    every reply; a worker refuses a number that does not increase. This makes
    replays and late replies detectable without a retransmission layer (the
    transport is reliable and ordered by contract).

## 4. Test strategy

- Every new numerical behaviour gets a case in `tools/python_golden_model.py`
  (standard library only) and a C++ test comparing against it:
  loss values/gradients, Softmax Jacobian, MSE regression and sigmoid-BCE
  training runs, distributed-vs-single-device MLP and conv training with SGD
  and Adam.
- Checkpointing: round trip, corrupted CRC, fingerprint mismatch, exhaustive
  power-loss sweep over a commit using `SimulatedFlashDriver`.
- Distributed: 2- and 3-partition equivalence over `host_loopback` (threads),
  fault injection (corrupted frame, dropped peer, failed prepare), two-phase
  commit recovery, multi-process run over `posix_tcp`.
- Desktop CLI: CTest smoke test on the 5-record fixture; `mnist_full` label
  runs only when `EDGEIST_MNIST_DIR` is set.
- Inference-only preset builds the distributed tests with the training cases
  compiled out, so distributed inference is exercised there too.
- MCU: CI cross-builds the firmware for both presets, uploads
  `.elf/.bin/.map`, prints `arm-none-eabi-size`, and compiles
  `edgeist::runtime` with `-fno-exceptions -fno-rtti`.

## 5. Order of work

1. F1 losses
2. F2 host side (checkpoint manager, simulated flash)
3. F6 desktop CLI + parity
4. F5 partitioned runtime, protocol, `host_loopback`, equivalence tests
5. F4 `posix_tcp` + `examples/distributed_host`
6. F3 firmware, F4 `lwip_tcp`, F2 STM32H5 driver, F7 CI
7. F4 `w5500`

Each phase ends green on `host-debug`, `host-release`, `asan`, `ubsan` and
`inference-only`.
