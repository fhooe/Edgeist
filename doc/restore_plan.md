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
| `edgeist_add_lwip_tcp_transport()` | lwIP raw-API TCP, cooperative polling; one library per lwIP configuration | MCU, and the host test over lwIP's loopback interface |
| `edgeist::transport_w5500` | WIZnet socket layer behind `SpiBus`/`ChipSelect` | compiled in every host and MCU build |
| `edgeist::platform_stm32h5` | HAL flash driver, DWT timing; sector arithmetic header-only and host-tested | MCU |

### New executables / presets

- `examples/desktop`: full MNIST train/eval CLI (`--validate-only` keeps the
  old behaviour).
- `examples/distributed_host`: N processes over `posix_tcp`.
- `boards/nucleo-h563zi`: NUCLEO-H563ZI firmware.
- Presets `nucleo-h563zi-debug`, `nucleo-h563zi-release`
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

## 6. Decisions taken during implementation

17. **Weight chunks have one cluster-wide size**, derived from the smallest frame
    buffer in the cluster. The first version let the coordinator use its own
    buffer size, which overran a worker with narrower layers; the multi-process
    demo found it and `test_weight_sync_between_nodes_with_different_buffer_sizes`
    keeps it fixed.
18. **lwIP is vendored unmodified.** The pre-v2 copy had `TCP_TMR_INTERVAL` set to
    `0.5` in `lwip/priv/tcp_priv.h`, presumably against the delay of small
    request/reply messages. The transport disables Nagle on its connections
    instead, and the host test runs the protocol over the unmodified stack.
19. **The lwIP transport is tested on the host**, single-threaded, against the same
    lwIP sources with a loopback interface. `connect()` is split into
    `start_connect()` and `connect_step()` for that purpose (and for firmware that
    wants to keep its main loop running while peers appear).
20. **Board settings are CMake cache variables** (`EDGEIST_BOARD_*`), turned into a
    generated header. A cluster node always uses the static address of its entry
    in the peer list; DHCP with static fall-back applies to a stand-alone board.
21. **Checkpoint region of the NUCLEO-H563ZI:** 128 KiB at `0x081D0000` (bank 2,
    sectors 104 to 119), below the last eight sectors, which the STM32H563 can use
    as high-cycle data area. The linker script exports the bounds and asserts
    sector alignment.
22. **Flash ECC errors are survivable.** A read of a half-programmed quad-word can
    raise an NMI on the STM32H5; the firmware routes it to the flash driver, which
    clears the flag and reports the read as failed. `CheckpointManager` treats a
    header, marker or payload it cannot read as an invalid slot (the first
    version returned the read error from `init()`, which would have stopped
    every boot after such a power loss).
23. **One MAC address per board**, derived from the device UID. The restored code
    gave every board the same address.
24. **The WIZnet ioLibrary is the copy the old firmware used**, not a newer
    upstream release: it is the version that is known to have worked with the
    project's boards. Its `connect` macro is undefined inside the transport.
25. **The W5500 transport listens on one port** with as many sockets as there are
    higher-indexed peers and identifies each peer by its hello, which makes it
    wire-compatible with `posix_tcp` and `lwip_tcp`. The old layer used one port
    per peer.
26. **Firmware console without floating-point `printf`**: values are printed as
    fixed-point integers, so newlib-nano's default `printf` is enough.
27. **`EDGEIST_ENABLE_RTTI`** was added next to `EDGEIST_ENABLE_EXCEPTIONS`; the
    cross toolchain file passes `-fno-exceptions -fno-rtti` to every C++ file and
    CI checks the compile commands of the library sources for both flags.

## 7. Parity of the desktop application (F6)

Same model (`examples/mnist_training/model.hex`, `Linear(784,10)` + `Softmax`,
zero-initialised weights), same packed MNIST files (`tools/pack_mnist_idx.py
--seed 0`), SGD, learning rate 0.001, batch 64, one epoch:

| Program | Accuracy before | Accuracy after | Loss after |
| --- | ---: | ---: | --- |
| pre-v2 `examples/desktop` (`ee2dd89`) | 9.80 % | 70.77 % | 2.01109 (softmax cross-entropy applied to probabilities) |
| `edgeist-desktop` (this branch) | 9.80 % | 78.87 % | 1.57268 (cross-entropy) |

The requirement was "new accuracy ≥ old accuracy − 1 percentage point"; the new
program is 8.1 points higher. The difference has two known causes in the old
program: its Softmax backward pass subtracted the target from the incoming loss
gradient a second time (decision 4), and its loop dropped the last partial
batch. An independent NumPy re-implementation of both update rules reproduces
both numbers. The old program had to be built with a zero-filling allocator and
4 KiB of slack per allocation to run at all (uninitialised `m_inputData`, and a
heap overflow in `Model::train()`); its sources were not changed.

## 8. What is not verified, and how it was approximated

No Arm GNU toolchain and no board were available while this work was done (state of
2026-11-17; this table is history). Since 2026-11-19 the firmware is built with
`arm-none-eabi-gcc` 14.2 and runs on the NUCLEO-H563ZI and twelve other boards, clusters
of boards included ([`../README.md`](../README.md), "Verification status"). Of the rows
below only the W5500 transport is still unverified; the CI job has not run yet.

| Item | Done instead |
| --- | --- |
| `nucleo-h563zi-*` presets with `arm-none-eabi-gcc` | The CI job `firmware` builds them. Locally the whole firmware (HAL, lwIP, runtime, application, all configurations) was compiled for Cortex-M33 with clang 18, newlib headers and libc++ headers, and linked with lld against the board's linker script with only C library, math and C++ runtime symbols left unresolved. That check found two real errors (wrong `FlashDriver` override signatures), which are fixed. It does not replace the GCC build. |
| Firmware on a NUCLEO-H563ZI | Nothing was run on hardware. HAL flash calls, ECC/NMI handling, Ethernet bring-up, the console and all timings are untested. |
| Two boards over Ethernet | The same coordinator/worker code and the same lwIP sources pass the host tests; the board set-up was only compiled. |
| W5500 transport | Compiled for host and Cortex-M33. No simulator and no hardware run; `doc/transports.md` has the manual test. |
| STM32CubeMX regeneration | The `.ioc` was not opened; the edits outside `USER CODE` blocks are listed in `doc/stm32h563zi.md`. |

## 9. Findings in existing code

Not changed unless a restored feature needed it.

- `TrainingConfig::deterministic_math`, `allow_init_allocation` and
  `keep_loss_and_optimizer_fp32` are never read by the runtime.
- `MemoryPlanner` does not count the max-pool argmax buffer in inference-only
  mode although the runtime allocates it.
- `ModelInfo` and `ModelRuntime` use `std::vector` for their per-layer tables, so
  `validate_model()` and `init()` need a heap on a microcontroller (the firmware
  reserves 16 KiB).
- On the two-layer MNIST model the v2 runtime needs roughly eight to ten times
  the wall-clock time of the pre-v2 loop for one epoch on the host (11.8 s
  against about 1.5 s).
- Pre-v2 firmware: every board used the same MAC address (`MX_ETH_Init()`
  overwrote the one in `ethernetif.c`, which had the multicast bit set and
  pointed to a stack variable); the lwIP heap was pinned to `0x20084000` without
  the linker knowing; the vendored HAL had no UART module although the code
  called `printf`; `BSP_LED_On()` was used without `BSP_LED_Init()`. These are
  fixed in the restored firmware because the new features depend on them.
- Pre-v2 desktop application: the defects named in section 7.
- The five-record file `examples/mnist_training/mnist_train_all_random.bin` is a
  fixture; accuracies measured on it say nothing about a model.

