# Architecture

This page says how the parts of the repository fit together: the libraries and what they
depend on, what happens between a model file and a result, where memory comes from, and
which rule is implemented where. The other pages of [`doc/`](README.md) describe each part
in detail.

## 1. Parts

```
 PyTorch model                                     tools/python_golden_model.py
      │  nmcm (Python, doc/exporter.md)            tools/golden_*.py   (reference values)
      ▼                                                      │
 model image + trainable image  (doc/file_format.md)         ▼
      │                                            tests/  (C++ tests compare with them)
      ▼
 ┌─────────────────────────── edgeist::runtime ───────────────────────────┐
 │ ModelView ─▶ plans ─▶ ModelRuntime ─▶ layer kernels                    │
 │ MemoryPlanner, losses, optimizers, CheckpointManager, storage backends │
 └──────────────▲──────────────────────────────▲──────────────────────────┘
                │                              │
      edgeist::distributed            edgeist::platform_<family>
      (Coordinator, Worker,           (flash driver, cycle timer)
       protocol, Transport)                    │
                ▲                              │
      transports: host_loopback,               ▼
      posix_tcp, lwip_tcp, w5500      boards/<name> (firmware; network layer: networking.md)
```

| Directory | Library target | Depends on |
| --- | --- | --- |
| `runtime/` | `edgeist::runtime` | the C++ standard library; nothing of the host (no files, no threads, no sockets) |
| `distributed/` | `edgeist::distributed` | `edgeist::runtime` |
| `distributed/transports/host_loopback`, `posix_tcp` | `edgeist::transport_host_loopback`, `edgeist::transport_posix_tcp`; `edgeist_add_posix_tcp_transport()` | threads, BSD sockets (hosts and Linux boards; `posix_tcp` also on the sockets of ESP-IDF's lwIP in the ESP32 firmware) |
| `distributed/transports/lwip_tcp` | `edgeist_add_lwip_tcp_transport(<target> <lwip>)` | the lwIP build of its user (`third_party/lwip`) |
| `distributed/transports/w5500` | `edgeist::transport_w5500` | WIZnet ioLibrary (`third_party/wiznet_iolibrary`) |
| `platform/<family>/` (stm32h5, stm32f7, stm32f2, stm32n6, mcxn, psoc_edge, esp32, esp8266, bl616, linux) | `edgeist::platform_<family>` | the vendor HAL or SDK of the firmware (cross builds); `esp32`: ESP-IDF; `linux`: POSIX (a Linux board; built and tested in every host build on Linux) |
| `examples/` | programs | the libraries above |
| `nmcm/` | Python packages | numpy; PyTorch for the front ends only |
| `tools/` | Python scripts | the standard library (numpy is not needed) |

The runtime library is the same source for the host and for the microcontroller. It is
compiled with `-fno-exceptions -fno-rtti` for the board; the host presets keep both on,
and no library code uses either.

## 2. Conventions of the C++ code

- Every function that can fail returns `Status` (`status.hpp`: an `ErrorCode` and a
  message that is a string literal). Nothing throws; public functions are `noexcept`.
- Buffers are passed as `Span<T>` / `ConstSpan<T>` (`span.hpp`); sizes are checked, with
  overflow-checked arithmetic where they come from a file (`checked_math.hpp`).
- **Memory.** All tensors, gradients and optimizer state of a `ModelRuntime` come from the
  `ScratchArena` that the caller passes to `init`. Inference and training calls allocate
  nothing. `ModelInfo` and `ModelRuntime` keep their per-layer tables in `std::vector`,
  filled during `ModelView::validate` and `init`; an embedded program uses the heap for
  nothing else. (Helpers for hosts and tests, `SimulatedFlashDriver`,
  `ExternalMemoryStorage` and `MemoryReport::to_json()`, allocate as well.)
- **Training is optional.** `EDGEIST_ENABLE_TRAINING=OFF` (preset `inference-only`)
  compiles the training paths of `ModelRuntime` out; a training call then returns
  `DisabledFeature`.
- **Deterministic arithmetic.** `EDGEIST_DETERMINISTIC_MATH` (on in all presets) compiles
  the library with `-ffp-contract=off -fno-fast-math`. Every kernel fixes its order of
  operations, so results do not depend on the optimisation level or on the compiler; the
  tests compare bits. The functions `exp`, `log`, `log1p` and `tanh` (Sigmoid, Tanh,
  Softmax, the gates of LSTM and GRU, the losses) and the bias correction of Adam are the
  runtime's own since 2026-11-23 (`math.hpp`): computed with single float32 operations of
  IEEE 754, they give the same bits on every platform. The C library's did not: newlib's
  `expf` on a Cortex-M33 and glibc's round differently in about one case in ten
  ([`testing.md`](testing.md), section 7). An accelerator is the one way in which a board
  computes other bits than the host, and it is off by default (section 3.3).
- A setting that changes results is a field of `TrainingConfig` with a documented default.
  A model or configuration that asks for something the runtime does not do fails at `init`
  with a `Status` that says why.

## 3. From the model file to a result

### 3.1 Reading: `model_format`

`ModelView` (`model_format.hpp`) takes the model image and the trainable image as byte
spans and validates them: header, offset table, every layer header, parameter blocks,
predecessor tables and the sizes along them ([`file_format.md`](file_format.md)). The
result is a `ModelInfo` with one `LayerInfo` per layer. Both layouts of the format are
parsed into the same structures; nothing behind the reader looks at raw headers.
`tools/validate_model.py` is a second implementation of the same rules.

### 3.2 Planning

Several small modules answer one question each. `ModelRuntime::init`,
`MemoryPlanner::estimate` and the distributed nodes all call the same functions, so that
what is executed, what is planned and what is reported cannot drift apart.

| Module | Question |
| --- | --- |
| `partition` | which layers does this runtime own (`resolve_partition`), and where may a model be cut (`valid_partition_cuts`)? |
| `pending_features`, `model_requirements` | does the model use something the runtime does not execute (at present nothing that is pending; parameter blocks or scales it gives no meaning to)? |
| `graph_plan` | which tensors must be held because a later layer reads them, in which slot, and which gradients are summed at a fork? ([`graph_execution.md`](graph_execution.md)) |
| `training_plan` | which layers does the mode train, where does the backward pass end, and what has to be kept for it? ([`on_device_training.md`](on_device_training.md)) |
| `recurrent_plan` | state, gate buffer and BPTT cache of the recurrent layers ([`recurrent_layers.md`](recurrent_layers.md)) |
| `memory` | `MemoryPlanner::estimate`: the `MemoryReport` of a configuration without creating a runtime ([`memory_budget.md`](memory_budget.md)) |

### 3.3 Executing: `ModelRuntime`

`ModelRuntime::init(view, storage, arena, config)` checks the configuration against the
model, runs the plans, and takes every buffer from the arena. After that:

- `inference()` / `inference_u8()` / `inference_with_trace()` run the owned layers in file
  order, which is a topological order of the graph. Two activation buffers alternate; a
  tensor that a later layer reads again is written into a hold slot by its producer.
  `set_layer_observer()` lets a tool time the layers: a function called after each one
  (`examples/camera/classify.cpp --layers`), off by default.
- `train_sample()` / `train_sample_u8()` run the forward pass, keep what the backward
  pass needs, evaluate the loss (`losses`), run the backward pass down to the first
  trained layer and add the parameter gradients to the accumulators of the micro batch.
- `apply_updates(n)` averages the accumulated gradients, clips them if asked to, and
  calls the optimizer (`optimizers`: SGD, momentum, Adam) for every trained block.
- `forward_partition()`, `backward_partition()`, `loss_backward_partition()`,
  `gradient_square_sum()` and `apply_clipped_updates()` are the same steps for a runtime
  that owns a range of layers of a model that several runtimes execute together.

Layer kernels (`layers/`) are static functions on typed tensor views (`numeric.hpp`:
fp32, fp16 or int8 bytes with scale and zero point). They know nothing about models.
`Conv2d` chooses among loops for the general, the depthwise and the pointwise case
([`convolution.md`](convolution.md)); `Linear` and the recurrent layers share the matrix
kernels of `layers/kernels.hpp`; all activation functions come from
[`activations`](activations.md). How int8 tensors are interpreted is described in
[`quantisation.md`](quantisation.md). An inference can offer its `Linear` and `Conv2d` layers to
an accelerator of the chip before it runs the kernel (`inference_accelerator.hpp`; off by
default, because an accelerator rounds in its own way; the one backend is NNLite in
`platform/psoc_edge`): [`hardware_acceleration.md`](hardware_acceleration.md).

A board with two cores shares the loops out to both (`parallel.hpp`). A loop whose work falls
into independent items hands them to `parallel_for()`: the rows of the matrix kernels and of
the int8 `Linear`, the columns of `matvec_transposed`, the output channels of the `Conv2d`
forward pass and the parameters of an optimizer step. Without an executor, the default and the
case of every board with one core, `parallel_for()` calls its body once for all items. The ESP32
boards install one whose helper is a task on the core the network uses
(`platform/esp32/second_core.hpp`); the caller and the helper take the items in chunks. Every
item is formed by one core with the operations of the loop in their order, so the results are
the same bits on one core and on two. The backward pass of `Conv2d` stays on one core: the input
gradients of all output channels add up in the same elements.

### 3.4 Parameters and where they live

A model has two images. The **model image** holds the headers and the frozen parameter
blocks and stays in flash. The **trainable image** holds the trainable blocks. The runtime
reads and writes it through a `StorageBackend` (`storage.hpp`): `SramStorage` for a working
copy that is trained, `FlashStorage` for an image that is used in place for inference.

`CheckpointManager` (`checkpoint.hpp`) persists the trainable image in two A/B flash slots
through the four functions of `FlashDriver` and restores the newest valid one at start-up
([`checkpointing.md`](checkpointing.md)). `SimulatedFlashDriver` is the driver of hosts
and tests; every `platform/<family>` has the one of its flash, or of a file on a Linux
board (the table of drivers in `checkpointing.md`). The optimizer state is not part of a
checkpoint.

## 4. One model on several devices

`edgeist::distributed` splits a model by layers. Every node runs a `ModelRuntime` for its
range; node 0 is the `Coordinator`, the others are `Worker`s
([`distributed_protocol.md`](distributed_protocol.md)).

- Activations travel forward from node to node, gradients backward; both are float32 on
  the wire. Each node updates its own parameters and writes its own checkpoint; a commit
  is a two-phase commit over all nodes.
- A `Transport` (`transport.hpp`) moves frames between nodes. The protocol code is the
  same for every transport ([`transports.md`](transports.md)).
- A partitioned run computes the bits of a single runtime. The tests require this for
  every valid cut.

## 5. The exporter

`nmcm` builds a framework-neutral graph from a PyTorch model, runs passes on it (BatchNorm
folding, activation fusion, splitting of stacked recurrent layers, int8 calibration), each
verified with a numpy reference executor, and writes the two images
([`exporter.md`](exporter.md)). Everything behind the front ends needs numpy only. The
exporter and the runtime are tied together by tests: the exporter's reader and
`validate_model.py` against the C++ reader, and the exporter's executor against the
runtime layer by layer ([`testing.md`](testing.md)).

## 6. Reference model and tests

`tools/python_golden_model.py` and the modules `tools/golden_<topic>.py` implement every
numerical behaviour of the runtime a second time in plain Python, in the order of
operations of the runtime, and check themselves (gradients against finite differences,
closed forms). The C++ tests run the golden model once per test program and compare
values with it. [`testing.md`](testing.md) describes the presets, the test programs and
how to add a test.

## 7. Programs

| Program | What it shows |
| --- | --- |
| `examples/desktop` (`edgeist-desktop`) | validation, memory report, MNIST training and evaluation with checkpoints in a directory |
| `examples/embedded` | the calls of an embedded integration with fixed buffers, on the host |
| `examples/distributed_host` | one process per node over TCP, compared with a single-process run |
| `examples/train_compare` | the same training on the PC and with the runtime, compared step by step; its device program is also a firmware application |
| `examples/camera` (`edgeist-classify`, `make_models.py`) | torchvision's MobileNets as camera models, read without PyTorch; a model on images, on the PC and on a Linux board, with the time of every kind of layer; the camera application of the boards (`boards/common/app/app_camera.cpp`) |
| `boards/<name>` | the firmware of thirteen boards, five on Ethernet, five ESP32 and ESP8266 boards on WLAN, the PSOC Edge E84 AI Kit on WLAN (FreeRTOS, Infineon's WHD), the Sipeed M0S Dock on WLAN (FreeRTOS, Bouffalo's stack) and the Raspberry Pi Zero W with Linux, over one abstract network layer ([`../boards/README.md`](../boards/README.md), [`networking.md`](networking.md)) |
