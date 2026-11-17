# Edgeist

A framework for deploying and continuously training neural networks on resource-limited devices.

This work was carried out with our partner companies as part of the Josef Ressel Centre for Artificial Intelligence for Resource-Constrained Devices. We would like to express our gratitude for the financial support provided by the Federal Ministry of Labour and Economy, the National Foundation for Research, Technology and Development, and the Christian Doppler Research Association.

## Partners
<table style="margin-left: auto; margin-right: auto">
  <tbody>
    <tr>
      <td>
        <a href="https://www.cdg.ac.at/">
          <img src="doc/readme/logo_cdg.svg" alt="Christian Doppler Forschungsgesellschaft" style="width: 100vw; height: 100px">
        </a>
      </td>
    </tr>
    <tr>
      <td>
        <a href="https://www.danube-dynamics.at/">
          <img src="doc/readme/logo_danube_dynamics.svg" alt="Danube Dynamics Embedded Solutions GmbH" style="width: 100vw; height: 100px">
        </a>
      </td>
    </tr>
    <tr>
      <td>
        <a href="https://www.fronius.com/">
          <img src="doc/readme/logo_fronius.svg" alt="Fronius International GmbH" style="width: 100vw; height: 100px">
        </a>
      </td>
    </tr>
  </tbody>
</table>

# edgeist_V2

`edgeist_V2` is a production-oriented refactor of Edgeist for neural-network inference and constrained on-device training. It separates the reusable C++ runtime from examples, tests, Python tooling, and documentation.

## Repository layout

```text
runtime/                     Reusable C++20 runtime library (edgeist::runtime)
  include/edgeist/           Public API headers
  src/                       Runtime, losses, optimizers, checkpoint manager, simulated flash
distributed/                 One model across several devices (edgeist::distributed)
  include/, src/             Transport interface, wire protocol, coordinator and worker
  transports/host_loopback/  In-process transport with fault injection (tests)
  transports/posix_tcp/      TCP over BSD sockets (Linux, macOS)
  transports/lwip_tcp/       TCP on the lwIP raw API, bare metal without an RTOS
  transports/w5500/          TCP on a WIZnet W5500 over SPI
platform/stm32h5/            STM32H5 flash driver for checkpoints, cycle timer
examples/desktop/            Host CLI: validation, memory report, MNIST training and evaluation
examples/distributed_host/   One process per node over TCP, compared with a single-process run
examples/stm32-h563zi/       NUCLEO-H563ZI firmware (CubeMX project, HAL, application)
examples/embedded/           Fixed-buffer embedded integration example (runs on the host)
examples/mnist_training/     Model and data fixture, MNIST walkthrough
tests/                       C++ tests; numerical tests compare against the Python golden model
tools/                       Python golden model, model validation, MNIST packing
nmcm/                        Python model tooling
third_party/                 lwIP 2.1.2, WIZnet ioLibrary (see third_party/README.md)
cmake/                       Compiler options, lwIP build helper, cross toolchain files
doc/                         Format, training, checkpointing, protocol, transports, board
```

| Library target | Contents |
| --- | --- |
| `edgeist::runtime` | inference, training, loss functions, optimizers, `CheckpointManager`, `SimulatedFlashDriver`, partitioned execution |
| `edgeist::distributed` | `Transport`, framed protocol, `Coordinator`, `Worker`, peer-table parser |
| `edgeist::transport_host_loopback`, `edgeist::transport_posix_tcp` | host transports |
| `edgeist::transport_w5500` | W5500 transport (compiled everywhere, used on boards with that chip) |
| `edgeist_add_lwip_tcp_transport(<target> <lwip>)` | lwIP transport, built against the lwIP configuration of the firmware or test that uses it |
| `edgeist::platform_stm32h5` | `Stm32H5FlashDriver`, `CycleTimer` (cross builds) |

Documentation: [`doc/file_format.md`](doc/file_format.md),
[`doc/on_device_training.md`](doc/on_device_training.md) (modes, loss functions, storage),
[`doc/checkpointing.md`](doc/checkpointing.md),
[`doc/distributed_protocol.md`](doc/distributed_protocol.md),
[`doc/transports.md`](doc/transports.md),
[`doc/stm32h563zi.md`](doc/stm32h563zi.md).
[`doc/restore_plan.md`](doc/restore_plan.md) records how the features that the v2
refactor had dropped were brought back, and the decisions taken on the way.

## Devcontainer

Open the folder in VS Code and choose **Dev Containers: Reopen in Container**. The devcontainer is named `edgeist_V2` and opens the project under:

```bash
/workspaces/edgeist_V2
```

The devcontainer installs the host compiler, CMake, Ninja, Python tooling, ARM embedded tools, OpenOCD, and sanitizer-capable build support. Its `postCreateCommand` installs `nmcm/common` and configures the host-debug preset. The Python package version is static so the container also works from a ZIP checkout without `.git` metadata.

## Build and test

```bash
cmake --preset host-debug
cmake --build --preset host-debug
ctest --preset host-debug --output-on-failure
```

Run the wider validation matrix:

```bash
cmake --preset host-release
cmake --build --preset host-release
ctest --preset host-release --output-on-failure

cmake --preset asan
cmake --build --preset asan
ctest --preset asan --output-on-failure

cmake --preset ubsan
cmake --build --preset ubsan
ctest --preset ubsan --output-on-failure

cmake --preset inference-only
cmake --build --preset inference-only
ctest --preset inference-only --output-on-failure
```

`inference-only` compiles training out (`EDGEIST_ENABLE_TRAINING=OFF`); its tests cover
inference, checkpoints and distributed inference. The firmware presets
`stm32h563zi-debug` and `stm32h563zi-release` are cross builds, see
[NUCLEO-H563ZI firmware](#nucleo-h563zi-firmware). CI (`.github/workflows/build.yml`)
runs all host presets with their tests and builds the firmware.

The full MNIST run is an optional test: configure with
`-DEDGEIST_MNIST_DIR=<dir with the packed files>` (or set the environment variable) and run
`ctest --preset host-release -L mnist_full`.

## Python golden validation

The C++ test binary loads a Python-generated golden bundle and every test group compares against its own Python reference data. This keeps Python in the loop while avoiding repeated subprocess startup in small devcontainers. It compares:

- Softmax and CrossEntropy values
- Linear forward/backward/optimizer behavior
- Conv2D forward/backward behavior
- ReLU, pooling, and BatchNorm behavior
- fp16/int8/fp32 precision behavior
- binary model inference and activation trace values
- full-network training losses and updated weights

- every loss function (value and gradient) and the Softmax Jacobian
- MSE regression and sigmoid-BCE training runs
- layer-partitioned MLP and CNN training with SGD and Adam, also with dropout

The golden model can also be run manually:

```bash
python3 tools/python_golden_model.py --case network_forward
python3 tools/python_golden_model.py --case full_training
python3 tools/python_golden_model.py --case losses
python3 tools/python_golden_model.py --case dist_mlp_adam
python3 tools/python_golden_model.py --case all
```

## Desktop example

`edgeist-desktop` validates a model and prints its memory report, and trains and evaluates
it on packed MNIST files:

```bash
# validate + memory report (also what happens without dataset arguments)
./build/host-release/examples/desktop/edgeist-desktop \
  --model examples/mnist_training/model.hex \
  --trainable examples/mnist_training/model_trainable.hex --validate-only

# train one epoch, evaluate before and after, keep A/B checkpoints in ./ckpt
./build/host-release/examples/desktop/edgeist-desktop \
  --model examples/mnist_training/model.hex \
  --trainable examples/mnist_training/model_trainable.hex \
  --train-images mnist_train_all_random.bin --test-images mnist_test_all_random.bin \
  --epochs 1 --batch-size 64 --learning-rate 0.001 --optimizer sgd \
  --checkpoint-dir ckpt
```

`--help` lists all options (optimizer, training mode, loss, data types, saving the trained
image, minimum accuracy). [`examples/mnist_training/README.md`](examples/mnist_training/README.md)
is the walkthrough, including how to pack the MNIST IDX files with `tools/pack_mnist_idx.py`.
The selected runtime data type must match the model's exported parameter encoding; for
example, use `--inference-type int8` only with an int8-encoded NMCF/trainable image.

## Distributed example

One model, split by layers across several processes that talk over TCP. Node 0 is the
coordinator; it repeats the run on a single runtime and requires bit-identical results:

```bash
cmake --preset host-release && cmake --build --preset host-release
examples/distributed_host/run_local.sh build/host-release 3      # three processes on 127.0.0.1
```

```text
[node 0] coordinator of 3 nodes, layers [0, 1) of 4, training session, planned peak SRAM 116160 bytes
Session started with 2 worker(s), checkpoint generation 0
...
Committed checkpoint generation 1 on all nodes
Single-process check: inference outputs identical (100 values), training losses identical (100 samples), parameters identical (101800 bytes)
```

[`examples/distributed_host/README.md`](examples/distributed_host/README.md) shows how to run
the nodes by hand on several machines. The protocol is specified in
[`doc/distributed_protocol.md`](doc/distributed_protocol.md), the transports in
[`doc/transports.md`](doc/transports.md).

## NUCLEO-H563ZI firmware

```bash
cmake --preset stm32h563zi-debug        # needs arm-none-eabi-gcc with newlib and libstdc++
cmake --build --preset stm32h563zi-debug
# build/stm32h563zi-debug/examples/stm32-h563zi/edgeist-stm32h563zi.{elf,bin,hex,map}
```

The firmware validates the model stored in flash, loads the newest checkpoint, runs
inference and a training round on embedded samples, commits a checkpoint and reports
timing and memory on the ST-LINK virtual COM port (115200 8N1). With
`-DEDGEIST_BOARD_PEERS=...` it becomes one node of a cluster of boards.
[`doc/stm32h563zi.md`](doc/stm32h563zi.md) covers the toolchain, flashing, the console
output, the configuration variables, the flash layout and what has and has not been
verified on hardware.

## Embedded example

The embedded example now builds and runs a small fixed-buffer model image, validates it, runs traced inference, performs one training update when training is enabled, and prints scratch peak usage.

```bash
./build/host-debug/examples/embedded/edgeist-embedded-skeleton
```

## Runtime API sketch

The runtime stores activations and trainable parameters in the selected type. It does not keep a float32 copy of int8/fp16 weights inside the layer kernels. Public input/output and activation traces are decoded to float32 at API boundaries for diagnostics.
Runtime initialization rejects models whose exported parameter encoding does not match the selected inference/training data type.


```cpp
#include "edgeist/edgeist.hpp"

std::array<std::byte, 8192> scratch_bytes{};
edgeist::ScratchArena arena{edgeist::ByteSpan(scratch_bytes)};

edgeist::ModelView view{edgeist::ConstByteSpan(model_image), edgeist::ConstByteSpan(trainable_image)};
edgeist::SramStorage trainable_storage{edgeist::ByteSpan(trainable_image)};

edgeist::TrainingConfig config{};
config.mode = edgeist::RuntimeMode::InferenceOnly;
config.inference_data_type = edgeist::NumericDataType::Int8;
config.training_data_type = edgeist::NumericDataType::Float32;

edgeist::ModelRuntime runtime;
auto status = runtime.init(view, trainable_storage, arena, config);
```

Capture activations without heap allocation:

```cpp
std::array<float, 128> trace_values{};
std::array<std::uint32_t, 16> trace_offsets{};
edgeist::ActivationTraceBuffer trace{
    edgeist::Span<float>(trace_values),
    edgeist::Span<std::uint32_t>(trace_offsets)
};
runtime.inference_with_trace(input, output, trace);
```

## Runtime configuration

`edgeist::TrainingConfig` supports:

- `RuntimeMode::InferenceOnly`
- `RuntimeMode::FullTraining`
- `RuntimeMode::LastLayerTraining`
- `RuntimeMode::FrozenLayerTraining`
- inference data type: `int8`, `fp16`, `fp32`
- training data type: `int8`, `fp16`, `fp32`
- deterministic int8 scales via `QuantizationConfig`
- micro-batch gradient accumulation via `micro_batch_size`
- optimizer selection: SGD, Momentum, Adam
- loss selection (`LossKind`): cross-entropy on probabilities (default), softmax
  cross-entropy on logits, mean squared error, sigmoid binary cross-entropy;
  `ModelRuntime::init` rejects a loss that does not fit the model's last layer
- trainable storage selection: SRAM, Flash (read-only, inference in place), External;
  checked by `ModelRuntime::init`, see `doc/checkpointing.md`
- layer range (`PartitionConfig`) when the runtime is one node of a partitioned model
- deterministic seed and deterministic math settings

Softmax, CrossEntropy, and optimizer state intentionally remain float32 by default to avoid unstable training on constrained devices.

## Model validation

All model images are checked before runtime initialization. Validation covers:

- magic number, header size, layer count, and version field presence
- layer offset table bounds and ordering
- known layer IDs and supported data encodings
- layer dimensions, tensor element counts, and adjacent tensor compatibility
- trainable and frozen parameter offsets and byte ranges
- predecessor table bounds
- malformed/truncated model inputs

## Current limitations

- Int8/fp16 model images are supported through the NMCF data-encoding field, but the current format still lacks explicit per-tensor/per-channel quantization metadata; default deterministic scales are used by the runtime configuration.
- Int8 training stores parameters/activations in int8 and quantizes gradients deterministically, while loss and optimizer state remain float32 for stability.
- Generic binary-model full training supports Linear/ReLU/Flatten/Softmax graphs with contiguous trainable parameter blocks.
- Conv2D and BatchNorm kernels are tested, but graph-level training for arbitrary Conv/BatchNorm networks remains future work.
- The NUCLEO-H563ZI firmware and the `w5500` transport are built in CI but have not been
  run on hardware since they were moved onto the v2 libraries; `doc/stm32h563zi.md` and
  `doc/transports.md` list what a board test has to cover.
- Checkpoints hold the trainable image only. Optimizer state (momentum, Adam moments)
  lives in RAM and starts from zero after a reset or a rollback.
- `ModelInfo` and `ModelRuntime` allocate their per-layer tables on the heap during
  `validate_model()` and `init()`. Inference and training calls do not allocate.
- A distributed cluster is a chain: every node needs a stream to the next one and to
  node 0. There is no retransmission layer; a failed micro-batch is aborted and repeated.
