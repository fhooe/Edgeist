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

# Edgeist 2.1.0

Edgeist runs neural networks on microcontrollers and keeps training them there. It
consists of

- a **C++20 runtime library** for inference and on-device training, without exceptions,
  without RTTI and without heap allocation in inference and training calls;
- a **distributed layer** that splits one model by layers across several devices;
- a **Python exporter** (`nmcm`) that turns a PyTorch model into the binary model format;
- **board firmware** for the NUCLEO-H563ZI (STM32H563, Cortex-M33), the NUCLEO-F767ZI
  (STM32F767, Cortex-M7), the FRDM-MCXN947 (NXP MCXN947, Cortex-M33), the NUCLEO-N657X0-Q
  (STM32N657, Cortex-M55), the Keil MCBSTM32F200 (STM32F207, Cortex-M3 without FPU), the PSOC Edge E84
  AI Kit (Infineon PSE846, Cortex-M55 with a secure Cortex-M33 as starter, WLAN through Infineon's WHD,
  16 sensor channels: motion, magnetic field, pressure, humidity, microphones, 60 GHz radar) and,
  on ESP-IDF with WLAN, the SparkFun Thing Plus ESP32, the Wemos LOLIN32 and the D1 Mini ESP32
  (ESP32, Xtensa LX6, the kernels on both cores) and the Microbots CodeCell C6 (ESP32-C6, RISC-V without FPU, with motion and light sensors as a
  data source of the board's training), on the ESP8266 RTOS SDK the Heltec WiFi Kit 8 (ESP8266 with 80 KiB
  of data RAM, its OLED shows the class a model in the network recognises), with Bouffalo Lab's WLAN stack the Sipeed M0S Dock (BL616,
  a RISC-V core with FPU, flashed and read over the chip's own USB), and on Linux the Raspberry Pi Zero W (ARM1176, its
  camera as data source with torchvision's MobileNets) in `boards/`, with an
  abstract network layer under which Ethernet and WLAN nodes share one cluster, and example
  programs for the host;
- a **Python reference model** that the tests compare the runtime with.

Version 2.1.0 adds MobileNetV1, V2 and V3-Small, LSTM and GRU to version 2.0.0 and brings back the
features that 2.0.0 had dropped. [`CHANGELOG.md`](CHANGELOG.md) lists the changes;
[Verification status](#verification-status) says what has been executed and what has
not. Since 2026-11-19 the firmware runs on five boards: inference, retraining, A/B
checkpoints and Ethernet on all five, and a cluster of all five ([`boards/README.md`](boards/README.md)).
Since 2026-11-20 also on an ESP32, an ESP32-C6 and an ESP8266 over WLAN, alone and in clusters
with PCs ([`doc/networking.md`](doc/networking.md)). Since 2026-11-21 on a Linux board, the Raspberry
Pi Zero W, with its tests run on the board and the camera classifying with MobileNetV3-Small (1.3 s
per frame) and MobileNetV2 (7.6 s), bit-identical to the PC, and sending its classified frames over
TCP to whoever asks ([`boards/raspberry-pi-zero-w/README.md`](boards/raspberry-pi-zero-w/README.md),
[`examples/camera/README.md`](examples/camera/README.md)). Since 2026-11-22 on the PSOC Edge E84 AI
Kit: inference, retraining, checkpoints in its QSPI flash, `train_compare` (PASS), WLAN and the
kit's sensors as data source ([`boards/psoc-edge-e84-ai/README.md`](boards/psoc-edge-e84-ai/README.md)).
Since 2026-11-23 on the Sipeed M0S Dock ([`boards/sipeed-m0s-dock/README.md`](boards/sipeed-m0s-dock/README.md));
the runtime computes `exp`, `log` and `tanh` itself, so every board gives the bits of the PC
([`doc/testing.md`](doc/testing.md), section 7); and Ethernet and WLAN boards ran in one cluster,
through the lab's bridge ([`boards/esp32-poe-iso/README.md`](boards/esp32-poe-iso/README.md)).
Since 2026-11-24 an inference can hand its int8 `Linear` and `Conv2d` layers to NNLite, the small
NPU of the PSOC Edge: 8.0 ms per sample instead of 19.2 ms for the int8 MobileNetV1 of
`train_compare`, with results close to the software's and no longer the bits of the PC
([`doc/hardware_acceleration.md`](doc/hardware_acceleration.md)).
Since 2026-11-25 a demonstration is put together in the browser: the demo dashboard takes boards
with sensors as data sources, divides one model among the boards that run it, takes boards with a
display as data sinks, builds and flashes all of them and has the classes taught on the nodes
([`boards/common/tools/demo_dashboard/README.md`](boards/common/tools/demo_dashboard/README.md)).
Its shipped profiles are the gesture showcase: a board learns three movements from its own
sensors, and the displays of two other boards show the class it recognises
([`examples/gestures/README.md`](examples/gestures/README.md)).
What is open and what comes next: [`doc/roadmap.md`](doc/roadmap.md); in German, worked out as
the task of a master's thesis: [`doc/de/edgeist_masterarbeit.pdf`](doc/de/edgeist_masterarbeit.pdf).
A guide in German for first-time users: [`doc/de/edgeist_handbuch.pdf`](doc/de/edgeist_handbuch.pdf);
shorter, also in German: a quick start with an example for every feature
([`doc/de/edgeist_quickstart.pdf`](doc/de/edgeist_quickstart.pdf)), a two-page cheat sheet
([`doc/de/edgeist_cheatsheet.pdf`](doc/de/edgeist_cheatsheet.pdf)) and a short guide to the demo
dashboard ([`doc/de/edgeist_demo_dashboard_kurzanleitung.pdf`](doc/de/edgeist_demo_dashboard_kurzanleitung.pdf)).

## What is supported

| Layers | Inference | Training |
| --- | --- | --- |
| `Linear`, `Conv2d` (grouped, depthwise, pointwise, dilated; optional fused activation) | yes | weights and bias |
| `BatchNorm1d`, `BatchNorm2d` | yes | gamma and beta; the stored statistics are constants |
| `LSTM`, `GRU` (one direction; stacked as consecutive layers; state kept across calls on request) | yes | truncated back-propagation through time |
| `ReLU`, `ReLU6`, `Sigmoid`, `Tanh`, `HardSigmoid`, `HardSwish`, `Softmax` | yes | gradient passes through |
| `MaxPool2d`, `AdaptiveAvgPool1d`, `AdaptiveAvgPool2d`, `Flatten`, `Dropout` | yes | gradient passes through |
| `Add` (skip connections, parallel branches) | yes | gradients are summed at forks |
| `Mul` (squeeze-and-excitation of MobileNetV3: same size or one value per channel) | yes | gradients to both inputs |

- **Data types**: fp32, fp16 and int8 for tensors and parameters. The runtime executes a
  model in the type its parameters are stored in. int8 models carry scales and zero points
  per tensor and weight scales per layer or per output channel
  ([`doc/quantisation.md`](doc/quantisation.md)); `inference_u8()` and `train_sample_u8()`
  take 8-bit samples such as camera pixels.
- **Training modes**: full training, last-layer training and training behind a frozen
  prefix; SGD, momentum and Adam; cross-entropy, softmax cross-entropy, mean squared error
  and sigmoid binary cross-entropy; micro batches; gradient clipping
  ([`doc/on_device_training.md`](doc/on_device_training.md)).
- **Memory**: parameters that are not trained stay in flash and are read in place;
  `MemoryPlanner::estimate` reports the RAM of a configuration before anything is
  allocated ([`doc/memory_budget.md`](doc/memory_budget.md) has the numbers of the
  reference models on the board).
- **Persistence**: retrained weights are kept in two A/B flash slots that survive a power
  cut during a commit ([`doc/checkpointing.md`](doc/checkpointing.md)).
- **Several devices**: a model can be cut between layers (not through a skip connection)
  and executed by a chain of devices; inference, training and checkpoints give the bits
  of a single device ([`doc/distributed_protocol.md`](doc/distributed_protocol.md)). With
  partition images every device stores the parameters of its own layers only, so the model
  can be larger than any one device ([`doc/file_format.md`](doc/file_format.md), section 3.3).
- **Hardware acceleration** (off by default): an inference can hand its `Linear` and `Conv2d`
  layers to an accelerator of the chip. The one backend so far is NNLite, the small NPU of the
  PSOC Edge E84, for int8 layers. Its result of a layer is at most one quantisation step away
  from the software's, so results with it are not the bits of the PC; training always runs in
  software ([`doc/hardware_acceleration.md`](doc/hardware_acceleration.md)).

Not supported: `Conv1d`, `Embedding`, bidirectional or projected recurrent layers,
asymmetric padding, integer-only arithmetic for int8 (the rescale after the integer
accumulation is float32, in software on the boards without an FPU), and hardware
accelerators other than NNLite (the Ethos-U55 of the PSOC Edge is not used).
[Limits](#limits) has the complete list.

## Repository layout

```text
runtime/                     C++20 runtime library (edgeist::runtime)
  include/edgeist/           public headers; edgeist/edgeist.hpp includes all of them
  src/                       model reader, plans, runtime, layer kernels, losses, optimizers,
                             checkpoint manager, simulated flash
distributed/                 one model across several devices (edgeist::distributed)
  include/, src/             transport interface, wire protocol, coordinator and worker
  transports/host_loopback/  in-process transport with fault injection (tests)
  transports/posix_tcp/      TCP over BSD sockets (Linux, macOS; ESP-IDF's lwIP sockets on the ESP32)
  transports/lwip_tcp/       TCP on the lwIP raw API, bare metal without an RTOS
  transports/w5500/          TCP on a WIZnet W5500 over SPI
platform/<family>/           Edgeist drivers of a chip family or system: checkpoint flash, cycle timer
                             (stm32h5, stm32f7, stm32n6, stm32f2, mcxn, psoc_edge, esp32, esp8266, bl616, linux);
                             psoc_edge also: NNLite, the NPU, as accelerator of inference
nmcm/                        Python exporter and model tools (common, parser, checker, packer, generator)
tools/                       Python golden model, model validation, MNIST packing, test scripts
tests/                       C++ tests; numerical tests compare against the golden model
examples/train_compare/      MobileNet V1/V2/V3-Small, LSTM or GRU: export, train on the PC and on one or several devices, compare
examples/showcase/           train on the PC, split the network, retrain the head on a board; with a dashboard
examples/sensors/            the sensor application: live sensor windows, classes taught over the network (model, README)
examples/gestures/           showcase: a board learns three movements one after the other, the displays in the network show the class; as profiles of the demo dashboard also over several boards
examples/camera/             the camera application: torchvision's MobileNets without PyTorch, edgeist-classify, README
examples/desktop/            host CLI: validation, memory report, MNIST training and evaluation
examples/distributed_host/   one process per node over TCP, compared with a single-process run
boards/                      board firmware, separated from the Edgeist implementation:
  common/                    shared: main(), application (inference, retraining), abstract network layer (lwIP, ESP-IDF, ESP8266, Bouffalo, Linux)
  common/tools/              lab tools: discovery, echo, address check, the showcase dashboard, the control dashboard, the demo dashboard;
                             a lab's own hardware beside the lab files (lab_file.py), the fetch of vendor files (vendor_files.py)
  nucleo-h563zi/             NUCLEO-H563ZI: startup, board init, Ethernet driver, vendor HAL
  nucleo-f767zi/             NUCLEO-F767ZI: the same layout (hand-written, no CubeMX)
  frdm-mcxn947/              FRDM-MCXN947: the same layout on the MCUXpresso SDK
  nucleo-n657x0-q/           NUCLEO-N657X0-Q: the same layout, runs from SRAM; boot loader, NOR flash
  mcbstm32f200/              Keil MCBSTM32F200: the same layout, soft-float, console over the debugger (RTT)
  esp32-thing-plus/          SparkFun Thing Plus ESP32: an ESP-IDF project, WLAN, console and flash over USB
  codecell-c6/               Microbots CodeCell C6 (ESP32-C6, RISC-V): the same on one core without FPU, USB-Serial/JTAG
  wemos-lolin32/             Wemos LOLIN32 (ESP32 rev. v1.0, 4 MiB flash): as the Thing Plus, one LED, CP2104
  d1-mini-esp32/             D1 Mini ESP32 (ESP32 rev. v1.0, 4 MiB flash): as the LOLIN32, D1 Mini size
  heltec-wifi-kit-8/         Heltec WiFi Kit 8 (ESP8266): ESP8266 RTOS SDK, 80 KiB of data RAM, OLED that shows the recognised class
  raspberry-pi-zero-w/       Raspberry Pi Zero W (Linux, ARM1176): a program of the system, cross-compiled; camera; tests on the board
  psoc-edge-e84-ai/          PSOC Edge E84 AI Kit (Cortex-M55): secure Cortex-M33 starter, FreeRTOS, WLAN (WHD), sensors, USB host, NNLite
  sipeed-m0s-dock/           Sipeed M0S Dock (Bouffalo BL616, RISC-V with FPU): FreeRTOS, Bouffalo's WLAN stack, flash and console over USB
  esp32-poe-iso/             Olimex ESP32-POE-ISO: not a node, the lab's bridge between the Ethernet and a WLAN access point
examples/embedded/           fixed-buffer integration example (runs on the host)
examples/mnist_training/     MNIST model and data fixture, walkthrough
examples/mnist_tiny/         a small MNIST model (2 KB of parameters) for boards with little RAM; a small CNN
examples/common/             code shared by examples (default partition table)
third_party/                 lwIP 2.1.2, WIZnet ioLibrary (see third_party/README.md)
cmake/                       compiler options, lwIP build helper, cross toolchain files
scripts/                     helper scripts of the repository's first version (spelling, formatting,
                             commit messages); the workflows in .github/ do not call them
doc/                         documentation, index in doc/README.md
```

| Library target | Contents |
| --- | --- |
| `edgeist::runtime` | model reader, inference, training, loss functions, optimizers, memory planner, `CheckpointManager`, `SimulatedFlashDriver`, partitioned execution |
| `edgeist::distributed` | `Transport`, framed protocol, `Coordinator`, `Worker`, peer-table parser |
| `edgeist::transport_host_loopback`, `edgeist::transport_posix_tcp` | host transports |
| `edgeist::transport_w5500` | W5500 transport (compiled everywhere, used on boards with that chip) |
| `edgeist_add_lwip_tcp_transport(<target> <lwip>)` | lwIP transport, built against the lwIP configuration of the firmware or test that uses it |
| `edgeist_add_posix_tcp_transport(<target> [<sockets>])` | the `posix_tcp` transport against another socket API: ESP-IDF's lwIP in the ESP32 firmware |
| `edgeist::platform_stm32h5`, `edgeist::platform_stm32f7`, ..., `edgeist::platform_esp32` | `Stm32H5FlashDriver` / `Stm32F7FlashDriver` / ... / `Esp32FlashDriver`, `CycleTimer` (cross builds; `esp32` inside an ESP-IDF build) |

[`doc/architecture.md`](doc/architecture.md) describes how the parts fit together.

## Quick start

Requirements for the host: a C++20 compiler (developed with g++ 13.3 and 14.2), CMake 3.21 or newer,
Ninja, Python 3 (the tests run the golden model), numpy for the exporter tests and the
`train_compare` flows. PyTorch is only needed to export models of your own.

```bash
cmake --preset host-debug
cmake --build --preset host-debug
ctest --preset host-debug --output-on-failure

tools/run_host_presets.sh        # host-debug, host-release, asan, ubsan, inference-only
```

`inference-only` compiles training out (`EDGEIST_ENABLE_TRAINING=OFF`).
[`doc/testing.md`](doc/testing.md) describes the presets and the tests.

Validate a model and print what it needs:

```bash
./build/host-debug/examples/desktop/edgeist-desktop \
  --model examples/mnist_training/model.hex \
  --trainable examples/mnist_training/model_trainable.hex --validate-only
```

```text
Model validated successfully.
Layers: 2
Model bytes: 109
Trainable bytes: 31400
...
```

Use the runtime (see `examples/embedded/main.cpp` for a complete program):

```cpp
#include "edgeist/edgeist.hpp"

edgeist::ModelView view{edgeist::ConstByteSpan(model_image), edgeist::ConstByteSpan(trainable_image)};
edgeist::SramStorage storage{edgeist::ByteSpan(trainable_image)};       // working copy in RAM
edgeist::ScratchArena arena{edgeist::ByteSpan(arena_bytes)};            // all buffers come from here

edgeist::TrainingConfig config{};
config.mode = edgeist::RuntimeMode::LastLayerTraining;
config.loss = edgeist::LossKind::SoftmaxCrossEntropy;                    // the model ends in logits
config.optimizer = edgeist::OptimizerKind::Sgd;
config.learning_rate = 0.01F;
config.micro_batch_size = 8;

edgeist::MemoryReport report;
auto status = edgeist::MemoryPlanner::estimate(view.info(), config, report);   // does it fit?

edgeist::ModelRuntime runtime;
status = runtime.init(view, storage, arena, config);                     // validates, plans, allocates

status = runtime.inference(input, output);

status = runtime.begin_micro_batch();
for (std::size_t i = 0; i < 8; ++i) {
    status = runtime.train_sample(sample[i], target[i], &loss);
}
status = runtime.apply_updates(8);
```

Every call returns a `Status`; check it. After `init` no call allocates.

## Guided tour: train on the PC and on the device, then compare

[`examples/train_compare/README.md`](examples/train_compare/README.md) walks through the
whole workflow with every command and its output: create a MobileNet, an LSTM or a GRU in
Python, export it together with a data set and a training recipe, train it on the PC and
with the Edgeist runtime, and compare the two trainings step by step.

```bash
cmake --preset host-release && cmake --build --preset host-release --target edgeist-train-compare
python3 examples/train_compare/export_case.py --arch mobilenet --out build/train_compare/mobilenet \
    --planner build/host-release/examples/train_compare/edgeist-train-compare
python3 examples/train_compare/train_pc.py --case build/train_compare/mobilenet
build/host-release/examples/train_compare/edgeist-train-compare --case build/train_compare/mobilenet \
    --log build/train_compare/mobilenet/device.log
python3 examples/train_compare/compare.py --case build/train_compare/mobilenet
```

`edgeist-train-compare` is the device program built for the host. With
`-DEDGEIST_BOARD_APP=train_compare` the same program is the NUCLEO-H563ZI firmware and
prints its log on the serial port. `--arch lstm` and `--arch gru` work the same way, and
`--data-type int8` exports the MobileNet quantised, with 8-bit input and the classifier
trained on the device from 8-bit samples.

## Other examples

- **MNIST on the desktop.** `edgeist-desktop` trains and evaluates on packed MNIST files
  and keeps A/B checkpoints in a directory; `--help` lists the options.
  [`examples/mnist_training/README.md`](examples/mnist_training/README.md) is the
  walkthrough.
- **One model in several processes.** `examples/distributed_host/run_local.sh
  build/host-release 3` starts three processes on 127.0.0.1 that execute one model over
  TCP; node 0 repeats the run on a single runtime and requires identical bits
  ([`examples/distributed_host/README.md`](examples/distributed_host/README.md)).
- **Embedded integration.** `examples/embedded` shows the calls with fixed buffers and
  runs on the host.
- **Board firmware** (NUCLEO-H563ZI, NUCLEO-F767ZI, NUCLEO-N657X0-Q, FRDM-MCXN947, MCBSTM32F200,
  PSOC Edge E84 AI Kit; the Sipeed M0S Dock with Bouffalo's RISC-V GCC; [`boards/README.md`](boards/README.md),
  which also says which files of their vendors the last two fetch once before they build).

  ```bash
  cmake --preset nucleo-h563zi-release     # needs arm-none-eabi-gcc with newlib and libstdc++
  cmake --build --preset nucleo-h563zi-release
  cmake --preset nucleo-f767zi-release && cmake --build --preset nucleo-f767zi-release
  ```

  The firmware validates the model stored in flash, loads the newest checkpoint, runs
  inference and a training round on embedded samples, commits a checkpoint and reports
  timing and memory on the ST-LINK virtual COM port (115200 8N1). With
  `-DEDGEIST_BOARD_PEERS=...` it is one node of a cluster of boards.
  [`doc/stm32h563zi.md`](doc/stm32h563zi.md) covers the toolchain, flashing, the console
  and the configuration.

## Exporting a model

```bash
pip install -e nmcm/common            # numpy only; add [torch] to read PyTorch models
PYTHONPATH=nmcm/common:nmcm/parser python3 -m nmcm_parser --help
```

The exporter reads a PyTorch model through forward hooks or `torch.fx`, folds BatchNorm,
fuses activations, splits stacked recurrent layers, calibrates int8 scales and writes the
model image and the trainable image; `nmcm_checker` and `tools/validate_model.py` check a
written model. [`doc/exporter.md`](doc/exporter.md) describes the pipeline and every
option, [`doc/file_format.md`](doc/file_format.md) the format byte by byte.

## Documentation

[`doc/README.md`](doc/README.md) is the index. The main pages:

| Page | Content |
| --- | --- |
| [`doc/architecture.md`](doc/architecture.md) | how the parts fit together |
| [`doc/file_format.md`](doc/file_format.md), [`doc/exporter.md`](doc/exporter.md) | the model format and the exporter |
| [`doc/on_device_training.md`](doc/on_device_training.md) | training modes, losses, optimizers, memory of partial training |
| [`doc/activations.md`](doc/activations.md), [`doc/convolution.md`](doc/convolution.md), [`doc/graph_execution.md`](doc/graph_execution.md), [`doc/recurrent_layers.md`](doc/recurrent_layers.md), [`doc/quantisation.md`](doc/quantisation.md) | the runtime, topic by topic |
| [`doc/hardware_acceleration.md`](doc/hardware_acceleration.md) | an accelerator for the `Linear` and `Conv2d` layers of an inference: the interface, NNLite on the PSOC Edge, how far its results are from the software's |
| [`doc/memory_budget.md`](doc/memory_budget.md) | flash and RAM of the reference models on the board |
| [`doc/checkpointing.md`](doc/checkpointing.md), [`doc/distributed_protocol.md`](doc/distributed_protocol.md), [`doc/transports.md`](doc/transports.md) | persistence and several devices |
| [`doc/networking.md`](doc/networking.md) | the abstract network layer of the firmware: Ethernet and WLAN, mixed clusters |
| [`doc/stm32h563zi.md`](doc/stm32h563zi.md) | the firmware |
| [`boards/common/tools/control_dashboard/README.md`](boards/common/tools/control_dashboard/README.md), [`boards/common/tools/demo_dashboard/README.md`](boards/common/tools/demo_dashboard/README.md) | the dashboards of the lab: configure a test (model, boards, division of the layers), see whether every node fits its board, and run it; put a demonstration together as a profile of data sources, processing nodes and data sinks, flash it and teach it from the browser |
| [`doc/testing.md`](doc/testing.md) | how everything is tested |
| [`doc/de/edgeist_handbuch.pdf`](doc/de/edgeist_handbuch.pdf) | German guide for first-time users: setup, models, inference, retraining, distributed execution, boards, troubleshooting |
| [`doc/de/edgeist_quickstart.pdf`](doc/de/edgeist_quickstart.pdf), [`doc/de/edgeist_cheatsheet.pdf`](doc/de/edgeist_cheatsheet.pdf) | German quick start (every feature with an example that runs, and its output) and two-page cheat sheet (commands, options, API, boards) |
| [`doc/de/edgeist_demo_dashboard_kurzanleitung.pdf`](doc/de/edgeist_demo_dashboard_kurzanleitung.pdf) | German short guide to the demo dashboard: a profile of one's own in nine steps, from the sources to the trained weights, with pictures of the page |
| [`doc/roadmap.md`](doc/roadmap.md) | open work (also structure, libraries of functions, method, visualisation, showcases), how boards could be added more easily, and how the repository's other branches and the earlier PSOC Edge work can be integrated |
| [`doc/de/edgeist_masterarbeit.pdf`](doc/de/edgeist_masterarbeit.pdf) | German: the open work as the task of a master's thesis (research questions, work packages, criteria, schedule) |
| [`doc/restore_plan.md`](doc/restore_plan.md), [`doc/next_version_plan.md`](doc/next_version_plan.md) | plans and status of the work behind this version |

## Verification status

Version 2.1.0 was developed on a Linux host (x86-64, g++ 13.3), at first without a board,
without `arm-none-eabi-gcc` and without PyTorch. Since 2026-11-19 the firmware is built with
`arm-none-eabi-gcc` 14.2 and runs on boards (rows marked *boards*; thirteen boards by
2026-11-23). On 2026-11-24 the host presets ran with g++ 14.2 and the tests that need PyTorch
ran with PyTorch 2.15 for the first time. This table says what has been executed for each
part and what has not; [`doc/roadmap.md`](doc/roadmap.md) lists the open work.

| Part | Verified by | Not verified |
| --- | --- | --- |
| Runtime: inference and training of all layer types in fp32, fp16 and int8, partitions, memory planner | host tests against the Python golden model, in five presets (debug, release, AddressSanitizer, UndefinedBehaviorSanitizer, without training): 103 tests, 92 without training; zero warnings (last run on 2026-11-25) | the test programs themselves on a microcontroller: there the runtime is exercised by the applications of the rows below (a board's C library no longer changes a result: the elementary functions are the runtime's own, `doc/testing.md`, section 7) |
| Whole networks (MobileNetV1/V2-style in fp32 and int8, LSTM, GRU) | end-to-end tests: golden model, every valid partitioning, cluster, restart from a checkpoint | the reference models of real size (MobileNetV1 0.25 at 96 x 96, recurrent classifiers with 64 hidden units and 128 steps) are planned and initialised (`doc/memory_budget.md`), not run with trained weights or real data; the only real data in the tests is MNIST with a two-layer MLP |
| Compatibility with 2.0.0 | layout-2 models against a recording of the runtime of `c31c625`: 658 results equal, 761 differ and are listed with their reason (`doc/testing.md`, section 4) | models other than those of the test |
| Checkpoints | host tests on a simulated flash with a power loss at every byte; the sector arithmetic of the flash drivers with a layout of their own (`tests/test_*_flash_layout.cpp`); *boards*: A/B checkpoints across resets on every microcontroller board (the Raspberry Pi: across restarts of the program, in a file), and across resets during a commit where the table of `boards/README.md` says so (NUCLEO-F767ZI, NUCLEO-N657X0-Q, FRDM-MCXN947, MCBSTM32F200, PSOC Edge E84 AI Kit) | an ECC error of the checkpoint flash was never provoked, so the handling of one in the drivers ran only in the resets during a commit; a loss of power (not a reset) during a commit |
| Distributed protocol, coordinator, worker | host tests: threads over the loopback transport with injected faults, TCP on 127.0.0.1, three processes; *boards*: a five-node cluster of H563, F767, N657, MCXN947 and MCBSTM32F200 over Ethernet (before: four nodes), same losses as one board, two-phase commit, coordinator and worker restarts; six nodes, three on Ethernet and three on WLAN (2026-11-23) | more than six boards in one cluster |
| Transports | `posix_tcp` and `lwip_tcp` (lwIP 2.1.2 on a loopback interface) in host tests, both with a node restart during `connect()`; *boards*: `lwip_tcp` on the Ethernet of all five boards, `posix_tcp` on the WLAN of the ESP32 and the ESP32-C6 with PC nodes; `lwip_tcp` and `posix_tcp` nodes in one cluster, Ethernet and WLAN joined by the lab bridge (2026-11-23) | `w5500` has only ever been compiled |
| Exporter: graph, passes, int8 calibration, writer, reader | numpy tests; every exported test model is read and executed by the C++ runtime and compared layer by layer with the exporter's executor; with PyTorch 2.15 (2026-11-24): the two front ends on real modules (`nmcm/tests/test_frontend_torch.py`) and the whole exporter suite, 305 tests | PyTorch versions other than 2.15; `nmcm_generator` and `nmcm_packer` were not run |
| `examples/train_compare` | numpy backend against the device program on the host, MobileNetV1/V2/V3-Small in fp32 (V1/V2 also int8), single and stacked LSTM and GRU, on one device and on an in-process cluster of five nodes, in all presets; *boards*: `cluster_test.py` with every scenario distributed over the five boards (section 14 of its README), and `lab_mixed.json` with six boards on Ethernet and WLAN (MobileNetV1, LSTM; 2026-11-23); the PyTorch backend against the numpy backend (`tests/test_torch.py`, PyTorch 2.15, 2026-11-24) | PyTorch against a board; `lab_mixed.json` with every board of the lab (thirteen boards, eleven nodes at most): only built (section 14.5) |
| Firmware | *boards*: built with `arm-none-eabi-gcc` 14.2 and run on NUCLEO-H563ZI, NUCLEO-F767ZI, NUCLEO-N657X0-Q, FRDM-MCXN947 and MCBSTM32F200: console, timing, flash checkpoints (also resets during a commit), Ethernet (DHCP, echo, address announcement; a PHY that loses its configuration during a TCP transfer on F767, H563 and MCBSTM32F200), `train_compare` PASS on F767, N657, MCXN947 and MCBSTM32F200 (GRU), distributed over all five boards (MobileNetV1, V2, V3-Small, stacked LSTM and GRU), the largest MobileNetV3-Small on four boards; the recognised class on the display of the MCBSTM32F200 (2026-11-25; until then a log of the test status); *ESP32* (ESP-IDF v6.1.1, `xtensa-esp32-elf-gcc` 15.2) and *ESP32-C6* (`riscv32-esp-elf-gcc` 15.2): inference, retraining, checkpoints in a flash partition, WLAN (DHCP, echo, announcement, status lines), clusters with PCs over WLAN bit-identical to the PC alone, also with the PC on Ethernet and the board on WLAN; *ESP32-C6* sensors (BNO085, VCNL4040) as data source: inference on live windows, classes taught over the network and kept in a checkpoint; the *ESP8266* (Heltec WiFi Kit 8), the *PSOC Edge E84 AI Kit* and the *Sipeed M0S Dock* (BL616): their READMEs and `boards/README.md`; two ESP32 boards as `train_compare` nodes of a cluster with Ethernet boards (2026-11-23) | `w5500` boards; an ESP32 node on Ethernet; `train_compare` on a single ESP-IDF board; the cameras of the PSOC Edge and the FRDM-MCXN947; the Sipeed M0S Dock in a cluster |
| Linux board | *Raspberry Pi Zero W* (Raspberry Pi OS 32-bit, ARM1176): the test programs of the cross build (clang 19, the board's libraries) run on the board through CTest's emulator, all 62 of 2026-11-21 without a failure (the comparison with 2.0.0 skipped for the 32-bit data model, its floating-point results the same bits); the default application (inference, retraining, checkpoints in a file), WLAN (DHCP, echo, announcement, status lines); the camera (OV5647) with MobileNetV2 and MobileNetV3-Small from torchvision's weights, the outputs bit-identical to the PC for 15 photos and a camera frame in float32, float16 and int8; classes learnt from the camera and kept across a restart; the classified frames over TCP to several receivers at once, also as a video for VLC; a cluster with the PC and the D1 Mini ESP32 (`boards/common/tools/distribute_model.py`), identical to one process | the six tests added since that run (the cross build has 68 today); Bluetooth; other Raspberry Pi models |
| Hardware acceleration | host tests: the three policies, the fallback and the counters with an accelerator that calls the software kernel; the half of the NNLite backend that knows no hardware against the software kernel (every element within one quantisation step); *boards*: on a PSOC Edge E84 AI Kit (2026-11-24) the int8 MobileNetV1 of `train_compare` with all 12 `Linear` and `Conv2d` layers in the NPU: 8.0 ms per sample, 19.2 ms in software; per layer on the same input 0.11 % of the output elements differ, each by one step; the same class for 64 of 64 samples; 6000 random layers equal to a model of the NPU's arithmetic; with the accelerator off, `train_compare` and a cluster with the kit still give the bits of the PC (`doc/hardware_acceleration.md`, section 4) | other models, fp32 and fp16 (the NPU takes int8 only), a second kit; an application of `boards/common` with the accelerator (only the comparison firmware of the kit uses it); the rule for the order of the NPU's buffers is inferred from measurements, not documented by the vendor; the Ethos-U55 |
| Memory numbers | `MemoryPlanner::estimate` on the host, pinned by tests, equal to what `init` takes from the arena up to alignment padding | the reference models of real size on a board (`doc/memory_budget.md`); what a board has left for a node is measured per board (`examples/train_compare/README.md`, section 14.5) |
| Speed | host timings in `doc/convolution.md`; *boards*: per-sample timings in `boards/README.md` and the board READMEs | larger models on the boards |
| Sensor application and gesture showcase | host tests of the windows, the statistics of a window as model input, rehearsal and the measurements a head counts (`tests/test_sensor_teaching.cpp`: three movements made by a program, taught one after the other, are learned in each of its 20 simulated sessions; 50 of 50 in the longer run of `examples/gestures/README.md`); `examples/gestures/tests` (21 tests); *boards* (2026-11-25): the showcase on the CodeCell C6 alone, split over the C6 and the PSOC Edge kit, and with these two sending raw values to three boards that compute; the recognised class on the displays of the MCBSTM32F200 and the Heltec WiFi Kit 8, seen there by their user (`examples/gestures/README.md`, `boards/common/tools/demo_dashboard/README.md`) | how well movements done by a hand are told apart: in every run that was written down the boards lay on the table |
| Lab tools: control dashboard and demo dashboard | Python suites that touch no board: 58 tests of the control dashboard (15 of them need exported cases in `build/` and skip themselves without) and 96 of the demo dashboard (profiles and their checks, models defined layer by layer, sessions and deploys against a stand-in board, the book of a training); the page of the demo dashboard in headless Chromium against a copy of the dashboard with a stand-in head, and with clicks in the browser it is used in; *boards*: a test run from the control dashboard (MobileNetV1, 2026-11-23); the three shipped profiles and profiles put together on the page built, flashed and taught on one to five boards from the demo dashboard (2026-11-25; its README, "Checked on the boards") | the pages have no automated test of their own; the page of the demo dashboard on a narrow screen; boards other than those of the two READMEs as nodes or sources |
| CI workflows | their commands on a clean export of the branch: the lint job, the `host-release` preset with its tests (103) and the five Python suites (305, 118, 58, 21 and 96 tests; 2026-11-26, with PyTorch 2.15), the release firmware of the six Arm boards (2026-11-24 and 2026-11-26, the PSOC Edge kit's with the files its script fetches; `doc/roadmap.md`, section 2.1) | on GitHub the workflows, rewritten on 2026-11-24, run for the first time with the pull request of this branch (2026-11-26): their state is that of its checks. The boards on Espressif's SDKs, the Sipeed M0S Dock and the cross build for the Raspberry Pi are not in them |

## Limits

- **Layers.** The model input is read by the first layer only; at
  most 16 tensors can be held for skip connections at once; a skip connection cannot cross
  a partition boundary ([`doc/graph_execution.md`](doc/graph_execution.md), section 7).
- **int8.** The rescale of `Linear` and `Conv2d` is float32. The weights of a `Conv2d`
  layer with weight scales cannot be trained (freeze them; `Linear` layers with weight
  scales are trained). `MemoryPlanner::estimate` still plans such a configuration although
  `ModelRuntime::init` refuses it. Models with `LSTM` or `GRU` layers cannot carry scales
  ([`doc/quantisation.md`](doc/quantisation.md), section 6).
- **Recurrent layers.** State and gates are float32 in every data type. The sequence
  length is fixed by the model. Gradients do not cross calls
  ([`doc/recurrent_layers.md`](doc/recurrent_layers.md), section 9).
- **Training.** One sample per call; a batch is a micro batch of calls. BatchNorm
  statistics are not updated. A layer with a fused `HardSwish` cannot be trained through:
  `init` refuses a training mode whose backward pass runs through such a layer. Head
  training behind frozen layers with a fused `HardSwish` works (MobileNetV3-Small); to
  train such layers, export with `--fuse_hardswish never`
  ([`doc/activations.md`](doc/activations.md), section 4).
- **Optimizer state** (momentum, Adam moments, the count of optimizer steps) lives in RAM.
  It starts from zero with every `ModelRuntime::init`, is not part of a checkpoint, and is
  left as it is when a checkpoint is loaded into a running runtime
  ([`doc/on_device_training.md`](doc/on_device_training.md), "Optimizers").
- **Heap.** `ModelInfo` and `ModelRuntime` allocate their per-layer tables on the heap
  during validation and `init` (172 bytes per layer on a 32-bit core: 14 KB for the 80
  layers of a MobileNetV3-Small). Inference and training calls do not allocate.
- **Cluster.** The nodes form a chain: every node needs a stream to the next one and to
  node 0. There is no retransmission layer; a failed micro batch is aborted and repeated.
  With complete images every node holds the whole model, and the smallest node bounds the
  model size. With partition images ([`doc/file_format.md`](doc/file_format.md), section
  3.3) every node holds the parameters of its own layers only, so a distributed model can
  be larger than any one node (`examples/train_compare/README.md`, section 14.4); such a
  cluster cannot repair a node whose checkpoints were lost, because no other node holds its
  parameters.
- **Hardware acceleration.** One backend: NNLite of the PSOC Edge, for the int8 `Linear` and
  `Conv2d` layers of an inference. Every call copies the tensors of its layer into the NPU's
  workspace and back. Results are not the bits of the software kernels, so comparisons that
  need identical bits run without it. The firmware applications of `boards/common` have no
  switch for it ([`doc/hardware_acceleration.md`](doc/hardware_acceleration.md), section 6).
- **Hardware.** See [Verification status](#verification-status).

## Devcontainer

Open the folder in VS Code and choose **Dev Containers: Reopen in Container**. The
devcontainer installs the host compiler, CMake, Ninja, Python tooling, the Arm embedded
tools and OpenOCD; its `postCreateCommand` installs `nmcm/common` and configures the
`host-debug` preset. It is Debian 13 with g++ 14.2 and the Arm GNU toolchain 14.2.rel1, the
versions these sources are built and tested with; the CI jobs run in the same system.
