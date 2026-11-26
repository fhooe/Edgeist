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

Edgeist runs neural networks on microcontrollers and keeps training them there. A model is
designed and trained in PyTorch on a PC, exported into two binary files and linked into a
firmware. On the device a C++ runtime executes it (inference) and retrains it with the data the
device sees (on-device training), in a block of RAM whose size is known before the firmware is
flashed, and keeps the retrained weights across a reset.

| Part | What it is | Where |
| --- | --- | --- |
| Runtime | a C++20 library for inference and on-device training: no exceptions, no RTTI, no heap allocation in inference and training calls, no dependencies | `runtime/` (`edgeist::runtime`) |
| Exporter | Python: turns a PyTorch model into the two files of the model format, and checks them | `nmcm/` |
| Board firmware | start-up, console, flash driver and network of thirteen boards, with the application of your choice on top (optional) | `boards/`, `platform/` |
| Several devices | one model split by layers across devices (optional) | `distributed/` |
| Dashboards | web pages that do the steps of this page for the boards of a lab (optional) | [`doc/dashboards.md`](doc/dashboards.md) |

**This page shows how Edgeist is used by hand**: every step from a model in Python to a
microcontroller that infers and retrains is a command or a call that you write yourself, with
your own model, your own data and your own hardware.
[`examples/own_model`](examples/own_model/README.md) is the same way in full, with four models
that run as they are: vision, time series, regression and clustering.

```text
 1 design and train     2 save and export        3 check          4 link in           5 call the runtime       6 flash
 PyTorch (Python)   ->  model.pth             -> nmcm_checker  -> .incbin in an    -> validate, plan memory, -> your board
                        model.hex                edgeist-desktop   assembly file,     inference, retraining,
                        model_trainable.hex                        CMake              checkpoint
```

## Try it

A Linux PC with a C++20 compiler (g++ 13 or newer), CMake 3.21 or newer, Ninja and Python 3 is
enough for everything on this page except the last step. The [devcontainer](#devcontainer) has
all of it, and the cross compiler for the Arm boards.

```bash
cmake --preset host-release && cmake --build --preset host-release     # the runtime, the tools, the example programs
ctest --preset host-release                                             # 107 tests (they need python3 with numpy)
build/host-release/examples/own_model/edgeist-own-model-vision          # a device program with a model linked in
```

```text
Model: 8 layers, 508 bytes; weights 5196 bytes; 144 inputs, 3 outputs
Weights: as built into the firmware, checkpoint generation 0
Memory: the model needs 10764 bytes of working memory (activations 9216, gradients 204, optimizer 0); the arena has 1048576
Inference: 45 test samples; share of the test samples it gets right: 0.0000; largest difference to the outputs of the PC: 0.000002
Inference: 59 microseconds per sample
Retraining: 20 epochs over 60 samples; mean loss 5.4325 in the first epoch, 0.0810 in the last
Inference after the retraining: share of the test samples it gets right: 1.0000 (before: 0.0000)
Checkpoint: generation 1 committed (5196 bytes)
Arena: 10764 of 1048576 bytes used at most
Done: the device computes what the PC computed
```

That program is what a firmware does, built for the PC: a small convolutional network that was
trained on the PC meets pictures from a camera that was turned afterwards, gets them wrong,
retrains its last layer with 60 labelled pictures, gets them right and stores the new weights.
With PyTorch you make the model yourself:

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt     # once: numpy, PyTorch
.venv/bin/python examples/own_model/vision.py                          # steps 1 and 2: writes build/own_model/vision/
build/host-release/examples/own_model/edgeist-own-model-vision build/own_model/vision     # the device program on your files
```

## From a PyTorch model to a microcontroller

### 1. Design the model and train it (Python)

A model is an ordinary PyTorch module. Four tasks, as the examples solve them:

```python
# Vision: which of three shapes is in a picture of 12 x 12 grey values       (examples/own_model/vision.py)
class SmallCnn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.classifier = nn.Linear(16, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))            # logits


# Time series: which of three movements, from 24 samples of a 3-axis accelerometer       (timeseries.py)
class GruClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gru = nn.GRU(input_size=3, hidden_size=12, batch_first=True)
        self.classifier = nn.Linear(12, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        states, _ = self.gru(x)
        return self.classifier(states[:, -1, :])            # the state after the last step


# Regression: one quantity from four sensor readings                                    (regression.py)
model = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 16), nn.Tanh(), nn.Linear(16, 1))

# Clustering: the nearest of three centres that k-means found on the PC                 (clustering.py)
model = nn.Sequential(nn.Linear(2, 3), nn.Softmax(dim=1))   # weights 2 c, bias -|c|^2 for each centre c
```

It is trained on the PC as any PyTorch model is. What decides whether it can go to a device
as it is:

* **The layers** are among those of [What is supported](#what-is-supported).
* **One input, one output.** One sample is a picture `(C, H, W)`, a sequence `(T, I)` or a vector
  `(N,)`; the device gets it as a flat array of float32 in this order.
* **The last layer fits the loss** the device will train with: logits with
  `SoftmaxCrossEntropy`, a `Softmax` with `CrossEntropy`, any values with `MeanSquaredError`
  ([the table of the guide](examples/own_model/README.md#1-design-the-model-and-train-it)).
* **It fits the memory** of the device: step 3 tells you before anything is flashed.

### 2. Save it and export it

```python
torch.save(model, "build/own_model/vision/model.pth")      # the PyTorch model: to train it further later

from nmcm_common.frontends.torch_hooks import trace_hooks              # nmcm/common on PYTHONPATH, or pip install -e nmcm/common
from nmcm_common.frontends.torch_verify import verify_against_torch
from nmcm_common.export import ExportOptions, export_graph, write_outputs

model.eval()
graph = trace_hooks(model, (1, 12, 12))            # the model as a graph of layers; the shape of one sample, no batch dimension
print(verify_against_torch(model, graph).line())   # the graph computes what PyTorch computes
result = export_graph(graph, ExportOptions())      # every pass is checked against a reference executor
write_outputs(result, "build/own_model/vision", header_out_dir="build/own_model/vision")
```

A model whose `forward()` does more than call its layers in a row (`nn.GRU`, `nn.LSTM`, a skip
connection) is read with `trace_fx` instead of `trace_hooks`. A saved model of standard layers,
here the one that `regression.py` saved, also goes through the command line:

```bash
PYTHONPATH=nmcm/common:nmcm/parser .venv/bin/python -m nmcm_parser --model build/own_model/regression/model.pth \
    --input_size "(4,)" --hex_out_dir build/own_model/regression --header_out_dir build/own_model/regression
```

Either way writes the model in the structures of Edgeist, two binary files:

| File | Content | On the device |
| --- | --- | --- |
| `model.hex` | the model image: the layers, their shapes, where their parameters are (raw binary, despite the name) | in flash, read in place, never written |
| `model_trainable.hex` | the trainable image: weights and biases as float32 (or float16, int8) | in flash as the factory weights; a copy in RAM while they are trained; a checkpoint is this copy |

and beside them `model.json`, both files in readable form. The exporter can also fold
BatchNorm, fuse activations, quantise to int8 and keep frozen parameters in flash
([`doc/exporter.md`](doc/exporter.md)); the format is described byte by byte in
[`doc/file_format.md`](doc/file_format.md).

### 3. Check the files, and see what the model needs

```bash
PYTHONPATH=nmcm/common:nmcm/checker .venv/bin/python -m nmcm_checker \
    --model build/own_model/vision/model.hex --trainable build/own_model/vision/model_trainable.hex
build/host-release/examples/desktop/edgeist-desktop --model build/own_model/vision/model.hex \
    --trainable build/own_model/vision/model_trainable.hex --mode last-layer --loss softmax-cross-entropy
```

The first lists every layer with its parameters and says whether the files are consistent. The
second has the runtime validate the model and print its memory report: flash for the two files,
RAM for the copy of the weights, and the working memory of the runtime
(`total_peak_sram_bytes`). What the device shall do decides most of it. For the vision model
(508 bytes of model, 5,196 bytes of weights):

| The device | Options | Working memory |
| --- | --- | ---: |
| only infers | `--validate-only` | 9,216 bytes |
| retrains the last layer | `--mode last-layer` | 10,764 bytes |
| retrains every layer, SGD | `--mode full` | 40,460 bytes |
| retrains every layer, Adam | `--mode full --optimizer adam` | 50,852 bytes |

### 4. Link the files into the program

A microcontroller has no file system: the two files become part of the firmware. The assembler
copies a file into an object file, and the linker places it in read-only memory, which is flash
([`examples/own_model/device/embed.S`](examples/own_model/device/embed.S)):

```asm
    .section .rodata.own_model, "a", %progbits
    .balign 16
    .global own_model_start
    .global own_model_end
own_model_start:
    .incbin OWN_MODEL_FILE              /* a quoted path, given by the build */
own_model_end:
```

The build names the files and makes the object again when one changes
([`examples/own_model/CMakeLists.txt`](examples/own_model/CMakeLists.txt); the third file,
`samples.bin`, is the example's test data):

```cmake
add_executable(edgeist-own-model-vision device/main_host.cpp device/run_model.cpp device/embed.S)
target_link_libraries(edgeist-own-model-vision PRIVATE edgeist::runtime)      # all of Edgeist that a device needs
target_compile_definitions(edgeist-own-model-vision PRIVATE
    "OWN_MODEL_FILE=\"${directory}/model.hex\""
    "OWN_WEIGHTS_FILE=\"${directory}/model_trainable.hex\""
    "OWN_SAMPLES_FILE=\"${directory}/samples.bin\"")
set_property(SOURCE device/embed.S APPEND PROPERTY OBJECT_DEPENDS ${_files})
```

C++ reaches a file through the two symbols at its start and its end:

```cpp
extern "C" const unsigned char own_model_start[], own_model_end[];
const edgeist::ConstByteSpan model(reinterpret_cast<const std::byte*>(own_model_start), own_model_end - own_model_start);
```

### 5. Inference and retraining: the calls of the runtime

```cpp
#include "edgeist/edgeist.hpp"

// The model: validate it, read what it is. It stays in flash.
static edgeist::ModelInfo info;
auto status = edgeist::validate_model(model, factory_weights, &info);

// The weights: training changes them, so they get a copy in RAM, of the size of model_trainable.hex.
alignas(16) static std::array<std::byte, WEIGHT_BYTES> weights;
std::memcpy(weights.data(), factory_weights.data(), factory_weights.size());

// What is trained, with which loss and optimizer.
edgeist::TrainingConfig config {};
config.mode = edgeist::RuntimeMode::LastLayerTraining;       // or FullTraining, FrozenLayerTraining, InferenceOnly
config.loss = edgeist::LossKind::SoftmaxCrossEntropy;        // the model ends in logits
config.optimizer = edgeist::OptimizerKind::Sgd;              // or Momentum, Adam
config.learning_rate = 0.05F;
config.micro_batch_size = 8;

// Does it fit? Before anything is allocated.
edgeist::MemoryReport report;
status = edgeist::MemoryPlanner::estimate(info, config, report);     // report.total_peak_sram_bytes

// The runtime takes all its buffers from one array, the arena, now. No call behind this allocates.
alignas(16) static std::array<std::byte, ARENA_BYTES> arena_bytes;
static edgeist::ScratchArena arena { edgeist::ByteSpan(arena_bytes) };
static edgeist::SramStorage storage { edgeist::ByteSpan(weights) };
static edgeist::ModelRuntime runtime;
status = runtime.init(edgeist::ModelView { model, edgeist::ConstByteSpan(weights) }, storage, arena, config);

// Inference: one sample in, one result out, as spans of float32.
status = runtime.inference(input, output);

// Retraining, one micro batch: the gradients of its samples add up, then one step of the optimizer.
status = runtime.begin_micro_batch();
for (std::size_t i = 0; i < 8; ++i) {
    status = runtime.train_sample(sample[i], target[i], &loss);      // forward pass, loss, backward pass
}
status = runtime.apply_updates(8);

// The retrained weights survive a reset: two slots of flash, written in turn.
static edgeist::CheckpointManager checkpoints(flash, factory_weights, edgeist::model_fingerprint(model));
status = checkpoints.init();
status = checkpoints.load_latest(edgeist::ByteSpan(weights));        // at start: the newest checkpoint, else the factory weights
status = checkpoints.commit(edgeist::ConstByteSpan(weights));        // after a retraining
```

Every call returns a `Status`; check it (`status.ok()`, `status.message`). The complete
program, with the checks, the memory plan printed and a loop over samples, is
[`examples/own_model/device/run_model.cpp`](examples/own_model/device/run_model.cpp): 300 lines,
the same file on the PC and in a firmware.

### 6. On the microcontroller

**A board of this repository.** The firmware of the [boards](#boards) brings start-up, clock,
console and flash driver and calls `edgeist_app_run()`, which you write. The example's
application, with a model of your choice linked in:

```bash
cmake --preset nucleo-h563zi-release -B build/own-model-h563 \
    -DOWN_MODEL=examples/own_model/vision -C examples/own_model/firmware.cmake
cmake --build build/own-model-h563            # build/own-model-h563/boards/nucleo-h563zi/edgeist-nucleo-h563zi.elf
```

`firmware.cmake` sets `EDGEIST_BOARD_APP=custom`, the sources of the application
(`EDGEIST_BOARD_APP_SOURCES`) and the three files of the model (here those of the repository; a
directory that a script wrote works the same). Your own application takes the same settings.
Flashing and the console of every board: [`boards/README.md`](boards/README.md).

**Your own hardware.** Edgeist is a CMake library without dependencies. In the firmware project
you already have, with your start-up code, linker script and `printf`:

```cmake
add_subdirectory(path/to/Edgeist edgeist)          # with EDGEIST_BUILD_TESTS and EDGEIST_BUILD_EXAMPLES set to OFF
target_link_libraries(my_firmware PRIVATE edgeist::runtime)
```

built with `-DEDGEIST_ENABLE_EXCEPTIONS=OFF -DEDGEIST_ENABLE_RTTI=OFF` and your toolchain file
(or `cmake/toolchains/arm-none-eabi-gcc.cmake` with `EDGEIST_TARGET_CPU_FLAGS` for your core).
Checkpoints need a `FlashDriver` (four functions) for a region of your flash that holds two
slots; without one the retrained weights live in RAM until the next reset. A core without a floating-point unit works
and is slower. [The guide, step 8](examples/own_model/README.md#8-on-a-microcontroller), has both
ways in full.

### The four examples

| Script in [`examples/own_model`](examples/own_model/README.md) | Model | Flash: model + weights | RAM: weights + working memory | One inference on a Cortex-M33 | On the device |
| --- | --- | ---: | ---: | ---: | --- |
| `vision.py` | 2 x `Conv2d`, pooling, `Linear` | 508 + 5,196 bytes | 5,196 + 10,764 | 8.7 ms | the camera is turned by a quarter: 0 % right, after retraining the last layer 100 % |
| `timeseries.py` | `GRU`, `Linear` | 200 + 2,604 | 2,604 + 15,348 | 3.2 ms | the sensor sits on its side: 27 % right, after retraining all layers through time (Adam) 100 % |
| `regression.py` | 3 x `Linear` with `Tanh` | 336 + 1,476 | 1,476 + 2,004 | 0.3 ms | a sensor has aged: mean error 0.197, after retraining 0.015 |
| `clustering.py` | `Linear`, `Softmax` from k-means | 152 + 36 | 36 + 112 | 0.2 ms | a cluster has moved: 83 % right, after retraining 100 % |

The data of all four are made by the scripts, so that nothing has to be downloaded; the guide
says where your own data, your own model and your own sensor go in. The numbers are those of a
FRDM-MCXN947 (Cortex-M33, 150 MHz), on which the firmware with this application ran with all four
models on 2026-11-26: it printed the lines of the program on the PC, with the same losses to the
last digit, and after a reset it started with the retrained weights of its checkpoint. For the
other boards the firmware was built (eleven of the thirteen, every chip family among them) and
not run ([`doc/verification.md`](doc/verification.md)).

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
  reference models on a board).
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
[`doc/verification.md`](doc/verification.md), "Limits", has the complete list.

## Boards

The runtime needs a C++20 compiler and nothing of a board. For these thirteen the repository has
a firmware (start-up, clock, console, checkpoint flash, network), into which an application is
built: the default one (MNIST: inference, a training round, a checkpoint), `train_compare`,
the sensor or the camera application, or your own (`-DEDGEIST_BOARD_APP=custom`).

| Board | Chip and core | Network | Built with |
| --- | --- | --- | --- |
| NUCLEO-H563ZI | STM32H563, Cortex-M33 | Ethernet | `cmake --preset nucleo-h563zi-release` (Arm GNU toolchain) |
| NUCLEO-F767ZI | STM32F767, Cortex-M7 | Ethernet | `nucleo-f767zi-release` |
| NUCLEO-N657X0-Q | STM32N657, Cortex-M55 | Ethernet | `nucleo-n657x0-q-release` |
| FRDM-MCXN947 | NXP MCXN947, Cortex-M33 | Ethernet | `frdm-mcxn947-release` |
| Keil MCBSTM32F200 | STM32F207, Cortex-M3 without FPU; a display | Ethernet | `mcbstm32f200-release` |
| PSOC Edge E84 AI Kit | Infineon PSE846, Cortex-M55; 16 sensor channels; an NPU | WLAN | `psoc-edge-e84-ai-release`, after its `tools/fetch_drivers.py` |
| SparkFun Thing Plus ESP32, Wemos LOLIN32, D1 Mini ESP32 | ESP32, two Xtensa LX6 cores | WLAN | ESP-IDF v6.1: `boards/<board>/tools/idf.sh build` |
| Microbots CodeCell C6 | ESP32-C6, RISC-V without FPU; motion and light sensors | WLAN | ESP-IDF v6.1: `boards/codecell-c6/tools/idf.sh build` |
| Heltec WiFi Kit 8 | ESP8266, 80 KiB of data RAM; an OLED | WLAN | ESP8266 RTOS SDK v3.4: `boards/heltec-wifi-kit-8/tools/sdk.sh build` |
| Sipeed M0S Dock | Bouffalo BL616, RISC-V with FPU | WLAN | `sipeed-m0s-dock-release` with Bouffalo's GCC, after its `tools/fetch_drivers.py` |
| Raspberry Pi Zero W | ARM1176 under Linux; a camera | WLAN | `raspberry-pi-zero-w-release` (cross build with clang) |

[`boards/README.md`](boards/README.md) has what ran on each board, how each is flashed and where
its console is, and how a board is added; [`doc/stm32h563zi.md`](doc/stm32h563zi.md) the
settings of a firmware build; in German: [`doc/de/edgeist_boards_portierung.pdf`](doc/de/edgeist_boards_portierung.pdf).

## More examples

| Example | Shows |
| --- | --- |
| [`examples/own_model`](examples/own_model/README.md) | a model of your own by hand, from PyTorch to the device: vision, time series, regression, clustering |
| [`examples/train_compare`](examples/train_compare/README.md) | known networks (MobileNetV1, V2, V3-Small, LSTM, GRU; fp32 and int8): export with a data set and a recipe, train on the PC and on one or several devices, compare the two trainings step by step |
| [`examples/mnist_training`](examples/mnist_training/README.md), [`examples/mnist_tiny`](examples/mnist_tiny/README.md) | MNIST with `edgeist-desktop`: packing the data, training, evaluation, checkpoints; a model of 2 KB for boards with little RAM |
| `examples/embedded` | the calls of the runtime with fixed buffers, in one file |
| [`examples/sensors`](examples/sensors/README.md), [`examples/gestures`](examples/gestures/README.md) | a firmware application that learns classes from live sensor windows, taught over the network; three movements learned one after the other |
| [`examples/camera`](examples/camera/README.md) | torchvision's MobileNets on a Raspberry Pi Zero W with its camera, classes learned from the camera |
| [`examples/distributed_host`](examples/distributed_host/README.md), [`examples/showcase`](examples/showcase/README.md) | one model in several processes or on several boards; a head retrained on a board while the PC computes the frozen backbone |

## With a dashboard instead

The steps of this page can also be done from a browser, for boards of this repository that are
connected to the PC: a model put together layer by layer, the memory of every board checked, the
firmware built and flashed, classes taught on the boards from their sensors, the result shown on
displays in the network. The dashboards use the exporter, the runtime and the firmware described
here and add no computation of their own. [`doc/dashboards.md`](doc/dashboards.md) describes
them, what they need, and how their results (model files, firmware builds) lead back into your
own code.

## Repository layout

```text
runtime/                     C++20 runtime library (edgeist::runtime)
  include/edgeist/           public headers; edgeist/edgeist.hpp includes all of them
  src/                       model reader, plans, runtime, layer kernels, losses, optimizers,
                             checkpoint manager, simulated flash
nmcm/                        Python exporter and model tools (common, parser, checker, packer, generator)
examples/own_model/          a model of your own by hand: four models in Python, the device program, its build
examples/train_compare/      MobileNet V1/V2/V3-Small, LSTM or GRU: export, train on the PC and on one or several devices, compare
examples/desktop/            host CLI: validation, memory report, MNIST training and evaluation
examples/embedded/           fixed-buffer integration example (runs on the host)
examples/mnist_training/     MNIST model and data fixture, walkthrough
examples/mnist_tiny/         a small MNIST model (2 KB of parameters) for boards with little RAM; a small CNN
examples/sensors/            the sensor application: live sensor windows, classes taught over the network (model, README)
examples/gestures/           showcase: a board learns three movements one after the other, the displays in the network show the class
examples/camera/             the camera application: torchvision's MobileNets without PyTorch, edgeist-classify, README
examples/showcase/           train on the PC, split the network, retrain the head on a board; with a dashboard
examples/distributed_host/   one process per node over TCP, compared with a single-process run
examples/common/             code shared by examples (default partition table)
boards/                      board firmware, separated from the Edgeist implementation:
  common/                    shared: main(), the applications, abstract network layer (lwIP, ESP-IDF, ESP8266, Bouffalo, Linux)
  common/tools/              lab tools: discovery, echo, address check, the three dashboards;
                             a lab's own hardware beside the lab files (lab_file.py), the fetch of vendor files (vendor_files.py)
  <board>/                   one directory per board: start-up, board init, drivers, linker script, tools to flash it
platform/<family>/           Edgeist drivers of a chip family or system: checkpoint flash, cycle timer
                             (stm32h5, stm32f7, stm32n6, stm32f2, mcxn, psoc_edge, esp32, esp8266, bl616, linux);
                             psoc_edge also: NNLite, the NPU, as accelerator of inference
distributed/                 one model across several devices (edgeist::distributed)
  include/, src/             transport interface, wire protocol, coordinator and worker
  transports/                host_loopback (tests), posix_tcp (sockets), lwip_tcp (bare metal), w5500 (SPI)
tools/                       Python golden model, model validation, MNIST packing, test scripts
tests/                       C++ tests; numerical tests compare against the golden model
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

| CMake option | Default | |
| --- | --- | --- |
| `EDGEIST_ENABLE_TRAINING` | `ON` | `OFF` compiles the training code out: an inference-only library (preset `inference-only`) |
| `EDGEIST_ENABLE_EXCEPTIONS`, `EDGEIST_ENABLE_RTTI` | `ON` | for the examples and tools on a PC; the libraries need neither, a firmware sets both `OFF` |
| `EDGEIST_BUILD_TESTS`, `EDGEIST_BUILD_EXAMPLES` | `ON` | `OFF` when Edgeist is a part of another project |
| `EDGEIST_BOARD` | empty | a directory under `boards/`: builds its firmware (set by the board presets) |

[`doc/architecture.md`](doc/architecture.md) describes how the parts fit together.

## Documentation

[`doc/README.md`](doc/README.md) is the index. The main pages:

| Page | Content |
| --- | --- |
| [`examples/own_model/README.md`](examples/own_model/README.md) | the guide to the use by hand: a model of your own from PyTorch to a microcontroller, step by step, with four examples and a list of what goes wrong |
| [`doc/exporter.md`](doc/exporter.md), [`doc/file_format.md`](doc/file_format.md) | the exporter and the model format |
| [`doc/on_device_training.md`](doc/on_device_training.md) | training modes, losses, optimizers, memory of partial training |
| [`doc/memory_budget.md`](doc/memory_budget.md) | flash and RAM of the reference models on a board; the fields of the memory report |
| [`doc/checkpointing.md`](doc/checkpointing.md) | retrained weights in flash: layout, commit, recovery, drivers |
| [`doc/activations.md`](doc/activations.md), [`doc/convolution.md`](doc/convolution.md), [`doc/graph_execution.md`](doc/graph_execution.md), [`doc/recurrent_layers.md`](doc/recurrent_layers.md), [`doc/quantisation.md`](doc/quantisation.md) | the runtime, topic by topic |
| [`doc/hardware_acceleration.md`](doc/hardware_acceleration.md) | an accelerator for the `Linear` and `Conv2d` layers of an inference: the interface, NNLite on the PSOC Edge, how far its results are from the software's |
| [`boards/README.md`](boards/README.md), [`doc/stm32h563zi.md`](doc/stm32h563zi.md), [`doc/networking.md`](doc/networking.md) | the board firmware: structure, building, flashing, settings, adding a board; its network layer for Ethernet and WLAN |
| [`doc/distributed_protocol.md`](doc/distributed_protocol.md), [`doc/transports.md`](doc/transports.md) | one model on several devices |
| [`doc/dashboards.md`](doc/dashboards.md) | the dashboards: Edgeist from a browser, for the boards of a lab |
| [`doc/architecture.md`](doc/architecture.md), [`doc/testing.md`](doc/testing.md) | how the parts fit together; how everything is tested |
| [`doc/verification.md`](doc/verification.md) | what has been executed, on what, and what has not; the limits of the runtime |
| [`CHANGELOG.md`](CHANGELOG.md), [`doc/roadmap.md`](doc/roadmap.md) | what changed since version 2.0.0; the open work |
| [`doc/de/`](doc/de/README.md) | in German: a handbook for first-time users, a quick start, a cheat sheet, a guide to the board firmware and to porting it, a short guide to the demo dashboard, and the open work as the task of a master's thesis |

## Status

Version 2.1.0 adds MobileNetV1, V2 and V3-Small, LSTM and GRU to version 2.0.0 and brings back the
features that 2.0.0 had dropped ([`CHANGELOG.md`](CHANGELOG.md)). The runtime is tested on the PC
against a reference model in Python: 107 tests in each of four build configurations (debug,
release, AddressSanitizer, UndefinedBehaviorSanitizer) and 92 in a fifth without the training
code, without a compiler warning. The firmware has run on thirteen boards since November 2026,
with inference, retraining and checkpoints on each; the runtime computes `exp`, `log` and `tanh`
itself, so that a board gives the bits of the PC ([`doc/testing.md`](doc/testing.md), section 7).
What was executed for each part and what was not, and the limits of the runtime, are in
[`doc/verification.md`](doc/verification.md).

## Devcontainer

Open the folder in VS Code and choose **Dev Containers: Reopen in Container**. The
devcontainer installs the host compiler, CMake, Ninja, Python tooling, the Arm embedded
tools and OpenOCD; its `postCreateCommand` installs `nmcm/common` and configures the
`host-debug` preset. It is Debian 13 with g++ 14.2 and the Arm GNU toolchain 14.2.rel1, the
versions these sources are built and tested with; the CI jobs run in the same system.
