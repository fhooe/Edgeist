# A model of your own: from PyTorch to a microcontroller, by hand

This page takes one model the whole way, with every command and every call: it is designed
and trained in Python, saved, exported into the two files Edgeist loads, linked into a program,
run, retrained on the device and kept across a reset. Nothing here uses a dashboard, a network
or a tool that hides a step: what you see is what a firmware does.

```text
 1 design and train     2 save       3 export              4 check           5 link in          6 run
 PyTorch (Python)   ->  model.pth -> model.hex          -> nmcm_checker   -> .incbin in an   -> validate, plan memory,
                                     model_trainable.hex   edgeist-desktop   assembly file      inference, retraining,
                                                                                                checkpoint: on the PC,
                                                                                                then on the board
```

Four models go this way here, one for each kind of task:

| Script | Task | Model | What changes on the device, and what the retraining does |
| --- | --- | --- | --- |
| [`vision.py`](vision.py) | pictures: which of three shapes | 2 x `Conv2d`, pooling, `Linear` | the camera is turned by a quarter: 0 % right, after retraining the last layer 100 % |
| [`timeseries.py`](timeseries.py) | a second of accelerometer values: which of three movements | `GRU`, `Linear` | the sensor sits on its side: 27 % right, after retraining all layers through time 100 % |
| [`regression.py`](regression.py) | one quantity from four sensor readings | 3 x `Linear` with `Tanh` | a sensor has aged: mean error 0.197, after retraining 0.015 |
| [`clustering.py`](clustering.py) | which cluster a point belongs to | `Linear`, `Softmax` from k-means | a cluster has moved: 83 % right, after retraining 100 % |

The data of all four are made by the scripts, so nothing has to be downloaded. Use them as a
start for your own: [section 9](#9-your-own-model-data-and-device) says what to change.

**You need** a Linux PC with a C++20 compiler (g++ 13 or newer), CMake 3.21 or newer, Ninja and
Python 3 with numpy and PyTorch; for a microcontroller its cross compiler (for the Arm boards
`arm-none-eabi-gcc` with newlib). The devcontainer of the repository has all of it.

## In five minutes

```bash
cmake --preset host-release && cmake --build --preset host-release      # the runtime, the tools, the programs of this page
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt      # once: numpy and PyTorch
.venv/bin/python examples/own_model/vision.py                           # steps 1 to 3: writes build/own_model/vision/
build/host-release/examples/own_model/edgeist-own-model-vision build/own_model/vision     # step 6 on the PC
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

The program is the device: it knows the model only as two files. The camera of this example was
turned after the training on the PC, so the model is wrong at first (0 of 45), and right after
the device has retrained its last layer with 60 labelled pictures. Your numbers differ in the
last digits (section 10). The rest of the page goes through what happened.

## 1. Design the model and train it

A model is an ordinary PyTorch module. This is the one of [`vision.py`](vision.py):

```python
class SmallCnn(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.classifier = nn.Linear(16, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
```

It is trained on the PC as any PyTorch model is (the scripts use Adam for a few seconds). Four
things decide whether it can go to the device as it is:

* **Layers.** `Linear`, `Conv2d` (also grouped and depthwise), `BatchNorm1d/2d`, `LSTM`, `GRU`,
  `ReLU`, `ReLU6`, `Sigmoid`, `Tanh`, `Hardsigmoid`, `Hardswish`, `Softmax`, `MaxPool2d`,
  `AdaptiveAvgPool1d/2d`, `Flatten`, `Dropout`, and in `forward()` the sum and the product of two
  tensors (skip connections). Not: `Conv1d`, `Embedding`, bidirectional recurrent layers,
  `torch.cat` ([`doc/exporter.md`](../../doc/exporter.md), section 2, has every module and call).
  A convolution over a time series works as a `Conv2d` on a picture of one row.
* **One input, one output.** The input of one sample is a picture `(C, H, W)`, a sequence
  `(T, I)` of `T` steps with `I` values each, or a vector `(N,)`. The device gets it as a flat
  array of float32 in exactly this order.
* **The last layer and the loss belong together.** The device computes the loss itself:

  | The model ends in | Loss on the device (`TrainingConfig::loss`) | PyTorch |
  | --- | --- | --- |
  | logits (a `Linear` layer) | `LossKind::SoftmaxCrossEntropy` | `nn.CrossEntropyLoss` |
  | probabilities (`Softmax`) | `LossKind::CrossEntropy` | `nn.NLLLoss` on their logarithm |
  | any values (regression) | `LossKind::MeanSquaredError` | `nn.MSELoss` |
  | logits or a `Sigmoid` (yes/no, several labels) | `LossKind::SigmoidBinaryCrossEntropy` | `nn.BCEWithLogitsLoss` |

  A pair that does not fit is refused when the runtime starts, with the reason.
* **Size.** The weights lie in flash once and in RAM once more when they are trained; the
  activations of the largest layer and, for training, the gradients come on top. Step 4 says how
  much that is before anything is flashed.

What is trained on the device is decided there, not here (`TrainingConfig::mode`: all layers, the
last one, or everything behind a frozen prefix). Clustering is the one task that has no layer of
its own: [`clustering.py`](clustering.py) finds the clusters with k-means on the PC and turns the
centres into a `Linear` layer, whose largest output is the nearest centre.

## 2. Save it

```python
torch.save(model, "build/own_model/vision/model.pth")      # the whole module
```

Keep this file with your training script: it is the model in the form PyTorch can train
further. `torch.save(model.state_dict(), ...)` saves the weights only and needs the class to
build the model again; the exporter's command line wants the whole module.

One thing to know about such a file: it names the class of the model by its module. A class
that is defined in the script that saved it belongs to `__main__`, and no other program can load
that file. Export from the same script (step 3, as the four scripts here do), or keep the class
in a module of its own.

## 3. Export it: the two files of Edgeist

From Python, with the model object at hand ([`common.py`](common.py), `export()`):

```python
from nmcm_common.frontends.torch_hooks import trace_hooks              # nmcm/common on PYTHONPATH, or pip install -e nmcm/common
from nmcm_common.frontends.torch_verify import verify_against_torch
from nmcm_common.export import ExportOptions, export_graph, write_outputs

model.eval()
graph = trace_hooks(model, (1, 12, 12))            # the model as a graph of layers; the shape of one sample, no batch dimension
print(verify_against_torch(model, graph).line())   # the graph computes what PyTorch computes
result = export_graph(graph, ExportOptions())      # every pass is checked against a reference executor
write_outputs(result, "build/own_model/vision", header_out_dir="build/own_model/vision")
```

`trace_hooks` reads a model that is a chain of layers. A model whose `forward()` does more
(`nn.GRU`, `nn.LSTM`, a skip connection, a call like `x.mean(...)`) is read with
`nmcm_common.frontends.torch_fx.trace_fx` instead, as [`timeseries.py`](timeseries.py) does.

Or from the command line, with a saved model of standard layers
([`regression.py`](regression.py) writes one; the result is byte for byte the same):

```bash
PYTHONPATH=nmcm/common:nmcm/parser .venv/bin/python -m nmcm_parser \
    --model build/own_model/regression/model.pth --input_size "(4,)" \
    --hex_out_dir build/own_model/regression --header_out_dir build/own_model/regression
```

Either way writes:

| File | What it is | Where it lives on the device |
| --- | --- | --- |
| `model.hex` | the model image: the layers, their shapes, where their parameters are (raw binary, despite the name) | flash, read in place, never written |
| `model_trainable.hex` | the trainable image: weights and biases, one float32 after the other | flash as the factory weights; a copy in RAM while they are trained; a checkpoint is this copy |
| `model.json` | both files in readable form, to look at | not on the device |
| `model_types.h`, `model_structs.h`, `model_enums.h` | the layout of the files as C++ declarations | not needed: the runtime has them |

These two files are the port of the model into Edgeist's structures. The format is described
byte by byte in [`doc/file_format.md`](../../doc/file_format.md).

Options for later ([`doc/exporter.md`](../../doc/exporter.md)): `--fold_batchnorm` and
`--fuse_activations` (fewer layers, less RAM), `--quantize` with `--calibration_data` (int8),
`--param_encoding float16` (half the flash), `--frozen_placement model` (parameters with
`requires_grad=False` stay in flash and need no RAM).

## 4. Check what was written

```bash
PYTHONPATH=nmcm/common:nmcm/checker .venv/bin/python -m nmcm_checker \
    --model build/own_model/vision/model.hex --trainable build/own_model/vision/model_trainable.hex
```

```text
trainable image: build/own_model/vision/model_trainable.hex (5196 bytes)
model image: build/own_model/vision/model.hex (508 bytes), version '03.00.00', layout 3, 8 layers
input 1x12x12 (CxHxW), output 1x1x3
     0 Conv2d             offset 76, 96 bytes, predecessors [0], weights 72 trainable / 0 frozen, bias 8 / 0
     1 ReLU               offset 172, 28 bytes, predecessors [0]
     2 MaxPool2d          offset 200, 44 bytes, predecessors [1]
     3 Conv2d             offset 244, 96 bytes, predecessors [2], weights 1152 trainable / 0 frozen, bias 16 / 0
     4 ReLU               offset 340, 28 bytes, predecessors [3]
     5 AdaptiveAvgPool2d  offset 368, 40 bytes, predecessors [4]
     6 Flatten            offset 408, 28 bytes, predecessors [5]
     7 Linear             offset 436, 72 bytes, predecessors [6], weights 48 trainable / 0 frozen, bias 3 / 0
the files describe a consistent model with output shape (3,)
OK
```

And the memory the runtime will need, by the runtime itself, for the training you plan:

```bash
build/host-release/examples/desktop/edgeist-desktop --model build/own_model/vision/model.hex \
    --trainable build/own_model/vision/model_trainable.hex --mode last-layer --loss softmax-cross-entropy
```

```text
Model validated successfully.
Layers: 8
...
  "model_flash_bytes": 508,
  "trainable_storage_bytes": 5196,
  "trainable_sram_bytes": 5196,
  ...
  "activation_scratch_bytes": 9216,
  "gradient_bytes": 204,
  "optimizer_state_bytes": 0,
  ...
  "total_peak_sram_bytes": 10764,
```

| Field | Meaning | Where |
| --- | --- | --- |
| `model_flash_bytes` | the model image | flash |
| `trainable_storage_bytes` | the weights as the firmware is built with them | flash |
| `trainable_sram_bytes` | the copy of the weights that training changes | RAM |
| `total_peak_sram_bytes` | the working memory of the runtime, the arena: activations, gradients, optimizer state | RAM |

The mode decides most of it. For this model:

| What the device does | Options | `total_peak_sram_bytes` |
| --- | --- | ---: |
| inference only | `--validate-only` | 9,216 |
| retrains the last layer | `--mode last-layer` | 10,764 |
| retrains every layer, SGD | `--mode full` | 40,460 |
| retrains every layer, Adam | `--mode full --optimizer adam` | 50,852 |

[`doc/memory_budget.md`](../../doc/memory_budget.md) explains every field of the report.

## 5. Put the files into the program

A microcontroller has no file system: the two files become part of the firmware. The assembler
copies a file into an object file with `.incbin`, and the linker places it in read-only memory,
which is flash on a microcontroller ([`device/embed.S`](device/embed.S)):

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
([`CMakeLists.txt`](CMakeLists.txt)):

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

`xxd -i model.hex > model_hex.h` gives the same bytes as a C array, if you prefer a header; mark
the array `alignas(16) const` so that it stays in flash and float32 values can be read in
place. The firmware of the boards in this repository does it with `.incbin` as above
(`boards/common/app/assets.S`), and takes the paths from `EDGEIST_BOARD_MODEL`,
`EDGEIST_BOARD_TRAINABLE` and `EDGEIST_BOARD_SAMPLES`.

## 6. Run it: the calls of the runtime

[`device/run_model.cpp`](device/run_model.cpp) is the whole use of Edgeist on a device, in nine
numbered steps; it is the same file on the PC and in a firmware. Shortened to the calls:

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
config.loss = edgeist::LossKind::SoftmaxCrossEntropy;        // the table of step 1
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

// Inference.
status = runtime.inference(input, output);                   // spans of float32

// Retraining, one micro batch: the gradients of its samples add up, then one step of the optimizer.
status = runtime.begin_micro_batch();
for (each sample of the batch) {
    status = runtime.train_sample(input, target, &loss);     // forward pass, loss, backward pass
}
status = runtime.apply_updates(samples_in_the_batch);
```

Every call returns a `Status`; check it (`status.ok()`, `status.message`). The library is built
without exceptions and RTTI for a microcontroller and throws nowhere.

**The retrained weights survive a reset** when the device has a spare region of flash for two
slots. A `CheckpointManager` writes the RAM copy into them in turn, so that a reset in the middle
of a write leaves the older one intact ([`doc/checkpointing.md`](../../doc/checkpointing.md)):

```cpp
static edgeist::CheckpointManager checkpoints(flash, factory_weights, edgeist::model_fingerprint(model));
status = checkpoints.init();
status = checkpoints.load_latest(edgeist::ByteSpan(weights));         // at start: the newest checkpoint, else the factory weights
...
status = checkpoints.commit(edgeist::ConstByteSpan(weights));         // after a retraining
```

`flash` is a `FlashDriver`: four functions (geometry, erase, program, read) and a fifth for
flash that can be read in place (`runtime/include/edgeist/runtime/checkpoint.hpp`). The
repository has one for every chip family of its boards (`platform/`) and a simulated one for
the PC (`SimulatedFlashDriver`), which the program of this page uses.

What the four models need, as the programs print it:

| | Flash: model + weights | RAM: copy of the weights | RAM: arena, at most | Retraining |
| --- | ---: | ---: | ---: | --- |
| vision | 508 + 5,196 bytes | 5,196 | 10,764 | last layer, SGD |
| time series | 200 + 2,604 | 2,604 | 15,348 | all layers, Adam, through 24 steps |
| regression | 336 + 1,476 | 1,476 | 2,004 | all layers, SGD |
| clustering | 152 + 36 | 36 | 112 | all layers, SGD |

(The arena as the FRDM-MCXN947 used it. A PC with 64-bit pointers pads more: the clustering model
takes 120 bytes there, the other three the same.)

A device that only infers needs less. Its weights can stay in flash, without a copy in RAM,
and its arena holds no gradients (the vision model: 10,368 bytes of arena, nothing else):

```cpp
edgeist::TrainingConfig config {};                                   // mode: RuntimeMode::InferenceOnly
config.trainable_storage = edgeist::StorageKind::Flash;              // the weights are read where they are
static edgeist::FlashStorage storage { factory_weights };            // in place of SramStorage
status = runtime.init(edgeist::ModelView { model, factory_weights }, storage, arena, config);
```

The runtime itself takes about 114 KB of flash in a firmware for a Cortex-M33, and about 83 KB
when it is built without the training code (`-DEDGEIST_ENABLE_TRAINING=OFF`); both are measured
in the firmware of the NUCLEO-H563ZI, from its linker map. That is nearly the whole library
whatever the model, because which layers a model uses is decided when it is loaded, not when the
firmware is linked.

## 7. On the PC

The host build makes one program per model, with the model files of this directory linked in
(section 10), and runs them as tests:

```bash
cmake --build --preset host-release
build/host-release/examples/own_model/edgeist-own-model-timeseries           # the model that was linked in
build/host-release/examples/own_model/edgeist-own-model-timeseries build/own_model/timeseries   # files of a directory instead
ctest --preset host-release -R own_model
```

With a directory as argument the program reads the three files from disk: change the script,
run it, and try the result at once, without building. Any of the four programs runs any of
the models that way. `--expect-improvement` makes it fail unless the retraining made the model
better, which is what the tests check.

`--restart` adds a second start, as after a reset: the RAM is cleared, the flash with the
checkpoint stays, and the device has to find its retrained weights again.

```text
--- restart: the RAM is cleared, the flash with the checkpoint stays ---
Model: 8 layers, 508 bytes; weights 5196 bytes; 144 inputs, 3 outputs
Weights: from a checkpoint, checkpoint generation 1
Memory: the model needs 10764 bytes of working memory (activations 9216, gradients 204, optimizer 0); the arena has 1048576
Inference: 45 test samples; share of the test samples it gets right: 1.0000 (retrained weights: not compared with the outputs of the PC)
Retraining: 20 epochs over 60 samples; mean loss 0.0782 in the first epoch, 0.0485 in the last
Inference after the retraining: share of the test samples it gets right: 1.0000 (before: 1.0000)
Checkpoint: generation 2 committed (5196 bytes)
Done: the device runs the weights of its checkpoint
```

The model is right from the first sample on, and the program no longer compares its outputs with
those of the PC: the samples carry what the PC computed with the weights of the firmware, and
these are other weights now. One thing a second start shows with the time-series model: the
state of an optimizer lives in RAM and starts from zero after a reset
([`doc/on_device_training.md`](../../doc/on_device_training.md), "Optimizers"). Adam's first steps
are then large again, the loss of the first epoch goes up to 0.1273, and after this second
retraining the model gets 58 of the 60 test windows right instead of all 60. The example retrains
at every start to show the mechanism; an application retrains when it has new labelled data.

A PC is a good first device: the runtime is the same code as on a board, and its results are
the same bits as on every board of this repository (the library computes `exp`, `log` and
`tanh` itself, [`doc/testing.md`](../../doc/testing.md), section 7). The line "largest
difference to the outputs of the PC" compares the device with the exporter's reference
executor in Python, which is another program: there a few units in the last place are normal.

## 8. On a microcontroller

### A board of this repository

The boards under [`boards/`](../../boards/README.md) share one firmware frame: start-up, clock,
console, flash driver, optionally the network. Since this example it takes an application of
your own: `EDGEIST_BOARD_APP=custom` and `EDGEIST_BOARD_APP_SOURCES`, source files of which one
defines `void edgeist_app_run(void)`. [`device/firmware_app.cpp`](device/firmware_app.cpp) is
such an application: the same `run_model.cpp`, with static buffers, the board's flash for the
checkpoints and its clock.

```bash
cmake --preset frdm-mcxn947-release -B build/own-model-mcxn \
    -DOWN_MODEL=examples/own_model/vision -C examples/own_model/firmware.cmake
cmake --build build/own-model-mcxn
~/.local/share/pipx/venvs/pyocd/bin/python boards/frdm-mcxn947/tools/mcxn_flash.py flash \
    build/own-model-mcxn/boards/frdm-mcxn947/edgeist-frdm-mcxn947.elf       # the Python that has pyOCD
```

This is the FRDM-MCXN947 (Cortex-M33, 150 MHz), on which it ran on 2026-11-26. The board prints
on its console (the serial port of its debug probe, 115200 baud) what the program printed on the
PC:

```text
Edgeist 2.1.0 on FRDM-MCXN947: a model of your own
Model: 8 layers, 508 bytes; weights 5196 bytes; 144 inputs, 3 outputs
Weights: as built into the firmware, checkpoint generation 0
Memory: the model needs 10764 bytes of working memory (activations 9216, gradients 204, optimizer 0); the arena has 32768
Inference: 45 test samples; share of the test samples it gets right: 0.0000; largest difference to the outputs of the PC: 0.000002
Inference: 8711 microseconds per sample
Retraining: 20 epochs over 60 samples; mean loss 5.4325 in the first epoch, 0.0810 in the last
Inference after the retraining: share of the test samples it gets right: 1.0000 (before: 0.0000)
Checkpoint: generation 1 committed (5196 bytes)
Arena: 10764 of 32768 bytes used at most
Done: the device computes what the PC computed
```

and after a reset: `Weights: from a checkpoint, checkpoint generation 1`, all 45 test pictures
right at once, generation 2 committed. All four models ran that way, each flashed, run, reset
and run again:

| Model on the FRDM-MCXN947 | One inference | First start | After the reset |
| --- | ---: | --- | --- |
| vision | 8.71 ms | 0 % right, after the retraining 100 %; loss 5.4325 to 0.0810 | generation 1 loaded: 100 % at once |
| time series | 3.18 ms | 27 % right, then 100 %; loss 3.2372 to 0.0008 | generation 1 loaded: 100 % at once; after retraining again 97 % (section 7) |
| regression | 0.30 ms | mean error 0.1972, then 0.0148; loss 0.0161 to 0.0002 | generation 1 loaded: 0.0148 at once |
| clustering | 0.18 ms | 83 % right, then 100 %; loss 1.9175 to 0.0368 | generation 1 loaded: 100 % at once |

Every line of the board, in both runs of all four models, is the line the program prints on the
PC with `--restart`: the same shares, the same losses to the last digit shown. Only the times
and the two numbers of the arena differ (its size, and for the clustering model the padding in
what was used). The times are those of a millisecond clock, as a mean over the test samples.

Another board takes its preset in place of `frdm-mcxn947-release` (`nucleo-h563zi-release`,
`nucleo-f767zi-release`, ...) and its own way to flash, which
[`boards/README.md`](../../boards/README.md), "The lab at a glance", lists with the place of its
console. The firmware of the NUCLEO-H563ZI with this model has 274 KB of code and constants:
about 114 KB the runtime, 42 KB the network stack of the board, 68 KB the three files of the model
(most of that the test samples), the rest the board and the C library.

[`firmware.cmake`](firmware.cmake) only sets the cache: written out it is

| Setting | Value here | Meaning |
| --- | --- | --- |
| `EDGEIST_BOARD_APP` | `custom` | an application of your own instead of the default one |
| `EDGEIST_BOARD_APP_SOURCES` | `examples/own_model/device/firmware_app.cpp;examples/own_model/device/run_model.cpp` | its sources, from the repository root or absolute |
| `EDGEIST_BOARD_MODEL`, `EDGEIST_BOARD_TRAINABLE`, `EDGEIST_BOARD_SAMPLES` | the three files of the model's directory | linked into the firmware (`edgeist_model_start` ... in `boards/common/app/assets.S`) |
| `EDGEIST_BOARD_ARENA_BYTES` | `32768` | the arena; `edgeist_board_config.h` gives it and the size of the weights to the application |
| `EDGEIST_ENABLE_TRAINING` | `ON` | `OFF` builds a firmware without any training code |

A setting behind `-C` replaces the one of the script: `-DEDGEIST_BOARD_ARENA_BYTES=8192` for a
board with little RAM (what the model needs is among the first things the program prints). The
boards on Espressif's SDKs take the same settings through their wrapper, one by one:

```bash
M=$PWD/examples/own_model/timeseries
EDGEIST_ESP_BUILD_DIR=$PWD/build/own-model-lolin32 boards/wemos-lolin32/tools/idf.sh \
    -D EDGEIST_BOARD_APP=custom \
    -D "EDGEIST_BOARD_APP_SOURCES=examples/own_model/device/firmware_app.cpp;examples/own_model/device/run_model.cpp" \
    -D EDGEIST_BOARD_MODEL=$M/model.hex -D EDGEIST_BOARD_TRAINABLE=$M/model_trainable.hex \
    -D EDGEIST_BOARD_SAMPLES=$M/samples.bin -D EDGEIST_BOARD_ARENA_BYTES=32768 build
```

For an application that does something else than this example, write your own
`edgeist_app_run()`. It may use what every board offers: `printf` on the console,
`board_millis()`, `board_led()`, the checkpoint region (`board_storage_region()`, all in
`boards/common/include/edgeist_board.h`), the chip's flash driver and cycle counter
(`board_platform.hpp`), and on a board with sensors their samples
(`boards/common/include/edgeist_sensors.h`).

### Your own hardware, your own project

Edgeist is a CMake library without dependencies. In a firmware project of your own:

```cmake
set(EDGEIST_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(EDGEIST_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory(path/to/Edgeist edgeist)

add_executable(my_firmware main.cpp path/to/Edgeist/examples/own_model/device/run_model.cpp
                           path/to/Edgeist/examples/own_model/device/embed.S)     # project(... LANGUAGES CXX ASM)
target_link_libraries(my_firmware PRIVATE edgeist::runtime)
target_compile_definitions(my_firmware PRIVATE "OWN_MODEL_FILE=\"...\"" "OWN_WEIGHTS_FILE=\"...\"" "OWN_SAMPLES_FILE=\"...\"")
```

Configure with your toolchain file, or with the one of this repository for a Cortex-M
(`-DCMAKE_TOOLCHAIN_FILE=path/to/Edgeist/cmake/toolchains/arm-none-eabi-gcc.cmake`,
`-DEDGEIST_TARGET_CPU_FLAGS="-mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard"` for another
core than the Cortex-M33 it assumes), and with `-DEDGEIST_ENABLE_EXCEPTIONS=OFF
-DEDGEIST_ENABLE_RTTI=OFF`. Your project brings what a firmware needs anyway: start-up code,
a linker script, a `printf`. For checkpoints it brings a `FlashDriver` for a region of its
flash that holds two slots; without one, pass no flash (`own_model::Device {}`) and the weights
live in RAM until the next reset. A core without a floating-point unit works (the Keil MCBSTM32F200 and the
ESP32-C6 have none) and is slower.

To make such a board a board of this repository, with console, flash driver and network
behind the common interfaces: [`boards/README.md`](../../boards/README.md), "Adding a board".

## 9. Your own model, data and device

* **Another model:** change the class and the shape in a script, run it, run the program on the
  directory (section 7). The exporter says what it cannot write and names the layer.
* **Your own data:** replace the function that makes the samples (`pictures()`, `windows()`,
  `readings()`, `points()`) by one that loads yours as numpy arrays. What goes to the device as
  test and training samples is the `write_samples()` call at the end of each script.
* **Data from the device itself:** `samples.bin` is a format of this example, a stand-in for a
  source of data. In your application the input comes from a sensor or a camera and the target
  from whoever knows the right answer (a button, a reference sensor, a message). The loop of
  step 6 stays the same. The sensor application of the boards does that with live sensor windows
  and labels over the network ([`examples/sensors`](../sensors/README.md)), the camera
  application with frames ([`examples/camera`](../camera/README.md)).
* **Less memory:** train the last layer only, or everything behind a frozen prefix
  ([`doc/on_device_training.md`](../../doc/on_device_training.md), "Memory of partial
  training"); export to int8 or float16 ([`doc/quantisation.md`](../../doc/quantisation.md)).
* **A larger, known network:** MobileNetV1, V2 and V3-Small, stacked LSTM and GRU, trained on
  the PC and on a board step by step with the two compared:
  [`examples/train_compare`](../train_compare/README.md).
* **More than one board, or all of this from a browser:** one model over several devices
  ([`doc/distributed_protocol.md`](../../doc/distributed_protocol.md)), and the dashboards, which
  do the steps of this page for you ([`doc/dashboards.md`](../../doc/dashboards.md)).

## 10. The files of this directory

| File | Content |
| --- | --- |
| `vision.py`, `timeseries.py`, `regression.py`, `clustering.py` | steps 1 to 3 for one model each: data, model, training on the PC, saving, export, and the samples for the device; `--out <directory>` (default `build/own_model/<name>`), `--seed` |
| `common.py` | what the four share: `export()` (the calls of step 3), `write_samples()`, a training loop |
| `device/run_model.cpp`, `run_model.hpp` | step 6: every call of the runtime, the same on a PC and in a firmware |
| `device/embed.S` | step 5: the files of a model as read-only data of a program |
| `device/main_host.cpp` | the program on the PC: the linked-in model, or the files of a directory; `--expect-improvement`, `--restart` (section 7) |
| `device/firmware_app.cpp`, `firmware.cmake` | the same as the application of a board firmware, and the settings of that build |
| `CMakeLists.txt` | the host build: one program and one test per model |
| `vision/`, `timeseries/`, `regression/`, `clustering/` | `model.hex`, `model_trainable.hex` and `samples.bin` of each model, as the scripts wrote them on 2026-11-26 with PyTorch 2.15, so that the programs and the firmware build without Python. A training in PyTorch does not give the same bits on every machine and version: your run of a script writes slightly different weights, which behave the same |
| `tests/test_own_model.py` | runs the four scripts and the program on what they wrote; the command line of the exporter against a script |

## When something does not work

| What you see | Why, and what to do |
| --- | --- |
| The exporter: `... cannot be loaded: Can't get attribute 'SmallCnn' on <module ...>` | The saved file names a class that this program cannot import (step 2). Export from the script that defines the class, or put its module on `PYTHONPATH`. |
| The exporter: `module 0 (GRU gru): recurrent layers return a tuple; the hook front end handles plain chains of layer modules only, use the torch.fx front end (--frontend fx)`, or `... the model changes tensors outside of its modules; the hook front end ...` | `forward()` does more than call its layers one after the other: read the model with `trace_fx` (`--frontend fx`). |
| The exporter: `front end against PyTorch: max \|difference\| = 2.581e-01 ... -- the pass changed the model output` | The same, where the hooks could not notice it (a sum or an activation written as a function in `forward()`): the graph is not the model. Use `trace_fx`. This check is why `verify_against_torch` belongs to every export. |
| The exporter: `module class 'Conv1d' is not supported by the exporter`, or `function or method 'torch.cat' is not supported by the exporter` | The model uses something Edgeist has no layer for ([`doc/exporter.md`](../../doc/exporter.md), section 2): replace it in the model. |
| `initialising the runtime failed: LossKind::CrossEntropy expects probabilities: the model must end in a Softmax layer (use SoftmaxCrossEntropy for logits)`, or the other way round | The loss and the last layer do not belong together (table of step 1). |
| `planning the memory failed: TrainingConfig::bptt_window is 0, so recurrent layers are frozen ...` | A model with `LSTM` or `GRU` is to be trained: set `bptt_window` to the number of steps the backward pass shall cover (the length of the sequence for all of them). |
| `... failed: scratch arena exhausted` | The arena is smaller than the model needs: `MemoryPlanner::estimate` (or `edgeist-desktop`, step 4) says how much. A model with `MaxPool2d` that only infers takes 4 bytes per output element of its largest pooling layer more than the report says ([`doc/graph_execution.md`](../../doc/graph_execution.md), section 5: 1,152 bytes for the vision model); `arena.peak()` is what was really used. |
| `training on a sample failed: loss produced a non-finite value` | The training diverged: a smaller learning rate, or `gradient_clip_norm`. |
| `initialising the runtime failed: training was disabled at compile time` | The library was built with `-DEDGEIST_ENABLE_TRAINING=OFF`: use `RuntimeMode::InferenceOnly` there. |
| `reading the samples failed: they do not belong to this model` | `samples.bin` was written for a model with other inputs or outputs: run the script again. |
| The device's outputs differ from the PC's by more than a few units in the last place | The input is not in the order of step 1 (a picture is channel by channel, row by row; a sequence step by step), or the model files and the samples are not from the same run. |
| CMake: `.../model.hex does not exist` | The directory given to the build has no exported model: run the script with `--out <directory>`. |

## What was checked

On a PC (2026-11-26): the four scripts with PyTorch 2.15 and numpy 2.5 (`requirements.txt` names
PyTorch 2.8, which the CI installs; the scripts were not run with it here); the four programs in
the five host presets (debug, release, without training code, AddressSanitizer and
UndefinedBehaviorSanitizer), no warning; their tests and `tests/test_own_model.py`; the exporter's
command line against a script; the calls of step 6 as shown, as a program of their own.

On a board (2026-11-26): the firmware with this application on a FRDM-MCXN947, with each of the
four models: flashed, run, reset, run again (section 8). The first run on the board is also
what found a mistake of the program: after a reset it compared the retrained weights of the
checkpoint with what the PC had computed with the weights of the firmware, and said that the
device was wrong. The program does not compare then, `--restart` shows that case on the PC, and
the tests run it.

Built (2026-11-26, no compiler warning): the firmware with this application for eleven of the
thirteen boards, every chip family among them:

| Board | Model | Built with |
| --- | --- | --- |
| NUCLEO-H563ZI, PSOC Edge E84 AI Kit | vision | Arm GNU toolchain 14.2 |
| NUCLEO-F767ZI, MCBSTM32F200 (no floating-point unit) | time series | Arm GNU toolchain 14.2 |
| NUCLEO-N657X0-Q | regression | Arm GNU toolchain 14.2 |
| FRDM-MCXN947 | all four, and run on the board | Arm GNU toolchain 14.2 |
| Wemos LOLIN32 (ESP32), Microbots CodeCell C6 (ESP32-C6, no floating-point unit) | time series | ESP-IDF v6.1 |
| Heltec WiFi Kit 8 (ESP8266) | clustering, with an arena of 4 KiB | ESP8266 RTOS SDK v3.4 |
| Sipeed M0S Dock (BL616) | regression | Bouffalo's RISC-V GCC |
| Raspberry Pi Zero W (Linux) | vision; and the four programs of this directory as tests of the cross build | clang, cross |

Not built: the SparkFun Thing Plus ESP32 and the D1 Mini ESP32, which share chip and build files
with the LOLIN32. Also built: the library and `run_model.cpp` as a part of a separate CMake
project, for the PC (run) and, without a board, for a Cortex-M33, a Cortex-M4 and a Cortex-M0+
without a floating-point unit (as libraries).

**Not checked: the application on the other boards.** It was flashed on one. On the others
the calls are those of the firmware applications that have run there, and the PC gives the bits a
board gives, but this program itself has not run on them. Not checked either: a loss of power
(not a reset) between two runs, and data from a real sensor.
