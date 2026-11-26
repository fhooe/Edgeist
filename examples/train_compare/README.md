# Train on the PC and on the device, then compare

This example is a complete workflow for one question: *does a model that is trained on the
microcontroller learn the same as the same model trained on the PC?*

1. Create a **MobileNet** (V1, V2 or V3-Small), an **LSTM** or a **GRU** (also stacked) in Python.
2. **Export** it to Edgeist's model format, together with a data set and a training recipe:
   in fp32, or a MobileNet in **int8** for 8-bit pixels.
3. **Train on the PC** (PyTorch, or a numpy reference that needs no PyTorch; for int8 a
   numpy simulation of the device's quantised arithmetic).
4. **Train on the device** with the Edgeist runtime: on one board, distributed over several
   boards (section 14), or with the same device program built for the host, also as an
   in-process cluster.
5. **Compare**: loss per step, accuracy before and after, model outputs and trained
   parameters, with a verdict against documented tolerances.

```
                    export_case.py
                          │
        ┌─────────────────┴──────────────────┐   case directory
        │ model.hex  model_trainable.hex     │   (model, initial weights,
        │ weights.npz  dataset.bin           │    data set, recipe)
        │ recipe.json  recipe.bin  manifest  │
        └───────┬─────────────────────┬──────┘
   train_pc.py  │                     │  edgeist-train-compare (host)
 (numpy, torch, │                     │  or the firmware on the board
  int8)         ▼                     ▼
          pc_<backend>.npz       device.log
                └────── compare.py ───┘
                            ▼
                 table of differences, verdict
```

Everything is in this directory:

| Path | Content |
| --- | --- |
| `export_case.py`, `train_pc.py`, `compare.py`, `capture_log.py` | the four command line scripts |
| `cluster_test.py`, `lab_5boards.json`, `lab_mixed.json` | one scenario end to end on the boards of a lab, distributed (section 14): the five Ethernet boards, or every board of the lab, Ethernet and WLAN (section 14.5) |
| `train_compare/` | the Python package behind them (`arch`, `torch_models`, `dataset`, `recipe`, `numpy_backend`, `int8_backend`, `torch_backend`, `case`, `result`, `device_log`, `comparison`) |
| `device/` | the device program as a C++ library: `run_case()` in `device/src/runner.cpp` |
| `host/main.cpp` | `edgeist-train-compare`: the device program on the host |
| `../../boards/common/app/app_train_compare.cpp` | the device program in the board firmware (every board), as a single device or as a node of a cluster |
| `tests/` | unit tests and the CTest driver of the whole flow |

## 1. What has been executed, and what has not

The workflow was developed in a sandbox without PyTorch, without `arm-none-eabi-gcc` and
without a board; the firmware rows were run later on the five boards of the lab, and the
PyTorch rows on 2026-11-24 with PyTorch 2.15. This table says for every step what that means.

| Step | Command | Executed in the development environment |
| --- | --- | --- |
| Export, numpy backend | `export_case.py --backend numpy` | **yes**, all three architectures in fp32, MobileNetV1 and V2 in int8 |
| Export, PyTorch backend | `export_case.py --backend torch`, `--init torch` | **yes, since 2026-11-24** (PyTorch 2.15, `tests/test_torch.py`, `TorchTest`): the `torch.nn` modules have the parameters of the plan, their export through `torch.fx` equals the numpy export, and weights come from PyTorch's initialisation. Without PyTorch these tests skip themselves, and the exporter graph that the modules are meant to give is tested from hand-written `torch.fx` traces (`TraceEquivalenceTest`) |
| PC training, numpy backend | `train_pc.py --backend numpy` | **yes**, all three architectures; gradients checked against finite differences |
| PC training, int8 backend | `train_pc.py --backend int8` | **yes**: the numpy simulation of the device's int8 training, checked against the exporter's simulation of the forward pass and against an implementation in plain loops |
| PC training, PyTorch backend | `train_pc.py --backend torch` | **yes, since 2026-11-24** (PyTorch 2.15): `tests/test_torch.py` compares it with the numpy backend, with and without gradient clipping. Other PyTorch versions were not run. It trains in fp32 only (section 7) |
| Device program on the host, fp32 | `edgeist-train-compare` | **yes**, MobileNetV1 and V2 (head training, feature extractor read in place from the model image), LSTM and GRU (back-propagation through the whole sequence and through a window of it, head training, gradient clipping), in all five host presets (with AddressSanitizer and UndefinedBehaviorSanitizer; without training support it evaluates only) |
| Device program on the host, int8 | `edgeist-train-compare` | **yes**, MobileNetV1 and V2 with `inference_u8` and `train_sample_u8` on the 8-bit samples, with SGD, momentum and Adam, all three losses and gradient clipping, in the same five presets |
| Comparison | `compare.py` | **yes**, fp32: numpy backend against the host device program, every architecture with SGD, momentum and Adam, the MobileNets with all three losses. int8: the simulation against the host device program, identical int8 weights in every case that was run |
| Firmware build | `cmake --preset <board>-release -DEDGEIST_BOARD_APP=train_compare ...` | **yes**, with `arm-none-eabi-gcc` 14.2 for all five boards, as a single device and as the nodes of a cluster (section 14) |
| Firmware on the board, capture of the serial port | `capture_log.py`, `cluster_test.py` | **yes**: single boards (GRU on F767, N657, MCXN947, MCBSTM32F200) and on 2026-11-19 MobileNetV1, V2 and V3-Small, the stacked LSTM and GRU and the largest MobileNetV3-Small distributed over the five boards, every one PASS against the PC (section 14) |
| Device program on the host, distributed | `edgeist-train-compare --nodes 5` | **yes**, every scenario of section 14 on an in-process cluster (`LoopbackHub`), PASS against the PC |

## 2. Prerequisites

- A host compiler, CMake 3.25 or newer and Ninja, as for the rest of the repository.
- Python 3.12 or newer with numpy. The scripts find the exporter (`nmcm/`) of this checkout
  by themselves; nothing has to be installed.
- Optional: PyTorch 2.x for the `torch` backends.
- For the board: the toolchain, OpenOCD and the serial settings of
  [`doc/stm32h563zi.md`](../../doc/stm32h563zi.md).

All commands below are run from the repository root.

## 3. Quick start: MobileNet

Build the device program for the host (it is also the memory planner of the export):

```bash
cmake --preset host-release
cmake --build --preset host-release --target edgeist-train-compare
```

**Export a case.** A MobileNetV1 for 32x32 RGB images, a data set of 128 training and 64
evaluation images in 10 classes, and a recipe that trains the classifier. The feature
extractor is not trained: its parameters go into the model image, which stays in flash,
and the trainable image, which the device copies to SRAM, is the classifier alone:

```bash
python3 examples/train_compare/export_case.py --arch mobilenet --out build/train_compare/mobilenet \
    --planner build/host-release/examples/train_compare/edgeist-train-compare
```

```text
Case: MobileNetV1 width 0.25, input 3x32x32, Linear(64 -> 10) (10778 parameters), backend numpy
Model: 14 layers, model.hex 40336 bytes (with the parameters that are not trained), model_trainable.hex 2600 bytes
  model graph built from the architecture plan (numpy)
  verified: fold BatchNorm: max |difference| = 9.524e-08 on 8 sample(s), tolerance 6.049e-06
  verified: fuse activations: max |difference| = 0.000e+00 on 8 sample(s), tolerance 5.049e-13
  verified: written images decoded: max |difference| = 0.000e+00 on 8 sample(s), tolerance 5.049e-13
Data set: 128 train and 64 evaluation samples of 3x32x32 (u8), 10 classes, dataset.bin 590064 bytes
Recipe: mode last_layer, softmax_cross_entropy, sgd with learning rate 0.5, 64 steps of 8 samples (sequential)
Trained parameters: classifier.weight, classifier.bias
Memory plan: runtime buffers 36136 bytes, arena needed 48776 bytes, SRAM copy of the trained parameters 2600 bytes
Flash: model, weights, data set and recipe together 635112 bytes (firmware region of the NUCLEO-H563ZI: 1900544 bytes, shared with the code)
Written to build/train_compare/mobilenet
```

**Train on the PC:**

```bash
python3 examples/train_compare/train_pc.py --case build/train_compare/mobilenet
```

```text
PC training (numpy): MobileNetV1 width 0.25, input 3x32x32, Linear(64 -> 10)
Accuracy before training: 8 of 64, loss 2.341513
Training: 64 steps, loss 2.297595 -> 0.676407
Accuracy after training: 49 of 64, loss 0.884915
Gradient norm: largest 1.920 (step 12), not clipped
Result written to build/train_compare/mobilenet/pc_numpy.npz
```

**Train on the device.** Here the device is the host program, which runs the code the
microcontroller runs, in an arena of exactly the size the case asks for:

```bash
build/host-release/examples/train_compare/edgeist-train-compare --case build/train_compare/mobilenet \
    --log build/train_compare/mobilenet/device.log
```

```text
Memory plan: 36136 bytes of runtime buffers + 12384 bytes of sample buffers; arena 48776 bytes, peak use 48520 bytes
Flash: model 40336 + trainable image 2600 + data set 590064 + recipe 2112 = 635112 bytes; SRAM copy of the trained parameters 2600 bytes
Accuracy before training: 8 of 64
Training: 64 steps, loss 2.29759 -> 0.676407
Accuracy after training: 49 of 64
Log written to build/train_compare/mobilenet/device.log
```

**Compare:**

```bash
python3 examples/train_compare/compare.py --case build/train_compare/mobilenet
```

```text
PC result: build/train_compare/mobilenet/pc_numpy.npz
Device log: build/train_compare/mobilenet/device.log
Case: MobileNetV1 width 0.25, input 3x32x32, Linear(64 -> 10)
PC: numpy backend. Device: training enabled, log of 291 lines, checksums correct.
Model, initial weights, data set and recipe are the same on both sides.

Loss per step (16 of 64 steps shown)
    step              PC          device    difference
       0       2.2975945       2.2975945      0.00e+00
       1       2.7180009       2.7180004     -4.77e-07
       2       2.1693244       2.1693244      0.00e+00
       3       1.9890692       1.9890692      0.00e+00
       4       2.0983882       2.0983880     -2.38e-07
     ...
      11       1.8285623       1.8285623      0.00e+00
     ...
      18       1.4493240       1.4493238     -2.38e-07
     ...
      25       1.3589934       1.3589932     -2.38e-07
     ...
      32       1.3931195       1.3931193     -1.19e-07
     ...
      39       1.1064374       1.1064374      0.00e+00
     ...
      46       0.8385141       0.8385142      1.19e-07
     ...
      53       0.7769787       0.7769789      1.79e-07
     ...
      60       0.3659683       0.3659683      2.98e-08
      61       1.0497565       1.0497568      2.38e-07
      62       0.6952209       0.6952211      1.19e-07
      63       0.6764065       0.6764066      5.96e-08

Evaluation split (64 samples)
                                              PC        device
  correct before training                      8             8
  accuracy before training                12.50%        12.50%
  loss before training                 2.3415134     2.3415134
  different predictions before                 0
  correct after training                      49            49
  accuracy after training                 76.56%        76.56%
  loss after training                  0.8849154     0.8849154
  different predictions after                  0

Largest differences
                                      absolute    relative   of update   tolerance        where
  loss per step                       4.77e-07    1.75e-07                2.82e-04  ok    step 1
  evaluation loss before training     4.28e-08    1.83e-08                2.44e-04  ok
  outputs before training             1.30e-06    1.94e-06                7.67e-05  ok    sample 63, output 8
  evaluation loss after training      1.45e-08    1.64e-08                9.85e-05  ok
  outputs after training              7.15e-06    1.20e-06                6.08e-04  ok    sample 28, output 3
  classifier.weight                   1.13e-06    6.73e-07    6.91e-07    1.78e-04  ok    index 8,14
  classifier.bias                     3.20e-07    1.06e-06    1.01e-06    4.03e-05  ok    index 2
  relative: divided by the largest absolute PC value of the row (loss per step: by the PC loss of that step)
  of update: divided by the largest change training made to that tensor on the PC

Verdict: PASS, every difference is within its tolerance
```

The exit status of `compare.py` is 0 for PASS, 1 for FAIL and 2 when the two inputs cannot
be compared. `--all-steps` prints every step. Section 10 explains the table.

The outputs in this document are from Python 3.13 with numpy 2.5, GCC 13 and glibc 2.39 on
x86-64. With other versions the last digits of losses and differences can be different,
because numpy does not round the same way in every version (the runtime's `exp`, `log` and
`tanh` are its own and the same everywhere since 2026-11-23); the verdicts should not be.

## 4. The architectures

`export_case.py --arch` chooses one of three small models. Their layers are described once,
in `train_compare/arch.py`; the numpy graph and the `torch.nn` modules are both built from
that description and have the same parameter names.

| `--arch` | Model | Options (default) | Trained on the device |
| --- | --- | --- | --- |
| `mobilenet` | MobileNetV1: 3x3 stem with stride 2, five depthwise-separable blocks (depthwise 3x3 + pointwise 1x1), global average pooling, `Linear`; every convolution with BatchNorm2d and ReLU6 | `--variant v1`, `--width 0.25`, `--input-size 32`, `--classes 10`, `--data-type fp32` (or `int8`, section 6) | the classifier (`mode last_layer`) |
| `mobilenet --variant v2` | MobileNetV2: stem, five inverted residual blocks (1x1 expansion, 3x3 depthwise, linear 1x1 projection; three of them with a skip connection, an `Add` layer), 1x1 convolution, pooling, `Linear` | as above | the classifier |
| `mobilenet --variant v3` | MobileNetV3-Small (torchvision's `mobilenet_v3_small`, without the Dropout of its classifier): 3x3 stem with HardSwish, the eleven bneck blocks (1x1 expansion, 3x3 or 5x5 depthwise, squeeze-and-excitation in nine of them, linear 1x1 projection, six skip connections), 1x1 convolution with HardSwish, pooling, `Linear` + HardSwish (`pre_classifier`), `Linear`. A squeeze-and-excitation is pooling, 1x1 convolution + ReLU, 1x1 convolution + HardSigmoid and a `Mul` layer with one value per channel. At `--width 1.0` the channels and parameters are those of torchvision | as above, `--input-size` at least 32; the default recipe has the learning rate 0.05 (with 0.5 the training overshoots and amplifies rounding) | the classifier |
| `lstm`, `gru` | `--num-layers` stacked recurrent layers over a sequence (one by default; all but the last return the sequence), `--dense-layers` hidden `Linear` + ReLU layers (none by default), `Linear` on the hidden state of the last step | `--hidden-size 16`, `--seq-len 16`, `--features 4`, `--classes 4` | all layers, with back-propagation through the whole sequence (`mode full`, `bptt_window` = sequence length; a stack needs that) and the gradient norm clipped at 0.5; section 5 |

`--seed` selects the initial weights, `--weights file.npz` starts from a state dictionary
of your own (the parameter names are those of `module.state_dict()`, without
`num_batches_tracked`).

**Why only the classifier of a MobileNet is trained.** The export folds every BatchNorm
into its convolution and fuses ReLU6 into it (`--fold_batchnorm --fuse_activations` of the
exporter). The exported convolution weights are products of the convolution and BatchNorm
parameters of the PyTorch model; training them on the device has no counterpart on the PC,
so there would be nothing to compare. `export_case.py` refuses `--mode full` for
`mobilenet` and says why.

**Parameters that are not trained stay in flash.** The export marks them as frozen and
stores them in the model image (`--frozen_placement model` of the exporter); the runtime
reads them where they are. That holds for the convolutions of a MobileNet and for the
recurrent layer when a recipe trains the classifier alone (section 5.4). The trainable
image holds the trained parameters only, and with `mode last_layer` the runtime keeps
memory for the backward pass of the classifier only (section 8 has the numbers).

**The MobileNet is not pre-trained.** Its convolutions start from seeded random weights.
The export sets the BatchNorm running statistics to the statistics of the first 64
training samples (`arch.calibrate_batchnorm`: what the layers would hold after seeing
these samples in PyTorch's training mode), which keeps the activations of the random
network in a useful range. The frozen network is then a random feature extractor, and the
classifier on top of it learns the data set from 12.5 % to about 77 % accuracy in 64
steps. For a real application, train the network on the PC first and pass its weights with
`--weights`.

The PyTorch definitions, from `train_compare/torch_models.py`:

```python
class ConvBNReLU6(nn.Sequential):
    """Conv2d without bias (index 0), BatchNorm2d (1) and, unless ``activation`` is false, ReLU6 (2)."""

    def __init__(self, unit: ConvUnit) -> None:
        layers = [
            nn.Conv2d(unit.in_channels, unit.out_channels, unit.kernel, stride=unit.stride,
                      padding=unit.kernel // 2, groups=unit.groups, bias=False),
            nn.BatchNorm2d(unit.out_channels),
        ]
        if unit.activation:
            layers.append(nn.ReLU6())
        super().__init__(*layers)


class InvertedResidual(nn.Module):
    def __init__(self, block: Block) -> None:
        super().__init__()
        self.conv = nn.Sequential(*[ConvBNReLU6(unit) for unit in block.units])
        self.residual = block.residual

    def forward(self, x):
        return x + self.conv(x) if self.residual else self.conv(x)


class MobileNet(nn.Module):
    def __init__(self, config: ArchConfig) -> None:
        super().__init__()
        blocks = [ConvBNReLU6(block.units[0]) if block.is_plain else InvertedResidual(block)
                  for block in mobilenet_plan(config)]
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(feature_channels(config), config.classes)

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


class RecurrentClassifier(nn.Module):
    def __init__(self, config: ArchConfig) -> None:
        super().__init__()
        layer = nn.LSTM if config.arch == "lstm" else nn.GRU
        self.rnn = layer(config.features, config.hidden_size, batch_first=True)
        self.classifier = nn.Linear(config.hidden_size, config.classes)

    def forward(self, x):
        out = self.rnn(x)[0]
        return self.classifier(out[:, -1, :])
```

`mobilenet_plan(config)` is the list of blocks with their channel counts; for the default
MobileNetV1 the channels are 8, 16, 32, 32, 64, 64. The models end in logits, without a
`Softmax` layer; the loss applies it.

**The data sets** are generated with numpy from `--data-seed`; nothing is downloaded.
Images: every class has a colour and a stripe pattern with its own orientation and
frequency; samples differ in phase, brightness and pixel noise. Sequences: every class has
a frequency and an amplitude per feature; samples differ in phase and noise.
`--train-samples` and `--eval-samples` set the sizes (defaults: 128 and 64 images, 256 and
128 sequences).

## 5. LSTM and GRU

The commands are the same as for the MobileNet. The model is one recurrent layer over a
sequence of 16 steps with 4 features, and a `Linear` layer on the hidden state of the last
step. The default recipe trains both layers with back-propagation through the whole
sequence.

### 5.1 LSTM

```bash
python3 examples/train_compare/export_case.py --arch lstm --out build/train_compare/lstm \
    --planner build/host-release/examples/train_compare/edgeist-train-compare
python3 examples/train_compare/train_pc.py --case build/train_compare/lstm
build/host-release/examples/train_compare/edgeist-train-compare --case build/train_compare/lstm \
    --log build/train_compare/lstm/device.log
python3 examples/train_compare/compare.py --case build/train_compare/lstm
```

The export:

```text
Case: LSTM(4 -> 16) over 16 steps, Linear(16 -> 4) on the last step (1476 parameters), backend numpy
Model: 2 layers, model.hex 200 bytes, model_trainable.hex 5904 bytes
  model graph built from the architecture plan (numpy)
  verified: written images decoded: max |difference| = 0.000e+00 on 8 sample(s), tolerance 2.990e-13
Data set: 256 train and 128 evaluation samples of 16x1x4 (float32), 4 classes, dataset.bin 98736 bytes
Recipe: mode full, softmax_cross_entropy, sgd with learning rate 0.3, 150 steps of 8 samples (sequential), BPTT window 16, gradient clip norm 0.5
Trained parameters: rnn.weight_ih_l0, rnn.weight_hh_l0, rnn.bias_ih_l0, rnn.bias_hh_l0, classifier.weight, classifier.bias
Memory plan: runtime buffers 13904 bytes, arena needed 14448 bytes, SRAM copy of the trained parameters 5904 bytes
Flash: model, weights, data set and recipe together 109704 bytes (firmware region of the NUCLEO-H563ZI: 1900544 bytes, shared with the code)
Written to build/train_compare/lstm
```

The PC training:

```text
PC training (numpy): LSTM(4 -> 16) over 16 steps, Linear(16 -> 4) on the last step
Accuracy before training: 32 of 128, loss 1.395398
Training: 150 steps, loss 1.459272 -> 0.084917
Accuracy after training: 128 of 128, loss 0.072216
Gradient norm: largest 20.544 (step 139), clipped to 0.5 in 79 of 150 steps
Result written to build/train_compare/lstm/pc_numpy.npz
```

The device program:

```text
Memory plan: 13904 bytes of runtime buffers + 288 bytes of sample buffers; arena 14448 bytes, peak use 14192 bytes
Flash: model 200 + trainable image 5904 + data set 98736 + recipe 4864 = 109704 bytes; SRAM copy of the trained parameters 5904 bytes
Accuracy before training: 32 of 128
Training: 150 steps, loss 1.45927 -> 0.0849173
Accuracy after training: 128 of 128
Log written to build/train_compare/lstm/device.log
```

The comparison:

```text
PC result: build/train_compare/lstm/pc_numpy.npz
Device log: build/train_compare/lstm/device.log
Case: LSTM(4 -> 16) over 16 steps, Linear(16 -> 4) on the last step
PC: numpy backend. Device: training enabled, log of 611 lines, checksums correct.
Model, initial weights, data set and recipe are the same on both sides.

Loss per step (17 of 150 steps shown)
    step              PC          device    difference
       0       1.4592717       1.4592718      1.19e-07
       1       1.4057928       1.4057930      1.19e-07
       2       1.3588029       1.3588029      0.00e+00
       3       1.3455226       1.3455228      1.19e-07
       4       1.3708248       1.3708247     -1.19e-07
     ...
      21       1.4916389       1.4916389      0.00e+00
     ...
      38       1.2449445       1.2449445      0.00e+00
     ...
      55       0.9829735       0.9829736      1.19e-07
     ...
      72       0.7190074       0.7190074      5.96e-08
     ...
      89       0.5174192       0.5174192      0.00e+00
     ...
     106       0.5003012       0.5003019      6.56e-07
     ...
     123       0.2463163       0.2463166      2.68e-07
     ...
     140       0.0873568       0.0873569      6.71e-08
     ...
     146       0.0777051       0.0777052      7.45e-08
     147       0.3963772       0.3963772      2.98e-08
     148       0.0662091       0.0662091      5.96e-08
     149       0.0849172       0.0849173      5.96e-08

Evaluation split (128 samples)
                                              PC        device
  correct before training                     32            32
  accuracy before training                25.00%        25.00%
  loss before training                 1.3953983     1.3953983
  different predictions before                 0
  correct after training                     128           128
  accuracy after training                100.00%       100.00%
  loss after training                  0.0722162     0.0722163
  different predictions after                  0

Largest differences
                                      absolute    relative   of update   tolerance        where
  loss per step                       1.59e-06    7.91e-06                3.02e-05  ok    step 134
  evaluation loss before training     7.08e-08    5.07e-08                1.50e-04  ok
  outputs before training             8.94e-08    2.70e-07                4.31e-05  ok    sample 26, output 0
  evaluation loss after training      6.99e-08    9.68e-07                1.72e-05  ok
  outputs after training              5.04e-06    1.20e-06                4.30e-04  ok    sample 76, output 0
  rnn.weight_ih_l0                    3.28e-07    3.67e-07    4.88e-07    9.93e-05  ok    index 38,1
  rnn.weight_hh_l0                    2.38e-07    4.04e-07    6.06e-07    6.90e-05  ok    index 33,6
  rnn.bias_ih_l0                      2.38e-07    4.12e-07    4.63e-07    6.79e-05  ok    index 54
  rnn.bias_hh_l0                      2.68e-07    3.74e-07    5.20e-07    8.17e-05  ok    index 63
  classifier.weight                   5.96e-07    4.03e-07    4.84e-07    1.58e-04  ok    index 2,1
  classifier.bias                     1.49e-07    5.39e-07    3.44e-07    3.77e-05  ok    index 0
  relative: divided by the largest absolute PC value of the row (loss per step: by the PC loss of that step)
  of update: divided by the largest change training made to that tensor on the PC

Verdict: PASS, every difference is within its tolerance
```

### 5.2 GRU

```bash
python3 examples/train_compare/export_case.py --arch gru --out build/train_compare/gru \
    --planner build/host-release/examples/train_compare/edgeist-train-compare
python3 examples/train_compare/train_pc.py --case build/train_compare/gru
build/host-release/examples/train_compare/edgeist-train-compare --case build/train_compare/gru \
    --log build/train_compare/gru/device.log
python3 examples/train_compare/compare.py --case build/train_compare/gru
```

PC training, device program and the end of the comparison:

```text
PC training (numpy): GRU(4 -> 16) over 16 steps, Linear(16 -> 4) on the last step
Accuracy before training: 32 of 128, loss 1.385235
Training: 150 steps, loss 1.414395 -> 0.014619
Accuracy after training: 127 of 128, loss 0.031031
Gradient norm: largest 3.449 (step 108), clipped to 0.5 in 63 of 150 steps
Result written to build/train_compare/gru/pc_numpy.npz
```

```text
Memory plan: 11344 bytes of runtime buffers + 288 bytes of sample buffers; arena 11888 bytes, peak use 11632 bytes
Flash: model 200 + trainable image 4496 + data set 98736 + recipe 4864 = 108296 bytes; SRAM copy of the trained parameters 4496 bytes
Accuracy before training: 32 of 128
Training: 150 steps, loss 1.4144 -> 0.0146194
Accuracy after training: 127 of 128
Log written to build/train_compare/gru/device.log
```

```text
Evaluation split (128 samples)
                                              PC        device
  correct before training                     32            32
  accuracy before training                25.00%        25.00%
  loss before training                 1.3852351     1.3852352
  different predictions before                 0
  correct after training                     127           127
  accuracy after training                 99.22%        99.22%
  loss after training                  0.0310307     0.0310306
  different predictions after                  0

Largest differences
                                      absolute    relative   of update   tolerance        where
  loss per step                       1.79e-07    1.38e-06                2.29e-05  ok    step 108
  evaluation loss before training     1.37e-07    9.88e-08                1.49e-04  ok
  outputs before training             5.96e-08    2.40e-07                3.48e-05  ok    sample 16, output 3
  evaluation loss after training      9.87e-08    3.18e-06                1.31e-05  ok
  outputs after training              8.34e-06    1.41e-06                6.02e-04  ok    sample 113, output 1
  rnn.weight_ih_l0                    2.09e-07    2.42e-07    3.26e-07    9.60e-05  ok    index 47,2
  rnn.weight_hh_l0                    2.98e-07    4.14e-07    4.94e-07    8.20e-05  ok    index 42,10
  rnn.bias_ih_l0                      2.01e-07    5.56e-07    6.18e-07    4.62e-05  ok    index 33
  rnn.bias_hh_l0                      1.49e-07    3.56e-07    4.58e-07    5.18e-05  ok    index 40
  classifier.weight                   1.79e-07    1.39e-07    1.62e-07    1.39e-04  ok    index 2,5
  classifier.bias                     1.04e-07    4.38e-07    4.11e-07    3.38e-05  ok    index 2
  relative: divided by the largest absolute PC value of the row (loss per step: by the PC loss of that step)
  of update: divided by the largest change training made to that tensor on the PC

Verdict: PASS, every difference is within its tolerance
```

### 5.3 What the recipe means for a recurrent model

- **State.** Every sample is one complete sequence. The device runs with
  `RecurrentStateMode::ResetPerCall`, so every `inference()` and `train_sample()` call starts
  from a zero state; the PC starts every sequence from `h = c = 0`. This is the only mode of
  this workflow (`recurrent_state_mode: reset_per_call`).
- **`bptt_window`** is `TrainingConfig::bptt_window`, the number of time steps the
  gradient is carried back through
  ([`doc/recurrent_layers.md`](../../doc/recurrent_layers.md)). With K at least the sequence
  length (the default) this is exact back-propagation through time. With 1 <= K < 16 the
  gradient passes the last K steps only and the steps before them contribute nothing; in
  PyTorch that is a forward pass whose first 16 - K steps run under `torch.no_grad()`
  (`RecurrentClassifier.forward_truncated`). With 0 the recurrent layer is frozen; that goes
  with `--mode last_layer`, which trains the `Linear` layer alone.
- **`gradient_clip_norm`** is `TrainingConfig::gradient_clip_norm`: the mean gradient of a
  step, over all trained parameters together, is multiplied by
  `min(1, clip / (norm + 1e-6))`, which is PyTorch's `clip_grad_norm_`. The recurrent default
  is 0.5. The PC training prints how often that acted (`clipped to 0.5 in 79 of 150 steps`
  above). **Why the default clips:** without it the LSTM of this case takes a few very
  large steps, and such a training amplifies float rounding until the two sides can no
  longer be compared tightly. Section 10.3 shows that with numbers.
- **Memory.** A recurrent layer with hidden size H keeps `S * H` float32 values of state
  (S = 2 for an LSTM, 1 for a GRU) and, when it is trained, `min(K, T) * (S + 4) * H`
  values per layer as the cache of back-propagation through time. For the default LSTM
  that is 128 and 6144 bytes; the device program prints both in the `memory_recurrent`
  line of its log.

### 5.4 Head training, and a shorter window

The four commands as a shell function, to run further cases without repeating them:

```bash
TC=build/host-release/examples/train_compare/edgeist-train-compare
run_case() {  # run_case <name> <arch> [options of export_case.py]
    case=build/train_compare/$1; arch=$2; shift 2
    python3 examples/train_compare/export_case.py --arch $arch --out $case --planner $TC "$@" &&
    python3 examples/train_compare/train_pc.py --case $case &&
    $TC --case $case --log $case/device.log &&
    python3 examples/train_compare/compare.py --case $case
}
run_case lstm_head lstm --mode last_layer --bptt-window 0
run_case gru_head gru --mode last_layer --bptt-window 0
run_case lstm_window8 lstm --bptt-window 8 --gradient-clip-norm 0.25
run_case gru_window8 gru --bptt-window 8 --gradient-clip-norm 0.25
```

All four end with `Verdict: PASS`. What they print, together with the two default cases
(release build of the device program; the accuracy is the same on both sides in every
case):

| Case | Trained | Correct of 128, before and after | Trainable image (SRAM copy) | Runtime buffers | BPTT cache in them | Largest difference: loss per step | outputs after training | trained parameters |
| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |
| `lstm` | both layers, window 16, clip 0.5 | 32, 128 | 5904 | 13904 | 6144 | 1.6e-06 | 5.0e-06 | 6.0e-07 |
| `gru` | both layers, window 16, clip 0.5 | 32, 127 | 4496 | 11344 | 5120 | 1.8e-07 | 8.3e-06 | 3.0e-07 |
| `lstm_head` | `Linear` only | 32, 70 | 272 | 1360 | 0 | 2.4e-07 | 8.9e-08 | 1.2e-07 |
| `gru_head` | `Linear` only | 32, 92 | 272 | 1296 | 0 | 2.4e-07 | 3.6e-07 | 1.2e-07 |
| `lstm_window8` | both layers, window 8, clip 0.25 | 32, 112 | 5904 | 10832 | 3072 | 3.6e-07 | 2.0e-06 | 2.1e-07 |
| `gru_window8` | both layers, window 8, clip 0.25 | 32, 126 | 4496 | 8784 | 2560 | 2.4e-07 | 1.4e-06 | 1.8e-07 |

Sizes in bytes, differences absolute. A frozen recurrent layer with random weights is a
weak feature extractor, so head training gets less far in 150 steps; it is here to show
the mode. In head training the recurrent layer is not trained, so the export puts it into
the model image (`model.hex` is 5832 bytes instead of 200 for the LSTM) and the device
copies only the 272 bytes of the classifier to SRAM; its runtime buffers are a tenth of
those of the full training. With `--mode last_layer` the window has no effect;
`--bptt-window 0` only keeps the recipe honest. For the window of 8 the clip value is
0.25, not the default: `run_case lstm_window8_clip05 lstm --bptt-window 8` is a training
that amplifies rounding, and its comparison fails although both sides are right. Section
10.3 goes through that case.

## 6. MobileNet in int8

`--data-type int8` exports the same MobileNet as an int8 model for 8-bit pixels and trains
its classifier on the device in int8. The four commands are the same:

```bash
python3 examples/train_compare/export_case.py --arch mobilenet --data-type int8 --out build/train_compare/mobilenet_int8 \
    --planner build/host-release/examples/train_compare/edgeist-train-compare
python3 examples/train_compare/train_pc.py --case build/train_compare/mobilenet_int8
build/host-release/examples/train_compare/edgeist-train-compare --case build/train_compare/mobilenet_int8 \
    --log build/train_compare/mobilenet_int8/device.log
python3 examples/train_compare/compare.py --case build/train_compare/mobilenet_int8
```

### 6.1 The export

```text
Case: MobileNetV1 width 0.25, input 3x32x32, Linear(64 -> 10) (10778 parameters), backend numpy
Model: 14 layers, model.hex 13636 bytes (with the parameters that are not trained), model_trainable.hex 680 bytes
  model graph built from the architecture plan (numpy)
  verified: fold BatchNorm, with the rehearsed classifier: max |difference| = 1.105e-06 on 64 sample(s), tolerance 7.163e-05
  verified: fuse activations, with the rehearsed classifier: max |difference| = 0.000e+00 on 64 sample(s), tolerance 7.063e-12
  verified: int8 quantisation against the float model (inference_u8), with the rehearsed classifier: max |difference| = 2.433e-01 on 64 sample(s), tolerance 1.146e+00
  verified: written images decoded and simulated in int8: max |difference| = 0.000e+00 on 64 sample(s), tolerance 0.000e+00
Quantisation: int8 with the scales in the model, per-channel weight scales, float32 bias, 8-bit input (inference_u8: scale 0.00392156886 per pixel step, zero point -128)
  classifier: weights within +-1.68351 (scale 0.0132559659), outputs within [-4.40277, 7.05341] (scale 0.0449261926, zero point -30)
  these ranges are from a rehearsal of the recipe in fp32 on the PC: largest weight 1.68351, outputs in [-4.07612, 5.97888], 49 of 64 correct
Data set: 128 train and 64 evaluation samples of 3x32x32 (u8), 10 classes, dataset.bin 590064 bytes
Recipe: mode last_layer, softmax_cross_entropy, sgd with learning rate 0.5, 64 steps of 8 samples (sequential), inference and training in int8
Trained parameters: classifier.weight, classifier.bias
Memory plan: runtime buffers 11368 bytes, arena needed 11720 bytes, SRAM copy of the trained parameters 680 bytes
Flash: model, weights, data set and recipe together 606492 bytes (firmware region of the NUCLEO-H563ZI: 1900544 bytes, shared with the code)
Written to build/train_compare/mobilenet_int8
```

The model is quantised by the exporter (`--quantize --inference_u8` of `nmcm`,
[`doc/exporter.md`](../../doc/exporter.md), section 5), and carries its quantisation with it
([`doc/quantisation.md`](../../doc/quantisation.md)):

- every tensor is int8 with its own scale and zero point, calibrated on the first 64
  training images; the weights of a convolution are int8 with one scale per output
  channel, the biases float32; BatchNorm is folded and ReLU6 fused as in fp32;
- the model input follows the `inference_u8` convention: one pixel step is the scale of
  the 8-bit samples (1/255), pixel 0 is the int8 value -128. The device hands the bytes of
  a sample to the runtime as they are stored;
- the feature extractor is frozen in the model image, 13636 bytes instead of 40336 in
  fp32; the trainable image is the classifier, 640 int8 weights and 10 float32 bias
  values, 680 bytes.

**Where the scales of the classifier come from.** The exporter calibrates a model as it
is: a tensor's scale covers the values seen on the calibration images, a weight scale the
largest weight. The runtime never adapts a scale. For a classifier that is still to be
trained this is the wrong range: its weights could not grow beyond their initial values
(here 0.125) and its outputs not beyond those of the untrained model (here -0.59 to 0.55),
and the training stalls. Exported that way, the default case reaches 20 of 64 correct
with 201 of its 640 weights at a limit; the fp32 training reaches 49.

The export therefore runs a **rehearsal**: it trains the recipe once in fp32 on the PC
(the numpy backend), lets the exporter calibrate the model with the classifier this
training ends with, and then sets the classifier back to its initial weights, rounded to
that weight scale, with its initial bias. The lines `classifier:` and `these ranges are
from a rehearsal` above say what came out: weights within +-1.68, outputs within -4.4 to
7.1. In a deployment the same applies to any head that is trained on the device: choose
its ranges from a training on data like the data it will see, not from the head as it is
initialised.

### 6.2 The PC training: a simulation of the device, and fp32 beside it

```text
PC training (the device's int8 arithmetic simulated in numpy): MobileNetV1 width 0.25, input 3x32x32, Linear(64 -> 10)
Accuracy before training: 9 of 64, loss 2.341410
Training: 64 steps, loss 2.281654 -> 0.678156
Accuracy after training: 50 of 64, loss 0.898673
Gradient norm: largest 1.719 (step 8), not clipped
int8 weights after training: -58 to 89, 0 at a limit; 60 accumulated gradients were cut off at the limits of the gradient grid
Closest rounding of a loss gradient: 2.3e-05 of a grid step from its boundary (step 10)
Result written to build/train_compare/mobilenet_int8/pc_int8.npz

PC training (numpy): MobileNetV1 width 0.25, input 3x32x32, Linear(64 -> 10)
Accuracy before training: 8 of 64, loss 2.341513
Training: 64 steps, loss 2.297595 -> 0.676407
Accuracy after training: 49 of 64, loss 0.884915
Gradient norm: largest 1.920 (step 12), not clipped
Result written to build/train_compare/mobilenet_int8/pc_numpy.npz
```

For an int8 case `train_pc.py` trains twice.

**`pc_int8.npz` is what the device is compared with.** There is no float model that
computes what the int8 runtime computes, so the PC side is a simulation of its arithmetic
in numpy (`train_compare/int8_backend.py`, backend `int8`), from the model image the
device runs:

```
features     the int8 tensor that the classifier reads; the exporter's simulation of the
             quantised forward pass (nmcm_common.executor.quantized), computed once
per sample   acc[o]   = sum_i (x_q[i] - zero_in) * w_q[o][i]                 integers
             value[o] = float32(acc[o]) * scale_in * weight_scale + bias[o]
             output   = the int8 value of value[o], decoded with the output scale
             loss and its gradient g at the output, in float32
             g        = P(g);  x[i] = (x_q[i] - zero_in) * scale_in
             grad_bias[o] = P(grad_bias[o] + g[o])
             grad_weight[o][i] = P(grad_weight[o][i] + g[o] * x[i])
per step     w = float32(w_q) * weight_scale;  optimizer step in float32 with the mean gradient
             w_q = clamp(round(w / weight_scale), -128, 127);  the float32 bias is not rounded
```

`P` rounds a gradient to multiples of 1/64 and clamps it to [-2, 127/64], the precision in
which the runtime stores every gradient of an int8 training
(`QuantizationConfig::gradient_scale`). All rounding is to the nearest value, halves away
from zero. Three consequences are visible in the output above: a step that moves a weight
by less than half its scale (0.0066 here) leaves it unchanged; `60 accumulated gradients
were cut off`, because the sum over a micro-batch of 8 exceeded the grid; and no weight
reached a limit (`0 at a limit`), because the rehearsal left room.

**`pc_numpy.npz` is the fp32 training of the same model**, as in section 3. It is not
compared with the device digit by digit; it shows what the quantisation costs.

### 6.3 The device

```text
Memory plan: 11368 bytes of runtime buffers + 96 bytes of sample buffers; arena 11720 bytes, peak use 11464 bytes
Flash: model 13636 + trainable image 680 + data set 590064 + recipe 2112 = 606492 bytes; SRAM copy of the trained parameters 680 bytes
Accuracy before training: 9 of 64
Training: 64 steps, loss 2.28165 -> 0.678155
Accuracy after training: 50 of 64
Log written to build/train_compare/mobilenet_int8/device.log
```

The device program evaluates with `ModelRuntime::inference_u8` and trains with
`ModelRuntime::train_sample_u8`. Both take the 8-bit sample as it is stored (in flash on a
board), so there is no float32 input buffer: the sample buffers are 96 bytes instead of
12384, and the activation buffers of the runtime are a quarter of those of the fp32 case
(section 8 compares the two).

### 6.4 The comparison

```text
PC result: build/train_compare/mobilenet_int8/pc_int8.npz
fp32 reference: build/train_compare/mobilenet_int8/pc_numpy.npz
Device log: build/train_compare/mobilenet_int8/device.log
Case: MobileNetV1 width 0.25, input 3x32x32, Linear(64 -> 10)
PC: int8 backend. Device: training enabled, log of 232 lines, checksums correct.
Model, initial weights, data set and recipe are the same on both sides.

Loss per step (16 of 64 steps shown)
    step              PC          device    difference
       0       2.2816544       2.2816544      0.00e+00
       1       2.7095962       2.7095962      0.00e+00
       2       2.1629946       2.1629946      0.00e+00
       3       1.9908228       1.9908228      0.00e+00
       4       2.0874825       2.0874825      0.00e+00
     ...
      11       1.8833270       1.8833270      0.00e+00
     ...
      18       1.4710553       1.4710553      0.00e+00
     ...
      25       1.4120080       1.4120080      0.00e+00
     ...
      32       1.4188972       1.4188972      0.00e+00
     ...
      39       1.1651478       1.1651478      0.00e+00
     ...
      46       0.8572834       0.8572834      0.00e+00
     ...
      53       0.7981103       0.7981103      0.00e+00
     ...
      60       0.4074545       0.4074545      0.00e+00
      61       1.0558363       1.0558363      0.00e+00
      62       0.7062936       0.7062936      0.00e+00
      63       0.6781555       0.6781555     -5.96e-08

Evaluation split (64 samples)
                                              PC        device
  correct before training                      9             9
  accuracy before training                14.06%        14.06%
  loss before training                 2.3414103     2.3414102
  different predictions before                 0
  correct after training                      50            50
  accuracy after training                 78.12%        78.12%
  loss after training                  0.8986727     0.8986726
  different predictions after                  0

Largest differences
                                      absolute    relative   of update   tolerance        where
  loss per step                       2.38e-07    1.22e-07                2.05e-04  ok    step 9
  evaluation loss before training     1.70e-07    7.24e-08                2.44e-04  ok
  outputs before training             0.00e+00    0.00e+00                7.29e-05  ok
  evaluation loss after training      6.59e-08    7.33e-08                9.99e-05  ok
  outputs after training              0.00e+00    0.00e+00                6.39e-04  ok
  classifier.weight (int8)            0.00e+00    0.00e+00                0.00e+00  ok
  classifier.bias                     0.00e+00    0.00e+00    0.00e+00    4.29e-05  ok
  relative: divided by the largest absolute PC value of the row (loss per step: by the PC loss of that step)
  of update: divided by the largest change training made to that tensor on the PC

int8 on the device beside the fp32 training of the same model on the PC (numpy backend; not part of the verdict)
                                        fp32, PC  int8, device
  correct before training                      8             9
  accuracy before training                12.50%        14.06%
  loss before training                 2.3415134     2.3414102
  different predictions before                 8
  correct after training                      49            50
  accuracy after training                 76.56%        78.12%
  loss after training                  0.8849154     0.8986726
  different predictions after                  6
  loss of the first step               2.2975945     2.2816544
  mean loss of the last 8 steps        0.7378039     0.7573687

Note: int8 case: the PC side is the simulation of the device's quantised arithmetic; int8 weights must be identical
Note: the closest rounding of a loss gradient in the simulation was 2.3e-05 of a grid step from its boundary (step 10); a last-bit difference of exp() or log() moves a gradient by a few 1e-6
Verdict: PASS, every difference is within its tolerance
```

- **The int8 weights are identical**, all 640, and so are the bias, bit for bit, and
  every model output before and after training. The row `classifier.weight (int8)`
  compares the stored int8 values and has the tolerance 0; the other rows keep the
  tolerances of section 10.
- **The losses differ in the last digit** (2.4e-07): the loss needs `exp` and `log`, which
  numpy and the runtime (its own functions, `edgeist/runtime/math.hpp`) do not round the same
  way in every case. Every
  other operation of the training is an integer operation or one float32 operation, and
  the simulation performs them in the order of the runtime.
- **Why "identical" is not guaranteed.** The gradient of the loss also comes from `exp`,
  and `P` rounds it to the grid. If a gradient lies within a few millionths of a grid step
  of a rounding boundary, a last-bit difference of `exp` can round it the other way on
  one side; then one weight may end one step apart, and later steps build on it. The
  simulation reports how close it came: `Closest rounding of a loss gradient: 2.3e-05 of
  a grid step from its boundary`. `compare.py` then fails and says so; it is a property of
  the int8 arithmetic, not an error of either side. With the loss `mse` and the
  optimizers `sgd` and `momentum` no library function is involved and every bit must
  agree, the losses included.
- **The second table** is int8 on the device beside fp32 on the PC: 50 against 49 correct
  of 64, loss 0.899 against 0.885. This is the number that matters for an application.

Measured for further recipes (default model and data, release build of the device
program). The first four columns are the device against the int8 simulation, the last two
the device against the fp32 training:

| Options beside `--data-type int8` | Loss per step | Outputs | int8 weights | Bias | Correct after, int8 / fp32 (of 64) | Loss after, int8 / fp32 |
| --- | --- | --- | --- | --- | --- | --- |
| none (V1, `sgd`) | 2.4e-07 | identical | identical | identical | 50 / 49 | 0.899 / 0.885 |
| `--variant v2` | 2.4e-07 | identical | identical | identical | 51 / 52 | 0.920 / 0.923 |
| `--optimizer momentum --learning-rate 0.1` | 2.4e-07 | identical | identical | identical | 51 / 54 | 0.718 / 0.639 |
| `--optimizer adam --learning-rate 0.03` | 6.0e-08 | identical | identical | identical | 53 / 53 | 0.760 / 0.750 |
| `--loss mse --learning-rate 0.2` | 0 | identical | identical | identical | 41 / 44 | 0.0643 / 0.0634 |
| `--gradient-clip-norm 0.5` | 2.4e-07 | identical | identical | identical | 45 / 48 | 1.208 / 1.188 |

The table was measured again on 2026-11-24. With Adam the bias is identical too since the
simulation forms the bias correction as the runtime does (`one_minus_power`); before, it
differed in its last bit (4.5e-08) because of `pow`. In these six cases the int8 training
ends within 3 correct samples of 64 of the fp32 training, sometimes above and sometimes
below it.

### 6.5 What PyTorch can and cannot reproduce

- **Not the int8 training.** PyTorch has no counterpart of this update rule: int8 weights
  that are rounded to a fixed scale after every optimizer step, gradients stored on a grid
  of 1/64, a float32 rescale between integer accumulation and int8 output. Its quantised
  operators are for inference, and quantisation-aware training keeps float weights and
  simulates rounding in the forward pass, which is another algorithm. A faithful mapping
  would mean re-implementing the arithmetic above with tensors, which is what the numpy
  simulation already is. The `torch` backend therefore stays fp32.
- **The fp32 reference.** `train_pc.py --backend torch` on an int8 case trains the float
  `torch.nn` module, and `compare.py --fp32 <case>/pc_torch.npz` shows it beside the
  device in place of the numpy training. (Not executed here, like everything with
  PyTorch.)
- **The export.** `export_case.py --backend torch --data-type int8` traces the `torch.nn`
  module with the rehearsed classifier and must produce the same images as the numpy
  backend. The rehearsal itself is always the numpy training.

## 7. The PyTorch backend

```bash
python3 examples/train_compare/export_case.py --arch mobilenet --backend torch --out build/train_compare/mobilenet_torch \
    --planner build/host-release/examples/train_compare/edgeist-train-compare
python3 examples/train_compare/train_pc.py --case build/train_compare/mobilenet_torch --backend torch
build/host-release/examples/train_compare/edgeist-train-compare --case build/train_compare/mobilenet_torch \
    --log build/train_compare/mobilenet_torch/device.log
python3 examples/train_compare/compare.py --case build/train_compare/mobilenet_torch \
    --pc build/train_compare/mobilenet_torch/pc_torch.npz
```

**None of this has been executed** (section 1). Run `python3 -m unittest discover -s
examples/train_compare/tests -p "test_torch.py" -v` first on a machine with PyTorch.

What the backend does:

- `export_case.py --backend torch` builds the `torch.nn` module, loads the seeded weights
  into it, converts it with the exporter's `torch.fx` front end
  (`nmcm_common.frontends.torch_fx.trace_fx`) and compares the graph with the PyTorch
  model on random inputs (`verify_against_torch`). It then builds the graph the numpy way
  from the same weights as well and stops if the two are not exported to **identical
  images**. A case exported with either backend can be trained with either backend.
- `train_pc.py --backend torch` trains the module (`train_compare/torch_backend.py`) and
  writes `pc_torch.npz`, the same kind of file as `pc_numpy.npz`:

  ```python
  module = build_module(config, state)       # evaluation mode: BatchNorm uses its running statistics
  optimizer = torch.optim.SGD(parameters, lr=recipe.learning_rate, momentum=momentum)
  loss_function = nn.CrossEntropyLoss()       # mean over the micro-batch
  for step in range(recipe.steps):
      indices = order[step * batch:(step + 1) * batch]     # the sample order of recipe.bin
      optimizer.zero_grad()
      loss = loss_function(module(train_inputs[indices]), train_labels[indices])
      loss.backward()
      nn.utils.clip_grad_norm_(parameters, recipe.gradient_clip_norm)   # if the recipe clips
      optimizer.step()
  ```

  For a recurrent model with a `bptt_window` below the sequence length the forward pass
  is `module.forward_truncated(inputs, recipe.bptt_window)`.

- `export_case.py --init torch` (with either backend) takes the initial weights from
  PyTorch's own initialisation of the module, after `torch.manual_seed(seed)`, instead of
  the numpy initialisation of `arch.py`. The BatchNorm statistics of a MobileNet are
  calibrated on the train split in both cases. The weights are written to `weights.npz`
  as always, so the case can afterwards be trained without PyTorch.

Without PyTorch the commands end with `error: --backend torch and --init torch need PyTorch
(No module named 'torch'); ...` or `error: the torch backend needs PyTorch (...)` and exit
status 1.

The PyTorch backend trains in fp32, also for an int8 case: section 6.5 says what PyTorch
can and cannot reproduce there.

## 8. On the board (NUCLEO-H563ZI)

This section was written before a board was available and later followed on the boards of
the lab; the other boards work the same way with their preset (`<board>-release`) and
their programmer (`boards/README.md`). Section 14 does the same for several boards at
once, with one script.

You need: the board, a USB cable to the USB connector of its on-board ST-LINK (the board
has a second USB connector for the microcontroller itself, which is not used), the
toolchain and OpenOCD of [`doc/stm32h563zi.md`](../../doc/stm32h563zi.md), and Linux or
macOS for `capture_log.py`. The ST-LINK is both the programmer and the serial port; no
other connection is needed.

**1. Export** the case as in section 3, 5 or 6, with `--planner`: the manifest then holds
the size of the arena the case needs, and the firmware takes it from there.

**2. Build the firmware** with the case in flash. `EDGEIST_BOARD_APP=train_compare`
selects this application instead of the default one; `EDGEIST_BOARD_CASE_DIR` is the case
directory (relative paths are relative to the repository root):

```bash
cmake --preset nucleo-h563zi-release -B build/h563-train-compare \
      -DEDGEIST_BOARD_APP=train_compare -DEDGEIST_BOARD_CASE_DIR=build/train_compare/mobilenet
cmake --build build/h563-train-compare
```

The configuration prints `Edgeist: train_compare case .../mobilenet: arena 49152 bytes (the
case needs 48776), trained parameters 2600 bytes in SRAM`. The arena of this application
is sized for the case: `EDGEIST_BOARD_ARENA_BYTES` defaults to `case`, which is the number
of the manifest rounded up to a kilobyte. A number of bytes is accepted as well and is
checked against the case:

```text
The train_compare case .../build/train_compare/mobilenet needs an arena of 48776 bytes;
EDGEIST_BOARD_ARENA_BYTES is 40000.  Configure with -DEDGEIST_BOARD_ARENA_BYTES=case (the
size the case needs) or with a larger number, or export a smaller case.
```

A case that was exported without `--planner` has no such number; the configuration then
asks for one or the other. For another case, change `EDGEIST_BOARD_CASE_DIR`
(`.../mobilenet_int8`, `.../lstm`, `.../gru`). After a new export into the same directory,
run both commands again: the configuration reads the size of the trainable image and the
arena the case needs, and the build embeds the files.

**3. Flash.** Connect the board and program it:

```bash
openocd -f interface/stlink-dap.cfg -c "transport select dapdirect_swd" \
        -f target/stm32h5x.cfg -c "adapter speed 200" \
        -c "program build/h563-train-compare/boards/nucleo-h563zi/edgeist-nucleo-h563zi.elf verify reset exit"
```

OpenOCD resets the board at the end, and the board runs the case at once: it evaluates,
trains, evaluates again and prints its log on the serial port. Nobody is listening yet;
that does not matter, because **every reset repeats exactly the same run** (the run starts
from the weights in flash and stores nothing). The green LED is on when the run has
completed, the red LED when it stopped with an error.

**4. Find the serial port.** The log comes out of the virtual COM port of the ST-LINK, at
**115200 baud, 8 data bits, no parity, 1 stop bit**; the speed is fixed in the firmware.

```bash
python3 examples/train_compare/capture_log.py --list
```

prints the ports that look like an ST-LINK: `/dev/serial/by-id/usb-STMicroelectronics_STLINK...`
or `/dev/ttyACM0` on Linux, `/dev/cu.usbmodem...` on macOS. If it prints `no serial port
of an ST-LINK was found`, the cable is in the wrong connector or the system has given the
port another name; unplug the board, list `/dev/tty*`, plug it in and look for the new
entry. If opening the port later fails with `Permission denied` on Linux, add your user
to the group that owns the port (`ls -l /dev/ttyACM0`; `dialout` on Debian and Ubuntu) and
log in again. Close every other program that has the port open (a serial terminal, an
IDE): two readers take characters away from each other.

**5. Capture the run.** Start the capture, then press the reset button:

```bash
python3 examples/train_compare/capture_log.py --out build/train_compare/mobilenet/board.log
```

Without `--port` the script uses the port if `--list` shows exactly one; otherwise name it
(`--port /dev/ttyACM0`). It prints

```text
Capturing /dev/ttyACM0 at 115200 baud into build/train_compare/mobilenet/board.log
Press the black RESET button of the board now. The capture stops by itself after the run; Ctrl+C stops it earlier.
```

Now press the **black button (RESET)** of the board once; the blue button does nothing
here. The log scrolls by: the script shows every line except the long lists (model
outputs, parameter bytes, the loss of every step), which it counts. This is what it showed
when the log of the host program (run with the arena of the firmware, 49152 bytes) was
played to it through a pseudo-terminal in place of a board, so the numbers behind
`micros=` are those of a PC:

```text
Edgeist 2.1.0 on NUCLEO-H563ZI, train_compare, training enabled, core clock 250000000 Hz
@tc begin format=1 training=enabled
@tc recipe mode=last_layer loss=softmax_cross_entropy optimizer=sgd micro_batch_size=8 steps=64 bptt_window=0 state_mode=reset_per_call inference_data_type=fp32 training_data_type=fp32 train_count=128 crc=c3197b60
@tc rates learning_rate=5.000000e-01 learning_rate_bits=3f000000 momentum=9.000000e-01 momentum_bits=3f666666 gradient_clip_norm=0.000000e+00 gradient_clip_norm_bits=00000000
@tc adam beta1=9.000000e-01 beta1_bits=3f666666 beta2=9.990000e-01 beta2_bits=3f7fbe77 epsilon=1.000000e-08 epsilon_bits=322bcc77
@tc model layers=14 model_bytes=40336 trainable_bytes=2600 inputs=3072 outputs=10 fingerprint=e1c47c15 trainable_crc=60370848
@tc trained layer=13 kind=Linear weights=640 bias=10
@tc dataset classes=10 dims=3x32x32 encoding=u8 scale=3.921569e-03 scale_bits=3b808081 train=128 eval=64 crc=c81304a1
@tc memory model_flash=40336 trainable=2600 trainable_sram=2600 persistent=256 activations=32768 gradients=2600 optimizer=0 temporaries=512 activation_hold=0 gradient_hold=0 peak=36136
@tc memory_recurrent state=0 bptt_cache=0
@tc needs arena=48776 sample_buffers=12384 weights=2600 flash=635112 arena_capacity=49152
... 64 lines (out, p, step)
@tc time phase=eval_before samples=64 micros=20361
@tc eval phase=before correct=8 total=64 loss=2.341513e+00 loss_bits=4015db5b
... 64 lines (out, p, step)
@tc time phase=train samples=512 micros=172132
... 64 lines (out, p, step)
@tc time phase=eval_after samples=64 micros=21128
@tc eval phase=after correct=49 total=64 loss=8.849154e-01 loss_bits=3f6289d1
@tc params layer=13 kind=Linear weights=640 bias=10 bytes=2600 encoding=float32 bias_encoding=float32
... 82 lines (out, p, step)
@tc params_end layer=13 crc=ce8608f5
@tc trainable crc=ce8608f5
@tc arena peak=48520 capacity=49152
@tc end status=ok lines=293 crc=a6f31c25
A complete run was captured in build/train_compare/mobilenet/board.log (296 lines)
```

- **How it ends.** The script stops by itself at the `@tc end` line of a run whose
  `@tc begin` line it has seen, and its exit status is 0. The board then prints two more
  lines (`train_compare: 8 of 64 correct before training, 49 after 64 steps; arena peak ...`
  and `Edgeist: done`) and the green LED goes on.
- **How to stop it.** Ctrl+C; what arrived until then is in the file. Without a complete
  run the script gives up after `--timeout` seconds (default 600) and says what was
  missing: nothing received (wrong port, or the board was not reset), text but no `@tc`
  line (the board runs another firmware), the end of a run without its beginning (press
  reset again), or a run that began and did not end (still running: pass a larger
  `--timeout`; or stopped: the red LED is on and the last lines of the file say why).
- **How long it takes:** the MobileNetV1 case about 15 s on the NUCLEO-H563ZI (640 samples,
  evaluated or trained, at 23.0 ms each) and about 5 s on the NUCLEO-N657X0-Q (7.4 ms);
  `boards/common/tools/control_dashboard/README.md` has the times of the boards measured
  on 2026-11-23. Sending the
  log itself takes about three seconds for the MobileNet case (32 KiB at 115200 baud) and
  five for the LSTM case (52 KiB). During the training the count of step lines appears
  every five seconds, and the `time` lines say afterwards how long each phase took.
- **To repeat the run**, start the capture again and press reset again.
- **Another way to record it:** any terminal program that logs to a file works (and is
  the way on Windows, where `capture_log.py` does not run): open the port with 115200
  baud 8N1, start logging, press reset, wait for `Edgeist: done`, stop logging.
  `compare.py` ignores everything that is not a log line, accepts CR LF line ends and a
  prefix (a timestamp) in front of each line, and uses the last complete run of a file.
- **Capture and flash in one go:** start the capture in the background, flash (the reset
  at the end of flashing starts the run), and wait for the capture:

  ```bash
  python3 examples/train_compare/capture_log.py --out build/train_compare/mobilenet/board.log &
  openocd -f interface/stlink-dap.cfg -c "transport select dapdirect_swd" \
          -f target/stm32h5x.cfg -c "adapter speed 200" \
          -c "program build/h563-train-compare/boards/nucleo-h563zi/edgeist-nucleo-h563zi.elf verify reset exit"
  wait
  ```

**6. Compare** with the PC training of the same case directory:

```bash
python3 examples/train_compare/train_pc.py --case build/train_compare/mobilenet
python3 examples/train_compare/compare.py --case build/train_compare/mobilenet \
    --device build/train_compare/mobilenet/board.log
```

`compare.py` first checks that the log is complete and undamaged (a checksum over all
lines) and that the board trained the case the PC trained (four checksums); if the
firmware still holds an older export, it says so. With the `time` lines of the board it
also prints the time the board spent in the runtime calls, per phase and per sample.

### 8.1 Memory and flash of the default cases

From the memory planner of the runtime (`edgeist-train-compare --plan-only`, the numbers
of the manifest) and the file sizes, in bytes:

| Case | Layers | Model image (flash) | Trainable image (flash, and SRAM copy) | Data set | Recipe | Case in flash | Runtime buffers | Arena needed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mobilenet` (v1) | 14 | 40336 | 2600 | 590064 | 2112 | 635112 | 36136 | 48776 |
| `mobilenet --variant v2` | 22 | 37168 | 2600 | 590064 | 2112 | 631944 | 77096 | 89736 |
| `mobilenet --data-type int8` | 14 | 13636 | 680 | 590064 | 2112 | 606492 | 11368 | 11720 |
| `mobilenet --variant v2 --data-type int8` | 22 | 14420 | 680 | 590064 | 2112 | 607276 | 21608 | 21960 |
| `lstm` | 2 | 200 | 5904 | 98736 | 4864 | 109704 | 13904 | 14448 |
| `gru` | 2 | 200 | 4496 | 98736 | 4864 | 108296 | 11344 | 11888 |
| `lstm --mode last_layer --bptt-window 0` | 2 | 5832 | 272 | 98736 | 4864 | 109704 | 1360 | 1904 |
| `gru --mode last_layer --bptt-window 0` | 2 | 4424 | 272 | 98736 | 4864 | 108296 | 1296 | 1840 |

"Arena needed" is the runtime buffers, the sample buffers of the device program and 256
bytes for alignment. The sample buffers are one output and one target buffer and, in
fp32, one float32 input buffer: 12384 bytes for a MobileNet in fp32, 96 in int8, 288 for
a recurrent case.

These numbers were larger before the runtime executed frozen parameters in place and
planned the memory of head training for the head alone. Then every parameter was in the
trainable image and in its SRAM copy, and every training mode kept the inputs of all
layers and two gradient buffers of the largest tensor:

| Case | SRAM copy of the parameters, before | now | Runtime buffers, before | now |
| --- | ---: | ---: | ---: | ---: |
| `mobilenet` (v1) | 41640 | 2600 | 156712 | 36136 |
| `mobilenet --variant v2` | 37864 | 2600 | 288808 | 77096 |
| `lstm --mode last_layer --bptt-window 0` | 5904 | 272 | 2000 | 1360 |
| `gru --mode last_layer --bptt-window 0` | 4496 | 272 | 1936 | 1296 |

Full training (`lstm`, `gru`) is unchanged. The results of all cases are unchanged, bit
for bit.

What the runtime buffers of the head trainings consist of, from the `memory` lines of the
logs:

| Case | Activation buffers | Saved input of the classifier (and recurrent state) | Gradients of the classifier | Gradient buffers and temporaries | Held tensor of the skip connections | Runtime buffers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mobilenet` (v1), fp32 | 32768 | 256 | 2600 | 512 | 0 | 36136 |
| `mobilenet --variant v2`, fp32 | 65536 | 256 | 2600 | 512 | 8192 | 77096 |
| `mobilenet` (v1), int8 | 8192 | 64 | 2600 | 512 | 0 | 11368 |
| `mobilenet --variant v2`, int8 | 16384 | 64 | 2600 | 512 | 2048 | 21608 |
| `lstm`, head training | 512 | 192 | 272 | 384 | 0 | 1360 |
| `gru`, head training | 512 | 128 | 272 | 384 | 0 | 1296 |

The two activation buffers are the forward pass, as for inference; they are float32 in
fp32 and one byte per element in int8. The gradients are float32 in both, four bytes per
trained parameter. With momentum the MobileNet plans are 2600 bytes larger, with Adam
5200.

The runtime buffers of the recurrent cases that train both layers:

| Case | Saved activations and state | of which state | Activation buffers | Gradients of the trained parameters | Optimizer state | Temporaries | BPTT cache | Runtime buffers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lstm` (window 16) | 448 | 128 | 512 | 5904 | 0 | 896 | 6144 | 13904 |
| `lstm`, window 8 | 448 | 128 | 512 | 5904 | 0 | 896 | 3072 | 10832 |
| `lstm`, momentum | 448 | 128 | 512 | 5904 | 5904 | 896 | 6144 | 19808 |
| `lstm`, Adam | 448 | 128 | 512 | 5904 | 11808 | 896 | 6144 | 25712 |
| `gru` (window 16) | 384 | 64 | 512 | 4496 | 0 | 832 | 5120 | 11344 |
| `gru`, window 8 | 384 | 64 | 512 | 4496 | 0 | 832 | 2560 | 8784 |
| `gru`, momentum | 384 | 64 | 512 | 4496 | 4496 | 832 | 5120 | 15840 |
| `gru`, Adam | 384 | 64 | 512 | 4496 | 8992 | 832 | 5120 | 20336 |

The gradient of every trained parameter takes four bytes, as many as the trainable image
itself, and momentum and Adam add one and two more copies. The BPTT cache is
`window * (S + 4) * H * 4` bytes: `16 * 6 * 16 * 4` for the LSTM, `16 * 5 * 16 * 4` for the
GRU.

The board has 640 KiB of RAM and a firmware region of 1856 KiB of flash. The release build
with `arm-none-eabi-gcc` 14.2 takes, with the arena of the case (`arm-none-eabi-size` on
2026-11-24: flash is text plus data, RAM is data plus bss):

| Firmware | Arena | Flash | RAM |
| --- | ---: | ---: | ---: |
| default application, MNIST fixture | 262144 | 261360 (14 % of 1856 KiB) | 395156 (60 % of 640 KiB) |
| `train_compare`, MobileNetV1 case, fp32 | 49152 | 862152 (45 %) | 149056 (23 %) |
| `train_compare`, MobileNetV1 case, int8 | 12288 | 833544 (44 %) | 110272 (17 %) |
| `train_compare`, MobileNetV2 case, fp32 | 90112 | 858984 (45 %) | 190016 (29 %) |
| `train_compare`, MobileNetV2 case, int8 | 22528 | 834328 (44 %) | 120512 (18 %) |
| `train_compare`, LSTM case | 15360 | 336744 (18 %) | 118560 (18 %) |
| `train_compare`, GRU case | 12288 | 335336 (18 %) | 114080 (17 %) |
| `train_compare`, LSTM case, head training | 2048 | 336744 (18 %) | 99616 (15 %) |

RAM is the arena, the SRAM copy of the trained parameters and 97304 bytes (97296 in the
recurrent cases) that are the same in every `train_compare` row: mostly the network stack
and the buffers of the board support. Most of the flash of a MobileNet case is its data set of 192 images (590064
bytes). (Until 2026-11-24 this table held the numbers of a link with clang as a stand-in
compiler and without the C library: 46700 bytes less flash and about 7.9 KB less RAM in
every `train_compare` row.) Before the change described above, the MobileNetV1 case had a
fixed arena of 262144 bytes, and the MobileNetV2 case needed an arena of 327680.

### 8.2 fp32 or int8 on the board

The same MobileNetV1, the same data, the same recipe (64 steps of 8 samples, SGD), the
classifier trained on the device:

| | fp32 | int8 |
| --- | ---: | ---: |
| model image in flash (the frozen feature extractor) | 40336 | 13636 |
| trainable image in flash, and its SRAM copy | 2600 | 680 |
| activation buffers of the runtime | 32768 | 8192 |
| all runtime buffers | 36136 | 11368 |
| input buffer for a sample (float32 copy of the 3072 pixels) | 12288 | 0: the pixels are used where they are stored |
| arena needed | 48776 | 11720 |
| RAM of the firmware (release build, `arm-none-eabi-gcc`) | 149056 | 110272 |
| correct of 64 before and after training | 8, 49 | 9, 50 |
| loss of the evaluation split after training | 0.885 | 0.899 |
| PC counterpart that the device is compared with | the fp32 training, within 1e-6 (section 10) | the int8 simulation, identical weights (section 6) |

- **Choose int8** when memory decides. The arena is a quarter, the parameters in flash a
  third; and an application that takes camera frames gets 8-bit pixels anyway, which
  `train_sample_u8` and `inference_u8` use without a float copy (for a 96 x 96 RGB frame
  that copy would be 110592 bytes). The classifier learned as well as in fp32 in the cases
  of section 6.4, within three samples of 64.
- **Choose fp32** when the head has to follow the PC training closely or when its ranges
  are not known in advance. An int8 head has fixed scales: they must be chosen for the
  trained head (the rehearsal of section 6.1), a weight cannot leave its range, small
  updates are lost to rounding, and gradients are stored in steps of 1/64. A training with
  small learning rates or many small steps can stall in int8 where it would still move in
  fp32. fp32 is also the only type for LSTM and GRU.
- **Both** keep the feature extractor in flash and train with the memory of the head
  alone, so in both it is the forward pass, not the training, that decides the arena: two
  buffers of the largest activation tensor.
- Not measured yet: the time per sample of the int8 case on a board (the fp32 case takes
  23.0 ms per sample on the NUCLEO-H563ZI). The int8 convolutions accumulate in integers
  and rescale in float32; whether that is faster than fp32 on the Cortex-M33 is for the
  `time` lines of such a run to say.

## 9. Files and formats

### 9.1 The case directory

| File | Content | Read by |
| --- | --- | --- |
| `model.hex` | model image (NMCF layout 3, [`doc/file_format.md`](../../doc/file_format.md)): the layers and the parameters the recipe does not train. The device executes them where they are, in flash | device; the int8 backend of the PC |
| `model_trainable.hex` | trainable image: the parameters the recipe trains, as training starts from them. The device copies it to SRAM | device; the int8 backend of the PC |
| `weights.npz` | all weights as a state dictionary, one float32 array per PyTorch parameter name | PC |
| `dataset.bin` | train and evaluation split | PC and device |
| `recipe.json` | the recipe, for reading and editing | `export_case.py --recipe` |
| `recipe.bin` | the recipe and the sample order, packed | PC and device |
| `model.json` | the exporter's description of the model image | nobody; for inspection |
| `manifest.json` | architecture, backend and origin of the weights, `data_type`, recipe, file sizes and crc32, the exported layers, `parameter_map` (which exported layer holds which state-dictionary tensors, in which image (`image`: `model` or `trainable`) and, in an int8 case, that the weights are stored as int8 (`weight_encoding`)), `quantization` (int8 cases: the scales and how the classifier got them, section 6.1), the exporter's verification results, `memory_plan` and `board` (with `--planner`; `arena_needed_bytes` is what the firmware configuration reads) | PC, `compare.py`, the firmware configuration |
| `pc_numpy.npz`, `pc_int8.npz`, `pc_torch.npz` | results of `train_pc.py` (section 9.5) | `compare.py` |
| `device.log`, `board.log` | logs of the device program (section 9.4); the names are the ones this guide uses | `compare.py` |

`train_pc.py` and `compare.py` check the crc32 of the files against the manifest and stop
if a file was changed after the export. `*.hex`, `*.bin` and `*.json` are ignored by git;
a case is generated, not committed.

### 9.2 `dataset.bin`

Little endian. Documented in `train_compare/dataset.py`, read by `DatasetView` in
`device/src/case_files.cpp`.

| Offset | Size | Type | Field |
| ---: | ---: | --- | --- |
| 0 | 4 | char | magic `TCDS` |
| 4 | 2 | u16 | version (1) |
| 6 | 2 | u16 | header bytes (48) |
| 8 | 1 | u8 | sample encoding: 0 = u8, 1 = float32 |
| 9 | 1 | u8 | reserved (0) |
| 10 | 2 | u16 | classes |
| 12 | 4 | u32 | dims[0]: channels of an image, time steps of a sequence |
| 16 | 4 | u32 | dims[1]: height, or 1 |
| 20 | 4 | u32 | dims[2]: width, or features per step |
| 24 | 4 | u32 | sample elements = dims[0] * dims[1] * dims[2] |
| 28 | 4 | u32 | train count |
| 32 | 4 | u32 | eval count |
| 36 | 4 | f32 | scale (u8 samples; 1.0 for float32 samples) |
| 40 | 4 | u32 | record bytes = sample elements * (1 or 4) + 1 |
| 44 | 4 | u32 | crc32 (zlib) of the bytes 0..43 followed by all records |
| 48 | | | train records, then eval records |

A record is the sample, in the element order of the runtime (channel, row, column; or time
step, feature), followed by one label byte. Records are not padded.

**Conversion to float32**, defined once for both sides: a float32 sample is used as stored;
a u8 sample becomes `float32(byte) * scale` with the float32 `scale` of the header
(`float32(1/255)`, bits `3b808081`), one float32 multiplication per value. The target of a
sample is the one-hot vector of its label. Images are stored as bytes because that is a
quarter of the flash; 192 images of 32x32x3 are 590 KiB.

**An int8 case** does not convert: the bytes of a sample go to `inference_u8` and
`train_sample_u8` as they are stored, and the runtime turns a byte into the int8 input
value `byte + input zero point` (`byte - 128`). The input scale of the model is the `scale`
of the header, bit for bit; the export sets it and the device program checks it, so both
types see the same real value `byte * scale`.

### 9.3 The recipe

`recipe.json`, written by the export; pass your own with `--recipe file.json` or set single
fields with options of `export_case.py` (`--optimizer`, `--learning-rate`, `--steps`, ...).

| Field | Default (`mobilenet` / `lstm`, `gru`) | Meaning |
| --- | --- | --- |
| `mode` | `last_layer` / `full` | which layers train: the last layer with parameters (`RuntimeMode::LastLayerTraining`), or all (`FullTraining`). `mobilenet` allows `last_layer` only |
| `loss` | `softmax_cross_entropy` | or `mse`, `sigmoid_bce`. The model output is the logits of the classifier, the target the one-hot vector |
| `optimizer` | `sgd` | or `momentum`, `adam` |
| `learning_rate` | 0.5 / 0.3 | |
| `momentum` | 0.9 | `momentum` only |
| `beta1`, `beta2`, `epsilon` | 0.9, 0.999, 1e-8 | `adam` only |
| `micro_batch_size` | 8 | samples per optimizer step; the gradient of a step is the mean over its samples |
| `steps` | 64 / 150 | optimizer steps |
| `sample_order` | `sequential` | `sequential`: training sample k is train sample `k mod train_count`; `shuffled`: a new permutation per pass over the train split, from `shuffle_seed` |
| `shuffle_seed` | 0 | |
| `bptt_window` | 0 / sequence length | recurrent models: back-propagation through the last K time steps (K >= sequence length: the whole sequence; 0: the recurrent layer is frozen). Section 5.3 |
| `gradient_clip_norm` | 0 / 0.5 | 0 = off; otherwise the mean gradient of a step is scaled so that its L2 norm over all trained parameters does not exceed this value |
| `recurrent_state_mode` | `reset_per_call` | every sample starts from a zero state; the only mode of this workflow |
| `inference_data_type`, `training_data_type` | `fp32` | both `fp32`, or both `int8` (`mobilenet` only; `export_case.py --data-type int8` sets both, section 6) |

Semantics that both sides follow:

- **Loss and reduction** are those of the runtime
  ([`doc/on_device_training.md`](../../doc/on_device_training.md)):
  `softmax_cross_entropy` = `-sum_i t_i log_softmax(z)_i` (sum over the classes), `mse` =
  mean over the outputs of `(z_i - t_i)^2`, `sigmoid_bce` = mean over the outputs of
  `max(z_i, 0) - z_i t_i + log1p(exp(-|z_i|))`. The loss of a step is the mean over its
  samples, and `ModelRuntime::apply_updates(n)` divides the accumulated gradient by `n`.
  In PyTorch these are `nn.CrossEntropyLoss()`, `nn.MSELoss()` and
  `nn.BCEWithLogitsLoss()` with their default `reduction='mean'`.
- **Every step has exactly `micro_batch_size` samples.** There is no shorter last batch:
  the recipe is `steps * micro_batch_size` training samples. (The runtime itself handles
  batches of different sizes: since version 2.1.0 Adam counts its optimizer steps instead
  of deriving the step number from the number of trained samples. This workflow simply
  cannot express a shorter batch.)
- **The sample order is data.** `recipe.bin` holds the index of the train sample for every
  training sample, and both sides read it from there, so nothing depends on a random number
  generator at training time.
- **Floats are float32.** A value such as 0.3 is converted to float32 once, at the export;
  both sides compute with that value. The log prints the bit patterns.
- **In int8** the loss, the reduction, the optimizers and the clipping are the same
  formulas; what differs is where values are rounded. The gradient of the loss and the
  gradient accumulated after every sample are rounded to steps of 1/64 and limited to
  -2 .. 127/64 (`TrainingConfig::quantization.gradient_scale`). The optimizer computes a
  step in float32 from the decoded weight `code * scale`, and the result is rounded back to
  an int8 code; the bias is float32 throughout. Section 6.2 has the details and what the
  PC simulation of this arithmetic reproduces exactly.
- **Optimizers**, with `g` the mean gradient of the step and `t` the step number from 1:

  ```
  sgd        p -= lr * g
  momentum   v = momentum * v + g;  p -= lr * v
  adam       m = beta1 * m + (1 - beta1) * g;  v = beta2 * v + (1 - beta2) * g * g
             p -= lr * (m / (1 - beta1^t)) / (sqrt(v / (1 - beta2^t)) + epsilon)
  ```

  This is `ModelRuntime::apply_typed_optimizer` in `runtime/src/model_runtime.cpp`, and it
  is the update rule of `torch.optim.SGD` (`dampening=0`, `nesterov=False`,
  `weight_decay=0`) and of `torch.optim.Adam` (`amsgrad=False`, `weight_decay=0`) as the
  PyTorch documentation states them. **Verified by:** reading the runtime source against
  those documented algorithms; hand-written reference updates in
  `tests/test_numpy_backend.py`; the numpy backend against the host device program for
  all three optimizers (the flow tests of section 12 and the table in section 10); and,
  since 2026-11-24, the numpy backend against the PyTorch backend (`tests/test_torch.py`,
  PyTorch 2.15). **Not verified:** PyTorch directly against a board.
- **Gradient clipping**, with `g` the mean gradient of the step over all trained
  parameters together:

  ```
  norm = sqrt(sum(g * g));  factor = min(1, clip / (norm + 1e-6));  g = factor * g
  ```

  computed in float32, before the optimizer sees `g`. This is `ModelRuntime::apply_updates`
  in `runtime/src/model_runtime.cpp` and `numpy_backend.clip_gradients`, and it is
  `torch.nn.utils.clip_grad_norm_(parameters, clip)` as the PyTorch documentation states it.
  **Verified by:** a hand-written reference in `tests/test_numpy_backend.py` and the numpy
  backend against the host device program, with recipes in which the clipping acts in a
  part of the steps (the flow tests of section 12, the cases of section 5). **Not
  verified:** against PyTorch itself.

`recipe.bin`, little endian (documented in `train_compare/recipe.py`, read by `RecipeView`
in `device/src/case_files.cpp`):

| Offset | Size | Type | Field |
| ---: | ---: | --- | --- |
| 0 | 4 | char | magic `TCRC` |
| 4 | 2 | u16 | version (1) |
| 6 | 2 | u16 | header bytes (64) |
| 8 | 1 | u8 | mode: 1 = full, 2 = last_layer |
| 9 | 1 | u8 | loss: 1 = softmax_cross_entropy, 2 = mse, 3 = sigmoid_bce |
| 10 | 1 | u8 | optimizer: 0 = sgd, 1 = momentum, 2 = adam |
| 11 | 1 | u8 | inference data type: 0 = int8, 1 = fp16, 2 = fp32 |
| 12 | 1 | u8 | training data type |
| 13 | 1 | u8 | recurrent state mode: 0 = reset_per_call, 1 = keep_across_calls |
| 14 | 2 | u16 | reserved (0) |
| 16 | 4 | u32 | micro_batch_size |
| 20 | 4 | u32 | steps |
| 24 | 4 | u32 | bptt_window |
| 28 | 4 | f32 | learning_rate |
| 32 | 4 | f32 | momentum |
| 36 | 4 | f32 | beta1 |
| 40 | 4 | f32 | beta2 |
| 44 | 4 | f32 | epsilon |
| 48 | 4 | f32 | gradient_clip_norm |
| 52 | 4 | u32 | order count = steps * micro_batch_size |
| 56 | 4 | u32 | train count the order refers to |
| 60 | 4 | u32 | crc32 (zlib) of the bytes 0..59 followed by the order |
| 64 | | u32[] | order: index of the train sample, in the order of use |

### 9.4 The device log

Text, one record per line: `@tc <tag> key=value ...`. A value contains no space (except the
`message` of an `error` line, which runs to the end of the line). A float32 is written
twice: as a decimal number with seven significant digits, and as `<key>_bits`, the eight
hexadecimal digits of its bit pattern, which is what `compare.py` uses. The lines are
produced without `printf`, without the heap and without floating-point arithmetic.

| Tag | Fields |
| --- | --- |
| `begin` | `format` (1), `training` (`enabled` or `compiled_out`) |
| `recipe` | `mode loss optimizer micro_batch_size steps bptt_window state_mode inference_data_type training_data_type train_count crc` |
| `rates`, `adam` | `learning_rate momentum gradient_clip_norm`, `beta1 beta2 epsilon`, each with `_bits` |
| `model` | `layers model_bytes trainable_bytes inputs outputs fingerprint` (crc32 of the model image) `trainable_crc` (of the initial weights). Always the complete model: a coordinator with a partition image (section 14.4) writes what its partition descriptor says about the complete images |
| `partition_image` | only when the device holds a partition image (section 14.4): `first last` (its layers), `model_bytes trainable_bytes` (its own images), `trainable_offset` (where its trainable image lies in the complete one), `crc` (crc32 of its model image) |
| `trained` | one per layer the recipe trains (`training_mode_trains_layer()` of the runtime): `layer kind weights bias` |
| `dataset` | `classes dims encoding scale scale_bits train eval crc` |
| `quantization` | int8 cases only: `input_scale input_scale_bits input_zero_point gradient_scale gradient_scale_bits`, from the model image and the training configuration |
| `memory` | the plan of the runtime in bytes: `model_flash trainable trainable_sram persistent activations gradients optimizer temporaries activation_hold gradient_hold peak` |
| `memory_recurrent` | `state bptt_cache`: the state of the recurrent layers (also part of `persistent`) and their cache for back-propagation through time (part of `peak`), in bytes; both 0 for a model without recurrent layers |
| `needs` | `arena` (bytes the run needs) `sample_buffers` `weights` (the SRAM copy of the trained parameters) `flash` (the four files of the case) `arena_capacity` (bytes the arena has) |
| `out` | `phase index label predicted offset bits`: the outputs of one evaluation sample as float32 bit patterns, at most 16 per line. In int8 these are the dequantised outputs the runtime returns, `(code - zero point) * scale` |
| `eval` | `phase` (`before`, `after`) `correct total loss loss_bits` |
| `step` | `index loss loss_bits`: mean loss of the samples of the step |
| `time` | `phase` (`eval_before`, `train`, `eval_after`) `samples micros`: time spent in the runtime calls. Only with a clock: on the board, or with `--timing` on the host |
| `params` | `layer kind weights bias bytes encoding bias_encoding`: the parameters of a trained layer follow; `encoding` is `float32` or `int8` (how the weights are stored), `bias_encoding` is `float32` |
| `p` | `layer offset hex`: at most 32 bytes of the layer's weights block followed by its bias block, as stored (little-endian float32; one byte per weight in int8). The bias block starts a new line |
| `params_end` | `layer crc`: crc32 of these bytes |
| `trainable` | `crc`: crc32 of the whole trainable image after training |
| `training` | `status=compiled_out`, in a build without training support |
| `arena` | `peak capacity` |
| `error` | `code message` |
| `end` | `status` (`ok`, `failed`) `lines crc`: number and crc32 of all lines before it, each followed by `\n` |

Example lines of the MobileNet case in fp32:

```text
@tc model layers=14 model_bytes=40336 trainable_bytes=2600 inputs=3072 outputs=10 fingerprint=e1c47c15 trainable_crc=60370848
@tc trained layer=13 kind=Linear weights=640 bias=10
@tc memory model_flash=40336 trainable=2600 trainable_sram=2600 persistent=256 activations=32768 gradients=2600 optimizer=0 temporaries=512 activation_hold=0 gradient_hold=0 peak=36136
@tc memory_recurrent state=0 bptt_cache=0
@tc out phase=before index=0 label=3 predicted=5 offset=0 bits=3ebb5fc6,bdc4ce8f,3b140c84,3d942dcd,beda95aa,3ed10233,3e99c097,3e65f8ed,3a7546a9,be890731
@tc eval phase=before correct=8 total=64 loss=2.341513e+00 loss_bits=4015db5b
@tc step index=0 loss=2.297595e+00 loss_bits=40130bca
@tc params layer=13 kind=Linear weights=640 bias=10 bytes=2600 encoding=float32 bias_encoding=float32
@tc p layer=13 offset=0 hex=1c2686bd2fad66be18422ebe2135ec3c1c9216be8f5a38be8f0bd0bedafb163c
@tc params_end layer=13 crc=ce8608f5
@tc end status=ok lines=290 crc=efa3a7e6
```

of the same case in int8 (the first `p` line holds 32 weights of one byte each; the bias
follows the 640 weights as float32):

```text
@tc recipe mode=last_layer loss=softmax_cross_entropy optimizer=sgd micro_batch_size=8 steps=64 bptt_window=0 state_mode=reset_per_call inference_data_type=int8 training_data_type=int8 train_count=128 crc=d9e43ed2
@tc model layers=14 model_bytes=13636 trainable_bytes=680 inputs=3072 outputs=10 fingerprint=5245c2ca trainable_crc=6b183bff
@tc quantization input_scale=3.921569e-03 input_scale_bits=3b808081 input_zero_point=-128 gradient_scale=1.562500e-02 gradient_scale_bits=3c800000
@tc out phase=before index=0 label=3 predicted=5 offset=0 bits=3eb80487,be0a0365,00000000,3d380487,becf0518,3ee605a9,3ea103f6,3e6605a9,3d380487,be8a0365
@tc eval phase=after correct=50 total=64 loss=8.986726e-01 loss_bits=3f660f69
@tc params layer=13 kind=Linear weights=640 bias=10 bytes=680 encoding=int8 bias_encoding=float32
@tc p layer=13 offset=0 hex=fdf1f901faf4e102f4f2f6ede80cf0f7feef47ed04f00a0d0c011206fde446e7
@tc p layer=13 offset=640 hex=c4cd9cbe887443be523e293eecf3453ef89ff53d266ea83e468fa7be262035be
@tc params_end layer=13 crc=adc8fe35
@tc end status=ok lines=231 crc=1e452502
```

and of the LSTM case:

```text
@tc recipe mode=full loss=softmax_cross_entropy optimizer=sgd micro_batch_size=8 steps=150 bptt_window=16 state_mode=reset_per_call inference_data_type=fp32 training_data_type=fp32 train_count=256 crc=ba19aa60
@tc rates learning_rate=3.000000e-01 learning_rate_bits=3e99999a momentum=9.000000e-01 momentum_bits=3f666666 gradient_clip_norm=5.000000e-01 gradient_clip_norm_bits=3f000000
@tc model layers=2 model_bytes=200 trainable_bytes=5904 inputs=64 outputs=4 fingerprint=cbea84ee trainable_crc=5efc71d9
@tc trained layer=0 kind=LSTM weights=1280 bias=128
@tc trained layer=1 kind=Linear weights=64 bias=4
@tc memory_recurrent state=128 bptt_cache=6144
@tc params layer=0 kind=LSTM weights=1280 bias=128 bytes=5632 encoding=float32 bias_encoding=float32
@tc end status=ok lines=610 crc=df805285
```

The weights block of a recurrent layer is `weight_ih` followed by `weight_hh`, its bias
block `bias_ih` followed by `bias_hh`; the `parameter_map` of the manifest says so, and
`compare.py` splits the blocks accordingly.

The log of the MobileNet case has 291 lines and 32 KiB, about three seconds at 115200
baud; in int8 it has 232 lines and 26 KiB, and that of the LSTM case has 611 lines and
52 KiB. `compare.py` verifies the checksum of
the whole log and of every parameter dump, so a capture with a lost or changed character
is recognised and not compared. Options of the host program that change the log:
`--no-outputs` and `--no-parameters` leave the `out` and `p` lines out (what is not in the
log is not compared, and the report says so), `--plan-only` stops after the `needs` line,
`--timing` adds `time` lines.

### 9.5 The PC result

`pc_numpy.npz`, `pc_int8.npz` or `pc_torch.npz`, a numpy archive (`train_compare/result.py`):

| Array | Content |
| --- | --- |
| `meta` | JSON string: `backend`, `data_type`, architecture, recipe, `trained_parameters`, `identity` (the four checksums by which a device log names its model, weights, data set and recipe), accuracy and loss before and after, library versions. From the int8 backend also `quantization` (the scales of the classifier), `closest_rounding` and `closest_rounding_step` (section 6.2), `clamped_gradients`, `saturated_weights` |
| `step_loss` | float32 `(steps,)` |
| `outputs_before`, `outputs_after` | float32 `(eval samples, classes)`; from the int8 backend the dequantised outputs, as the device logs them |
| `eval_labels` | int64 `(eval samples,)` |
| `gradient_norm` | float32 `(steps,)`: L2 norm of the mean gradient of every step over all trained parameters, before clipping. Not compared (the device does not log it); `train_pc.py` prints the largest one and how often the clipping acted |
| `state/<name>` | float32: the final value of every parameter by state-dictionary name; from the int8 backend the decoded weights `code * scale` |
| `codes/<name>` | int8, from the int8 backend only: the final codes of the trained weights, which `compare.py` compares with the bytes of the device log |

## 10. Reading the comparison

### 10.1 What is compared, and the tolerances

- **Same case.** `compare.py` first checks that the model image, the initial weights, the
  data set and the recipe named in the log (four checksums) are those the PC trained with,
  and refuses to compare runs of different cases.
- **Loss per step**: both sides and the difference device minus PC.
- **Evaluation split**: correct samples, accuracy and mean loss before and after training,
  and the number of samples the two sides classify differently.
- **Largest differences**: for the loss per step, the evaluation losses, the model outputs
  before and after training, and every trained tensor: the largest absolute difference,
  that difference relative to the largest absolute PC value of the row, for parameters
  also relative to the largest change training made to the tensor ("of update"), the
  tolerance, and where the largest difference is.

A difference passes if it is at most `absolute + relative * scale`:

| Quantity | Limit | Options |
| --- | --- | --- |
| loss of a step, loss of the evaluation split | `1e-5 + 1e-4 * abs(PC loss)` | `--loss-abs`, `--loss-rel` |
| outputs, trained parameters | `1e-5 + 1e-4 * max(abs(PC values))` of the row | `--value-abs`, `--value-rel` |
| predictions | a sample may be classified differently only if its two largest PC outputs are closer than twice the output limit | |
| int8 weights of an int8 case (row `<name> (int8)`) | 0: every byte the device logs must equal the code of the PC simulation | none |

In an int8 case the PC side is `pc_int8.npz`, the simulation of the device's arithmetic.
Its losses, its outputs and its float32 bias are compared with the limits above; they
come out at 2.4e-07 and exactly 0 (section 6.4). The fp32 training of the same model
(`--fp32`, by default `pc_numpy.npz` of the case) is printed beside the device as two
trainings that are expected to differ, and it takes no part in the verdict.

The same limits hold for every architecture and both data types. They were set from the
measurements of section 10.2: the largest differences of a stable training are relative differences of
1e-7 to 1e-5, and the limits are relative 1e-4, with an absolute part for values near
zero. That is between 14 and 600 times the differences listed there, and still 4 times
the least favourable difference of twelve LSTM and GRU runs with six seeds. It is orders
of magnitude below the effect of a real difference between the two sides: a wrong
reduction of the loss, another sample order, another optimizer setting or a missing
clipping change the loss in its first digits from the first steps on.

### 10.2 Differences that are expected, and their measured size

None of these is an error:

- *Order of the float32 operations.* The runtime adds the products of a layer one after
  the other; numpy and PyTorch use vectorised sums in another order.
- *The gate sums of a recurrent layer.* The runtime forms
  `((b_ih + W_ih x) + W_hh h) + b_hh`; the numpy backend and PyTorch form
  `(W_ih x + b_ih) + (W_hh h + b_hh)`. Same value, other rounding.
- *`exp`, `log` and `tanh`.* The loss, the softmax and the gates of a recurrent layer use
  the runtime's own functions on the device (`edgeist/runtime/math.hpp`, the same bits on the
  board and on the host; until 2026-11-23 the C library's, newlib on the board and glibc on
  the host) and numpy's or PyTorch's implementations on the PC. Results can differ in the
  last bit. The sigmoid is the same formula on both sides, `1 / (1 + exp(-x))` for `x >= 0` and
  `exp(x) / (1 + exp(x))` otherwise.
- *Folded BatchNorm* (MobileNet). The device runs the folded model, the PC the model with
  separate BatchNorm layers. The export reports the effect (`fold BatchNorm: max
  |difference| = 9.524e-08`).
- *Accumulation.* The device adds the losses and the gradients of a step in float32,
  sample by sample, and the squares for the clipping norm value by value; numpy sums
  arrays.

Each effect is a few units in the last place per operation. In a recurrent model they
pass through `tanh` and `exp` at every time step and through the whole backward pass, and
every optimizer step builds on the parameters of the step before.

**Measured** between the numpy backend and the host device program (release build, default
cases of sections 3 and 5 unless options are given; 64 steps for the MobileNets, 150 for
the recurrent models):

| Case | Loss per step | Outputs after training | Trained parameters |
| --- | --- | --- | --- |
| `mobilenet` (v1), `sgd` | 4.8e-07 (1.8e-07) | 7.2e-06 (1.2e-06) | 1.1e-06 (6.7e-07) |
| `mobilenet --variant v2`, `sgd` | 6.0e-07 (6.8e-07) | 6.2e-06 (8.6e-07) | 9.8e-07 (1.1e-06) |
| `mobilenet --optimizer momentum --learning-rate 0.1` | 1.6e-06 (2.5e-06) | 1.3e-05 (1.5e-06) | 1.9e-06 (7.1e-07) |
| `mobilenet --optimizer adam --learning-rate 0.03` | 1.2e-06 (4.1e-07) | 1.5e-05 (1.5e-06) | 1.7e-06 (1.3e-06) |
| `lstm` | 1.6e-06 (7.9e-06) | 5.0e-06 (1.2e-06) | 6.0e-07 (4.0e-07) |
| `lstm --mode last_layer --bptt-window 0` | 2.4e-07 (1.7e-07) | 8.9e-08 (2.5e-07) | 1.2e-07 (1.6e-07) |
| `lstm --bptt-window 8 --gradient-clip-norm 0.25` | 3.6e-07 (4.4e-07) | 2.0e-06 (7.3e-07) | 2.1e-07 (1.9e-07) |
| `lstm --optimizer momentum --learning-rate 0.03` | 3.0e-07 (4.4e-07) | 2.8e-06 (7.0e-07) | 2.4e-07 (1.7e-07) |
| `lstm --optimizer adam --learning-rate 0.01` | 4.2e-06 (7.7e-06) | 5.0e-06 (9.4e-07) | 2.7e-06 (2.9e-06) |
| `gru` | 1.8e-07 (1.4e-06) | 8.3e-06 (1.4e-06) | 3.0e-07 (4.1e-07) |
| `gru --mode last_layer --bptt-window 0` | 2.4e-07 (1.8e-07) | 3.6e-07 (4.0e-07) | 1.2e-07 (1.2e-07) |
| `gru --bptt-window 8 --gradient-clip-norm 0.25` | 2.4e-07 (1.8e-07) | 1.4e-06 (2.9e-07) | 1.8e-07 (1.6e-07) |
| `gru --bptt-window 8` | 3.0e-07 (9.1e-07) | 6.6e-06 (1.1e-06) | 3.6e-07 (2.7e-07) |
| `gru --gradient-clip-norm 0` | 3.9e-06 (8.9e-06) | 6.7e-06 (1.1e-06) | 4.8e-07 (4.7e-07) |
| `gru --optimizer momentum --learning-rate 0.03` | 2.4e-07 (1.8e-07) | 2.2e-06 (3.5e-07) | 1.8e-07 (2.5e-07) |
| `gru --optimizer adam --learning-rate 0.01` | 1.4e-06 (5.5e-06) | 1.9e-06 (2.9e-07) | 5.2e-07 (6.1e-07) |

Largest absolute difference, in parentheses relative; "trained parameters" is the tensor
with the largest difference. All of these pass, and the predictions were identical in
every case. The default LSTM and GRU cases were also run with six seeds each (`--seed N
--data-seed N`, N = 0 to 5): all twelve pass; the largest differences are 1.1e-05 in the
loss of a step (limit 7.3e-05) and 9.0e-05 in an output (limit 3.6e-04), both in the LSTM
run with seed 4, and 2.9e-06 and 8.3e-06 over the six GRU runs.

The int8 cases are not in this table because their PC side is not an fp32 training but the
simulation of the device: section 6.4 lists them (identical int8 weights and outputs in
all six recipes, at most 2.4e-07 in the loss of a step). Of the effects above only one is
left there, the last bit of `exp` and `log` in the loss, where numpy's functions and the
runtime's own differ; everything else is integer arithmetic or single float32 operations
in the order of the runtime, Adam's bias correction included.

Not measured: PyTorch against the device. The board runs the same code as the host program,
built without contraction of floating-point expressions, and since 2026-11-23 the runtime
computes `exp`, `log` and `tanh` itself instead of calling the C library
(`edgeist/runtime/math.hpp`), so the board computes the bits of the host program; before, the
C library's `expf`, `logf` and `tanhf` could differ in the last bit (newlib on a Cortex-M33 in
about one case in ten).

### 10.3 When a training amplifies rounding

Two LSTM recipes fail the comparison **although both sides compute the same training**:

| Case | Loss per step | Outputs after training | Trained parameters | Verdict |
| --- | --- | --- | --- | --- |
| `lstm --bptt-window 8` (clip 0.5) | 3.0e-03 (6.4e-03) | 4.5e-03 (1.0e-03) | 2.8e-04 (4.7e-04) | FAIL |
| `lstm --gradient-clip-norm 0` | 4.8e-04 (4.9e-03) | 4.2e-02 (9.5e-03) | 1.7e-03 (2.5e-03) | FAIL |

The first one, with the function of section 5.4:

```bash
run_case lstm_window8_clip05 lstm --bptt-window 8
```

Its comparison ends (exit status 1):

```text
Largest differences
                                      absolute    relative   of update   tolerance        where
  loss per step                       3.00e-03    6.35e-03                5.72e-05  FAIL  step 149
  evaluation loss before training     7.08e-08    5.07e-08                1.50e-04  ok
  outputs before training             8.94e-08    2.70e-07                4.31e-05  ok    sample 26, output 0
  evaluation loss after training      1.37e-04    1.36e-03                2.01e-05  FAIL
  outputs after training              4.47e-03    1.04e-03                4.42e-04  FAIL  sample 91, output 0
  rnn.weight_ih_l0                    9.64e-05    1.15e-04    1.57e-04    9.36e-05  FAIL  index 39,1
  rnn.weight_hh_l0                    2.03e-04    3.42e-04    5.24e-04    6.94e-05  FAIL  index 39,6
  rnn.bias_ih_l0                      2.77e-04    4.72e-04    5.00e-04    6.88e-05  FAIL  index 39
  rnn.bias_hh_l0                      2.77e-04    3.66e-04    5.00e-04    8.56e-05  FAIL  index 39
  classifier.weight                   4.49e-05    3.04e-05    3.65e-05    1.58e-04  ok    index 0,6
  classifier.bias                     6.02e-05    1.80e-04    1.23e-04    4.35e-05  FAIL  index 0
  relative: divided by the largest absolute PC value of the row (loss per step: by the PC loss of that step)
  of update: divided by the largest change training made to that tensor on the PC

Verdict: FAIL
  loss per step: difference 2.999e-03 exceeds the tolerance 5.720e-05; the first step outside its tolerance is step 107 of 150
  evaluation loss after training: difference 1.374e-04 exceeds the tolerance 2.007e-05
  outputs after training: difference 4.474e-03 exceeds the tolerance 4.416e-04
  rnn.weight_ih_l0: difference 9.645e-05 exceeds the tolerance 9.357e-05
  rnn.weight_hh_l0: difference 2.029e-04 exceeds the tolerance 6.939e-05
  rnn.bias_ih_l0: difference 2.773e-04 exceeds the tolerance 6.881e-05
  rnn.bias_hh_l0: difference 2.771e-04 exceeds the tolerance 8.563e-05
  classifier.bias: difference 6.017e-05 exceeds the tolerance 4.346e-05
  Differences that are at rounding level in the first steps and grow later can come from a recipe that amplifies
  rounding: train_pc.py --sensitivity measures that (README.md, section 10).
```

Three observations show that this is rounding and not a difference in what is computed:

1. **The two sides agree to one unit in the last place for the first 70 steps** (differences
   of at most 1.2e-07 in a loss of about 1), with the same window, the same clipping and
   the same updates. A different computation shows from the first steps on. After that
   the difference grows from step to step: 6e-07 in steps 70 to 79, 3e-05 in steps 80 to
   89, 2e-04 in steps 100 to 109, 3e-03 at the end. The verdict names the first step
   outside its tolerance (107 of 150); `--all-steps` prints every step.
2. **The training does the same to itself.** `train_pc.py --sensitivity` repeats the float32
   training on the PC eight times, each time with one single weight changed by one unit in
   its last place (a relative change of 1e-7), and prints how far these runs end from the
   unchanged one:

   ```bash
   python3 examples/train_compare/train_pc.py --case build/train_compare/lstm_window8_clip05 --sensitivity
   ```

   ```text
   Sensitivity to rounding: the training repeated 8 times in float32, each time with one element of
   rnn.weight_ih_l0 changed by one unit in the last place. Largest difference to the run above:
     loss per step 5.76e-03 (step 149), outputs after training 8.57e-03, trained parameters 5.29e-04
   ```

   The smallest possible change of the start moves the loss by 6e-03. Two float32
   implementations that round differently anywhere cannot agree more closely than that,
   and the device differs from the PC by 3e-03. For the default LSTM case the same command
   prints

   ```text
   Sensitivity to rounding: the training repeated 8 times in float32, each time with one element of
   rnn.weight_ih_l0 changed by one unit in the last place. Largest difference to the run above:
     loss per step 5.33e-06 (step 139), outputs after training 1.67e-05, trained parameters 9.54e-07
   ```

   and PC and device differ by 1.6e-06 there.
3. **The results agree as trainings.** Both sides end with 126 of 128 correct, the same
   predictions for every evaluation sample, and evaluation losses of 0.10069 and 0.10083.

Why it happens: where the loss surface is steep and curved, the gradient changes quickly
with the parameters, and one optimizer step turns a small difference of the parameters
into a larger one. The LSTM of this task has such regions (the gradient norm jumps from
below 1 to 6 or 20 within a few steps, `Gradient norm: largest ...` of `train_pc.py`), the
GRU on the same data does not. Clipping bounds the length of a step, which reduces the
amplification without removing it. That is why the recurrent default clips at 0.5: the
unclipped LSTM run of the table above moves by 2e-02 in the loss and by 1.6 in an output
when one weight changes by one unit in the last place, the default run by 5e-06 and
2e-05. The window of 8 needs a clip of 0.25. With Adam the LSTM was more sensitive than
with SGD: `lstm --optimizer adam --learning-rate 0.01` passes with the default seed
(sensitivity 8e-06 in the loss), with the seeds 1 to 3 the sensitivity is 7e-05, 2e-04 and
1e-01.

What to do with a failed comparison:

- Look at the first step outside its tolerance and at the steps before it. Agreement to
  the last digits for many steps, then growth: run `train_pc.py --sensitivity`. If it
  reports differences of the size of those between PC and device, the comparison is as
  tight as this recipe allows. Compare accuracy, predictions and final loss instead, or
  pass tolerances that say what you accept (`--loss-abs`, `--loss-rel`, `--value-abs`,
  `--value-rel`), knowing why.
- Or make the training stable and compare tightly: a smaller `--gradient-clip-norm`
  (`lstm --bptt-window 8 --gradient-clip-norm 0.25` passes with differences of 4e-07), a
  smaller `--learning-rate`, fewer `--steps`.
- Differences in the first digits, or from the first steps on, with a sensitivity near
  1e-6: the two sides do not compute the same thing. That is an error to find, not a
  tolerance to widen.

`--sensitivity` gives a lower limit, from eight repetitions: the real difference between
two implementations can be a few times larger (for `lstm --bptt-window 4` it reports
2.6e-06 and PC and device differ by 6.8e-06, which still passes).

## 11. Troubleshooting

| Message | Cause and remedy |
| --- | --- |
| `the PC result and the device log do not belong to the same case; different on the two sides: ...` | The case directory was exported again between the two runs, or the firmware holds another case. Export once, then run both sides (and rebuild the firmware) from that directory |
| `... was changed after the export; export the case again` | A file of the case no longer has the crc32 of the manifest |
| `the log holds no complete run` | The capture has no `@tc begin` line followed by an `@tc end` line: it started after the reset or stopped too early. Capture again and reset the board after starting the capture |
| `the log is damaged: ... lost or changed characters` | The checksum of the last line does not match. Capture again, with no other program reading the port |
| `capture_log.py`: `no serial port of an ST-LINK was found`, `several serial ports were found` | Section 8, step 4; name the port with `--port` |
| `capture_log.py`: `no complete run within N s ...: nothing was received` / `no line of the log` / `started in the middle of a run` / `the run began but did not end` | Section 8, step 5, "How to stop it" |
| `the device run failed: OutOfMemory: scratch arena exhausted`, or the configuration error `needs an arena of N bytes` | The arena is smaller than the `arena` of the log's `needs` line. Firmware: leave `EDGEIST_BOARD_ARENA_BYTES` at its default `case` (or pass `-DEDGEIST_BOARD_ARENA_BYTES=case` if the build directory was configured with a number); host: omit `--arena-bytes` |
| configuration error `The train_compare case ... has no memory plan in its manifest` | The case was exported without `--planner`. Export it with `--planner build/host-release/examples/train_compare/edgeist-train-compare`, or pass the arena in bytes |
| `the device run failed: BufferTooSmall: the buffer for the working copy of the weights ...` | The firmware was configured for a trainable image of another size; configure and build it again from the case directory (section 8, step 2) |
| `a recurrent model is trained with mode full only with bptt_window >= 1` (`export_case.py`) | `--mode full` with `--bptt-window 0`. Pass the window (the sequence length for the whole sequence), or `--mode last_layer` for head training |
| `error: the loss of step N is not finite; lower the learning rate` (PC), `NumericError: loss produced a non-finite value` (device) | The training diverges on both sides. Lower `--learning-rate` |
| `the device did not train (pass --inference-only ...)` | The device program was built without training support (`EDGEIST_ENABLE_TRAINING=OFF`): it evaluates only. `compare.py --inference-only` compares the evaluation before training |
| `error: the torch backend needs PyTorch`, `error: --backend torch and --init torch need PyTorch` | Install PyTorch, or use the numpy backend and initialisation (the defaults) |
| `mobilenet is trained with mode last_layer: ...` | Section 4 |
| `int8 is available for mobilenet only: the runtime does not quantise LSTM and GRU layers` | `--data-type int8` with `lstm` or `gru`. Recurrent cases are fp32 |
| `the rehearsal of the recipe in fp32 on the PC, which gives the classifier its scales, failed: ...` (`export_case.py --data-type int8`) | The recipe diverges already in fp32, so there is no trained classifier to take the ranges from (section 6.1). Lower `--learning-rate` |
| `an int8 case is trained with two backends by default: name one with --backend to use --out` (`train_pc.py`) | An int8 case is trained twice by default (`pc_int8.npz` and `pc_numpy.npz`); with `--out` say which one |
| `--backend int8 simulates an int8 case; this case is fp32 (export_case.py --data-type int8)` | The int8 backend has nothing to simulate in an fp32 case; use the default backend |
| `the device trained in int8, the PC result is an fp32 training: ...`, `the device trained in fp32, the PC result is an int8 simulation` (`compare.py`) | The device log and the PC result given with `--pc` are of different data types. For an int8 case compare with `pc_int8.npz` (the default) and pass the fp32 result with `--fp32` |
| `--fp32 belongs to an int8 case; this case is fp32 and --pc names its PC result` (`compare.py`) | As the message says |
| `the device log names another input scale` (or `gradient scale`, `input zero point`) `than the int8 simulation used` | The device program and the simulation do not agree on a constant of the quantised arithmetic: the runtime was built with another `gradient_scale`, or the log is of another model. Not expected with the files of one export |
| `N of M int8 values of classifier.weight differ` | An int8 weight on the device is not the one of the simulation. Section 6.4 says how to read it: the note on the closest rounding tells a last-bit effect of the C library from a real difference |
| device: `this program runs a case in fp32 or in int8, inference and training in the same type`; `an int8 case takes 8-bit samples, the data set holds float32 samples`; `the input scale of the model is not the scale of the 8-bit samples of the data set` | The files of the case do not belong together or were not written by `export_case.py`. Export the case again |
| `Verdict: FAIL` | Section 10.3: the first step outside its tolerance and `train_pc.py --sensitivity` tell a training that amplifies rounding from two sides that compute different things |

## 12. Tests

```bash
cmake --preset host-debug
cmake --build --preset host-debug --target edgeist-train-compare edgeist_train_compare_device_tests
ctest --preset host-debug -R "train_compare"          # device module, Python unit tests, the flows
python3 -m unittest discover -s examples/train_compare/tests -p "test_*.py"
```

`ctest` ends with `100% tests passed, 0 tests failed out of 27`, the second command (the
Python unit tests alone, without a build) with `OK (skipped=6)`.

| CTest | Content |
| --- | --- |
| `edgeist_train_compare_device_tests` | the device module in C++: number formatting against `printf`, the log checksum, the readers of `dataset.bin` and `recipe.bin` with files packed by hand, what they refuse, complete runs of `run_case()` for a `Linear` model, an LSTM and a GRU (trained layers, state and BPTT cache in the log for several windows and for head training), for an int8 model with a frozen first layer that is trained from 8-bit samples (the logged outputs against `inference_u8` called by the test, the head logged as it is stored), and its error paths |
| `edgeist_train_compare_python_tests` | `tests/test_*.py`: the numpy training reference (losses, gradients of the classifier and full and truncated BPTT of LSTM and GRU against finite differences, forward against the exporter's reference executor, optimizers and gradient clipping against hand-written updates, whole trainings, the sensitivity check), the file formats, the export, the log parser and the comparison on logs written in Python, `capture_log.py` against a pseudo-terminal, the int8 export and simulation (`test_int8.py`: the rehearsal and the scales of the classifier, the forward pass against the exporter's reference executor, the rounding helpers, the training against plain loops written out in the test, the result file, the scripts and the comparison of int8 results), the trace equivalence of the PyTorch modules; six tests need PyTorch and skip themselves without it |
| `edgeist_train_compare_flow_mobilenet_v1`, `_v2`, `_momentum`, `_adam` | the commands of section 3 for small cases (`tests/run_flow.py`): export with the planner, the device program with exactly the arena it asked for, PC training, comparison within the default tolerances. V2 with a shuffled order, momentum with `mse` and a micro-batch of 4, Adam with `sigmoid_bce` |
| `edgeist_train_compare_flow_mobilenet_v3` | the same for a small MobileNetV3-Small (width 0.125, 32x32): squeeze-and-excitation with `Mul` layers, fused HardSwish in front of the trained classifier |
| `..._mobilenet_v1_5nodes`, `_v2_5nodes`, `_v3_5nodes`, `_lstm_stack_5nodes`, `_gru_stack_5nodes` | the device program as an in-process cluster of five nodes (`--nodes 5`, `run_flow.py --nodes`): the MobileNets with frozen features and the trained classifier on the last node, three stacked recurrent layers and a hidden `Linear` trained over all five nodes with Adam |
| `edgeist_train_compare_flow_lstm`, `_gru` | the same for small recurrent cases: back-propagation through the whole sequence, with a clip value that acts in a part of the steps (the flow checks that it does) |
| `..._lstm_unclipped`, `_gru_unclipped` | the whole sequence, without clipping |
| `..._lstm_head`, `_gru_head` | head training on the frozen recurrent layer |
| `..._lstm_truncated_clipped`, `_gru_truncated_clipped` | a window of 4 of 8 steps, clipping, Adam |
| `..._lstm_truncated_momentum`, `_gru_last_step` | a window of 3 with momentum; a window of 1 with `mse` |
| `..._mobilenet_int8`, `_int8_v2`, `_int8_momentum`, `_int8_adam`, `_int8_clipped` | the commands of section 6 for small int8 cases: export with the rehearsal, the device program with `train_sample_u8` and `inference_u8` in exactly the arena it asked for, the int8 simulation and the fp32 training on the PC, comparison with identical int8 weights. V2 with a shuffled order, momentum with `mse` (compared exactly), Adam with `sigmoid_bce`, and a recipe in which the clipping acts |

The tests are registered when numpy can be imported. In the `inference-only` preset the
device program evaluates only; the flows then check that `compare.py` notices this and
compare the evaluation before training (`--inference-only`), for an int8 case the
outputs of `inference_u8`. The recurrent flows are small
(hidden size 8, 8 time steps, 20 optimizer steps) and far from the regime of section 10.3;
their differences are one or two units in the last place.

## 13. Limits and open points

- **Nothing here has run with PyTorch** (section 1). The first thing to do with PyTorch is
  `tests/test_torch.py`. The boards (section 14) gave differences of the size of section
  10.2.
- **A cluster of partition images cannot repair a node** (section 14.4): the parameters of a
  node exist on that node only. The device program commits no checkpoint, so this does not
  concern the comparison; an application that commits keeps its own backup of the trained
  parameters, or a coordinator with the complete images (`doc/distributed_protocol.md`).
- **The budgets of the boards are measurements** (section 14.4): the flash and RAM that a
  board has for a node were measured with the firmware of 2026-11-20 and leave 16 KiB of flash
  and 4 KiB of RAM as margin. Another firmware needs other numbers in the lab file.
- **LSTM trainings can amplify rounding** (section 10.3). The default recipe is chosen so
  that the default case compares tightly, also with other seeds (six were tried); more
  steps, another window or another optimizer can leave that regime.
  `train_pc.py --sensitivity` says so before the device is involved.
- **Classification from the last step, independent sequences.** An output per time step
  and a state that is kept across samples (`RecurrentStateMode::KeepAcrossCalls`) are
  supported by the runtime ([`doc/recurrent_layers.md`](../../doc/recurrent_layers.md)) but
  not by this workflow. Stacked layers are (`--num-layers`); a stack is trained through the
  whole sequence.
- **int8 trains the classifier only, and only of a MobileNet.** The runtime trains
  `Linear` layers in int8; convolutions stay as exported, and LSTM and GRU layers are not
  quantised at all, so `--data-type int8` is refused for them.
- **The scales of an int8 classifier never adapt.** They are fixed at the export from a
  rehearsal of the recipe in fp32 on the PC (section 6.1), which needs the training data
  and the recipe at export time. A device that trains on data the PC has not seen keeps
  those scales: a weight that should leave its range stays at the limit (`train_pc.py`
  counts them), and an output outside the output range is cut off. One scale per output
  channel for the weights and one scale and zero point per tensor for the activations are
  what the runtime has.
- **The int8 simulation is exact except for `exp` and `log`** (section 6.2): with
  `softmax_cross_entropy` or `sigmoid_bce` the runtime's functions can differ from numpy's in
  the last bit, and such a difference can in principle change one rounding. It did not in any
  case measured on the host, and the board computes the host's bits. Adam's bias correction is
  simulated as the runtime forms it.
- **PyTorch has no counterpart of the int8 training** (section 6.5): its backend trains
  int8 cases in fp32, as the reference beside the device.
- **In head training the forward pass decides the memory**: two activation buffers of the
  largest tensor (32768 of 36136 bytes for the default MobileNet in fp32). The device
  program adds a float32 input buffer in fp32 (12288 bytes); an application that has its
  input as float32 already would not need it.
- **No shorter last batch**: section 9.3. Recipes of this workflow cannot express one.
- The models are small on purpose. Larger inputs or widths are options of
  `export_case.py`; the planner says what they need.

## 14. Distributed: several boards, one comparison

The same case can be trained by a cluster: the layers are divided over N nodes (node 0, the
coordinator, holds the data set and the recipe), every sample goes along the chain, the
gradient comes back, and the coordinator writes the same log as a single device. The
comparison with the PC is unchanged. Every node holds the **partition image** of its own
layers ([`doc/file_format.md`](../../doc/file_format.md), section 3.3): the headers of all
layers, the parameters of its own and, as trainable image, the window of its layers in the
complete trainable image. A model can therefore be larger than any one board (section 14.4).

### 14.1 On the host

```bash
build/host-release/examples/train_compare/edgeist-train-compare --case <case> --cuts
python3 examples/train_compare/split_case.py --case <case> --nodes 5
build/host-release/examples/train_compare/edgeist-train-compare --case <case> --node-images <case>/nodes --log <case>/cluster.log
python3 examples/train_compare/compare.py --case <case> --device <case>/cluster.log
```

`--cuts` lists where the model may be split (never inside a skip connection or a
squeeze-and-excitation block). `split_case.py` writes the partition images of the nodes into
`<case>/nodes` (`node<k>/model.hex`, `node<k>/model_trainable.hex` and `partitions.json`, which
describes the division) and checks that together they give the complete images back. The
division:

| `split_case.py` | Division |
| --- | --- |
| `--nodes N` | the layers divided evenly over the valid cuts (as `edgeist-train-compare --nodes N` does it) |
| `--split a,b,...` | first layer of node 1, 2, ... |
| `--budgets b0,b1,...` | the division in which the fullest node is least full: `b<k>` is the flash node `k` has for the files of the case (its images and the recipe; on node 0 also the data set) |
| `--budgets ... --ram-budgets r0,r1,... --planner <edgeist-train-compare>` | the same, counting RAM as well: `r<k>` is the RAM node `k` has for its arena, its trainable image and the heap of the runtime's tables (about 300 bytes per layer); the device program plans the arena of every possible layer range (`--plan-ranges`) |

`--node-images <dir>` runs an in-process cluster (`LoopbackHub`, the workers on threads) in
which every node holds its partition image; the partition table is the one of the images.
`--nodes N` (with `--split a,b,...`, or the layers divided evenly) does the same with images
that the program cuts itself (`write_partition_image`, byte for byte the images of
`split_case.py`; `--write-node-images <dir>` writes them). Either way it prints every node's
layers, arena peak and image sizes: what that node needs on a board. The coordinator writes
the trained parameters of the other nodes into its log by reading them from the nodes that
trained them (`Coordinator::read_trainable`), piece by piece.

### 14.2 On the boards

Every node gets a firmware of its own, built from the same case and peer list:

```bash
P="10.42.1.37:47000;10.42.1.34:47000;10.42.1.39:47000;10.42.1.38:47000;10.42.1.40:47000"
cmake --preset nucleo-h563zi-release -B build/tc/node0 -DEDGEIST_BOARD_APP=train_compare \
    -DEDGEIST_BOARD_CASE_DIR=<case> "-DEDGEIST_BOARD_PEERS=$P" -DEDGEIST_BOARD_NODE_INDEX=0 \
    -DEDGEIST_BOARD_ARENA_BYTES=82944 -DEDGEIST_BOARD_GATEWAY=10.42.1.254
# nodes 1 to 4 likewise with their preset, index and arena; workers embed no data set
```

When `<case>/nodes/partitions.json` exists (`split_case.py`; another directory:
`-DEDGEIST_BOARD_NODE_IMAGES=<dir>`), a node embeds the partition image of its own layers,
`nodes/node<k>/`, instead of the complete images, and the split is the one of the images (an
`EDGEIST_BOARD_SPLIT` that differs from it is an error, and so are images of another model or
of another number of nodes). The configure step says what it embeds:
`Edgeist: node 2 embeds the partition image of layers [54, 59): 76472 of the 1587192 bytes of
the complete model image`. Without partition images every node embeds the complete images, as
before. A node needs a numeric `EDGEIST_BOARD_ARENA_BYTES`: the peak the host printed for it,
plus a margin. Flash the workers first and the coordinator last, while `capture_log.py`
records its console; the coordinator waits for all workers (`Cluster: connected`), runs the
case and writes the log.

`cluster_test.py` does all of this for one scenario, end to end:

```bash
python3 examples/train_compare/cluster_test.py --list
python3 examples/train_compare/cluster_test.py --scenario mobilenet_v3
python3 examples/train_compare/cluster_test.py --scenario all --lab examples/train_compare/lab_5boards.json
```

1. export and PC training (numpy reference);
2. the boards and the division: the coordinator stays node 0; the boards that take part are
   chosen (below), ordered and the layers divided so that the fullest board is least full, in
   flash and in RAM (`case_budget` and `ram_budget` of every board, `train_compare/nodes.py`;
   up to eight boards every order is tried, with more a local search orders them); the
   partition images go to `<case>/nodes`;
3. the device program on the host, on one device and on an in-process cluster of these
   partition images, both compared with the PC; the arena of every node is the measured peak
   plus 15 % and 2 KiB;
4. one firmware per board, with the partition image of its node (one build directory per
   board, `build/cluster_tests/builds/<name>`, built again incrementally for every scenario);
   a board whose node does not link after all is left out and the division made again;
5. flashing: the coordinator's board first gets its default firmware (a coordinator of an
   earlier cluster that still waits for its workers answers the new ones with the hello of
   another cluster, and a node refused that way gives up for good), then the workers in the
   order of their index, then the coordinator with its console captured; comparison;
6. `build/cluster_tests/<scenario>/result.json` and, for all scenarios of a call,
   `build/cluster_tests/summary.md` (`--work-dir` puts them elsewhere).

After the last scenario every board that ran a node gets its default firmware back
(`--keep`: the nodes of the last scenario stay; the NUCLEO-N657X0-Q ran in RAM, its own
firmware starts again in flash boot).

Which boards take part: a board that cannot hold even the smallest part of the model (flash
or RAM) is left out, and so are boards beyond the number of parts the model can be divided
into (the stacked LSTM has six); when no division fits, boards are left out one by one,
boards with a display (`"monitor": true`) first, then the smallest (RAM, then flash). The summary
names them (column *Ausgelassen*, `left_out` in `result.json`). `--all-boards` makes that an
error, displays excepted. A display without a node runs its default firmware; another board
left out that still runs a node of an earlier scenario gets its default firmware back, so that
no stale node knocks at the new cluster.

`--build-only` stops after the builds: every node is linked for its board (the linker says
whether it fits, `result.json` lists the memory regions of every node), and no board is
flashed and no status line sent.

Before the first scenario the script checks the fixed addresses of the lab file
(`boards/common/tools/net_addresses.py`, at most 15 s): it pings each one and reads the kernel's
neighbour table until the entry has settled, and stops when another device answers on an
address (`address conflict: 10.42.1.37 (nucleo-h563zi) is taken by another device (MAC ...)`),
naming addresses nobody answers on. An address the board itself or another board of the lab
holds is no conflict (the boards announce their MAC addresses). Two devices on one address
otherwise show up much later, as a scenario that starts and then loses its frames (2026-11-23:
the DHCP server of the lab network had given three of the earlier fixed addresses to other
devices). `--no-address-check` skips it; the Raspberry Pi keeps its DHCP lease and is not
checked.

Every phase is sent as a status line to UDP port 7010, and the coordinator adds its own lines
(connected cluster, steps, loss, accuracy, errors): the dashboards list them. Until 2026-11-25
the MCBSTM32F200 and the Heltec WiFi Kit 8 showed these lines on their displays; since then a
display shows the class a model reports and nothing else (`boards/mcbstm32f200/README.md`,
"Display").

The lab file names the boards, the first one is the coordinator. Per board: `name`, `board`
(its directory under `boards/`; `preset`, the older name, works as well), `ip`, `flash` (how
it is built and flashed, table below), the serial number of its probe (`serial`), `console`
(its serial port; a pattern like `/dev/serial/by-id/*000000D1*` is allowed), and optionally
`case_budget`, `ram_budget` (else the defaults of `cluster_test.py` for the board),
`gateway`, `netmask`, `monitor`, `default_build` (the build directory of its default
firmware, if not `build/<board>-release` or, on an ESP board, `build/<board>`), and on an ESP
board `mac`, the MAC address of its chip: before flashing, the script asks the chip on the
console port with esptool (which resets it) and, if another board answers, the other ports of
the same USB kind. With `usb_path` (a `/dev/serial/by-path` name: the USB socket the board is
plugged into) it asks that port first, and no other chip is reset while the board stays in its
socket. Two USB-UARTs without a serial number share one `/dev/serial/by-id` name that leads to
the one plugged in last; in the lab the SparkFun Thing Plus and the lab bridge
(`boards/esp32-poe-iso`) both have a CH340, and the Thing Plus's `usb_path` keeps the script
from resetting the bridge.

The serial numbers, the names of the serial ports and the MAC addresses in the lab files of this
directory are placeholders. Each of them identifies one piece of hardware, and those of the lab
these files were written in are not published. A lab keeps its own beside the lab files, in
`lab.local.json`, which Git ignores:

```json
{"boards": {"h563": {"serial": "...", "console": "/dev/serial/by-id/usb-STMicroelectronics_STLINK-V3_...-if02"},
            "c6":   {"mac": "..."}}}
```

Every tool that takes a lab file (`cluster_test.py`, the showcase, the gesture showcase, the three
dashboards, `net_addresses.py`) reads it with these fields laid over the boards of the same name
(`boards/common/tools/lab_file.py`; called with a lab file it prints what a tool reads).
`lab.local.json.example` holds the fields of the shipped lab files to start from. Without a
`lab.local.json` a tool flashes through the probe that a placeholder names, and no probe answers
to it; listing, checking and `--build-only` need none.

| `flash` | Boards | Build, flash |
| --- | --- | --- |
| `openocd-stlink-dap`, `openocd-stlink` | NUCLEO-H563ZI, NUCLEO-F767ZI | CMake preset; ST's OpenOCD (`target`, `serial`) |
| `n6-load` | NUCLEO-N657X0-Q | CMake preset; loaded into RAM in development boot (`tools/n6_load.sh`) |
| `mcxn`, `mcb` | FRDM-MCXN947, MCBSTM32F200 | CMake preset; pyOCD, OpenOCD |
| `psoc` | PSOC Edge E84 AI Kit (WLAN) | CMake preset; starter and firmware into the QSPI flash (`tools/flash.sh`, KitProg3 `serial`) |
| `esp-idf` | ESP32 Thing Plus, LOLIN32, D1 Mini ESP32, CodeCell C6 (WLAN) | `tools/idf.sh ... build`, `tools/idf.sh -p <console> flash` |
| `esp8266` | Heltec WiFi Kit 8 (WLAN) | `tools/sdk.sh ... build`, `tools/sdk.sh -p <console> flash` |
| `pi` | Raspberry Pi Zero W (WLAN, Linux) | CMake preset; the program into `~/edgeist-cluster` over SSH (`host`), started in the background with a storage file of its own; the default firmware in `~/edgeist` stays |
| `bouffalo` | Sipeed M0S Dock (WLAN) | CMake preset; `tools/flash.py` writes `<firmware>.flash.bin` through the chip's boot ROM over its own USB, without a key or a probe (it finds the port by its USB ID) |

The coordinator needs a console the script can read without resetting the chip: an ST-LINK,
the MCU-Link, the KitProg3, or the Raspberry Pi over SSH; not an ESP board, whose serial port
resets the chip when it is opened, and not the Sipeed M0S Dock, whose console is the chip's own
USB and is gone while it is flashed. The NUCLEO-N657X0-Q is loaded into RAM in development
boot. `--skip <name>` leaves a board of the lab file out of the whole call.

### 14.3 Scenarios and results

The scenarios of `cluster_test.py`, run on 2026-11-19 on the five boards of the lab
(NUCLEO-H563ZI coordinator; NUCLEO-F767ZI, NUCLEO-N657X0-Q, FRDM-MCXN947 and MCBSTM32F200;
one switch). These runs were made before partition images existed: every node held the
complete images, and the nodes were in the order of the lab file with the layers divided
evenly. The last row, `partitioned`, ran on 2026-11-20 with partition images and the boards
ordered for them (section 14.4).

| Scenario | Model | Parameters | Model image | Nodes: layers | PC local | PC distributed | Boards | Loss difference per step | Inference / training per sample |
| --- | --- | ---: | ---: | --- | --- | --- | --- | ---: | --- |
| `mobilenet_v1` | MobileNetV1 width 0.25, input 3x32x32, Linear(64 -> 10) | 10,778 | 40,336 B | h563 [0,2), f767 [2,5), n657 [5,8), mcxn [8,11), mcb [11,14) | PASS | PASS | PASS | 4.8e-07 | 40 ms / 42 ms |
| `mobilenet_v2` | MobileNetV2 width 0.25, input 3x32x32, Linear(64 -> 10) | 9,994 | 37,168 B | h563 [0,4), f767 [4,7), n657 [7,13), mcxn [13,18), mcb [18,22) | PASS | PASS | PASS | 9.5e-07 | 53 ms / 55 ms |
| `mobilenet_v3` | MobileNetV3-Small width 0.25, input 3x32x32, Linear(144 -> 256) + HardSwish, Linear(256 -> 10) | 111,524 | 436,168 B | h563 [0,16), f767 [16,29), n657 [29,44), mcxn [44,67), mcb [67,80) | PASS | PASS | PASS | 4.2e-05 | 80 ms / 87 ms |
| `lstm` | LSTM(4 -> 16) x3 over 16 steps, 1x Linear(16 -> 16) + ReLU, Linear(16 -> 4) on the last step | 6,100 | 468 B | h563 [0,1), f767 [1,2), n657 [2,3), mcxn [3,4), mcb [4,6) | PASS | PASS | PASS | 3.2e-06 | 8 ms / 18 ms |
| `gru` | GRU(4 -> 16) x3 over 16 steps, 1x Linear(16 -> 16) + ReLU, Linear(16 -> 4) on the last step | 4,660 | 468 B | h563 [0,1), f767 [1,2), n657 [2,3), mcxn [3,4), mcb [4,6) | PASS | PASS | PASS | 1.8e-07 | 6 ms / 14 ms |
| `largest_5` | MobileNetV3-Small width 0.285, input 3x32x32, Linear(164 -> 292) + HardSwish, Linear(292 -> 10) | 140,946 | 551,580 B | h563 [0,16), f767 [16,29), n657 [29,44), mcxn [44,67), mcb [67,80) | PASS | PASS | PASS | 6.6e-06 | 100 ms / 108 ms |
| `largest` | MobileNetV3-Small width 0.35, input 3x32x32, Linear(202 -> 358) + HardSwish, Linear(358 -> 10) | 206,803 | 810,764 B | h563 [0,20), f767 [20,39), n657 [39,59), mcxn [59,80) | PASS | PASS | PASS | 7.2e-06 | 34 ms / 36 ms |
| `partitioned` | MobileNetV3-Small width 0.5, input 3x32x32, Linear(288 -> 512) + HardSwish, Linear(512 -> 10) | 403,354 | 1,587,192 B; every board holds its partition image | h563 [0,1), n657 [1,54), mcb [54,59), mcxn [59,76), f767 [76,80) | PASS | PASS | PASS | 2.7e-05 | 61 ms / 62 ms |

- **PC local**: the device program on the host, one device; **PC distributed**: the same on
  an in-process cluster of the boards' nodes; **Boards**: the boards of the *Nodes* column.
  All three are compared with the numpy training on the PC (`compare.py`, default
  tolerances). *Loss difference per step*: the largest absolute difference of the loss of
  a step between the boards and the PC. Times per sample as the coordinator measured them
  (evaluation / training), for the whole cluster.
- `largest` is too large for the MCBSTM32F200: it ran on the other four boards while the
  MCB showed the status. `largest_5` is the largest MobileNetV3-Small with the MCB as a node
  (section 14.4). Their recipes: learning rate 0.05 (`largest`), 0.02 (`largest_5`: with
  0.05 its classifier overshoots and the run amplifies rounding until PC and device differ).
- The stacked LSTM and GRU train every layer, one layer per board, with the gradient
  crossing all four links; the MobileNets train their classifier on the last node behind
  frozen features that all nodes compute.
- The same MobileNetV3-Small case on a single NUCLEO-H563ZI: PASS, 19.7 ms per sample for
  inference and 20.5 ms for training. The cluster is slower: the MCBSTM32F200 has no FPU, and
  every sample crosses four TCP links. Distributing divides memory (activations), not time.

### 14.4 The largest model

Until 2026-11-19 every node held the **complete model image** and the complete trainable
image: the distributed runtime divided the computation and the activations, not the
parameters, and the smallest board of a cluster decided how large a model could be. For a
MobileNetV3-Small with its classifier retrained (fp32, input 32x32, ten classes) that was:

| Cluster | Limit | Largest width | Parameters | Model image |
| --- | --- | --- | --- | --- |
| all five boards | MCBSTM32F200: 768 KiB flash, about 200 KiB of it firmware | 0.285 (0.29 overflows by 1.8 KB) | 140,946 | 551,580 bytes (97 % of its flash used) |
| four boards, the MCBSTM32F200 shows the status | NUCLEO-N657X0-Q: 1 MiB code RAM for firmware and model | 0.35 (the next width step needs 12 KB more) | 206,803 | 810,764 bytes (99.4 % of the region) |

With **partition images** every node holds the parameters of its own layers only
([`doc/file_format.md`](../../doc/file_format.md), section 3.3): the model image of a node is
the headers of all layers (about 7 KB for MobileNetV3-Small) and the frozen blocks of its own
layers, its trainable image the window of its layers. The sum of the boards decides, not the
smallest one, as far as the layers can be divided: one layer is never divided, and the
largest one has to fit the board that gets it.

The scenario `partitioned` of `cluster_test.py` is a MobileNetV3-Small of **width 0.5**:
403,354 parameters, a model image of 1,587,192 bytes (1.59 MB) and a trainable image of 20,520
bytes (the classifier). No board of the lab holds it; its largest layer alone, the frozen
`pre_classifier` (Linear 288 -> 512), is 591,944 bytes. Divided with the budgets of the lab
file (`split_case.py`; `cluster_test.py` orders the boards):

| Node | Board | Layers | Model image | Trainable image | Flash of the firmware | RAM of the firmware |
| ---: | --- | --- | ---: | ---: | --- | --- |
| 0 | NUCLEO-H563ZI (coordinator, also the data set) | [0, 1) | 7,336 B | 0 B | 822,392 of 1,900,544 B (43 %) | 204,376 of 655,360 B |
| 1 | NUCLEO-N657X0-Q | [1, 54) | 249,544 B | 0 B | 470,608 of 1,048,576 B code RAM (45 %) | 151,960 of 917,504 B |
| 2 | MCBSTM32F200 | [54, 59) | 76,472 B | 0 B | 281,868 of 786,432 B (36 %) | 66,344 of 131,072 B |
| 3 | FRDM-MCXN947 | [59, 76) | 681,320 B | 0 B | 891,448 of 1,966,080 B (45 %) | 106,648 of 409,600 B |
| 4 | NUCLEO-F767ZI | [76, 80) | 598,312 B | 20,520 B | 821,312 of 1,572,864 B (52 %) | 165,176 of 507,904 B |

On the host (`edgeist-train-compare --node-images`, five in-process nodes with these images)
the run is bit-identical to one device with the complete images (losses, outputs, trained
parameters) and PASS against the PC: loss per step within 2.7e-05 of the PC, 10 -> 20 of 64
evaluation samples right, as on the PC.

On the five boards of the lab (2026-11-20, `cluster_test.py --scenario partitioned`, the
firmware of the table): **PASS**, and bit-identical to the host. Every `@tc` line of the
coordinator's log (the 64 step losses, the 128 outputs, the trained parameters, the CRC
`e610707d` of the trainable image) equals the log of the in-process cluster and, apart from
the lines on memory and on the cluster, the log of one device with the complete images.
The cluster needs 60.8 ms per sample for inference and 62.2 ms for training.

Why this order: the node with the last layer trains the classifier, so it holds the trainable
image (20 KB), the gradients (20 KB) and their buffers. On the MCBSTM32F200, which has 128 KiB
of RAM, that leaves too little heap for the runtime's tables of 80 layers (about 24 KB), so
the division puts the MCB in the middle, where it computes five frozen layers. The budgets in
the lab file (`case_budget`: flash for the files of a case; `ram_budget`: RAM for arena,
trainable image and heap) were measured with the train_compare firmware of 2026-11-20 and
leave 16 KiB of flash and 4 KiB of RAM as margin.

What a cluster of partition images gives up: no node holds the parameters of another one,
so a node whose checkpoints are lost cannot be repaired from the others
(`doc/distributed_protocol.md`, "Partition images"). The device program commits no
checkpoint, so the comparison is not concerned.

### 14.5 Ethernet and WLAN boards in one cluster

`lab_mixed.json` puts every board of the lab into one cluster: the five Ethernet boards, the
PSOC Edge E84 AI Kit, the four ESP32 boards, the Raspberry Pi Zero W, the Heltec WiFi Kit 8 and
the Sipeed M0S Dock, thirteen boards with the NUCLEO-H563ZI as coordinator. A cluster of them has
eleven nodes at most: the Heltec and the Sipeed can only be in a cluster of up to eight (see
*Connections* below).

```bash
L=examples/train_compare/lab_mixed.json
python3 examples/train_compare/cluster_test.py --lab $L --scenario mobilenet_v1 --build-only
python3 examples/train_compare/cluster_test.py --lab $L --scenario mobilenet_v1
python3 examples/train_compare/cluster_test.py --lab $L --scenario all
python3 examples/train_compare/cluster_test.py --lab $L --skip heltec --scenario lstm
```

**One network.** The nodes connect to each other by TCP, each at the address of its entry, so
all of them must be in one IP network, with no NAT between the Ethernet and the WLAN part:
either the switch of the Ethernet boards on a LAN port of the WLAN router (which bridges its
LAN and its WLAN), or the WLAN router as an access point on the switch. In the lab
the access point is the lab bridge on the switch, which joins its WLAN `edgeist-lab` and the
Ethernet at layer 2 ([`boards/esp32-poe-iso`](../../boards/esp32-poe-iso/README.md)). The lab
file uses 10.42.1.0/24, the Ethernet network of section 14.3 (gateway .254), with the addresses
.240 to .251 (the Ethernet boards those of `lab_5boards.json`). The router's DHCP hands out the
whole range: on 2026-11-23 nobody answered on .238 to .252 (another device did on .207, one of
the earlier .201 to .213), and the script checks the addresses before it flashes. `--subnet`
and `--gateway` move every address into the network of a WLAN router instead (for example
`--subnet 192.168.178 --gateway 192.168.178.1`; the host numbers stay, outside the DHCP range
of a FRITZ!Box, .20 to .200 by default). The WLAN boards join the WLAN of
`boards/common/wlan_credentials.cmake` and set the address of their entry, without DHCP; the
Raspberry Pi keeps its DHCP lease, which `"ip": "auto"` asks over SSH (`edgeist-pi0w.local`)
when the script starts. This PC flashes every board over USB; it must be in the same network
for the status lines and for the SSH connection to the Pi.

**The boards and their budgets** (flash for the files of a node, RAM for its arena, trainable
image and tables; the defaults of `cluster_test.py`, which a lab file may override with
`case_budget`, `ram_budget` and `max_nodes`):

| Name | Board | Address | Link | `flash` | Flash for a node (B) | RAM, node alone (B) | RAM less per other node (B) | Nodes at most |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| `h563` | NUCLEO-H563ZI, coordinator | .240 | Ethernet | `openocd-stlink-dap` | 1,667,484 | 570,232 | 6,004 | 16 |
| `f767` | NUCLEO-F767ZI | .241 | Ethernet | `openocd-stlink` | 1,360,748 | 440,520 | 6,004 | 16 |
| `n657` | NUCLEO-N657X0-Q | .242 | Ethernet | `n6-load` | 817,852 | 850,128 | 6,004 | 16 |
| `mcxn` | FRDM-MCXN947 | .243 | Ethernet | `mcxn` | 1,746,124 | 350,520 | 6,004 | 16 |
| `psoc` | PSOC Edge E84 AI Kit | .245 | WLAN | `psoc` | 45,525,040 | 3,522,940 | 6,004 | 16 |
| `thingplus` | SparkFun Thing Plus ESP32 | .246 | WLAN | `esp-idf` | 2,107,584 | 126,000 | - | 16 |
| `lolin32` | Wemos LOLIN32 | .247 | WLAN | `esp-idf` | 2,055,056 | 126,000 | - | 16 |
| `d1mini` | D1 Mini ESP32 | .248 | WLAN | `esp-idf` | 2,055,056 | 126,000 | - | 16 |
| `c6` | Microbots CodeCell C6 | .249 | WLAN | `esp-idf` | 1,957,136 | 196,000 | - | 16 |
| `pi` | Raspberry Pi Zero W | DHCP | WLAN | `pi` | 64,000,000 | 64,000,000 | - | 16 |
| `mcb` | MCBSTM32F200, display | .244 | Ethernet | `mcb` | 571,344 | 83,200 | 3,084 | 16 |
| `heltec` | Heltec WiFi Kit 8, display | .250 | WLAN | `esp8266` | 51,872 | 12,000 | - | 8 |
| `m0s` | Sipeed M0S Dock | .251 | WLAN | `bouffalo` | 1,959,016 | 150,220 | 512 | 8 |

The budgets of the WLAN boards were measured on 2026-11-23 with the nodes of MobileNetV1:
the app partition of an ESP board minus its train_compare node (about 1.01 MB on the ESP32
boards, 1.17 MB on the C6, 784 KB of the 832 KB on the ESP8266), minus 16 KiB; the 44 MiB of
QSPI flash of the PSOC's firmware minus 596 KB of code (with its HyperRAM driver). RAM: the
PSOC keeps 1 MiB of its SoCMEM for WLAN and IP stack (663 KB of the 5 MiB are code and static
data); the ESP32 boards keep what `boards/common/tools/distribute_model.py` leaves them
(130,000 and 200,000 bytes for arena and weights, here minus 4 KiB; the static part links: 66 KB
of the 181 KB of static DRAM of an ESP32 node with an arena of 23 KB); the ESP8266 12 KB (its
node firmware has 19 KB less static data than its default firmware, which runs with 12 KB free).
The Raspberry Pi's figures are a limit of the script: its program is a file, and it has 512 MB.
The Sipeed M0S Dock's were measured on 2026-11-23 with a MobileNetV1 node (node 1 of 2) with
WLAN: its 3 MiB − 4 KiB of firmware flash minus 1,166,232 bytes of code, minus 16 KiB; its OCRAM
heap of that node (157,152 bytes) plus the node's arena and weights, minus the 54,588 bytes the WLAN,
lwIP, mbedTLS and the services took from the heap at most (on the board, after a WPA3 join and 1 MB
of TCP echo), minus 4 KiB. Code and heap are those of the board's build since that day (-O2, its own
and the vendor's C code with -mstrict-align, its flash in quad I/O at 80 MHz with that code in RAM,
its C++ constructors run, which take no heap, and it says why it started); at -Os, where the WLAN's
heap was measured, the node had 1,044,856 bytes of code and 2,032 bytes more heap. Its TCP windows,
buffers and connections are in the WRAM; a socket takes
about 432 bytes of OCRAM (a mailbox and a semaphore, by the code: 512 per other node), and its 16
sockets allow 8 nodes. It has built as a node (the control dashboard's *Build only*), but a cluster
with it and its static address have not run on the board yet.

**Connections.** Every node holds a TCP connection to every other node. On lwIP (the Ethernet
boards and the PSOC) each one costs RAM: the receive window of the `lwip_tcp` transport (5,840
bytes; 2,920 on the MCB, which sets `TCP_WND`) and a connection of lwIP (164 bytes). So a node
has less RAM for its part in a larger cluster: with twelve nodes the H563 has 504,188 bytes, the
MCB 49,276 (with five: 546,216 and 70,864, the figures of section 14.4). lwIP also had a fixed
limit of ten connections (`MEMP_NUM_TCP_PCB`, `boards/common/network/lwip/port/lwipopts.h`):
too few above seven nodes, where every connection is taken and lwIP may close a live one to
make room. `EdgeistFirmware.cmake` now gives a node of a larger cluster nodes + 3 (14 with
eleven nodes, 2,299 bytes). On the ESP boards the windows are buffers of the IP stack. The
ESP8266 RTOS SDK allows 16 sockets at most, and the network services of a node take up to seven
of them besides the cluster's listener and its connections: the Heltec can be in a cluster of
eight nodes at most, and the script leaves it out of larger ones. So with the Sipeed M0S Dock:
its lwIP keeps 16 sockets (`MEMP_NUM_NETCONN`), of which its services take up to eight; its TCP
connections are sized like those of the other lwIP boards, in its WRAM
(`boards/sipeed-m0s-dock/drivers/bouffalo_wlan.cmake`). The ESP32 boards (24 sockets,
16 TCP connections) and the Raspberry Pi can be in a cluster of 16, the most
`edgeist-train-compare` runs.

**Built for the boards (2026-11-23).** With `--build-only` every node of these scenarios links
for its board, and the in-process cluster of the same partition images is PASS against the PC,
like one device:

| Scenario | Nodes: layers | Left out |
| --- | --- | --- |
| `mobilenet_v1` | h563 [0,1), n657 [1,2), pi [2,3), psoc [3,4), f767 [4,8), lolin32 [8,9), mcxn [9,10), c6 [10,11), d1mini [11,12), mcb [12,13), thingplus [13,14): eleven nodes | heltec (eight nodes at most) |
| `lstm` | h563 [0,1), pi [1,2), psoc [2,3), n657 [3,4), mcxn [4,5), f767 [5,6) | heltec (eight nodes at most); six layers, six parts: mcb (display), d1mini, lolin32, thingplus, c6 (smallest RAM) |
| `partitioned` | h563 [0,1), pi [1,20), lolin32 [20,21), f767 [21,37), thingplus [37,44), mcxn [44,52), n657 [52,54), d1mini [54,58), mcb [58,59), c6 [59,67), psoc [67,80): eleven nodes, the PSOC with the classifier and the 592 KB `pre_classifier` | heltec (eight nodes at most; its RAM would not hold even the smallest part) |
| `mobilenet_v3` | h563 [0,1), psoc [1,37), c6 [37,38), f767 [38,43), mcxn [43,44), n657 [44,54), thingplus [54,58), mcb [58,59), lolin32 [59,67), d1mini [67,75), pi [75,80): eleven nodes | heltec (eight nodes at most) |

The table is from before the Sipeed M0S Dock was in the lab file; it is left out of clusters of
more than eight nodes like the Heltec.
The division of eleven or twelve nodes takes about a second (local search, section 14.2), the
builds of all twelve boards about five minutes the first time and some seconds per board after
that.
On the five boards of `lab_5boards.json` the division is the one of section 14.4.

**On the boards (2026-11-23):** first the Ethernet part. MobileNetV1 with this script on
NUCLEO-H563ZI (coordinator), NUCLEO-N657X0-Q, FRDM-MCXN947 and NUCLEO-F767ZI
(`lab_5boards.json --skip mcb`; the MCB had no power at the time): **PASS**, loss per step
within 4.8e-07 of the PC, as on 2026-11-19; afterwards every board had its default firmware
again. The first try hung with `Cluster: waiting for 3 other board(s)`: after a power-on the
H563 still ran the coordinator of the five-node cluster of 2026-11-20 from its flash, which
waited for its workers and answered the new workers with the hello of five nodes; each of them
stopped with *peer was configured with a different node count*, before the new coordinator was
flashed. Since then the coordinator's board gets its default firmware before the workers are
flashed (step 5 of section 14.2).

**Ethernet and WLAN in one cluster (2026-11-23, 15:54 to 16:03):** `lab_mixed.json` with the
NUCLEO-H563ZI (coordinator), the NUCLEO-F767ZI and the FRDM-MCXN947 on the switch and the PSOC
Edge E84 AI Kit, the SparkFun Thing Plus and the LOLIN32 in the WLAN `edgeist-lab` of the lab
bridge (`--skip n657,mcb,d1mini,c6,pi,heltec,m0s`: in flash boot, not connected or busy that
hour). MobileNetV1, h563 [0,1), psoc [1,8), f767 [8,9), mcxn [9,12), thingplus [12,13),
lolin32 [13,14): **PASS**, loss per step within 4.8e-07 of the PC, 54 s from the coordinator's
start to the result. The LSTM, one layer per board in the same order: **PASS**, within 3.9e-06,
48 s. With the builds, the flashing and the default firmware afterwards the run took 8.5 minutes
(`build/cluster_tests_mixed/lab_run_2026-11-23.log`). While the boards were flashed, the MAC
check of the Thing Plus restarted the bridge: its `/dev/serial/by-id` name led to the bridge's
CH340, and `esptool read-mac` resets the chip it asks. The WLAN boards were back in
`edgeist-lab` before the run started. Since then the lab file names the Thing Plus's USB socket
(`usb_path`), which the script asks first.

**Before the run:**

1. Every probe and USB serial port of the lab file on this PC (`ls /dev/serial/by-id/`;
   twelve boards need a powered hub: the CodeCell C6 browns out on a weak port at full WLAN
   power, its firmware caps it at 13 dBm). A board that is not there: `--skip <name>`.
2. The NUCLEO-N657X0-Q in development boot (BOOT1 on 2-3, RESET once); back in flash boot
   afterwards.
3. The Raspberry Pi up and reachable:
   `EDGEIST_RPI_HOST=edgeist-pi0w.local boards/raspberry-pi-zero-w/tools/pi.sh ssh hostname -I`
   (after power-on its name takes one or two minutes to resolve).
4. `--build-only` once (division and builds), then the run itself, MobileNetV1 first: it is
   small, and every board gets a part.
5. The WLAN is slower and less steady than the switch (2 to 300 ms per round trip in this lab
   on 2026-11-20/21); `--board-timeout` (default 1200 s) is how long the coordinator's log may
   take.

Afterwards every board that ran a node gets its default firmware back; the CodeCell C6 its
sensor application (`"default_build": "build/codecell-c6-sensors"`).
