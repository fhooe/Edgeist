# Testing

How the repository is tested, what each test program covers, how to add a test, and what
the tests cannot show.

## 1. Running the tests

```bash
tools/run_host_presets.sh                           # all five host presets
PRESETS="host-debug" tools/run_host_presets.sh      # one of them
STRICT_WARNINGS=1 tools/run_host_presets.sh         # a compiler warning fails the run
```

The script configures, builds and tests each preset and prints one line per preset:

```
host-debug: build OK, warnings=0, 100% tests passed, 0 tests failed out of 107
```

Logs are in `build/logs/`. One preset by hand:

```bash
cmake --preset host-debug
cmake --build --preset host-debug
ctest --preset host-debug --output-on-failure
```

| Preset | Build | Purpose | Tests |
| --- | --- | --- | ---: |
| `host-debug` | `-O0 -g` | the default for development | 107 |
| `host-release` | `-O3` | the same results with optimisation: the tests compare bits | 107 |
| `asan` | debug with AddressSanitizer | buffer overruns, use after free, leaks | 107 |
| `ubsan` | debug with UndefinedBehaviorSanitizer | overflow, misaligned access, invalid casts | 107 |
| `inference-only` | release, `EDGEIST_ENABLE_TRAINING=OFF` | training is compiled out; inference, checkpoints, distributed inference | 92 |

All presets build with `-Wall -Wextra -Wpedantic -Wconversion -Wshadow` and with
`EDGEIST_DETERMINISTIC_MATH` (no floating-point contraction, no fast-math). The rule of
the repository is: zero warnings and all tests green in all five presets.

The tests need Python 3 for the golden model. The exporter tests, the flows of
`examples/train_compare` and the camera driver test also need numpy; without numpy CMake leaves
them out and says so. No test needs PyTorch, a cross compiler or a board.

**On a Linux board.** The cross build for the Raspberry Pi Zero W has the tests of the host build,
and CTest runs every test program on the board over SSH
(`boards/raspberry-pi-zero-w/tools/run_on_pi.sh`, the emulator of the toolchain file; the board's
README says how it copies sources and files):

```bash
cmake --preset raspberry-pi-zero-w-release && cmake --build --preset raspberry-pi-zero-w-release
ctest --preset raspberry-pi-zero-w-release
```

The Python tests of such a build run on the PC; the workflows that a Python or shell script drives on
the PC (the flows of `examples/train_compare`, the demos of `examples/distributed_host`, the desktop
smoke test) are not registered in a cross build: 75 tests, 70 of them programs on the board. On the
Raspberry Pi Zero W the 62 tests of 2026-11-21 ran without a failure in 36 minutes: 61 passed, and
`edgeist_legacy_parity` skipped itself because the board's data model is not the recording's
(section 4). The 13 tests added since (among them the flash layout of the BL616, the elementary
functions, the accelerator tests and the four programs of `examples/own_model`) are not part of
that run. The tests
that compare with the Python golden model wait for it up to 900 s in a cross build (it takes about a
minute on the Pi Zero W) and 120 s on the PC (`EDGEIST_PYTHON_TIMEOUT`, set in `tests/CMakeLists.txt`).

Optional: the full MNIST run (`-DEDGEIST_MNIST_DIR=<dir>`, `ctest -L mnist_full`,
`examples/mnist_training/README.md`) and the kernel benchmark `edgeist_conv_bench`
(`doc/convolution.md`, section 6), which is built with the tests and is not a test.

## 2. The golden model

Every numerical behaviour of the runtime is implemented a second time in plain Python
(standard library only), with the definitions and the order of operations of the runtime.
Python computes in double precision; a module rounds to float32, fp16 or int8 where the
runtime stores a value in that type, and step by step where a test compares exactly
(`f32()` in `tools/golden_quant.py`):

```bash
python3 tools/python_golden_model.py --case losses      # one case: lines of key=value
python3 tools/python_golden_model.py --case all         # all cases, about a second
```

| Module | Topic | Cases |
| --- | --- | --- |
| `tools/python_golden_model.py` | layers, losses, optimizers, precision, training of MLPs and CNNs, partitions | `linear`, `conv2d`, `losses`, `full_training`, `dist_*`, ... |
| `tools/golden_activations.py` | activation functions and layers | `act_*` |
| `tools/golden_fused_activation.py` | fused activations | `fused_*` |
| `tools/golden_sigmoid_bce.py` | sigmoid-BCE on models that end in a sigmoid | `bce_*`, `sigmoid_bce_probabilities` |
| `tools/golden_conv_groups.py` | grouped, depthwise, pointwise and dilated convolution | `convg_*` |
| `tools/golden_graph.py` | `Add`, skip connections, branches | `graph_*` |
| `tools/golden_recurrent.py` | LSTM, GRU, state modes, BPTT, gradient clipping | `rnn_*`, `clip_*` |
| `tools/golden_quant.py` | quantisation from the model, 8-bit input, frozen blocks | `quant_*`, `frozen_*` |
| `tools/golden_optimizer_steps.py` | optimizer steps with batches of different sizes | `adam_steps_*`, `momentum_steps_mlp`, `sgd_steps_mlp` |
| `tools/golden_end_to_end.py` | whole networks (section 5) | `e2e_*` |

A module `tools/golden_<topic>.py` exports a dictionary `CASES` (name to function); the
base model collects all of them. The modules check themselves before they print: gradients
against finite differences, closed forms, one formulation against another.

A C++ test program runs `--case all` once (`load_all_python_golden()` in
`tests/test_support.hpp`) and looks values up by case and key. The model builder of the
tests mirrors `make_net()` of the golden model: both derive parameters and samples from
the same integer formulas, so their float32 inputs are the same bits without a shared data
file. There are two kinds of comparison:

- **with the golden model**, within a tolerance that the test states (for float results
  typically between 1e-6 and 1e-5, the distance between float32 and double arithmetic),
  and exactly where the golden model reproduces the rounding of the runtime (stored int8
  and fp16 values);
- **between two runs of the runtime**, bit for bit: partitions and clusters against one
  runtime, a fast loop against the reference loop, a fused activation against the
  standalone layer, and every preset against the same recorded digests (section 4).

## 3. Test programs

C++ tests (`tests/test_<topic>.cpp`, one CTest test each; `tests/test_support.hpp` has the
assertion macros, the model builder and the shared helpers):

| CTest | Covers |
| --- | --- |
| `edgeist_runtime_tests` | kernels, validation of damaged models, inference, traces, training of the first networks, precision (training builds only) |
| `edgeist_loss_tests` | loss functions, Softmax Jacobian, which loss fits which model |
| `edgeist_activation_tests`, `edgeist_fused_activation_tests` | [`activations.md`](activations.md) |
| `edgeist_model_format_tests` | layouts 2 and 3 field by field, every rejection of the reader, `tools/validate_model.py` against the reader |
| `edgeist_conv_groups_tests`, `edgeist_matrix_kernel_tests` | [`convolution.md`](convolution.md): every loop against a reference loop, bit for bit |
| `edgeist_image_tests` | the input of a camera model (`edgeist/runtime/image.hpp`): crop and bilinear scaling give the bytes of the Python reference of `examples/camera/make_models.py` (hashes of four sizes, the camera frame of the Raspberry Pi among them), the identity, a stride, the errors |
| `edgeist_linux_flash_tests` | the flash driver of a Linux board (`platform/linux`): a file mapped read-only as NOR flash (erase to 0xFF, program clears bits, write-through), the errors, a checkpoint across a restart (new mapping, new driver); only on Linux |
| `edgeist_net_stream_tests` | the stream of the firmware's network layer (`boards/common/network/sockets/edgeist_net_stream.c`, POSIX seam) over the loopback interface: the newest message on connect, then each new one whole; a client that does not read holds up neither the sender nor another client and later skips to the newest; a fifth client turned away; the announcement's `stream=`; `boards/common/tools/camera_stream.py` writes frames into PNG files with the pixels unchanged; on Linux, also on the board |
| `edgeist_rpicam_tests` | the camera driver of the Raspberry Pi boards (`boards/common/drivers/rpicam`) with `fake_rpicam_vid.py` in place of `rpicam-vid`: frames of one colour back within the rounding in the colour spaces sYCC, SMPTE 170M and Rec. 709, the sensor's name, a timeout without frames, the end of the camera program, refused sizes and a missing program; only in a native build on Linux with numpy |
| `edgeist_parallel_tests` | `parallel_for()` (`edgeist/runtime/parallel.hpp`): which loops are split, every item exactly once, the two-thread protocol of the ESP32 under load and with a helper that wakes up late, a `parallel_for()` inside a body, and the same bits with and without an executor for the matrix kernels, int8 `Linear`, `Conv2d` and the optimizers |
| `*_parallel_reversed`, `*_parallel_threads` | the kernel, layer and training tests once more with an executor of `parallel_for()` (`tests/test_executor.cpp`): the chunks of every loop in reverse order, and a second thread as the second core of an ESP32; the same fixed references, so the split must not change a bit |
| `edgeist_graph_tests` | [`graph_execution.md`](graph_execution.md): hold slots, forks, cuts, random graphs against a reference without buffer reuse |
| `edgeist_recurrent_tests` | [`recurrent_layers.md`](recurrent_layers.md): kernels, state, BPTT, clipping, memory, partitions, cluster |
| `edgeist_quantisation_tests`, `edgeist_frozen_block_tests` | [`quantisation.md`](quantisation.md): scales from the model, `inference_u8`, frozen blocks, the MobileNetV1 memory plan |
| `edgeist_training_plan_tests` | which layers a mode trains, the planned backward pass, memory of partial training for every mode and cut |
| `edgeist_accelerator_tests` | [`hardware_acceleration.md`](hardware_acceleration.md): the three policies, which layers of an inference are offered and with which arguments, the fallback after an unsupported layer and after a failed call, the counters, the memory plan, training untouched; with an accelerator that calls the software kernel, so every comparison is exact |
| `edgeist_optimizer_step_tests` | the step count of the optimizers: batches of different sizes, partitions, cluster, checkpoints, re-initialisation |
| `edgeist_checkpoint_tests` | [`checkpointing.md`](checkpointing.md): slots, recovery, power loss at every byte |
| `edgeist_partition_tests` | partitioned inference and training against one runtime |
| `edgeist_distributed_tests`, `edgeist_posix_tcp_tests`, `edgeist_lwip_tcp_tests` | [`distributed_protocol.md`](distributed_protocol.md), [`transports.md`](transports.md): protocol, faults, the transports on the host |
| `edgeist_partition_image_tests` | [`file_format.md`](file_format.md) section 3.3, [`distributed_protocol.md`](distributed_protocol.md) "Partition images": cutting every partition of seven models, broken images, the runtime and a loopback cluster in which every node holds its own layers only, bit for bit against one device, commit and reboot |
| `edgeist_end_to_end_tests`, `edgeist_golden_end_to_end_check` | whole networks, section 5 |
| `edgeist_board_budget_tests` | [`memory_budget.md`](memory_budget.md): every row of its tables against the memory planner, the constants against the linker script of the firmware |
| `edgeist_sensor_teaching_tests` | the sensor application's teaching (`boards/common/app/sensor_window.hpp`, [`examples/sensors/README.md`](../examples/sensors/README.md)): the model input of a window (samples in time order; mean and standard deviation of every channel, whatever the start of the ring), the kept windows of the taught classes, and three movements taught one after the other with the runtime and the models of `examples/gestures` and `examples/sensors`, on samples the test makes: with statistics and rehearsal every class in at least 90 % of its windows in 20 of 20 sessions, without rehearsal the class taught first is lost, with the samples as input shaking is not learned |
| `edgeist_display_results_tests` | what the displays of the network show (`boards/common/firmware/edgeist_results.c`): the line a board sends for the class a model recognised, written and read back, with names that are too long cut between two characters, and everything that is a status line and not a result; the table of the newest result of every stream (one stream: the class and its probability as two rows; several: a row each; two boards with a stream without a name; a result nobody repeats leaves after 10 s, also across the wrap of the millisecond counter; more streams than rows); the firmware's table handing rows to the board's display and nothing else; and the text in double size of the SSD1306 driver, pixel by pixel against the font, with only the changed pages sent |
| `edgeist_sensor_streams_tests` | where the samples of the sensor application come from (`boards/common/app/sensor_streams.hpp`): the datagram a board sends for every sample, byte by byte and back, and what is refused; the queue between such a source and the clock of the board that processes its samples (order, a late and a lost datagram, a source that was reset, a source whose clock runs 5 % ahead or behind, a source that is silent); the build settings that name channels and sources |
| `edgeist_legacy_parity_models`, `edgeist_legacy_parity` | comparison with version 2.0.0, section 4 |
| `edgeist_stm32h5_flash_layout_tests`, `edgeist_stm32f7_`, `edgeist_stm32f2_`, `edgeist_mcxn_`, `edgeist_bl616_flash_layout_tests` | sector arithmetic of the flash drivers of the STM32H5, STM32F7, STM32F2, MCX N94x and BL616: which sectors a region covers, what a region must look like to hold the two slots |
| `edgeist_net_echo_tests` | the echo service of the firmware on lwIP (`boards/common/network/lwip/edgeist_net_echo.c`) against the lwIP sources of the host test, over a loopback interface |
| `*_aligned_floats` | the matrix kernel, convolution, fused activation and runtime tests once more against a second build of the runtime with `EDGEIST_ALIGNED_FLOAT_ACCESS=1`: the codecs load and store an aligned float32 with one word access instead of a copy, as they do on the Xtensa targets (ESP32, ESP8266); the values must be the same |
| `edgeist_psoc_nnlite_tests` | the half of the NNLite backend of the PSOC Edge that knows no hardware (`platform/psoc_edge`, `nnlite_plan`): random int8 layers planned, staged and run through a model of the NPU's arithmetic, every element within one quantisation step of the software kernel; the layouts, the order of the buffers in the workspace, what the plan refuses |
| `edgeist_python_golden_model` | the golden model runs and its self-checks pass |

Exporter (need numpy):

| CTest | Covers |
| --- | --- |
| `nmcm_exporter_python_tests` | `nmcm/tests`: graph, executor, passes, writer and reader against `file_format.md` and `validate_model.py`, rounding, the PyTorch adapters against a stand-in (`fake_torch.py`), torchvision's weight files without PyTorch (`test_torchvision.py`: both formats of `torch.save`, a pickle that names a command is refused without running it, the MobileNet graphs against the names and shapes of torchvision's files). Tests that need real PyTorch skip themselves. |
| `edgeist_exporter_crosscheck_generate`, `edgeist_exporter_crosscheck_tests` | the exporter writes models with inputs and the outputs of its numpy executor; the C++ reader must read them and the runtime must compute every layer output ([`exporter.md`](exporter.md), section 8) |

Examples:

| CTest | Covers |
| --- | --- |
| `edgeist_own_model_vision`, `edgeist_own_model_timeseries`, `edgeist_own_model_regression`, `edgeist_own_model_clustering` | `examples/own_model`: the device program with a model of the repository linked in (`embed.S`): it validates the model, plans its memory, runs the test samples and must give the outputs the exporter's executor gave (largest difference at most 0.001), retrains on the device, must be better afterwards (a larger share right or a smaller error, and a smaller loss) and commits a checkpoint to a simulated flash; then a second start as after a reset (`--restart`: the RAM cleared, the flash kept), which must load that checkpoint and begin where the first run ended (training builds only) |
| `edgeist_desktop_*`, `edgeist_mnist_training_smoke` | `edgeist-desktop`: version, validation, evaluation, a short MNIST training on the fixture, a truncated data set |
| `edgeist_gestures_python_tests` | `examples/gestures/tests`: the session of the gesture showcase (`run.py`) against a stand-in board on the loopback interface: the lines of the sensor application, commands that are sent again when a datagram is lost, whole sessions (taught, checked, saved; a movement taken for another; a board that stops answering), the exit status |
| `edgeist_default_partitions_tests`, `edgeist_distributed_host_*` | the default split on valid cuts; one model in three processes over TCP, also a model with skip connections |
| `edgeist_train_compare_device_tests`, `edgeist_train_compare_python_tests`, `edgeist_train_compare_flow_*` | `examples/train_compare`: the device program, the Python package, and the whole flow (export, PC training with the numpy backend, device program on the host, comparison) for MobileNetV1, V2 and V3-Small, LSTM and GRU recipes, fp32 and int8, on one device and on an in-process cluster of five nodes |

Dashboards (not CTest tests: they use the host build in `build/host-release` and are skipped
where it is missing; the workflow runs them after building it):

| Suite | Covers |
| --- | --- |
| `boards/common/tools/control_dashboard/tests` | the control dashboard: its memory checks against known cases, its store and API, its runs up to the host programs, the time model ([its README](../boards/common/tools/control_dashboard/README.md)) |
| `boards/common/tools/demo_dashboard/tests` | the demo dashboard: the sensor catalogue against the board sources, the profile format and its files, models defined layer by layer (what every layer gives, what does not fit, a model of every offered layer type read by the runtime, the short forms), every check of a profile and the settings of every build, a deploy that takes the profile the page shows and needs its boards connected, the result lines and the rows of a display, the command port of the boards, the weights collected from several nodes and the steps of a teaching session against stand-in boards on the loopback interface, the book of a training (what the head counted of every class that was taught, measurements pooled, what goes when the head starts again), the server through its HTTP API ([its README](../boards/common/tools/demo_dashboard/README.md)) |

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s boards/common/tools/demo_dashboard/tests
```

The example of a model of one's own has a suite of the same kind (not a CTest test: it needs
PyTorch for the scripts and the host build for the device program, and skips what is missing):

| Suite | Covers |
| --- | --- |
| `examples/own_model/tests` | the four scripts of [`examples/own_model`](../examples/own_model/README.md) train, save and export their model and write its samples (the files, the header of the samples against the recipe of each script); the device program runs what they wrote, computes what the PC computed, improves by its retraining, commits a checkpoint and starts from it a second time; the command line of the exporter writes the same two files as the script |

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s examples/own_model/tests
```

The suites that use the lab files of `examples/train_compare` (these two, `examples/train_compare/tests`
and `examples/gestures/tests`) read them as the repository has them, with placeholders for the
serial numbers and MAC addresses of a lab: their helpers set `EDGEIST_LAB_LOCAL` to nothing, which
turns off the `lab.local.json` of a PC with a lab (`boards/common/tools/lab_file.py`; tested in
`examples/train_compare/tests/test_cluster_lab.py`).

## 4. Comparison with version 2.0.0

`edgeist_legacy_parity` checks that models in layout 2 still give the results of the
runtime that was published as 2.0.0 (commit `c31c625`).

- `tools/make_legacy_models.py` writes layout-2 models byte by byte, without any code of
  the runtime or of the exporter: an MLP, a CNN, CNNs with BatchNorm and with a separable
  convolution, an MLP with BatchNorm, a model that ends in logits, one with a Softmax in
  the middle and one with predecessor tables, each in fp32, fp16 and int8.
- `tests/legacy_parity_probe.cpp` executes them and the MNIST model of the repository and
  prints one line per result: validation, layer tables, inference outputs, memory reports
  of every mode and optimizer, training with every mode and optimizer (equal and unequal
  batches), and the verdict of the validation on damaged copies of every model (cut off at
  every length; every byte set to 0x00, to 0xFF and increased by one; a trainable image
  that is too short). Numbers are reduced to a digest of their bits. The probe uses only calls that 2.0.0 already had, so the same
  source compiles against the old and the new runtime.
- `tests/legacy_parity_digests.txt` is the output of the probe built against `c31c625`:

  ```bash
  tools/record_legacy_parity.sh c31c625 > tests/legacy_parity_digests.txt
  ```

  The script checks the commit out into a temporary git worktree, builds its runtime with
  the probe of the current tree (`tests/legacy_parity/CMakeLists.txt`) and runs it.
- `tests/legacy_parity_changes.txt` lists every result that differs **on purpose**, with
  the value of the current runtime, in groups that each start with the reason. The test
  fails when a result differs that is not listed, when a listed result has another value
  than listed, and when a listed result equals the recording again.

Of 1,419 recorded results 658 are equal and 761 are listed changes: the memory of partial
training (387), the runtime's own elementary functions (166, section 7; 39 results of the
other groups have new values for the same reason), the loss that must fit the last layer
(108), Adam with unequal batches (56), the validation of damaged files (28) and the Softmax
Jacobian (16). Layer tables, the memory of inference and of `FullTraining`, every inference
output but one and the trained parameters of nearly all SGD and Momentum runs are the same
bits; the losses that a training reports differ in their last bits since the runtime takes
its `log` no longer from the C library.

The recording's digests depend on `exp`, `log` and `pow` of its C library (glibc 2.39 on
x86-64); the probe prints a digest of these functions as `platform.math`. The current
runtime computes them itself (section 7), with the same bits on every platform, so the
numeric results are compared on every platform, and a `platform.math` other than the
recording's is only reported. Two kinds of structural results depend on the data model,
which the probe prints as `platform.layout` (the recording's, x86-64: `size_t=8,max_align=16`):
with a 32-bit `size_t` the element count of a tensor of a damaged file overflows sooner,
and validation turns such a file down earlier (`OutOfBounds`), and the arena pads its byte
buffers to `alignof(std::max_align_t)`. On another data model (the Raspberry Pi Zero W:
`size_t=4,max_align=8`) the test leaves out the results of damaged files, compares the others
without their arena use, and reports itself as skipped (exit status 77).

**When a change of behaviour is intended**: run
`ctest --preset host-debug -R edgeist_legacy_parity --output-on-failure`, which names every
key that differs with both values (the probe's option `--detail <model>.<mutation>` lists
the damaged files of one kind one by one), check every reported key, add the keys with
their new values to
`tests/legacy_parity_changes.txt` under a comment that says why, and mention the change in
`CHANGELOG.md`. Do not record the digests again from a newer commit: the recording is the
published behaviour.

## 5. End-to-end tests

`tests/test_end_to_end.cpp` runs whole networks through every path at once. The networks
are small versions of the supported architectures, defined in `tools/golden_end_to_end.py`:
a MobileNetV1-style and a MobileNetV2-style network (depthwise and pointwise convolutions,
ReLU6, skip connections, global pooling) in fp32 and in int8 with scales per channel, an
LSTM and a GRU classifier, a stack of both, and a GRU inside a skip connection.

For each network the tests require:

- inference equal to the golden model, on one runtime and on every valid partitioning;
  int8 value by value;
- training equal to the golden model (SGD, momentum, Adam, gradient clipping, truncated
  BPTT, a batch that is shorter than the others; head training from 8-bit pixels for the
  int8 networks), and bit for bit the same on partitions as on one runtime;
- the same bits from the loopback cluster (`Coordinator` and `Worker`s on threads) and,
  for two runs, over real TCP sockets;
- the same bits when the training is interrupted by a checkpoint and a restart from
  flash (runs whose optimizer has no state);
- checkpoints that hold the trainable image and nothing else.

`edgeist_golden_end_to_end_check` runs the self-checks of the golden module (all gradients
against finite differences, the int8 networks against their float originals).

## 6. Adding a test

1. **Golden case.** Put the reference computation into `tools/golden_<topic>.py` (a new
   module is picked up by name) and add it to `CASES`. Compute in the order of the
   runtime, and check the case inside the module against an independent formulation
   (finite differences for gradients). `--case all` must stay fast.
2. **C++ test.** Add `tests/test_<topic>.cpp` with the macros of `tests/test_support.hpp`
   (`EXPECT_OK`, `EXPECT_EQ`, `EXPECT_CODE`, `RUN_TEST`) and register it in
   `tests/CMakeLists.txt` with `edgeist_add_test(edgeist_<topic>_tests test_<topic>.cpp)`.
   Build models with `build_model()` and the `LayerSpec` helpers; shared builders go into
   a delimited section of `test_support.hpp`.
3. **All presets.** Code that only exists with training goes behind
   `#if EDGEIST_ENABLE_TRAINING`; the test must build and pass in `inference-only` too.
4. **A partition and a cluster run** for anything that changes what a runtime computes:
   `LocalPartition` and `backward_through_partitions()` in `test_support.hpp`,
   `TestCluster` in `tests/cluster_support.hpp`. The requirement is always the bits of a
   single runtime.
5. **Numbers in documents.** A number that a page of `doc/` quotes from the memory planner
   is pinned by a test (`tests/test_board_budget.cpp` for `memory_budget.md`,
   `tests/test_recurrent.cpp` and `tests/test_frozen_blocks.cpp` for the worked examples).
6. Format with `clang-format -i`, run `STRICT_WARNINGS=1 tools/run_host_presets.sh`.

## 7. The elementary functions

Softmax, Sigmoid, Tanh, the gates of LSTM and GRU, the losses and Adam need `exp`, `log`,
`log1p`, `tanh` and a power. The runtime computes them itself
(`runtime/include/edgeist/runtime/math.hpp`, `runtime/src/math.cpp`): in float32 with the
operations of IEEE 754 only, one at a time and without contraction, so that every platform
gets the same bits. The C library's functions do not: newlib's `expf` for a Cortex-M33 (the
single-precision variant) and glibc's `expf` round differently in about one case in ten,
and a cluster with such a board computing a Softmax did not give the bits of one process on
the PC. Adam's `1 - beta^t` is formed in float64 by repeated squaring and rounded once.

Accuracy over every float32 argument (2026-11-23, `tests/math_exhaustive.cpp`):

| Function | Largest error | Not correctly rounded | Method |
| --- | ---: | ---: | --- |
| `exp` | 0.537 ulp (0.755 ulp of a subnormal result) | 0.05 % | 2^(j/32) from a table of float pairs, the series to degree 4 |
| `log` | 0.840 ulp | 0.63 % | 2 atanh(f / (2 + f)) as a series |
| `log1p` | 0.840 ulp | 0.4 % | the same with f = x, or with the rounding error of 1 + x |
| `tanh` | 0.816 ulp | 0.02 % | below 0.55 a polynomial of degree 6 in x^2, above 1 - 2 / (exp(2x) + 1) with the rounding errors carried (Dekker's product) |

`tests/test_math.cpp` checks special values, these bounds on every 257th float of each
range, and a digest of the bits of 28,672 results of fixed arguments, which is the same on
every platform (recorded with GCC 14 and Clang 19 from `-O0` to `-O3 -march=native`; a build
with contraction gets another). The whole-range program is not a test:

```bash
cmake --build build/host-release --target edgeist_math_exhaustive
build/host-release/tests/edgeist_math_exhaustive          # exp, log, log1p, tanh
```

What the bits rest on: float32 operations rounded to nearest (the default of every FPU and
of the soft-float libraries), no contraction (`EDGEIST_DETERMINISTIC_MATH`; without it the
functions are the C library's), and subnormal numbers not flushed to zero.

On the boards (2026-11-23): the showcase (`examples/showcase`) with an FRDM-MCXN947 or a
NUCLEO-H563ZI as head, whose newlib `expf` rounds otherwise than glibc's, is bit-identical to
one process on the PC, also with the H563 and the NUCLEO-F767ZI in front of the MCXN947; so is
the NUCLEO-N657X0-Q as head, alone and behind the PC, H563, F767 and MCXN947 (five nodes).
Cost on a PC (x86-64, GCC 14, `-O3`): `exp` 3.4 ns (glibc's `expf` 3.0 ns), `log` 5.6 ns
(3.2 ns), `tanh` 12.6 ns (4.6 ns); `tanh` pays for carrying its rounding errors without FMA.

## 8. What the tests do not show

- **The board.** The test programs of this page run on the PC and, cross-built, on the
  Raspberry Pi Zero W; none of them runs on a microcontroller. The boards are tested with
  their firmware instead, by hand and by scripts that build, flash and read them:
  the default application, `train_compare` against the PC, `cluster_test.py` (one model
  over several boards, compared with the PC), the showcase, and the network tools
  ([`../boards/README.md`](../boards/README.md), "The lab at a glance";
  `examples/train_compare/README.md`, section 14). These runs need the boards of the lab
  and are not part of `ctest` or of CI; what they showed is in the READMEs of the boards.
- **Another platform's float arithmetic.** The runtime's results, its elementary functions
  included (section 7), are the same bits wherever float32 operations round to nearest, are
  not contracted and keep subnormal numbers. A platform that flushes subnormals to zero
  would differ where they occur; `edgeist_math_tests` fails on a platform whose bits differ.
- **PyTorch.** Without PyTorch the tests that need it skip themselves, and the front ends
  of the exporter run against a stand-in (`fake_torch.py`). With PyTorch 2.15 they ran for
  the first time on 2026-11-24 (Python 3.13, numpy 2.5): `nmcm/tests` 305 tests, among
  them the nine of `test_frontend_torch.py` on real modules, and
  `examples/train_compare/tests` 111 tests, among them the seven of `test_torch.py`
  (the PyTorch backend against the numpy backend), all passing. Other PyTorch versions
  have not been tried ([`exporter.md`](exporter.md), section 9).
- **An accelerator.** The half of the NNLite backend that drives the chip
  (`platform/psoc_edge/src/nnlite_accelerator.cpp`) is not built on the host. It is measured by
  a firmware on the PSOC Edge E84 AI Kit, by hand and outside CI: the NPU against the software
  kernels for a model and for 6000 random layers
  ([`hardware_acceleration.md`](hardware_acceleration.md), section 4).
- **Speed.** The numbers in `doc/convolution.md` are from a shared virtual machine.
- **CI.** `.github/workflows/build.yml` runs the five host presets, the Python suites with
  PyTorch and the firmware builds of the six Arm boards, in Debian 13. It was rewritten on
  2026-11-24 and has not run on GitHub; its commands passed on a clean export of the branch
  ([`roadmap.md`](roadmap.md), section 2.1). The boards on Espressif's SDKs, the Sipeed M0S
  Dock and the cross build for the Raspberry Pi are not in it.
