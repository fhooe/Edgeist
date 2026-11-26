# Roadmap: open work, easier boards, integration

State of 2026-11-24. This page lists what is open in this tree, proposes how boards could be
added with less work, and says how the tree, the other branches of the Git repository and the
earlier work on the PSOC Edge can be brought together. It replaces section 8.4 of
[`next_version_plan.md`](next_version_plan.md) as the list of open points; index:
[`README.md`](README.md).

## 1. How this list was made

The own code of the tree holds no `TODO` or `FIXME` marker. Open points are written as prose:
"not tested" notes in the READMEs of the boards, the "Limits" and "What is not done" sections of
the pages in `doc/`, the plans, and the two open issues of the repository. They were collected
on 2026-11-24, together with what a review of the structure, of the documentation and of the
repository's history showed. Checked on that day:

| Check | Result |
| --- | --- |
| The five host presets (`tools/run_host_presets.sh`, g++ 14.2) | 95 tests each, 84 in `inference-only`; no warning (99 and 88 with the accelerator tests of section 5.3) |
| `nmcm/tests` with PyTorch 2.15 (Python 3.13, numpy 2.5) | 305 tests pass; the nine of `test_frontend_torch.py` ran with PyTorch for the first time |
| `examples/train_compare/tests` with PyTorch 2.15 | 111 tests pass, none skipped; the seven of `test_torch.py` for the first time |
| `boards/common/tools/control_dashboard/tests` | 58 tests pass |
| NUCLEO-H563ZI firmware, release, for the default cases | builds without warning; its sizes replaced the numbers of the stand-in link in the documentation |
| Passwords in the tree | only in the three local credential files, and in a stray generated header (R2 below) |

The documentation was brought up to date with the same review (`CHANGELOG.md`, "Documentation
review").

A second pass on the same day looked at structure, method and scope instead of single defects:
how a layer, an application, a board and a tool are put together, which functions a user has to
write himself, and how results are made visible. Its findings are the rows E5 to E8 and D5 to
D9, sections 2.7 to 2.11 and section 3.4. They are worked out in German, as the task of a
master's thesis with research questions, work packages and criteria, in
[`de/edgeist_masterarbeit.pdf`](de/edgeist_masterarbeit.pdf). Checked in that pass with scripts
(not kept): every path, every `EDGEIST_*` name, every preset and every C++ and Python identifier
that the documentation names exists in the tree. Statements that had gone stale were corrected
(`CHANGELOG.md`, "Second review"). On an export of the state that was then committed: the
five host presets (99 tests each, 88 in `inference-only`, no warning), the three Python suites
with PyTorch 2.15 (305, 111 and 58 tests), and the release firmware of the NUCLEO-H563ZI and
of the PSOC Edge E84 AI Kit (no warning).

Later that day showcase S1 was prepared on the boards (section 2.11, `examples/gestures`). The
host suite has 101 tests since (90 in `inference-only`), and a fourth Python suite of 21 tests.
On 2026-11-25 the demo dashboard and the sensor application over several boards were added
(section 2.10, V5; section 2.11, S1): five boards ran in the lab for it, the host suite has 102
tests (91 in `inference-only`), and a fifth Python suite has 59. Later that day the dashboard got
a layer editor for its models, a deploy that takes the profile the page shows, and lists of the
boards that are connected; and the displays of the boards were changed to show the class a model
recognises and nothing else (section 2.9, F3). The host suite has 103 tests since (92 in
`inference-only`), the fifth Python suite 76.

## 2. Open work

Priority A: before the tree is shared. B: worth doing next. C: when the need arises.

### 2.1 Repository and release

| | Work | Why | Done when |
| --- | --- | --- | --- |
| R1 (A) | Put this tree on a branch of the repository | The tree is a folder without Git: no history, no review, no CI. | Section 4.2 is carried out |
| R2 (A) | Delete `generated/` in the source root and find what wrote it | It holds `edgeist_wlan_config.h` of 2026-11-22 with the SSID and the password of a WLAN in plain text, outside every build directory and covered by no `.gitignore`. A CMake run whose binary directory was the source root wrote it (script mode, or an in-source configure). | The directory is gone, `/generated/` is ignored, and the firmware's CMake code refuses to generate into the source root |
| R3 (A) | Restore the repository's dot files | `.gitignore`, `.github/`, `.devcontainer/`, `.clang-format`, `.clang-tidy`, `.cmake-format`, the codespell lists and `.vscode/` are missing here; `README.md` describes the devcontainer and the CI. | They are back from the branch of the restored features, and `.gitignore` also covers `build/`, `.venv/`, `/generated/`, the credential files and `sdkconfig` |
| R4 (A) | Clean the vendor trees | Five directories under `boards/psoc-edge-e84-ai/drivers` are Git clones with their own `.git` (15 MB in `mtb-dsl-pse8xxgp`); its `docs/` is 54 MB of HTML. Git would record the clones as empty submodule links. | No nested `.git`; the versions are in the README of the board; documentation that the build does not need is removed |
| R5 (A) | Review the licences of the vendor code for a public repository | The repository is public under the MIT licence. SEGGER's emUSB-Host (Infineon EULA: firmware only), the NVRAM and CLM files of `wifi-resources` (Cypress EULA) and Bouffalo's closed WLAN libraries may not be redistributable as source files of a repository. | Each such part is either cleared, or left out and fetched by a script that the board's README names |
| R6 (A) | Update the CI workflow | `build.yml` builds the presets `stm32h563zi-*` and looks for `examples/stm32-h563zi/...elf`; here they are `nucleo-h563zi-*` and `boards/nucleo-h563zi/`. The Python suites and the other boards are not in it. It has never run on these sources. | Host presets, the three Python suites (one job with PyTorch), and a firmware matrix of the boards with a free toolchain (the Arm boards; ESP-IDF in its container) are green |
| R7 (B) | Give the state a version | The tree is still "2.1.0" and `project(edgeist_V2 ...)`, with a changelog section "Unreleased" of 96 KB that covers thirteen boards, WLAN, a new math layer and two dashboards. | A version number and a tag; the changelog section closed |

**State of 2026-11-26: R1 to R6 are carried out. The branch is pushed and proposed for `main` as a pull request.**

- **R1.** The folder is a Git repository. The tree is the branch `feat/models-boards-cluster`:
  at first 24 commits (one per area and one per board), then the commits of the following days,
  on `feat/restore-v2-lost-features`, which is 13 commits on `main`. It was pushed on 2026-11-26,
  after the points marked *open* below were settled, and proposed for `main` as a pull request.
  Its history was rewritten once before that (not the 13 commits it stands on): the hardware
  identifiers of the lab and the binaries of two vendors are in none of its commits (below), and
  neither are the German PDF files of earlier days, which the branch carries once, built from the
  sources of its last commit.
- **R2.** Espressif's SDKs read a component's `CMakeLists.txt` once in script mode, where the
  "binary directory" is the directory CMake was started in, and
  `boards/common/tools/esp8266_sdk.sh` starts CMake in the current directory: the headers of
  that pass landed wherever the script was called. `EdgeistFirmware.cmake` writes no header in
  script mode now, and the top-level `CMakeLists.txt` refuses a build inside the source
  directory. The stray directory is deleted.
- **R3.** The dot files are back. `.gitignore` is new: the old one hid every `*.json`, `*.hex`
  and `*.bin`, among them the lab files and the models of the examples.
- **R4.** The five clones were unchanged releases of Infineon (core-lib 1.8.0,
  mtb-dsl-pse8xxgp 1.8.0, mtb-srf 1.2.1, se-rt-services-utils 1.4.0, TARGET_KIT_PSE84_AI
  1.5.0). Their `.git` directories are kept outside the tree (`build/vendor-git/`), and the
  generated HTML documentation (`drivers/*/docs`, 70 MB) is ignored. The repository held 152 MB
  in 4,680 files on that day.
- **R5.** By the licence texts in the tree: emUSB-Host, mtb-srf and wifi-resources are under
  Infineon's end user licence agreement, which allows distribution as firmware on Infineon's
  chips only. They are not in the repository; `boards/psoc-edge-e84-ai/tools/fetch_drivers.py`
  fetches them from Infineon's repositories at the releases the board uses and checks every
  file against `drivers/fetched.sha256` (the 46 files are byte for byte those of Infineon's
  releases). `se-rt-services-utils` and `cy_tdm.c` of the PDL name the same agreement and are
  left out; the firmware does not use them. Everything else is under Apache-2.0, BSD-3-Clause
  or MIT. Until 2026-11-26 the tree also held two binaries that their vendors distribute with
  such an SDK: the firmware of the CYW55513 (permissive binary licence) and the MAC and RF
  libraries of Bouffalo's SDK. *Decided before the first push:* the repository carries no
  binaries of a vendor either. They are out of every commit of the branch; `fetch_drivers.py`
  of the PSOC Edge kit and of the Sipeed M0S Dock fetch them from the vendors' repositories and
  check them against `drivers/fetched.sha256` (`boards/common/tools/vendor_files.py`). Parts of
  Infineon's BSP under Apache-2.0 stay: its four prebuilt objects `sec_api_link.o` and its flash
  loader. *Open:* this remains a reading of the licence texts, not legal advice.
  `boards/common/drivers/lan8742` (STMicroelectronics) refers to a `LICENSE` file that was not
  copied with it.
- **Hardware of the lab.** The lab files, some tests, comments and pages named the serial
  numbers of the lab's debug probes, its serial ports and the MAC addresses of its boards. They
  carry placeholders now, in every commit of the branch. A lab keeps its own values in
  `examples/train_compare/lab.local.json`, which Git ignores and every tool lays over the lab
  files (`boards/common/tools/lab_file.py`).
- **R6.** `build.yml` runs, in Debian 13, the five host presets, the three Python suites with
  the PyTorch of `requirements.txt`, and the release firmware of the six Arm boards (with the
  fetch for the PSOC Edge); `lint.yml` compiles all Python of the repository. They run on GitHub
  for the first time with the pull request of 2026-11-26; their state is that of its checks.
  Their commands were run on a clean export of the branch before, on 2026-11-26 the lint job,
  `host-release` (103 tests), the five Python suites (305, 118, 58, 21 and 96 tests, with PyTorch
  2.15) and the release firmware of the six Arm boards; and on 2026-11-24: the
  `host-release` preset (95 tests at that time, no warning); the Python suites with numpy 2.3 and PyTorch 2.8
  (305, 111 and 58 tests; 15 of the control dashboard's need exported cases in `build/` and
  skip themselves); the six firmware builds, without a warning and with the check that the
  libraries are compiled with `-fno-exceptions -fno-rtti`; the cluster-node and inference-only
  variants of the NUCLEO-H563ZI; and the PSOC Edge build stopping with the name of the fetch
  script while the three libraries are missing.

### 2.2 Runtime

| | Work | Why |
| --- | --- | --- |
| U1 (B) | `MemoryPlanner::estimate` refuses what `init` refuses | Training the weights of a `Conv2d` layer with weight scales is planned by `estimate` and refused by `init` (`model_runtime.cpp`; `doc/verification.md`, "Limits"). |
| U2 (B) | Speed of training and inference (issue 7 of the repository) | The kernels keep one order of summation, so results are the same bits everywhere, and use no SIMD. Measure first on a Cortex-M55 (Helium) and an ESP32; then either vectorise without changing the order, or add kernels behind a switch that gives up bit identity and is tested with a tolerance. The largest known costs: the float rescale of int8 layers (in software on the boards without FPU), the fp16 decoding per tap, the backward pass on one core ([`convolution.md`](convolution.md), section 7). |
| U3 (B) | Skip the gradient that nobody reads | For `Linear` and `Conv2d` the backward pass computes the gradient at the input of the first trained layer although nobody reads it: as much work as the forward product (`backward_impl` in `model_runtime.cpp`; the recurrent layers skip it already). The results stay the same bits. Proposed, not done. |
| U4 (B), **done** 2026-11-24 for NNLite | Hardware accelerators | The runtime has an accelerator interface, and the NNLite NPU of the PSOC Edge has a backend (section 5.3, [`hardware_acceleration.md`](hardware_acceleration.md)). Open: a switch for it in the shared applications of `boards/common`; reading weights in place instead of copying them per call; layers other than `Linear` and `Conv2d`; the Ethos-U55, which needs a path in the exporter. |
| U5 (C) | No heap at all | `ModelInfo` and `ModelRuntime` take their per-layer tables from the heap during `init` (172 bytes per layer). |
| U6 (C) | Integer-only requantisation for int8 | Planned as a non-goal; it would remove the float rescale. |
| U7 (C) | Limits of the training | BatchNorm statistics are not updated; the optimizer state is not part of a checkpoint; a layer with a fused `HardSwish` cannot be trained through; at most 16 tensors are held for skip connections. |
| U8 (C) | Missing layers | `Conv1d`, `Embedding`, bidirectional and projected recurrent layers, asymmetric padding, quantised recurrent layers. |

### 2.3 Exporter and Python tools

| | Work | Why |
| --- | --- | --- |
| E1 (B) | Run `nmcm_generator` and `nmcm_packer` | They are unchanged from version 2.0.0 and were never run against the rebuilt exporter. |
| E2 (B) | A CI job with PyTorch | The PyTorch paths ran once, by hand, with one version (2.15). |
| E3 (C) | Constructs the front ends refuse | Padding modes other than zeros, `ceil_mode`, a constant as the second operand of `add` and `mul`, tensor indexing (`nmcm_common/frontends/trace.py`). |
| E4 (C) | PyTorch against a board | `train_compare` compares PyTorch with the numpy backend and the numpy backend with the board, not the two ends directly. |
| E5 (B) | A front end for ONNX | The exporter reads PyTorch modules and torchvision's weight files. Behind the front ends it is framework neutral (`nmcm_common.ir`), so one more front end opens the models of Keras, TensorFlow and scikit-learn that are exported to ONNX. |
| E6 (C) | Models that were quantised elsewhere | An int8 model gets its scales from the exporter's own calibration. A model from quantisation-aware training, or a TensorFlow Lite file, cannot be read. Their rescale is a fixed-point multiplier, the runtime's is float32 (U6): results would agree within one step, not bit for bit, and the comparison has to say so (G4). |
| E7 (B) | One Python package, one command | The exporter is five packages, the lab tools are scripts that extend `sys.path`, and the UDP ports of the firmware's services are written into six of them. One package with entry points (`edgeist export`, `edgeist plan`, `edgeist lab ...`) and one module for the constants that the firmware and the tools share. |
| E8 (C) | The memory planner at export time | `MemoryPlanner::estimate` answers "does it fit" in C++; the control dashboard builds a program around it (`plan_model.cpp`). Called from the exporter with a board description (T1), the answer comes before anything is built. |

### 2.4 Several devices

| | Work | Why |
| --- | --- | --- |
| D1 (B) | A node retries after a foreign hello | A node that is answered by a peer of another cluster (another node count) gives up for good; `cluster_test.py` works around it by flashing the coordinator's default firmware first. Proposed, not done. |
| D2 (B) | The W5500 transport on hardware | Compiled everywhere, never run ([`transports.md`](transports.md) has the manual test). The boards of the repository's first version used this chip (section 4.3). |
| D3 (B) | Larger clusters on boards | Six boards ran together (2026-11-23); `lab_mixed.json` with all thirteen (eleven nodes at most) is only built. The Sipeed M0S Dock has not run in a cluster, nor with a static address. |
| D4 (C) | Topology and repair | The nodes form a chain; there is no retransmission layer; with partition images no other node can repair a node that lost its checkpoints. |
| D5 (B) | Activations on the wire in the type of the model | Activations, gradients and targets are float32 on the wire for every model ([`distributed_protocol.md`](distributed_protocol.md)). The activations of an int8 model take four bytes per element where one holds the value (fp16: two). Sent in the tensor's own encoding the bits stay the same and an inference frame shrinks to a quarter; over WLAN the transfer is the larger part of a sample's time. Gradients are float32 in the runtime and stay so. |
| D6 (B) | More than one sample in flight | A sample passes the chain alone, so its time is the sum over all nodes and links, and more boards divide the memory of a model, not its time (`control_dashboard/timing.py`). Within a micro batch the weights do not change: its samples could follow each other through the chain, or travel in one frame. The price is memory (every node keeps what the backward pass needs for each sample in flight), and what a sample leaves for the next one (the dropout generator, kept recurrent state) limits the models. The result must stay the bits of one device. |
| D7 (C) | A second way to distribute: the same model on every device | Edgeist splits one model by layers. The boards with sensors each see data of their own; averaging the weights of devices that train the same model (federated averaging) is the other established way. Much of it is there: the trainable image travels (`ReadTrainable`, `WriteTrainable`), a commit is a two-phase commit. New: rounds, the averaging in a fixed order so that it can be reproduced, a device that is away for a round. |
| D8 (B) | Who may talk to a node | Frames carry a CRC and a session compares the settings of its nodes; nothing carries a key. Whoever reaches the ports can start a session, read and write the trainable image, teach a class (UDP 7012) or send status lines. That is right for a lab network and wrong for a WLAN in the field: at least a pre-shared key that authenticates every frame, better an encrypted transport (mbedTLS comes with ESP-IDF and with Bouffalo's SDK). Its cost in RAM, flash and time per frame has to be measured per board. |
| D9 (C) | The division chosen by a tool | The division is given by hand (`EDGEIST_BOARD_SPLIT`) or even; the control dashboard has "Fit by time". A planner as a library function with tests: board descriptions in (RAM, flash, speed, link), the division with the least time per sample that fits every node out, checked against measured clusters. |

### 2.5 Boards

| Board | Open |
| --- | --- |
| PSOC Edge E84 AI Kit | The DVP camera (OV7675) is not tested (no module was plugged in); the USB camera does not enumerate; the analog microphones are not supported; the Ethos-U55 is not used, and NNLite only by the firmware that measures it (U4); only the AI Kit is supported, not the evaluation kit or the HMI kit |
| FRDM-MCXN947 | The camera is written and not tested: its data lines share pins with the Ethernet |
| NUCLEO-N657X0-Q | A cluster node runs from RAM and needs the development boot (a jumper and RESET by hand before and after a test) |
| Sipeed M0S Dock | Cluster and static address (D3); the return address in fault reports of a task |
| ESP32 boards | `train_compare` on a single board; an ESP32 node on Ethernet (the lab bridge has the hardware and is not a node) |
| CodeCell C6, D1 Mini, Heltec WiFi Kit 8 | Not flashed since the lab's WLAN changed on 2026-11-23: they join it with their next build |
| Raspberry Pi Zero W | Its WLAN is set in its own system and still names an earlier network |
| Lab network | The ESP32-POE-ISO bridge is a stand-in for a WLAN router; its Ethernet runs at 10 Mbit/s; the Thing Plus is found by its USB socket (`usb_path`) |

### 2.6 Tools, tests and documentation

| | Work | Why |
| --- | --- | --- |
| T1 (B) | One description per board instead of tables in the tools | Section 3. |
| T2 (B) | Tests that compare the tables of the documentation with the code | The board table of `examples/train_compare/README.md` repeats four tables of `cluster_test.py` and is kept in step by hand; `nmcm/tests/test_file_format_doc.py` shows how such a test looks. |
| T3 (B) | The WLAN links in the time model of the control dashboard | Their round trips and rates were measured in an earlier network, not through the lab bridge. |
| T4 (B) | Runs on the boards without a person | `cluster_test.py`, the showcase and the control dashboard build, flash and compare; a nightly run on the lab PC (or a self-hosted runner, issue 14 of the repository) would report regressions on hardware. Needs the N657 without its jumper (2.5). |
| T5 (C) | Measurements that are missing | int8 against fp32 per sample on a board; the reference models of [`memory_budget.md`](memory_budget.md) with trained weights; a provoked ECC error of the checkpoint flash. |
| T6 (C) | Documentation | [`stm32h563zi.md`](stm32h563zi.md) is the reference of the firmware settings of every board and should be a page of that name; the German porting guide has no chapter for the Sipeed M0S Dock; the three German snapshots of 2026-11-18 have no sources and describe a state without hardware. |

### 2.7 Structure of the code

Found in the second pass. Each row names what repeats today and what one definition would be.

| | Work | Why |
| --- | --- | --- |
| G1 (B) | One table of layer kinds | A layer kind is named in three `switch` statements of `model_runtime.cpp` (which kinds a training can pass, the forward pass, the backward pass), in the reader (`model_format.cpp`, two tables in `model_format.hpp`), in the plans, and in 28 Python modules outside the tests (exporter, golden model, `validate_model.py`, the backends of `train_compare`). One descriptor per kind (header, shapes, parameter blocks, what the backward pass needs, the two kernels) in a table that the runtime walks, and a Python side that reads or checks the same table, as `nmcm/tests/test_file_format_doc.py` does for the format. A new layer (U8) is then a descriptor, a kernel and a golden case, and a firmware can link the kernels of its model only. |
| G2 (B) | One application, several sources of data | `app_default.cpp`, `app_sensors.cpp` and `app_camera.cpp` each set up the model, the checkpoints and the runtime, and the last two parse the same commands (`info`, `watch`, `label`, `save`, `forget`). `app_common.hpp` fixes a sample to 784 float32 values and a label. Wanted: a source of samples (records in flash, a window of sensor samples, a camera frame, the network), a preprocessing step, and one teachable model behind them; host tests with sources that play recordings. **A first part since 2026-11-25:** the sensor application takes its samples from its own sensors, from other boards over the network, or from both (`sensor_streams.hpp`), and runs alone or as a node of a cluster. It is a third copy of the cluster set-up of `app_default.cpp` and `app_train_compare.cpp`; the one application is still to be made. |
| G3 (B) | Settings at run time instead of at build time | Peers, node index, division, model and WLAN are CMake variables compiled into the firmware (`edgeist_board_config.h.in`): every test builds and flashes one firmware per board. One node firmware per board that gets its role and the division with the session, and its model over the network into a flash region with the A/B scheme of the checkpoints. Needs D8. The demo dashboard of 2026-11-25 lives with the build-time settings: a profile is one firmware build per board (about a minute for five boards), and its limits name this item. |
| G4 (B) | The arithmetic as a written contract | "The bits of the PC" rests on rules that are spread over comments and pages: the order of every sum, rounding a half away from zero, the float32 rescale of int8, the runtime's own `exp`, `log` and `tanh`. As one specification with test vectors in files, a second implementation (a vectorised kernel, a vendor's kernel library, an accelerator) gets a class: the same bits, or within k steps, as NNLite is within one. This is the method that U2 needs before any kernel is made faster. |
| G5 (C) | Drivers of a core family | The cycle timers of the six Cortex-M families are one file six times: 0 to 10 of about 38 lines differ (the header, the source of the tick, the unlock of the Cortex-M7's counter). Three families drive an external NOR flash through a port header of their own (`nor_port.h`, `psoc_edge_port.h`, `bl616_port.h`). `platform/cortex_m` for what the core defines, and one NOR driver on one port interface. |

### 2.8 Libraries of functions

What an application needs around the model and writes itself today.

| | Work | Why |
| --- | --- | --- |
| F1 (B) | Signal front end (`edgeist::dsp`) | A model for sound or vibration needs features, not samples: window, FFT, mel filter bank, MFCC, filters, statistics. A first piece exists since 2026-11-24: the sensor application can give the model the mean and the standard deviation of every channel over a window (`EDGEIST_BOARD_SENSOR_INPUT=statistics`, `boards/common/app/sensor_window.hpp`), which the gesture showcase needed; it has no twin in numpy, and nothing spectral exists: the two microphones of the PSOC Edge are one level each. Written like the kernels (float32, a fixed order of operations) with a twin in numpy, the features of a recording are the same bits on the PC and on the board, which is what lets a model trained on the PC run on the device unchanged. The vendors' libraries (CMSIS-DSP, ESP-DSP) as optional backends in the classes of G4. |
| F2 (B) | Sensor drivers with a table per board | `boards/common/drivers` holds drivers for nine parts (BMI270, BMM350, BNO085, DPS368, SHT4x, VCNL4040, BGT60TRxx, OV7675, SSD1306); the three boards with sensors each wire theirs by hand in a `sensors.c`. A table of sensor instances (bus, address, driver, channels) in the board description (T1) and one generic `sensors.c`. |
| F3 (C) | A display interface | Since 2026-11-25 a board with a display shows rows of text that the firmware hands to `board_display_rows()`: the class every model of the network recognises, with its probability, in large letters, and nothing else (`edgeist_net_result()`, `boards/common/firmware/edgeist_results.c`); the status lines it showed until then go to its console, and the log is gone. Implemented twice: the TFT of the MCBSTM32F200 (320 x 240) and the OLED of the Heltec WiFi Kit 8 (128 x 32); both showed the class of a CodeCell C6 on 2026-11-25, and three streams as three rows, confirmed by a look at the boards. Open: an interface with a few primitives (a bar, a curve), with which an application shows a class with all its probabilities or the loss of a training on the board itself. |
| F4 (B) | Methods of training beyond the three optimizers | Weight decay, a schedule of the learning rate, training of chosen layers or of biases only, a store of old samples against forgetting (the sensor application has one since 2026-11-24: it keeps the newest windows of every taught class in RAM and trains them along, without which the class taught first was lost; the default application has none, and the showcase with digits loses 4 points on the digits it knew: 97.9 to 93.7 %; open: the store for every application, across a reset, with a choice of what to keep), updated BatchNorm statistics (U7), a test on drift that starts a training. Each with a golden case, compared on the data of the showcase and of the sensor application. |
| F5 (C) | Measures on the device | Running accuracy, a confusion matrix, statistics of loss and time in a structure of fixed size that the telemetry (V1) reports. Today every application formats its own lines. A first piece since 2026-11-25: the sensor application counts every measurement it is taught (its length, its samples, its windows, the statistics of every channel; `measured`), in a structure of fixed size (`Measurement`, `ChannelStatistic` in `boards/common/app/sensor_window.hpp`). |
| F6 (B) | Reference models with reference results | The models of real size are planned and initialised, not run with trained weights (`doc/verification.md`). The four tasks of MLPerf Tiny (keyword spotting, visual wake words, image classification, anomaly detection) use layers that the runtime has. As Edgeist models with accuracy, time, RAM and flash per board they are the yardstick against other frameworks. Needs F1 for the keyword features and E5 or E6 to read the models. |

### 2.9 Method and quality

| | Work | Why |
| --- | --- | --- |
| Q1 (B) | Tooling that matches the code | `.clang-tidy` asks for camelBack functions and members with `m_`; the code has snake_case and a trailing underscore, so the file cannot be applied and no job runs it. `cmake/functions.cmake` and `cmake/config.h.in` are included by nothing. `scripts/` holds helpers of the first version, one of which prints "Hello World" ten times. `lint.yml` checks that Python compiles and CMake configures. Per file: adapt and run in CI (the format, clang-tidy with the naming the code has, spelling, commit messages), or delete. |
| Q2 (B) | Coverage, measured | No build measures which lines and branches the 101 tests execute. A preset with coverage and a report per directory. Expected gaps: the platform drivers beyond their sector arithmetic and the firmware's network layer. |
| Q3 (B) | Fuzzing the readers | Four readers take bytes from outside: the model image (`ModelView::validate`), the frames of the cluster protocol, the checkpoint slots, the command lines on UDP 7012. They are tested with hand-made broken inputs. A fuzz target each, with the sanitizers that are presets already and the test models as seeds. |
| Q4 (C) | Test cases instead of test programs | A CTest entry is a whole program with macros of its own (`tests/test_support.hpp`): a failure names a line, CI names a program. A header-only test framework gives every case a name, a filter and a line in a report, without changing what is tested. |
| Q5 (B) | A benchmark with a history | Timings are sentences in READMEs, measured by hand on different days. One program per board that runs fixed models (F6) and prints one record (model, type, ms per sample for inference and training, peak of the arena, flash); the lab run (T4) keeps the records, a page shows them over time (V8). |
| Q6 (C) | Energy per inference and per training step | Not measured. A method with a current probe at the supply jumper of a board and a pin that marks the measured section; the numbers beside those of Q5. |
| Q7 (B) | Every board built by a machine | CI builds the six Arm boards. The boards on Espressif's SDKs, the M0S Dock and the cross build for the Raspberry Pi need toolchains that were installed by hand on one PC. A container image per SDK and a job each. |
| Q8 (C) | Firmware without its board | No test runs a firmware without hardware. QEMU and Renode model some of the cores (Cortex-M33, Cortex-M7, RISC-V): the default application in an emulator would test start-up code and linker scripts in CI. Which boards an emulator models well enough has to be found out first. |
| Q9 (C) | A reference of the API from the headers | The headers carry their documentation as comments; nothing generates a reference from them. |

### 2.10 Visualisation

Today: the showcase dashboard (port 8090: nodes, model, who computes what, the run of
`examples/showcase`) and the control dashboard (port 8091: configure a test, check memory,
predict time, run). Both are servers on Python's standard library that the page asks every one
or two seconds; what they show of a run comes from a state file and from parsed console logs.

| | Work | Why |
| --- | --- | --- |
| V1 (B) | Telemetry from the firmware | A board tells the network its address, lines of status text and, from the camera, frames. What a view needs is on the console only: the loss of a step, the time of every layer (`set_layer_observer()` exists), the peak of the arena, the frames of a node (`NodeStats`), the layers in the accelerator (`RuntimeStats`). One format of events on the stream port (text lines first), written by a small module that every application uses. Everything below builds on it. |
| V2 (B) | One dashboard, events instead of polling | Three servers and three pages since 2026-11-25 (showcase, control, demo; the last two with about a thousand lines of JavaScript each) share the lab code, the planner and a stylesheet by import. One server with views (lab, test, run, results) that pushes events to the page (server-sent events need no library). |
| V3 (B) | Recording and replay of a run | A run exists while it runs. Its events in a file make it a recording: the dashboard plays it without a board, for teaching, for a talk, for the figures of a thesis, and as the test data of the dashboard itself. |
| V4 (B) | The path of a sample through the cluster | Where the time of a sample goes (which node computes, which link carries, who waits) is predicted by the time model and never shown as measured. From the events of V1 with a time stamp per frame: a timeline per sample, measured beside predicted. |
| V5 (B) | Teaching in the browser | Sensor and camera applications are taught with command line tools (`sensor_teach.py`, `camera_stream.py`). A view with the live signal or picture, the prediction, and a button per class that sends `label <k>`; `save` and `forget` beside it. **Done on 2026-11-25 for the sensor application:** the *Training* section of the demo dashboard ([`boards/common/tools/demo_dashboard`](../boards/common/tools/demo_dashboard/README.md)): the class and the probabilities of every stream, a button per class to teach and to check, a guided session, `save` and `forget`; its models are defined there layer by layer; and what was recorded so far, counted by the head (`measured`): the measurements with their samples, windows and lengths, and of every channel the mean, the deviation and the range of every class, as numbers and as pictures. Open: the signal itself as a curve, and the camera application. |
| V6 (C) | Memory as a picture | The planner knows every buffer of the arena and the regions of the flash (model image, trainable image, checkpoint slots A and B) and prints them as a list. A map per node shows why a division does not fit. |
| V7 (C) | The same bits, made visible | The property that sets Edgeist apart is a line of a log ("identical"). A digest of every layer's output per node, as a row of fields that are equal or not, shows it, and shows where two runs part. |
| V8 (C) | Results over time | The records of Q5 as a table board x model and as curves over the commits. |
| V9 (C) | The boards' own displays | With F3: the class and its probabilities, or the curve of the loss, on the TFT and the OLED. |

### 2.11 Showcases

What can be shown with the boards, sensors and displays of the lab; `examples/showcase` (train
on the PC, retrain the head on a board, bit for bit) exists, and since 2026-11-24
`examples/gestures` (S1). In the order of effort:

| | Showcase | Boards | What is there | What is missing |
| --- | --- | --- | --- | --- |
| S1 | A board learns gestures, the displays show the class | CodeCell C6 (BNO085) or PSOC Edge (BMI270); MCBSTM32F200 and Heltec WiFi Kit 8 as displays | **prepared on 2026-11-24**: [`examples/gestures`](../examples/gestures/README.md) (`prepare.py` builds and flashes, `run.py` leads through teaching, checking and saving). The sensor application learns classes over the network, one after the other, and keeps them in a checkpoint; the class goes into the network with its name, and both displays show it (until 2026-11-25 as a status line among the others; since then as a result, the only thing the displays show). The preparation found that two things were missing and added them: the statistics of a window as model input (shaking is not learned from the samples in seconds) and rehearsal (without it the class taught last wins) Since 2026-11-25 also as profiles of the demo dashboard: on one board, one model split over the CodeCell C6 and the PSOC kit, and both as sources of raw values for three boards that compute (run on the boards that day) | one session with the movements done by a hand (both displays showed the class on 2026-11-25) |
| S2 | The camera learns objects | Raspberry Pi Zero W (OV5647), a screen with VLC or a browser | everything: MobileNetV3-Small at 1.3 s per frame, classes learnt over the network, the frames with their predictions as a video | the same view (V5) |
| S3 | Presence by radar | PSOC Edge (BGT60TR13C: distance and motion), a display board | the sensor application with the radar's two channels among its 16 | a model taught for it; a recording to repeat the demonstration |
| S4 | The NPU on and off | PSOC Edge | the measurement firmware: 8.0 against 19.2 ms per sample | a switch in the shared applications (U4) and a view (V1) |
| S5 | A machine that sounds or shakes differently | PSOC Edge (BMI270, microphones), a fan or a small motor | training with the mean squared error; `Linear` layers for an autoencoder | the features (F1), an application mode that learns "normal" without labels and reports the distance |
| S6 | Digits on paper, classified by the cluster | Raspberry Pi Zero W (camera), the five Ethernet boards, the PC | the showcase and the camera driver | the camera as the source of the cluster's samples (G2), cutting a digit out of a frame |

S1 is the proof of concept that needs nothing new and shows the three things a visitor does not
expect of a microcontroller: it learns on the device, it keeps what it learnt across a reset,
and a second device shows the result. S5 is the one with an application behind it.

## 3. Adding boards more easily

### 3.1 What is generic already

The application, `main()`, the network layer with its services and the cluster transport are
shared by all boards (`boards/common`); a board implements small C interfaces
([`../boards/README.md`](../boards/README.md), "Layers"). An ESP32 board has little of
its own: 83 lines of `board.c`, 41 of `network.c`, its SDK configuration and two wrappers,
about 270 lines besides its README.
A bare-metal board adds start-up code, a linker script, an Ethernet driver and the vendor's
HAL.

### 3.2 What repeats or is scattered

Measured on the thirteen boards:

- **Copied files.** `startup/sysmem.c` is the same file in five boards; `startup/syscalls.c`
  exists in seven, four of them identical.
- **Tables of boards in the tools.** A new board is entered in `CMakePresets.json` (three
  presets), in the help text of `EDGEIST_BOARD`, in four tables of
  `examples/train_compare/cluster_test.py` (flash and RAM for a node, RAM per peer, most nodes)
  and its lists of flash methods, in the lab files, in `resources.py` and `timing.py` of the
  control dashboard (title, chip, core, link, linker script and its regions, link times), in
  `examples/showcase/run.py` and in `boards/common/tools/net_addresses.py`.
- **Tables of boards in the documentation.** The top-level `README.md`, `boards/README.md`
  (two tables), `examples/train_compare/README.md`, the German handbook, quick start, cheat
  sheet and porting guide.
- **A board's SDK in the shared build code.** `boards/common/cmake/EdgeistFirmware.cmake`
  names Bouffalo's SDK in fifteen lines.

### 3.3 Proposal

1. **`boards/<name>/board.json`**, one description per board, read by every tool: title, chip,
   core and clock; link (Ethernet, WLAN); how it is built (preset, ESP-IDF, ESP8266 SDK,
   Linux) and flashed; its console; the name it announces; its linker script and which region
   is RAM, flash and checkpoint storage; the budgets of a cluster node and the most nodes;
   measured link times with their date. `cluster_test.py`, the dashboards, the showcase and
   `net_addresses.py` read it; their tables go.
2. **The documentation follows the descriptions**: the board tables are generated from them, or
   a test fails when a table and a description differ (T2).
3. **Presets beside the board**: `boards/<name>/presets.json`, included by
   `CMakePresets.json` (its version 6 allows `include`).
4. **Shared start-up code**: `sysmem.c` and the common part of `syscalls.c` in
   `boards/common/startup/`.
5. **`tools/new_board.py <name> --like <board>`** copies the closest board, renames it and
   writes the description, the presets and a README with the bring-up checklist.
6. **A bring-up firmware**, `EDGEIST_BOARD_APP=selftest`: LED, console, tick, device ID, erase,
   write and read of the checkpoint storage, cycle counter, link, address, echo, each with a
   PASS or FAIL line; a script flashes it and reads the lines. It turns the stages of
   "Adding a board" into one run and is the smoke test of a nightly lab run (T4).
7. **Measured budgets**: a mode of `cluster_test.py` that builds a node for the board, reads
   its map file and its log and writes the budgets into the description, instead of a
   measurement by hand per board.
8. **SDK code out of the shared build file**: what `EdgeistFirmware.cmake` knows about one SDK
   moves into a file of that SDK (`boards/common/cmake/EdgeistBouffalo.cmake`), as
   `EdgeistEspIdf.cmake` does for Espressif's.

With 1 to 5 a new board of a known chip family is its directory and nothing else. A new chip
family still needs its `platform/<family>` (checkpoint flash, cycle counter) with a host test
of its sector arithmetic, and a new network stack its backend under `boards/common/network`.

### 3.4 What the second pass adds

1. **Less to write for a new chip family** (G5): the cycle counter of a Cortex-M core and the
   checkpoint driver of an external NOR flash are written once; a family then adds only what
   its internal flash needs.
2. **Sensors and displays in the description** (F2, F3): a board with a known sensor names it
   in `board.json` (bus, address) and writes no driver code.
3. **A board outside the repository**: `EDGEIST_BOARD` names a directory under `boards/`.
   `EDGEIST_BOARD_DIR=<path>` would let a product's board live in the product's repository
   and use `boards/common` from here.
4. **Edgeist inside another build system**: the runtime and the distributed library are plain
   CMake targets (the runtime installs an export set). A CMake package, an ESP-IDF component
   and the `edgeist.mk` of section 5.3 let a project that has its board support already
   (ModusToolbox, STM32CubeIDE, ESP-IDF) use the libraries without a board directory here.
   For inference alone that needs no port at all.
5. **Zephyr as one more platform**, beside bare metal, the two Espressif SDKs, Bouffalo's SDK
   and Linux: its network on the socket layer (`boards/common/network/sockets`), its flash map
   behind a `FlashDriver`, its sensor interface behind `edgeist_sensors.h`. One port then
   covers every board Zephyr supports. By Zephyr's documentation of 2026-11-22 these are the
   two NUCLEO boards with internal flash, the NUCLEO-N657X0-Q, the FRDM-MCXN947, the ESP32 and
   ESP32-C6 chips and the PSOC Edge kit (its WLAN and its radar were not listed); not the
   MCBSTM32F200, the ESP8266 and the Raspberry Pi Zero W. A trial on one Ethernet board,
   compared with the hand-written port in flash, RAM, speed and lines of code, would decide.
6. **A firmware in an emulator** (Q8) as the first step of a port: start-up code and linker
   script are tested before the board is on the desk.

## 4. Back into the repository

### 4.1 Where things are

| | State |
| --- | --- |
| Repository | `github.com/fhooe/Edgeist`, public, MIT; `main` is `c31c625` (2026-08-06) |
| `b2e0b92` (2026-07-01) | "full edgeist v2 refactor": replaced `desktop_application/` by `runtime/`, deleted `examples/legacy/` (firmware for the STM32F413 and STM32H7A3 with a W5500, 2,985 files) and `examples/stm32-h563zi/` (STM32CubeMX project with lwIP), added the golden model and the tests |
| Branch `feat/restore-v2-lost-features` | 13 commits on `c31c625` that brought the dropped features back ([`restore_plan.md`](restore_plan.md)); pushed on 2026-11-26 as the first 13 commits of `feat/models-boards-cluster` |
| This tree | Continues that branch in content: MobileNet, LSTM and GRU, thirteen boards, WLAN, the tools. Until 2026-11-24 a folder without Git and without the repository's dot files; since then the branch `feat/models-boards-cluster`, pushed on 2026-11-26 and proposed for `main` as a pull request (section 2.1); most of its files are vendor code under `boards/` |
| Open issues | 6 "Implement Residual Connections": done here (`Add`, gradient sums at forks); 7 "Optimize Training and Inference": U2 |

### 4.2 This tree

Steps 1 to 4 were carried out on 2026-11-24, in place: the folder itself became the
repository, so nothing had to be copied. Step 5 began on 2026-11-26: the branch was pushed and
the pull request opened; whether the workflows are green is the state of its checks.

1. Clone the repository, fetch the branch of the restored features from its bundle and create a
   branch on it. Its 13 commits stay as history.
2. Do R2, R4 and R5 in the tree, then copy the tree over the branch without `build/`, `.venv/`,
   `.claude/`, `generated/` and the credential files.
3. Keep the dot files of the branch (R3) and extend `.gitignore`.
4. Commit in parts that can be read: runtime, distributed library, exporter, tests and tools,
   examples, `platform/`, `boards/common`, one commit per board, tools of the lab,
   documentation. The sections of `CHANGELOG.md` give the messages; the repository checks
   them with commitlint.
5. Update the workflow (R6) until it is green, then open the pull request. A change of this
   size cannot be reviewed line by line: the review is the test results, the verification
   table (`doc/verification.md`) and this page.

### 4.3 Branches that start before the refactoring

Three branches of the repository were never merged. All three change files of
`desktop_application/`, which `b2e0b92` deleted, so none can be merged or rebased.

| Branch | Content | What to do |
| --- | --- | --- |
| `pointer_rework` (2025-12-04, one commit, "currently not functional") | `shared_ptr` instead of raw pointers for the model buffers of the desktop program | Nothing to take over: the runtime owns no model memory. A model is a `ModelView` on spans of the caller, and no call allocates after `init`. Close the branch. |
| `refactor/modernize-cpp` (2026-01-29, one commit) | `std::vector` and `std::filesystem` for loading the model files in `main.cpp`; an import fix in `nmcm_parser` | Nothing to take over: `examples/desktop` loads files in this way, and the parser's entry point was rewritten. Close the branch. |
| `refactor/container_build_rework` (2026-05-26, two commits) | `build.sh`: generate a model, pack MNIST, export, build and run the desktop program, with stamps to skip finished steps; `unique_ptr` in the layer headers; build output committed by mistake (CMake cache, objects, binaries, Boost libraries) | Take over the idea, not the code: one command from a PyTorch model to a trained result. Here that is the guided tour of `examples/train_compare` and `examples/showcase/prepare.py`; a script `scripts/quickstart.sh` that runs the tour, and the same call as `postCreateCommand` of the devcontainer, would close the gap. Never merge the branch itself. |

Work that others based on a state before `b2e0b92` and did not push has the same problem. The
way in is by function, not by file:

| Before the refactoring | Here |
| --- | --- |
| `desktop_application/include/*.h`: layers as header-only classes that own heap memory | `runtime/src/layers/`, `runtime/include/edgeist/runtime/`: kernels on spans, memory from an arena |
| `desktop_application/src/main.cpp` | `examples/desktop` |
| `examples/legacy/MC-Code/Allgemein/Retraining` (protocol, weight update) | `distributed/` (protocol, coordinator, worker) |
| `examples/legacy/MC-Code/Allgemein/W5500` | `distributed/transports/w5500`, `third_party/wiznet_iolibrary` |
| `examples/legacy/MC-Code/STM32F413`, `STM32H7A3` (STM32CubeMX and Keil projects) | no board yet: each would be a directory under `boards/`, and the first hardware for D2 |
| `examples/stm32-h563zi` (STM32CubeMX project, lwIP) | `boards/nucleo-h563zi`, `boards/common/network/lwip`, `third_party/lwip` |
| `nmcm/generator`, `packer`, `parser`, `checker` | the same packages; the exporter behind them is new (`nmcm/common`, [`exporter.md`](exporter.md)) |

For each such piece of work: name what it does that this tree does not, write that as a module
of this tree with a test against the golden model or on the host, and leave the old files
behind. A new layer follows [`testing.md`](testing.md), section 6; a new board section 3 above
and `boards/README.md`, "Adding a board".

## 5. PSOC Edge

### 5.1 How it is integrated now

`boards/psoc-edge-e84-ai` is a board like the others, for the PSOC Edge E84 AI Kit
([its README](../boards/psoc-edge-e84-ai/README.md)). It is built with CMake and
`arm-none-eabi-gcc` (preset `psoc-edge-e84-ai-release`), not with ModusToolbox's build system:

- **Two programs.** The chip's boot firmware starts the *starter* (`starter/`, secure, on the
  Cortex-M33): clocks, protection units, pins, then the Cortex-M55. Edgeist runs non-secure on
  the Cortex-M55, from the SoCMEM, with FreeRTOS.
- **Infineon's libraries as sources.** `drivers/` holds the device support library
  (`mtb-dsl-pse8xxgp`: PDL and HAL), the board support package, FreeRTOS, the WLAN host driver
  with the firmware of the radio, and emUSB-Host. They are the libraries ModusToolbox fetches,
  copied as files and compiled by the board's `CMakeLists.txt`.
- **Edgeist's interfaces.** `board/` implements `edgeist_board.h`, the sensors and the camera;
  `network/` puts the WLAN under the lwIP layer of the Ethernet boards; `platform/psoc_edge`
  keeps the checkpoints in the QSPI flash. The heap continues in the 16 MiB HyperRAM.
- **Flashing** through the KitProg3 with OpenOCD of ModusToolbox's programming tools
  (`tools/flash.sh`).

Run on the kit: inference, retraining, checkpoints, `train_compare`, WLAN, the sensor
application, a cluster node. Of the two NPUs, NNLite computes the int8 `Linear` and `Conv2d`
layers of an inference for an application that asks for it (section 5.3); the Ethos-U55 is not
used.

### 5.2 The earlier work

A ModusToolbox 3.7 application of August 2026 (folder `EdgeistApplication`, not part of the
repository), made from Infineon's empty application for the PSOC Edge with its three projects
(secure Cortex-M33, non-secure Cortex-M33, Cortex-M55) and the board support packages of the
evaluation kit, the AI kit and the HMI kit. Its Cortex-M55 project compiles a copy of the
runtime of `c31c625` that it extends by two things:

- **An accelerator interface and a backend for NNLite.** `edgeist::InferenceAccelerator` (can a
  layer run in hardware; run it) and a policy in the configuration: software only, hardware
  where possible, hardware required. `PSoCEdgeNNLiteAccelerator` (686 lines) drives the NNLite
  NPU through Infineon's PDL: int8 `Linear` and `Conv2d` (one group, no dilation) in inference;
  it reorders tensors and weights into NNLite's layout, converts the bias to 32 bits, keeps its
  workspace in memory the NPU can reach as a bus master, and handles the data cache. Training
  stays in software.
- **A "distributed foundation"** inside the runtime: partitions, a protocol, a session, a
  transport with hooks that a board has to fill in. The recommendation was Edgeist on the
  Cortex-M55 and the network on the Cortex-M33, joined by Infineon's IPC.

### 5.3 What to take over, and how

**The accelerator is taken over (2026-11-24)**: the five steps below are done, and
[`hardware_acceleration.md`](hardware_acceleration.md) is their page. Measured on the kit with
the int8 MobileNetV1 of `train_compare`: 8.0 ms per sample with NNLite, 19.2 ms in software; every
layer within one quantisation step of the software for the same input. Two things came out
differently from the plan: the starter has nothing to change at the NPU's bus masters (the chip's
boot firmware owns them and leaves them where the SoCMEM is open for them), and the order of the
NPU's buffers in memory matters (with the bias behind the weights it computed wrong values for
some layers; section 3.5 of that page).

| Earlier work | Here | Action |
| --- | --- | --- |
| Accelerator interface, NNLite backend | `edgeist::InferenceAccelerator` in the runtime, `NnliteAccelerator` in `platform/psoc_edge` | Taken over (below) |
| Distributed foundation | `distributed/`: protocol, coordinator and worker, four transports, run on boards | Do not take over. Its split of the two cores is not needed either: the WLAN runs on the Cortex-M55 here. Its function that weights partitions by the cost of the layers has a counterpart in the control dashboard ("Fit by time") |
| ModusToolbox project, three kits | CMake, the AI kit only | Optional (below) |
| Global quantisation scales of version 2.0.0 | scales and zero points per tensor, weight scales per channel, in the model | The backend was written for them: a multiplier per output channel from the model's scales |

The accelerator, in steps (all done):

1. **Interface in the runtime**: the forward pass of `Linear` and `Conv2d` asks an accelerator
   before it runs its kernel, in inference only; a counter says how many layers ran in
   hardware. Off by default. A host test with an accelerator that calls the software kernel
   checks the policy and the fallback.
2. **Backend in `platform/psoc_edge`**, not in the runtime: the earlier file is the starting
   point. To change: the output scaling from the scales of the model (per tensor, per channel)
   instead of the global ones, zero points other than zero refused or handled, the float32 bias
   of this format converted to 32-bit accumulator units, fused activations as clamps. The PDL
   driver `cy_nnlite.c` is in `drivers/` already.
3. **Starter**: give the NPU and its clock to the non-secure side (`starter/protection.c`), and
   place the workspace in the SoCMEM.
4. **On the kit**: the int8 MobileNetV1 of `train_compare` in software and in hardware, outputs
   compared with a tolerance of one step, time per sample for both.
5. **Document the consequence**: results of an accelerator are not the bits of the PC. The
   comparisons that require identical bits (`train_compare`, the single-process check of a
   cluster) run with the accelerator off, or compare with a tolerance.

The Ethos-U55 of the Cortex-M55 is a different kind of work: it executes command streams that
Arm's Vela compiler produces from a model, so it needs a path in the exporter, not only a
backend.

A ModusToolbox user can get this tree without the board directory: a file `edgeist.mk` that
adds the sources of the runtime and the distributed library to a ModusToolbox project, as the
Makefile of the earlier application does by hand, would let the evaluation kit and the HMI kit
use Edgeist through their own board support. The earlier application then becomes an example
of that file, with its `edgeist_task.cpp` adapted to this runtime's calls.

## 6. Suggested order

1. R1 to R6: the tree in the repository with a green CI. Everything else is easier to review
   and to share from there.
2. T1 and T2 with the proposal of section 3: later boards cost less, and the tables stop
   drifting.
3. U1, U3 and D1: small, known corrections.
4. U2 with measurements first: the path to speed in software. (U4, the path through the NPU of
   the PSOC Edge, is done: 2.4 times as fast for the int8 MobileNetV1 of `train_compare`.)
5. D2 and D3 on the lab's boards, with T4 so that they keep running.
6. Of the second pass: G1, G2 and G3 change structure and come before new layers, new
   applications and larger lab runs; G4 comes before U2; V1 before the other rows of 2.10; D8
   before G3 leaves the lab. S1 needs nothing and can be shown at once.
   [`de/edgeist_masterarbeit.pdf`](de/edgeist_masterarbeit.pdf) groups these rows into work
   packages with their effort and proposes three ways to cut a thesis out of them.
