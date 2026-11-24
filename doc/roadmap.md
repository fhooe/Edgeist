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

**State of 2026-11-24: R1 to R6 are carried out locally. Nothing is pushed.**

- **R1.** The folder is a Git repository. The tree is the branch `feat/models-boards-cluster`:
  24 commits (one per area and one per board) on `feat/restore-v2-lost-features`, which is 13
  commits on `main`. The remote `origin` has no address to push to; set it when the points
  marked *open* below are settled: `git remote set-url --push origin https://github.com/fhooe/Edgeist.git`.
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
  generated HTML documentation (`drivers/*/docs`, 70 MB) is ignored. The repository holds 152 MB
  in 4,680 files.
- **R5.** By the licence texts in the tree: emUSB-Host, mtb-srf and wifi-resources are under
  Infineon's end user licence agreement, which allows distribution as firmware on Infineon's
  chips only. They are not in the repository; `boards/psoc-edge-e84-ai/tools/fetch_drivers.py`
  fetches them from Infineon's repositories at the releases the board uses and checks every
  file against `drivers/fetched.sha256` (the 46 files are byte for byte those of Infineon's
  releases). `se-rt-services-utils` and `cy_tdm.c` of the PDL name the same agreement and are
  left out; the firmware does not use them. Everything else is under Apache-2.0, BSD-3-Clause
  or MIT, or is a binary that its vendor distributes with such an SDK: the firmware of the
  CYW55513 (permissive binary licence) and the MAC and RF libraries of Bouffalo's SDK.
  *Open:* this is a reading of the licence texts, not legal advice; whoever answers for the
  repository has to confirm it before the first push, the two binaries in particular.
  `boards/common/drivers/lan8742` (STMicroelectronics) refers to a `LICENSE` file that was not
  copied with it.
- **R6.** `build.yml` runs, in Debian 13, the five host presets, the three Python suites with
  the PyTorch of `requirements.txt`, and the release firmware of the six Arm boards (with the
  fetch for the PSOC Edge); `lint.yml` compiles all Python of the repository. *Open:* they run
  on GitHub only after a push. Their commands were run on a clean export of the branch: the
  `host-release` preset (95 tests at that time, no warning); the Python suites with numpy 2.3 and PyTorch 2.8
  (305, 111 and 58 tests; 15 of the control dashboard's need exported cases in `build/` and
  skip themselves); the six firmware builds, without a warning and with the check that the
  libraries are compiled with `-fno-exceptions -fno-rtti`; the cluster-node and inference-only
  variants of the NUCLEO-H563ZI; and the PSOC Edge build stopping with the name of the fetch
  script while the three libraries are missing.

### 2.2 Runtime

| | Work | Why |
| --- | --- | --- |
| U1 (B) | `MemoryPlanner::estimate` refuses what `init` refuses | Training the weights of a `Conv2d` layer with weight scales is planned by `estimate` and refused by `init` (`model_runtime.cpp`, `README.md` "Limits"). |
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

### 2.4 Several devices

| | Work | Why |
| --- | --- | --- |
| D1 (B) | A node retries after a foreign hello | A node that is answered by a peer of another cluster (another node count) gives up for good; `cluster_test.py` works around it by flashing the coordinator's default firmware first. Proposed, not done. |
| D2 (B) | The W5500 transport on hardware | Compiled everywhere, never run ([`transports.md`](transports.md) has the manual test). The boards of the repository's first version used this chip (section 4.3). |
| D3 (B) | Larger clusters on boards | Six boards ran together (2026-11-23); `lab_mixed.json` with all thirteen (eleven nodes at most) is only built. The Sipeed M0S Dock has not run in a cluster, nor with a static address. |
| D4 (C) | Topology and repair | The nodes form a chain; there is no retransmission layer; with partition images no other node can repair a node that lost its checkpoints. |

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

## 4. Back into the repository

### 4.1 Where things are

| | State |
| --- | --- |
| Repository | `github.com/fhooe/Edgeist`, public, MIT; `main` is `c31c625` (2026-08-06) |
| `b2e0b92` (2026-07-01) | "full edgeist v2 refactor": replaced `desktop_application/` by `runtime/`, deleted `examples/legacy/` (firmware for the STM32F413 and STM32H7A3 with a W5500, 2,985 files) and `examples/stm32-h563zi/` (STM32CubeMX project with lwIP), added the golden model and the tests |
| Branch `feat/restore-v2-lost-features` | 13 commits on `c31c625` that brought the dropped features back ([`restore_plan.md`](restore_plan.md)); exists as a Git bundle, not pushed |
| This tree | Continues that branch in content: MobileNet, LSTM and GRU, thirteen boards, WLAN, the tools. Until 2026-11-24 a folder without Git and without the repository's dot files; since then the branch `feat/models-boards-cluster` of a local repository, not pushed (section 2.1): 4,680 files and 152 MB, most of it vendor code under `boards/` |
| Open issues | 6 "Implement Residual Connections": done here (`Add`, gradient sums at forks); 7 "Optimize Training and Inference": U2 |

### 4.2 This tree

Steps 1 to 4 were carried out on 2026-11-24, in place: the folder itself became the
repository, so nothing had to be copied. Step 5 needs a push.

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
   table of `README.md` and this page.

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
