# Edgeist control dashboard

A web page on which tests of the lab are configured, checked and run: give it a model, choose the
boards that run it (one controller, or several in the network), divide the layers among them,
choose inference only or retraining, and see at once whether every node fits its board, for
inference and with retraining. Tests are saved on this PC and loaded again from a menu. A saved
test whose model has a data set and a recipe (a train_compare case) is built for its boards and,
when asked for, run on them, with the steps of `examples/train_compare/cluster_test.py`
([Running a test](#running-a-test)).

It is developed apart from the showcase dashboard (`../edgeist_dashboard.py`, port 8090, which
shows a running showcase and stays as it is) and looks like it. A third one, the demo dashboard
([`../demo_dashboard`](../demo_dashboard/README.md), port 8092), puts demonstrations together
from boards with sensors, boards that run the model and boards that show the result; it uses the
lab part, the planner and the stylesheet of this one. The page here: the nodes on the left (Ethernet,
WLAN, the boards not available now folded away), the test, the model, the checks and the run on
the right.

Configuring and checking touch no board: the dashboard only listens for the boards'
announcements (UDP 7007), as the showcase dashboard does. *Build only* touches no board either;
only *Run on the boards* flashes, after a confirmation.

## Start

```bash
python3 boards/common/tools/control_dashboard/control_dashboard.py          # then open http://127.0.0.1:8091
```

| Option | Default | |
| --- | --- | --- |
| `--port` | 8091 | HTTP port (the showcase dashboard has 8090; both can run at once) |
| `--bind` | 127.0.0.1 | 0.0.0.0 serves the network too |
| `--data` | `build/control_dashboard` | folder of the saved tests and of the models given to the page |
| `--lab` | `examples/train_compare/lab_mixed.json`, `lab_5boards.json` | lab files with the boards (repeatable); the probe serials and MAC addresses of a lab come from `lab.local.json` beside them (`../lab_file.py`) and are read again when that file changes |
| `--host-build` | `build/host-release` | host build whose runtime library the planner is built against |
| `--no-listen` | | do not listen for the announcements of the boards |

It needs the host build of the repository (`cmake --preset host-release && cmake --build --preset
host-release`), Python 3 with numpy (as `examples/train_compare` uses it) and a C++20 compiler. No
download: the page has no external resources, the server is the standard library. The memory
plans come from `edgeist-plan-model` (`plan_model.cpp`), a small program on the runtime library,
which the server builds with `build_planner.sh` into `build/control_dashboard/bin` when it is
missing or older than its sources or the libraries (about two seconds).

## The page

* **Nodes** (left): this PC and the boards of the lab files, as on the showcase dashboard: online
  (their announcement, with address and WLAN signal), on a USB port of this PC (the serial number
  of their probe or their serial port), or neither. The ones that are neither are folded into
  *Not available now*; they can still be put into a test (it then warns). A board in the test
  carries its node number and layers and whether it fits. Which announcement is which board: the
  one with the board's `"mac"` (an optional field of a lab entry; the announcement says it; any
  separators and case; for an ESP board the base MAC that `esptool read-mac` shows, which the board
  announces as its station MAC, over Ethernet as base + 3, an ESP32-C6's EUI-64 as well), else
  the one from the board's own address (a node's static address; only where two or more boards of
  the lab files are of its kind), else, when the board is the only one of its kind in the lab
  files, the newest of its kind (a board announces from its node's address during a run and from
  DHCP with its default firmware: the newest one is where it is now). One MAC is one board: only its
  newest announcement counts; an announcement no longer online of a kind that is shown online is an
  older one of that board and is not listed. The lab files and the budgets of `cluster_test.py` are
  read again when one of them changes. Two or more boards of one kind (two NUCLEO-H563ZI) without
  `"mac"` cannot be told apart by their announcements (the same
  `board=`, DHCP addresses): none is guessed, the page marks them *which one?* and lists every
  announcement. On USB every board is its probe's serial number or its serial port; an ESP board
  with `"usb_path"` in its lab entry is its USB socket (`/dev/serial/by-path/...`: the ESP32 Thing
  Plus and the lab's ESP32-POE-ISO bridge have serial chips with one and the same by-id name). In a test
  and a run boards of one kind are separate boards anyway: each lab entry has its own name,
  address, probe, console and build folder; they share the budgets of their kind.
* **Node** (right, after a click on a board): what the board has and what the test takes of it,
  each as maximum, taken and available: the total memory (RAM), the memory available for a node
  of a test, the memory for inference, the memory for training, the flash for the model; a bar
  of the RAM (firmware, buffers for the other nodes, inference, more for retraining, free); how
  the RAM of the node is made up (the runtime's plan, item by item); the memory regions and the
  budgets with the file and line they come from.
* **Test**: name, one controller or the network, training (inference only; retrain every layer,
  the last layer, or from a layer on), optimizer (SGD, momentum, Adam), BPTT window (models with
  LSTM or GRU), notes; the boards in node order (node 0 is the coordinator) with the layers of
  each (the last layer of a node is chosen among the valid cuts) and its RAM for inference, its
  RAM with retraining and its flash against what the board has; *Divide evenly* (as the device
  program divides by default) and *Fit to the boards* (the division of `cluster_test.py`: the
  fullest board least full, in flash and RAM; it may reorder the boards behind node 0).
* **Model**: give a model to the page (its `model.hex` and `model_trainable.hex`, chosen or
  dropped), or choose one it already has, or one of the models in `build/` and `examples/`. The
  layers come from the model: kind, output shape, parameters, which are retrained in this test,
  where it may be cut, which node runs them.
* **Checks**: every error and warning as a sentence with its numbers. Errors: a node whose layers
  need more RAM for inference than its board has (*too many layers for inference*); a node that
  fits for inference but not with retraining; a partition image larger than the board's flash
  for a test; more boards than the model has parts; a board twice; a coordinator that
  `cluster_test.py` cannot use (an ESP board, the NUCLEO-N657X0-Q in RAM, no console); more nodes
  than a board's SDK allows; retraining an LSTM or GRU without a BPTT window. Warnings: a board
  not available now; a layout-2 model (every node then holds the complete images).
* **Run**: what stands in the way of a run (the test unsaved, errors, a model without a case, a
  training other than the case's recipe, another run, the boards in use), the lab file (its
  addresses and probes), subnet and gateway, how long to wait for the log, whether the boards keep
  their nodes; *Build only*, *Run on the boards…* (after a confirmation), *Stop*; then the phase,
  every node with its status, the arena measured on this PC and the memory of its linked
  firmware, the three results (one device on this PC, the cluster on this PC, the boards), the
  log, and the earlier runs. While a run is running the header says so.
* **Tests** menu: new test, open a saved test, save, save as, download as JSON, load from a JSON
  file, delete a saved test (it is moved to the trash folder). Ctrl+S saves.

## Running a test

A run takes the **saved** test (its file, not what the page has unsaved) and does what
`examples/train_compare/cluster_test.py` does for one scenario, with that script's functions
(imported by `run_test.py`, not changed), but with the boards, the order and the split of the test
instead of choosing them:

1. **Case**: the test's model must belong to a train_compare case, a directory written by
   `examples/train_compare/export_case.py` with the data set, the recipe and the PC reference
   (`pc_numpy.npz`). The dashboard finds it by the CRC-32 of the model files in the manifests of the
   cases in `build/` (`build/*/case`, `build/*/*/case`: the cases of every `cluster_test.py` run),
   also for a model given to the page by upload. The case is copied into the run's folder and
   the partition image of every node is written for the test's split. A run trains as the case's
   recipe says (mode, optimizer, BPTT window): a model with a case sets the test's training to it.
2. **This PC**: the device program on one device and as an in-process cluster of these nodes
   (`edgeist-train-compare --node-images`), both compared with the PC reference; the cluster run
   measures the arena of every node.
3. **Builds**: the firmware of every node (`EDGEIST_BOARD_APP=train_compare`, the peers of the lab
   file, the node's index and the split, the arena measured plus 15 % and 2 KiB), in
   `<data>/runs/builds/<board>` (built again incrementally by the next run). A node that does not
   link stops the run. On one controller: the firmware without peers, with the arena the case
   needs. *Build only* ends here: no board is touched, no status line is sent.
4. **Boards** (*Run on the boards*): the coordinator's board gets its default firmware first, old
   nodes in RAM (NUCLEO-N657X0-Q) or on the Raspberry Pi are stopped, the workers are flashed, then
   the coordinator while its console is captured, and its log is compared with the PC reference.
   The boards' addresses are checked first (`net_addresses.py`, as `cluster_test.py` does).
5. **Default firmware back** on every board that got a node, also when the run fails or is
   stopped (unless *keep the nodes* is set).

Safety: one run at a time. *Run on the boards* needs a confirmation on the page (`"confirm": true`
in the API) and is refused while another program uses the test's boards: a runner of many boards
(`cluster_test.py`, the showcase's `run.py`, `distribute_model.py`, another `run_test.py`) or a
tool of one of its boards (OpenOCD, pyOCD, the flash, console and SDK scripts of its directory, a
capture of its serial port; a debugger whose command line names no board counts for all). Other
sessions of the lab use the same boards: agree before a run. *Stop* ends the run with SIGTERM:
the builds and captures it started end with it (its process group), the boards that got a node get
their default firmware back. The NUCLEO-N657X0-Q runs its node from RAM in development boot (BOOT1
on 2-3, RESET); its own firmware starts again only in flash boot (BOOT1 back to 1-2, RESET). A run
whose N657 is not in development boot stops before any node is flashed: stopping an old node in its
RAM fails (OpenOCD: *examination failed*; so on 2026-11-23 at 14:58, before BOOT1 was moved).

A run's folder, `<data>/runs/<time>-<test>/`: `state.json` (what the page shows: phase, nodes,
results; `result.json` at the end), `run.log`, `test.json` (the test as it ran), `case/` (with the
partition images in `case/nodes/`), the logs of the host runs, of every configure, build and flash,
`board.log` (the coordinator's console) and the `compare_*.txt` reports.

`run_test.py` also runs by hand:

```bash
python3 boards/common/tools/control_dashboard/run_test.py --test build/control_dashboard/tests/<file>.json --build-only
python3 boards/common/tools/control_dashboard/run_test.py --test <file> --lab examples/train_compare/lab_5boards.json   # on the boards
```

(`--subnet`, `--gateway`, `--keep`, `--board-timeout`, `--no-address-check`, `--run-dir`,
`--data`, `--host-build`; `--help` says more.)

## Time per sample, and Fit by time

Edgeist runs a sample through the chain of nodes one at a time (`doc/distributed_protocol.md`):
node 0 computes its layers and sends a `Train` frame (the activations and the expected output) to
node 1, and so on; the last node computes the loss and the gradient goes back in `Backward` frames
as far as a layer in front is trained. For inference an `Inference` frame goes down and the model
output comes back in `InferenceResult` over every hop. The time of a sample is the sum of what
every node computes and what every frame takes, and spreading a model over more boards divides its
memory, not its time: MobileNetV3-Small took 19.7 ms per sample on one NUCLEO-H563ZI and 60.8 ms on
five boards (`examples/train_compare/README.md`, section 14.3).

`timing.py` models it, and the page shows it: the time of every node (compute, and the frames from
the node before it) in the node table, and the time of a sample (inference, and with retraining)
with what it is made of under the checks. *Fit to the boards* takes *by memory (cluster_test.py)*
or *by time per sample*: the division (and the order of the boards behind node 0) with the least
time per sample among those that fit every board in flash and RAM (every order up to six boards, a
swap search with more; the time of training when the test retrains).

| Part | Comes from |
| --- | --- |
| Work of a layer | its multiply-accumulates (Linear: its weights; Conv2D: its weights times its output positions; LSTM/GRU: their weights times the time steps), or its output elements for a layer without weights (pooling: its input elements); training adds twice the work of a trained layer and once that of every other layer from the first trained one on (the backward pass), and the update once per micro-batch |
| Speed of a kind of board | seconds per unit of work from a run of a whole model on that board alone: its inference time per sample divided by the model's work. Read from the single-controller runs of this dashboard (`<data>/runs/*/compare_boards.txt`; the newest one of a board counts, as its firmware changes) and from runs stated in the repository (PSOC Edge E84 AI Kit: MobileNetV1, 17.0 ms, a run of this dashboard; Sipeed M0S Dock: MobileNetV1, its run alone from this page (18.2 ms), else its README, read from the sentence that states the run ("64 samples evaluated in … s, 512 trained in … s"), so that it follows the README (78 ms per sample before the board was built with -O2); NUCLEO-H563ZI: MobileNetV3-Small, 19.7 ms, `examples/train_compare/README.md`; MCBSTM32F200: GRU, 27.2 ms, its README). A board without such a run has no time; a run of a case on it alone measures it |
| A frame | half the UDP echo round trip of each of the two boards plus its bytes over the slower of their TCP echo rates, measured from the laptop (`boards/README.md`, "Network"; the PSOC's, the Raspberry Pi's and the Sipeed's READMEs). Its bytes as the protocol has them: a 20-byte header, the fixed fields, 4 bytes per value |

It is a model calibrated with measurements, not a measurement: a layer's speed depends on its kind
(a depthwise convolution is slower per multiply-accumulate than a pointwise one), the network's
latency varies (in the phone hotspot, where the WLAN boards' round trips and rates were measured,
by up to 2 s), and the model has no fixed cost per sample.
The node panel shows each board's speed and network with their sources.

**Checked on the boards (2026-11-23).** MobileNetV1, run from this page on one board at a time,
gave the speeds of the NUCLEO-H563ZI (23.0 ms per sample), the NUCLEO-F767ZI (20.4 ms), the
NUCLEO-N657X0-Q (7.4 ms), the FRDM-MCXN947 (38.2 ms) and the Sipeed M0S Dock (19.7 ms, as built with
-O2 since that afternoon; 18.2 ms once its flash ran in quad I/O at 80 MHz); the PSOC's comes from its run alone (17.0 ms). The two runs of the same
model on several boards came before them and are not in them; the two on four boards came after:

| Run | Inference per sample: model, boards | With retraining: model, boards |
| --- | --- | --- |
| NUCLEO-H563ZI, NUCLEO-F767ZI | 23.88 ms, 23.13 ms (+3.2 %) | 24.08 ms, 23.30 ms (+3.3 %) |
| the five Ethernet boards | 17.61 ms, 15.92 ms (+10.6 %) | 18.27 ms, 16.21 ms (+12.7 %) |
| four Ethernet boards, *Fit by time*: H563 [0, 1), N657 [1, 12), MCXN [12, 13), F767 [13, 14) | 12.73 ms, 12.37 ms (+2.9 %) | 13.19 ms, 12.57 ms (+4.9 %) |
| the same four, divided evenly: H563 [0, 3), N657 [3, 7), MCXN [7, 10), F767 [10, 14) | 25.84 ms, 26.02 ms (−0.7 %) | 26.30 ms, 26.22 ms (+0.3 %) |

On the four boards *Fit by time* chooses the division of `cluster_test.py` (by memory): eleven of
the fourteen layers on the NUCLEO-N657X0-Q, the fastest board. Divided evenly, a sample takes 2.1
times as long on the boards, 2.0 times by the model. On the five boards (with the MCBSTM32F200) *Fit
by time* chooses another division than by memory (the N657 [1, 11), 13.9 ms by the model against
17.6), which has not run yet: the MCBSTM32F200 was off. Of the 17.61 ms of the five boards, 14.00
are compute and 3.61 the frames of four hops, which come from echoes measured from the laptop. `tests/test_timing.py` checks the model's parts, not these
figures (they need the runs' folders).

The checks also warn when the boards of a network test announce themselves from different /24
networks: they cannot reach each other. Until the afternoon of 2026-11-23 the WLAN boards of the
lab were in a phone hotspot, apart from the Ethernet boards in 10.42.1.x; since then they join
`edgeist-lab`, the WLAN of an ESP32-POE-ISO bridge on the lab switch, and are in 10.42.1.x as well
(their round trips and rates over it are not measured for the model yet).

## Where every number comes from

Nothing is estimated by the dashboard. The page shows each source with its file and line.

| On the page | Comes from |
| --- | --- |
| **Total memory (RAM)** of a board | The memory regions of the linker script of its firmware, read from the script (`boards/<board>/startup/*.ld`, `MEMORY`): NUCLEO-H563ZI, NUCLEO-F767ZI, NUCLEO-N657X0-Q, FRDM-MCXN947, MCBSTM32F200, PSOC Edge E84 AI Kit, Sipeed M0S Dock. A board without a linker script of its own: the memory of its chip as its README states it (ESP32 520 KiB SRAM, ESP32-C6 512 KiB, ESP8266 96 KiB of data RAM, Raspberry Pi Zero W 512 MiB). `resources.py` |
| **Available for a node** | `RAM_BUDGETS` of `examples/train_compare/cluster_test.py`, imported from there: the RAM a node of a test has for its arena, its trainable image and the heap of the runtime's tables, measured from the linked node firmware (the RAM region minus what the firmware takes besides them, minus 4 KiB of margin; the Ethernet boards on 2026-11-20 with five nodes, the PSOC and the Sipeed M0S Dock on 2026-11-23, the Sipeed's with the heap its WLAN took on the board; the ESP boards what `distribute_model.py` leaves them; the ESP8266 12 KB; the Raspberry Pi a limit of the script). In a test of *n* nodes minus (*n* − 1) × `PEER_RAM_BYTES` (a TCP window and connection of lwIP per other node: 6,004 bytes, the MCBSTM32F200 3,084; the Sipeed M0S Dock 512, a socket's mailbox and semaphore in its OCRAM, its windows are in the WRAM). A board of a lab file with its own `ram_budget` keeps it. |
| **For inference**, **For training** | The RAM of the node as `cluster_test.py` adds it (`train_compare/nodes.py`, `RangePlans.ram`): *firmware arena* + *trainable image* + *tables*. The arena is computed by `edgeist-plan-model` with the runtime itself: `MemoryPlanner::estimate()` for the node's layers (inference: `RuntimeMode::InferenceOnly`; training: the mode and optimizer of the test) + the sample buffers on node 0 + 256 bytes reserve + `Node::arena_bytes()` (the protocol buffers), composed as the train_compare firmware does (`node_requirements()`). Firmware arena: the arena plus 15 % and 2 KiB in whole KiB, as `cluster_test.py` sizes `EDGEIST_BOARD_ARENA_BYTES` (`nodes.firmware_arena`). Trainable image: the window of the node's layers (its partition image), the whole image for a layout-2 model; every firmware keeps it in SRAM. Tables: 2,048 bytes + 300 per layer of the model, the heap rule of `cluster_test.py` (`nodes.HEAP_*`). |
| **Flash for the model** | The partition image of the node's layers (model and trainable image, `write_partition_image()` of the runtime; on one controller the complete images) against `CASE_BUDGETS` of `cluster_test.py` (the firmware region minus the code of the train_compare node firmware, minus 16 KiB). |
| **This PC** | `/proc/meminfo` (MemTotal, MemAvailable). |

The boards of the lab files, today:

| Board (lab name) | Total RAM: regions (source) | For a node alone | Per other node | Flash for a test |
| --- | --- | --- | --- | --- |
| NUCLEO-H563ZI (`h563`) | 655,360 B: RAM (`boards/nucleo-h563zi/startup/STM32H563xx_FLASH.ld`) | 570,232 B | 6,004 B | 1,667,484 B |
| NUCLEO-F767ZI (`f767`) | 524,288 B: RAM 507,904 + DMA_RAM 16,384 (`boards/nucleo-f767zi/startup/STM32F767ZI_FLASH.ld`) | 440,520 B | 6,004 B | 1,360,748 B |
| NUCLEO-N657X0-Q (`n657`) | 983,040 B: RAM 917,504 + DMA_RAM 65,536 (`boards/nucleo-n657x0-q/startup/STM32N657X0_RAM.ld`; CODE holds the program) | 850,128 B | 6,004 B | 817,852 B |
| FRDM-MCXN947 (`mcxn`) | 425,984 B: STACK 16,384 + RAM 409,600 (`boards/frdm-mcxn947/startup/MCXN947_flash.ld`) | 350,520 B | 6,004 B | 1,746,124 B |
| MCBSTM32F200 (`mcb`) | 131,072 B: RAM (`boards/mcbstm32f200/startup/STM32F207IG_FLASH.ld`) | 83,200 B | 3,084 B | 571,344 B |
| PSOC Edge E84 AI Kit (`psoc`) | 5,500,928 B: SOCMEM 5,238,784 + DTCM 262,144 (`boards/psoc-edge-e84-ai/startup/psoc_edge_e84_ai.ld`; HYPERRAM 16 MiB external) | 3,522,940 B | 6,004 B | 45,525,040 B |
| ESP32 Thing Plus (`thingplus`) | 532,480 B: SRAM (`boards/esp32-thing-plus/README.md`) | 126,000 B | 0 B | 2,107,584 B |
| Wemos LOLIN32 (`lolin32`) | 532,480 B: SRAM (`boards/wemos-lolin32/README.md`) | 126,000 B | 0 B | 2,055,056 B |
| D1 Mini ESP32 (`d1mini`) | 532,480 B: SRAM (`boards/d1-mini-esp32/README.md`) | 126,000 B | 0 B | 2,055,056 B |
| CodeCell C6 (`c6`) | 524,288 B: SRAM (`boards/codecell-c6/README.md`) | 196,000 B | 0 B | 1,957,136 B |
| Heltec WiFi Kit 8 (`heltec`) | 98,304 B: data RAM (`boards/heltec-wifi-kit-8/README.md`) | 12,000 B | 0 B | 51,872 B |
| Raspberry Pi Zero W (`pi`) | 536,870,912 B: SDRAM (`boards/raspberry-pi-zero-w/README.md`) | 64,000,000 B | 0 B | 64,000,000 B |
| Sipeed M0S Dock (`m0s`) | 490,496 B: RAM 326,656 + WIFI_RAM 163,840 (`boards/sipeed-m0s-dock/startup/sipeed_m0s_dock.ld`; the OCRAM holds code, data, stacks and heap, the WRAM the WLAN's buffers and lwIP) | 150,220 B | 512 B | 1,959,016 B |

(On ESP boards and the Raspberry Pi the windows of the other nodes are buffers of the IP stack,
inside its own reserve: 0 per other node.)

### Checked against known cases

`tests/test_known_cases.py` (all pass, 2026-11-23):

* **The five-board MLP of `boards/README.md`** (784-16-16-10, split 1;2;3;4, retrained with SGD,
  measured on the boards on 2026-11-19): the planned arena of each worker is the measured arena
  peak plus 32 bytes, for all four (804/1892/804/1500 against 772/1860/772/1468). The 32 bytes are
  the alignment reserve of `Node::arena_bytes()` (4 × `alignof(std::max_align_t)`, 8 on a 32-bit
  board), which the allocations did not need. Every node holds the whole trainable image (52,008
  bytes), and all five fit their boards.
* **The cases of `cluster_test.py` runs** in `build/cluster_tests*/` (nine: MobileNetV1, V2, V3,
  the largest models, the partitioned MobileNetV3, LSTM, GRU): `edgeist-plan-model ranges` gives
  for every layer range the same arena and trainable image as `edgeist-train-compare
  --plan-ranges`, which `cluster_test.py` divides with. The 43 arena peaks that the runs measured
  on the host (`result.json`) lie within the plan (planned minus measured is 0 to 320 bytes: the
  256-byte reserve and the alignment reserve). For the three divisions with RAM figures
  (`partitions.json`) the RAM of every node and its budget are those `cluster_test.py` wrote,
  byte for byte, and *Fit to the boards* chooses the same boards in the same order with the same
  split (h563, n657, mcb, mcxn, f767 at 1, 54, 59, 76 for the partitioned MobileNetV3).
* **Errors**: the partitioned MobileNetV3 (80 layers) on the MCBSTM32F200 alone needs 96,744 bytes
  for inference, 83,200 are there (*too many layers for inference*; its flash does not fit
  either); MobileNetV1 on the MCBSTM32F200 alone fits for inference (63,120 bytes) but not with
  every layer retrained (206,480 bytes); with the last layer retrained it fits.

`tests/test_store_api.py` saves, lists, loads, changes and deletes tests and gives models to the
dashboard through its HTTP API, as the page does, and checks the refusals (malformed tests, file
names outside the folder, models that are not models). `tests/test_runs.py` runs `run_test.py` up
to the host runs with a test's own division (the case found by its model, the partition images of
the split, both host runs PASS, the measured arenas within the dashboard's plan), checks what keeps
a test from running (unsaved, errors, no case, another training than the recipe, an ESP board on its
own) and which programs keep a run off the boards (with real processes), and the refusals of the
run API.

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s boards/common/tools/control_dashboard/tests -v
```

The tests need the host build; the known cases are skipped where their files are not in `build/`.

## Saved tests

```text
build/control_dashboard/            (--data)
  tests/<name>.json                 a saved test
  models/<id>/model.hex             a model given to the page, and its trainable image;
  models/<id>/model_trainable.hex   <id> is the CRC-32 of both: 1a2b3c4d-5e6f7a8b
  models/<id>/meta.json             its name, when it came, what edgeist-plan-model read in it
  trash/                            deleted tests
  runs/<time>-<test>/               a run of a test (Running a test)
  runs/builds/<board>/              the firmware builds of the runs, one per board
  bin/edgeist-plan-model            the planner (built by build_planner.sh)
```

A saved test:

```json
{
  "format": "edgeist-control-test",
  "version": 1,
  "name": "MLP 784-16-16-10 on the five Ethernet boards",
  "notes": "",
  "scope": "network",
  "model": {"id": "1c951ca4-c1186692", "name": "build/cluster/mlp.hex", "model_bytes": 255, "trainable_bytes": 52008, "layers": 6},
  "training": {"mode": "full", "frozen_prefix": 0, "optimizer": "sgd", "bptt_window": 0},
  "lab": "examples/train_compare/lab_mixed.json",
  "nodes": [
    {"board": "h563", "kind": "nucleo-h563zi", "first": 0, "last": 1},
    {"board": "f767", "kind": "nucleo-f767zi", "first": 1, "last": 2},
    {"board": "n657", "kind": "nucleo-n657x0-q", "first": 2, "last": 3},
    {"board": "mcxn", "kind": "frdm-mcxn947", "first": 3, "last": 4},
    {"board": "mcb", "kind": "mcbstm32f200", "first": 4, "last": 6}
  ],
  "saved": "2026-11-23T12:38:31+0100"
}
```

| Field | |
| --- | --- |
| `scope` | `single`: one controller runs every layer; `network`: the boards of `nodes` form a cluster |
| `model` | the model by its id in `models/`; a test whose model is not there asks for it again (the same files give the same id) |
| `training.mode` | `inference`, `full` (every layer), `last_layer`, `frozen_prefix` (the layers from `frozen_prefix` on) |
| `training.optimizer` | `sgd`, `momentum`, `adam` (the optimizer state is part of the training memory) |
| `training.bptt_window` | for LSTM and GRU layers: the time steps the backward pass covers (0: they cannot be trained) |
| `lab` | the first lab file that has all boards of the test (their addresses and probes, for a run) |
| `nodes` | the boards in node order, by their name in the lab files (`kind`: their directory under `boards/`), each with its layers `[first, last)` |

A test is saved with errors too; the page says how many are open. *Download as JSON* writes the
same document; *Load from a JSON file* reads it.

## API

| Request | |
| --- | --- |
| `GET /api/state` | the boards (resources, budgets, availability), this PC, the sources |
| `GET /api/models`, `GET /api/models/<id>` | the models given to the page; one with its layers and cuts |
| `POST /api/models` | `{"name", "model", "trainable"}` (base64): stores and describes a model |
| `GET /api/repo-models`, `POST /api/models/import` | complete models in `build/` and `examples/`; one of them into the store (`{"path"}`) |
| `POST /api/check` | `{"config": <test>}`: the numbers of every node and the findings |
| `POST /api/divide` | `{"config", "how"}` with `"even"`, `"fit"` (by memory, as `cluster_test.py`) or `"time"` (the least time per sample that fits; also `"estimate_ms"`): the layers divided over the boards |
| `GET /api/tests`, `GET`/`PUT`/`DELETE /api/tests/<file>`, `POST /api/tests` | the saved tests (`POST`: `{"test", "overwrite"}`, a file name from the test's name) |
| `POST /api/run-check` | `{"config", "file"}`: what stands in the way of a build (`build`) and of a run on the boards (`boards`), the case, the lab files |
| `POST /api/runs` | `{"file", "lab", "subnet", "gateway", "board_timeout", "keep", "build_only"}`; on the boards also `"confirm": true`: starts `run_test.py` |
| `GET /api/runs`, `GET /api/runs/<id>`, `POST /api/runs/<id>/stop` | the runs; one with its state and the end of its log; stopping it |

## Limits of this version

* A test runs only with a train_compare case (data set, recipe, PC reference) and trains as its
  recipe says (every layer or the last layer); inference-only and frozen-prefix tests are
  checked, not run. A model given to the page without a case (and the data set to go with it)
  can be checked, not run. A test on one ESP board is not run (its console resets the chip).
* *Run on the boards* has run from the page on 2026-11-23 (each time agreed first with everyone
  else who used the lab), with MobileNetV1 (the case of `cluster_test.py`), PASS on the boards within the
  tolerances of `compare.py` (loss per step ±4.8e-7, as on this PC), every board back on its default
  firmware afterwards:

  | Test | Boards and layers | Training per sample | Start to default firmware |
  | --- | --- | --- | --- |
  | two boards | NUCLEO-H563ZI [0, 7), NUCLEO-F767ZI [7, 14) | 23.3 ms | 1.5 min |
  | the five Ethernet boards | H563 [0, 1), N657X0-Q [1, 8) from RAM, F767 [8, 12), MCBSTM32F200 [12, 13), FRDM-MCXN947 [13, 14) | 16.2 ms | 2.5 min |
  | one controller | PSOC Edge E84 AI Kit (train_compare without peers, its console over the KitProg3) | 17.1 ms | 0.7 min |
  | one controller each, for the speeds | NUCLEO-H563ZI; NUCLEO-F767ZI; NUCLEO-N657X0-Q (from RAM); FRDM-MCXN947 | 23.2; 20.5; 7.5; 38.4 ms | 1.2; 0.9; 0.6; 1.8 min |
  | one controller | Sipeed M0S Dock (train_compare without WLAN, flashed through its boot ROM, its log read after the flash) | 20.3 ms | 0.8 min |
  | one controller, again | Sipeed M0S Dock, its flash in quad I/O at 80 MHz (16:05) | 18.4 ms | 0.7 min |
  | four Ethernet boards, *Fit by time* | H563 [0, 1), N657X0-Q [1, 12) from RAM, FRDM-MCXN947 [12, 13), F767 [13, 14) | 12.6 ms | 1.8 min |
  | the same four, divided evenly | H563 [0, 3), N657X0-Q [3, 7), FRDM-MCXN947 [7, 10), F767 [10, 14) | 26.2 ms | 2.3 min |

  Not run from the dashboard yet: the ESP boards, the Heltec WiFi Kit 8 and the Raspberry Pi (not
  connected that day), the Sipeed M0S Dock in a cluster (built from the page as a worker behind
  the NUCLEO-H563ZI; its static address untested), and a cluster of Ethernet and WLAN
  boards (until that afternoon the WLAN boards were in a phone hotspot, without a route to the
  Ethernet boards; since then they are in the lab network 10.42.1.x through the bridge WLAN
  `edgeist-lab`, and `lab_mixed.json` has its fixed addresses there, 10.42.1.240 to .251).
* The Sipeed M0S Dock (`m0s` in `examples/train_compare/lab_mixed.json`) is flashed through its
  boot ROM over its own USB (`boards/sipeed-m0s-dock/tools/flash.py`). Its console is that USB
  too: it is gone while the chip is flashed, so the board cannot be the coordinator, and on its
  own the log is read after the flash, from the console that comes back; for that its firmware is
  built without WLAN, so that its console keeps the whole log until it is read. Its linked RAM
  shows 100 %: the heap takes the rest of the OCRAM.
* The budgets are those of the train_compare node firmware, which `cluster_test.py` builds. The
  default application of the boards takes a fixed arena (`EDGEIST_BOARD_ARENA_BYTES`, 256 KiB by
  default) and the whole trainable image; with that default the FRDM-MCXN947 overflows in the
  five-board MLP (`boards/README.md`), which the dashboard does not model: it sizes the arena to
  what the layers need, as `cluster_test.py` does.
* A model given to the page brings no data set and no recipe: the flash of a node counts its
  model images only (`cluster_test.py` adds the recipe, and on node 0 the data set).
* This PC is not a node of a test (the showcase and `distribute_model.py` can make it one).
* The planner runs on this PC: the protocol buffers it plans are 32 bytes larger than on a 32-bit
  board (alignment 16 instead of 8), the checks are on the safe side by that much. A quantised
  model is planned in float32 (the larger activations).
* The tables term (2,048 + 300 bytes per layer) is `cluster_test.py`'s generous rule for the heap
  of the runtime's tables, not a plan of the runtime.
* **To do:** the round trips and TCP rates of the WLAN boards in `timing.py` (`LINKS`) were measured in
  the phone hotspot. Since the afternoon of 2026-11-23 the WLAN boards are in the lab network through
  the bridge WLAN `edgeist-lab`, where they are to be measured again (ping and `net_echo.py` against
  their default firmware, no flashing; the Sipeed M0S Dock had 600 to 763 KiB/s of TCP there against
  164 KiB/s in the hotspot). Until then the model gives the frames of WLAN boards more time than they take.
